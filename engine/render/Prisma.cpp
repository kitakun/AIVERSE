#include "Prisma.h"
#include "LocalFogData.h"
#include "PrismaCompositor.h"
#include <array>
#include "../gfx/GpuTier.h"
#include "../bake/Half.h"
#include "PrismaVolumes.h"
#include "PrismaRhiExecutor.h"
#include "PrismaCompositeTextureLayout.h"
#include <chrono>
#include "graph/ShaderGraph.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include "PrismaShaders.h"
#include "PrismaMacroReceiverShaders.h"
#include "PrismaMacroPlanarResolveShaders.h"
#include "PrismaMacroTriangleResolveShaders.h"
#include "PrismaMacroTriangleLargeResolveShaders.h"
#include "PrismaMacroTriangleVirtualResolveShaders.h"
#include "PrismaMacroFocusShaders.h"
#include "PrismaShadersExtra.h"
#include "SurfaceGBuffer.h"
#include "RtReflections.h"
#include "RtDenoise.h"
#include "RtReflectionComposite.h"
#include "third_party/smaa/AreaTex.h"
#include "third_party/smaa/SearchTex.h"

namespace aiverse::render {

namespace {

// Depth of Field, Motion Blur and Temporal Resolve are regular effects: they
// run whenever a profile lists them (enabled, quality tier; temporal also
// needs HDR High). Their environment variables remain only as kill switches
// ("0"). Temporal resolve became a default because the final colour must be
// resolved whenever anything (screen lighting noise, SSR, PCSS) varies per
// frame. The other runtime opt-ins (jitter, upscale, auto exposure, graph
// passes) still need "1".
bool prismaOptIn(const char* key) {
    const char* flag = std::getenv(key);
    if (std::strcmp(key, "AIVERSE_PRISMA_DOF") == 0 ||
        std::strcmp(key, "AIVERSE_PRISMA_MOTION_BLUR") == 0 ||
        std::strcmp(key, "AIVERSE_PRISMA_MACRO_FOCUS") == 0 ||
        std::strcmp(key, "AIVERSE_PRISMA_TEMPORAL") == 0)
        return !(flag && std::strcmp(flag, "0") == 0);
    return flag && std::strcmp(flag, "1") == 0;
}

// Composite feature bits (also the shader cache key).
enum : uint32_t {
    kPfPixelate = 1u << 0, kPfCa = 1u << 1, kPfSharpen = 1u << 2, kPfTilt = 1u << 3, kPfBloom = 1u << 4,
    kPfShafts = 1u << 5, kPfGrade = 1u << 6, kPfLut = 1u << 7, kPfPosterize = 1u << 8, kPfVignette = 1u << 9,
    kPfGrain = 1u << 10, kPfFade = 1u << 11, kPfLetterbox = 1u << 12,
    kPfAutoExposure = 1u << 13,
    kPfUnderwater = 1u << 14, kPfUnderwaterDepth = 1u << 15, kPfLensWater = 1u << 16, kPfWaterline = 1u << 17,
    kPfDistort = 1u << 18, kPfHaze = 1u << 19, kPfShock = 1u << 20, kPfFlare = 1u << 21, kPfDirtTex = 1u << 22,
    kPfStreaks = 1u << 23, kPfHalation = 1u << 24,
};
const char* kPfNames[] = {"PF_PIXELATE", "PF_CA", "PF_SHARPEN", "PF_TILT", "PF_BLOOM", "PF_SHAFTS", "PF_GRADE",
                          "PF_LUT", "PF_POSTERIZE", "PF_VIGNETTE", "PF_GRAIN", "PF_FADE", "PF_LETTERBOX", "PF_AUTO_EXPOSURE", "PF_UNDERWATER", "PF_UNDERWATER_DEPTH", "PF_LENS_WATER", "PF_WATERLINE",
                          "PF_DISTORT", "PF_HAZE", "PF_SHOCK", "PF_FLARE", "PF_DIRT_TEX", "PF_STREAKS", "PF_HALATION"};

// Target roles inside one Sized set.
enum Role { kScene = 0, kAa = 1, kBloomDown = 10, kBloomUp = 20, kTilt0 = 30, kTilt1 = 31, kShaft0 = 40, kShaft1 = 41, kDof = 50, kExposureMip = 80, kExposureHistory = 100, kMotionVelocity = 130, kMotionColor = 131, kPhysicalSky = 200, kLocalFog = 201,
           // 2026-11-22 effects
           kAoBuffer = 60, kAoOut = 61, kSsrOut = 62, kFlare0 = 63, kFlare1 = 64, kFlare2 = 65,
           kStreak0 = 66, kStreak1 = 67, kHalo0 = 68, kHalo1 = 69, kHalo2 = 70,
           kSmaaEdges = 140, kSmaaWeights = 141, kPostLdr0 = 142, kPostLdr1 = 143, kFsrOut = 144,
           kHistogramBins = 150, kHistogramMean = 151, kCompositorSlot = 256,
           kSsrHitOut = 71, kRtOut = 72, kMacroRasterColor = 73, kMacroReceiverMetadata = 74, kLiveAlternateScene = 75 };   // 2026-11-29 ray-traced reflections

struct SimpleU { float px[4]; float p0[4]; float sun[4]; };
// Only the HDR luminance prefilter needs the camera-authored region.
// Reduction/adaptation and all other postFX retain their original UBOs.
struct ExposureMeterU {
    float px[4], p0[4], sun[4], region[4], regionBox[4];
};
const char* kExposureMeterFields[] = {"px", "p0", "sun", "region", "regionBox"};
// Keep the legacy SimpleU field prefix untouched. New camera-linear DoF
// uniforms are present only in the separate DepthOfField shader program.
struct DepthOfFieldU {
    float px[4], p0[4], depthInfo[4], focusInfo[4];
};
const char* kDepthOfFieldFields[] = {"px", "p0", "depthInfo", "focusInfo"};
struct MacroFocusU {float px[4],depthInfo[4],lens[4],focus[4],source[4],plane[4];};
const char* kMacroFocusFields[]={"px","depthInfo","lens","focus","source","plane"};
struct MotionBlurU {
    float px[4], p0[4], sun[4], depthInfo[4], tapInfo[4];
};
const char* kMotionBlurFields[] = {"px", "p0", "sun", "depthInfo", "tapInfo"};
struct MotionUniforms {
    float px[4], p0[4], sun[4];
    float inv0[4], inv1[4], inv2[4], inv3[4];
    float prev0[4], prev1[4], prev2[4], prev3[4];
};
// Preserve the existing motion UBO prefix and add only temporal subpixel
// jitter in the canonical fragment shader's last vec4.
struct TemporalUniforms {
    float px[4], p0[4], sun[4];
    float inv0[4], inv1[4], inv2[4], inv3[4];
    float prev0[4], prev1[4], prev2[4], prev3[4];
    float jitter[4];
    float inputPx[4]; // reciprocal native 3D scene resolution
};
struct ReceiverTemporalUniforms {
    TemporalUniforms temporal{};
    macro::ReceiverMotionMappings mappings{};
};
static_assert(sizeof(ReceiverTemporalUniforms)==13u*16u+macro::maxTemporalReceiverSources*80u);
static_assert(sizeof(ReceiverTemporalUniforms)<=4096);
struct PlanarReceiverTemporalUniforms {
    ReceiverTemporalUniforms receiver{};
    macro::SurfaceRayPlanarResolveUniforms planar{};
};
static_assert(sizeof(PlanarReceiverTemporalUniforms)==sizeof(ReceiverTemporalUniforms)+
    sizeof(macro::SurfaceRayPlanarResolveUniforms));
static_assert(sizeof(PlanarReceiverTemporalUniforms)<=4096);
struct DualPlanarReceiverTemporalUniforms {
    ReceiverTemporalUniforms receiver{};
    macro::SurfaceRayPlanarResolveUniforms planar{},second{};
};
static_assert(sizeof(DualPlanarReceiverTemporalUniforms)==sizeof(ReceiverTemporalUniforms)+
    2u*sizeof(macro::SurfaceRayPlanarResolveUniforms));
static_assert(sizeof(DualPlanarReceiverTemporalUniforms)<=4096);
struct TriangleReceiverTemporalUniforms {
    ReceiverTemporalUniforms receiver{};
    macro::SurfaceRayPlanarResolveUniforms planar{};
    macro::SurfaceRayTriangleResolveExtra triangle{};
};
static_assert(sizeof(TriangleReceiverTemporalUniforms)==sizeof(PlanarReceiverTemporalUniforms)+
    sizeof(macro::SurfaceRayTriangleResolveExtra));
static_assert(sizeof(TriangleReceiverTemporalUniforms)<=4096);
struct LargeTriangleReceiverTemporalUniforms {
    TemporalUniforms temporal{};
    macro::SurfaceRayTriangleLargeMappings mappings{};
    macro::SurfaceRayPlanarResolveUniforms planar{};
    macro::SurfaceRayTriangleLargeExtra triangles{};
};
static_assert(sizeof(LargeTriangleReceiverTemporalUniforms)==3856u);
static_assert(sizeof(LargeTriangleReceiverTemporalUniforms)<=4096);
struct VirtualTriangleReceiverTemporalUniforms {
    PlanarReceiverTemporalUniforms planar{};
    float4 page{};
};
static_assert(sizeof(VirtualTriangleReceiverTemporalUniforms)==3216u);
const char* kMotionFields[] = {
    "px", "p0", "sun", "inv0", "inv1", "inv2", "inv3",
    "prev0", "prev1", "prev2", "prev3"
};
const char* kTemporalFields[] = {
    "px", "p0", "sun", "inv0", "inv1", "inv2", "inv3",
    "prev0", "prev1", "prev2", "prev3", "jitter", "inputPx"
};
struct CompositeU {
    float px[4], grade0[4], grade1[4], lift[4], gamma[4], gain[4], filt[4], vig[4], bloom[4], shafts[4], tilt[4], fade[4], lut[4], lbox[4], graphFrame[4], underwater0[4], underwater1[4], underwater2[4], inverseViewProj0[4], inverseViewProj1[4], inverseViewProj2[4], inverseViewProj3[4], underwaterCamera[4], lensWater0[4], lensWater1[4], lensWater2[4], waterline0[4], waterline1[4];
    // 2026-11-22: lensDistortion, heatHaze + shockwaves, lensFlare (+ dirt), anamorphicStreaks, halation.
    float distort0[4], distort1[4], haze[4], shock0[4], shock1[4], shock2[4], shock3[4], shockS[4], flare[4], streaks[4], halation[4];
};
const char* kSimpleFields[] = {"px", "p0", "sun"};
// Shared uniform block of the PrismaShadersExtra.h passes.
struct ExtraU {
    float px[4], p0[4], p1[4], p2[4], p3[4];
    float vp0[4], vp1[4], vp2[4], vp3[4];
    float ivp0[4], ivp1[4], ivp2[4], ivp3[4];
    float cam[4];
};
const char* kExtraFields[] = {"px", "p0", "p1", "p2", "p3", "vp0", "vp1", "vp2", "vp3",
                              "ivp0", "ivp1", "ivp2", "ivp3", "cam"};
const char* kCompositeFields[] = {"px", "grade0", "grade1", "lift", "gamma", "gain", "filt", "vig", "bloom", "shafts", "tilt", "fade", "lut", "lbox", "graphFrame", "underwater0", "underwater1", "underwater2", "inverseViewProj0", "inverseViewProj1", "inverseViewProj2", "inverseViewProj3", "underwaterCamera", "lensWater0", "lensWater1", "lensWater2", "waterline0", "waterline1",
                            "distort0", "distort1", "haze", "shock0", "shock1", "shock2", "shock3", "shockS", "flare", "streaks", "halation"};

struct Built { std::string vs, fs, msl; };

#if defined(__EMSCRIPTEN__)
constexpr bool kBuildPrismaMsl = false;
#else
constexpr bool kBuildPrismaMsl = true;
#endif

// Wraps a common-subset body (PrismaShaders.h) into GLSL ES 3.00 and MSL.
Built buildProgram(const char* const* fields, size_t fieldCount, uint32_t texMask, const std::string& defines,
                   const char* helpers, const char* body, uint32_t depthMask = 0,
                   const char* mslHelpers = nullptr) {
    Built b;
    b.vs = "layout(location = 0) in vec2 a_pos;\nout vec2 v_screen;\n"
           "void main() { v_screen = a_pos * 0.5 + 0.5; gl_Position = vec4(a_pos, 0.0, 1.0); }\n";
    std::string block = "layout(std140) uniform U0 {";
    std::string mstruct, mlocals;
    if constexpr (kBuildPrismaMsl) mstruct = "struct U0 {";
    for (size_t i = 0; i < fieldCount; ++i) {
        block += std::string(" vec4 ") + fields[i] + ";";
        if constexpr (kBuildPrismaMsl) {
            mstruct += std::string(" float4 ") + fields[i] + ";";
            mlocals += std::string("    const float4 ") + fields[i] + " = u." + fields[i] + ";\n";
        }
    }
    block += " };\n";
    if constexpr (kBuildPrismaMsl) mstruct += " };\n";
    const std::string common = "#define TUV(p) (px.z > 0.5 ? vec2((p).x, 1.0 - (p).y) : (p))\n"
                               "#define TDIR(d) (px.z > 0.5 ? vec2((d).x, -(d).y) : (d))\n";
    std::string gTex, mArgs, gMacros, mMacros;
    // Slot 9 is reserved for Auto Exposure when the postfx graph uses
    // all four authored texture slots (5,6,7,8). Slots 10..13: lens flare,
    // lens dirt, anamorphic streaks, halation (GLES/Metal guarantee 16).
    for (int t = 0; t < 14; ++t) {
        if (!(texMask & (1u << t))) continue;
        const std::string n = std::to_string(t);
        gTex += "uniform sampler2D tex" + n + ";\n";
        gMacros += "#define TEX" + n + "(p) texture(tex" + n + ", p)\n";
        const bool isDepth = (depthMask & (1u << t)) != 0;
        // Native receiver colour and packed provenance share exact integer slots.
        if((t==0||t==1||t==5||t==6)&&!isDepth){
            gMacros += "#define FETCH"+n+"(p) texelFetch(tex"+n+", ivec2(p), 0)\n";
            if constexpr (kBuildPrismaMsl)
                mMacros += "#define FETCH"+n+"(p) tex"+n+".read(uint2(p), 0)\n";
        }
        if constexpr (kBuildPrismaMsl) {
            mArgs += std::string(", ") + (isDepth ? "depth2d<float>" : "texture2d<float>") +
                     " tex" + n + " [[texture(" + n + ")]], sampler tex" + n + "_s [[sampler(" + n + ")]]";
            mMacros += "#define TEX" + n + "(p) " + (isDepth ? "vec4(" : "") +
                       "tex" + n + ".sample(tex" + n + "_s, p)" + (isDepth ? ")" : "") + "\n";
        }
    }
    b.fs = defines + block + gTex + "in vec2 v_screen;\nout vec4 o_color;\n" + common + gMacros +
           "#define RETURN(c) { o_color = (c); return; }\n#define PF_FN\n" + (helpers ? helpers : "") +
           "void main() {\n    vec2 s = v_screen;\n" + body + "}\n";
    if constexpr (kBuildPrismaMsl)
        b.msl = "#include <metal_stdlib>\nusing namespace metal;\n" + defines +
            "#define vec2 float2\n#define vec3 float3\n#define vec4 float4\n" + mstruct +
            "struct VIn { float2 pos [[attribute(0)]]; };\nstruct VOut { float4 pos [[position]]; float2 screen; };\n"
            "vertex VOut vs_main(VIn in [[stage_in]]) { VOut o; o.pos = float4(in.pos, 0.0, 1.0); o.screen = in.pos * 0.5 + 0.5; return o; }\n" +
            common + mMacros + "#define RETURN(c) return (c)\n#define PF_FN static\n" + (mslHelpers ? mslHelpers : (helpers ? helpers : "")) +
            "fragment float4 fs_main(VOut in [[stage_in]], constant U0& u [[buffer(1)]]" + mArgs + ") {\n" + mlocals +
            "    vec2 s = in.screen;\n" + body + "}\n";
    return b;
}

void put(float* d, float a, float b, float c, float e) { d[0] = a; d[1] = b; d[2] = c; d[3] = e; }

} // namespace

PrismaQuality Prisma::defaultQualityFor(const gfx::Device& dev, bool mobile) {
    if (const char* q = std::getenv("AIVERSE_POSTFX")) {   // testing override: off|low|medium|high
        PrismaQuality r;
        if (parsePrismaQuality(q, r)) return r;
    }
    const std::string& n = dev.info().name;
    if (n.find("llvmpipe") != std::string::npos || n.find("SwiftShader") != std::string::npos) return PrismaQuality::Low;
    if (mobile) {
        if (gfx::isWeakMobileGpu(n)) return PrismaQuality::Low;   // GpuTier.h
        return PrismaQuality::Medium;
    }
    return PrismaQuality::High;
}

bool Prisma::screenReflectionRay(float& maxDistance, float& thickness, int& steps) const {
    for (const PrismaEffect* e : settings_.activeAt(quality_)) {
        if (e->type != PrismaType::ScreenSpaceReflections || !(e->get("intensity") > 0.f)) continue;
        maxDistance = e->get("maxDistance");
        thickness = e->get("thickness");
        const float s = e->get("steps");
        steps = std::isfinite(s) ? int(s) : 0;
        return true;
    }
    return false;
}

bool Prisma::init(gfx::Device& dev) {
    checkGpuDevice(dev);
    dev_ = &dev;
    hdrFailed_ = false; hdrFailedSizes_.clear(); hdrFailedError_.clear();
    const float tri[6] = {-1, -1, 3, -1, -1, 3};
    gfx::BufferDesc bd; bd.data = tri; bd.size = sizeof tri; bd.label = "postfx triangle";
    triangle_ = dev.createBuffer(bd);
    const uint32_t zero = 0xff000000u;
    gfx::TextureDesc td; td.width = td.height = 1; td.data = &zero; td.label = "postfx black";
    black_ = dev.createTexture(td);
    return triangle_.valid();
}

void Prisma::release(gfx::TextureHandle& t) {
    if (t.valid() && dev_) dev_->destroyTexture(t);
    t = {};
}
void Prisma::retireTarget(gfx::TextureHandle& t) {
    if (!t.valid()) return;
    // A newly issued frame token includes the last render use on this
    // graphics queue; no token -> keep until explicit GPU idle teardown.
    const uint64_t fence = dev_ ? dev_->gpuSubmissionFence() : 0;
    if (fence) retiredTargets_.retire(t,fence);
    else unfencedTargets_.push_back(t);
    t = {};
}

void Prisma::retireMacroReceiverHistory(TemporalView& view) {
    retireTarget(view.receiverHistory);
    view.receiverSources.clear();view.receiverValid=false;view.receiverNativeJitterGrid=false;
    view.planarBudget={};
}
bool Prisma::canPrepareMacroReceiverHistory(int w,int h) const {
    const auto policy=viewQualityPolicies_.find(viewId_);
    const uint32_t maxMiB=policy==viewQualityPolicies_.end()?0u:policy->second.maxTemporalHistoryMiB;
    if(!dev_||!macro::temporalReceiverHistoryBudget(w,h,maxMiB)||
       dev_->maxUniformBytes()<sizeof(ReceiverTemporalUniforms)||
       dev_->maxFragmentTextureSlots()<7||failed_[kMacroReceiverResolve]||failed_[kMacroReceiverStore])return false;
    uint32_t otherLive=0;
    for(const auto& [id,other]:temporalViews_)
        if(id!=viewId_&&other.receiverHistory.valid())++otherLive;
    return otherLive<macro::maxTemporalReceiverHistoryViews;
}
bool Prisma::prepareMacroReceiverHistory(TemporalView& view,int w,int h) {
    if(!canPrepareMacroReceiverHistory(w,h)||!program(kMacroReceiverResolve).valid()||
       !program(kMacroReceiverStore).valid()){
        retireMacroReceiverHistory(view);return false;
    }
    if(view.receiverHistory.valid()){
        gfx::TextureInfo info{};
        if(dev_->textureInfo(view.receiverHistory,info)&&info.width==w&&info.height==h&&
           info.format==gfx::PixelFormat::RGBA16F)return true;
        retireMacroReceiverHistory(view);
    }
    gfx::TextureDesc td;td.width=w;td.height=h;td.format=gfx::PixelFormat::RGBA16F;
    td.renderTarget=true;td.filter=gfx::Filter::Nearest;td.label="MACRO lossless packed receiver history";
    view.receiverHistory=dev_->createTexture(td);
    view.receiverValid=false;
    return view.receiverHistory.valid();
}
gfx::TextureHandle Prisma::macroReceiverHistoryForDiagnostics(uint64_t id) const {
    const auto it=temporalViews_.find(id);
    return it!=temporalViews_.end()&&it->second.valid&&it->second.receiverValid?
        it->second.receiverHistory:gfx::TextureHandle{};
}
gfx::TextureHandle Prisma::macroReceiverColorForDiagnostics(uint64_t id) const {
    const auto it=temporalViews_.find(id);
    return it!=temporalViews_.end()&&it->second.valid&&it->second.receiverValid?
        it->second.history[it->second.current]:gfx::TextureHandle{};
}

gfx::TextureHandle Prisma::macroFocusHistoryForDiagnostics(uint64_t id) const {
    const auto it=macroFocusViews_.find(id);
    return it!=macroFocusViews_.end()&&it->second.valid?
        it->second.history[it->second.current]:gfx::TextureHandle{};
}

void Prisma::destroySized(Sized& s) {
    // Only when the last GPU submission that may reference these targets
    // has completed (or the host has confirmed a fully idle device).
    if (s.graphExecutor) s.graphExecutor->resetAfterGpuIdle();
    s.graphExecutor.reset();
    for (auto& [r, t] : s.targets) release(t.tex);
    for (auto& [k, d] : s.depths) release(d);
    s.targets.clear();
    s.depths.clear();
    s.bloomGraph.clear();
}
void Prisma::collectCompletedSizes(uint64_t completedGpuFence) {
    if (!dev_ || completedGpuFence == 0) return;
    retiredTargets_.collect(completedGpuFence,
        [this](gfx::TextureHandle h) { dev_->destroyTexture(h); });
    for (auto it = retiredSizes_.begin(); it != retiredSizes_.end();) {
        if (it->lastSubmittedFence &&
            it->lastSubmittedFence <= completedGpuFence) {
            destroySized(it->resources);
            it = retiredSizes_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto& s : sizes_)
        if (s.graphExecutor)
            s.graphExecutor->collectCompleted(completedGpuFence);
}
void Prisma::retireView(uint64_t id) {
    liveTuning_.retireView(id);
    macroTileHistories_.erase(id);macroSurfaceRayGovernors_.erase(id);
    lensWaterViews_.erase(id);
    shockwaves_.erase(id);
    if (auto it = dlssViews_.find(id); it != dlssViews_.end()) {
        if (externalUpscaler_) externalUpscaler_->releaseView(id);
        retireTarget(it->second.output);
        dlssViews_.erase(it);
    }
    // Per-camera temporal state is not shared with another view, even if
    // both viewports have the same size. Do NOT touch Sized: color/depth
    // and graph targets are still shared by dimensions.
    auto exposure = exposureViews_.find(id);
    if (exposure != exposureViews_.end()) {
        for (auto& h : exposure->second.history) retireTarget(h);
        exposureViews_.erase(exposure);
    }
    viewExposureFreeze_.erase(id);
    viewExposureMeterRegions_.erase(id);
    viewManualExposure_.erase(id);
    viewDepthOfField_.erase(id);
    viewMacroFocus_.erase(id);
    macroBokehViews_.erase(id);
    if(auto it=macroFocusViews_.find(id);it!=macroFocusViews_.end()){
        for(auto& h:it->second.history)retireTarget(h);
        macroFocusViews_.erase(it);
    }
    if (auto it = temporalViews_.find(id); it != temporalViews_.end()) {
        for (auto& h : it->second.history) retireTarget(h);
        retireMacroReceiverHistory(it->second);
        temporalViews_.erase(it);
    }
    if (auto it = rtViews_.find(id); it != rtViews_.end()) {
        releaseRtView(it->second);
        rtViews_.erase(it);
    }
    rtGovernors_.erase(id);
    rtTimingRequestFrame_.erase(id);
    rtFrameGpuTimings_.erase(id);   // a late sample for the released view only refills an unused row
    requestedOutputSizes_.erase(id);
    if(macroRasterView_==id){macroRasterPlan_={};macroRasterSceneReady_=false;}
    adaptiveViews_.erase(id);
    viewQualityPolicies_.erase(id);
    viewHistoryAdmissionRejected_.erase(id);
    scopedGpuTimings_.erase(id);
    effectReports_.erase(id);
    adaptivePressure_.erase(id);
    motionViews_.erase(id); // CPU matrix/continuity state + borrowed GPU handles
    viewDimensions_.erase(id); // the shared size cache itself stays resident
    // If the current presentation view was closed, keep its stable ID for
    // compatibility with callers; the next render seeds fresh history.
}

size_t Prisma::retireUnregisteredViews(
        const std::vector<uint64_t>& liveViewIds) {
    const std::set<uint64_t> live(liveViewIds.begin(),liveViewIds.end());
    std::set<uint64_t> tracked;
    const auto append=[&](const auto& map) {
        for (const auto& [id, state]:map) { (void)state; tracked.insert(id); }
    };
    append(exposureViews_);
    append(viewExposureFreeze_);
    append(viewExposureMeterRegions_);
    append(viewManualExposure_);
    append(temporalViews_);
    append(rtViews_);
    append(rtGovernors_);
    append(adaptiveViews_);
    append(viewQualityPolicies_);
    append(viewHistoryAdmissionRejected_);
    append(scopedGpuTimings_);
    append(effectReports_);
    append(adaptivePressure_);
    append(motionViews_);
    append(macroTileHistories_);
    append(macroSurfaceRayGovernors_);
    append(viewMacroFocus_);
    append(macroFocusViews_);
    append(macroBokehViews_);
    append(viewDimensions_);
    append(requestedOutputSizes_);
    size_t count=0;
    for (uint64_t id:tracked) if (!live.contains(id)) {
        retireView(id);
        ++count;
    }
    return count;
}

size_t Prisma::retireUnreferencedSizeCaches() {
    if (!dev_) return 0;
    size_t retiredCount = 0;
    for (auto it = sizes_.begin(); it != sizes_.end();) {
        bool referenced = false;
        for (const auto& [id, dimensions] : viewDimensions_) {
            (void)id;
            if (dimensions.first == it->w && dimensions.second == it->h) {
                referenced = true;
                break;
            }
        }
        if (referenced) { ++it; continue; }
        RetiredSized retired;
        retired.resources = std::move(*it);
        // The current submission token also fences draws already recorded
        // this frame. GPU completion is checked only by the owner collector.
        retired.lastSubmittedFence = dev_->gpuSubmissionFence();
        retiredSizes_.push_back(std::move(retired));
        it = sizes_.erase(it);
        ++retiredCount;
    }
    return retiredCount;
}

void Prisma::collectGpuRetirements() {
    if(dev_)checkGpuDevice(*dev_);
    if (dev_) collectCompletedSizes(dev_->gpuCompletedFence());
}

Prisma::RetirementStats Prisma::retirementStats() const {
    RetirementStats stats;
    stats.activeSizes = sizes_.size();
    stats.retiredSizes = retiredSizes_.size();
    stats.exposureViews = exposureViews_.size();
    stats.motionViews = motionViews_.size();
    stats.temporalViews = temporalViews_.size();
    stats.fencedTextures = retiredTargets_.pendingCount();
    stats.unfencedTextures = unfencedTargets_.size();
    stats.lastGpuCompletedFence = dev_ ? dev_->gpuCompletedFence() : 0;
    auto bytesOf = [this](gfx::TextureHandle h) -> uint64_t {
        if (!dev_ || !h.valid()) return 0;
        gfx::TextureInfo info{};
        if (!dev_->textureInfo(h,info) || info.width <= 0 || info.height <= 0)
            return 0;
        uint64_t bpp = 4;
        switch (info.format) {
            case gfx::PixelFormat::R8: bpp = 1; break;
            case gfx::PixelFormat::RGBA16F: bpp = 8; break;
            case gfx::PixelFormat::RGBA32F: bpp = 16; break;
            case gfx::PixelFormat::Depth: bpp = 4; break;
            default: break;
        }
        return uint64_t(info.width) * uint64_t(info.height) * bpp;
    };
    for (const auto& p : retiredTargets_.pending())
        stats.knownPendingBytes += bytesOf(p.handle);
    for (auto h : unfencedTargets_) stats.knownPendingBytes += bytesOf(h);
    for (const auto& item : retiredSizes_) {
        for (const auto& [role, target] : item.resources.targets) {
            if (target.tex.valid()) {
                if (item.lastSubmittedFence) ++stats.fencedTextures;
                else ++stats.unfencedTextures;
                stats.knownPendingBytes += bytesOf(target.tex);
            }
        }
        for (const auto& [key, handle] : item.resources.depths) {
            if (handle.valid()) {
                if (item.lastSubmittedFence) ++stats.fencedTextures;
                else ++stats.unfencedTextures;
                stats.knownPendingBytes += bytesOf(handle);
            }
        }
        if (item.resources.graphExecutor) {
            const auto gpu = item.resources.graphExecutor->gpuMemoryStats();
            // A sized context is fully retired; even its formerly live graph
            // resources must count toward pending memory until fence completes.
            stats.graphRetiredTextures += gpu.liveTextures + gpu.pendingTextures;
            stats.graphUnknownTextures += gpu.unknownFormatsOrDimensions;
            stats.graphPendingKnownBytes += gpu.liveKnownBytes + gpu.pendingKnownBytes;
            stats.knownPendingBytes += gpu.liveKnownBytes + gpu.pendingKnownBytes;
            if (item.lastSubmittedFence)
                stats.fencedTextures += gpu.liveTextures + gpu.pendingTextures;
            else
                stats.unfencedTextures += gpu.liveTextures + gpu.pendingTextures;
        }
    }
    for (const auto& s : sizes_) {
        if (!s.graphExecutor) continue;
        const auto gpu = s.graphExecutor->gpuMemoryStats();
        stats.graphLiveTextures += gpu.liveTextures;
        stats.graphRetiredTextures += gpu.pendingTextures;
        stats.graphUnknownTextures += gpu.unknownFormatsOrDimensions;
        stats.graphLiveKnownBytes += gpu.liveKnownBytes;
        stats.graphPendingKnownBytes += gpu.pendingKnownBytes;
        stats.knownPendingBytes += gpu.pendingKnownBytes;
    }
    return stats; // known bytes exclude actual driver allocation overhead
}

Prisma::MemoryStats Prisma::memoryStats() const {
    // A read-only, lower-bound estimate for editor diagnostics. No GPU
    // readback/flush. Cached render targets are owned by SIZE, not view ID.
    MemoryStats out;
    struct SizeSample {
        size_t textures = 0, unknown = 0;
        size_t graphLiveTextures = 0, graphPendingTextures = 0;
        uint64_t knownBytes = 0;
        uint64_t graphLiveBytes = 0, graphPendingBytes = 0;
    };
    std::map<std::pair<int,int>, SizeSample> cacheBySize;
    const auto addTexture = [this](gfx::TextureHandle h, uint64_t& bytes,
                                    size_t& count, size_t& unknown) {
        if (!h.valid()) return;
        ++count;
        gfx::TextureInfo info{};
        if (!dev_ || !dev_->gpuHealthy() ||
            !dev_->textureInfo(h,info) || info.width <= 0 || info.height <= 0) {
            ++unknown;
            return;
        }
        uint64_t bpp = 0;
        switch (info.format) {
            case gfx::PixelFormat::R8: bpp = 1; break;
            case gfx::PixelFormat::RGBA8:
            case gfx::PixelFormat::RGBA8_sRGB:
            case gfx::PixelFormat::Depth: bpp = 4; break;
            case gfx::PixelFormat::RGBA16F: bpp = 8; break;
            case gfx::PixelFormat::RGBA32F: bpp = 16; break;
            default: ++unknown; return; // compressed/mip formats not estimated
        }
        bytes += uint64_t(info.width) * uint64_t(info.height) * bpp;
    };
    for (const auto& size : sizes_) {
        SizeSample sample;
        for (const auto& [role, target] : size.targets)
            addTexture(target.tex, sample.knownBytes, sample.textures, sample.unknown);
        for (const auto& [key, depth] : size.depths)
            addTexture(depth, sample.knownBytes, sample.textures, sample.unknown);
        if (size.graphExecutor) {
            const auto gpu = size.graphExecutor->gpuMemoryStats();
            sample.graphLiveTextures = gpu.liveTextures;
            sample.graphPendingTextures = gpu.pendingTextures;
            sample.graphLiveBytes = gpu.liveKnownBytes;
            sample.graphPendingBytes = gpu.pendingKnownBytes;
            sample.knownBytes += gpu.liveKnownBytes;
            sample.textures += gpu.liveTextures;
            sample.unknown += gpu.unknownLiveTextures;
            out.graphPendingKnownBytes += gpu.pendingKnownBytes;
        }
        cacheBySize[{size.w,size.h}] = sample;
        ++out.activeSizeCaches;
        out.liveTextures += sample.textures;
        out.unknownTextures += sample.unknown;
        out.sharedSizeKnownBytes += sample.knownBytes;
        bool referenced = false;
        for (const auto& [id, dimensions] : viewDimensions_)
            if (dimensions.first == size.w && dimensions.second == size.h) {
                referenced = true;
                break;
            }
        if (!referenced) {
            ++out.unreferencedSizeCaches;
            out.unreferencedSizeKnownBytes += sample.knownBytes;
        }
    }
    for (const auto& [id, dimensions] : viewDimensions_) {
        ViewMemoryStats view;
        view.viewId = id;
        view.width = dimensions.first;
        view.height = dimensions.second;
        for (const auto& [otherId, otherDimensions] : viewDimensions_)
            if (otherDimensions == dimensions) ++view.sharedSizeViews;
        if (const auto cache = cacheBySize.find(dimensions);
            cache != cacheBySize.end()) {
            view.sharedTextures = cache->second.textures;
            view.sharedKnownBytes = cache->second.knownBytes;
            view.unknownTextures = cache->second.unknown;
            view.graphLiveKnownBytes = cache->second.graphLiveBytes;
            view.graphPendingKnownBytes = cache->second.graphPendingBytes;
            view.graphLiveTextures = cache->second.graphLiveTextures;
            view.graphPendingTextures = cache->second.graphPendingTextures;
        }
        if (const auto history = exposureViews_.find(id);
            history != exposureViews_.end()) {
            for (const auto& h : history->second.history) {
                size_t unknown = 0;
                addTexture(h, view.ownedHistoryKnownBytes,
                           view.ownedHistoryTextures, unknown);
                view.unknownTextures += unknown;
                out.unknownTextures += unknown;
            }
            out.liveTextures += view.ownedHistoryTextures;
            out.viewHistoryKnownBytes += view.ownedHistoryKnownBytes;
        }
        if(const auto focus=macroFocusViews_.find(id);focus!=macroFocusViews_.end()){
            uint64_t bytes=0;size_t textures=0,unknown=0;
            for(const auto& h:focus->second.history)addTexture(h,bytes,textures,unknown);
            view.ownedHistoryKnownBytes+=bytes;view.ownedHistoryTextures+=textures;
            view.unknownTextures+=unknown;out.unknownTextures+=unknown;
            out.liveTextures+=textures;out.viewHistoryKnownBytes+=bytes;
        }
        if (const auto history = temporalViews_.find(id);
            history != temporalViews_.end()) {
            for (const auto& h : history->second.history) {
                size_t unknown = 0;
                addTexture(h, view.ownedTemporalKnownBytes,
                           view.ownedTemporalTextures, unknown);
                view.unknownTextures += unknown;
                out.unknownTextures += unknown;
            }
            size_t receiverUnknown=0;
            addTexture(history->second.receiverHistory,view.ownedTemporalKnownBytes,
                view.ownedTemporalTextures,receiverUnknown);
            view.unknownTextures+=receiverUnknown;out.unknownTextures+=receiverUnknown;
            out.liveTextures += view.ownedTemporalTextures;
            out.temporalHistoryKnownBytes += view.ownedTemporalKnownBytes;
            out.viewHistoryKnownBytes += view.ownedTemporalKnownBytes;
        }
        out.views.push_back(view);
    }
    // Exposure history can be allocated before a view's successful scene
    // pass is recorded. Include it in totals exactly once, even if the view
    // has no currently attributable size cache.
    for (const auto& [id, history] : exposureViews_) {
        if (viewDimensions_.count(id)) continue;
        for (const auto& h : history.history)
            addTexture(h, out.viewHistoryKnownBytes,
                       out.liveTextures, out.unknownTextures);
    }
    for(const auto& [id,focus]:macroFocusViews_){
        if(viewDimensions_.count(id))continue;
        for(const auto& h:focus.history)addTexture(h,out.viewHistoryKnownBytes,out.liveTextures,out.unknownTextures);
    }
    // Count unattributed camera histories once without repeatedly querying
    // RHI metadata; these may be awaiting the next retireView() call.
    for (const auto& [id, history] : temporalViews_) {
        if (viewDimensions_.count(id)) continue;
        uint64_t bytes=0;
        for (const auto& h : history.history)
            addTexture(h, bytes, out.liveTextures, out.unknownTextures);
        addTexture(history.receiverHistory,bytes,out.liveTextures,out.unknownTextures);
        out.temporalHistoryKnownBytes += bytes;
        out.viewHistoryKnownBytes += bytes;
    }
    addTexture(black_, out.otherLiveKnownBytes,
               out.liveTextures, out.unknownTextures);
    for (const auto& [path, lut] : luts_)
        addTexture(lut.tex, out.otherLiveKnownBytes,
                   out.liveTextures, out.unknownTextures);
    for (const auto& [path, tex] : graphTextures_)
        addTexture(tex, out.otherLiveKnownBytes,
                   out.liveTextures, out.unknownTextures);
    for(const auto& page:macroVirtualTrianglePages_)
        addTexture(page.texture,out.otherLiveKnownBytes,out.liveTextures,out.unknownTextures);
    out.liveKnownBytes = out.sharedSizeKnownBytes +
                         out.viewHistoryKnownBytes + out.otherLiveKnownBytes;
    return out;
}

void Prisma::releaseRetiredSizesAfterGpuIdle() {
    if (!dev_) return;
    // Explicit host guarantee: GPU queue is idle (all render encoders and
    // submissions referencing the archived resources have completed).
    for (auto& item : retiredSizes_) destroySized(item.resources);
    retiredSizes_.clear();
    retiredTargets_.drainAfterGpuIdle(
        [this](gfx::TextureHandle h) { dev_->destroyTexture(h); });
    for (auto h : unfencedTargets_)
        if (h.valid()) dev_->destroyTexture(h);
    unfencedTargets_.clear();
}
void Prisma::shutdown() {
    liveTuning_.reset();liveHdrReleaseRequested_=false;
    compositorInputFence_ = 0;
    clearSceneHdrContributor();
    if (!dev_) return;
    checkGpuDevice(*dev_);
    if (gpuDeviceLease_.device() && !dev_->waitForResourceIdle())
        throw std::runtime_error("Prisma shutdown: GPU retirement barrier failed");
    // Existing host teardown must synchronize the GPU before shutdown.
    // Unlike per-frame resize, shutdown is a full GPU idle safe point.
    fog_.shutdown(*dev_);fogSettings_={};fogScene_.clear();fogMask_={};fogTime_=fogEpoch_=-1;
    sky_.shutdown(*dev_);skySettings_={};skyTime_=skyEpoch_=-1;clearPhysicalSkyAdvection();
    releaseRetiredSizesAfterGpuIdle();
    for (auto& s : sizes_) destroySized(s);
    sizes_.clear();
    for (auto& [id, view] : exposureViews_) {
        for (auto& history : view.history) release(history);
    }
    exposureViews_.clear();
    viewExposureFreeze_.clear();
    viewExposureMeterRegions_.clear();
    viewManualExposure_.clear();
    viewMacroFocus_.clear();
    for(auto& [id,focus]:macroFocusViews_)for(auto& h:focus.history)release(h);
    macroFocusViews_.clear();
    macroBokehViews_.clear();
    for (auto& [id, view] : temporalViews_){
        for (auto& h : view.history) release(h);
        release(view.receiverHistory);
    }
    temporalViews_.clear();
    for (auto& [id, view] : rtViews_) {
        release(view.reflection); release(view.aux);
        for (auto& h : view.history) release(h);
        view.denoise.forEach([&](gfx::TextureHandle& t) { release(t); });
    }
    rtViews_.clear();
    rtGovernors_.clear();
    if (rtTimingSubscriber_) dev_->gpuTimingRouter().unsubscribe(rtTimingSubscriber_);
    rtTimingSubscriber_ = 0;
    rtTimingRequestFrame_.clear();
    rtFrameGpuTimings_.clear();
    rtTimingPending_ = 0;
    if (rtPass_) rtPass_->shutdown();
    rtPass_.reset();
    if (rtDenoise_) rtDenoise_->shutdown();
    rtDenoise_.reset();
    rtFrame_.reset(); rtFrameFresh_ = false;
    adaptiveViews_.clear();
    viewQualityPolicies_.clear();
    viewHistoryAdmissionRejected_.clear();
    scopedGpuTimings_.clear();
    effectReports_.clear();
    adaptivePressure_.clear();
    externalRendererLiveKnownBytes_=externalRendererPendingKnownBytes_=0;
    externalGeometryPoolKnownBytes_=0;
    externalPresentationAssetKnownBytes_=0;
    motionViews_.clear();
    macroTileHistories_.clear();macroSurfaceRayGovernors_.clear();
    viewDimensions_.clear();
    requestedOutputSizes_.clear();
    macroRasterPlan_={};macroRasterSceneReady_=false;
    macroReceiverSceneAdmitted_=false;macroReceiverSceneThrottled_=false;
    macroReceiverSceneFence_=0;macroReceiverSceneSerial_=0;macroReceiverSceneView_=0;
    macroTileCompositionRequested_=false;macroTileCompositionTarget_={};
    for (auto& [p, l] : luts_) release(l.tex);
    luts_.clear();
    for(auto& [path,t]:graphTextures_)release(t);
    graphTextures_.clear();graphPaths_.clear();
    for (auto& [path, t] : images_) release(t);
    images_.clear();
    release(smaaArea_); release(smaaSearch_); smaaFailed_ = false;
    for (auto& [id, view] : dlssViews_) {
        if (externalUpscaler_) externalUpscaler_->releaseView(id);
        release(view.output);
    }
    dlssViews_.clear();
    if (externalUpscaler_) externalUpscaler_->shutdown(*dev_);
    shockwaves_.clear();
    for (int i = 0; i < kProgCount; ++i) {
        if (pipes_[i].valid()) dev_->destroyPipeline(pipes_[i]);
        if (shaders_[i].valid()) dev_->destroyShader(shaders_[i]);
        pipes_[i] = {}; shaders_[i] = {}; failed_[i] = false;
    }
    for (auto& [m, sp] : composites_) { dev_->destroyPipeline(sp.second); dev_->destroyShader(sp.first); }
    composites_.clear();
    compositeFailed_.clear();
    for(auto& [key,sp]:macroPlanarReceiverPrograms_){
        if(sp.second.valid())dev_->destroyPipeline(sp.second);
        if(sp.first.valid())dev_->destroyShader(sp.first);
    }
    macroPlanarReceiverPrograms_.clear();
    for(auto& page:macroVirtualTrianglePages_){release(page.texture);page={};}
    if (triangle_.valid()) dev_->destroyBuffer(triangle_);
    release(black_);
    triangle_ = {};
    underwater_ = {};
    lensWaterViews_.clear();
    dev_ = nullptr;
}

void Prisma::setUnderwater(PrismaUnderwater target,float deltaSeconds) {
    underwater_=advancePrismaUnderwater(underwater_,target,deltaSeconds);
    const auto* effect=settings_.find(PrismaType::LensWater);
    if(!enabled_||!settings_.enabled||!effect||!effect->enabled||quality_<effect->minQuality||effect->get("amount")<=0){lensWaterViews_.erase(viewId_);return;}
    auto found=lensWaterViews_.find(viewId_);
    if(found==lensWaterViews_.end()) {
        if(!target.submerged||lensWaterViews_.size()>=64)return;
        found=lensWaterViews_.emplace(viewId_,PrismaLensWaterState{}).first;
    }
    found->second=advancePrismaLensWater(found->second,target.submerged,deltaSeconds,effect->get("dryTime"));
    if(found->second.wetness<=0)lensWaterViews_.erase(found);
}

size_t Prisma::pendingTargetRetirements() const {
    size_t count=retiredTargets_.pendingCount()+unfencedTargets_.size();
    for(const auto& entry:retiredSizes_)
        count+=entry.resources.targets.size()+entry.resources.depths.size();
    return count;
}

void Prisma::setImageLoader(ImageLoader fn) {
    if(dev_)checkGpuDevice(*dev_);
    // Project reload can happen while the previous frame's LUTs/graph
    // textures remain referenced by GPU commands. Fence-retire them rather
    // than destroying live borrowed inputs as soon as a new loader arrives.
    for (auto& [path,l] : luts_) retireTarget(l.tex);
    for (auto& [path,t] : graphTextures_) retireTarget(t);
    for (auto& [path,t] : images_) retireTarget(t);
    luts_.clear(); graphTextures_.clear(); images_.clear();
    loader_ = std::move(fn);
}

void Prisma::configure(const Json& game, const Json& map, std::vector<std::string>* issues) {
    clearSceneHdrContributor();
    std::vector<std::string> local;
    setSettings(parsePrisma(game, map, issues ? issues : &local));
    fogSettings_={};fogScene_.clear();fogMask_={};fogTime_=fogEpoch_=-1;
    readLocalFog(game,map,fogSettings_,fogScene_,issues?issues:&local);
    skySettings_=parsePhysicalSky(game,map,issues?issues:&local);
    skyEpoch_=-1;skyTime_=-1;clearPhysicalSkyAdvection();
    if (!issues) for (auto& m : local) std::fprintf(stderr, "[postfx] %s\n", m.c_str());
}

void Prisma::setSettings(PrismaSettings s) {
    liveTuning_.reset();releaseLiveHdrReserve();
    compositorInputFence_ = 0;
    // Native/ECS callers may bypass parsePrisma. Normalize all authored
    // numeric/color/bool parameters against the GPU-free catalog before
    // they can be observed by any shader-building or render pass.
    sanitizePrismaSettings(s);
    // New map/project configuration invalidates adaptation across scenes.
    resetAutoExposure();
    resetMotionHistory();
    baseSettings_ = s;
    settings_ = std::move(s);
    effectReports_.clear(); // no stale per-view success from a previous profile
    error_.clear();
}

bool Prisma::prepareLiveHdr(uint64_t publication,uint64_t version,HdrMode mode){
    const auto& t=liveTuning_.hdrTarget();
    if(!t||t->publication!=publication||t->version!=version||t->quality!=quality_||
       !liveTuning_.ready()||!dev_||!dev_->gpuHealthy()||!dev_->canUpdateSharedBuffers()||
       std::getenv("AIVERSE_HDR")||!dev_->supports(gfx::PixelFormat::RGBA16F)||
       !prismaLiveHdrReserveBounded(t->width,t->height)||
       (mode!=HdrMode::On&&mode!=HdrMode::Off&&mode!=HdrMode::Auto))return false;
    const auto dimensions=viewDimensions_.find(t->view);
    if(dimensions==viewDimensions_.end()||dimensions->second!=std::pair<int,int>{t->width,t->height})return false;
    if(!composite(0).valid())return false;
    for(auto& cache:sizes_)if(cache.w==t->width&&cache.h==t->height){
        const auto scene=cache.targets.find(kScene);
        const auto oldFormat=t->hdr?gfx::PixelFormat::RGBA16F:gfx::PixelFormat::RGBA8;
        if(scene==cache.targets.end()||!scene->second.tex.valid()||scene->second.format!=oldFormat||
           !depthFor(cache,t->width,t->height).valid())return false;
        const auto opposite=t->hdr?gfx::PixelFormat::RGBA8:gfx::PixelFormat::RGBA16F;
        auto& alternate=cache.targets[kLiveAlternateScene];
        if(alternate.tex.valid()&&alternate.w==t->width&&alternate.h==t->height&&alternate.format==opposite)return true;
        // Never retire the current scene or publish the candidate until
        // the alternate color allocation has actually succeeded.
        gfx::TextureDesc desc{};
        desc.width=t->width;desc.height=t->height;desc.format=opposite;
        desc.renderTarget=true;desc.filter=gfx::Filter::Linear;desc.label="PRISMA LivePatch alternate scene";
        auto prepared=dev_->createTexture(desc);
        if(!prepared.valid())return false;
        retireTarget(alternate.tex);alternate={prepared,t->width,t->height,opposite};
        liveHdrReleaseRequested_=false;return true;
    }
    return false;
}
bool Prisma::publishLiveHdr(uint64_t publication,uint64_t version,HdrMode mode){
    // Recheck the resident reserve and owner at the publication safe point.
    if(!prepareLiveHdr(publication,version,mode))return false;
    const auto t=*liveTuning_.hdrTarget();
    if(!liveTuning_.publishHdr(publication,version,mode))return false;
    if(hdrAtQuality(mode,quality_,true)){
        const auto size=std::pair<int,int>{t.width,t.height};
        hdrFailedSizes_.erase(std::remove(hdrFailedSizes_.begin(),hdrFailedSizes_.end(),size),hdrFailedSizes_.end());
        hdrFailed_=false;
    }
    return true;
}
bool Prisma::restoreLiveHdr(uint64_t publication,uint64_t version,const PrismaHdrLiveTarget& prior){
    if(!dev_||!dev_->gpuHealthy()||!liveTuning_.restoreHdr(publication,version,prior))return false;
    if(prior.hdr){
        const auto size=std::pair<int,int>{prior.width,prior.height};
        hdrFailedSizes_.erase(std::remove(hdrFailedSizes_.begin(),hdrFailedSizes_.end(),size),hdrFailedSizes_.end());
        hdrFailed_=false;
    }
    return true;
}
bool Prisma::prepareLiveGraph(uint64_t publication,uint64_t version,const Json* graph,
                              const std::shared_ptr<const PrismaCompositor>& compositor){
    const auto& t=liveTuning_.graphTarget();
    if(!t||t->publication!=publication||t->version!=version||!liveTuning_.ready()||
       bool(graph)==bool(compositor)||!dev_||!dev_->gpuHealthy())return false;
    // Candidate failures must not surface as the live view's error.
    const std::string liveError=error_;
    const auto resident=[this](const std::vector<std::string>& paths){
        for(const auto& path:paths){
            const auto it=graphTextures_.find(path);
            if(it==graphTextures_.end()||!it->second.valid())return false;
        }
        return true;
    };
    bool ok=true;
    if(graph){
        const std::string key=graph->dump(-1);
        ok=t->shaderGraph&&composite(t->compositeMask,graph,&key).valid();
        if(ok){const auto paths=graphPaths_.find(key);ok=paths!=graphPaths_.end()&&resident(paths->second);}
    }else{
        ok=t->compositor;
        for(PrismaGraphId i=1;ok&&i<compositor->graph().resources().size();++i)
            if(compositor->graph().resources()[i].external)
                ok=std::binary_search(t->cameraInputs.begin(),t->cameraInputs.end(),compositor->cameraInput(i));
        using Op=PrismaCompositorOp;
        for(const auto& cmd:compositor->commands()){
            if(!ok)break;
            if(cmd.op==Op::ShaderGraph)ok=composite(0,&cmd.shader,&cmd.shaderKey).valid()&&resident(cmd.textures);
            else ok=program(cmd.op==Op::Bright?kPrefilter:cmd.op==Op::Downsample?kDown:cmd.op==Op::Add?kUp:kBlur).valid();
        }
    }
    error_=liveError;
    return ok;
}
bool Prisma::publishLiveGraph(uint64_t publication,uint64_t version,const Json* graph,
                              std::shared_ptr<const PrismaCompositor> compositor){
    // Recheck pipelines and residency at the publication safe point.
    if(!prepareLiveGraph(publication,version,graph,compositor))return false;
    return liveTuning_.publishGraph(publication,version,graph,std::move(compositor));
}
void Prisma::collectLiveHdrReserve(){
    // Rollback refresh must be allowed to swap back to the original
    // color before releasing the reserve. Existing fences own retirement.
    if(!liveHdrReleaseRequested_||liveTuning_.hdrPending())return;
    for(auto& cache:sizes_){
        const auto it=cache.targets.find(kLiveAlternateScene);
        if(it!=cache.targets.end()){retireTarget(it->second.tex);cache.targets.erase(it);}
    }
    liveHdrReleaseRequested_=false;
}
void Prisma::applyCameraVolumes(const PrismaVolumeStack& stack, float3 eye, uint32_t cameraMask) {
    settings_ = stack.resolve(baseSettings_, eye, cameraMask);
    liveTuning_.apply(viewId_,settings_);
}

void Prisma::clearCameraVolumes() {
    // An overlay that leaves no active effect (or quality Off) skips the
    // post chain: still close the stack receipt for this view.
    if (!active()) liveTuning_.completeInactive(viewId_, settings_);
    liveTuning_.endView(); settings_ = baseSettings_;
}

void Prisma::setViewExposureFreeze(uint64_t id, bool freeze) {
    viewExposureFreeze_[id] = freeze;
}
void Prisma::clearViewExposureFreeze(uint64_t id) {
    viewExposureFreeze_.erase(id);
}
void Prisma::setViewExposureMeterRegion(uint64_t id, ExposureMeterRegion r) {
    const auto safe = [](float value,float lo,float hi,float fallback) {
        return std::isfinite(value) ? std::clamp(value,lo,hi) : fallback;
    };
    r.centerX = safe(r.centerX,0.0f,1.0f,0.5f);
    r.centerY = safe(r.centerY,0.0f,1.0f,0.5f);
    r.radius = safe(r.radius,0.01f,1.0f,0.25f);
    r.feather = safe(r.feather,0.001f,0.5f,0.10f);
    r.outsideWeight = safe(r.outsideWeight,0.02f,1.0f,0.05f);
    r.halfWidth = safe(r.halfWidth,0.01f,0.5f,0.25f);
    r.halfHeight = safe(r.halfHeight,0.01f,0.5f,0.25f);
    viewExposureMeterRegions_[id] = r;
}
void Prisma::clearViewExposureMeterRegion(uint64_t id) {
    viewExposureMeterRegions_.erase(id);
}
void Prisma::setViewManualExposure(uint64_t id, bool enabled, float ev) {
    // Clamp on ingress so NaNs and extreme scripted camera values never
    // enter the HDR pre-tone-map composite or destabilize the scene.
    viewManualExposure_[id] = {
        enabled, std::isfinite(ev) ? std::clamp(ev,-12.0f,12.0f) : 0.0f
    };
    if (enabled) resetAutoExposure(id); // force fresh meter on later auto resume
}
void Prisma::clearViewManualExposure(uint64_t id) {
    if (viewManualExposure_.erase(id)) resetAutoExposure(id);
}
void Prisma::setViewDepthOfField(uint64_t id, DepthOfFieldOverride d) {
    // Same bounds as the depthOfField catalog parameters.
    const auto safe = [](float v, float lo, float hi, float fallback) {
        return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
    };
    d.focusDistance = safe(d.focusDistance, 0.05f, 2000.0f, 12.0f);
    d.focusRangeMeters = safe(d.focusRangeMeters, 0.01f, 500.0f, 4.0f);
    d.maxBlur = safe(d.maxBlur, 0.0f, 16.0f, 8.0f);
    viewDepthOfField_[id] = d;
}
void Prisma::clearViewDepthOfField(uint64_t id) { viewDepthOfField_.erase(id); }
bool Prisma::viewDepthOfField(uint64_t id, DepthOfFieldOverride& out) const {
    auto it = viewDepthOfField_.find(id);
    if (it == viewDepthOfField_.end()) return false;
    out = it->second;
    return true;
}

// Allocate everything that an output-size temporal resolve requires BEFORE
// jittering any world geometry. A failed allocation returns the host to the
// original full-resolution camera and disables subpixel jitter for this view.
// No GPU wait and no destruction of in-flight targets occurs here.
bool Prisma::preflightUpscale(int outputW,int outputH,int renderW,int renderH) {
    if (!dev_ || !dev_->gpuHealthy() ||
        !dev_->supports(gfx::PixelFormat::RGBA16F)) return false;
    if (!program(kTemporalResolve).valid() ||
        !program(kMotionVectors).valid() ||
        !composite(0).valid()) return false;
    auto& history=temporalViews_[viewId_];
    if (history.width!=outputW || history.height!=outputH ||
        history.inputWidth!=renderW || history.inputHeight!=renderH) {
        for (auto& handle:history.history) retireTarget(handle);
        retireMacroReceiverHistory(history);
        history.width=outputW;history.height=outputH;
        history.inputWidth=renderW;history.inputHeight=renderH;
        history.current=0;history.valid=false;
    }
    for (auto& handle:history.history) {
        if (handle.valid()) continue;
        gfx::TextureDesc desc{};
        desc.width=outputW;desc.height=outputH;
        desc.format=gfx::PixelFormat::RGBA16F;
        desc.renderTarget=true;
        desc.filter=gfx::Filter::Nearest;
        desc.label="prisma temporal camera history";
        handle=dev_->createTexture(desc);
    }
    // Sized is keyed by internal scene resolution; its scratch depth for
    // output is separately keyed by output dimensions within this cache.
    Sized& cache=sized(renderW,renderH);
    const bool previousHdr=hdrFrame_;
    hdrFrame_=true;
    const auto color=target(cache,kScene,renderW,renderH).tex;
    const auto velocity=target(cache,kMotionVelocity,renderW,renderH).tex;
    hdrFrame_=previousHdr;
    const auto depth=depthFor(cache,renderW,renderH);
    const auto internalScratch=depthFor(cache,renderW,renderH,true);
    const auto outputScratch=depthFor(cache,outputW,outputH,true);
    return history.history[0].valid() && history.history[1].valid() &&
           color.valid() && velocity.valid() && depth.valid() &&
           internalScratch.valid() && outputScratch.valid();
}

void Prisma::acceptViewGpuTiming(uint64_t id,double gpuMs) {
    if (!std::isfinite(gpuMs) || gpuMs<=0.0 || gpuMs>250.0) return;
    auto& row=scopedGpuTimings_[id];
    row.viewId=id;
    row.lastGpuMs=gpuMs;
    row.gpuFenceAtRead=dev_?dev_->gpuCompletedFence():0;
    ++row.sampleSequence; // only a real completed scoped GPU query
}

void Prisma::pollRtFrameTimings(gfx::Device& dev) {
    if (!rtTimingSubscriber_) return;
    auto& router = dev.gpuTimingRouter();
    router.poll(dev);   // the router is the only consumer of takeGpuTimings: other subscribers keep their samples
    for (const auto& t : router.take(rtTimingSubscriber_)) {
        if (rtTimingPending_) --rtTimingPending_;
        if (!t.valid || !std::isfinite(t.milliseconds) || t.milliseconds <= 0.0 || t.milliseconds > 1000.0) continue;
        auto& row = rtFrameGpuTimings_[t.tag];
        row.ms = t.milliseconds;
        ++row.sequence;
    }
}

bool Prisma::requestRtFrameTiming(gfx::Device& dev) {
    auto& router = dev.gpuTimingRouter();
    if (!rtTimingSubscriber_) rtTimingSubscriber_ = router.subscribe();
    if (!rtTimingSubscriber_ || rtTimingPending_ >= 8) return false;
    const uint64_t frame = dev.frameSerial();
    if (frame) {   // one request per view and device frame (a view resolved twice in a frame is timed once)
        auto [it, fresh] = rtTimingRequestFrame_.try_emplace(viewId_, frame);
        if (!fresh && it->second == frame) return false;
        it->second = frame;
    }
    if (!router.request(dev, rtTimingSubscriber_, viewId_)) return false;
    ++rtTimingPending_;
    return true;
}

const Prisma::ViewEffectReport* Prisma::effectReport(uint64_t id) const {
    const auto it = effectReports_.find(id);
    return it == effectReports_.end() ? nullptr : &it->second;
}

std::vector<uint64_t> Prisma::effectReportViewIds() const {
    std::vector<uint64_t> ids;
    ids.reserve(effectReports_.size());
    for (const auto& [id, snapshot] : effectReports_) {
        (void)snapshot;
        ids.push_back(id);
    }
    return ids;
}

std::vector<Prisma::ViewGpuTiming> Prisma::viewGpuTimings() const {
    std::vector<ViewGpuTiming> out;
    out.reserve(scopedGpuTimings_.size());
    for (const auto& [id, row] : scopedGpuTimings_) out.push_back(row);
    return out;
}

// Baseline whole-view supersampling is intentionally opt-in and limited
// to compatible HDR presentation. Do not silently displace any temporal,
// external upscale, graph, depth-dependent or additional scene effect.
bool Prisma::macroRasterCompatible() const {
    if(!dev_||!dev_->gpuHealthy()||!active()||!hdrRequested()||
       quality_!=PrismaQuality::High||settings_.compositor||
       skySettings_.enabled||fogSettings_.enabled||underwater_.blend>0.f||
       canonicalTemporalRequested()||dlssActive()||spatialUpscaleActive())return false;
    const auto backend=dev_->info().backend;
    if(backend!=gfx::Backend::Metal&&backend!=gfx::Backend::Vulkan&&backend!=gfx::Backend::GL33)return false;
    for(const auto* effect:settings_.activeAt(quality_)){
        switch(effect->type){
            case PrismaType::ColorGrade:case PrismaType::Lut:case PrismaType::Posterize:
            case PrismaType::Vignette:case PrismaType::Fade:case PrismaType::Letterbox:
            case PrismaType::Grain: break;
            default:return false;
        }
    }
    return true;
}

bool Prisma::preflightMacroRaster(const macro::RasterSamplingPlan& plan) {
    if(!plan.active()||
       std::find(hdrFailedSizes_.begin(),hdrFailedSizes_.end(),
           std::pair<int,int>{int(plan.renderWidth),int(plan.renderHeight)})!=hdrFailedSizes_.end()||
       !program(kMacroBoxResolve).valid()||!composite(0).valid())return false;
    Sized& cache=sized(int(plan.renderWidth),int(plan.renderHeight));
    const bool previousHdr=hdrFrame_;
    hdrFrame_=true;
    const auto scene=target(cache,kScene,int(plan.renderWidth),int(plan.renderHeight)).tex;
    const auto resolved=target(cache,kMacroRasterColor,int(plan.outputWidth),int(plan.outputHeight)).tex;
    hdrFrame_=previousHdr;
    const auto depth=depthFor(cache,int(plan.renderWidth),int(plan.renderHeight));
    const auto scratch=depthFor(cache,int(plan.outputWidth),int(plan.outputHeight),true);
    const auto exact=[&](gfx::TextureHandle handle,uint32_t w,uint32_t h,gfx::PixelFormat format){
        gfx::TextureInfo info{};
        return handle.valid()&&dev_->textureInfo(handle,info)&&
               info.width==int(w)&&info.height==int(h)&&info.format==format;
    };
    return scene!=resolved&&depth!=scratch&&
        exact(scene,plan.renderWidth,plan.renderHeight,gfx::PixelFormat::RGBA16F)&&
        exact(resolved,plan.outputWidth,plan.outputHeight,gfx::PixelFormat::RGBA16F)&&
        exact(depth,plan.renderWidth,plan.renderHeight,gfx::PixelFormat::Depth)&&
        exact(scratch,plan.outputWidth,plan.outputHeight,gfx::PixelFormat::Depth);
}

std::pair<int,int> Prisma::renderSizeForOutput(int width,int height) {
    macroRasterPlan_={};macroRasterSceneReady_=false;macroRasterView_=viewId_;
    const auto temporal=temporalRenderSizeForOutput(width,height);
    width=std::max(1,width);
    height=std::max(1,height);
    if (temporal.first!=width || temporal.second!=height) return temporal;
    // The canonical temporal resolve owns the output size whenever it runs
    // (even 1:1 with jitter); the spatial / external upscalers yield to it.
    if (canonicalTemporalRequested()) {
        if (auto it=dlssViews_.find(viewId_); it!=dlssViews_.end()) it->second.jitterActive=false;
        return temporal;
    }
    if (width<64 || height<64 || !dev_ || !dev_->gpuHealthy()) return temporal;
    if (dlssActive()) {
        const PrismaEffect* e=settings_.find(PrismaType::Dlss);
        const auto size=prismaScaledRenderSize(width,height,e->get("renderScale"));
        auto& view=dlssViews_[viewId_];
        if (view.outputWidth!=width || view.outputHeight!=height ||
            view.renderWidth!=size.first || view.renderHeight!=size.second) view.valid=false;
        view.outputWidth=width;view.outputHeight=height;
        view.renderWidth=size.first;view.renderHeight=size.second;
        return size;
    }
    if (auto it=dlssViews_.find(viewId_); it!=dlssViews_.end()) it->second.jitterActive=false;
    if (spatialUpscaleActive())
        return prismaScaledRenderSize(width,height,settings_.find(PrismaType::Fsr)->get("renderScale"));
    const uint32_t rate=macroRasterRequested_?macroRasterRequested_:
        macro::rasterSamplingRateFromString(std::getenv("AIVERSE_MACRO_SSAA"));
    if(rate>1&&macroRasterCompatible()){
        macro::RasterSamplingPlan plan;
        if(macro::planRasterSampling(uint32_t(width),uint32_t(height),rate,macroRasterBudget_,plan)){
            if(!plan.active()||preflightMacroRaster(plan)){
                macroRasterPlan_=plan;
                return {int(plan.renderWidth),int(plan.renderHeight)};
            }
        }
    }
    return temporal;
}

std::pair<int,int> Prisma::temporalRenderSizeForOutput(int width,int height) {
    width=std::max(1,width);
    height=std::max(1,height);
    requestedOutputSizes_[viewId_]={width,height};
    viewHistoryAdmissionRejected_.erase(viewId_);
    auto previous=temporalViews_.find(viewId_);
    if (previous!=temporalViews_.end()) previous->second.preflightRejected=false;
    if (width<64 || height<64 || !dev_ || !dev_->gpuHealthy() ||
        !enabled_ || !settings_.enabled ||
        quality_!=PrismaQuality::High || !hdrRequested()) {
        adaptiveViews_.erase(viewId_);
        adaptivePressure_.erase(viewId_);
        return {width,height};
    }
    const auto* effect=settings_.find(PrismaType::TemporalResolve);
    const bool temporal=prismaOptIn("AIVERSE_PRISMA_TEMPORAL");
    const char* upscale=std::getenv("AIVERSE_PRISMA_UPSCALE");
    const char* jitter=std::getenv("AIVERSE_PRISMA_JITTER");
    // History quotas must protect normal 1:1 temporal resolve too; Stage 42
    // can accumulate without jitter and without temporal upscaling.
    const bool temporalActive=effect && effect->enabled &&
        int(quality_)>=int(effect->minQuality) &&
        temporal && effect->get("historyWeight")>0;
    if (!temporalActive) {
        adaptiveViews_.erase(viewId_);
        adaptivePressure_.erase(viewId_);
        return {width,height};
    }
    const auto policyIt=viewQualityPolicies_.find(viewId_);
    const ViewQualityPolicy policy=policyIt==viewQualityPolicies_.end()
        ? ViewQualityPolicy{} : policyIt->second;
    const uint64_t historyBytes=uint64_t(width)*uint64_t(height)*16u;
    if (policy.maxTemporalHistoryMiB &&
        historyBytes>uint64_t(policy.maxTemporalHistoryMiB)*1024u*1024u) {
        viewHistoryAdmissionRejected_[viewId_]=true;
        if (auto history=temporalViews_.find(viewId_);
            history!=temporalViews_.end()) {
            history->second.valid=false;
            history->second.preflightRejected=true;
            for (auto& handle:history->second.history) retireTarget(handle);
            retireMacroReceiverHistory(history->second);
        }
        adaptiveViews_.erase(viewId_);
        adaptivePressure_.erase(viewId_);
        return {width,height};
    }
    const bool jitterRequested=jitter && std::strcmp(jitter,"1")==0 &&
        effect->get("jitterPixels")>0;
    const bool upscaleRequested=jitterRequested && upscale &&
        std::strcmp(upscale,"1")==0;
    // Scene jitter needs a history/velocity pipeline even when renderScale
    // is native 1:1. Preflight before Renderer3D::beginScene so a failed
    // allocation never produces an unresolvable jittered frame.
    if (!upscaleRequested) {
        adaptiveViews_.erase(viewId_);
        adaptivePressure_.erase(viewId_);
        if (jitterRequested) {
            auto& history=temporalViews_[viewId_];
            if (history.preflightCooldown) {
                --history.preflightCooldown;
                history.preflightRejected=true;
            } else if (!preflightUpscale(width,height,width,height)) {
                history.valid=false;
                history.preflightRejected=true;
                history.preflightCooldown=60;
            }
        }
        return {width,height};
    }
    const float ceiling=PrismaAdaptiveResolution::quantize(
        std::clamp(effect->get("renderScale"),0.5f,1.0f));
    float scale=ceiling;
    const char* adaptiveFlag=std::getenv("AIVERSE_PRISMA_ADAPTIVE");
    const bool adaptiveRequested=adaptiveFlag &&
        std::strcmp(adaptiveFlag,"1")==0 &&
        effect->get("adaptiveResolution")>0.5f;
    if (adaptiveRequested) {
        auto& adaptive=adaptiveViews_[viewId_];
        // Only what Prisma can actually enumerate counts toward this
        // threshold: once-counted resident caches, per-camera histories,
        // and pending fence-retired resources. Not total physical VRAM.
        const auto saturatingAdd=[](uint64_t a,uint64_t b) {
            constexpr uint64_t maximum=std::numeric_limits<uint64_t>::max();
            return a>maximum-b?maximum:a+b;
        };
        const uint64_t liveBytes=saturatingAdd(
            saturatingAdd(
                saturatingAdd(memoryStats().liveKnownBytes,
                              externalRendererLiveKnownBytes_),
                externalGeometryPoolKnownBytes_),
            externalPresentationAssetKnownBytes_);
        const uint64_t pendingBytes=saturatingAdd(
            retirementStats().knownPendingBytes,externalRendererPendingKnownBytes_);
        const uint64_t knownBytes=saturatingAdd(liveBytes,pendingBytes);
        const uint64_t memoryLimit=uint64_t(
            std::clamp(effect->get("maxPrismaMemoryMiB"),32.0f,4096.0f))
            * uint64_t(1024*1024);
        const bool memoryPressure=knownBytes>memoryLimit;
        // Prefer completed, bounded Metal-counter/GL33 viewport GPU
        // queries. Where scoped GPU samples are unavailable or stale, the
        // backend whole-frame timer remains a distinct fallback, NEVER
        // mislabeled as per-view. No CPU/FPS timing is synthesized.
        const auto scoped=scopedGpuTimings_.find(viewId_);
        const uint64_t completedFence=dev_->gpuCompletedFence();
        const bool scopedValid=scoped!=scopedGpuTimings_.end() &&
            scoped->second.sampleSequence>0 &&
            // Stale/closed tab GPU samples must not prevent a later
            // whole-frame fallback; no extrapolation from old queries.
            (completedFence==0 || scoped->second.gpuFenceAtRead==0 ||
             (completedFence>=scoped->second.gpuFenceAtRead &&
              completedFence-scoped->second.gpuFenceAtRead<=8));
        const double gpuMs=scopedValid ? scoped->second.lastGpuMs :
            dev_->gpuFrameMs();
        const uint64_t sampleToken=scopedValid ?
            scoped->second.sampleSequence : completedFence;
        adaptive.observe(gpuMs,sampleToken,
            effect->get("targetGpuMs"),effect->get("minRenderScale"),
            ceiling,memoryPressure,scopedValid,policy.priority);
        adaptivePressure_[viewId_]={
            knownBytes,memoryLimit,memoryPressure,scopedValid,gpuMs};
        scale=adaptive.scale;
    } else {
        adaptiveViews_.erase(viewId_);
        adaptivePressure_.erase(viewId_);
    }
    if (scale>=0.999f) {
        // Adaptive may recover to 1:1 but the camera still jitters.
        // Guarantee output history and motion targets before beginScene.
        auto& history=temporalViews_[viewId_];
        if (history.preflightCooldown) {
            --history.preflightCooldown;
            history.preflightRejected=true;
        } else if (!preflightUpscale(width,height,width,height)) {
            history.valid=false;
            history.preflightRejected=true;
            history.preflightCooldown=60;
        }
        return {width,height};
    }
    const int renderW=std::clamp(int(std::lround(double(width)*scale)),32,width);
    const int renderH=std::clamp(int(std::lround(double(height)*scale)),32,height);
    auto& history=temporalViews_[viewId_];
    // Avoid hammering unsupported VRAM allocation every frame. A successful
    // preflight clears the cooldown immediately.
    if (history.preflightCooldown>0) {
        --history.preflightCooldown;
        history.preflightRejected=true;
        return {width,height};
    }
    if (!preflightUpscale(width,height,renderW,renderH)) {
        history.preflightRejected=true;
        history.valid=false;
        history.preflightCooldown=60;
        if (error_.empty()) error_="PRISMA upscale preflight: missing GPU targets; using full-resolution unjittered fallback";
        return {width,height};
    }
    history.preflightRejected=false;
    history.preflightCooldown=0;
    return {renderW,renderH};
}

// Stage 43: projection-only Halton jitter. Keep the caller's unjittered camera
// for selection, UI and gameplay. History tracks per-view jitter in stable
// unflipped UV coordinates; this helper performs no GPU work.
Camera Prisma::jitteredCamera(Camera camera, int width, int height) {
    if (width <= 0 || height <= 0) return camera;
    const auto* effect = settings_.find(PrismaType::TemporalResolve);
    const bool temporal = prismaOptIn("AIVERSE_PRISMA_TEMPORAL");
    const char* jitter = std::getenv("AIVERSE_PRISMA_JITTER");
    bool eligible = dev_ && dev_->gpuHealthy() &&
        enabled_ && settings_.enabled &&
        quality_ == PrismaQuality::High && hdrRequested() &&
        temporal &&
        jitter && std::strcmp(jitter,"1") == 0 &&
        effect && effect->enabled && int(quality_) >= int(effect->minQuality) &&
        effect->get("historyWeight") > 0 && effect->get("jitterPixels") > 0 &&
        camera.jitter.x == 0 && camera.jitter.y == 0 &&
        viewHistoryAdmissionRejected_.count(viewId_)==0 &&
        (temporalViews_.find(viewId_)==temporalViews_.end() ||
         !temporalViews_.at(viewId_).preflightRejected);
    // Shader compilation can fail on a backend. Never jitter the scene
    // if there is no temporal reconstruction shader to undo it.
    if (eligible && !program(kTemporalResolve).valid()) eligible=false;
    if (!eligible && dlssActive() && program(kMotionVectors).valid() &&
        camera.jitter.x == 0 && camera.jitter.y == 0) {
        // External temporal upscaler (DLSS): it owns the history, Prisma only
        // jitters the projection (Halton 2,3 with 8 phases) and reports it.
        auto& view = dlssViews_[viewId_];
        const auto haltonDlss=[](uint32_t index,uint32_t base) {
            float result=0.0f, factor=1.0f;
            while (index>0) { factor/=float(base); result+=factor*float(index%base); index/=base; }
            return result;
        };
        const uint32_t index=uint32_t((view.jitterSequence++ % 8u)+1u);
        view.jitterPixelsX=haltonDlss(index,2)-0.5f;
        view.jitterPixelsY=haltonDlss(index,3)-0.5f;
        view.jitterActive=true;
        camera.jitter={2.0f*view.jitterPixelsX/float(width),2.0f*view.jitterPixelsY/float(height)};
        return camera;
    }
    if (auto it=dlssViews_.find(viewId_); it!=dlssViews_.end()) it->second.jitterActive=false;
    if (!eligible) {
        if (auto it=temporalViews_.find(viewId_); it!=temporalViews_.end()) {
            if (it->second.jitterActive) it->second.valid=false;
            it->second.currentJitterUv={};
            it->second.jitterActive=false;
        }
        return camera;
    }
    auto& state = temporalViews_[viewId_];
    const float amplitude = std::clamp(effect->get("jitterPixels"),0.0f,0.5f);
    // Projection discontinuities invalidate both color and object-velocity
    // history, even when camera world position itself has not moved.
    const bool projectionChanged = state.projectionKnown &&
        (state.previousOrtho != camera.ortho ||
         std::abs(state.previousFovY-camera.fovY)>0.002f ||
         std::abs(state.previousNear-camera.zNear)>0.0001f ||
         std::abs(state.previousFar-camera.zFar)>0.01f);
    if (projectionChanged) resetMotionHistory(viewId_);
    if (projectionChanged || !state.jitterActive ||
        std::abs(state.lastJitterPixels-amplitude)>1e-6f) {
        state.valid=false;
        state.jitterSequence=0;
        state.previousJitterUv={};
    }
    state.projectionKnown=true;
    state.previousOrtho=camera.ortho;
    state.previousFovY=camera.fovY;
    state.previousNear=camera.zNear;
    state.previousFar=camera.zFar;
    const auto halton=[](uint32_t index,uint32_t base) {
        float result=0.0f, factor=1.0f;
        while (index>0) { factor/=float(base); result+=factor*float(index%base); index/=base; }
        return result;
    };
    const uint32_t index=uint32_t((state.jitterSequence++ % 8u)+1u);
    const float pixelX=(halton(index,2)-0.5f)*2.0f*amplitude;
    const float pixelY=(halton(index,3)-0.5f)*2.0f*amplitude;
    camera.jitter={2.0f*pixelX/float(width),2.0f*pixelY/float(height)};
    state.currentJitterUv={camera.jitter.x*0.5f,camera.jitter.y*0.5f};
    state.jitterActive=true;
    state.lastJitterPixels=amplitude;
    return camera;
}

bool Prisma::supportsLegacyLocalSurfaceLighting()const {
    // Pre-frame admission cannot rely on last frame's negotiated HDR.
    if(!active())return false;
    for(const auto* e:settings_.activeAt(quality_)){
        switch(e->type){
            case PrismaType::MotionBlur:case PrismaType::TemporalResolve:
            case PrismaType::Dlss:case PrismaType::ScreenSpaceReflections:
            case PrismaType::RayTracedReflections:return false;
            default:break;
        }
    }
    return true;
}
bool Prisma::supportsStaticSurfaceHistory()const {
    // Canonical camera reconstruction from scene depth. External temporal
    // upscalers are not part of this initial contract.
    return dev_&&dev_->gpuHealthy()&&active()&&hdrRequested()&&!dlssActive();
}

bool Prisma::acceptStaticSurfaceHistory(std::span<const StaticSurfaceHistoryKey> keys,bool complete){
    if(keys.empty()&&complete&&motionViews_.find(viewId_)==motionViews_.end())return false;
    auto& view=motionViews_[viewId_];
    if(!view.staticSurfaces.accept(keys,complete))return false;
    view.valid=false;++view.cutEpoch;
    view.objectVelocity={};view.reactiveMask={};
    if(auto it=temporalViews_.find(viewId_);it!=temporalViews_.end())it->second.valid=false;
    if(auto it=dlssViews_.find(viewId_);it!=dlssViews_.end())it->second.valid=false;
    macroTileHistories_.erase(viewId_);
    // Not a camera teleport: exposure remains owned by the normal meter.
    return true;
}

bool Prisma::wantsObjectMotionVectors() const {
    if (!enabled_ || !settings_.enabled || !hdrFrame_) return false;
    const auto activeEffect = [this](PrismaType type, const char* flag) {
        const PrismaEffect* effect = settings_.find(type);
        return effect && effect->enabled &&
            int(quality_) >= int(effect->minQuality) && prismaOptIn(flag);
    };
    const bool blur = activeEffect(PrismaType::MotionBlur, "AIVERSE_PRISMA_MOTION_BLUR") &&
        settings_.find(PrismaType::MotionBlur)->get("intensity") > 0 &&
        settings_.find(PrismaType::MotionBlur)->get("maxPixels") > 0;
    const bool temporal = activeEffect(PrismaType::TemporalResolve, "AIVERSE_PRISMA_TEMPORAL") &&
        settings_.find(PrismaType::TemporalResolve)->get("historyWeight") > 0;
    return blur || temporal;
}
uint64_t Prisma::objectMotionEpoch(uint64_t id) const {
    const auto it = motionViews_.find(id);
    return it == motionViews_.end() ? 1 : it->second.cutEpoch;
}

bool Prisma::objectMotionContext(uint64_t& id, mat4& previous) const {
    id = viewId_;
    if (!wantsObjectMotionVectors()) return false;
    const auto found = motionViews_.find(viewId_);
    if (found == motionViews_.end() || !found->second.valid) return false;
    previous = found->second.previousViewProj;
    return true;
}
void Prisma::acceptObjectMotionVectors(gfx::TextureHandle texture) {
    setObjectMotionVectors(viewId_, texture);
}
void Prisma::acceptObjectMotionVectors(MotionTextureInput input) {
    setObjectMotionVectors(viewId_, input);
}
void Prisma::setObjectMotionVectors(uint64_t id, gfx::TextureHandle texture) {
    motionViews_[id].objectVelocity = MotionTextureInput::legacy(texture);
}
void Prisma::setObjectMotionVectors(uint64_t id, MotionTextureInput input) {
    motionViews_[id].objectVelocity = input;
}
void Prisma::setMotionReactiveMask(uint64_t id, gfx::TextureHandle texture) {
    motionViews_[id].reactiveMask = MotionTextureInput::legacy(texture);
}
void Prisma::setMotionReactiveMask(uint64_t id, MotionTextureInput input) {
    motionViews_[id].reactiveMask = input;
}
void Prisma::acceptMotionReactiveMask(gfx::TextureHandle texture) {
    setMotionReactiveMask(viewId_, texture);
}
void Prisma::acceptMotionReactiveMask(MotionTextureInput input) {
    setMotionReactiveMask(viewId_, input);
}
macro::ScreenTileHistory* Prisma::macroTileHistory() {
    constexpr size_t maxViews=16;
    if(!macroTileCompositionTarget_.valid())return nullptr;
    const auto sample=scopedGpuTimings_.find(viewId_);
    const uint64_t sequence=sample==scopedGpuTimings_.end()?0:sample->second.sampleSequence;
    auto it=macroTileHistories_.find(viewId_);
    if(it==macroTileHistories_.end()){
        if(macroTileHistories_.size()>=maxViews)return nullptr;
        it=macroTileHistories_.try_emplace(viewId_).first;
        it->second.replayGovernor().reset(sequence);
    }
    // Consume the existing view timing owner; do not begin a nested
    // query or drain another component's GPU timing queue.
    if(dev_)it->second.replayGovernor().observe(dev_->frameSerial(),sequence,
        sample==scopedGpuTimings_.end()?0.0:sample->second.lastGpuMs,
        sample==scopedGpuTimings_.end()?0:sample->second.gpuFenceAtRead,
        dev_->gpuCompletedFence());
    return &it->second;
}

macro::SurfaceRayBudgetLimits Prisma::macroSurfaceRayBudgetLimits(
        uint64_t sites,uint32_t width,uint32_t height,bool adaptive){
    constexpr size_t maxViews=16;
    const auto fixed=macro::fixedSurfaceRayLimits(sites);
    if(!adaptive||!fixed.sites||!width||!height||!dev_||!dev_->gpuHealthy()){
        macroSurfaceRayGovernors_.erase(viewId_);return fixed;
    }
    auto it=macroSurfaceRayGovernors_.find(viewId_);
    if(it==macroSurfaceRayGovernors_.end()){
        if(macroSurfaceRayGovernors_.size()>=maxViews)return fixed;
        it=macroSurfaceRayGovernors_.try_emplace(viewId_).first;
    }
    // Same host-owned, completed scope as tile and bokeh governors; never
    // drain a timing queue, issue a nested query or use frame/FPS timing.
    const auto sample=scopedGpuTimings_.find(viewId_);
    const bool present=sample!=scopedGpuTimings_.end();
    return it->second.observe(width,height,fixed.sites,dev_->frameSerial(),
        present?sample->second.sampleSequence:0,present?sample->second.lastGpuMs:0.,
        present?sample->second.gpuFenceAtRead:0,dev_->gpuCompletedFence());
}

void Prisma::resetMotionHistory(uint64_t id) {
    macroTileHistories_.erase(id);macroSurfaceRayGovernors_.erase(id);
    macroBokehViews_.erase(id);
    if(auto it=macroFocusViews_.find(id);it!=macroFocusViews_.end())it->second.valid=false;
    // Epoch is created even if the camera has not rendered before; this
    // prevents a renderer's prior transform history from surviving a cut.
    auto& view = motionViews_[id];
    view.valid = false;
    ++view.cutEpoch;
    view.objectVelocity = {};
    view.reactiveMask = {};
    if (auto it = temporalViews_.find(id); it != temporalViews_.end()){
        it->second.valid=false;it->second.receiverValid=false;it->second.receiverSources.clear();
        it->second.receiverNativeJitterGrid=false;it->second.planarBudget={};
    }
    // A host-reported camera cut invalidates exposure as well as velocity:
    // preserve its allocated 1x1 history but do not reuse old luminance.
    resetAutoExposure(id);
}
void Prisma::resetMotionHistory() {
    macroTileHistories_.clear();macroSurfaceRayGovernors_.clear();
    macroBokehViews_.clear();
    for(auto& [id,focus]:macroFocusViews_)focus.valid=false;
    for (auto& [id, view] : motionViews_) {
        view.valid = false;
        ++view.cutEpoch;
        view.objectVelocity = {};
        view.reactiveMask = {};
    }
    for (auto& [id, view] : temporalViews_) {
        view.valid=false;view.receiverValid=false;view.receiverSources.clear();view.receiverNativeJitterGrid=false;
        view.planarBudget={};
    }
    resetAutoExposure(); // all-camera cut/profile transition
}

void Prisma::resetAutoExposure() {
    for (auto& [id, view] : exposureViews_) {
        view.valid = false;
        view.time = 0;
    }
}
void Prisma::resetAutoExposure(uint64_t id) {
    auto it = exposureViews_.find(id);
    if (it != exposureViews_.end()) {
        it->second.valid = false;
        it->second.time = 0;
    }
}

Prisma::RuntimeCapabilities Prisma::runtimeCapabilities() const {
    RuntimeCapabilities out;
    out.deviceHealthy=dev_ && dev_->gpuHealthy() && enabled_ && settings_.enabled;
    out.hdrFormatSupported=dev_ && dev_->supports(gfx::PixelFormat::RGBA16F);
    out.hdrAuthoredRequested=hdrModeWithEnv(settings_.hdr)!=HdrMode::Off;
    out.hdrRequested=hdrRequested();
    out.hdrEffectiveLastFrame=hdrFrame_ && stats_.width>0 && sceneReady_;
    const auto* effect=settings_.find(PrismaType::TemporalResolve);
    const bool temporal=prismaOptIn("AIVERSE_PRISMA_TEMPORAL");
    const char* jitter=std::getenv("AIVERSE_PRISMA_JITTER");
    const char* upscale=std::getenv("AIVERSE_PRISMA_UPSCALE");
    const char* adaptive=std::getenv("AIVERSE_PRISMA_ADAPTIVE");
    out.temporalRequested=effect && effect->enabled &&
        temporal && effect->get("historyWeight")>0;
    out.temporalPipelinePrepared=pipes_[kTemporalResolve].valid();
    out.velocityPipelinePrepared=pipes_[kMotionVectors].valid();
    out.temporalResolvedLastFrame=stats_.temporalResolved;
    out.jitterRequested=out.temporalRequested && jitter &&
        std::strcmp(jitter,"1")==0 && effect->get("jitterPixels")>0;
    out.jitterAppliedLastFrame=stats_.temporalJittered;
    out.upscaleRequested=out.jitterRequested && upscale &&
        std::strcmp(upscale,"1")==0 &&
        effect->get("renderScale")<0.999f;
    out.upscaleAppliedLastFrame=stats_.temporalUpscaled;
    out.adaptiveRequested=out.upscaleRequested && adaptive &&
        std::strcmp(adaptive,"1")==0 &&
        effect->get("adaptiveResolution")>0.5f;
    if (const auto sample=scopedGpuTimings_.find(viewId_);
        sample!=scopedGpuTimings_.end() && sample->second.sampleSequence) {
        const uint64_t completed=dev_?dev_->gpuCompletedFence():0;
        out.scopedGpuSampleAvailable=completed==0 ||
            sample->second.gpuFenceAtRead==0 ||
            (completed>=sample->second.gpuFenceAtRead &&
             completed-sample->second.gpuFenceAtRead<=8);
    }
    out.reactiveLastFrame=stats_.reactiveUsed;
    if (!dev_) out.fallbackReason="GPU device absent";
    else if (!dev_->gpuHealthy()) out.fallbackReason="GPU device lost";
    else if (!enabled_ || !settings_.enabled) out.fallbackReason="Prisma disabled";
    else if (!out.hdrFormatSupported) out.fallbackReason="RGBA16F unavailable";
    else if (hdrFailed_)
        out.fallbackReason=hdrFailedError_.empty() ?
            std::string("HDR target allocation failed") :
            "HDR target allocation failed: "+hdrFailedError_;
    else if (!out.hdrRequested) out.fallbackReason="HDR disabled or tier insufficient";
    else if (out.temporalRequested && quality_!=PrismaQuality::High)
        out.fallbackReason="Temporal HDR requires High quality";
    else if (out.temporalRequested && !out.temporalPipelinePrepared)
        out.fallbackReason="Temporal Resolve GPU pipeline unavailable";
    else if (out.jitterRequested && !out.velocityPipelinePrepared)
        out.fallbackReason="Motion-vector GPU pipeline unavailable";
    else if (viewHistoryAdmissionRejected_.count(viewId_))
        out.fallbackReason="Temporal history admission limit exceeded";
    else if (auto history=temporalViews_.find(viewId_);
             history!=temporalViews_.end() && history->second.preflightRejected)
        out.fallbackReason="Temporal target preflight failed";
    else if (!error_.empty()) out.fallbackReason=error_;
    return out;
}

bool Prisma::canonicalTemporalRequested() const {
    const auto report=runtimeCapabilities();
    // Ownership is selected by authored intent, not by the success of a
    // lazily compiled shader. Even if the canonical shader is unavailable,
    // starting legacy TAA would create a competing history unexpectedly.
    return report.deviceHealthy && report.hdrRequested &&
        quality_==PrismaQuality::High && report.temporalRequested;
}

bool Prisma::hdrRequested() const {
    if (!dev_ || hdrFailed_ || !enabled_ || !settings_.enabled || quality_ <= PrismaQuality::Low || !dev_->supports(gfx::PixelFormat::RGBA16F)) return false;
    return hdrAtQuality(hdrModeWithEnv(settings_.hdr), quality_, dev_->supports(gfx::PixelFormat::RGBA16F));
}

HdrMode Prisma::hdrModeWithEnv(HdrMode authored) {
    if (const char* e = std::getenv("AIVERSE_HDR")) {
        const std::string v = e;
        if (v == "off" || v == "0") return HdrMode::Off;
        if (v == "on" || v == "1") return HdrMode::On;
        if (v == "auto") return HdrMode::Auto;
    }
    return authored;
}

bool Prisma::active() const {
    return dev_ && triangle_.valid() && enabled_ && settings_.enabled &&
        quality_!=PrismaQuality::Off &&
        (hdrRequested() || settings_.anyActive(quality_) || underwater_.blend>0.001f);
}

Prisma::Sized& Prisma::sized(int w, int h) {
    ++frame_; // ONLY LRU ordering, NEVER a proxy for GPU completion
    if (dev_) collectCompletedSizes(dev_->gpuCompletedFence());
    for (auto& s : sizes_)
        if (s.w == w && s.h == h) {
            s.lastUse = frame_;
            return s;
        }
    if (sizes_.size() >= 3) {
        auto it = std::min_element(sizes_.begin(), sizes_.end(),
            [](const Sized& a, const Sized& b) {
                return a.lastUse < b.lastUse;
            });
        // Save the complete viewport context, including its graph pool.
        // A fence for the CURRENT GPU frame safely covers this older view's
        // last use on the same graphics queue; no token means quarantine.
        RetiredSized retired;
        retired.resources = std::move(*it);
        retired.lastSubmittedFence = dev_ ? dev_->gpuSubmissionFence() : 0;
        retiredSizes_.push_back(std::move(retired));
        sizes_.erase(it);
    }
    sizes_.reserve(3);
    sizes_.emplace_back();
    Sized& s = sizes_.back();
    s.w = w; s.h = h; s.lastUse = frame_;
    return s;
}

Prisma::Target& Prisma::target(Sized& s, int role, int w, int h,bool compactReceiver) {
    w = std::max(w, 1); h = std::max(h, 1);
    Target& t = s.targets[role];
    const auto format = role==kMacroReceiverMetadata?
        (compactReceiver?gfx::PixelFormat::RGBA16F:gfx::PixelFormat::RGBA32F):
        hdrFrame_ || (role>=kBloomDown&&role<kTilt0&&bloomLight_&&dev_->supports(gfx::PixelFormat::RGBA16F)) ?
            gfx::PixelFormat::RGBA16F : gfx::PixelFormat::RGBA8;   // a glow as light fades below what 8 bits can hold
    if (t.tex.valid() && t.w == w && t.h == h && t.format == format) return t;
    if(role==kScene){
        auto it=s.targets.find(kLiveAlternateScene);
        if(it!=s.targets.end()&&it->second.tex.valid()&&it->second.w==w&&it->second.h==h&&it->second.format==format){
            std::swap(t,it->second);return t;
        }
    }
    retireTarget(t.tex); // HDR/size switches can overlap previous GPU frames
    gfx::TextureDesc td;
    td.width = w; td.height = h;
    td.renderTarget = true;
    td.filter = role == kMotionVelocity || role == kMacroReceiverMetadata ?
        gfx::Filter::Nearest : gfx::Filter::Linear;
    td.label = role==kMacroReceiverMetadata?"MACRO current receiver metadata":"postfx target";
    td.format = format; t.format = format;
    t.macroStorageAttempted=false;t.macroStorage=false;
    t.tex = dev_->createTexture(td);
    t.w = w; t.h = h;
    return t;
}

gfx::TextureHandle Prisma::depthFor(Sized& s, int w, int h, bool scratch) {
    const uint64_t key = (uint64_t(uint32_t(w)) << 32) | uint32_t(h) |
                         (scratch ? (uint64_t(1) << 63) : 0);
    auto it = s.depths.find(key);
    if (it != s.depths.end()) return it->second;
    gfx::TextureDesc td;
    td.width = w; td.height = h;
    td.format = gfx::PixelFormat::Depth;
    td.renderTarget = true;
    td.filter = gfx::Filter::Nearest;
    td.label = "postfx depth";
    return s.depths[key] = dev_->createTexture(td);
}

gfx::TextureHandle Prisma::macroVirtualTrianglePage(const std::shared_ptr<const macro::SurfaceRayTrianglePatch>& proof,
        float4& info,bool& reused){
    info={};reused=false;
    if(!dev_||!proof||!dev_->gpuHealthy()||!dev_->supports(gfx::PixelFormat::RGBA32F)||
       !dev_->gpuSubmissionFence()||dev_->maxFragmentTextureSlots()<8)return {};
    const uint64_t fence=dev_->gpuSubmissionFence(),completed=dev_->gpuCompletedFence();
    MacroVirtualTrianglePage* slot=nullptr;
    for(auto& entry:macroVirtualTrianglePages_){
        if(entry.texture.valid()){
            const auto held=entry.proof.lock();
            if(held==proof&&!held.owner_before(proof)&&!proof.owner_before(held)){
                gfx::TextureInfo ti{};
                if(!dev_->textureInfo(entry.texture,ti)||ti.format!=gfx::PixelFormat::RGBA32F||
                   ti.width!=int(entry.info.z)||ti.height!=int(entry.info.w))return {};
                entry.lastUseFence=fence;info=entry.info;reused=true;return entry.texture;
            }
        }
        if(!entry.texture.valid()){
            if(!slot||slot->texture.valid())slot=&entry;
        }else if(entry.lastUseFence&&completed>=entry.lastUseFence&&
                 (!slot||(slot->texture.valid()&&entry.lastUseFence<slot->lastUseFence)))slot=&entry;
    }
    if(!slot)return {};
    macro::SurfaceRayVirtualPage packed;
    if(!macro::packSurfaceRayVirtualPage(*proof,packed))return {};
    release(slot->texture);*slot={};
    gfx::TextureDesc td;td.width=int(packed.info.z);td.height=int(packed.info.w);
    td.format=gfx::PixelFormat::RGBA32F;td.filter=gfx::Filter::Nearest;td.data=packed.texels.data();
    td.label="MACRO immutable triangle BVH page";
    slot->texture=dev_->createTexture(td);slot->lastUseFence=fence;
    gfx::TextureInfo ti{};
    if(!slot->texture.valid()||!dev_->gpuHealthy()||!dev_->textureInfo(slot->texture,ti)||ti.format!=td.format||
       ti.width!=td.width||ti.height!=td.height)return {};
    slot->proof=proof;slot->info=packed.info;info=slot->info;return slot->texture;
}
gfx::PipelineHandle Prisma::macroPlanarReceiverProgram(const macro::SurfaceRayProgram& p,
        const macro::SurfaceRayProgram* second,bool triangle,bool largeTriangle,bool virtualTriangle){
    if((second&&triangle)||((largeTriangle||virtualTriangle)&&!triangle)||(largeTriangle&&virtualTriangle))return {};
    const auto bytesNeeded=virtualTriangle?sizeof(VirtualTriangleReceiverTemporalUniforms):
        largeTriangle?sizeof(LargeTriangleReceiverTemporalUniforms):
        triangle?sizeof(TriangleReceiverTemporalUniforms):
        second?sizeof(DualPlanarReceiverTemporalUniforms):sizeof(PlanarReceiverTemporalUniforms);
    if(!dev_||dev_->maxUniformBytes()<bytesNeeded||dev_->maxFragmentTextureSlots()<(virtualTriangle?8:7)||!dev_->gpuHealthy())return {};
    auto key=p.specializationKey();
    if(triangle)key=std::string(virtualTriangle?"MACRO_VIRTUAL128_V1":largeTriangle?"MACRO_TRIANGLE16_V1":"MACRO_TRIANGLE2_V1")+key;
    if(second){
        // Binary length prefix makes the tuple exact, not a hash or a
        // concatenation with ambiguous boundaries. Distinct from v2 single.
        std::string dual="MACRO_PAIR2_V1";
        const uint32_t bytes=uint32_t(key.size());
        for(uint32_t i=0;i<4;++i)dual.push_back(char((bytes>>(8*i))&255u));
        dual+=key;dual+=second->specializationKey();key=std::move(dual);
    }
    if(const auto found=macroPlanarReceiverPrograms_.find(key);found!=macroPlanarReceiverPrograms_.end())
        return found->second.second;
    size_t variants=0;
    for(const auto& [name,ignored]:macroPlanarReceiverPrograms_){
        (void)ignored;variants+=name.starts_with("MACRO_VIRTUAL128_V1")==virtualTriangle;
    }
    if(variants>=(virtualTriangle?macro::maxSurfaceRayVirtualPrograms:macro::maxSurfaceRayPlanarResolvePrograms))return {};
    // Memoize failures as well: no unbounded per-frame compilation retry.
    auto& result=macroPlanarReceiverPrograms_[key];
    try{
        std::vector<std::string> names;
        for(const auto* name:kTemporalFields)names.emplace_back(name);
        prisma::appendMacroReceiverFields(names,largeTriangle?uint32_t(macro::maxSurfaceRayTriangleLargeMappingRows):
            macro::maxTemporalReceiverSources);
        macro::appendSurfaceRayPlanarResolveFields(names);
        if(second)macro::appendSurfaceRayPlanarResolveFields(names,true);
        if(virtualTriangle)names.emplace_back("triVirtualInfo");
        else if(largeTriangle)macro::appendSurfaceRayTriangleLargeFields(names);
        else if(triangle)macro::appendSurfaceRayTriangleResolveFields(names);
        std::vector<const char*> fields;fields.reserve(names.size());
        for(const auto& name:names)fields.push_back(name.c_str());
        const auto body=virtualTriangle?prisma::macroTriangleVirtualReceiverResolveBody():
            largeTriangle?prisma::macroTriangleLargeReceiverResolveBody():
            triangle?prisma::macroTriangleReceiverResolveBody():prisma::macroPlanarReceiverResolveBody(second!=nullptr);
        if(body.empty())return {};
        const auto graph=macro::surfaceRayPairShaderFunctions(p);
        const auto common=std::string(prisma::kTemporalResolveHelpers)+prisma::kMacroReceiverHelpers;
        auto glsl=common+texture_graph::gpu::materializedGlsl(graph)+prisma::kMacroPlanarResolveHelpers;
        // Both independent roots and the four history taps share one compiled
        // tracer. Inlining the specialized graph at every site can spend
        // minutes in the Metal compiler before displaying the first frame.
        auto msl=std::string("\n#pragma clang fp reassociate(off) contract(off)\n"
            "#define AIVERSE_PAIRED_RAY_FRAGMENT 1\n"
            "#define sqrt(x) metal::precise::sqrt(x)\n")+
            common+graph+prisma::kMacroPlanarResolveHelpers;
        if(second){
            const auto next=prisma::macroPlanarSecondGraph(*second);
            if(next.empty())return {};
            const auto helpers=prisma::macroPlanarSecondSymbols(prisma::kMacroPlanarResolveHelpers);
            glsl+=texture_graph::gpu::materializedGlsl(next)+helpers;
            msl+=next+helpers;
        }
        if(triangle){glsl+=prisma::kMacroTriangleResolveHelpers;msl+=prisma::kMacroTriangleResolveHelpers;}
        if(largeTriangle){glsl+=prisma::kMacroTriangleLargeResolveHelpers;msl+=prisma::kMacroTriangleLargeResolveHelpers;}
        if(virtualTriangle){glsl+=prisma::kMacroTriangleVirtualResolveHelpers;msl+=prisma::kMacroTriangleVirtualResolveHelpers;}
        const Built b=buildProgram(fields.data(),fields.size(),virtualTriangle?255u:127u,"",
            glsl.c_str(),body.c_str(),1u<<3,msl.c_str());
        if(b.vs.size()+b.fs.size()+b.msl.size()>macro::maxSurfaceRayPlanarResolveSourceBytes)return {};
        gfx::ShaderDesc sd;
        sd.glslVertex=b.vs.c_str();sd.glslFragment=b.fs.c_str();sd.msl=b.msl.c_str();
        sd.textureSlots=virtualTriangle?8:7;sd.uniformSlots=1;sd.linearTarget=true;
        sd.label=virtualTriangle?"PRISMA paired virtual triangle graph history":largeTriangle?"PRISMA paired large triangle graph history":
            triangle?"PRISMA paired triangle graph history":"PRISMA paired planar graph history";
        const auto shader=dev_->createShader(sd);
        if(!shader.valid())return {};
        gfx::PipelineDesc pd;
        pd.shader=shader;pd.attrs[0]={0,gfx::VertexFormat::Float2,0};
        pd.attrCount=1;pd.stride=8;pd.indexType=gfx::IndexType::None;pd.cull=gfx::CullMode::None;
        pd.depthTest=false;pd.depthWrite=false;pd.colorFormat=gfx::PixelFormat::RGBA16F;pd.label=sd.label;
        const auto pipe=dev_->createPipeline(pd);
        if(!pipe.valid()){dev_->destroyShader(shader);return {};}
        result={shader,pipe};return pipe;
    }catch(...){return {};}
}

gfx::PipelineHandle Prisma::program(Prog p) {
    if (pipes_[p].valid() || failed_[p]) return pipes_[p];
    if(p==kMacroFocus||p==kMacroFocusMeter){
        const bool meter=p==kMacroFocusMeter;
        const std::string helpers=std::string(prisma::kMacroFocusHelpers)+
            (meter?"":prisma::kMacroFocusDiskTable);
        Built b=buildProgram(kMacroFocusFields,6,7u,"",
            helpers.c_str(),meter?prisma::kMacroFocusMeter:prisma::kMacroFocusFar,1u<<1);
        gfx::ShaderDesc sd;
        sd.glslVertex=b.vs.c_str();sd.glslFragment=b.fs.c_str();sd.msl=b.msl.c_str();
        sd.textureSlots=3;sd.uniformSlots=1;sd.linearTarget=true;
        sd.label=meter?"PRISMA MACRO autofocus meter":"PRISMA MACRO far defocus";
        shaders_[p]=dev_->createShader(sd);
        if(!shaders_[p].valid()){failed_[p]=true;return {};}
        gfx::PipelineDesc pd;
        pd.shader=shaders_[p];pd.attrs[0]={0,gfx::VertexFormat::Float2,0};
        pd.attrCount=1;pd.stride=8;pd.indexType=gfx::IndexType::None;pd.cull=gfx::CullMode::None;
        pd.depthTest=false;pd.depthWrite=false;
        pd.colorFormat=meter?gfx::PixelFormat::RGBA32F:gfx::PixelFormat::RGBA16F;pd.label=sd.label;
        pipes_[p]=dev_->createPipeline(pd);
        if(!pipes_[p].valid())failed_[p]=true;
        return pipes_[p];
    }
    if(p==kMacroReceiverResolve||p==kMacroReceiverStore){
        const bool resolve=p==kMacroReceiverResolve;
        std::vector<std::string> names;
        for(const auto* name:kTemporalFields)names.emplace_back(name);
        if(resolve)prisma::appendMacroReceiverFields(names);
        std::vector<const char*> fields;fields.reserve(names.size());
        for(const auto& name:names)fields.push_back(name.c_str());
        const auto body=resolve?prisma::macroReceiverResolveBody():prisma::macroReceiverStoreBody();
        if(body.empty()){failed_[p]=true;return {};}
        const std::string helpers=std::string(resolve?prisma::kTemporalResolveHelpers:"")+
            prisma::kMacroReceiverHelpers;
        // Slots 3/5: actual depth and current raw owner metadata; slot 6
        // previous validated owner/depth. Store samples only slots 3/5.
        Built b=buildProgram(fields.data(),fields.size(),resolve?127u:40u,"",
            helpers.c_str(),body.c_str(),1u<<3);
        gfx::ShaderDesc sd;
        sd.glslVertex=b.vs.c_str();sd.glslFragment=b.fs.c_str();sd.msl=b.msl.c_str();
        sd.textureSlots=resolve?7:6;sd.uniformSlots=1;sd.linearTarget=true;
        sd.label=resolve?"PRISMA receiver-aware temporal resolve":"PRISMA verified receiver history store";
        shaders_[p]=dev_->createShader(sd);
        if(!shaders_[p].valid()){failed_[p]=true;return {};}
        gfx::PipelineDesc pd;
        pd.shader=shaders_[p];pd.attrs[0]={0,gfx::VertexFormat::Float2,0};
        pd.attrCount=1;pd.stride=8;pd.indexType=gfx::IndexType::None;pd.cull=gfx::CullMode::None;
        pd.depthTest=false;pd.depthWrite=false;
        pd.colorFormat=gfx::PixelFormat::RGBA16F;pd.label=sd.label;
        pipes_[p]=dev_->createPipeline(pd);
        if(!pipes_[p].valid())failed_[p]=true;
        return pipes_[p];
    }
    if (p >= kAo) {
        // PrismaShadersExtra.h passes: one shared uniform block (ExtraU).
        struct XDef { const char* body; const char* helpers; uint32_t tex; uint32_t depth; const char* label; };
        static const XDef xdefs[kProgCount - kAo] = {
            {prisma::kAo, nullptr, 1, 1, "prisma ambient occlusion"},
            {prisma::kAoApply, prisma::kAoApplyHelpers, 7, 4, "prisma ambient occlusion apply"},
            {prisma::kSsr, prisma::kSsrHelpers, 3, 2, "prisma screen-space reflections"},
            {prisma::kFlareGhost, prisma::kFlareHelpers, 1, 0, "prisma lens flare ghosts"},
            {prisma::kSmaaEdge, nullptr, 1, 0, "prisma smaa edges"},
            {prisma::kSmaaWeight, prisma::kSmaaWeightHelpers, 7, 0, "prisma smaa weights"},
            {prisma::kSmaaBlend, nullptr, 3, 0, "prisma smaa blend"},
            {prisma::kFsrEasu, prisma::kFsrHelpers, 1, 0, "prisma fsr easu"},
            {prisma::kFsrRcas, nullptr, 1, 0, "prisma fsr rcas"},
            {prisma::kHistogram, nullptr, 1, 0, "prisma exposure histogram"},
            {prisma::kHistogramResolve, nullptr, 1, 0, "prisma exposure histogram percentiles"},
            // Body derived from the kSsr entry at build time (SurfaceGBuffer.h): tex2 = surface G-buffer.
            {nullptr, nullptr, 7, 2, "prisma screen-space reflections (surface G-buffer)"},
            // RT reflections (RtReflectionComposite.h): SSR hit (derived from kSsrGbuffer), temporal, composite.
            {nullptr, nullptr, 7, 2, "prisma SSR hit (RT reflections hybrid)"},
            {rtrefl::kRtTemporal, nullptr, 7, 4, "prisma RT reflection temporal"},
            {rtrefl::kRtComposite, nullptr, 127, 32, "prisma RT reflection composite"},
            {prisma::kMacroBoxResolve, nullptr, 1, 0, "prisma MACRO raster box resolve"},
        };
        XDef d = xdefs[p - kAo];
        std::string extraHelpers;
        static const std::string ssrGbufferBody = gbuffer::prismaSsrBody(xdefs[kSsr - kAo].body);
        static const std::string ssrHitBody = rtrefl::ssrHitBody(ssrGbufferBody);
        if (p == kSsrHit) {
            const XDef& depthSsr = xdefs[kSsr - kAo];
            if (ssrHitBody.empty()) {
                failed_[p] = true;
                error_ = "prisma SSR hit variant: kSsr anchors missing";
                return {};
            }
            d.body = ssrHitBody.c_str();
            extraHelpers = std::string(depthSsr.helpers ? depthSsr.helpers : "") + gbuffer::kPrismaHelpers;
            d.helpers = extraHelpers.c_str();
        }
        if (p == kSsrGbuffer) {
            const XDef& depthSsr = xdefs[kSsr - kAo];
            if (ssrGbufferBody.empty()) {
                failed_[p] = true;
                error_ = "prisma SSR surface G-buffer variant: kSsr anchors missing";
                return {};
            }
            d.body = ssrGbufferBody.c_str();
            extraHelpers = std::string(depthSsr.helpers ? depthSsr.helpers : "") + gbuffer::kPrismaHelpers;
            d.helpers = extraHelpers.c_str();
        }
        const std::string helpers = std::string(prisma::kExtraHelpers) + (d.helpers ? d.helpers : "");
        Built b = buildProgram(kExtraFields, sizeof(kExtraFields) / sizeof(kExtraFields[0]), d.tex, "",
                               helpers.c_str(), d.body, d.depth);
        gfx::ShaderDesc sd;
        sd.glslVertex = b.vs.c_str(); sd.glslFragment = b.fs.c_str(); sd.msl = b.msl.c_str();
        int slots = 0;
        for (int t = 0; t < 14; ++t) if (d.tex & (1u << t)) slots = t + 1;
        sd.textureSlots = slots;
        sd.uniformSlots = 1; sd.label = d.label;
        shaders_[p] = dev_->createShader(sd);
        if (!shaders_[p].valid()) {
            failed_[p] = true;
            error_ = std::string(d.label) + ": " + dev_->lastError();
            std::fprintf(stderr, "[postfx] %s\n", error_.c_str());
            return {};
        }
        gfx::PipelineDesc pd;
        pd.shader = shaders_[p];
        pd.attrs[0] = {0, gfx::VertexFormat::Float2, 0};
        pd.attrCount = 1;
        pd.stride = 8;
        pd.indexType = gfx::IndexType::None;
        pd.cull = gfx::CullMode::None;
        pd.depthTest = false; pd.depthWrite = false;
        pd.label = d.label;
        pipes_[p] = dev_->createPipeline(pd);
        if (!pipes_[p].valid()) failed_[p] = true;
        return pipes_[p];
    }
    struct Def { const char* body; const char* helpers; uint32_t tex; const char* label; };
    static const Def defs[kAo] = {
        {prisma::kPrefilter, nullptr, 1, "postfx prefilter"},
        {prisma::kDown, nullptr, 1, "postfx down"},
        {prisma::kUp, nullptr, 3, "postfx up"},
        {prisma::kBlur, nullptr, 1, "postfx blur"},
        {prisma::kShaftsPre, nullptr, 1, "postfx shafts mask"},
        {prisma::kShafts, nullptr, 1, "postfx shafts"},
        {prisma::kFxaa, prisma::kFxaaHelpers, 1, "postfx fxaa"},
        {prisma::kDepthOfField, nullptr, 3, "prisma depth of field"},
        {prisma::kExposureLog, nullptr, 1, "prisma exposure luminance"},
        {prisma::kExposureReduce, nullptr, 1, "prisma exposure reduce"},
        {prisma::kExposureAdapt, nullptr, 3, "prisma exposure adapt"},
        {prisma::kMotionVectors, nullptr, 7, "prisma camera motion vectors"},
        {prisma::kMotionBlur, prisma::kMotionBlurHelpers, 15, "prisma shutter motion blur"},
        {prisma::kTemporalResolve, prisma::kTemporalResolveHelpers, 31, "prisma HDR temporal resolve"},
    };
    const Def& d = defs[int(p)];
    const uint32_t sampledDepth = p == kMotionVectors || p == kDepthOfField
        ? (1u << 1) : (p == kMotionBlur ? (1u << 2) :
            (p == kTemporalResolve ? (1u << 3) : 0u));
    Built b = p == kTemporalResolve
        ? buildProgram(kTemporalFields, 13, d.tex, "", d.helpers, d.body, sampledDepth)
        : p == kMotionVectors
            ? buildProgram(kMotionFields, 11, d.tex, "", d.helpers, d.body, sampledDepth)
        : p == kMotionBlur
            ? buildProgram(kMotionBlurFields, 5, d.tex, "", d.helpers, d.body, sampledDepth)
            : p == kExposureLog
            ? buildProgram(kExposureMeterFields, 5, d.tex, "", d.helpers, d.body, sampledDepth)
            : p == kDepthOfField
            ? buildProgram(kDepthOfFieldFields, 4, d.tex, "",
                prisma::kDepthOfFieldHelpers, d.body, sampledDepth)
            : buildProgram(kSimpleFields, 3, d.tex, "", d.helpers, d.body, sampledDepth);
    gfx::ShaderDesc sd;
    sd.glslVertex = b.vs.c_str(); sd.glslFragment = b.fs.c_str(); sd.msl = b.msl.c_str();
    sd.textureSlots = p == kTemporalResolve ? 5 :
        (p == kMotionBlur ? 4 : (p == kMotionVectors ? 3 : 2));
    sd.uniformSlots = 1; sd.label = d.label;
    shaders_[p] = dev_->createShader(sd);
    if (!shaders_[p].valid()) {
        failed_[p] = true;
        error_ = std::string(d.label) + ": " + dev_->lastError();
        std::fprintf(stderr, "[postfx] %s\n", error_.c_str());
        return {};
    }
    gfx::PipelineDesc pd;
    pd.shader = shaders_[p];
    pd.attrs[0] = {0, gfx::VertexFormat::Float2, 0};
    pd.attrCount = 1;
    pd.stride = 8;
    pd.indexType = gfx::IndexType::None;
    pd.cull = gfx::CullMode::None;
    pd.depthTest = false; pd.depthWrite = false;
    pd.label = d.label;
    pipes_[p] = dev_->createPipeline(pd);
    if (!pipes_[p].valid()) failed_[p] = true;
    return pipes_[p];
}

gfx::PipelineHandle Prisma::composite(uint32_t mask, const Json* graphData,
                                      const std::string* graphKey) {
    const std::string graphText = graphData ?
        (graphKey ? *graphKey : graphData->dump(-1)) : std::string();
    const std::string key = std::to_string(mask) + graphText;
    if (auto it = composites_.find(key); it != composites_.end()) return it->second.second;
    if (compositeFailed_.count(key)) return {};
    std::string defines;
    for (size_t i = 0; i < sizeof(kPfNames)/sizeof(kPfNames[0]); ++i) if (mask & (1u << i)) defines += std::string("#define ") + kPfNames[i] + " 1\n";
    uint32_t tex = 1;
    if (mask & kPfUnderwaterDepth) {
        tex |= 1u << 5;
        defines += "#define PF_DEPTH_SAMPLE(p) TEX5(p).r\n";
    }
    if (mask & kPfBloom) tex |= 2;
    if (mask & kPfTilt) tex |= 4;
    if (mask & kPfShafts) tex |= 8;
    if (mask & kPfLut) tex |= 16;
    if (mask & kPfFlare) tex |= 1u << 10;
    if (mask & kPfDirtTex) tex |= 1u << 11;
    if (mask & kPfStreaks) tex |= 1u << 12;
    if (mask & kPfHalation) tex |= 1u << 13;
    std::string body = prisma::kComposite;
    graph::Program graphProgram;
    if (graphData) {
        try {
            graphProgram=graph::compile(*graphData,"postfx");
            graphPaths_[graphText]=graphProgram.textures;
            const std::string marker="    RETURN(vec4(clamp(col, vec3(0.0), vec3(1.0)), 1.0));";
            std::string macros="\n#define SG_SAMPLE(uv) TEX0(TUV(uv))\n#define SG_SCENE(uv) vec4(pfDisplay(TEX0(TUV(uv)).rgb, filt), 1.0)\n";
            for(size_t i=0;i<graphProgram.textures.size();++i) {
                const auto slot=std::to_string(5+i);tex|=1u<<(5+i);
                macros+="#define SG_TEXTURE"+std::to_string(i)+"(uv) TEX"+slot+"(uv)\n";
            }
            body.replace(body.find(marker),marker.size(),macros+"vec2 sg_uv=s,sg_screen=s;vec4 sg_input=vec4(col,1.0);float sg_time=graphFrame.x;\n// SG_CODE\nRETURN("+graphProgram.outputs.at("color")+");\n");
        }catch(const std::exception& ex){error_=ex.what();compositeFailed_[key]=true;return {};}
    }
    const auto layout = PrismaCompositeTextureLayout::plan(
        graphProgram.textures.size(), (mask & kPfAutoExposure) != 0);
    if (!layout.valid) {
        error_ = "postfx composite: Shader Graph exceeds four independent textures";
        compositeFailed_[key] = true;
        return {};
    }
    if (mask & kPfAutoExposure) {
        tex |= (1u << layout.exposureSlot);
        if (layout.exposureSlot == 9)
            defines += "#define PF_AUTO_EXPOSURE_SLOT9 1\n";
    }
    Built b=buildProgram(kCompositeFields,int(sizeof(kCompositeFields)/sizeof(kCompositeFields[0])),tex,defines,prisma::kCompositeHelpers,body.c_str(),
        (mask & kPfUnderwaterDepth) ? (1u << 5) : 0);
    if(graphData) {
        auto at=b.fs.find("// SG_CODE");b.fs.replace(at,10,graphProgram.glsl);
        if constexpr (kBuildPrismaMsl) {
            at=b.msl.find("// SG_CODE");b.msl.replace(at,10,graphProgram.msl);
        }
    }
    gfx::ShaderDesc sd;
    sd.glslVertex = b.vs.c_str(); sd.glslFragment = b.fs.c_str(); sd.msl = b.msl.c_str();
    sd.textureSlots = std::max(layout.textureSlots, (mask & kPfUnderwaterDepth) ? 6 : 0);
    for (int t = 10; t < 14; ++t) if (tex & (1u << t)) sd.textureSlots = std::max(sd.textureSlots, t + 1);
    sd.uniformSlots = 1; sd.label = "postfx composite";
    gfx::ShaderHandle sh = dev_->createShader(sd);
    if (!sh.valid()) {
        compositeFailed_[key] = true;
        error_ = "postfx composite: " + dev_->lastError();
        std::fprintf(stderr, "[postfx] %s\n", error_.c_str());
        return {};
    }
    gfx::PipelineDesc pd;
    pd.shader = sh;
    pd.attrs[0] = {0, gfx::VertexFormat::Float2, 0};
    pd.attrCount = 1;
    pd.stride = 8;
    pd.indexType = gfx::IndexType::None;
    pd.cull = gfx::CullMode::None;
    pd.depthTest = false; pd.depthWrite = false;
    pd.label = "postfx composite";
    gfx::PipelineHandle p = dev_->createPipeline(pd);
    if (!p.valid()) { dev_->destroyShader(sh); compositeFailed_[key] = true; return {}; }
    composites_[key] = {sh, p};
    return p;
}

const Prisma::Lut* Prisma::lut(const std::string& path) {
    auto it = luts_.find(path);
    if (it != luts_.end()) return it->second.failed ? nullptr : &it->second;
    Lut& l = luts_[path];
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    if (!loader_ || !loader_(path, w, h, rgba)) {
        l.failed = true;
        error_ = "postfx LUT: cannot read image '" + path + "'";
        std::fprintf(stderr, "[postfx] %s\n", error_.c_str());
        return nullptr;
    }
    if (h < 2 || w != h * h || rgba.size() < size_t(w) * size_t(h) * 4) {
        l.failed = true;
        error_ = "postfx LUT: invalid strip dimensions for '" + path +
                 "' (expected N^2 x N, e.g. 256x16)";
        std::fprintf(stderr, "[postfx] %s (got %dx%d)\n", error_.c_str(), w, h);
        return nullptr;
    }
    gfx::TextureDesc td;
    td.width = w; td.height = h; td.data = rgba.data();
    td.filter = gfx::Filter::Linear;
    td.label = "postfx lut";
    l.tex = dev_->createTexture(td);
    l.n = h;
    if (!l.tex.valid()) {
        l.failed = true;
        error_ = "postfx LUT: GPU upload failed for '" + path + "': " +
                 dev_->lastError();
        return nullptr;
    }
    return &l;
}

gfx::TextureHandle Prisma::graphTexture(const std::string& path) {
    auto it=graphTextures_.find(path);if(it!=graphTextures_.end()){if(it->second.valid())return it->second;error_="shader graph: cannot load texture '"+path+"'";return black_;}
    int w=0,h=0;std::vector<uint8_t> bytes;
    if(!loader_ || !loader_(path,w,h,bytes) || w<=0 || h<=0 || bytes.size()<size_t(w)*size_t(h)*4) {
        error_="shader graph: cannot load texture '"+path+"'";graphTextures_[path]={};return black_;
    }
    gfx::TextureDesc td;td.width=w;td.height=h;td.data=bytes.data();td.filter=gfx::Filter::Linear;
    auto texture=dev_->createTexture(td);
    if (!texture.valid()) {
        // Negative-cache failed GPU uploads just like failed image
        // decodes. Retrying them on every frame would stall the
        // render loop; setImageLoader() clears this cache explicitly.
        graphTextures_[path] = {};
        error_ = "shader graph: GPU texture upload failed for '" + path +
                 "': " + dev_->lastError();
        return black_;
    }
    graphTextures_[path]=texture;return texture;
}

// ---- 2026-11-22 effect support -------------------------------------------------------
void Prisma::setShockwaves(uint64_t viewId, std::vector<PrismaShockwave> waves) {
    waves.erase(std::remove_if(waves.begin(), waves.end(), [](const PrismaShockwave& w) {
        return !std::isfinite(w.position.x) || !std::isfinite(w.position.y) || !std::isfinite(w.position.z) ||
               !std::isfinite(w.radius) || !std::isfinite(w.strength) || w.radius <= 0.0f || w.strength <= 0.0f;
    }), waves.end());
    std::stable_sort(waves.begin(), waves.end(),
        [](const PrismaShockwave& a, const PrismaShockwave& b) { return a.strength > b.strength; });
    if (waves.size() > 4) waves.resize(4);
    if (waves.empty()) shockwaves_.erase(viewId);
    else shockwaves_[viewId] = std::move(waves);
}

void Prisma::setExternalUpscaler(std::shared_ptr<PrismaExternalUpscaler> upscaler) {
    if (externalUpscaler_ == upscaler) return;
    for (auto& [id, view] : dlssViews_) {
        if (externalUpscaler_) externalUpscaler_->releaseView(id);
        retireTarget(view.output);
    }
    dlssViews_.clear();
    externalUpscaler_ = std::move(upscaler);
}

bool Prisma::dlssActive(std::string* reason) const {
    const PrismaEffect* e = settings_.find(PrismaType::Dlss);
    auto refuse = [&](const char* r) { if (reason) *reason = r; return false; };
    if (!e || !e->enabled) return refuse("not authored");
    if (!enabled_ || !settings_.enabled || quality_ == PrismaQuality::Off) return refuse("Prisma disabled");
    if (int(quality_) < int(e->minQuality)) return refuse("below effect minimum quality tier");
    if (!hdrRequested()) return refuse("requires linear HDR output");
    if (!externalUpscaler_) return refuse("no external upscaler registered (NVIDIA NGX SDK not configured: AIVERSE_DLSS_SDK_DIR)");
    if (!dev_) return refuse("no GPU device");
    std::string why;
    if (!externalUpscaler_->supported(*dev_, why)) { if (reason) *reason = why.empty() ? "external upscaler unsupported on this device" : why; return false; }
    return true;
}

bool Prisma::spatialUpscaleActive() const {
    const PrismaEffect* e = settings_.find(PrismaType::Fsr);
    return e && e->enabled && enabled_ && settings_.enabled && quality_ != PrismaQuality::Off &&
           int(quality_) >= int(e->minQuality) && e->get("renderScale") < 0.999f;
}

Prisma::Target Prisma::ldrTarget(Sized& s, int role, int w, int h) {
    // Post-composite chain (SMAA, FSR) is display-referred RGBA8 even in HDR frames.
    const bool hdr = hdrFrame_;
    hdrFrame_ = false;
    Target t = target(s, role, w, h);
    hdrFrame_ = hdr;
    return t;
}

gfx::TextureHandle Prisma::imageTexture(const std::string& path) {
    if (path.empty()) return {};
    if (auto it = images_.find(path); it != images_.end()) return it->second;
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    gfx::TextureHandle t;
    if (loader_ && loader_(path, w, h, rgba) && w > 0 && h > 0 && rgba.size() >= size_t(w) * size_t(h) * 4) {
        gfx::TextureDesc td;
        td.width = w; td.height = h; td.data = rgba.data();
        td.filter = gfx::Filter::Linear;
        td.label = "prisma lens dirt";
        t = dev_->createTexture(td);
    }
    if (!t.valid()) {
        error_ = "lensFlare: cannot load dirt texture '" + path + "'";
        std::fprintf(stderr, "[postfx] %s\n", error_.c_str());
    }
    images_[path] = t;   // negative cache; setImageLoader() clears it
    return t;
}

bool Prisma::smaaTextures() {
    if (smaaArea_.valid() && smaaSearch_.valid()) return true;
    if (smaaFailed_ || !dev_) return false;
    // AreaTex is RG8 and SearchTex R8 (third_party/smaa); expand to RGBA8, rows as stored
    // (both are sampled in texture space only, so no orientation fix-up is needed).
    std::vector<uint8_t> area(size_t(AREATEX_WIDTH) * AREATEX_HEIGHT * 4);
    for (size_t i = 0; i < size_t(AREATEX_WIDTH) * AREATEX_HEIGHT; ++i) {
        area[i * 4 + 0] = areaTexBytes[i * 2 + 0];
        area[i * 4 + 1] = areaTexBytes[i * 2 + 1];
        area[i * 4 + 2] = 0; area[i * 4 + 3] = 255;
    }
    std::vector<uint8_t> search(size_t(SEARCHTEX_WIDTH) * SEARCHTEX_HEIGHT * 4);
    for (size_t i = 0; i < size_t(SEARCHTEX_WIDTH) * SEARCHTEX_HEIGHT; ++i) {
        search[i * 4 + 0] = searchTexBytes[i];
        search[i * 4 + 1] = search[i * 4 + 2] = 0; search[i * 4 + 3] = 255;
    }
    gfx::TextureDesc a;
    a.width = AREATEX_WIDTH; a.height = AREATEX_HEIGHT; a.data = area.data();
    a.filter = gfx::Filter::Linear; a.label = "prisma smaa area";
    smaaArea_ = dev_->createTexture(a);
    gfx::TextureDesc b;
    b.width = SEARCHTEX_WIDTH; b.height = SEARCHTEX_HEIGHT; b.data = search.data();
    b.filter = gfx::Filter::Nearest; b.label = "prisma smaa search";
    smaaSearch_ = dev_->createTexture(b);
    if (!smaaArea_.valid() || !smaaSearch_.valid()) {
        release(smaaArea_); release(smaaSearch_);
        smaaFailed_ = true;
        error_ = "smaa: lookup texture upload failed: " + dev_->lastError();
        return false;
    }
    return true;
}

bool Prisma::wantsRayTracedReflections() const {
    if (!dev_ || !enabled_ || !settings_.enabled || !dev_->info().rayTracing || !dev_->textureTableCaps().supported) return false;
    if (!hdrRequested()) return false;
    // Device tier ceiling Off (weak mobile GPU): no TLAS, no specular G-buffer, SSR / raster as without the effect.
    if (gfx::rayTracingTierFor(dev_->info().name, true, true) == gfx::RayTracingTier::Off) return false;
    for (const PrismaEffect* e : settings_.activeAt(quality_))
        if (e->type == PrismaType::RayTracedReflections && e->get("intensity") > 0) return true;
    return false;
}

void Prisma::acceptRayTracing(const RtFrameResources& frame) {
    if (!rtFrame_) rtFrame_ = std::make_shared<RtFrameResources>();
    *rtFrame_ = frame;
    rtFrameFresh_ = true;
}

void Prisma::acceptSpecularGBuffer(gfx::TextureHandle weight, gfx::TextureHandle environment, int w, int h) {
    const bool ok = weight.valid() && environment.valid() && w > 0 && h > 0;
    specularWeight_ = ok ? weight : gfx::TextureHandle{};
    specularEnvironment_ = ok ? environment : gfx::TextureHandle{};
    specularW_ = ok ? w : 0; specularH_ = ok ? h : 0;
}

void Prisma::releaseRtView(RtView& v) {
    retireTarget(v.reflection); retireTarget(v.aux);
    for (auto& t : v.history) retireTarget(t);
    v.denoise.forEach([&](gfx::TextureHandle& t) { retireTarget(t); });
    v = RtView{};
}

bool Prisma::wantsSurfaceGBuffer() const {
    if (wantsRayTracedReflections()) return true;
    if (!hdrFrame_) return false;
    for (const PrismaEffect* e : settings_.activeAt(quality_))
        if (e->type == PrismaType::ScreenSpaceReflections && e->get("intensity") > 0 && e->get("surfaceGBuffer") > 0.5f)
            return true;
    return false;
}

void Prisma::acceptSurfaceGBuffer(gfx::TextureHandle texture, int w, int h) {
    surfaceGBuffer_ = texture.valid() && w > 0 && h > 0 ? texture : gfx::TextureHandle{};
    surfaceGBufferW_ = surfaceGBuffer_.valid() ? w : 0;
    surfaceGBufferH_ = surfaceGBuffer_.valid() ? h : 0;
}

bool Prisma::admitMacroReceiverScene(const gfx::PassDesc& out,int w,int h) {
    // Reject expensive replay BEFORE main-opaque inventory/encoding for
    // settings and dimensions that the receiver resolve cannot consume.
    const char* flag=std::getenv("AIVERSE_MACRO_TEMPORAL_RECEIVERS");
    if(!flag||std::strcmp(flag,"1")!=0||!hdrFrame_||!sceneReady_||!dev_||
       !canonicalTemporalRequested()||!dev_->gpuHealthy()||!dev_->gpuSubmissionFence()||
       (dev_->info().backend!=gfx::Backend::Metal&&dev_->info().backend!=gfx::Backend::Vulkan)||
       !dev_->supports(gfx::PixelFormat::RGBA32F)||!dev_->supports(gfx::PixelFormat::RGBA16F)||
       !dev_->supportsRenderTargetPasses()||macroRasterSceneReady_||
       viewHistoryAdmissionRejected_.count(viewId_)||!canPrepareMacroReceiverHistory(w,h))return false;
    const auto prior=temporalViews_.find(viewId_);
    if(prior!=temporalViews_.end()&&prior->second.preflightRejected)return false;
    int ow=w,oh=h;gfx::TextureInfo output{};
    if(out.colorTarget.valid()){
        if(!dev_->textureInfo(out.colorTarget,output)||output.width<=0||output.height<=0)return false;
        ow=output.width;oh=output.height;
    }else if(const auto requested=requestedOutputSizes_.find(viewId_);requested!=requestedOutputSizes_.end()){
        ow=requested->second.first;oh=requested->second.second;
    }else if(dev_->framebufferWidth()>0&&dev_->framebufferHeight()>0){
        ow=dev_->framebufferWidth();oh=dev_->framebufferHeight();
    }
    if(ow!=w||oh!=h)return false;
    const auto active=[&](PrismaType type){
        const auto* e=settings_.find(type);
        return e&&e->enabled&&int(quality_)>=int(e->minQuality)?e:nullptr;
    };
    const auto* temporal=active(PrismaType::TemporalResolve);
    if(!temporal||temporal->get("historyWeight")<=0.f)return false;
    if(const auto* motion=active(PrismaType::MotionBlur);
       motion&&prismaOptIn("AIVERSE_PRISMA_MOTION_BLUR")&&motion->get("intensity")>0.f&&motion->get("maxPixels")>0.f)return false;
    if(const auto* dof=active(PrismaType::DepthOfField);dof&&prismaOptIn("AIVERSE_PRISMA_DOF")){
        const auto lens=viewDepthOfField_.find(viewId_);
        const bool overridden=lens!=viewDepthOfField_.end();
        if((!overridden||lens->second.enabled)&&dof->get("intensity")>0.f&&
           (overridden?lens->second.maxBlur:dof->get("maxBlur"))>0.f)return false;
    }
    if(const auto pressure=adaptivePressure_.find(viewId_);
       pressure!=adaptivePressure_.end()&&pressure->second.overLimit)return false;
    auto& governor=temporalViews_[viewId_].receiverReplayGovernor;
    if(const auto timing=scopedGpuTimings_.find(viewId_);timing!=scopedGpuTimings_.end()){
        const uint64_t completed=dev_->gpuCompletedFence(),fence=timing->second.gpuFenceAtRead;
        const bool fresh=completed&&fence&&completed>=fence&&completed-fence<=8;
        governor.observe(timing->second.sampleSequence,timing->second.lastGpuMs,
            temporal->get("targetGpuMs"),fresh);
    }
    macroReceiverSceneThrottled_=governor.throttled;
    if(governor.throttled)return false;
    // Preflight optional shaders before any world geometry encoder opens.
    // No receiver texture allocation here; only proven scenes request it.
    return program(kMacroReceiverResolve).valid()&&program(kMacroReceiverStore).valid();
}
bool Prisma::wantsMacroReceiverReplay() const {
    const char* flag=std::getenv("AIVERSE_MACRO_TEMPORAL_RECEIVERS");
    return flag&&std::strcmp(flag,"1")==0&&macroReceiverSceneAdmitted_&&
        hdrFrame_&&sceneReady_&&dev_&&dev_->gpuHealthy()&&macroReceiverSceneView_==viewId_&&
        macroReceiverSceneFence_&&macroReceiverSceneFence_==dev_->gpuSubmissionFence()&&
        macroReceiverSceneSerial_==dev_->frameSerial();
}
macro::TemporalReceiverTargets Prisma::macroReceiverReplayTargets(int w,int h,gfx::TextureHandle nativeDepth) {
    if(!wantsMacroReceiverReplay()||nativeDepth!=sceneDepthForMotion_||
       !macro::temporalReceiverBudget(w,h,1)||!dev_->gpuSubmissionFence())return {};
    // Reuse the current size owner's cache and existing scratch depth.
    // No second temporal history or unbounded per-camera allocations.
    for(auto& cache:sizes_)if(cache.w==w&&cache.h==h){
        macro::TemporalReceiverTargets t{target(cache,kMacroReceiverMetadata,w,h).tex,
            depthFor(cache,w,h,true),nativeDepth,w,h,viewId_,
            dev_->gpuSubmissionFence(),dev_->frameSerial()};
        if(macro::validTemporalReceiverTargets(*dev_,t,nativeDepth,w,h))return t;
        return {};
    }
    return {};
}

macro::TemporalReceiverTargets Prisma::macroReceiverNativeTargets(int w,int h,gfx::TextureHandle nativeDepth) {
    if(!wantsMacroReceiverReplay()||nativeDepth!=sceneDepthForMotion_||
       !macro::temporalReceiverBudget(w,h,1)||!dev_->gpuSubmissionFence())return {};
    // Same size-cache role as raw replay, not an additional resident
    // current texture. A format switch uses the existing fence retirement.
    for(auto& cache:sizes_)if(cache.w==w&&cache.h==h){
        macro::TemporalReceiverTargets t{target(cache,kMacroReceiverMetadata,w,h,true).tex,
            {},nativeDepth,w,h,viewId_,dev_->gpuSubmissionFence(),dev_->frameSerial(),true};
        if(macro::validTemporalReceiverTargets(*dev_,t,nativeDepth,w,h))return t;
        return {};
    }
    return {};
}

gfx::PassDesc Prisma::scenePass(const gfx::PassDesc& out, int w, int h) {
    collectLiveHdrReserve();
    const bool requestMacroTiles=macroTileCompositionRequested_;
    macroTileCompositionRequested_=false;macroTileCompositionTarget_={};
    macroRasterSceneReady_=false;
    macroReceiverSceneAdmitted_=false;macroReceiverSceneThrottled_=false;
    macroReceiverSceneFence_=0;macroReceiverSceneSerial_=0;macroReceiverSceneView_=viewId_;
    if(dev_)checkGpuDevice(*dev_);
    surfaceGBuffer_ = {}; surfaceGBufferW_ = surfaceGBufferH_ = 0;   // only this frame's G-buffer is valid
    specularWeight_ = specularEnvironment_ = {}; specularW_ = specularH_ = 0;
    // A failed HDR allocation is not retried every frame for the same
    // size, but a new size gets a fresh attempt (quality changes and
    // init() forget all failures).
    hdrFailed_ = std::find(hdrFailedSizes_.begin(), hdrFailedSizes_.end(),
                           std::pair<int,int>{w, h}) != hdrFailedSizes_.end();
    hdrFrame_ = hdrRequested();
    Sized& s = sized(w, h);
    gfx::PassDesc p = out;
    p.colorTarget = target(s, kScene, w, h).tex;
    p.depthTarget = depthFor(s, w, h);
    sceneDepthForMotion_ = p.depthTarget;
    sceneReady_ = p.colorTarget.valid() && p.depthTarget.valid();
    if (!sceneReady_ && hdrFrame_) {
        hdrFailed_ = true; hdrFrame_ = false;
        if (hdrFailedSizes_.size() >= 16) hdrFailedSizes_.erase(hdrFailedSizes_.begin());
        hdrFailedSizes_.emplace_back(w, h);
        hdrFailedError_ = dev_ ? dev_->lastError() : std::string{};
        std::fprintf(stderr, "[postfx] HDR allocation failed; falling back to RGBA8: %s\n", hdrFailedError_.c_str());
        return scenePass(out, w, h);
    }
    if (!sceneReady_) return out;
    // Keep ownership in the existing size cache. Upgrade only on explicit
    // request, before any scene draws. A failed storage upgrade preserves
    // the original HDR target and never forces the LDR fallback.
    if(requestMacroTiles&&hdrFrame_&&!macroRasterSamplingActive()&&dev_&&
       dev_->supportsStorageTexture(gfx::PixelFormat::RGBA16F,gfx::TextureDimension::Texture2D)){
        auto& scene=target(s,kScene,w,h);
        if(!scene.macroStorageAttempted){
            scene.macroStorageAttempted=true;
            gfx::TextureDesc td;
            td.width=w;td.height=h;td.format=gfx::PixelFormat::RGBA16F;
            td.renderTarget=true;td.storage=true;td.filter=gfx::Filter::Linear;
            td.label="postfx native HDR MACRO storage scene";
            const auto upgraded=dev_->createTexture(td);
            if(upgraded.valid()){
                retireTarget(scene.tex);scene.tex=upgraded;scene.macroStorage=true;
            }
        }
        p.colorTarget=scene.tex;
        if(scene.macroStorage)macroTileCompositionTarget_=scene.tex;
    }
    // Track the last successfully allocated post scene pass for this view.
    // Several view IDs may point to the same size-owned render-target cache.
    viewDimensions_[viewId_] = {w, h};
    macroRasterSceneReady_=macroRasterSamplingActive()&&hdrFrame_&&
        macroRasterPlan_.renderWidth==uint32_t(w)&&macroRasterPlan_.renderHeight==uint32_t(h);
    if(macroRasterSamplingActive()&&!macroRasterSceneReady_)macroRasterPlan_={};
    if (hdrFrame_) for (int i = 0; i < 3; ++i) {
        const float c = std::max(p.clearColor[i], 0.0f);
        p.clearColor[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    p.clearColorEnabled = true;     // the composite covers every pixel; clearing is cheaper than loading on tilers
    p.clearDepthEnabled = true;
    macroReceiverSceneFence_=dev_?dev_->gpuSubmissionFence():0;
    macroReceiverSceneSerial_=dev_?dev_->frameSerial():0;
    if(!requestMacroTiles)macroReceiverSceneAdmitted_=admitMacroReceiverScene(out,w,h);
    return p;
}

void Prisma::draw(Sized& s, const Target& dst, gfx::PipelineHandle pipe, const void* u, size_t size,
                  std::initializer_list<std::pair<int, gfx::TextureHandle>> tex,
                  std::span<const gfx::TextureHandle> graphImages) {
    if (!dst.tex.valid() || !pipe.valid()) return; // never redirect a failed effect to the screen
    gfx::PassDesc p;
    p.colorTarget = dst.tex;
    p.depthTarget = depthFor(s, dst.w, dst.h, true);
    p.clearColor[0] = p.clearColor[1] = p.clearColor[2] = 0; p.clearColor[3] = 1;
    dev_->beginPass(p);
    dev_->setViewport({0, 0, dst.w, dst.h});
    dev_->setPipeline(pipe);
    dev_->setVertexBuffer(triangle_);
    dev_->setUniforms(0, u, size);
    for (auto& [slot, t] : tex) dev_->setTexture(slot, t);
    for (size_t i = 0; i < graphImages.size(); ++i) dev_->setTexture(5 + int(i), graphImages[i]);
    dev_->draw(3);
    dev_->endPass();
    ++stats_.passes;
}

Prisma::Target Prisma::runCompositor(Sized& sized, Target scene, const PrismaCompositor& compositor,
                                     const CameraInputs& cameraInputs, float flip, int& encoded) {
    constexpr auto bound = PrismaCompositor::maxPasses;
    std::array<Target, bound + PrismaCompositor::maxCameraInputs + 1> resources{};
    std::array<gfx::PipelineHandle, bound> pipelines{};
    std::array<std::array<gfx::TextureHandle,4>, bound> images{};
    resources[0] = scene;
    const auto& graph = compositor.graph();
    const auto& plan = compositor.plan();
    for (PrismaGraphId i = 1; i < graph.resources().size(); ++i) {
        if (graph.resources()[i].external) {
            const auto texture = cameraInputs[size_t(compositor.cameraInput(i))];
            gfx::TextureInfo info{};
            if (!texture.valid() || !dev_->textureInfo(texture, info) || info.width <= 0 || info.height <= 0 ||
                (info.format != gfx::PixelFormat::RGBA16F && info.format != gfx::PixelFormat::RGBA8)) {
                error_ = "PRISMA compositor missing camera input: " + graph.resources()[i].name;
                return scene;
            }
            resources[i] = {texture, info.width, info.height, info.format};
            continue;
        }
        const int div = int(compositor.divisor(i));
        const int w = std::max(1, scene.w / div), h = std::max(1, scene.h / div);
        resources[i] = target(sized, kCompositorSlot + plan.resources[i].slot, w, h);
        if (!resources[i].tex.valid() || !depthFor(sized, w, h, true).valid()) {
            error_ = "PRISMA compositor could not allocate its attachments";
            return scene;
        }
    }
    using Op = PrismaCompositorOp;
    for (const auto id : plan.order) {
        const auto& cmd = compositor.commands()[id];
        const Op op = cmd.op;
        if (op == Op::ShaderGraph) {
            pipelines[id] = composite(0, &cmd.shader, &cmd.shaderKey);
            if (!pipelines[id].valid()) return scene;
            for (size_t i = 0; i < cmd.textures.size(); ++i) {
                images[id][i] = graphTexture(cmd.textures[i]);
                const auto entry = graphTextures_.find(cmd.textures[i]);
                if (entry == graphTextures_.end() || !entry->second.valid()) return scene;
            }
            continue;
        }
        const Prog p = op == Op::Bright ? kPrefilter : op == Op::Downsample ? kDown :
                       op == Op::Add ? kUp : kBlur;
        pipelines[id] = program(p);
        if (!pipelines[id].valid()) return scene;
    }
    for (const auto id : plan.order) {
        const auto& pass = graph.passes()[id];
        const auto& cmd = compositor.commands()[id];
        const Target input = resources[pass.reads[0]], output = resources[pass.writes[0]];
        SimpleU u{};
        put(u.px, 1.f / input.w, 1.f / input.h, flip, 0);
        put(u.p0, cmd.op == Op::BlurY ? 0.f : cmd.amount,
            cmd.op == Op::BlurY ? cmd.amount : cmd.op == Op::Bright ? 0.5f : 0.f, 0, 0);
        if (cmd.op == Op::ShaderGraph) {
            CompositeU uniforms{};
            put(uniforms.px, 1.f / input.w, 1.f / input.h, flip, 0);
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (graphEpoch_ < 0) graphEpoch_ = now;
            uniforms.graphFrame[0] = float(now - graphEpoch_);
            draw(sized, output, pipelines[id], &uniforms, sizeof uniforms, {{0,input.tex}},
                 {images[id].data(), cmd.textures.size()});
        } else if (cmd.op == Op::Add)
            draw(sized, output, pipelines[id], &u, sizeof u, {{0, input.tex}, {1, resources[pass.reads[1]].tex}});
        else
            draw(sized, output, pipelines[id], &u, sizeof u, {{0, input.tex}});
        ++encoded;
    }
    return resources[compositor.output()];
}

void Prisma::resolve(gfx::Device& dev, const gfx::PassDesc& out, const PostFrame& f) {
    checkGpuDevice(dev);
    CameraInputs compositorInputs{};
    if (compositorInputFence_ && compositorInputFence_ == dev.gpuSubmissionFence() && compositorInputView_ == viewId_)
        compositorInputs = compositorInputs_;
    compositorInputFence_ = 0;
    SceneHdrContributor contribution;
    if(sceneHdrFence_==dev.gpuSubmissionFence()&&sceneHdrView_==viewId_)contribution=std::move(sceneHdrContributor_);
    clearSceneHdrContributor();
    const auto rasterPlan=macroRasterView_==viewId_?macroRasterPlan_:macro::RasterSamplingPlan{};
    macroTileCompositionTarget_={};macroTileCompositionRequested_=false;
    const bool rasterSceneReady=macroRasterSceneReady_&&macroRasterView_==viewId_;
    macroRasterPlan_={};macroRasterSceneReady_=false;
    stats_ = {};
    // Only successful consecutive lens resolves may carry a governor.
    // The local candidate below commits after the checked gather.
    bool previousBokehValid=false;
    if(auto it=macroBokehViews_.find(viewId_);it!=macroBokehViews_.end()){
        previousBokehValid=it->second.valid;it->second.valid=false;
    }
    // Skipped or failed resolve must never seed the next autofocus frame.
    bool previousMacroFocusValid=false;
    if(auto it=macroFocusViews_.find(viewId_);it!=macroFocusViews_.end()){
        previousMacroFocusValid=it->second.valid;it->second.valid=false;
    }
    stats_.macroRasterBudgetLimited=rasterPlan.budgetLimited;
    stats_.macroReceiverReplayThrottled=macroReceiverSceneThrottled_&&
        macroReceiverSceneView_==viewId_&&macroReceiverSceneFence_==dev.gpuSubmissionFence()&&
        macroReceiverSceneSerial_==dev.frameSerial();
    if(wantsMacroReceiverReplay()&&macro::validTemporalReceiverFrame(dev,f.macroReceivers,
            sceneDepthForMotion_,f.width,f.height,viewId_)&&
            macro::validCompactReceiverTable(f.macroReceivers.sources)){
        stats_.macroReceiverMrtEncoded=f.macroReceivers.targets.nativeMrt;
        stats_.macroReceiverReplayEncoded=!stats_.macroReceiverMrtEncoded;
        stats_.macroReceiverSources=uint32_t(f.macroReceivers.sources.size());
    }
    macroReceiverSceneAdmitted_=false;macroReceiverSceneThrottled_=false;
    macroReceiverSceneFence_=0;macroReceiverSceneSerial_=0;
    // Encoded publication alone is not history acceptance. The optional
    // resolve below validates each current and previous receiver tap.
    auto& effectReport = effectReports_[viewId_];
    ++effectReport.sequence;
    effectReport.viewId = viewId_;
    effectReport.frameSerial = dev.frameSerial();
    effectReport.outputWidth = effectReport.outputHeight = 0;
    effectReport.compositeEncoded = false;
    effectReport.quality = quality_;
    effectReport.hdr = hdrFrame_;
    effectReport.sceneReady = sceneReady_;
    effectReport.width = f.width;
    effectReport.height = f.height;
    effectReport.compositorPasses = 0;
    effectReport.shaderGraphTextures = 0;
    effectReport.shaderGraphFallback = false;
    effectReport.autoExposureTextureSlot = -1;
    effectReport.autoExposureHighlightRejection = 0;
    effectReport.autoExposureFrozen = false;
    effectReport.autoExposureRegionMetered = false;
    effectReport.toneMappingEncoded = false;
    effectReport.manualExposureEncoded = false;
    effectReport.manualExposureEV = 0.0f;
    effectReport.autoExposureBoxMetered = false;
    effectReport.reactiveInputSupplied = false;
    effectReport.reactiveInputAccepted = false;
    effectReport.objectVelocityInputAccepted = false;
    effectReport.reactiveWithoutObjectVelocity = false;
    effectReport.motionBlurReactiveEdgesEnabled = false;
    effectReport.effects.clear();
    if (!sceneReady_) {
        if(auto it=temporalViews_.find(viewId_);it!=temporalViews_.end()&&it->second.receiverHistory.valid()){
            it->second.valid=false;retireMacroReceiverHistory(it->second);
        }
        for (const auto& e : settings_.effects) {
            EffectExecution state{};
            state.type = e.type;
            state.authored = true;
            state.reason = "scene render targets unavailable";
            effectReport.effects.push_back(std::move(state));
        }
        auto p = out; p.clearColorEnabled = p.clearDepthEnabled = false;
        dev.beginPass(p);
        return;
    }
    const int w = std::max(f.width, 1), h = std::max(f.height, 1);
    // The scene/depth/velocity may be lower resolution than the final
    // framebuffer, but this remains the original resolution without opt-in.
    int outW=w, outH=h;
    gfx::TextureInfo outputInfo{};
    if (out.colorTarget.valid() && dev.textureInfo(out.colorTarget,outputInfo) &&
        outputInfo.width>0 && outputInfo.height>0) {
        outW=outputInfo.width; outH=outputInfo.height;
    } else if (const auto it=requestedOutputSizes_.find(viewId_);
               it!=requestedOutputSizes_.end()) {
        outW=std::max(1,it->second.first);
        outH=std::max(1,it->second.second);
    } else if (!out.colorTarget.valid() &&
               dev.framebufferWidth()>0 && dev.framebufferHeight()>0) {
        outW=dev.framebufferWidth();outH=dev.framebufferHeight();
    }
    // Never upscale an unrelated native caller that did not explicitly
    // choose the new render-size contract. An output target with a larger
    // size is still filled correctly by the ordinary composite fallback.
    stats_.width=w;stats_.height=h;
    stats_.outputWidth=outW;stats_.outputHeight=outH;
    effectReport.outputWidth=outW;effectReport.outputHeight=outH;
    Sized& set = sized(w, h);
    Target scene = target(set, kScene, w, h);
    const float flip = dev.info().renderTargetFlipY ? 1.0f : 0.0f;
    const auto active = settings_.activeAt(quality_);
    stats_.effects = int(active.size());
    auto find = [&](PrismaType t) -> const PrismaEffect* {
        for (auto* e : active) if (e->type == t) return e;
        return nullptr;
    };
    const float seed = fixedSamplingSeed_?0.f:float(frame_ % 61) * 0.173f;

    // Atmosphere contributes to the HDR scene before exposure, motion and temporal resolve.
    dev.setGpuPassLabel("post.sky");
    if(skySettings_.enabled&&hdrFrame_) {
        const double now=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if(skyEpoch_<0)skyEpoch_=now;
        const Target skyTarget=target(set,kPhysicalSky,w,h);
        if(sky_.draw(dev,f,skySettings_,int(quality_),skyTime_>=0?skyTime_:now-skyEpoch_,
                     scene.tex,depthFor(set,w,h),skyTarget.tex,depthFor(set,w,h,true),triangle_,
                     skyAdvection_?&skyDisplacement_:nullptr)) {
            scene=skyTarget;++stats_.passes;++stats_.effects;stats_.physicalSkyEncoded=true;
        } else if(!sky_.lastError().empty())error_=sky_.lastError();
    }
    dev.setGpuPassLabel("post.fog");
    if(fogSettings_.enabled&&hdrFrame_) {
        const double now=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if(fogEpoch_<0)fogEpoch_=now;
        const Target fogTarget=target(set,kLocalFog,w,h);
        if(fog_.draw(dev,f,fogSettings_,fogScene_,int(quality_),scene.tex,depthFor(set,w,h),
                     fogTarget.tex,depthFor(set,w,h,true),triangle_,fogTime_>=0?fogTime_:now-fogEpoch_,&fogMask_)) {
            scene=fogTarget;++stats_.passes;++stats_.effects;
        } else if(!fog_.lastError().empty())error_=fog_.lastError();
    }

    // SpectraFX (or another world-space radiance owner) contributes before
    // exposure/bloom/tonemap. PRISMA only schedules and validates the output.
    dev.setGpuPassLabel("post.spectra");
    if(contribution&&hdrFrame_){
        const auto result=contribution(dev,f,scene.tex,depthFor(set,w,h));
        gfx::TextureInfo info{};
        if(result.valid()&&result!=scene.tex&&dev.textureInfo(result,info)&&
           info.width==w&&info.height==h&&info.format==gfx::PixelFormat::RGBA16F){
            scene.tex=result;++stats_.passes;++stats_.effects;
        }else error_="External HDR scene contribution rejected; retaining scene color";
    }

    dev.setGpuPassLabel("post.compositor");
    if (settings_.compositor) {
        scene = runCompositor(set, scene, *settings_.compositor, compositorInputs, flip, effectReport.compositorPasses);
        if (effectReport.compositorPasses) ++stats_.effects;
    }

    dev.setGpuPassLabel("post.ssao_ssr");
    // ---- 2026-11-22: screen-space AO and reflections change scene radiance, so they
    // run before exposure metering, motion blur, DoF and bloom. Depth is sampled
    // (the scene pass has ended); every pass attaches its own scratch depth.
    const mat4 inverseViewProjFrame = f.viewProj.inverse();
    const float zeroToOne = dev.info().clipDepthZeroToOne ? 1.0f : 0.0f;
    const auto fillExtra = [&](ExtraU& x, int tw, int th) {
        put(x.px, 1.0f / float(std::max(tw, 1)), 1.0f / float(std::max(th, 1)), flip, seed);
        std::memcpy(x.vp0, f.viewProj.m, sizeof f.viewProj.m);
        std::memcpy(x.ivp0, inverseViewProjFrame.m, sizeof inverseViewProjFrame.m);
        put(x.cam, f.cameraPos.x, f.cameraPos.y, f.cameraPos.z, zeroToOne);
    };
    bool aoEncoded = false, ssrEncoded = false;
    {
        const gfx::TextureHandle depthTex = depthFor(set, w, h);
        if (const PrismaEffect* ao = find(PrismaType::AmbientOcclusion);
            ao && ao->get("intensity") > 0 && depthTex.valid() && scene.tex.valid() &&
            program(kAo).valid() && program(kAoApply).valid()) {
            const AoPlan plan = aoPlan(quality_);
            const int aw = std::max(1, w / plan.div), ah = std::max(1, h / plan.div);
            const Target buffer = target(set, kAoBuffer, aw, ah);
            const Target applied = target(set, kAoOut, w, h);
            if (buffer.tex.valid() && applied.tex.valid()) {
                ExtraU x{};
                fillExtra(x, aw, ah);
                put(x.p0, ao->get("radius"), ao->get("intensity"), ao->get("bias"), ao->get("power"));
                put(x.p1, float(plan.directions), float(plan.steps), ao->get("maxDistance"), ao->get("maxPixels"));
                put(x.p2, 1.0f / float(w), 1.0f / float(h), 0, 0);
                draw(set, buffer, pipes_[kAo], &x, sizeof x, {{0, depthTex}});
                ExtraU a{};
                fillExtra(a, w, h);
                put(a.p0, 1.0f / float(aw), 1.0f / float(ah), f.depthNear, f.depthFar);
                put(a.p1, f.orthographic ? 1.0f : 0.0f, 0, 0, 0);
                const float* c = ao->color("color");
                put(a.p2, c[0], c[1], c[2], 0);
                const int before = stats_.passes;
                draw(set, applied, pipes_[kAoApply], &a, sizeof a, {{0, scene.tex}, {1, buffer.tex}, {2, depthTex}});
                if (stats_.passes > before) { scene = applied; aoEncoded = true; }
            }
        }
        // SSR uniforms (shared by the SSR composite and the RT hybrid SSR hit pass).
        const auto fillSsr = [&](ExtraU& x, const PrismaEffect& r) {
            const SsrPlan plan = ssrPlan(quality_);
            fillExtra(x, w, h);
            put(x.p0, r.get("intensity"), r.get("maxDistance"), r.get("thickness"),
                std::min(r.get("steps"), float(plan.maxSteps)));
            put(x.p1, r.get("minNormalY"), r.get("fresnel"), r.get("edgeFade"), float(plan.refine));
            // Ray jitter varies per frame only when the canonical temporal resolve averages it
            // (thin bright objects then resolve to a smooth reflection); otherwise static.
            put(x.p2, 1.0f / float(w), 1.0f / float(h), r.get("roughness"),
                canonicalTemporalRequested() ? float(frame_ % 64) : 0.0f);
            const float roughCutoff = std::clamp(r.get("roughCutoff"), 0.05f, 1.0f);
            put(x.p3, std::max(roughCutoff - 0.35f, 0.0f), roughCutoff, std::clamp(r.get("metallicBoost"), 0.0f, 1.0f), 1.0f);
        };
        // ---- Ray-traced reflections (RtReflections.h): replaces SSR's composite when it runs (no double
        // count: in hybrid mode SSR only feeds the hit image), otherwise SSR runs exactly as before.
        if (const PrismaEffect* rte = find(PrismaType::RayTracedReflections); rte && rte->get("intensity") > 0) {
            stats_.rtReason.clear();
            const auto fail = [&](std::string why) { stats_.rtReason = std::move(why); return false; };
            // ---- Quality tiers (RtQualityGovernor): device ceiling (gfx::rayTracingTierFor) + load steps from this
            // view's completed GPU timings. The governed copy of the effect replaces the authored one below; at
            // level 0 on a Full device it is the authored effect (same plan, same frame).
            PrismaEffect governed = *rte;
            bool governorOff = false;
            {
                RtGovernorView& gv = rtGovernors_[viewId_];
                const gfx::RayTracingTier ceiling =
                    gfx::rayTracingTierFor(dev.info().name, dev.info().rayTracing, dev.textureTableCaps().supported);
                RtReflectionSettings authored;
                authored.full = rte->text == "full";
                authored.resolutionScale = std::clamp(rte->get("resolutionScale"), 0.25f, 1.0f);
                authored.bounces = int(std::clamp<long>(std::lround(rte->get("bounces")), 1L, 4L));
                authored.denoiseIterations = int(std::lround(std::clamp(rte->get("denoiseIterations"), 0.0f, 5.0f)));
                authored.samplesPerPixel = int(std::clamp<long>(std::lround(rte->get("samplesPerPixel")), 1L, 4L));
                authored.maxRoughness = std::clamp(rte->get("maxRoughness"), 0.05f, 1.0f);
                authored.shadowRays = rte->get("shadowRays") > 0.5f;
                if (!gv.initialized || !(gv.authored == authored) || gv.ceiling != ceiling) {
                    gv.governor.reset(authored, ceiling);
                    gv.authored = authored;
                    gv.ceiling = ceiling;
                    gv.initialized = true;
                }
                stats_.rtGovernorTimer.clear();
                if (rte->get("adaptive") > 0.5f) {
                    const double budget = std::max(rte->get("gpuBudgetMs"), 1.0f);
                    pollRtFrameTimings(dev);
                    if (auto t = scopedGpuTimings_.find(viewId_); t != scopedGpuTimings_.end()) {
                        // The host feeds this view's scoped GPU timing (editor viewports): it wins.
                        stats_.rtGovernorTimer = "view";
                        if (t->second.sampleSequence != gv.lastSample) {
                            gv.lastSample = t->second.sampleSequence;
                            gv.governor.update(t->second.lastGpuMs, budget);
                        }
                    } else {
                        // No host timing (renderbench, game client): PRISMA's own whole-frame timer.
                        requestRtFrameTiming(dev);
                        if (auto f = rtFrameGpuTimings_.find(viewId_); f != rtFrameGpuTimings_.end()) {
                            stats_.rtGovernorTimer = "frame";
                            if (f->second.sequence != gv.lastFrameSample) {
                                gv.lastFrameSample = f->second.sequence;
                                gv.governor.update(f->second.ms, budget);
                            }
                        }
                    }
                } else if (gv.governor.level() != 0) {
                    gv.governor.reset(authored, ceiling);
                }
                const RtReflectionSettings& a = gv.governor.applied();
                const auto set = [&](const char* name, float value) {
                    const PrismaTypeDef& td = prismaType(PrismaType::RayTracedReflections);
                    int off = 0;
                    for (const auto& p : td.params) {
                        if (std::string_view(p.name) == name) { governed.values[size_t(off)] = value; return; }
                        off += p.kind == PrismaParamKind::Color ? 3 : p.kind == PrismaParamKind::Text ? 0 : 1;
                    }
                };
                if (!(a == authored)) {   // only a changed level rewrites the effect
                    governed.text = a.full ? "full" : "hybrid";
                    set("resolutionScale", a.resolutionScale);
                    set("bounces", float(a.bounces));
                    set("denoiseIterations", float(a.denoiseIterations));
                    set("samplesPerPixel", float(a.samplesPerPixel));
                    set("maxRoughness", a.maxRoughness);
                    set("shadowRays", a.shadowRays ? 1.0f : 0.0f);
                }
                governorOff = gv.governor.tier() == gfx::RayTracingTier::Off;
                stats_.rtTierCeiling = gfx::rayTracingTierName(ceiling);
                stats_.rtTier = gfx::rayTracingTierName(gv.governor.tier());
                stats_.rtGovernorLevel = gv.governor.level();
                stats_.rtGovernorChanges = gv.governor.changes();
                stats_.rtGovernorGpuMs = gv.governor.smoothedMs();
                stats_.rtQualityPreset = rtReflectionQualityName(int(std::lround(rte->get("quality"))));
                stats_.rtAppliedScale = a.resolutionScale;
                stats_.rtAppliedMaxRoughness = a.maxRoughness;
                stats_.rtAppliedIterations = a.denoiseIterations;
                stats_.rtAppliedShadowRays = a.shadowRays;
            }
            rte = &governed;
            const auto encode = [&]() -> bool {
                if (!hdrFrame_) return fail("needs an HDR frame");
                if (!dev.info().rayTracing) return fail("device has no ray tracing");
                if (!dev.textureTableCaps().supported) return fail("bindless texture tables unavailable");
                if (governorOff) return fail(stats_.rtTierCeiling == "off" ? "quality tier off on this device (SSR / raster)"
                                                                          : "quality governor stepped down to off (SSR / raster)");
                if (!rtFrameFresh_ || !rtFrame_) return fail("no ray tracing scene published this frame (Renderer3D::render with this post chain)");
                const RtFrameResources& rf = *rtFrame_;
                stats_.rtInstances = rf.instanceCount;
                if (!rf.available) return fail(rf.reason.empty() ? std::string("ray tracing scene unavailable") : rf.reason);
                if (!surfaceGBuffer_.valid() || surfaceGBufferW_ != w || surfaceGBufferH_ != h)
                    return fail("surface G-buffer not written this frame");
                if (!specularWeight_.valid() || specularW_ != w || specularH_ != h)
                    return fail("specular G-buffer not written this frame");
                if (!depthTex.valid() || !scene.tex.valid()) return fail("scene depth/colour unavailable");
                if (!rtPass_) rtPass_ = std::make_shared<RtReflectionPass>();
                if (!rtPass_->init(dev, rf.textureCapacity)) return fail(rtPass_->lastError());
                if (!program(kRtComposite).valid()) return fail("composite pipeline unavailable");
                const RtReflectionPlan plan = rtReflectionPlan(*rte, w, h, quality_);
                bool hybrid = plan.hybrid;
                gfx::TextureHandle ssrHit;
                // Hybrid: SSR first. Full mode with an authored SSR effect: SSR is the fallback where
                // every ray missed (geometry drawn but not in the TLAS), so the chain stays
                // RT -> SSR -> environment specular of the model (box probes / global environment).
                const PrismaEffect* authoredSsr = find(PrismaType::ScreenSpaceReflections);
                const bool ssrFallback = !hybrid && authoredSsr && authoredSsr->get("intensity") > 0;
                if (hybrid || ssrFallback) {
                    const Target hit = program(kSsrHit).valid() ? target(set, kSsrHitOut, w, h) : Target{};
                    if (!hit.tex.valid()) hybrid = false;   // SSR anchors missing: full mode (reported below)
                    else {
                        const PrismaEffect ssrDefaults = defaultPrismaEffect(PrismaType::ScreenSpaceReflections);
                        ExtraU x{};
                        fillSsr(x, authoredSsr ? *authoredSsr : ssrDefaults);
                        x.p0[0] = 1.0f;   // the hit image is not scaled: the composite applies the RT weight
                        const int before = stats_.passes;
                        draw(set, hit, pipes_[kSsrHit], &x, sizeof x, {{0, scene.tex}, {1, depthTex}, {2, surfaceGBuffer_}});
                        if (stats_.passes > before) ssrHit = hit.tex; else hybrid = false;
                    }
                }
                RtView& v = rtViews_[viewId_];
                if (!v.reflection.valid() || v.width != plan.width || v.height != plan.height) {
                    releaseRtView(v);
                    const auto make = [&](bool storage, const char* label) {
                        gfx::TextureDesc td;
                        td.width = plan.width; td.height = plan.height;
                        td.format = gfx::PixelFormat::RGBA16F;
                        td.filter = gfx::Filter::Nearest;
                        td.storage = storage; td.renderTarget = !storage;
                        td.label = label;
                        return dev.createTexture(td);
                    };
                    v.reflection = make(true, "RT reflections (radiance, confidence)");
                    v.aux = make(true, "RT reflections aux (hit distance, roughness, view distance)");
                    v.history[0] = make(false, "RT reflections history 0");
                    v.history[1] = make(false, "RT reflections history 1");
                    v.width = plan.width; v.height = plan.height;
                    if (!v.reflection.valid() || !v.aux.valid() || !v.history[0].valid() || !v.history[1].valid()) {
                        releaseRtView(v);
                        return fail("reflection image allocation failed: " + dev.lastError());
                    }
                }
                const float3 moved = f.cameraPos - v.previousCameraPos;
                if (!(dot(moved, moved) <= 144.0f)) v.valid = false;   // camera cut (same rule as the motion history)
                // Camera forward (centre ray): a rotation jump above ~45 degrees in one frame is a cut too.
                float3 forward{0, 0, -1};
                {
                    const float4 a = inverseViewProjFrame * float4{0, 0, zeroToOne > 0.5f ? 0.5f : 0.0f, 1};
                    if (std::fabs(a.w) > 1e-12f) {
                        const float3 pt{a.x / a.w, a.y / a.w, a.z / a.w};
                        const float3 dv = pt - f.cameraPos;
                        const float len = std::sqrt(dot(dv, dv));
                        if (len > 1e-6f) forward = dv * (1.0f / len);
                    }
                }
                if (v.valid && dot(forward, v.previousForward) < 0.7071f) v.valid = false;
                RtReflectionView view;
                std::memcpy(view.invViewProj, inverseViewProjFrame.m, sizeof view.invViewProj);
                view.eye[0] = f.cameraPos.x; view.eye[1] = f.cameraPos.y; view.eye[2] = f.cameraPos.z;
                view.flipY = flip > 0.5f;
                view.zeroToOne = zeroToOne > 0.5f;
                view.width = plan.width; view.height = plan.height;
                view.sceneWidth = w; view.sceneHeight = h;
                view.maxRoughness = std::clamp(rte->get("maxRoughness"), 0.05f, 1.0f);
                view.rayDistance = rte->get("rayDistance") > 0 ? rte->get("rayDistance") : rf.sceneRayDistance;
                view.hybrid = hybrid;
                view.shadowRays = rte->get("shadowRays") > 0.5f;
                view.samplesPerPixel = plan.samplesPerPixel;
                view.ssrAccept = std::clamp(rte->get("ssrAccept"), 0.0f, 1.0f);
                view.ssrFallback = ssrFallback && ssrHit.valid();
                view.bounces = plan.bounces;
                view.bounceMaxRoughness = plan.bounceMaxRoughness;
                view.glass = plan.glass;
                view.glassLayers = plan.glassLayers;
                view.glassTint = std::clamp(rte->get("glassTint"), 0.0f, 1.0f);
                // AO at hits: radius 0 = the scene's ambientOcclusion radius (the raster SSAO it stands in for), else 1.
                if (rte->get("hitAo") > 0.5f) {
                    view.hitAoRays = int(std::lround(std::clamp(rte->get("hitAoRays"), 1.0f, 2.0f)));
                    float radius = rte->get("hitAoRadius");
                    if (!(radius > 0.0f)) {
                        const PrismaEffect* ssao = find(PrismaType::AmbientOcclusion);
                        radius = ssao && ssao->get("intensity") > 0 ? ssao->get("radius") : 1.0f;
                    }
                    view.hitAoRadius = radius;
                    view.hitAoStrength = std::clamp(rte->get("hitAoStrength"), 0.0f, 4.0f);
                }
                view.lumaLights = rte->get("lumaLights") > 0.5f;
                // Diagnostics (rt/phantoms): each reflected pixel shows the colour of the TLAS row its ray hit
                // (rtDebugInstanceColor), unfiltered: no denoiser, no temporal history, the composite writes it as is.
                const bool debugInstances = rte->get("debugInstances") > 0.5f;
                view.debugInstances = debugInstances;
                view.frameIndex = v.frame;
                const Lighting& L = f.lighting;
                view.sunDir[0] = L.sunDir.x; view.sunDir[1] = L.sunDir.y; view.sunDir[2] = L.sunDir.z;
                view.sunIntensity = L.sunIntensity;
                const float3 sc = L.sunColor, sk = L.skyColor, gr = L.groundColor;
                const float sunC[3] = {sc.x, sc.y, sc.z}, skyC[3] = {sk.x, sk.y, sk.z}, grC[3] = {gr.x, gr.y, gr.z};
                for (int i = 0; i < 3; ++i) {   // authored sRGB -> scene-linear (model shader rtsDecodeScene, HDR)
                    view.sunColor[i] = rtSrgbDecode(sunC[i]);
                    view.skyColor[i] = rtSrgbDecode(skyC[i]);
                    view.groundColor[i] = rtSrgbDecode(grC[i]);
                }
                {   // the model shader's fog (rtsDecodeScene(u_fog.rgb), density), applied along the reflected ray
                    const float fogC[3] = {L.fogColor.x, L.fogColor.y, L.fogColor.z};
                    for (int i = 0; i < 3; ++i) view.fogColor[i] = rtSrgbDecode(fogC[i]);
                    view.fogDensity = std::isfinite(L.fogDensity) ? std::max(L.fogDensity, 0.0f) : 0.0f;
                }
                RtReflectionTargets targets;
                targets.depth = depthTex; targets.surfaceGbuffer = surfaceGBuffer_; targets.ssrHit = ssrHit;
                targets.reflection = v.reflection; targets.aux = v.aux;
                if (!rtPass_->dispatch(rf, view, targets)) return fail(rtPass_->lastError());
                stats_.rtGlass = view.glass;
                stats_.rtHitAo = view.hitAoRays > 0;
                stats_.rtLumaLights = rtPass_->lumaLightCount();
                // Measured path statistics (aux.w = ray segments per sample): async diagnostic readback of
                // the aux image every 30 frames per Prisma, never waits on the GPU; the report shows the last one.
                if (!rtPathStats_) rtPathStats_ = std::make_shared<RtPathStats>();
                if (!rtPathStats_->pending && (rtPathStats_->frames++ % 30u) == 2u) {
                    std::weak_ptr<RtPathStats> weak = rtPathStats_;
                    const float shadowFactor = view.shadowRays ? 2.0f : 1.0f;
                    const int spp = view.samplesPerPixel;
                    rtPathStats_->pending = dev.readTextureAsync(v.aux, gfx::TextureReadbackDesc{},
                        [weak, shadowFactor, spp](gfx::TextureReadbackResult r) {
                            auto st = weak.lock();
                            if (!st) return;
                            st->pending = false;
                            if (!r.success() || r.format != gfx::PixelFormat::RGBA16F) return;
                            const size_t n = size_t(r.width) * size_t(r.height);
                            if (r.pixels.size() < n * 8) return;
                            double segments = 0;
                            size_t traced = 0;
                            for (size_t i = 0; i < n; ++i) {
                                uint16_t wbits;
                                std::memcpy(&wbits, r.pixels.data() + i * 8 + 6, 2);
                                const float wv = bake::halfToFloat(wbits);
                                if (wv > 0.5f) { segments += wv; ++traced; }
                            }
                            st->measured = true;
                            st->tracedShare = float(double(traced) / double(n));
                            st->meanPathLength = traced ? float(segments / double(traced)) : 0.0f;
                            st->raysPerTracedPixel = st->meanPathLength * float(spp) * shadowFactor;
                        });
                }
                stats_.rtBounces = plan.bounces;
                stats_.rtBouncesRequested = plan.requestedBounces;
                stats_.rtSamplesPerPixel = plan.samplesPerPixel;
                if (rtPathStats_->measured) {
                    stats_.rtMeanPathLength = rtPathStats_->meanPathLength;
                    stats_.rtRaysPerTracedPixel = rtPathStats_->raysPerTracedPixel;
                    stats_.rtTracedShare = rtPathStats_->tracedShare;
                }
                gfx::TextureHandle reflection = v.reflection;
                bool temporal = false, denoised = false;
                // ---- Denoiser (RtDenoise.h): temporal + a-trous + upsample; replaces kRtTemporal when on.
                stats_.rtDenoiseReason.clear();
                if (rte->get("denoise") > 0.5f && !debugInstances) {
                    const int iterCap = quality_ >= PrismaQuality::High ? 5 : quality_ == PrismaQuality::Medium ? 3 : 2;
                    if (!rtDenoise_) rtDenoise_ = std::make_shared<RtDenoisePass>();
                    if (!rtDenoise_->init(dev)) stats_.rtDenoiseReason = rtDenoise_->lastError();
                    else {
                        if (!RtDenoisePass::matches(v.denoise, plan.width, plan.height, w, h)) {
                            v.denoise.forEach([&](gfx::TextureHandle& t) { retireTarget(t); });
                            v.denoise = RtDenoiseImages{};
                            v.denoiseValid = false;
                        }
                        if (!rtDenoise_->ensure(v.denoise, plan.width, plan.height, w, h)) {
                            stats_.rtDenoiseReason = rtDenoise_->lastError();
                            v.denoise.forEach([&](gfx::TextureHandle& t) { retireTarget(t); });
                            v.denoise = RtDenoiseImages{};
                        } else {
                            RtDenoiseView dv;
                            std::memcpy(dv.invViewProj, inverseViewProjFrame.m, sizeof dv.invViewProj);
                            std::memcpy(dv.prevViewProj, v.previousViewProj.m, sizeof dv.prevViewProj);
                            std::memcpy(dv.prevInvViewProj, v.previousInvViewProj.m, sizeof dv.prevInvViewProj);
                            dv.eye[0] = f.cameraPos.x; dv.eye[1] = f.cameraPos.y; dv.eye[2] = f.cameraPos.z;
                            dv.prevEye[0] = v.previousCameraPos.x; dv.prevEye[1] = v.previousCameraPos.y; dv.prevEye[2] = v.previousCameraPos.z;
                            dv.flipY = view.flipY; dv.zeroToOne = view.zeroToOne;
                            dv.width = plan.width; dv.height = plan.height; dv.sceneWidth = w; dv.sceneHeight = h;
                            dv.historyValid = v.valid && v.denoiseValid;
                            dv.temporal = rte->get("temporal") > 0.5f;
                            dv.historyFrames = std::clamp(rte->get("historyFrames"), 1.0f, 128.0f);
                            dv.fireflyClamp = std::max(rte->get("fireflyClamp"), 0.0f);
                            dv.iterations = std::min(int(std::lround(std::clamp(rte->get("denoiseIterations"), 0.0f, 5.0f))), iterCap);
                            dv.maxRoughness = view.maxRoughness;
                            dv.mirrorRoughness = view.mirrorRoughness;
                            dv.maxRadius = 8.0f * float(plan.width) / 320.0f + 8.0f;   // ~16 px at 320, ~32 at 960
                            RtDenoiseInputs di;
                            di.reflection = v.reflection; di.aux = v.aux; di.depth = depthTex; di.surfaceGbuffer = surfaceGBuffer_;
                            RtDenoiseResult dr;
                            stats_.rtHistoryReset = !dv.historyValid;
                            if (rtDenoise_->run(dv, di, v.denoise, dr)) {
                                reflection = dr.output;
                                denoised = true;
                                temporal = dv.temporal;
                                v.denoiseValid = true;
                                stats_.rtDenoiseIterations = dv.iterations;
                                stats_.rtDenoisePasses = dr.passes;
                            } else {
                                stats_.rtDenoiseReason = rtDenoise_->lastError();
                                v.denoiseValid = false;
                            }
                        }
                    }
                    if (!denoised && !stats_.rtDenoiseReason.empty()) {
                        static std::string lastDenoise;
                        if (lastDenoise != stats_.rtDenoiseReason) {
                            lastDenoise = stats_.rtDenoiseReason;
                            std::fprintf(stderr, "[postfx] rayTracedReflections denoiser inactive: %s\n", lastDenoise.c_str());
                        }
                    }
                } else if (v.denoiseValid) {
                    v.denoiseValid = false;   // history goes stale while off
                }
                stats_.rtDenoise = denoised;
                if (!denoised && rte->get("temporal") > 0.5f && !debugInstances && program(kRtTemporal).valid()) {
                    const int next = 1 - v.current;
                    ExtraU x{};
                    fillExtra(x, plan.width, plan.height);
                    std::memcpy(x.vp0, v.previousViewProj.m, sizeof v.previousViewProj.m);   // previous frame
                    put(x.p0, 1.0f / float(plan.width), 1.0f / float(plan.height), v.valid ? 1.0f : 0.0f, 0.85f);
                    const Target dst{v.history[next], plan.width, plan.height, gfx::PixelFormat::RGBA16F};
                    const int before = stats_.passes;
                    draw(set, dst, pipes_[kRtTemporal], &x, sizeof x,
                         {{0, v.reflection}, {1, v.history[v.current]}, {2, depthTex}});
                    if (stats_.passes > before) { v.current = next; reflection = v.history[next]; temporal = true; }
                }
                const Target out = target(set, kRtOut, w, h);
                if (!out.tex.valid()) return fail("composite target unavailable");
                ExtraU c{};
                fillExtra(c, w, h);
                const float maxRough = view.maxRoughness;
                put(c.p0, std::clamp(rte->get("intensity"), 0.0f, 1.0f), maxRough, maxRough * 0.75f, view.fogDensity);
                if (denoised) put(c.p1, 1.0f / float(w), 1.0f / float(h), 1.0f, 0);   // scene-size premultiplied image
                else put(c.p1, 1.0f / float(plan.width), 1.0f / float(plan.height), 0, debugInstances ? 1.0f : 0.0f);
                const int before = stats_.passes;
                draw(set, out, pipes_[kRtComposite], &c, sizeof c,
                     {{0, scene.tex}, {1, reflection}, {2, surfaceGBuffer_}, {3, specularWeight_},
                      {4, specularEnvironment_}, {5, depthTex}, {6, v.aux}});
                if (stats_.passes <= before) return fail("composite draw failed");
                scene = out;
                v.previousViewProj = f.viewProj;
                v.previousInvViewProj = inverseViewProjFrame;
                v.previousCameraPos = f.cameraPos;
                v.previousForward = forward;
                v.valid = true;
                ++v.frame;
                stats_.rtHybrid = hybrid;
                stats_.rtTemporal = temporal;
                stats_.rtWidth = plan.width; stats_.rtHeight = plan.height;
                if (plan.hybrid && !hybrid) stats_.rtReason = "hybrid unavailable (SSR hit variant), full mode used";
                stats_.rtSsrFallback = view.ssrFallback;
                return true;
            };
            stats_.rtReflections = encode();
            if (!stats_.rtReflections) {
                if (auto it = rtViews_.find(viewId_); it != rtViews_.end()) it->second.valid = false;
                static std::string lastReason;
                if (stats_.rtReason != lastReason) {
                    lastReason = stats_.rtReason;
                    std::fprintf(stderr, "[postfx] rayTracedReflections inactive: %s\n", lastReason.c_str());
                }
            }
        }
        rtFrameFresh_ = false;
        if (const PrismaEffect* r = find(PrismaType::ScreenSpaceReflections);
            !stats_.rtReflections && r && r->get("intensity") > 0 && depthTex.valid() && scene.tex.valid() && program(kSsr).valid()) {
            const Target reflected = target(set, kSsrOut, w, h);
            // Surface G-buffer (opt-in, surfaceGBuffer = 1): same-size texture of THIS frame only.
            const bool useGbuffer = r->get("surfaceGBuffer") > 0.5f && surfaceGBuffer_.valid() &&
                                    surfaceGBufferW_ == w && surfaceGBufferH_ == h && program(kSsrGbuffer).valid();
            stats_.ssrSurfaceGBuffer = useGbuffer;
            if (reflected.tex.valid()) {
                ExtraU x{};
                fillSsr(x, *r);
                // p3.w = 0: the forward model SSR already reflected the model pixels (PostFrame); the
                // G-buffer variant then leaves every model pixel to it (no double reflection, no mirror
                // on skin / cloth) and reflects only what the forward pass cannot (non-model surfaces).
                if (useGbuffer && f.forwardModelReflections) x.p3[3] = 0.0f;
                stats_.ssrSkipsModelPixels = useGbuffer && f.forwardModelReflections;
                const int before = stats_.passes;
                if (useGbuffer)
                    draw(set, reflected, pipes_[kSsrGbuffer], &x, sizeof x, {{0, scene.tex}, {1, depthTex}, {2, surfaceGBuffer_}});
                else
                    draw(set, reflected, pipes_[kSsr], &x, sizeof x, {{0, scene.tex}, {1, depthTex}});
                if (stats_.passes > before) { scene = reflected; ssrEncoded = true; }
            }
        }
    }

    // Invalidate per-camera HDR exposure BEFORE the current-frame meter.
    // Otherwise a camera jump can present one frame of stale adaptation.
    auto& motionView = motionViews_[viewId_];
    const float3 cameraDelta = f.cameraPos - motionView.previousCameraPos;
    const bool automaticCut = motionView.valid &&
        (!std::isfinite(cameraDelta.x) || !std::isfinite(cameraDelta.y) ||
         !std::isfinite(cameraDelta.z) ||
         dot(cameraDelta,cameraDelta) > 144.0f); // >12 presentation units
    if (automaticCut) {
        motionView.valid = false;
        ++motionView.cutEpoch;
        if (auto it = temporalViews_.find(viewId_); it != temporalViews_.end())
            it->second.valid = false;
        resetAutoExposure(viewId_);
    }

    dev.setGpuPassLabel("post.exposure");
    // ---- Stage 23: GPU-only HDR eye adaptation (linear scene -> log luminance
    // pyramid -> 1x1 exposure ping-pong). The 1x1 multiplier is applied in
    // composite BEFORE tone mapping; never post-process UI/HUD.
    gfx::TextureHandle automaticExposure;
    const PrismaEffect* autoEffect = find(PrismaType::AutoExposure);
    // Manual EV replaces the adapted factor but still belongs to the
    // authored AutoExposure effect. Explicit native false disables even a
    // profile-authored manual mode; the old GPU auto flag is not required
    // when the user explicitly selected fixed HDR exposure.
    const auto manualOverride = viewManualExposure_.find(viewId_);
    const bool inheritedManual=autoEffect&&(manualOverride!=viewManualExposure_.end()?
        manualOverride->second.enabled:autoEffect->get("manualExposure")>0.5f);
    const bool manualSelected=hdrFrame_&&autoEffect&&liveTuning_.outputManualMode(viewId_,inheritedManual);
    const float inheritedEV=autoEffect?(manualOverride!=viewManualExposure_.end()?
        manualOverride->second.ev:autoEffect->get("manualEV")):0.f;
    const float manualRawEV=manualSelected?liveTuning_.outputManualEV(viewId_,inheritedEV):0.f;
    // Guard both JSON and native-mutated profiles: NaN/Inf must never
    // propagate into scene-linear color or produce invalid HDR pixels.
    const float manualEV = std::isfinite(manualRawEV)
        ? std::clamp(manualRawEV,-12.0f,12.0f) : 0.0f;
    const bool preserveManualHistory=manualSelected&&(liveTuning_.hasManualOverride(viewId_)||liveTuning_.hdrExposureHold(viewId_));
    if(manualSelected&&!preserveManualHistory)resetAutoExposure(viewId_);
    const char* autoFlag = std::getenv("AIVERSE_PRISMA_AUTO_EXPOSURE");
    const bool autoRequested = hdrFrame_ && autoEffect && !manualSelected &&
        autoFlag && std::strcmp(autoFlag, "1") == 0;
    // Native stable-view overrides take precedence over volume/profile
    // fields, including an explicit false. Two cameras at the SAME world
    // position may therefore use independent cinematic exposure controls.
    const auto freezeOverride = viewExposureFreeze_.find(viewId_);
    const bool freezeRequested = autoRequested &&
        (liveTuning_.outputExposurePending(viewId_)||liveTuning_.hdrPending()||
         (freezeOverride != viewExposureFreeze_.end()
            ? freezeOverride->second
            : autoEffect->get("freezeExposure") > 0.5f));
    ExposureMeterRegion meterRegion{};
    if (autoEffect) {
        meterRegion.enabled = autoEffect->get("meterRegionEnabled") > 0.5f;
        meterRegion.centerX = autoEffect->get("meterCenterX");
        meterRegion.centerY = autoEffect->get("meterCenterY");
        meterRegion.radius = autoEffect->get("meterRadius");
        meterRegion.feather = autoEffect->get("meterFeather");
        meterRegion.outsideWeight = autoEffect->get("meterOutsideWeight");
        meterRegion.box = autoEffect->get("meterBox") > 0.5f;
        meterRegion.halfWidth = autoEffect->get("meterHalfWidth");
        meterRegion.halfHeight = autoEffect->get("meterHalfHeight");
    }
    if (const auto override = viewExposureMeterRegions_.find(viewId_);
        override != viewExposureMeterRegions_.end())
        meterRegion = override->second;
    const bool regionRequested = autoRequested && meterRegion.enabled;
    bool exposureFrozenThisFrame = false;
    bool exposureRegionMeteredThisFrame = false;
    if (freezeRequested) {
        // Reuse the last successful 1x1 exposure without encoding any
        // luminance pyramid or writing to a history currently sampled.
        // First render/camera cut resets valid and seeds exactly once below.
        if (auto it = exposureViews_.find(viewId_);
            it != exposureViews_.end() && it->second.valid &&
            it->second.history[it->second.current].valid()) {
            automaticExposure = it->second.history[it->second.current];
            it->second.time = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            exposureFrozenThisFrame = true;
        }
    }
    const bool histogramRequested = autoRequested && autoEffect->get("histogram") > 0.5f;
    bool histogramEncoded = false;
    // meterInterval N > 1: measure every Nth frame and keep the last adapted exposure between
    // meters. The adaptation time step spans the skipped frames, so speed in seconds is unchanged.
    if (!automaticExposure.valid() && autoRequested) {
        const int interval = std::clamp(int(autoEffect->get("meterInterval") + 0.5f), 1, 8);
        if (auto it = exposureViews_.find(viewId_); interval > 1 && it != exposureViews_.end() &&
            it->second.valid && it->second.history[it->second.current].valid() &&
            ++it->second.skipped < interval)
            automaticExposure = it->second.history[it->second.current];
    }
    if (!automaticExposure.valid() && autoRequested &&
        program(kExposureLog).valid() &&
        program(kExposureReduce).valid() && program(kExposureAdapt).valid()) {
        gfx::TextureHandle source = scene.tex;
        gfx::TextureHandle histogramSource;
        int histogramW = 0, histogramH = 0;
        int pw = w, ph = h;
        bool valid = source.valid();
        for (int level = 0; valid && (pw > 1 || ph > 1) && level < 15; ++level) {
            // 4:1 per axis where the source allows it: the four taps sit one source texel from the
            // block centre, so each bilinear fetch averages a 2x2 quad and one pass covers 4x4 texels
            // (half the passes of a 2:1 pyramid; each tiny pass costs a render-pass round trip).
            // The luminance pass takes log2 of those 2x2 radiance means (a metering-only bias).
            const int fx = pw >= 4 ? 4 : 2, fy = ph >= 4 ? 4 : 2;
            const int nextW = std::max(1, (pw + fx - 1) / fx);
            const int nextH = std::max(1, (ph + fy - 1) / fy);
            const Target mip = target(set, kExposureMip + level, nextW, nextH);
            if (!mip.tex.valid() || !depthFor(set, nextW, nextH).valid()) {
                valid = false;
                break;
            }
            ExposureMeterU measure{};
            put(measure.px, float(fx / 2) / float(pw), float(fy / 2) / float(ph), flip, 0);
            if (level == 0) {
                put(measure.p0, autoEffect->get("centerWeight"),
                    autoEffect->get("centerRadius"),
                    autoEffect->get("highlightRejection"),
                    meterRegion.outsideWeight);
                put(measure.sun, autoEffect->get("minMeterLogL"),
                    autoEffect->get("maxMeterLogL"),
                    autoEffect->get("highlightStartEV"),
                    autoEffect->get("highlightSoftnessEV"));
                put(measure.region, meterRegion.centerX,
                    meterRegion.centerY,
                    regionRequested ? meterRegion.radius : -1.0f,
                    meterRegion.feather);
                put(measure.regionBox, meterRegion.halfWidth,
                    meterRegion.halfHeight, meterRegion.box ? 1.0f : 0.0f, 0);
            }
            draw(set, mip, pipes_[level == 0 ? kExposureLog : kExposureReduce],
                 &measure, level == 0 ? sizeof measure : sizeof(SimpleU),
                 {{0, source}});
            source = mip.tex;
            // First pyramid level that fits 64 x 64 feeds the histogram.
            if (histogramRequested && !histogramSource.valid() && nextW <= 64 && nextH <= 64) {
                histogramSource = mip.tex; histogramW = nextW; histogramH = nextH;
            }
            pw = nextW; ph = nextH;
        }
        // A 1x1 scene input still needs logarithmic luminance encoding.
        if (valid && pw == w && ph == h) {
            const Target mip = target(set, kExposureMip, 1, 1);
            if (mip.tex.valid() && depthFor(set, 1, 1).valid()) {
                ExposureMeterU measure{};
                put(measure.px, 1, 1, flip, 0);
                put(measure.p0, autoEffect->get("centerWeight"),
                    autoEffect->get("centerRadius"),
                    autoEffect->get("highlightRejection"),
                    meterRegion.outsideWeight);
                put(measure.sun, autoEffect->get("minMeterLogL"),
                    autoEffect->get("maxMeterLogL"),
                    autoEffect->get("highlightStartEV"),
                    autoEffect->get("highlightSoftnessEV"));
                put(measure.region, meterRegion.centerX,
                    meterRegion.centerY,
                    regionRequested ? meterRegion.radius : -1.0f,
                    meterRegion.feather);
                put(measure.regionBox, meterRegion.halfWidth,
                    meterRegion.halfHeight, meterRegion.box ? 1.0f : 0.0f, 0);
                draw(set, mip, pipes_[kExposureLog], &measure, sizeof measure,
                     {{0, scene.tex}});
                source = mip.tex;
            } else valid = false;
        }
        // Avoid allocating or writing exposure history after a failed
        // mip reduction: a partially encoded pyramid must not be sampled.
        valid = valid && pw == 1 && ph == 1;
        if (!valid) {
            resetAutoExposure(viewId_);
        } else {
        if (histogramRequested && histogramSource.valid() &&
            program(kHistogram).valid() && program(kHistogramResolve).valid()) {
            const Target bins = target(set, kHistogramBins, 64, 1);
            const Target mean = target(set, kHistogramMean, 1, 1);
            if (bins.tex.valid() && mean.tex.valid()) {
                ExtraU hx{};
                put(hx.px, 1.0f / 64.0f, 1.0f, flip, 0);
                put(hx.p0, float(histogramW), float(histogramH),
                    autoEffect->get("minMeterLogL"), autoEffect->get("maxMeterLogL"));
                draw(set, bins, pipes_[kHistogram], &hx, sizeof hx, {{0, histogramSource}});
                ExtraU rx{};
                put(rx.px, 1.0f, 1.0f, flip, 0);
                put(rx.p0, autoEffect->get("histogramLow"), autoEffect->get("histogramHigh"), 0, 0);
                draw(set, mean, pipes_[kHistogramResolve], &rx, sizeof rx, {{0, bins.tex}});
                source = mean.tex;
                histogramEncoded = true;
            }
        }
        auto& exposureView = exposureViews_[viewId_];
        // History belongs to the stable view ID, not to the shared 1x1
        // Sized cache: same-resolution Scene/Game views never ping-pong
        // against each other's exposure or time delta.
        for (auto& handle : exposureView.history) {
            if (handle.valid()) continue;
            gfx::TextureDesc desc;
            desc.width = desc.height = 1;
            desc.format = gfx::PixelFormat::RGBA16F;
            desc.renderTarget = true;
            desc.filter = gfx::Filter::Nearest;
            desc.label = "prisma exposure camera history";
            handle = dev.createTexture(desc);
        }
        const int nextIndex = 1 - exposureView.current;
        const gfx::TextureHandle nextExposure = exposureView.history[nextIndex];
        const gfx::TextureHandle prevExposure = exposureView.history[exposureView.current];
        if (valid && nextExposure.valid() && prevExposure.valid() &&
            depthFor(set, 1, 1).valid()) {
            const double timeNow =
                std::chrono::duration<double>(std::chrono::steady_clock::now()
                    .time_since_epoch()).count();
            const float dt = exposureView.valid && exposureView.time > 0
                ? std::clamp(float(timeNow - exposureView.time), 0.0f, 0.1f)
                : 0.0f;
            SimpleU adapt{};
            // px.xy: partial dark adaptation (kExposureAdapt); darkAdaptation 0 = the old full adaptation.
            put(adapt.px, autoEffect->get("darkAdaptation"), autoEffect->get("darkEV"), flip, 0);
            put(adapt.p0, dt, autoEffect->get("speedUp"),
                autoEffect->get("speedDown"), exposureView.valid ? 1.0f : 0.0f);
            put(adapt.sun, autoEffect->get("keyValue"),
                autoEffect->get("minEV"), autoEffect->get("maxEV"),
                autoEffect->get("compensation"));
            const Target exposureOutput{nextExposure, 1, 1, gfx::PixelFormat::RGBA16F};
            draw(set, exposureOutput, pipes_[kExposureAdapt], &adapt, sizeof adapt,
                 {{0, source}, {1, exposureView.valid ? prevExposure : black_}});
            exposureView.current = nextIndex;
            exposureView.valid = true;
            exposureView.time = timeNow;
            exposureView.skipped = 0;
            automaticExposure = nextExposure;
            exposureRegionMeteredThisFrame = regionRequested;
        } else {
            exposureView.valid = false;
        }
        } // complete metering pyramid only
    } else if (!automaticExposure.valid()&&!preserveManualHistory&&
               !(!hdrFrame_&&liveTuning_.hdrExposureHold(viewId_))) {
        // No authored/usable meter this frame: preserve allocated storage,
        // but invalidate previous luminance for the next cold frame.
        resetAutoExposure(viewId_);
    }

    dev.setGpuPassLabel("post.velocity_motion");
    // ---- Stage 42: one camera/object velocity pass feeds both HDR temporal
    // reconstruction and shutter blur. Temporal history is keyed by viewId,
    // not shared by same-resolution Scene/Game cameras.
    Target src = scene;
    // The same camera cut already invalidated both velocity and exposure
    // before the GPU meter was encoded.
    const bool previousValid = motionView.valid &&
        motionView.width == w && motionView.height == h;
    const auto validInput = [&](const MotionTextureInput& input,
                                gfx::PixelFormat required) {
        if (!input.validFor(w,h,required)) return false;
        gfx::TextureInfo actual{};
        return !dev.textureInfo(input.texture,actual) ||
            (actual.width == w && actual.height == h &&
             actual.format == required);
    };
    const bool validVelocity = validInput(motionView.objectVelocity,
                                         gfx::PixelFormat::RGBA16F);
    const bool validReactive = validInput(motionView.reactiveMask,
                                         gfx::PixelFormat::RGBA8);
    effectReport.reactiveInputSupplied = motionView.reactiveMask.texture.valid();
    effectReport.reactiveInputAccepted = validReactive;
    effectReport.objectVelocityInputAccepted = validVelocity;
    effectReport.reactiveWithoutObjectVelocity = validReactive && !validVelocity;
    stats_.reactiveUsed=validReactive;
    bool motionBlurEncoded = false;
    bool depthOfFieldEncoded = false;
    bool dofMetricRequested = false;
    bool dofMetricEncoded = false;
    bool fxaaEncoded = false;
    const PrismaEffect* motionEffect = find(PrismaType::MotionBlur);
    const PrismaEffect* temporalEffect = find(PrismaType::TemporalResolve);

    const bool temporalFlag = prismaOptIn("AIVERSE_PRISMA_TEMPORAL");
    const bool motionRequested = hdrFrame_ && motionEffect &&
        prismaOptIn("AIVERSE_PRISMA_MOTION_BLUR") && motionEffect->get("intensity")>0 &&
        motionEffect->get("maxPixels")>0;
    const bool rejectedHistory = viewHistoryAdmissionRejected_.count(viewId_) != 0 ||
        (temporalViews_.count(viewId_) != 0 &&
         temporalViews_.at(viewId_).preflightRejected);
    const bool temporalRequested = hdrFrame_ && temporalEffect && temporalFlag && !rejectedHistory &&
        temporalEffect->get("historyWeight")>0;
    std::string dlssReason;
    const bool dlssWanted = !temporalRequested && dlssActive(&dlssReason);
    const gfx::TextureHandle sceneDepth = depthFor(set,w,h);
    const gfx::TextureHandle scratchDepth = depthFor(set,w,h,true);
    mat4 previousReceiverProjection=motionView.previousViewProj;
    bool mappedMacroMotion=false;
    if(temporalRequested&&previousValid){
        const auto old=temporalViews_.find(viewId_);
        if(old!=temporalViews_.end()&&old->second.valid&&
           old->second.width==outW&&old->second.height==outH&&
           old->second.inputWidth==w&&old->second.inputHeight==h&&
           !old->second.macroStamp.uncertain&&!f.macroTemporal.uncertain&&
           old->second.macroStamp.count==old->second.macroRigid.identity.count&&
           f.macroTemporal.count==f.macroRigidMotion.identity.count){
            mappedMacroMotion=macro::rigidMacroPreviousProjection(old->second.macroRigid,
                f.macroRigidMotion,motionView.previousViewProj,previousReceiverProjection);
        }
    }
    Target velocity;
    if (previousValid && (motionRequested || temporalRequested || dlssWanted) &&
        scene.tex.valid() && sceneDepth.valid() && scratchDepth.valid() &&
        program(kMotionVectors).valid()) {
        velocity=target(set,kMotionVelocity,w,h);
        if (velocity.tex.valid()) {
            MotionUniforms vectors{};
            put(vectors.px,1.0f/float(w),1.0f/float(h),flip,0);
            put(vectors.p0,dev.info().clipDepthZeroToOne?1.0f:0.0f,
                validVelocity&&!mappedMacroMotion?1.0f:0.0f,0,0);
            const mat4 inverseViewProj=f.viewProj.inverse();
            std::memcpy(vectors.inv0,inverseViewProj.m,sizeof inverseViewProj.m);
            std::memcpy(vectors.prev0,previousReceiverProjection.m,
                        sizeof previousReceiverProjection.m);
            gfx::PassDesc pass{};
            pass.colorTarget=velocity.tex;
            pass.depthTarget=scratchDepth; // cannot bind sampled scene depth as attachment
            pass.clearColor[0]=pass.clearColor[1]=pass.clearColor[2]=0;
            pass.clearColor[3]=1;
            dev.beginPass(pass);
            dev.setViewport({0,0,w,h});
            dev.setPipeline(pipes_[kMotionVectors]);
            dev.setVertexBuffer(triangle_);
            dev.setUniforms(0,&vectors,sizeof vectors);
            dev.setTexture(0,scene.tex);
            dev.setTexture(1,sceneDepth);
            dev.setTexture(2,validVelocity?motionView.objectVelocity.texture:black_);
            dev.draw(3);
            dev.endPass();
            ++stats_.passes;
        }
    }

    // Motion blur runs in internal render resolution before the temporal
    // upscale; both effects still share exactly one velocity pass.
    if (motionRequested && previousValid && velocity.tex.valid() &&
        sceneDepth.valid() && scratchDepth.valid() &&
        program(kMotionBlur).valid()) {
        const Target blurred=target(set,kMotionColor,w,h);
        if (blurred.tex.valid()) {
            MotionBlurU blur{};
            put(blur.px,1.0f/float(w),1.0f/float(h),flip,0);
            put(blur.p0,motionEffect->get("shutterScale"),
                motionEffect->get("maxPixels"),
                motionEffect->get("samples"),motionEffect->get("intensity"));
            put(blur.sun,motionEffect->get("depthThreshold"),
                motionEffect->get("reactiveStrength"),
                motionEffect->get("velocityDilation"),
                motionEffect->get("depthToleranceMeters"));
            const bool linearDepth=motionEffect->get("linearDepth")>0.5f &&
                f.depthFar>f.depthNear+0.001f &&
                (f.orthographic || f.depthNear>0.0f);
            put(blur.depthInfo,f.depthNear,f.depthFar,
                f.orthographic?1.0f:0.0f,linearDepth?1.0f:0.0f);
            // No reactive texture? Keep the historical shutter filter.
            // When supplied, optionally suppress neighboring samples
            // belonging to a different transparency coverage layer.
            put(blur.tapInfo,validReactive?
                    motionEffect->get("reactiveTapRejection"):0.0f,0,0,0);
            gfx::PassDesc pass{};
            pass.colorTarget=blurred.tex;
            pass.depthTarget=scratchDepth;
            pass.clearColor[0]=pass.clearColor[1]=pass.clearColor[2]=0;
            pass.clearColor[3]=1;
            dev.beginPass(pass);
            dev.setViewport({0,0,w,h});
            dev.setPipeline(pipes_[kMotionBlur]);
            dev.setVertexBuffer(triangle_);
            dev.setUniforms(0,&blur,sizeof blur);
            dev.setTexture(0,src.tex);
            dev.setTexture(1,velocity.tex);
            dev.setTexture(2,sceneDepth);
            dev.setTexture(3,validReactive?motionView.reactiveMask.texture:black_);
            dev.draw(3);
            dev.endPass();
            ++stats_.passes;
            src=blurred;
            motionBlurEncoded = true;
            effectReport.motionBlurReactiveEdgesEnabled = validReactive &&
                motionEffect->get("reactiveTapRejection") > 0.001f;
        }
    }
    dev.setGpuPassLabel("post.dof");
    // ---- Depth of Field: camera-linear focus plane (metricFocus)
    // while preserving the existing device-depth result for old profiles.
    // The scene depth texture must NEVER be attached for depth writes while
    // sampled, so a separate scratch depth attachment is used for this pass.
    if (const PrismaEffect* dof = find(PrismaType::DepthOfField)) {
        const auto lensDof = viewDepthOfField_.find(viewId_);
        const bool lensOverride = lensDof != viewDepthOfField_.end();
        const float dofMaxBlur = lensOverride ? lensDof->second.maxBlur
                                              : dof->get("maxBlur");
        if (prismaOptIn("AIVERSE_PRISMA_DOF") &&
            (!lensOverride || lensDof->second.enabled) &&
            dof->get("intensity") > 0.0f && dofMaxBlur > 0.0f &&
            program(kDepthOfField).valid()) {
            const Target destination = target(set, kDof, w, h);
            const auto sceneDepth = depthFor(set, w, h);
            const auto scratchDepth = depthFor(set, w, h, true);
            if (sceneDepth.valid() && scratchDepth.valid() &&
                destination.tex.valid() && src.tex.valid()) {
                DepthOfFieldU dofU{};
                put(dofU.px, 1.0f / float(w), 1.0f / float(h), flip, 0);
                put(dofU.p0, dof->get("focusDepth"),
                    dof->get("focusRange"), dofMaxBlur,
                    dof->get("intensity"));
                // RHI depth uses non-reversed window [0,1] on GL/Metal.
                // Orthographic bounds may be signed (e.g. -200..1000);
                // perspective near must be positive to linearize safely.
                const bool projectionValid =
                    std::isfinite(f.depthNear) && std::isfinite(f.depthFar) &&
                    f.depthFar > f.depthNear + 0.0001f &&
                    (f.orthographic || f.depthNear > 0.0f);
                const bool metricRequested =
                    lensOverride || dof->get("metricFocus") > 0.5f;
                const bool useMetricFocus = metricRequested && projectionValid;
                dofMetricRequested = metricRequested;
                put(dofU.depthInfo, f.depthNear, f.depthFar,
                    f.orthographic ? 1.0f : 0.0f, 0.0f);
                put(dofU.focusInfo,
                    lensOverride ? lensDof->second.focusDistance
                                 : dof->get("focusDistance"),
                    lensOverride ? lensDof->second.focusRangeMeters
                                 : dof->get("focusRangeMeters"),
                    dof->get("occlusionToleranceMeters"),
                    useMetricFocus ? 1.0f : 0.0f);
                gfx::PassDesc pass;
                pass.colorTarget = destination.tex;
                pass.depthTarget = scratchDepth;
                pass.clearColor[0] = pass.clearColor[1] = pass.clearColor[2] = 0;
                pass.clearColor[3] = 1;
                dev.beginPass(pass);
                dev.setViewport({0, 0, w, h});
                dev.setPipeline(pipes_[kDepthOfField]);
                dev.setVertexBuffer(triangle_);
                dev.setUniforms(0, &dofU, sizeof dofU);
                dev.setTexture(0, src.tex);
                dev.setTexture(1, sceneDepth);
                dev.draw(3);
                dev.endPass();
                ++stats_.passes;
                src = destination;
                depthOfFieldEncoded = true;
                dofMetricEncoded = useMetricFocus;
            }
        }
    }

    dev.setGpuPassLabel("post.fxaa");
    // ---- FXAA: the composite reads the anti-aliased image instead of the scene
    const PrismaEffect* smaaEffect = find(PrismaType::Smaa);
    const bool smaaWanted = smaaEffect && program(kSmaaEdge).valid() && program(kSmaaWeight).valid() &&
        program(kSmaaBlend).valid() && smaaTextures();
    if (const PrismaEffect* e = find(PrismaType::Fxaa); !hdrFrame_ && !smaaWanted && e && program(kFxaa).valid()) {
        SimpleU u{};
        put(u.px, 1.0f / float(w), 1.0f / float(h), flip, 0);
        put(u.p0, e->get("subpixel"), 0, 0, 0);
        const Target fxaaInput = src;
        const Target fxaaOutput = target(set, kAa, w, h);
        // Do not substitute a failed/invalid render target as the next
        // composite input. The previous scene remains the stable fallback.
        if (fxaaInput.tex.valid() && fxaaOutput.tex.valid() &&
            depthFor(set, w, h).valid()) {
            // Experimental Stage 14: only the SDR FXAA prepass uses the compiled
            // RenderGraph, with the same pipeline/uniforms/inputs as the fixed path.
            // Off by default; the fallback is kept for unsupported devices/errors.
            bool graphDrawn = false;
            const char* optIn = std::getenv("AIVERSE_PRISMA_GRAPH_FXAA");
            if (optIn && std::strcmp(optIn, "1") == 0 && fxaaOutput.tex.valid()) {
                const gfx::TextureHandle aaDepth = depthFor(set, w, h, true);
                if (aaDepth.valid()) {
                    PrismaRenderGraph graph;
                    const auto input = graph.addResource({
                        "scene-fxaa", PrismaGraphFormat::RGBA8,
                        static_cast<uint32_t>(w), static_cast<uint32_t>(h), true});
                    const auto output = graph.addResource({
                        "fxaa-output", PrismaGraphFormat::RGBA8,
                        static_cast<uint32_t>(w), static_cast<uint32_t>(h), true});
                    PrismaGraphPass fxaa;
                    fxaa.name = "fxaa";
                    fxaa.reads = {input};
                    fxaa.writes = {output};
                    graph.addPass(std::move(fxaa));
                    const auto plan = graph.compile();
                    // No graph-managed targets for this first pass: both handles
                    // already exist in the same per-view Sized allocator.
                    if (!set.graphExecutor) set.graphExecutor = std::make_unique<PrismaRhiExecutor>(dev);
                    auto& executor = *set.graphExecutor;
                    std::vector<gfx::TextureHandle> external{fxaaInput.tex, fxaaOutput.tex};
                    const auto run = executor.execute(
                        graph, plan, external,
                        [&](gfx::Device& gpu, PrismaGraphId,
                            const PrismaGraphDispatchView<gfx::TextureHandle>& view) {
                            gpu.setViewport({0, 0, w, h});
                            gpu.setPipeline(pipes_[kFxaa]);
                            gpu.setVertexBuffer(triangle_);
                            gpu.setUniforms(0, &u, sizeof u);
                            gpu.setTexture(0, view.resource(input));
                            gpu.draw(3);
                            return true;
                        },
                        [](gfx::Device&, PrismaGraphId,
                           const PrismaGraphDispatchView<gfx::TextureHandle>&) {
                            return false; // FXAA is raster-only.
                        },
                        aaDepth);
                    graphDrawn = run.success;
                    if (graphDrawn) ++stats_.passes;
                    else if (error_.empty()) error_ = run.error;
                }
            }
            if (!graphDrawn) {
                const int before = stats_.passes;
                draw(set, fxaaOutput, pipes_[kFxaa], &u, sizeof u, {{0, fxaaInput.tex}});
                fxaaEncoded = stats_.passes > before;
            } else fxaaEncoded = true;
            if (fxaaEncoded) src = fxaaOutput;
        } // valid SDR FXAA attachments only
    }

    dev.setGpuPassLabel("post.temporal");
    // Native-output temporal reconstruction runs after shutter blur and DoF
    // but BEFORE bloom, lens flare/streaks/halation, tilt-shift and sun
    // shafts: those read `src`, and reading the unresolved (jittered, noisy)
    // frame made their halos follow the per-frame jitter/noise (strobing
    // bloom around HDR LED strips). History is never sampled by later passes,
    // so they cannot shrink it.
    float2 fallbackJitter{};
    if (const auto it=temporalViews_.find(viewId_);
        it!=temporalViews_.end() && it->second.jitterActive)
        fallbackJitter=it->second.currentJitterUv;
    bool temporalResolved=false;
    const gfx::TextureHandle outputDepth = temporalRequested
        ? depthFor(set,outW,outH,true) : gfx::TextureHandle{};
    if (temporalRequested && src.tex.valid() && sceneDepth.valid() &&
        outputDepth.valid() && program(kTemporalResolve).valid()) {
        auto& history=temporalViews_[viewId_];
        if (history.width != outW || history.height != outH ||
            history.inputWidth != w || history.inputHeight != h) {
            for (auto& handle : history.history) retireTarget(handle);
            retireMacroReceiverHistory(history);
            history.width=outW;history.height=outH;
            history.inputWidth=w;history.inputHeight=h;
            history.valid=false;history.current=0;
        }
        for (auto& handle : history.history) {
            if (handle.valid()) continue;
            gfx::TextureDesc desc{};
            desc.width=outW;desc.height=outH;
            desc.format=gfx::PixelFormat::RGBA16F;
            desc.filter=gfx::Filter::Nearest;
            desc.renderTarget=true;
            desc.label="prisma temporal camera history";
            handle=dev.createTexture(desc);
        }
        const int next=1-history.current;
        const gfx::TextureHandle targetHistory=history.history[next];
        const gfx::TextureHandle previousHistory=history.history[history.current];
        if (targetHistory.valid() && previousHistory.valid()) {
            const bool receiverWanted=(stats_.macroReceiverReplayEncoded||stats_.macroReceiverMrtEncoded)&&
                w==outW&&h==outH&&!rasterSceneReady&&!motionRequested&&!motionBlurEncoded&&!depthOfFieldEncoded;
            bool receiverMode=receiverWanted&&prepareMacroReceiverHistory(history,w,h);
            const bool pointOptIn=prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_POINT_HISTORY");
            const bool unresolvedJitter=f.resolvedJitter.x==0.f&&f.resolvedJitter.y==0.f;
            const bool nativeJitterNow=receiverMode&&stats_.macroReceiverReplayEncoded&&
                !stats_.macroReceiverMrtEncoded&&pointOptIn&&
                prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_JITTER_HISTORY")&&history.jitterActive&&unresolvedJitter&&
                macro::nativeGraphJitterFrameMatches(f.macroReceivers.sources,f.viewProj,uint32_t(w),uint32_t(h),
                    history.currentJitterUv);
            macro::ReceiverMotionMappings mappings{};
            uint32_t mappedSources=0,mappedGraphs=0,mappedGraphPoints=0;
            const bool nativeJitterPair=nativeJitterNow&&history.receiverNativeJitterGrid&&
                macro::nativeGraphJitterFrameMatches(history.receiverSources,motionView.previousViewProj,
                    uint32_t(w),uint32_t(h),history.previousJitterUv);
            if(receiverMode&&history.valid&&previousValid&&history.receiverValid){
                // Exact graph grid mapping remains unjittered. Point
                // matching can cross two proven native jitter phases only.
                const bool noJitter=!history.jitterActive&&history.currentJitterUv.x==0.f&&history.currentJitterUv.y==0.f&&
                    history.previousJitterUv.x==0.f&&history.previousJitterUv.y==0.f&&unresolvedJitter&&
                    !history.receiverNativeJitterGrid;
                const macro::GraphReceiverMappingContext graph{f.viewProj,uint32_t(w),uint32_t(h),
                    pointOptIn,nativeJitterPair,nativeJitterPair?history.currentJitterUv:float2{},
                    nativeJitterPair?history.previousJitterUv:float2{}};
                mappedSources=macro::buildReceiverMotionMappings(f.macroReceivers.sources,
                    history.receiverSources,motionView.previousViewProj,mappings,
                    (noJitter||nativeJitterPair)?&graph:nullptr,&mappedGraphs,&mappedGraphPoints);
            }
            macro::SurfaceRayPlanarResolvePlan planarPlan{},secondPlan{};
            macro::SurfaceRayTriangleResolvePlan trianglePlan{};
            macro::SurfaceRayTriangleLargeMappings largeMappings{};
            macro::SurfaceRayTriangleLargeExtra largePatch{};
            gfx::TextureHandle virtualPage{};float4 virtualInfo{};bool virtualReused=false;
            gfx::PipelineHandle planarPipe{};
            const bool pairedRequested=macro::surfaceRayPlanarOptIn()&&
                prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_REINTERSECTION_RESOLVE");
            const bool adaptivePlanar=pairedRequested&&prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_REINTERSECTION_ADAPTIVE");
            const bool multiPlanar=pairedRequested&&prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_REINTERSECTION_MULTI");
            const bool triangleRequested=pairedRequested&&prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_TRIANGLE_RESOLVE");
            const bool largeTriangleRequested=triangleRequested&&
                prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_TRIANGLE_LARGE_RESOLVE")&&
                dev.maxUniformBytes()>=sizeof(LargeTriangleReceiverTemporalUniforms);
            const bool virtualTriangleRequested=triangleRequested&&macro::surfaceRayTriangleVirtualOptIn()&&
                prismaOptIn("AIVERSE_MACRO_SURFACE_RAY_TRIANGLE_VIRTUAL_RESOLVE")&&
                dev.maxUniformBytes()>=sizeof(VirtualTriangleReceiverTemporalUniforms)&&dev.maxFragmentTextureSlots()>=8&&
                dev.supports(gfx::PixelFormat::RGBA32F);
            if(!adaptivePlanar)history.planarBudget={};
            bool planarTimingUsed=false;double planarGpuMs=0.;
            uint32_t planarCap=macro::maxSurfaceRayPlanarResolveSites;
            if(receiverMode&&mappedGraphPoints&&pairedRequested){
                // If multi mode was explicitly requested, even a non-replay
                // receiver permutation must not silently use approximate
                // point rows without paired certificates.
                const bool pairReplay=stats_.macroReceiverReplayEncoded&&!stats_.macroReceiverMrtEncoded;
                if(pairReplay&&triangleRequested&&macro::surfaceRayTriangleReplayOptIn()&&
                   (virtualTriangleRequested||dev.maxUniformBytes()>=sizeof(TriangleReceiverTemporalUniforms))&&
                   macro::makeSurfaceRayTriangleResolvePlan(f.macroReceivers.sources,history.receiverSources,
                       mappings,uint32_t(w),uint32_t(h),trianglePlan,virtualTriangleRequested?
                           macro::maxSurfaceRayVirtualFaces:largeTriangleRequested?
                           macro::maxSurfaceRayTriangleLargeFaces:macro::maxSurfaceRayTriangleResolveFaces))
                    planarPlan=trianglePlan.base;
                else if(pairReplay)macro::makeSurfaceRayPlanarResolvePlan(f.macroReceivers.sources,history.receiverSources,
                    mappings,uint32_t(w),uint32_t(h),planarPlan,0,multiPlanar);
                if(multiPlanar||triangleRequested){
                    if(multiPlanar&&!trianglePlan.base.program&&planarPlan.program&&
                       dev.maxUniformBytes()>=sizeof(DualPlanarReceiverTemporalUniforms))
                        macro::makeSurfaceRayPlanarResolvePlan(f.macroReceivers.sources,history.receiverSources,
                            mappings,uint32_t(w),uint32_t(h),secondPlan,uint32_t(planarPlan.uniforms.gate.x),true);
                    const auto removed=macro::restrictSurfaceRayPlanarPointRows(mappings,planarPlan,secondPlan);
                    mappedSources-=removed;mappedGraphs-=removed;mappedGraphPoints-=removed;
                    // Canonical graph-key order avoids extra PSOs if projected
                    // coverage rankings of the two chosen sources swap.
                    if(secondPlan.program&&secondPlan.program->specializationKey()<planarPlan.program->specializationKey())
                        std::swap(planarPlan,secondPlan);
                }
            }
            // A STRATA point row is never allowed to reach the ordinary
            // approximate history consumer. Only a selected triangle plan
            // can keep it; a subsequent PSO/page failure removes that row.
            if(mappedGraphPoints){
                const auto removed=macro::restrictSurfaceRayStrataPointRows(mappings,f.macroReceivers.sources,trianglePlan.base);
                mappedSources-=removed;mappedGraphs-=removed;mappedGraphPoints-=removed;
            }
            const bool virtualTriangle=virtualTriangleRequested&&trianglePlan.patch&&
                trianglePlan.patch->faces.size()>macro::maxSurfaceRayTriangleResolveFaces;
            const bool largeTriangle=!virtualTriangle&&trianglePlan.patch&&
                trianglePlan.patch->faces.size()>macro::maxSurfaceRayTriangleResolveFaces;
            if(planarPlan.program){
                bool scheduleReady=true;
                if(adaptivePlanar){
                    const auto timing=scopedGpuTimings_.find(viewId_);
                    const bool present=timing!=scopedGpuTimings_.end();
                    auto& budget=history.planarBudget;
                    planarTimingUsed=budget.observe(present?timing->second.sampleSequence:0,
                        present?timing->second.lastGpuMs:0.,present?timing->second.gpuFenceAtRead:0,
                        dev.gpuCompletedFence(),temporalEffect->get("targetGpuMs"));
                    if(planarTimingUsed)planarGpuMs=timing->second.lastGpuMs;
                    planarCap=budget.cap;
                    scheduleReady=macro::applySurfaceRayPlanarResolveSchedule(planarPlan,uint32_t(w),uint32_t(h),
                        planarCap,budget.ordinal,true);
                    if(secondPlan.program)
                        scheduleReady=macro::applySurfaceRayPlanarResolveSchedule(secondPlan,uint32_t(w),uint32_t(h),
                            planarCap,budget.ordinal,true)&&scheduleReady;
                }
                if(largeTriangle){
                    // Charge the worst-case 18 neighbourhood rays times
                    // every competing face, not just the two final roots.
                    planarCap=macro::surfaceRayTriangleLargeSiteCap(planarCap,uint32_t(trianglePlan.patch->faces.size()));
                    scheduleReady=scheduleReady&&macro::applySurfaceRayPlanarResolveSchedule(planarPlan,
                        uint32_t(w),uint32_t(h),planarCap,history.planarBudget.ordinal,adaptivePlanar)&&
                        macro::compactSurfaceRayTriangleMappings(mappings,largeMappings)&&
                        macro::packSurfaceRayTriangleLargePatch(trianglePlan,largePatch);
                }
                if(virtualTriangle){
                    planarCap=std::min(planarCap,macro::maxSurfaceRayVirtualSites);
                    scheduleReady=scheduleReady&&macro::applySurfaceRayPlanarResolveSchedule(planarPlan,
                        uint32_t(w),uint32_t(h),planarCap,history.planarBudget.ordinal,adaptivePlanar);
                }
                // Shared global schedule: mutually exclusive receiver owner
                // branches can launch at most ONE pair at a scheduled pixel.
                if(secondPlan.program)scheduleReady=scheduleReady&&
                    secondPlan.sites==planarPlan.sites&&secondPlan.uniforms.gate.z==planarPlan.uniforms.gate.z&&
                    secondPlan.uniforms.n.w==planarPlan.uniforms.n.w;
                if(scheduleReady)planarPipe=macroPlanarReceiverProgram(*planarPlan.program,secondPlan.program,
                    trianglePlan.base.program!=nullptr,largeTriangle,virtualTriangle);
                if(planarPipe.valid()&&virtualTriangle){
                    const auto* source=macro::temporalReceiverByOwner(f.macroReceivers.sources,uint32_t(planarPlan.uniforms.gate.x));
                    if(source&&source->graphHistory.trianglePatch.get()==trianglePlan.patch)
                        virtualPage=macroVirtualTrianglePage(source->graphHistory.trianglePatch,virtualInfo,virtualReused);
                    if(!virtualPage.valid())planarPipe={};
                }
                if(!planarPipe.valid()){
                    if(macro::disableSurfaceRayPlanarResolveRow(planarPlan,mappings)){
                        --mappedSources;--mappedGraphs;--mappedGraphPoints;
                    }
                    if(macro::disableSurfaceRayPlanarResolveRow(secondPlan,mappings)){
                        --mappedSources;--mappedGraphs;--mappedGraphPoints;
                    }
                    planarPlan={};secondPlan={};trianglePlan={};
                }
            }
            const bool canUseHistory=history.valid&&previousValid&&velocity.tex.valid();
            const bool canonicalCompatible=mappedMacroMotion||
                macro::permitTemporalHistory(history.macroStamp,f.macroTemporal);
            bool useHistory=false;
            TemporalUniforms uniforms{};
            const auto encodeResolve=[&](bool local)->bool{
                useHistory=local?(history.valid&&previousValid&&history.receiverValid&&mappedSources>0):
                    (canUseHistory&&canonicalCompatible&&!(triangleRequested&&f.macroTemporal.involved()));
                put(uniforms.px,1.0f/float(outW),1.0f/float(outH),flip,local&&nativeJitterNow?1.f:0.f);
                // Mixed-owner spatial sharpening is not provenance-safe.
                put(uniforms.inputPx,1.0f/float(w),1.0f/float(h),
                    local?0.f:temporalEffect->get("reconstructionSharpness"),
                    local?(stats_.macroReceiverMrtEncoded?1.f:0.f):
                        (useHistory&&mappedMacroMotion?1.f:0.f));
                put(uniforms.p0,dev.info().clipDepthZeroToOne?1.0f:0.0f,
                    useHistory?1.0f:0.0f,temporalEffect->get("historyWeight"),
                    temporalEffect->get("reactiveStrength"));
                put(uniforms.sun,temporalEffect->get("depthThreshold"),
                    temporalEffect->get("motionScale"),validReactive?1.0f:0.0f,
                    temporalEffect->get("historyConfidence"));
                put(uniforms.jitter,history.currentJitterUv.x,history.currentJitterUv.y,
                    history.previousJitterUv.x,history.previousJitterUv.y);
                const mat4 inverseViewProj=f.viewProj.inverse();
                std::memcpy(uniforms.inv0,inverseViewProj.m,sizeof inverseViewProj.m);
                std::memcpy(uniforms.prev0,previousReceiverProjection.m,sizeof previousReceiverProjection.m);
                if(local){
                    gfx::RenderTargetPassDesc pass;
                    pass.colorCount=1;pass.colors[0].texture=targetHistory;
                    pass.colors[0].clearColor[3]=1.f;pass.depth.texture=outputDepth;
                    if(!dev.beginRenderTargets(pass))return false;
                    if(!dev.setPipelineChecked(planarPipe.valid()?planarPipe:pipes_[kMacroReceiverResolve])){dev.endPass();return false;}
                }else{
                    gfx::PassDesc pass{};
                    pass.colorTarget=targetHistory;pass.depthTarget=outputDepth;
                    pass.clearColor[3]=1.f;dev.beginPass(pass);dev.setPipeline(pipes_[kTemporalResolve]);
                }
                dev.setViewport({0,0,outW,outH});dev.setVertexBuffer(triangle_);
                if(local){
                    if(planarPipe.valid()&&virtualTriangle){
                        VirtualTriangleReceiverTemporalUniforms u{};u.planar.receiver.temporal=uniforms;
                        u.planar.receiver.mappings=mappings;u.planar.planar=planarPlan.uniforms;u.page=virtualInfo;
                        dev.setUniforms(0,&u,sizeof u);
                    }else if(planarPipe.valid()&&largeTriangle){
                        LargeTriangleReceiverTemporalUniforms u{};u.temporal=uniforms;u.mappings=largeMappings;
                        u.planar=planarPlan.uniforms;u.triangles=largePatch;
                        dev.setUniforms(0,&u,sizeof u);
                    }else if(planarPipe.valid()&&trianglePlan.base.program){
                        TriangleReceiverTemporalUniforms u{};u.receiver.temporal=uniforms;
                        u.receiver.mappings=mappings;u.planar=planarPlan.uniforms;u.triangle=trianglePlan.extra;
                        dev.setUniforms(0,&u,sizeof u);
                    }else if(planarPipe.valid()&&secondPlan.program){
                        DualPlanarReceiverTemporalUniforms u{};u.receiver.temporal=uniforms;
                        u.receiver.mappings=mappings;u.planar=planarPlan.uniforms;u.second=secondPlan.uniforms;
                        dev.setUniforms(0,&u,sizeof u);
                    }else if(planarPipe.valid()){
                        PlanarReceiverTemporalUniforms u{};u.receiver.temporal=uniforms;
                        u.receiver.mappings=mappings;u.planar=planarPlan.uniforms;
                        dev.setUniforms(0,&u,sizeof u);
                    }else{
                        ReceiverTemporalUniforms u{};u.temporal=uniforms;u.mappings=mappings;
                        dev.setUniforms(0,&u,sizeof u);
                    }
                }else dev.setUniforms(0,&uniforms,sizeof uniforms);
                dev.setTexture(0,src.tex);
                dev.setTexture(1,useHistory?previousHistory:black_);
                dev.setTexture(2,velocity.tex.valid()?velocity.tex:black_);
                dev.setTexture(3,sceneDepth);
                dev.setTexture(4,validReactive?motionView.reactiveMask.texture:black_);
                if(local){
                    dev.setTexture(5,f.macroReceivers.targets.metadata);
                    dev.setTexture(6,useHistory?history.receiverHistory:black_);
                    if(planarPipe.valid()&&virtualTriangle)dev.setTexture(7,virtualPage);
                }
                dev.draw(3);dev.endPass();++stats_.passes;
                return !local||dev.gpuHealthy();
            };
            // Failure in the optional permutation falls back to the existing
            // conservative stamp path; never publish partial receiver data.
            if(receiverMode&&!encodeResolve(true))receiverMode=false;
            if(!receiverMode)encodeResolve(false);
            stats_.macroTemporalHistoryEligible=useHistory&&f.macroTemporal.involved();
            stats_.macroTemporalHistoryRejected=canUseHistory&&!useHistory;
            stats_.macroRigidMotionUsed=useHistory&&mappedMacroMotion&&!receiverMode;
            stats_.macroReceiverHistoryUsed=receiverMode&&useHistory;
            stats_.macroReceiverMatchedSources=stats_.macroReceiverHistoryUsed?mappedSources:0u;
            stats_.macroSurfaceRayHistoryMappedSources=stats_.macroReceiverHistoryUsed?mappedGraphs:0u;
            stats_.macroSurfaceRayPointHistoryMappedSources=stats_.macroReceiverHistoryUsed?mappedGraphPoints:0u;
            stats_.macroSurfaceRayJitterHistoryMappedSources=stats_.macroReceiverHistoryUsed&&nativeJitterPair?mappedGraphPoints:0u;
            const bool pairedEncoded=stats_.macroReceiverHistoryUsed&&planarPipe.valid();
            stats_.macroSurfaceRayReintersectionMappedSources=pairedEncoded?(secondPlan.program?2u:1u):0u;
            stats_.macroSurfaceRayReintersectionSites=pairedEncoded?planarPlan.sites:0u;
            if(pairedEncoded){
                stats_.macroSurfaceRayReintersectionCap=planarCap;
                stats_.macroSurfaceRayReintersectionStride=uint32_t(planarPlan.uniforms.gate.z);
                stats_.macroSurfaceRayReintersectionPhaseCode=uint32_t(planarPlan.uniforms.n.w);
                stats_.macroSurfaceRayReintersectionAdaptive=adaptivePlanar;
                stats_.macroSurfaceRayReintersectionMulti=secondPlan.program!=nullptr;
                stats_.macroSurfaceRayReintersectionTriangleFaces=trianglePlan.patch?
                    uint32_t(trianglePlan.patch->faces.size()):0u;
                stats_.macroSurfaceRayReintersectionTriangleTestLimit=18u*planarPlan.sites*
                    (virtualTriangle?macro::maxSurfaceRayVirtualFaceVisits:stats_.macroSurfaceRayReintersectionTriangleFaces);
                if(virtualTriangle){
                    stats_.macroSurfaceRayReintersectionVirtualNodeLimit=18u*planarPlan.sites*macro::maxSurfaceRayVirtualNodeVisits;
                    stats_.macroSurfaceRayReintersectionVirtualPageBytes=uint32_t(virtualInfo.z*virtualInfo.w)*16u;
                    stats_.macroSurfaceRayReintersectionVirtualPageReused=virtualReused;
                }
                stats_.macroSurfaceRayReintersectionOwners={uint32_t(planarPlan.uniforms.gate.x),
                    uint32_t(secondPlan.uniforms.gate.x)};
                stats_.macroSurfaceRayReintersectionProjectedPixels={planarPlan.estimatedPixels,secondPlan.estimatedPixels};
                stats_.macroSurfaceRayReintersectionTimingUsed=adaptivePlanar&&planarTimingUsed;
                stats_.macroSurfaceRayReintersectionGpuMs=planarTimingUsed?planarGpuMs:0.;
                if(adaptivePlanar)history.planarBudget.encoded();
            }
            // Previous receiver texture is no longer sampled: overwrite it
            // in the SAME command stream, after canonical colour resolve.
            // Store exactly the stable output grid and validated D32 depth.
            bool stored=false;
            if(receiverMode&&history.receiverHistory.valid()){
                gfx::RenderTargetPassDesc pass;
                pass.colorCount=1;pass.colors[0].texture=history.receiverHistory;
                // All-zero packed metadata is explicitly invalid.
                pass.depth.texture=outputDepth;
                if(dev.beginRenderTargets(pass)){
                    if(dev.setPipelineChecked(pipes_[kMacroReceiverStore])){
                        dev.setViewport({0,0,outW,outH});dev.setVertexBuffer(triangle_);
                        dev.setUniforms(0,&uniforms,sizeof uniforms);
                        dev.setTexture(3,sceneDepth);dev.setTexture(5,f.macroReceivers.targets.metadata);
                        dev.draw(3);++stats_.passes;stored=dev.gpuHealthy();
                    }
                    dev.endPass();
                }
            }
            if(stored){
                history.receiverSources.assign(f.macroReceivers.sources.begin(),f.macroReceivers.sources.end());
                history.receiverValid=true;history.receiverNativeJitterGrid=nativeJitterNow;
            }else retireMacroReceiverHistory(history);
            stats_.macroReceiverHistoryStored=stored;
            history.current=next;
            history.valid=true;
            history.macroStamp=f.macroTemporal;
            history.macroRigid=f.macroRigidMotion;
            history.previousJitterUv=history.currentJitterUv;
            src={targetHistory,outW,outH,gfx::PixelFormat::RGBA16F};
            temporalResolved=true;
            stats_.temporalResolved=true;
            stats_.temporalUpscaled=outW>w || outH>h;
            stats_.temporalJittered=history.jitterActive;
            stats_.jitterPixelX=history.currentJitterUv.x*float(w);
            stats_.jitterPixelY=history.currentJitterUv.y*float(h);
        } else {history.valid=false;retireMacroReceiverHistory(history);}
    } else {
        // Release camera-owned HDR history if its effect is off or the
        // viewport switched to an unsupported quality/format.
        auto it=temporalViews_.find(viewId_);
        if (it!=temporalViews_.end()) {
            for(auto& handle:it->second.history)retireTarget(handle);
            retireMacroReceiverHistory(it->second);
            temporalViews_.erase(it);
        }
    }

    // ---- MACRO lens: depth-aware far-only defocus AFTER canonical history.
    // Never bake a view-dependent blur into the sharp temporal/receiver
    // history, and never apply a second blur over an authored LENS/DoF/tilt
    // effect. Only native-size HDR depth/colour grids are certified here.
    {
        auto focusSettings=macro::automaticMacroFocusSettings();
        focusSettings.enabled=prismaOptIn("AIVERSE_PRISMA_MACRO_FOCUS");
        if(const auto it=viewMacroFocus_.find(viewId_);it!=viewMacroFocus_.end())
            focusSettings=it->second;
        const auto plan=macro::planMacroFocus(f.macroFocus,focusSettings,f.depthNear,f.depthFar);
        if(plan.valid&&hdrFrame_&&dev.gpuHealthy()&&dev.supportsRenderTargetPasses()&&
           w==outW&&h==outH&&!rasterSceneReady&&!dlssWanted&&
           !motionBlurEncoded&&!depthOfFieldEncoded&&!find(PrismaType::DepthOfField)&&
           !find(PrismaType::TiltShift)&&viewDepthOfField_.count(viewId_)==0&&
           f.resolvedJitter.x==0.f&&f.resolvedJitter.y==0.f&&
           src.tex.valid()&&src.w==w&&src.h==h&&sceneDepth.valid()&&black_.valid()&&program(kMacroFocus).valid()){
            // Borrow the existing size-owned DoF colour target and scratch
            // depth; the actual sampled scene depth is never attached.
            const Target destination=target(set,kDof,w,h);
            const auto scratch=depthFor(set,w,h,true);
            gfx::TextureInfo depthInfo{};
            if(destination.tex.valid()&&destination.tex!=src.tex&&
               scratch.valid()&&scratch!=sceneDepth&&
               dev.textureInfo(sceneDepth,depthInfo)&&depthInfo.width==w&&depthInfo.height==h&&
               depthInfo.format==gfx::PixelFormat::Depth){
                auto bokeh=macro::planMacroBokeh(focusSettings,w,h,quality_==PrismaQuality::High);
                const uint8_t bokehCeiling=bokeh.tapLimit;
                const bool adaptBokeh=macro::macroBokehTimingAdaptive(focusSettings,bokeh);
                macro::MacroBokehGovernor bokehGovernor{};
                bool bokehTimingUsed=false;
                double bokehGpuMs=0.;
                if(adaptBokeh){
                    const auto timing=scopedGpuTimings_.find(viewId_);
                    const bool hasTiming=timing!=scopedGpuTimings_.end();
                    const uint64_t seq=hasTiming?timing->second.sampleSequence:0;
                    const auto prior=macroBokehViews_.find(viewId_);
                    if(previousBokehValid&&previousValid&&prior!=macroBokehViews_.end()&&
                       prior->second.governor.ceiling==bokehCeiling&&
                       prior->second.governor.targetGpuMs==focusSettings.bokehTargetGpuMs){
                        bokehGovernor=prior->second.governor;
                        const bool fresh=hasTiming&&macro::macroBokehTimingFresh(seq,
                            timing->second.gpuFenceAtRead,dev.gpuCompletedFence());
                        const double ms=hasTiming?timing->second.lastGpuMs:0.;
                        bokehTimingUsed=bokehGovernor.observe(seq,ms,fresh);
                        if(bokehTimingUsed)bokehGpuMs=ms;
                    }else{
                        // Baseline the current sequence: timings from before
                        // this lens policy/cut/extent may not steer it.
                        bokehGovernor.reset(bokehCeiling,focusSettings.bokehTargetGpuMs,seq);
                    }
                    bokeh.tapLimit=bokehGovernor.cap;
                }
                MacroFocusU u{};
                put(u.px,1.f/float(w),1.f/float(h),flip,float(uint8_t(focusSettings.bokehMode)));
                put(u.depthInfo,f.depthNear,f.depthFar,f.orthographic?1.f:0.f,float(bokeh.tapLimit));
                put(u.lens,plan.focusDistance,plan.projectionY,plan.minSharpRange,plan.sharpFraction);
                put(u.plane,focusSettings.focalPlaneSlope,focusSettings.fadeEndHalfHeightMetres,focusSettings.gradualFarDefocus?1.f:0.f,0);
                put(u.focus,plan.radiusCapPixels,plan.fullBlurHalfHeight,plan.autofocus?1.f:0.f,bokeh.compactSmallRadius?1.f:0.f);
                // Temporal resolves colour onto the unjittered grid, but
                // original D32 remains in current native sample positions.
                const float2 depthJitter=temporalResolved?fallbackJitter:float2{};
                const float spotPixels=macro::macroFocusSpotRadius(focusSettings,w,h);
                put(u.source,depthJitter.x,depthJitter.y,0,spotPixels);
                gfx::TextureHandle meteredFocus;
                MacroFocusView* meterView=nullptr;
                int meterIndex=0;bool meterUsedHistory=false;
                double meterTime=0;
                // Checked 1x1 GPU pass. Unsupported meter keeps the
                // original stateless centre-D32/fixed-focus shader.
                if(plan.autofocus&&focusSettings.responseSeconds>0.f&&
                   dev.supports(gfx::PixelFormat::RGBA32F)&&program(kMacroFocusMeter).valid()){
                    auto& mv=macroFocusViews_[viewId_];
                    for(auto& handle:mv.history)if(!handle.valid()){
                        gfx::TextureDesc td;td.width=td.height=1;
                        td.format=gfx::PixelFormat::RGBA32F;td.renderTarget=true;
                        td.filter=gfx::Filter::Nearest;td.label="MACRO per-view autofocus history";
                        handle=dev.createTexture(td);
                    }
                    const auto meterDepth=depthFor(set,1,1,true);
                    meterIndex=1-mv.current;
                    meterTime=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    const double elapsed=meterTime-mv.time;
                    meterUsedHistory=previousMacroFocusValid&&previousValid&&
                        mv.orthographic==f.orthographic&&mv.depthNear==f.depthNear&&mv.depthFar==f.depthFar&&
                        mv.spotPixels==spotPixels&&
                        macro::macroFocusHistoryContinuous(elapsed);
                    if(mv.history[0].valid()&&mv.history[1].valid()&&meterDepth.valid()&&meterDepth!=sceneDepth){
                        MacroFocusU mu=u;
                        mu.source[2]=meterUsedHistory?1.f:0.f;
                        mu.focus[3]=macro::macroFocusResponseAlpha(elapsed,focusSettings.responseSeconds);
                        gfx::RenderTargetPassDesc mp;
                        mp.colorCount=1;mp.colors[0].texture=mv.history[meterIndex];
                        mp.colors[0].clearColor[3]=0.f;mp.depth.texture=meterDepth;
                        if(dev.beginRenderTargets(mp)){
                            bool encoded=false;
                            if(dev.setPipelineChecked(pipes_[kMacroFocusMeter])){
                                dev.setViewport({0,0,1,1});dev.setVertexBuffer(triangle_);
                                dev.setUniforms(0,&mu,sizeof mu);
                                dev.setTexture(0,black_);dev.setTexture(1,sceneDepth);
                                dev.setTexture(2,meterUsedHistory?mv.history[mv.current]:black_);
                                dev.draw(3);encoded=dev.gpuHealthy();
                            }
                            dev.endPass();
                            if(encoded&&dev.gpuHealthy()){
                                meteredFocus=mv.history[meterIndex];meterView=&mv;
                                ++stats_.passes;
                            }
                        }
                    }
                }
                u.source[2]=meteredFocus.valid()?1.f:0.f;
                gfx::RenderTargetPassDesc pass;
                pass.colorCount=1;pass.colors[0].texture=destination.tex;
                pass.colors[0].clearColor[3]=1.f;pass.depth.texture=scratch;
                if(dev.beginRenderTargets(pass)){
                    bool encoded=false;
                    if(dev.setPipelineChecked(pipes_[kMacroFocus])){
                        dev.setViewport({0,0,w,h});dev.setVertexBuffer(triangle_);
                        dev.setUniforms(0,&u,sizeof u);
                        dev.setTexture(0,src.tex);dev.setTexture(1,sceneDepth);
                        dev.setTexture(2,meteredFocus.valid()?meteredFocus:black_);
                        dev.draw(3);encoded=dev.gpuHealthy();
                    }
                    dev.endPass();
                    if(encoded&&dev.gpuHealthy()){
                        src=destination;++stats_.passes;++stats_.effects;
                        stats_.macroFocusEncoded=true;stats_.macroFocusAutoDepth=plan.autofocus;
                        if(meterView){
                            meterView->current=meterIndex;meterView->valid=true;meterView->time=meterTime;
                            meterView->orthographic=f.orthographic;meterView->depthNear=f.depthNear;meterView->depthFar=f.depthFar;
                            meterView->spotPixels=spotPixels;stats_.macroFocusSpotPixels=spotPixels;
                            stats_.macroFocusMeterEncoded=true;stats_.macroFocusHistoryUsed=meterUsedHistory;
                        }
                        stats_.macroFocusTier=plan.tier;
                        stats_.macroFocusBokehMode=uint8_t(focusSettings.bokehMode);
                        stats_.macroFocusBokehTapLimit=bokeh.tapLimit;
                        stats_.macroFocusBokehBudget=uint8_t(focusSettings.bokehBudget);
                        stats_.macroFocusBokehCompact=bokeh.compactSmallRadius;
                        stats_.macroFocusBokehCeiling=bokehCeiling;
                        stats_.macroFocusBokehTimingAdaptive=adaptBokeh;
                        stats_.macroFocusBokehTimingUsed=bokehTimingUsed;
                        stats_.macroFocusBokehTimingLimited=bokeh.tapLimit<bokehCeiling;
                        stats_.macroFocusBokehGpuMs=bokehGpuMs;
                        if(adaptBokeh)macroBokehViews_[viewId_]={bokehGovernor,true};
                        else macroBokehViews_.erase(viewId_);
                        stats_.macroFocusRadiusCapPixels=plan.radiusCapPixels;
                        stats_.macroFocusReferenceRadiusPixels=plan.referenceRadiusPixels;
                        stats_.macroFocusReferenceDistanceMetres=plan.focusDistance;
                        stats_.macroFocusReferenceSharpRangeMetres=plan.referenceSharpRange;
                    }
                }
            }
        }
    }

    dev.setGpuPassLabel("post.bloom");
    // ---- bloom: prefilter -> dual-filter down chain -> up chain
    gfx::TextureHandle bloomTex;
    float bloomNorm = 1;
    const PrismaEffect* bloom = find(PrismaType::Bloom);
    if (bloom && program(kPrefilter).valid() && program(kDown).valid() && program(kUp).valid()) {
        // A frame without HDR holds display colours: "light" squares them back to light, scaled so that white gives 1.
        const bool asLight = !hdrFrame_ && bloom->get("light") > 0.5f;
        const float lightGain = asLight ? 1.0f / std::max(1.0f - bloom->get("threshold"), 0.01f) : 0.0f;
        const BloomPlan plan = bloomPlan(quality_, asLight);
        const char* chainFlag = std::getenv("AIVERSE_PRISMA_GRAPH_BLOOM_CHAIN");
        const bool chainEnabled = chainFlag && std::strcmp(chainFlag, "1") == 0;
        const char* poolFlag = std::getenv("AIVERSE_PRISMA_GRAPH_BLOOM_POOL");
        const bool pooledBloom = chainEnabled && poolFlag && std::strcmp(poolFlag, "1") == 0;
        bloomLight_ = asLight;
        std::vector<Target> down;
        int lw = std::max(1, w / plan.startDiv), lh = std::max(1, h / plan.startDiv);
        for (int i = 0; i < plan.levels && lw >= 2 && lh >= 2; ++i, lw /= 2, lh /= 2) {
            if (pooledBloom) {
                Target descriptor;
                descriptor.w = lw; descriptor.h = lh;
                down.push_back(descriptor);
            } else {
                down.push_back(target(set, kBloomDown + i, lw, lh));
            }
        }
        if (!down.empty()) {
            // Stage 16: opt-in complete Bloom graph. All physical textures
            // remain in the existing per-viewport Sized cache; the graph
            // handles pass dependencies/order, not cross-frame ownership.
            bool bloomChainHandled = false;
            if (chainEnabled && src.tex.valid()) {
                const PrismaGraphFormat format =
                    hdrFrame_ ? PrismaGraphFormat::RGBA16F : PrismaGraphFormat::RGBA8;
                std::vector<PrismaBloomMip> mipSizes;
                mipSizes.reserve(down.size());
                for (const auto& mip : down)
                    mipSizes.push_back({static_cast<uint32_t>(mip.w),
                                        static_cast<uint32_t>(mip.h)});
                // Only recompile when viewport dimensions, HDR mode or the
                // quality-dependent mip layout change. Per-frame uniforms and
                // texture handles remain dynamic.
                auto& cache = set.bloomGraph;
                if (cache.configure(static_cast<uint32_t>(src.w),
                                    static_cast<uint32_t>(src.h), format, mipSizes,
                                    pooledBloom)) {
                std::vector<Target> upTargets(down.size());
                for (size_t i = 0; i + 1 < down.size(); ++i) {
                    if (pooledBloom) {
                        upTargets[i].w = down[i].w;
                        upTargets[i].h = down[i].h;
                    } else {
                        upTargets[i] = target(set, kBloomUp + static_cast<int>(i),
                                              down[i].w, down[i].h);
                    }
                }

                std::vector<gfx::TextureHandle> handles(
                    cache.graph().resources().size());
                handles[cache.sourceId()] = src.tex;
                for (size_t i = 0; i < down.size(); ++i)
                    handles[cache.downIds()[i]] = down[i].tex;
                for (size_t i = 0; i + 1 < down.size(); ++i)
                    handles[cache.upIds()[i]] = upTargets[i].tex;

                struct BloomGraphOp {
                    Prog pipeline;
                    Target destination;
                    SimpleU uniforms;
                    PrismaGraphId input0;
                    PrismaGraphId input1;
                };
                std::vector<BloomGraphOp> ops;
                ops.reserve(cache.operations().size());
                const float scatter = 0.3f + 0.7f * bloom->get("radius");
                for (const auto& binding : cache.operations()) {
                    const size_t i = binding.mipIndex;
                    const bool upsample = binding.type == PrismaBloomPassType::Upsample;
                    Target destination = upsample ? upTargets[i] : down[i];
                    SimpleU bu{};
                    Prog pipeline = kPrefilter;
                    if (binding.type == PrismaBloomPassType::Prefilter) {
                        put(bu.px, float(plan.startDiv) * 0.5f / float(w),
                            float(plan.startDiv) * 0.5f / float(h), flip, 0);
                        put(bu.p0, bloom->get("threshold"), bloom->get("knee"), lightGain, 0);
                    } else if (binding.type == PrismaBloomPassType::Downsample) {
                        pipeline = kDown;
                        put(bu.px, 1.0f / float(down[i-1].w),
                            1.0f / float(down[i-1].h), flip, 0);
                    } else {
                        pipeline = kUp;
                        const Target low = (i + 1 == down.size() - 1)
                            ? down.back() : upTargets[i+1];
                        put(bu.px, 1.0f / float(low.w),
                            1.0f / float(low.h), flip, 0);
                        put(bu.p0, scatter, 0, 0, 0);
                    }
                    ops.push_back({pipeline, destination, bu,
                                   binding.input0, binding.input1});
                }
                const auto& graphPlan = cache.plan();
                std::vector<gfx::TextureHandle> depths;
                bool ready = graphPlan.valid;
                if (ready) for (const auto& op : ops) {
                    const auto depth = depthFor(set, op.destination.w, op.destination.h, true);
                    depths.push_back(depth);
                    ready = ready && depth.valid() &&
                        (pooledBloom || op.destination.tex.valid());
                }
                for (size_t id = 0; id < handles.size(); ++id)
                    if (cache.graph().resources()[id].external)
                        ready = ready && handles[id].valid();
                if (ready) {
                    if (!set.graphExecutor) set.graphExecutor = std::make_unique<PrismaRhiExecutor>(dev);
                    auto& executor = *set.graphExecutor;
                    const auto run = executor.execute(
                        cache.graph(), graphPlan, handles,
                        [&](gfx::Device& gpu, PrismaGraphId id,
                            const PrismaGraphDispatchView<gfx::TextureHandle>& view) {
                            const auto& op = ops[id];
                            gpu.setViewport({0, 0, op.destination.w, op.destination.h});
                            gpu.setPipeline(pipes_[op.pipeline]);
                            gpu.setVertexBuffer(triangle_);
                            gpu.setUniforms(0, &op.uniforms, sizeof op.uniforms);
                            gpu.setTexture(0, view.resource(op.input0));
                            if (op.input1 != kInvalidPrismaGraphId)
                                gpu.setTexture(1, view.resource(op.input1));
                            gpu.draw(3);
                            return true;
                        },
                        [](gfx::Device&, PrismaGraphId,
                           const PrismaGraphDispatchView<gfx::TextureHandle>&) {
                            return false;
                        }, {}, true,
                        [&](PrismaGraphId id) { return depths[id]; });
                    if (run.success) {
                        stats_.passes += static_cast<int>(run.passes);
                        bloomTex = pooledBloom ? run.resources[cache.outputId()] :
                            ((down.size() == 1) ? down.back().tex : upTargets[0].tex);
                        bloomNorm = 0.0f;
                        for (size_t k = 0; k < down.size(); ++k)
                            bloomNorm += std::pow(scatter, float(k));
                        bloomChainHandled = true;
                    } else {
                        if (error_.empty()) error_ = run.error;
                        // Never repeat a partially submitted GPU graph.
                        bloomChainHandled = run.passes > 0;
                        stats_.passes += static_cast<int>(run.passes);
                    }
                }
                } // compiled/cached Bloom graph is valid
            }
            if (!bloomChainHandled) {
            if (pooledBloom) for (size_t i = 0; i < down.size(); ++i)
                down[i] = target(set, kBloomDown + static_cast<int>(i),
                                 down[i].w, down[i].h);
            SimpleU u{};
            const float spread = float(plan.startDiv) * 0.5f;
            put(u.px, spread / float(w), spread / float(h), flip, 0);
            put(u.p0, bloom->get("threshold"), bloom->get("knee"), lightGain, 0);
            // Stage 15: optionally route bloom's *first* prefilter pass
            // through the same graph/RHI contract used by experimental FXAA.
            // The remaining bloom down/up passes keep the existing path.
            bool bloomGraphDrawn = false;
            const char* bloomOptIn = std::getenv("AIVERSE_PRISMA_GRAPH_BLOOM_PREFILTER");
            if (bloomOptIn && std::strcmp(bloomOptIn, "1") == 0 &&
                src.tex.valid() && down[0].tex.valid()) {
                const gfx::TextureHandle prefilterDepth =
                    depthFor(set, down[0].w, down[0].h, true);
                if (prefilterDepth.valid()) {
                    PrismaRenderGraph graph;
                    const PrismaGraphFormat pixelFormat =
                        hdrFrame_ ? PrismaGraphFormat::RGBA16F : PrismaGraphFormat::RGBA8;
                    const auto input = graph.addResource({
                        "bloom-source", pixelFormat,
                        static_cast<uint32_t>(src.w), static_cast<uint32_t>(src.h), true});
                    const auto output = graph.addResource({
                        "bloom-prefilter", pixelFormat,
                        static_cast<uint32_t>(down[0].w),
                        static_cast<uint32_t>(down[0].h), true});
                    PrismaGraphPass prefilter;
                    prefilter.name = "bloom-prefilter";
                    prefilter.reads = {input};
                    prefilter.writes = {output};
                    graph.addPass(std::move(prefilter));
                    const auto graphPlan = graph.compile();
                    if (!set.graphExecutor) set.graphExecutor = std::make_unique<PrismaRhiExecutor>(dev);
                    auto& executor = *set.graphExecutor;
                    const std::vector<gfx::TextureHandle> external{
                        src.tex, down[0].tex};
                    const auto result = executor.execute(
                        graph, graphPlan, external,
                        [&](gfx::Device& gpu, PrismaGraphId,
                            const PrismaGraphDispatchView<gfx::TextureHandle>& view) {
                            gpu.setViewport({0, 0, down[0].w, down[0].h});
                            gpu.setPipeline(pipes_[kPrefilter]);
                            gpu.setVertexBuffer(triangle_);
                            gpu.setUniforms(0, &u, sizeof u);
                            gpu.setTexture(0, view.resource(input));
                            gpu.draw(3);
                            return true;
                        },
                        [](gfx::Device&, PrismaGraphId,
                           const PrismaGraphDispatchView<gfx::TextureHandle>&) {
                            return false;
                        },
                        prefilterDepth);
                    bloomGraphDrawn = result.success;
                    if (bloomGraphDrawn) ++stats_.passes;
                    else if (error_.empty()) error_ = result.error;
                }
            }
            if (!bloomGraphDrawn)
                draw(set, down[0], pipes_[kPrefilter], &u, sizeof u, {{0, src.tex}});
            for (size_t i = 1; i < down.size(); ++i) {
                put(u.px, 1.0f / float(down[i - 1].w), 1.0f / float(down[i - 1].h), flip, 0);
                draw(set, down[i], pipes_[kDown], &u, sizeof u, {{0, down[i - 1].tex}});
            }
            const float scatter = 0.3f + 0.7f * bloom->get("radius");
            Target low = down.back();
            for (int i = int(down.size()) - 2; i >= 0; --i) {
                const Target up = target(set, kBloomUp + i, down[size_t(i)].w, down[size_t(i)].h);
                put(u.px, 1.0f / float(low.w), 1.0f / float(low.h), flip, 0);
                put(u.p0, scatter, 0, 0, 0);
                draw(set, up, pipes_[kUp], &u, sizeof u, {{0, low.tex}, {1, down[size_t(i)].tex}});
                low = up;
            }
            bloomTex = low.tex;
            bloomNorm = 0;
            for (size_t k = 0; k < down.size(); ++k) bloomNorm += std::pow(scatter, float(k));
            } // legacy Bloom chain
        }
    }

    dev.setGpuPassLabel("post.lens");
    // ---- 2026-11-22: lens flare ghosts, anamorphic streaks, halation. Each takes its own
    // bright pass of the current image and is added in the final composite (HDR: before
    // tone mapping), so lens dirt can modulate flare and bloom together.
    gfx::TextureHandle flareTex, streakTex, haloTex;
    if (const PrismaEffect* fl = find(PrismaType::LensFlare);
        fl && fl->get("intensity") > 0 && src.tex.valid() &&
        program(kPrefilter).valid() && program(kFlareGhost).valid() && program(kBlur).valid()) {
        const FlarePlan plan = flarePlan(quality_);
        const int fw = std::max(2, w / plan.div), fh = std::max(2, h / plan.div);
        const Target a = target(set, kFlare0, fw, fh), b = target(set, kFlare1, fw, fh), c = target(set, kFlare2, fw, fh);
        if (a.tex.valid() && b.tex.valid() && c.tex.valid()) {
            SimpleU pre{};
            put(pre.px, 0.5f / float(fw), 0.5f / float(fh), flip, 0);
            put(pre.p0, fl->get("threshold"), 0.5f, 0, 0);
            draw(set, a, pipes_[kPrefilter], &pre, sizeof pre, {{0, src.tex}});
            ExtraU g{};
            put(g.px, 1.0f / float(fw), 1.0f / float(fh), flip, 0);
            put(g.p0, std::round(fl->get("ghosts")), fl->get("ghostSpacing"), fl->get("halo"), fl->get("haloWidth"));
            put(g.p1, fl->get("chromatic"), float(w) / float(h), 0, 0);
            draw(set, b, pipes_[kFlareGhost], &g, sizeof g, {{0, a.tex}});
            for (int i = 0; i < plan.blurPasses; ++i) {
                SimpleU bh{};
                put(bh.px, 1.0f / float(fw), 1.0f / float(fh), flip, 0);
                put(bh.p0, 1.5f, 0, 0, 0);
                draw(set, c, pipes_[kBlur], &bh, sizeof bh, {{0, b.tex}});
                put(bh.p0, 0, 1.5f, 0, 0);
                draw(set, b, pipes_[kBlur], &bh, sizeof bh, {{0, c.tex}});
            }
            flareTex = b.tex;
        }
    }
    if (const PrismaEffect* st = find(PrismaType::AnamorphicStreaks);
        st && st->get("intensity") > 0 && src.tex.valid() && program(kPrefilter).valid() && program(kBlur).valid()) {
        const StreakPlan plan = streakPlan(quality_);
        const int sw = std::max(2, w / plan.div), sh = std::max(2, h / (plan.div * 2));
        const Target a = target(set, kStreak0, sw, sh), b = target(set, kStreak1, sw, sh);
        if (a.tex.valid() && b.tex.valid()) {
            SimpleU pre{};
            put(pre.px, 0.5f / float(sw), 0.5f / float(sh), flip, 0);
            put(pre.p0, st->get("threshold"), 0.5f, 0, 0);
            draw(set, a, pipes_[kPrefilter], &pre, sizeof pre, {{0, src.tex}});
            // Horizontal only, the spread doubles each pass (tripling left gaps between the
            // five taps and smeared the whole row): streaks of ~2^passes * 6 texels.
            const float base = 0.6f + 2.4f * st->get("length");
            Target from = a, to = b;
            for (int i = 0; i < plan.passes; ++i) {
                SimpleU bu{};
                put(bu.px, 1.0f / float(sw), 1.0f / float(sh), flip, 0);
                put(bu.p0, base * std::pow(2.0f, float(i)) * (float(sw) / 480.0f + 0.5f), 0, 0, 0);
                draw(set, to, pipes_[kBlur], &bu, sizeof bu, {{0, from.tex}});
                std::swap(from, to);
            }
            streakTex = from.tex;
        }
    }
    if (const PrismaEffect* ha = find(PrismaType::Halation);
        ha && ha->get("intensity") > 0 && src.tex.valid() && program(kPrefilter).valid() && program(kBlur).valid()) {
        const int hw = std::max(2, w / 2), hh = std::max(2, h / 2);
        const Target a = target(set, kHalo0, hw, hh), b = target(set, kHalo1, hw, hh);
        if (a.tex.valid() && b.tex.valid()) {
            SimpleU pre{};
            put(pre.px, 0.5f / float(hw), 0.5f / float(hh), flip, 0);
            put(pre.p0, ha->get("threshold"), 0.6f, 0, 0);
            draw(set, a, pipes_[kPrefilter], &pre, sizeof pre, {{0, src.tex}});
            const float spread = 0.8f + 4.0f * ha->get("radius");
            SimpleU bu{};
            put(bu.px, 1.0f / float(hw), 1.0f / float(hh), flip, 0);
            put(bu.p0, spread, 0, 0, 0);
            draw(set, b, pipes_[kBlur], &bu, sizeof bu, {{0, a.tex}});
            put(bu.p0, 0, spread, 0, 0);
            draw(set, a, pipes_[kBlur], &bu, sizeof bu, {{0, b.tex}});
            haloTex = a.tex;
        }
    }

    dev.setGpuPassLabel("post.tiltShift");
    // ---- tilt-shift: downsample + one separable gaussian (H, V)
    gfx::TextureHandle tiltTex;
    const PrismaEffect* tilt = find(PrismaType::TiltShift);
    if (tilt && program(kDown).valid() && program(kBlur).valid()) {
        const BlurPlan plan = tiltBlurPlan(quality_);
        const Target a = target(set, kTilt0, w / plan.div, h / plan.div), b = target(set, kTilt1, w / plan.div, h / plan.div);
        SimpleU u{};
        put(u.px, float(plan.div) * 0.5f / float(w), float(plan.div) * 0.5f / float(h), flip, 0);
        const SimpleU downU = u;
        const float spread = (0.5f + 2.0f * tilt->get("blur")) * (plan.div == 2 ? 2.0f : 1.0f);   // same radius on screen
        put(u.px, 1.0f / float(a.w), 1.0f / float(a.h), flip, 0);
        // A stretched five-tap kernel duplicates thin HDR highlights. Sample
        // contiguous texel pairs in both axes at the requested standard deviation.
        const float sigma = 1.7f * spread;
        put(u.p0, 1, 0, sigma, 0);
        const SimpleU horizontalU = u;
        put(u.p0, 0, 1, sigma, 0);
        const SimpleU verticalU = u;

        bool graphHandled = false;
        const char* graphFlag = std::getenv("AIVERSE_PRISMA_GRAPH_TILT_SHIFT");
        if (graphFlag && std::strcmp(graphFlag, "1") == 0 &&
            src.tex.valid() && a.tex.valid() && b.tex.valid()) {
            const auto depth = depthFor(set, a.w, a.h, true);
            if (depth.valid()) {
                const auto format = hdrFrame_ ? PrismaGraphFormat::RGBA16F :
                                                PrismaGraphFormat::RGBA8;
                PrismaRenderGraph graph;
                const auto source = graph.addResource({
                    "tilt-source", format, static_cast<uint32_t>(src.w),
                    static_cast<uint32_t>(src.h), true});
                const auto down = graph.addResource({
                    "tilt-down", format, static_cast<uint32_t>(a.w),
                    static_cast<uint32_t>(a.h), true});
                const auto horizontal = graph.addResource({
                    "tilt-horizontal", format, static_cast<uint32_t>(b.w),
                    static_cast<uint32_t>(b.h), true});
                const auto output = graph.addResource({
                    "tilt-output", format, static_cast<uint32_t>(a.w),
                    static_cast<uint32_t>(a.h), true});
                auto pass = [&](const char* name, PrismaGraphId input,
                                PrismaGraphId dest) {
                    PrismaGraphPass p; p.name = name;
                    p.reads = {input}; p.writes = {dest};
                    graph.addPass(std::move(p));
                };
                pass("tilt-downsample", source, down);
                pass("tilt-blur-horizontal", down, horizontal);
                pass("tilt-blur-vertical", horizontal, output);
                // The two logical versions of A alias the same existing
                // physical target, but their lifetimes never overlap.
                const std::vector<gfx::TextureHandle> handles{
                    src.tex, a.tex, b.tex, a.tex};
                if (!set.graphExecutor)
                    set.graphExecutor = std::make_unique<PrismaRhiExecutor>(dev);
                const auto result = set.graphExecutor->execute(
                    graph, graph.compile(), handles,
                    [&](gfx::Device& gpu, PrismaGraphId id,
                        const PrismaGraphDispatchView<gfx::TextureHandle>& view) {
                        const SimpleU& params = id == 0 ? downU :
                            (id == 1 ? horizontalU : verticalU);
                        gpu.setViewport({0, 0, a.w, a.h});
                        gpu.setPipeline(id == 0 ? pipes_[kDown] : pipes_[kBlur]);
                        gpu.setVertexBuffer(triangle_);
                        gpu.setUniforms(0, &params, sizeof params);
                        gpu.setTexture(0, view.resource(id == 0 ? source :
                            (id == 1 ? down : horizontal)));
                        gpu.draw(3);
                        return true;
                    },
                    [](gfx::Device&, PrismaGraphId,
                       const PrismaGraphDispatchView<gfx::TextureHandle>&) {
                        return false;
                    }, depth);
                graphHandled = result.success || result.passes > 0;
                stats_.passes += static_cast<int>(result.passes);
                if (!result.success && error_.empty()) error_ = result.error;
                if (result.success) tiltTex = a.tex;
            }
        }
        if (!graphHandled) {
            draw(set, a, pipes_[kDown], &downU, sizeof downU, {{0, src.tex}});
            draw(set, b, pipes_[kBlur], &horizontalU, sizeof horizontalU, {{0, a.tex}});
            draw(set, a, pipes_[kBlur], &verticalU, sizeof verticalU, {{0, b.tex}});
            tiltTex = a.tex;
        }
    }

    dev.setGpuPassLabel("post.sunShafts");
    // ---- sun shafts: from the sun on screen, or (top-down cameras rarely see the sun) from a point
    // just past the screen edge in the direction the sunlight comes from
    gfx::TextureHandle shaftTex;
    float shaftColor[3] = {0, 0, 0};
    const PrismaEffect* shafts = find(PrismaType::SunShafts);
    if (shafts && program(kShaftsPre).valid() && program(kShafts).valid()) {
        const float3 sd = normalize(f.lighting.sunDir);
        const float4 c = f.viewProj * float4{sd.x, sd.y, sd.z, 0.0f};   // direction: the sun at infinity
        float nx = 0, ny = 0;
        bool placed = false;
        if (c.w > 1e-4f && std::max(std::fabs(c.x / c.w), std::fabs(c.y / c.w)) < 1.3f) { nx = c.x / c.w; ny = c.y / c.w; placed = true; }
        else {
            const mat4 inv = f.viewProj.inverse();
            const float4 m = inv * float4{0, 0, 0.5f, 1};
            if (std::fabs(m.w) > 1e-6f) {
                const float3 p0{m.x / m.w, m.y / m.w, m.z / m.w};
                const float3 p1 = p0 + sd * std::max(1.0f, length(p0 - f.cameraPos) * 0.25f);
                const float4 a0 = f.viewProj * float4{p0.x, p0.y, p0.z, 1}, a1 = f.viewProj * float4{p1.x, p1.y, p1.z, 1};
                if (a0.w > 1e-4f && a1.w > 1e-4f) {
                    float dx = a1.x / a1.w - a0.x / a0.w, dy = a1.y / a1.w - a0.y / a0.w;
                    const float l = std::sqrt(dx * dx + dy * dy);
                    if (l > 1e-5f) { nx = dx / l * 1.35f; ny = dy / l * 1.35f; placed = true; }
                }
            }
        }
        // a sun far outside the frustum to the side fades out instead of streaking from the screen edge (#477)
        const float vis = placed ? std::clamp(f.lighting.sunIntensity, 0.0f, 1.0f) * std::clamp(sd.y * 4.0f + 0.2f, 0.0f, 1.0f) *
                                   shaftsOffscreenFade(c.x, c.y, c.w) : 0.0f;
        {
            if (vis > 0.01f) {
                const ShaftsPlan plan = shaftsPlan(quality_);
                float sx = nx * 0.5f + 0.5f, sy = ny * 0.5f + 0.5f;
                if (flip > 0.5f) sy = 1.0f - sy;
                const Target a = target(set, kShaft0, w / plan.div, h / plan.div), b = target(set, kShaft1, w / plan.div, h / plan.div);
                SimpleU u{};
                const float spread = float(plan.div) * 0.5f;
                put(u.px, spread / float(w), spread / float(h), flip, 0);
                put(u.p0, shafts->get("threshold"), 0, 0, 0);
                put(u.sun, sx, sy, 0, float(w) / float(h));
                const SimpleU prefilterU = u;
                put(u.px, 1.0f / float(a.w), 1.0f / float(a.h), flip, 0);
                put(u.p0, float(plan.samples), 0.3f + 0.6f * shafts->get("length"), 0.97f, 1.6f);
                const SimpleU radialU = u;
                bool shaftGraphHandled = false;
                const char* graphFlag = std::getenv("AIVERSE_PRISMA_GRAPH_SUN_SHAFTS");
                if (graphFlag && std::strcmp(graphFlag, "1") == 0 &&
                    src.tex.valid() && a.tex.valid() && b.tex.valid()) {
                    const auto depth = depthFor(set, a.w, a.h, true);
                    if (depth.valid()) {
                        const auto fmt = hdrFrame_ ? PrismaGraphFormat::RGBA16F :
                                                     PrismaGraphFormat::RGBA8;
                        PrismaRenderGraph graph;
                        const auto source = graph.addResource({
                            "shafts-source", fmt, static_cast<uint32_t>(src.w),
                            static_cast<uint32_t>(src.h), true});
                        const auto mask = graph.addResource({
                            "shafts-mask", fmt, static_cast<uint32_t>(a.w),
                            static_cast<uint32_t>(a.h), true});
                        const auto output = graph.addResource({
                            "shafts-radial", fmt, static_cast<uint32_t>(b.w),
                            static_cast<uint32_t>(b.h), true});
                        PrismaGraphPass pre;
                        pre.name = "shafts-prefilter"; pre.reads = {source};
                        pre.writes = {mask}; graph.addPass(std::move(pre));
                        PrismaGraphPass radial;
                        radial.name = "shafts-radial"; radial.reads = {mask};
                        radial.writes = {output}; graph.addPass(std::move(radial));
                        if (!set.graphExecutor)
                            set.graphExecutor = std::make_unique<PrismaRhiExecutor>(dev);
                        const auto run = set.graphExecutor->execute(
                            graph, graph.compile(),
                            std::vector<gfx::TextureHandle>{src.tex, a.tex, b.tex},
                            [&](gfx::Device& gpu, PrismaGraphId id,
                                const PrismaGraphDispatchView<gfx::TextureHandle>& view) {
                                const SimpleU& params = id == 0 ? prefilterU : radialU;
                                gpu.setViewport({0, 0, a.w, a.h});
                                gpu.setPipeline(id == 0 ? pipes_[kShaftsPre] : pipes_[kShafts]);
                                gpu.setVertexBuffer(triangle_);
                                gpu.setUniforms(0, &params, sizeof params);
                                gpu.setTexture(0, view.resource(id == 0 ? source : mask));
                                gpu.draw(3);
                                return true;
                            },
                            [](gfx::Device&, PrismaGraphId,
                               const PrismaGraphDispatchView<gfx::TextureHandle>&) {
                                return false;
                            }, depth);
                        shaftGraphHandled = run.success || run.passes > 0;
                        stats_.passes += static_cast<int>(run.passes);
                        if (!run.success && error_.empty()) error_ = run.error;
                        if (run.success) shaftTex = b.tex;
                    }
                }
                if (!shaftGraphHandled) {
                    draw(set, a, pipes_[kShaftsPre], &prefilterU,
                         sizeof prefilterU, {{0, src.tex}});
                    draw(set, b, pipes_[kShafts], &radialU,
                         sizeof radialU, {{0, a.tex}});
                    shaftTex = b.tex;
                }
                const float* col = shafts->color("color");
                const float k = shafts->get("intensity") * vis;
                for (int i = 0; i < 3; ++i) shaftColor[i] = col[i] * k;
            }
        }
    }

    dev.setGpuPassLabel("post.upscaler");
    // ---- External temporal upscaler (dlss effect). Runs instead of the canonical
    // temporal resolve; on any failure the composite presents the jittered internal
    // image unjittered (graphFrame.zw) at the bilinear upscale, like the TAA fallback.
    bool dlssResolved = false;
    if (dlssWanted && src.tex.valid() && sceneDepth.valid()) {
        auto& view = dlssViews_[viewId_];
        gfx::TextureInfo info{};
        if (view.output.valid() && (!dev.textureInfo(view.output, info) ||
            info.width != outW || info.height != outH)) {
            retireTarget(view.output);
            view.valid = false;
        }
        if (!view.output.valid()) {
            gfx::TextureDesc desc{};
            desc.width = outW; desc.height = outH;
            desc.format = gfx::PixelFormat::RGBA16F;
            desc.renderTarget = true;
            desc.filter = gfx::Filter::Linear;
            desc.label = "prisma external upscaler output";
            // Vendor upscalers write the output as a storage image (UAV).
            desc.storage = dev.info().backend == gfx::Backend::Vulkan;
            view.output = dev.createTexture(desc);
            if (!view.output.valid() && desc.storage) { desc.storage = false; view.output = dev.createTexture(desc); }
            view.valid = false;
        }
        if (view.output.valid()) {
            const PrismaEffect* e = find(PrismaType::Dlss);
            const double nowSeconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            PrismaUpscaleInputs in{};
            in.viewId = viewId_;
            in.color = src.tex;
            in.depth = sceneDepth;
            in.velocity = velocity.tex;
            in.output = view.output;
            in.renderWidth = w; in.renderHeight = h;
            in.outputWidth = outW; in.outputHeight = outH;
            in.jitterPixelsX = view.jitterActive ? view.jitterPixelsX : 0.0f;
            in.jitterPixelsY = view.jitterActive ? view.jitterPixelsY : 0.0f;
            in.reset = !view.valid || !previousValid || !velocity.tex.valid();
            in.depthZeroToOne = dev.info().clipDepthZeroToOne;
            in.sharpness = e ? e->get("sharpness") : 0.0f;
            in.frameSeconds = view.lastTime > 0 ? float(std::clamp(nowSeconds - view.lastTime, 0.0, 1.0)) : 0.0f;
            view.lastTime = nowSeconds;
            in.depthNear = f.depthNear; in.depthFar = f.depthFar;
            std::string err;
            if (externalUpscaler_->evaluate(dev, in, err)) {
                src = {view.output, outW, outH, gfx::PixelFormat::RGBA16F};
                view.valid = true;
                dlssResolved = true;
                ++stats_.passes;
            } else {
                view.valid = false;
                dlssReason = err.empty() ? "external upscaler evaluate failed" : err;
                if (error_.empty()) error_ = "dlss: " + dlssReason;
            }
        } else dlssReason = "output texture allocation failed";
    }
    if (!dlssResolved) {
        if (auto it = dlssViews_.find(viewId_); it != dlssViews_.end() && it->second.jitterActive &&
            !temporalResolved && fallbackJitter.x == 0 && fallbackJitter.y == 0) {
            fallbackJitter = {it->second.jitterPixelsX / float(w), it->second.jitterPixelsY / float(h)};
        }
    }
    stats_.externalUpscaled = dlssResolved;

    // Seed motion history independently of the effect switches. A cut or
    // resize makes the next temporal pass sharp, never a stale reprojection.
    motionView.previousViewProj=f.viewProj;
    motionView.previousCameraPos=f.cameraPos;
    motionView.width=w;motionView.height=h;motionView.valid=true;
    motionView.objectVelocity={};
    motionView.reactiveMask={};

    // The existing scene rasterizer has evaluated the whole scene at the
    // requested integer extent. Resolve only HDR colour; keep full source
    // depth for earlier depth consumers and never write a reduced depth.
    if(rasterSceneReady&&rasterPlan.matches(uint32_t(w),uint32_t(h),uint32_t(outW),uint32_t(outH))){
        stats_.macroRasterSamplesPerAxis=rasterPlan.samplesPerAxis;
        if(hdrFrame_&&!temporalResolved&&!dlssResolved&&macroRasterCompatible()&&
           src.tex.valid()&&src.w==w&&src.h==h&&program(kMacroBoxResolve).valid()){
            const Target resolved=target(set,kMacroRasterColor,outW,outH);
            const auto scratch=depthFor(set,outW,outH,true);
            if(resolved.tex.valid()&&resolved.tex!=src.tex&&scratch.valid()){
                ExtraU box{};
                put(box.px,1.f/float(outW),1.f/float(outH),flip,0);
                put(box.p0,float(outW),float(outH),float(rasterPlan.samplesPerAxis),0);
                draw(set,resolved,pipes_[kMacroBoxResolve],&box,sizeof box,{{0,src.tex}});
                if(dev.gpuHealthy()){src=resolved;stats_.macroRasterResolved=true;}
            }
        }
    }
    dev.setGpuPassLabel("post.composite");
    // ---- composite into the caller's pass (left open)
    CompositeU u{};
    const double now=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if(graphEpoch_<0)graphEpoch_=now;
    u.graphFrame[0]=float(now-graphEpoch_);
    // If a temporal pass fails AFTER jittered scene encoding, present the
    // current frame at stable pixel coordinates. This cancellation does not
    // require an extra target or GPU flush and keeps the HUD untouched.
    if (!temporalResolved && (fallbackJitter.x!=0 || fallbackJitter.y!=0)) {
        u.graphFrame[2]=fallbackJitter.x;
        u.graphFrame[3]=fallbackJitter.y;
        stats_.temporalFallback=true;
    }
    stats_.adaptiveResolution=adaptiveViews_.count(viewId_)!=0;
    stats_.adaptiveHistoryAdmissionRejected=
        viewHistoryAdmissionRejected_.count(viewId_)!=0;
    if (const auto policy=viewQualityPolicies_.find(viewId_);
        policy!=viewQualityPolicies_.end())
        stats_.adaptiveViewPriority=policy->second.priority;
    if (const auto m=adaptivePressure_.find(viewId_);
        m!=adaptivePressure_.end()) {
        stats_.adaptiveKnownGpuBytes=m->second.knownBytes;
        stats_.adaptiveMemoryLimitBytes=m->second.limitBytes;
        stats_.adaptiveMemoryPressure=m->second.overLimit;
        stats_.adaptiveScopedGpuTiming=m->second.scopedGpu;
        stats_.adaptiveGpuMs=m->second.gpuMs;
    }
    stats_.requestedRenderScale=float(w)/float(std::max(1,outW));
    // FSR 1: the composite (tone mapping, grading, grain) runs at the internal size,
    // then EASU upscales the display-referred image and RCAS sharpens it (AMD's
    // recommended placement). Temporal resolve / external upscaling already produced
    // an output-size image and take priority.
    const bool fsrUp = !temporalResolved && !dlssResolved && spatialUpscaleActive() &&
        (outW > w || outH > h) && program(kFsrEasu).valid() && program(kFsrRcas).valid();
    const int compW = fsrUp ? w : outW, compH = fsrUp ? h : outH;
    stats_.spatialUpscaled = fsrUp;
    uint32_t mask = 0;
    put(u.px, 1.0f / float(compW), 1.0f / float(compH), flip, seed);
    put(u.grade1, 1, 1, 1, 1);
    put(u.gamma, 1, 1, 1, 0.5f);
    put(u.gain, 1, 1, 1, 0);
    put(u.grade0, 0, 1, 1, 8);
    const bool liveToneMapping=liveTuning_.outputToneMapping(viewId_,f.lighting.tonemap);
    put(u.filt, hdrFrame_ ? 1.0f : 0.0f, liveToneMapping ? 1.0f : 0.0f, 1, 1);
    for (auto* e : active) {
        switch (e->type) {
        case PrismaType::Pixelate: mask |= kPfPixelate; u.grade1[3] = std::max(1.0f, e->get("size")); break;
        case PrismaType::ChromaticAberration: mask |= kPfCa; u.vig[3] = e->get("intensity"); break;
        case PrismaType::Sharpen: mask |= kPfSharpen; u.bloom[3] = e->get("amount"); break;
        case PrismaType::TiltShift:
            if (tiltTex.valid()) { mask |= kPfTilt; put(u.tilt, e->get("focus"), e->get("width"), e->get("falloff"), 0); }
            break;
        case PrismaType::Bloom:
            if (bloomTex.valid()) {
                mask |= kPfBloom;
                const float* t = e->color("tint");
                const float k = e->get("intensity") / std::max(bloomNorm, 1.0f);
                for (int i = 0; i < 3; ++i) u.bloom[i] = t[i] * k;
                u.lut[2] = !hdrFrame_ && e->get("light") > 0.5f ? 1.0f : 0.0f;
            }
            break;
        case PrismaType::SunShafts:
            if (shaftTex.valid()) { mask |= kPfShafts; for (int i = 0; i < 3; ++i) u.shafts[i] = shaftColor[i]; }
            break;
        case PrismaType::ColorGrade: {
            mask |= kPfGrade;
            const float exposure = std::exp2(e->get("exposure") + glare_);
            const float ex = hdrFrame_ ? 1.0f : exposure;
            if (hdrFrame_) u.filt[2] = exposure;
            const float t = e->get("temperature"), ti = e->get("tint");
            const float* fl = e->color("filter");
            const float wb[3] = {1.0f + 0.25f * t + 0.1f * ti, 1.0f - 0.2f * ti, 1.0f - 0.25f * t + 0.1f * ti};
            for (int i = 0; i < 3; ++i) u.grade1[i] = ex * wb[i] * fl[i];
            const float* li = e->color("lift");
            const float* ga = e->color("gamma");
            const float* gn = e->color("gain");
            for (int i = 0; i < 3; ++i) { u.lift[i] = li[i] + 0.05f * std::max(glare_, 0.0f); u.gamma[i] = 1.0f / std::max(ga[i], 0.05f); u.gain[i] = gn[i]; }
            u.grade0[1] = e->get("contrast");
            u.grade0[2] = e->get("saturation");
            break;
        }
        case PrismaType::Lut:
            if (const Lut* l = lut(e->text)) { mask |= kPfLut; u.lut[0] = float(l->n); u.lut[1] = e->get("flipY"); u.shafts[3] = e->get("intensity"); }
            break;
        case PrismaType::Posterize: mask |= kPfPosterize; u.grade0[3] = std::max(2.0f, e->get("levels")); break;
        case PrismaType::Vignette: {
            mask |= kPfVignette;
            u.lift[3] = e->get("intensity");
            u.gamma[3] = e->get("softness");
            const float* c = e->color("color");
            for (int i = 0; i < 3; ++i) u.vig[i] = c[i];
            break;
        }
        case PrismaType::Grain:
            mask |= kPfGrain;
            u.gain[3] = e->get("intensity");
            u.filt[3] = std::max(1.0f, e->get("size"));
            if (e->get("animated") < 0.5f) u.px[3] = 0;
            break;
        case PrismaType::Fade: { mask |= kPfFade; const float* c = e->color("color"); put(u.fade, c[0], c[1], c[2], e->get("amount")); break; }
        case PrismaType::Letterbox: { mask |= kPfLetterbox; const float* c = e->color("color"); put(u.lbox, c[0], c[1], c[2], e->get("amount")); break; }
        case PrismaType::LensFlare:
            if (flareTex.valid()) {
                mask |= kPfFlare;
                const float* t = e->color("tint");
                const float k = e->get("intensity");
                put(u.flare, t[0] * k, t[1] * k, t[2] * k, e->get("dirt"));
                if (!e->text.empty() && imageTexture(e->text).valid()) mask |= kPfDirtTex;
            }
            break;
        case PrismaType::AnamorphicStreaks:
            if (streakTex.valid()) {
                mask |= kPfStreaks;
                const float* t = e->color("tint");
                const float k = e->get("intensity");
                put(u.streaks, t[0] * k, t[1] * k, t[2] * k, 0);
            }
            break;
        case PrismaType::Halation:
            if (haloTex.valid()) {
                mask |= kPfHalation;
                const float* t = e->color("tint");
                const float k = e->get("intensity");
                put(u.halation, t[0] * k, t[1] * k, t[2] * k, 0);
            }
            break;
        case PrismaType::LensDistortion: {
            const bool any = std::fabs(e->get("distortion")) > 1e-4f || e->get("panini") > 1e-4f ||
                             std::fabs(e->get("scale") - 1.0f) > 1e-4f || e->get("chromatic") > 1e-4f;
            if (!any) break;
            mask |= kPfDistort;
            // Half-FOV tangents from the frame's inverse view-projection (orthographic: 1).
            float tanX = 1.0f, tanY = 1.0f;
            if (!f.orthographic) {
                const float nz = dev.info().clipDepthZeroToOne ? 0.0f : -1.0f;
                auto dirAt = [&](float x, float y) {
                    const float4 a = inverseViewProjFrame * float4{x, y, nz, 1};
                    const float4 b = inverseViewProjFrame * float4{x, y, 1, 1};
                    if (std::fabs(a.w) < 1e-8f || std::fabs(b.w) < 1e-8f) return float3{0, 0, 0};
                    return normalize(float3{b.x / b.w - a.x / a.w, b.y / b.w - a.y / a.w, b.z / b.w - a.z / a.w});
                };
                const float3 c = dirAt(0, 0), rx = dirAt(1, 0), uy = dirAt(0, 1);
                const float cx = std::clamp(dot(c, rx), -1.0f, 1.0f), cy = std::clamp(dot(c, uy), -1.0f, 1.0f);
                if (cx > 0.05f && cx < 0.99999f) tanX = std::tan(std::acos(cx));
                if (cy > 0.05f && cy < 0.99999f) tanY = std::tan(std::acos(cy));
            }
            float lensScale = e->get("scale");
            if (e->get("autoScale") > 0.5f) lensScale = std::clamp(std::max(lensScale, prismaLensAutoScale(e->get("distortion"))), 0.5f, 2.0f);
            put(u.distort0, e->get("distortion"), e->get("panini"), lensScale, float(compW) / float(compH));
            u.lut[3] = e->get("filmMargin") * std::clamp(filmMargin_, 0.0f, 1.0f);
            const float bounce = e->get("bounce");
            const auto packed = [&](float v) { return std::floor((std::clamp(v * bounce, -1.0f, 1.0f) + 1.0f) * 2047.0f); };
            put(u.distort1, tanX, tanY, e->get("chromatic"), bounce > 0 ? packed(edgeSway_.x) * 4096.0f + packed(edgeSway_.y) : 0.0f);
            break;
        }
        case PrismaType::HeatHaze: {
            if (e->get("amplitude") > 1e-4f) {
                mask |= kPfHaze;
                put(u.haze, e->get("amplitude") * float(compW) / float(std::max(1, outW)), e->get("scale"),
                    e->get("speed"), e->get("screenTop"));
            }
            const auto waves = shockwaves_.find(viewId_);
            if (waves == shockwaves_.end() || e->get("shockwaveStrength") <= 0) break;
            float* slots[4] = {u.shock0, u.shock1, u.shock2, u.shock3};
            int n = 0;
            const float aspect = float(compW) / float(compH);
            for (const auto& wave : waves->second) {
                if (n >= 4) break;
                const float4 c = f.viewProj * float4{wave.position.x, wave.position.y, wave.position.z, 1};
                if (c.w <= 1e-4f) continue;
                const float sx = c.x / c.w * 0.5f + 0.5f, sy = c.y / c.w * 0.5f + 0.5f;
                // Ring radius on screen: project a point offset sideways from the view ray.
                float3 viewDir = wave.position - f.cameraPos;
                const float len = length(viewDir);
                viewDir = len > 1e-5f ? viewDir * (1.0f / len) : float3{0, 0, -1};
                float3 side = cross(viewDir, float3{0, 1, 0});
                if (length(side) < 1e-3f) side = cross(viewDir, float3{1, 0, 0});
                side = normalize(side);
                const float3 edge = wave.position + side * wave.radius;
                const float4 ce = f.viewProj * float4{edge.x, edge.y, edge.z, 1};
                if (ce.w <= 1e-4f) continue;
                const float ex = ce.x / ce.w * 0.5f + 0.5f - sx, ey = ce.y / ce.w * 0.5f + 0.5f - sy;
                const float radiusUv = std::sqrt(ex * ex * aspect * aspect + ey * ey);
                if (!(radiusUv > 1e-4f) || radiusUv > 4.0f) continue;
                put(slots[n], sx, sy, radiusUv, radiusUv * std::max(wave.thickness, 0.01f) / std::max(wave.radius, 0.01f));
                const float k = std::clamp(wave.strength, 0.0f, 1.0f) * e->get("shockwaveStrength") * 0.03f;
                u.shockS[n] = k;
                ++n;
            }
            if (n > 0) mask |= kPfShock;
            break;
        }
        default: break;
        }
    }
    // Fixed cinematic EV is a scene-linear multiplier in the existing
    // final HDR composite, BEFORE ACES/sRGB/grade/LUT/Shader Graph.
    // No exposure history, sampled texture, extra sampler or pipeline
    // variant is needed. ColorGrade's artistic exposure composes with it.
    if (manualSelected) u.filt[2] *= std::exp2(manualEV);
    // Camera at the surface: split frame along the waterline (lensWater
    // "waterline"). Underwater optics then apply at full strength below the
    // line only, instead of tinting the whole screen by the soft blend.
    const auto* lensEffect=find(PrismaType::LensWater);
    const bool waterline=lensEffect && lensEffect->get("waterline")>.5f &&
        underwater_.blend>0.001f && quality_!=PrismaQuality::Off;
    if(underwater_.blend>0.001f && quality_!=PrismaQuality::Off) {
        mask|=kPfUnderwater;
        put(u.underwater0,underwater_.tintR,underwater_.tintG,
            underwater_.tintB,waterline?1.f:underwater_.blend);
        const auto budget=prismaUnderwaterBudget(quality_);
        put(u.underwater1,underwater_.absorption,
            underwater_.depthMetres,
            underwater_.distortion*budget.distortion,
            underwater_.scattering*budget.scattering);
        put(u.underwater2,budget.crossing,budget.scattering,
            float(budget.samples),underwater_.surfaceOffset);
        u.graphFrame[1]=underwater_.crossing*budget.crossing;
        ++stats_.effects;
    }
    if(waterline) {
        mask|=kPfWaterline;
        const float lensScale=float(w)/std::max(1,compW);
        put(u.waterline0,underwater_.surfaceOffset,lensEffect->get("waveHeight"),
            lensEffect->get("waveLength"),lensEffect->get("waveSpeed"));
        put(u.waterline1,lensEffect->get("meniscus")*lensScale,lensEffect->get("lensDistance"),
            lensEffect->get("glint"),dev.info().clipDepthZeroToOne?1.f:0.f);
        const auto inv=f.viewProj.inverse();
        for(int n=0;n<4;++n) {
            float* dst=n==0?u.inverseViewProj0:n==1?u.inverseViewProj1:
                       n==2?u.inverseViewProj2:u.inverseViewProj3;
            for(int j=0;j<4;++j)dst[j]=inv.m[n*4+j];
        }
        put(u.underwaterCamera,f.cameraPos.x,f.cameraPos.y,
            f.cameraPos.z,dev.info().clipDepthZeroToOne?1.f:0.f);
    }
    if(const auto* effect=find(PrismaType::LensWater)) {
        const auto it=lensWaterViews_.find(viewId_);
        // Dry camera: whole lens wet. At the surface (waterline) the emerged
        // part already carries drops; the shader masks the covered part.
        if(it!=lensWaterViews_.end()&&(!it->second.submerged||waterline)&&it->second.wetness>0&&effect->get("amount")>0){
            mask|=kPfLensWater;
            const float lensScale=float(w)/std::max(1,compW);
            put(u.lensWater0,effect->get("amount")*it->second.wetness,effect->get("dropSize")*lensScale,effect->get("density"),effect->get("distortion")*lensScale);
            put(u.lensWater1,effect->get("flowSpeed")*lensScale,it->second.age,effect->get("film"),float(h)*compW/(float(std::max(1,compH))*std::max(1,w)));
            put(u.lensWater2,effect->get("streaks"),effect->get("glint"),effect->get("sheetTime"),effect->get("sheet"));
            ++stats_.effects;
        }
    }
    const auto* graphEffect = find(PrismaType::ShaderGraph);
    // Depth sampling is enabled only after the scene pass has ended.
    // ShaderGraph owns tex5+, so avoid conflicting with its inputs.
    const auto depthTex=depthFor(set,w,h);
    const bool depthSafe=(mask & kPfUnderwater) &&
        quality_>=PrismaQuality::Medium && !graphEffect &&
        depthTex.valid() && depthTex != out.depthTarget;
    if(depthSafe) {
        mask |= kPfUnderwaterDepth;
        const auto inv=f.viewProj.inverse();
        for(int n=0;n<4;++n) {
            float* dst=n==0?u.inverseViewProj0:n==1?u.inverseViewProj1:
                       n==2?u.inverseViewProj2:u.inverseViewProj3;
            for(int j=0;j<4;++j)dst[j]=inv.m[n*4+j];
        }
        put(u.underwaterCamera,f.cameraPos.x,f.cameraPos.y,
            f.cameraPos.z,dev.info().clipDepthZeroToOne?1.f:0.f);
    }
    const Json* graphData = graphEffect ? &graphEffect->shaderGraph : nullptr;
    // Serialize the graph once per frame; every composite() lookup below
    // reuses this key instead of dumping the JSON again.
    const std::string graphKey = graphData ? graphData->dump(-1) : std::string();
    std::vector<gfx::TextureHandle> graphImages;
    bool graphInputsReady = true;
    if (graphEffect) {
        // ShaderGraph textures have their own cache/loader. A missing
        // image must not silently become a black graph input, or force
        // Bloom/Grade/LUT to fall all the way back to composite(0).
        // Compile the graph's variant once to populate its texture list;
        // the normal composite cache prevents a repeated GPU build.
        composite(mask, graphData, &graphKey);
        const auto it = graphPaths_.find(graphKey);
        if (it != graphPaths_.end()) {
            for (const auto& path : it->second) {
                graphImages.push_back(graphTexture(path));
                const auto loaded = graphTextures_.find(path);
                if (loaded == graphTextures_.end() || !loaded->second.valid())
                    graphInputsReady = false;
            }
        }
    }
    // Try the authored graph first, including Auto Exposure. On failure,
    // try the SAME graph without exposure; if both fail (or a graph image
    // is absent), preserve the full fixed-effect mask WITHOUT the graph,
    // still with Auto Exposure when supported. Plain composite(0) is the
    // final emergency fallback, NOT the first graph-failure response.
    const uint32_t fixedMask = mask;
    const Json* selectedGraph = graphInputsReady ? graphData : nullptr;
    const auto authoredLayout = PrismaCompositeTextureLayout::plan(
        selectedGraph ? graphImages.size() : 0, automaticExposure.valid());
    if (automaticExposure.valid() && authoredLayout.valid)
        mask |= kPfAutoExposure;
    gfx::PipelineHandle pipe = composite(mask, selectedGraph, &graphKey);
    if (!pipe.valid() && (mask & kPfUnderwaterDepth)) {
        mask &= ~kPfUnderwaterDepth;
        pipe = composite(mask, selectedGraph, &graphKey);
    }
    if (!pipe.valid() && (mask & kPfAutoExposure)) {
        mask &= ~kPfAutoExposure;
        pipe = composite(mask, selectedGraph, &graphKey);
    }
    if (!pipe.valid() && selectedGraph) {
        selectedGraph = nullptr;
        mask = fixedMask;
        if (automaticExposure.valid()) mask |= kPfAutoExposure;
        pipe = composite(mask, nullptr);
        if (!pipe.valid() && (mask & kPfAutoExposure)) {
            mask &= ~kPfAutoExposure;
            pipe = composite(mask, nullptr);
        }
    }
    if (!pipe.valid()) {
        selectedGraph = nullptr;
        mask = 0;
        pipe = composite(0); // last resort still presents the scene
    }
    const bool graphCompositePrepared = graphEffect &&
        selectedGraph != nullptr && pipe.valid();
    // The final sampler slot must describe the selected variant. If a
    // four-image graph failed, the graphless AE variant reads TEX8, NOT
    // the graph variant's TEX9. This also drives the runtime setTexture.
    const auto compositeLayout = PrismaCompositeTextureLayout::plan(
        graphCompositePrepared ? graphImages.size() : 0,
        (mask & kPfAutoExposure) != 0);
    effectReport.shaderGraphTextures = static_cast<int>(graphImages.size());
    effectReport.shaderGraphFallback = graphEffect && !graphCompositePrepared;
    if (manualSelected && pipe.valid()) {
        effectReport.manualExposureEncoded = true;
        effectReport.manualExposureEV = manualEV;
    }
    if (pipe.valid() && (mask & kPfAutoExposure)) {
        effectReport.autoExposureTextureSlot = compositeLayout.exposureSlot;
        effectReport.autoExposureHighlightRejection =
            autoEffect ? autoEffect->get("highlightRejection") : 0.0f;
        effectReport.autoExposureFrozen = exposureFrozenThisFrame;
        effectReport.autoExposureRegionMetered = exposureRegionMeteredThisFrame;
        effectReport.autoExposureBoxMetered =
            exposureRegionMeteredThisFrame && meterRegion.box;
    }
    // ---- Post-composite chain (display-referred RGBA8): SMAA or HDR FXAA, then FSR 1.
    // TAA and FXAA are mutually exclusive for the same HDR presentation; SMAA replaces FXAA.
    // Do not schedule a post pass if the preceding composite could not be created: it
    // would sample unwritten pixels.
    const bool smaaAfter = pipe.valid() && smaaWanted;
    const PrismaEffect* finalAa = !smaaAfter && hdrFrame_ && !temporalResolved ? find(PrismaType::Fxaa) : nullptr;
    bool aaAfter = pipe.valid() && finalAa && program(kFxaa).valid();
    bool fsrAfter = pipe.valid() && fsrUp;
    bool smaaEncoded = false, fsrEncoded = false;
    int postStages = (smaaAfter ? 1 : 0) + (aaAfter ? 1 : 0) + (fsrAfter ? 1 : 0);
    int pingPong = 0;
    const auto nextLdr = [&](int tw, int th) {
        const Target t = ldrTarget(set, pingPong ? kPostLdr1 : kPostLdr0, tw, th);
        pingPong ^= 1;
        return t;
    };
    Target cur{};
    gfx::PassDesc compositeOut = out;
    if (postStages > 0) {
        cur = nextLdr(compW, compH);
        const auto postDepth = depthFor(set, compW, compH, true);
        if (cur.tex.valid() && postDepth.valid()) {
            compositeOut.colorTarget = cur.tex;
            compositeOut.depthTarget = postDepth;
        } else {
            // Present directly (bilinear scale, no post AA) rather than sample garbage.
            postStages = 0;
            aaAfter = fsrAfter = false;
        }
    }
    const bool smaaRun = smaaAfter && postStages > 0;
    dev.beginPass(compositeOut);
    dev.setViewport({0, 0, postStages > 0 ? compW : outW, postStages > 0 ? compH : outH});
    if (pipe.valid()) {
        dev.setPipeline(pipe);
        dev.setVertexBuffer(triangle_);
        dev.setUniforms(0, &u, sizeof u);
        dev.setTexture(0, src.tex);
        dev.setTexture(1, bloomTex.valid() ? bloomTex : black_);
        dev.setTexture(2, tiltTex.valid() ? tiltTex : black_);
        dev.setTexture(3, shaftTex.valid() ? shaftTex : black_);
        const Lut* l = (mask & kPfLut) ? lut(find(PrismaType::Lut)->text) : nullptr;
        dev.setTexture(4, l ? l->tex : black_);
        if(mask & kPfUnderwaterDepth)dev.setTexture(5,depthTex);
        if (graphCompositePrepared)
            for (size_t i = 0; i < graphImages.size(); ++i)
                dev.setTexture(int(i) + 5, graphImages[i]);
        if (mask & kPfAutoExposure)
            dev.setTexture(compositeLayout.exposureSlot, automaticExposure);
        if (mask & kPfFlare) dev.setTexture(10, flareTex);
        if (mask & kPfDirtTex) dev.setTexture(11, imageTexture(find(PrismaType::LensFlare)->text));
        if (mask & kPfStreaks) dev.setTexture(12, streakTex);
        if (mask & kPfHalation) dev.setTexture(13, haloTex);
        dev.draw(3);
    }
    ++stats_.passes;
    if (postStages > 0) dev.endPass();
    // The last stage draws into the caller's pass and leaves it open for UI.
    const auto finalDraw = [&](gfx::PipelineHandle p, const void* uniforms, size_t size,
                               std::initializer_list<std::pair<int, gfx::TextureHandle>> tex) {
        dev.beginPass(out);
        dev.setViewport({0, 0, outW, outH});
        if (p.valid()) {
            dev.setPipeline(p);
            dev.setVertexBuffer(triangle_);
            dev.setUniforms(0, uniforms, size);
            for (auto& [slot, t] : tex) dev.setTexture(slot, t);
            dev.draw(3);
        }
        ++stats_.passes;
    };
    if (smaaRun) {
        --postStages;
        const Target edges = ldrTarget(set, kSmaaEdges, compW, compH);
        const Target weights = ldrTarget(set, kSmaaWeights, compW, compH);
        if (edges.tex.valid() && weights.tex.valid()) {
            ExtraU e{};
            put(e.px, 1.0f / float(compW), 1.0f / float(compH), flip, 0);
            put(e.p0, smaaEffect->get("threshold"), 0, 0, 0);
            draw(set, edges, pipes_[kSmaaEdge], &e, sizeof e, {{0, cur.tex}});
            ExtraU wgt{};
            put(wgt.px, 1.0f / float(compW), 1.0f / float(compH), flip, 0);
            put(wgt.p0, std::min(std::round(smaaEffect->get("searchSteps")), float(smaaSearchSteps(quality_))),
                smaaEffect->get("cornerRounding"), 0, 0);
            draw(set, weights, pipes_[kSmaaWeight], &wgt, sizeof wgt,
                 {{0, edges.tex}, {1, smaaArea_}, {2, smaaSearch_}});
            ExtraU b{};
            put(b.px, 1.0f / float(compW), 1.0f / float(compH), flip, 0);
            if (postStages == 0) {
                finalDraw(pipes_[kSmaaBlend], &b, sizeof b, {{0, cur.tex}, {1, weights.tex}});
            } else {
                const Target next = nextLdr(compW, compH);
                draw(set, next, pipes_[kSmaaBlend], &b, sizeof b, {{0, cur.tex}, {1, weights.tex}});
                if (next.tex.valid()) cur = next;
            }
            smaaEncoded = true;
        } else if (postStages == 0) {
            // Lost the SMAA targets: still present the composite.
            SimpleU copy{};
            put(copy.px, 1.0f / float(compW), 1.0f / float(compH), flip, 0);
            finalDraw(pipes_[kDown], &copy, sizeof copy, {{0, cur.tex}});
        }
    }
    if (aaAfter) {
        --postStages;
        SimpleU au{};
        put(au.px, 1.0f / float(compW), 1.0f / float(compH), flip, 0);
        put(au.p0, finalAa->get("subpixel"), 0, 0, 0);
        if (postStages == 0) {
            finalDraw(pipes_[kFxaa], &au, sizeof au, {{0, cur.tex}});
        } else {
            const Target next = nextLdr(compW, compH);
            draw(set, next, pipes_[kFxaa], &au, sizeof au, {{0, cur.tex}});
            if (next.tex.valid()) cur = next;
        }
        fxaaEncoded = true;
    }
    if (fsrAfter) {
        --postStages;
        const Target upscaled = ldrTarget(set, kFsrOut, outW, outH);
        const PrismaEffect* fsr = find(PrismaType::Fsr);
        ExtraU easu{};
        put(easu.px, 1.0f / float(outW), 1.0f / float(outH), flip, 0);
        put(easu.p0, float(compW), float(compH), float(outW), float(outH));
        ExtraU rcas{};
        put(rcas.px, 1.0f / float(outW), 1.0f / float(outH), flip, 0);
        // Authored 0..1 sharpness -> RCAS stops (0 = maximum, 2 = soft).
        put(rcas.p0, std::exp2(-(1.0f - std::clamp(fsr->get("sharpness"), 0.0f, 1.0f)) * 2.0f), 0, 0, 0);
        if (upscaled.tex.valid()) {
            draw(set, upscaled, pipes_[kFsrEasu], &easu, sizeof easu, {{0, cur.tex}});
            finalDraw(pipes_[kFsrRcas], &rcas, sizeof rcas, {{0, upscaled.tex}});
            fsrEncoded = true;
        } else {
            finalDraw(pipes_[kFsrEasu], &easu, sizeof easu, {{0, cur.tex}});
            fsrEncoded = true;
        }
    }

    // Final GPU-free status snapshot. This records the ACTUAL last encoded
    // resolve for this stable view, not a hypothetical prepared shader or a
    // result from another viewport. GPU completion/pixel validity is unknown.
    const bool compositeEncoded = pipe.valid();
    effectReport.compositeEncoded=compositeEncoded;
    effectReport.toneMappingEncoded=hdrFrame_&&compositeEncoded&&liveToneMapping;
    const auto optIn = [](const char* key) { return prismaOptIn(key); };
    for (const auto& authored : settings_.effects) {
        EffectExecution state{};
        state.type = authored.type;
        state.authored = true;
        if (!enabled_ || !settings_.enabled || !dev.gpuHealthy()) {
            state.reason = "Prisma or GPU disabled";
        } else if (!authored.enabled) {
            state.reason = "effect disabled in camera profile";
        } else if (int(quality_) < int(authored.minQuality)) {
            state.reason = "below effect minimum quality tier";
        } else {
            state.requested = true;
            const auto compositeBit = [&](uint32_t bit) {
                state.pipelinePrepared = compositeEncoded;
                state.encoded = compositeEncoded && (mask & bit) != 0;
                if (!state.encoded)
                    state.reason = "effect omitted from final composite or fallback variant";
            };
            const auto requireHdrFlag = [&](const char* key) {
                if (!hdrFrame_) {
                    state.requested = false;
                    state.reason = "requires linear HDR output";
                } else if (!optIn(key)) {
                    state.requested = false;
                    state.reason = std::string("opt-in disabled: ") + key;
                }
                return state.requested;
            };
            switch (authored.type) {
            case PrismaType::Fxaa:
                state.pipelinePrepared = pipes_[kFxaa].valid();
                state.encoded = fxaaEncoded;
                if (hdrFrame_ && temporalResolved)
                    state.reason = "suppressed by canonical Temporal Resolve";
                else if (!state.encoded)
                    state.reason = state.pipelinePrepared ?
                        "FXAA render target or composite unavailable" : "FXAA pipeline unavailable";
                break;
            case PrismaType::Bloom:
                state.pipelinePrepared = pipes_[kPrefilter].valid() &&
                    pipes_[kDown].valid() && pipes_[kUp].valid();
                compositeBit(kPfBloom);
                state.pipelinePrepared = pipes_[kPrefilter].valid() &&
                    pipes_[kDown].valid() && pipes_[kUp].valid();
                if (!state.encoded) state.reason = !state.pipelinePrepared ?
                    "Bloom GPU pipelines unavailable" : "Bloom target/chain not composited";
                break;
            case PrismaType::TiltShift:
                state.pipelinePrepared = pipes_[kDown].valid() && pipes_[kBlur].valid();
                compositeBit(kPfTilt);
                state.pipelinePrepared = pipes_[kDown].valid() && pipes_[kBlur].valid();
                if (!state.encoded) state.reason = !state.pipelinePrepared ?
                    "tilt/blur GPU pipelines unavailable" : "tilt target not composited";
                break;
            case PrismaType::SunShafts:
                state.pipelinePrepared = pipes_[kShaftsPre].valid() &&
                    pipes_[kShafts].valid();
                compositeBit(kPfShafts);
                state.pipelinePrepared = pipes_[kShaftsPre].valid() &&
                    pipes_[kShafts].valid();
                if (!state.encoded) state.reason = !shaftTex.valid() ?
                    "sun unavailable or shaft target not produced" : "shaft composite failed";
                break;
            case PrismaType::Lut:
                compositeBit(kPfLut);
                if (!state.encoded) state.reason = "LUT missing/invalid or composite unavailable";
                break;
            case PrismaType::AutoExposure:
                if (manualSelected) {
                    // Manual EV is a pre-tonemap scalar in the final HDR
                    // composite. It does not require any AE pipelines or
                    // 1x1 exposure texture and cannot run alongside AE.
                    state.pipelinePrepared = pipe.valid();
                    state.encoded = effectReport.manualExposureEncoded;
                    if (!state.encoded)
                        state.reason = "manual EV final HDR composite unavailable";
                } else if (requireHdrFlag("AIVERSE_PRISMA_AUTO_EXPOSURE")) {
                    state.pipelinePrepared = pipes_[kExposureLog].valid() &&
                        pipes_[kExposureReduce].valid() && pipes_[kExposureAdapt].valid();
                    state.encoded = compositeEncoded && (mask & kPfAutoExposure) != 0;
                    if (state.encoded && histogramRequested && !histogramEncoded && !exposureFrozenThisFrame) {
                        state.degraded = true;
                        state.reason = "histogram metering unavailable; log-average meter used";
                    }
                    if (!state.encoded) state.reason = !compositeLayout.valid ?
                        "shader graph exceeds four texture bindings" :
                        (!state.pipelinePrepared ? "exposure pipelines unavailable" :
                         "exposure history/target or composite fallback unavailable");
                }
                break;
            case PrismaType::DepthOfField:
                // The legacy DoF pass is allowed in SDR as well when a
                // project explicitly lowers minQuality. Report the actual
                // runtime gate, not the stricter HDR rule of Temporal AA.
                if (!optIn("AIVERSE_PRISMA_DOF")) {
                    state.requested = false;
                    state.reason = "disabled by AIVERSE_PRISMA_DOF=0";
                } else {
                    if (authored.get("intensity") <= 0 ||
                        authored.get("maxBlur") <= 0) {
                        state.requested = false;
                        state.reason = "zero defocus intensity/maxBlur";
                    } else {
                        state.pipelinePrepared = pipes_[kDepthOfField].valid();
                        state.encoded = depthOfFieldEncoded;
                        if (!state.encoded) state.reason = state.pipelinePrepared ?
                            "DoF depth/target unavailable" : "DoF pipeline unavailable";
                        else if (dofMetricRequested && !dofMetricEncoded) {
                            // The authored metric mode ran in legacy device
                            // depth because camera near/far was not usable.
                            state.degraded = true;
                            state.reason = "metric focus rejected: invalid camera near/far; legacy depth used";
                        }
                    }
                }
                break;
            case PrismaType::MotionBlur:
                if (requireHdrFlag("AIVERSE_PRISMA_MOTION_BLUR")) {
                    if (authored.get("intensity") <= 0 ||
                        authored.get("maxPixels") <= 0) {
                        state.requested = false;
                        state.reason = "zero shutter intensity/maxPixels";
                    } else {
                        state.pipelinePrepared = pipes_[kMotionVectors].valid() &&
                            pipes_[kMotionBlur].valid();
                        state.encoded = motionBlurEncoded;
                        if (!state.encoded) state.reason = !previousValid ?
                            "no previous valid camera frame (cut/resize/first frame)" :
                            (!state.pipelinePrepared ? "motion pipelines unavailable" :
                             "velocity/depth/target unavailable");
                    }
                }
                break;
            case PrismaType::TemporalResolve:
                if (requireHdrFlag("AIVERSE_PRISMA_TEMPORAL")) {
                    if (quality_ != PrismaQuality::High) {
                        state.requested = false;
                        state.reason = "requires High tier";
                    } else if (authored.get("historyWeight") <= 0) {
                        state.requested = false;
                        state.reason = "zero temporal history weight";
                    } else {
                        state.pipelinePrepared = pipes_[kTemporalResolve].valid();
                        state.encoded = temporalResolved;
                        if (!state.encoded) state.reason = rejectedHistory ?
                            "camera temporal history denied or preflight rejected" :
                            (!state.pipelinePrepared ? "temporal pipeline unavailable" :
                             "temporal history/scene/depth/target unavailable");
                    }
                }
                break;
            case PrismaType::ShaderGraph:
                state.pipelinePrepared = graphCompositePrepared;
                state.encoded = graphCompositePrepared && compositeEncoded;
                if (!state.encoded)
                    state.reason = !graphInputsReady ?
                        "Shader Graph source texture missing or failed to upload; fixed effects used" :
                        "Shader Graph compile/composite failed; fixed effects fallback attempted";
                break;
            case PrismaType::AmbientOcclusion:
                state.pipelinePrepared = pipes_[kAo].valid() && pipes_[kAoApply].valid();
                state.encoded = aoEncoded;
                if (!state.encoded) state.reason = authored.get("intensity") <= 0 ? "zero intensity" :
                    (!state.pipelinePrepared ? "AO pipelines unavailable" : "AO depth/target unavailable");
                break;
            case PrismaType::ScreenSpaceReflections:
                state.pipelinePrepared = pipes_[kSsr].valid();
                state.encoded = ssrEncoded;
                if (!state.encoded) state.reason = authored.get("intensity") <= 0 ? "zero intensity" :
                    stats_.rtReflections ? (stats_.rtHybrid ? "rayTracedReflections hybrid: SSR feeds the ray-traced composite"
                                            : stats_.rtSsrFallback ? "rayTracedReflections full: SSR only where every ray missed"
                                                                   : "rayTracedReflections full mode owns the reflections") :
                    (!state.pipelinePrepared ? "SSR pipeline unavailable" : "SSR depth/target unavailable");
                break;
            case PrismaType::RayTracedReflections:
                state.pipelinePrepared = rtPass_ && rtPass_->ready() && pipes_[kRtComposite].valid();
                state.encoded = stats_.rtReflections;
                if (!state.encoded) state.reason = authored.get("intensity") <= 0 ? "zero intensity" :
                    (stats_.rtReason.empty() ? std::string("ray-traced reflections did not run") : stats_.rtReason);
                else if (!stats_.rtReason.empty()) { state.degraded = true; state.reason = stats_.rtReason; }
                break;
            case PrismaType::LensFlare:
                compositeBit(kPfFlare);
                state.pipelinePrepared = pipes_[kFlareGhost].valid() && pipes_[kPrefilter].valid();
                if (state.encoded && !authored.text.empty() && !(mask & kPfDirtTex)) {
                    state.degraded = true;
                    state.reason = "dirt texture missing; procedural dirt used";
                } else if (!state.encoded) state.reason = authored.get("intensity") <= 0 ? "zero intensity" :
                    (!flareTex.valid() ? "flare targets/pipelines unavailable" : "flare composite failed");
                break;
            case PrismaType::Smaa:
                state.pipelinePrepared = smaaWanted;
                state.encoded = smaaEncoded;
                if (!state.encoded) state.reason = smaaFailed_ ? "SMAA lookup textures unavailable" :
                    (!state.pipelinePrepared ? "SMAA pipelines unavailable" : "SMAA targets or composite unavailable");
                break;
            case PrismaType::LensDistortion:
                compositeBit(kPfDistort);
                if (!state.encoded && std::fabs(authored.get("distortion")) <= 1e-4f && authored.get("panini") <= 1e-4f &&
                    std::fabs(authored.get("scale") - 1.0f) <= 1e-4f && authored.get("chromatic") <= 1e-4f) {
                    state.requested = false;
                    state.reason = "all parameters neutral";
                }
                break;
            case PrismaType::AnamorphicStreaks:
                compositeBit(kPfStreaks);
                if (!state.encoded && !streakTex.valid()) state.reason = "streak targets/pipelines unavailable or zero intensity";
                break;
            case PrismaType::Halation:
                compositeBit(kPfHalation);
                if (!state.encoded && !haloTex.valid()) state.reason = "halation targets/pipelines unavailable or zero intensity";
                break;
            case PrismaType::HeatHaze:
                state.pipelinePrepared = compositeEncoded;
                state.encoded = compositeEncoded && (mask & (kPfHaze | kPfShock)) != 0;
                if (!state.encoded) state.reason = "zero amplitude and no shockwaves this frame";
                break;
            case PrismaType::Fsr:
                state.pipelinePrepared = pipes_[kFsrEasu].valid() && pipes_[kFsrRcas].valid();
                state.encoded = fsrEncoded;
                if (!state.encoded) {
                    if (temporalResolved || dlssResolved) state.reason = "temporal / external upscaler owns the output";
                    else if (authored.get("renderScale") >= 0.999f) { state.requested = false; state.reason = "renderScale 1: nothing to upscale"; }
                    else if (outW <= w && outH <= h) state.reason = "host renders at output size (call renderSizeForOutput before beginScene)";
                    else state.reason = state.pipelinePrepared ? "FSR targets unavailable" : "FSR pipelines unavailable";
                }
                break;
            case PrismaType::Dlss:
                state.pipelinePrepared = externalUpscaler_ != nullptr;
                state.encoded = dlssResolved;
                if (!state.encoded) {
                    if (temporalRequested) state.reason = "canonical Temporal Resolve owns the output";
                    else state.reason = dlssReason.empty() ? std::string("external upscaler did not run") : dlssReason;
                    if (!externalUpscaler_) state.requested = false;
                }
                break;
            case PrismaType::Pixelate: compositeBit(kPfPixelate); break;
            case PrismaType::ChromaticAberration: compositeBit(kPfCa); break;
            case PrismaType::Sharpen: compositeBit(kPfSharpen); break;
            case PrismaType::ColorGrade: compositeBit(kPfGrade); break;
            case PrismaType::Posterize: compositeBit(kPfPosterize); break;
            case PrismaType::Vignette: compositeBit(kPfVignette); break;
            case PrismaType::Grain: compositeBit(kPfGrain); break;
            case PrismaType::LensWater: compositeBit(kPfLensWater); break;
            case PrismaType::Fade: compositeBit(kPfFade); break;
            case PrismaType::Letterbox: compositeBit(kPfLetterbox); break;
            default:
                state.requested = false;
                state.reason = "effect has no runtime execution mapping";
                break;
            }
        }
        effectReport.effects.push_back(std::move(state));
    }
    const bool exposureEncoded=std::any_of(effectReport.effects.begin(),effectReport.effects.end(),[](const auto& state){
        return state.type==PrismaType::AutoExposure&&state.requested&&state.encoded&&!state.degraded;
    });
    bool hdrPassesAccepted=true;
    for(const auto* effect:active){
        if(effect->type==PrismaType::AutoExposure&&!hdrFrame_)continue;
        const auto it=std::find_if(effectReport.effects.begin(),effectReport.effects.end(),[&](const auto& state){return state.type==effect->type;});
        if(it==effectReport.effects.end()||!it->requested||!it->encoded||it->degraded)hdrPassesAccepted=false;
    }
    const bool hdrSwitchCompatible=liveTuning_.outputApplies(viewId_)&&
        !std::getenv("AIVERSE_HDR")&&!std::getenv("AIVERSE_MACRO_SSAA")&&macroRasterRequested_<=1&&
        dev.supports(gfx::PixelFormat::RGBA16F)&&w==outW&&h==outH&&
        !skySettings_.enabled&&!fogSettings_.enabled&&underwater_.blend<=0.f&&
        prismaLiveHdrCompatible(settings_,quality_);
    const bool sceneFormatMatches=scene.tex.valid()&&scene.format==(hdrFrame_?gfx::PixelFormat::RGBA16F:gfx::PixelFormat::RGBA8);
    liveTuning_.completeGraph(viewId_,settings_,graphCompositePrepared,graphKey,mask,effectReport.compositorPasses);
    liveTuning_.completeHdr(viewId_,settings_.hdr,hdrFrame_,
        hdrSwitchCompatible&&sceneReady_&&sceneFormatMatches&&compositeEncoded&&hdrPassesAccepted,w,h,quality_);
    liveTuning_.completeOutput(viewId_,effectReport.hdr,compositeEncoded,liveToneMapping,exposureEncoded,manualSelected,manualEV);
    liveTuning_.complete(viewId_,settings_,effectReport.hdr,[&](PrismaType type){
        for(const auto& state:effectReport.effects)
            if(state.type==type)return state.requested&&state.encoded&&!state.degraded;
        return false;
    });
    collectLiveHdrReserve();
}

} // namespace aiverse::render
