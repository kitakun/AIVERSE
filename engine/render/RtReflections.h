// Hardware ray-traced reflections, stage 4 (rt/reflections): scene resources handed from Renderer3D
// to the post chain, the draw-object adapter from RtScene to the material tables, and the ray-query
// reflection kernel. The PRISMA effect `rayTracedReflections` (PrismaData.cpp) drives it; the
// composite (stage 6) lives in PRISMA (PrismaShadersExtra.h kRtComposite).
//
// Frame flow (opt-in: an active rayTracedReflections effect, otherwise nothing below runs):
//   Renderer3D::render
//     -> PostProcess::wantsRayTracedReflections(): RtScene on (setRayTracingScene), surface G-buffer
//        + specular G-buffer requested (MRT attachments 2/3 of the opaque model pass)
//     -> RtScene::build (TLAS, stable rows), rtDrawObjectsFromScene -> RtSceneTables (rows = userId)
//        upload (materials, instances, bindless textures)
//     -> PostProcess::acceptRayTracing(RtFrameResources)   (available=false + reason otherwise)
//   Prisma::resolve
//     -> [hybrid] kSsrHit (SSR rgb + confidence, no composite)
//     -> RtReflectionPass::dispatch (rays where SSR missed / everywhere in full mode)
//     -> kRtTemporal (reprojected history, neighbourhood clamp)   -> kRtComposite (replaces the
//        environment specular the model shader added: scene + (L_rt * W - E_spec) * w)
// Game-independent. Backends: Vulkan (GL_EXT_ray_query) and Metal (<metal_raytracing>);
// GL / GLES / D3D / devices without ray tracing or bindless tables: unavailable with a reason.
#pragma once

#include "../gfx/Gfx.h"
#include "RtMaterials.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aiverse::render {

class RtScene;
struct LumaGpuInputPacket;

// What Renderer3D publishes for the frame (valid until the next render()).
struct RtFrameResources {
    bool available = false;
    std::string reason;                          // why unavailable (reported by PRISMA)
    gfx::AccelerationStructureHandle tlas;
    gfx::BufferHandle materials, instances;      // RtMaterialGpu[] / RtInstanceGpu[] (rows = TLAS custom index)
    gfx::TextureTableHandle textures;
    uint32_t textureCapacity = 0;
    std::vector<gfx::BufferHandle> geometry;     // vertex/index buffers addressed by the records (Metal residency)
    gfx::TextureHandle environment;              // Renderer3D::setModelEnvironment atlas (may be invalid)
    float environmentRotation = 0, environmentIntensity = 1;
    float sceneRayDistance = 64;                 // RtScene selection radius
    uint32_t instanceCount = 0, tableRows = 0;
    // Records in the uploaded tables (kernel bounds, rtrRecordOk): instance rows, material records.
    uint32_t instanceRecords = 0, materialRecords = 0;
    uint64_t tableRevision = 0;
    // Hit lighting = the raster data of the frame: the light block of LightSystem::bind (LightUniforms,
    // 716 floats) + its texture (static grid / light map), the dynamic GI overlay block (36 floats) + atlas.
    bool lights = false, dynamicGi = false;
    std::array<float, 716> lightBlock{};
    gfx::TextureHandle lightTexture;
    std::array<float, 36> dynamicGiBlock{};
    gfx::TextureHandle dynamicGiAtlas;
    // Box reflection probes (ReflectionProbes.h packUniforms layout, 25 vec4) + prefiltered atlas.
    bool reflectionProbes = false;
    std::array<float, 100> probeBlock{};
    gfx::TextureHandle probeAtlas;
    // LumaWeave lights of the frame (LumaWeavePostProcess::acceptRayTracing adds its published packet: lights,
    // cluster cells, candidates); null without an active LumaWeave.
    std::shared_ptr<const LumaGpuInputPacket> luma;
};

// RtScene records -> table draw objects (row = userId). Models: owner = Model*, Material* of the draw;
// meshes (RtVertexLayout::Mesh): vertex colour x tint, roughness 0.6.
void rtDrawObjectsFromScene(const RtScene& scene, std::vector<rt::RtDrawObject>& out);
rt::RtMaterialSource rtDrawObjectMaterial(const rt::RtDrawObject& object);

// Per-dispatch camera / lighting (PRISMA fills it from PostFrame).
struct RtReflectionView {
    float invViewProj[16] = {};
    float eye[3] = {0, 0, 0};
    bool flipY = false;                          // texel row 0 = screen top (Metal)
    bool zeroToOne = true;                       // clip depth [0, 1]
    int width = 0, height = 0;                   // reflection image
    int sceneWidth = 0, sceneHeight = 0;
    float maxRoughness = 0.5f, rayDistance = 64, mirrorRoughness = 0.05f;
    bool hybrid = true, shadowRays = false;
    int samplesPerPixel = 1;
    float ssrAccept = 0.9f;                      // hybrid: SSR confidence at or above -> no ray
    bool ssrFallback = false;                    // full: ssrHit bound, used only where every ray missed
    int bounces = 1;                             // ray segments per path (1..4); 1 = the stage-4 kernel path
    float bounceMaxRoughness = 0.5f;             // continue only from hit surfaces at most this rough
    float minThroughput = 0.02f;                 // early exit: path throughput below this ends in the environment
    uint32_t frameIndex = 0;
    float sunDir[3] = {0.55f, 1, 0.35f}, sunIntensity = 1;
    float sunColor[3] = {1, 1, 1}, skyColor[3] = {0.5f, 0.6f, 0.7f}, groundColor[3] = {0.3f, 0.3f, 0.25f};   // linear
    float ambientScale = 1;
    float fogColor[3] = {0, 0, 0}, fogDensity = 0;   // linear; the model shader's exponential fog along the ray
    // Glass (rt/shading-complete): transparent instances (mask bit1) traced as up to glassLayers layers in
    // front of the opaque hit (colour, alpha, Fresnel); off = the earlier kernel path (byte-identical).
    bool glass = false;
    int glassLayers = 4;
    float glassTint = 1;                         // transmission tinted by the glass colour (0 = alpha only)
    // Ambient occlusion at hits (hitAo): rays per hit (0 = off, 1..2), radius (world units), strength.
    int hitAoRays = 0;
    float hitAoRadius = 1, hitAoStrength = 0.5f;
    bool lumaLights = true;                      // LumaWeave lights at hits when the frame carries them
    bool debugInstances = false;                 // diagnostics: output = debug colour of the hit TLAS row
};

// Inputs read by the kernel; outputs are RGBA16F storage textures of view.width x view.height.
struct RtReflectionTargets {
    gfx::TextureHandle depth, surfaceGbuffer, ssrHit;   // ssrHit only in hybrid mode
    gfx::TextureHandle reflection, aux;
};

class RtReflectionPass {
public:
    ~RtReflectionPass() = default;
    // Compiles the kernel for the table capacity (once). False with lastError() when ray query
    // compute or bindless tables are unavailable on the device.
    bool init(gfx::Device& dev, uint32_t textureCapacity);
    void shutdown();
    bool ready() const { return compute_.valid(); }
    // Encodes the dispatch (inside a frame, outside passes).
    bool dispatch(const RtFrameResources& scene, const RtReflectionView& view, const RtReflectionTargets& t);
    const std::string& lastError() const { return error_; }
    uint64_t dispatches() const { return dispatches_; }
private:
    gfx::Device* dev_ = nullptr;
    gfx::ComputeHandle compute_;
    gfx::BufferHandle lightBuffer_, giBuffer_, probeBuffer_;   // hit lighting blocks (always bound; zero = off)
    gfx::BufferHandle lumaBuffer_;                             // Metal buffer(5): LumaWeave words (Vulkan: giBuffer_ tail)
    std::vector<uint32_t> lumaWords_;
    // Bytes the buffers hold. Metal storage buffers never grow on update (a too large write is dropped), so a
    // LumaWeave packet larger than the buffer left the kernel reading past its end: GPU fault on Apple M3
    // (museum hall 1). ensureCapacity reallocates (power of two) before the write; a failed write turns the
    // lights at hits off for that dispatch instead of letting the kernel read stale / missing words.
    size_t giBytes_ = 0, lumaBytes_ = 0;
    bool ensureCapacity(gfx::BufferHandle& buffer, size_t& capacity, size_t bytes, const char* label);
public:
    // Lights at hits of the last dispatch (LumaWeave), for the PRISMA report; 0 = none.
    uint32_t lumaLightCount() const { return lumaLights_; }
    bool lumaShaderAvailable() const;
private:
    uint32_t lumaLights_ = 0;
    uint32_t capacity_ = 0;
    bool failed_ = false;
    std::string error_;
    uint64_t dispatches_ = 0;
};

// Shader sources (tests compile them): GLSL body for vk::compileRayQueryComputeProgram, MSL kernel.
std::string rtReflectionKernelGlsl(uint32_t textureCapacity);
std::string rtReflectionKernelMsl(uint32_t textureCapacity);

// sRGB-authored lighting colour -> scene-linear (the model shader's rtsDecodeScene in HDR frames).
float rtSrgbDecode(float c);

} // namespace aiverse::render
