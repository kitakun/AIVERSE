#include "Lights.h"
#include "../gfx/GpuTier.h"
#include "LightShaders.h"
#include "VirtualShadowLightMapShader.h"
#include "VirtualShadowSurfaceLights.h"
#include "VirtualShadowLegacyGroundDemand.h"
#include "VirtualShadowLocalCasterPages.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <string>
#include <utility>
#include <stdexcept>

namespace aiverse::render {
struct LocalVsmLegacyLightMapState {
    LocalShadowRasterBank::Binding binding{};
    struct Entry {size_t ordinal=0;uint32_t key=0;uint64_t lifetime=0;LocalShadowSampleUniforms uniforms{};};
    std::vector<Entry> entries;
    const Entry* find(size_t ordinal,const PointLight& light)const{
        for(const auto& e:entries)if(e.ordinal==ordinal&&e.key==light.key&&e.lifetime==light.virtualShadowLifetime)return &e;
        return nullptr;
    }
};

LightQuality LightSystem::defaultQualityFor(const gfx::Device& dev, bool mobile) {
    if (const char* q = std::getenv("AIVERSE_LIGHTS")) { // testing override: off|low|medium|high
        std::string v = q;
        return v == "off" ? LightQuality::Off : v == "low" ? LightQuality::Low : v == "high" ? LightQuality::High : LightQuality::Medium;
    }
    const std::string& n = dev.info().name;
    if (n.find("llvmpipe") != std::string::npos || n.find("SwiftShader") != std::string::npos) return LightQuality::Low;
    if (mobile) {
        if (gfx::isWeakMobileGpu(n)) return LightQuality::Low;   // GpuTier.h
        return LightQuality::Medium;
    }
    return LightQuality::High;
}

GpuOwnedMemoryStats LightSystem::ownedGpuMemoryStats() const {
    if (!dev_) return {};
    GpuOwnedMemoryCounter counter(*dev_);
    counter.texture(map_);
    counter.texture(mapDepth_);
    counter.texture(black_);
    counter.texture(spotShadow_);
    counter.texture(reflColor_);
    counter.texture(reflDepth_);
    counter.texture(secondaryReflColor_);counter.texture(secondaryReflDepth_);
    counter.texture(staticGrid_);
    counter.buffer(vb_);
    counter.buffer(haloVB_);
    counter.buffer(beamVB_);
    counter.buffer(decalVB_);
    return counter.stats();
}

bool LightSystem::init(gfx::Device& dev) {
    if(dev_)throw std::logic_error("LightSystem init: already initialized");
    dev_ = &dev;
    // LightSystem can also be initialized by a standalone native host.
    // Roll back partial allocations only after proven device idle. When
    // Renderer3D owns it, both share the renderer's target retirement pool.
    auto rollback = [&]() {
        if(!dev.waitForResourceIdle())
            throw std::runtime_error("LightSystem init rollback: GPU idle barrier failed");
        shutdown();
    };
    bool initialized = false;
    try {
        initialized = [&]() -> bool {
            gfx::ShaderDesc sd;
            sd.glslVertex = shaders::kLightMapVS; sd.glslFragment = shaders::kLightMapFS; sd.msl = shaders::kLightMapMSL;
            sd.uniformSlots = 1; sd.textureSlots = 1; sd.label = "lightmap";   // U0 + tex0: spot shadow
            shader_ = dev.createShader(sd);
            if (!shader_.valid()) return false;
            gfx::PipelineDesc pd;
            pd.shader = shader_;
            pd.attrs[0] = {0, gfx::VertexFormat::Float2, 0};
            pd.attrs[1] = {1, gfx::VertexFormat::Float2, 8};
            pd.attrs[2] = {2, gfx::VertexFormat::Float4, 16};
            pd.attrs[3] = {3, gfx::VertexFormat::Float4, 32};
            pd.attrs[4] = {4, gfx::VertexFormat::Float4, 48};
            pd.attrs[5] = {5, gfx::VertexFormat::Float4, 64};
            pd.attrCount = 6; pd.stride = sizeof(MapVertex);
            pd.indexType = gfx::IndexType::None;
            pd.cull = gfx::CullMode::None;
            pd.blend = gfx::BlendMode::Additive;
            pd.depthTest = false; pd.depthWrite = false;
            pd.label = "lightmap";
            pipe_ = dev.createPipeline(pd);
            gfx::BufferDesc bd; bd.usage = gfx::Usage::Dynamic; bd.size = kMaxLights * 6 * sizeof(MapVertex) * 2; bd.label = "lightmap";
            vb_ = dev.createBuffer(bd);
            vbCap_ = bd.size;
            const uint8_t zero[4] = {0, 0, 0, 0};
            gfx::TextureDesc td; td.width = td.height = 1; td.data = zero; td.label = "nolight";
            black_ = dev.createTexture(td);

            gfx::ShaderDesc hs;
            hs.glslVertex = shaders::kHaloVS; hs.glslFragment = shaders::kHaloFS; hs.msl = shaders::kHaloMSL;
            hs.uniformSlots = 1; hs.label = "halo";
            haloShader_ = dev.createShader(hs);
            if (!haloShader_.valid()) return false;
            gfx::PipelineDesc hp;
            hp.shader = haloShader_;
            hp.attrs[0] = {0, gfx::VertexFormat::Float3, 0};
            hp.attrs[1] = {1, gfx::VertexFormat::Float2, 12};
            hp.attrs[2] = {2, gfx::VertexFormat::Float4, 20};
            hp.attrCount = 3; hp.stride = sizeof(HaloVertex);
            hp.indexType = gfx::IndexType::None;
            hp.cull = gfx::CullMode::None;
            hp.blend = gfx::BlendMode::Additive;
            hp.depthTest = true; hp.depthWrite = false;
            hp.label = "halo";
            haloPipe_ = dev.createPipeline(hp);
            gfx::BufferDesc hb; hb.usage = gfx::Usage::Dynamic; hb.size = 2048 * 6 * sizeof(HaloVertex); hb.label = "halos";
            haloVB_ = dev.createBuffer(hb);
            smallCap_ = hb.size;
            gfx::ShaderDesc ds = hs;
            ds.glslFragment = shaders::kDecalFS; ds.msl = shaders::kDecalMSL; ds.label = "contact shadow";
            decalShader_ = dev.createShader(ds);
            if (!decalShader_.valid()) return false;
            gfx::PipelineDesc dp = hp;
            dp.shader = decalShader_;
            dp.blend = gfx::BlendMode::Alpha;
            dp.label = "contact shadow";
            decalPipe_ = dev.createPipeline(dp);
            gfx::ShaderDesc bs = hs;
            bs.glslFragment = shaders::kBeamFS; bs.msl = shaders::kBeamMSL; bs.label = "light shaft";
            beamShader_ = dev.createShader(bs);
            if (!beamShader_.valid()) return false;
            gfx::PipelineDesc bp = hp;
            bp.shader = beamShader_;
            bp.label = "light shaft";
            beamPipe_ = dev.createPipeline(bp);
            gfx::BufferDesc bb = hb; bb.label = "light shafts";
            beamVB_ = dev.createBuffer(bb);
            gfx::BufferDesc db = hb; db.label = "contact shadows";
            decalVB_ = dev.createBuffer(db);
            setQuality(quality_);
            return pipe_.valid() && vb_.valid() && black_.valid() &&
                   haloShader_.valid() && haloPipe_.valid() && haloVB_.valid() &&
                   decalShader_.valid() && decalPipe_.valid() && decalVB_.valid() &&
                   beamShader_.valid() && beamPipe_.valid() && beamVB_.valid() &&
                   spotShadow_.valid() &&
                   (quality_ == LightQuality::Off ||
                    (map_.valid() && mapDepth_.valid()));
        }();
    } catch (...) {
        rollback();
        throw;
    }
    if(!initialized)rollback();
    return initialized;
}

bool LightSystem::setStaticPointLights(const std::vector<PointLight>& lights,float cellSize,const std::vector<StaticPointShadow>* shadows,const StaticDiffuseField* diffuse) {
    if(!dev_ || !dev_->supports(gfx::PixelFormat::RGBA32F))return false;
    StaticLightGrid grid;grid.build(lights,cellSize,shadows,diffuse);
    return setStaticLightGrid(grid);
}

bool LightSystem::setStaticRadiance(float3 points,float3 sun,float3 sky) {
    for(auto v:{points,sun,sky})for(float c:{v.x,v.y,v.z})if(!std::isfinite(c)||c<0||c>10000)return false;
    pointScale_=points;sunScale_=sun;skyScale_=sky;return true;
}

bool LightSystem::updateStaticLightGrid(const StaticLightGrid& grid,const std::vector<uint32_t>& changedTexels) {
    if(changedTexels.empty())return true;
    if(!dev_||!staticGrid_.valid()||grid.texels.empty()||grid.size.w!=2048||grid.texels.size()%2048||
       grid.size.x!=gridSize_.x||grid.size.y!=gridSize_.y||grid.size.z!=gridSize_.z||grid.size.w!=gridSize_.w||
       grid.origin.x!=gridOrigin_.x||grid.origin.y!=gridOrigin_.y||grid.origin.z!=gridOrigin_.z||grid.origin.w!=gridOrigin_.w)
        return setStaticLightGrid(grid);
    constexpr int width=2048;
    const int rows=int(grid.texels.size()/width);
    std::vector<int> dirty;dirty.reserve(changedTexels.size());
    for(uint32_t t:changedTexels){if(t>=grid.texels.size())return false;dirty.push_back(int(t/width));}
    std::sort(dirty.begin(),dirty.end());dirty.erase(std::unique(dirty.begin(),dirty.end()),dirty.end());
    for(size_t i=0;i<dirty.size();){
        size_t j=i+1;while(j<dirty.size()&&dirty[j]==dirty[j-1]+1)++j;   // contiguous row runs
        gfx::TextureUploadDesc u;u.x=0;u.y=dirty[i];u.width=width;u.height=int(j-i);
        u.rowPitchBytes=width*int(sizeof(float4));u.data=grid.texels.data()+size_t(dirty[i])*width;
        if(u.y+u.height>rows||!dev_->updateTextureRegion(staticGrid_,u))return setStaticLightGrid(grid);
        i=j;
    }
    return true;
}

bool LightSystem::setStaticLightGrid(const StaticLightGrid& grid) {
    if(!dev_ || !dev_->supports(gfx::PixelFormat::RGBA32F))return false;
    if(!grid.texels.empty()&&(grid.size.w!=2048||grid.texels.size()%2048||grid.texels.size()>4194304))return false;
    if(grid.texels.empty()) {
        retireTarget(staticGrid_);
        staticGrid_={};gridOrigin_={};gridSize_={};
        return true;
    }
    if(!staticGridShaders_) {
        std::fprintf(stderr,"Static lights: refused, shaders are built with AIVERSE_NO_LIGHT_GRID\n");
        return false;
    }
    gfx::TextureDesc td;
    td.width=int(grid.size.w);
    td.height=int(grid.texels.size()/size_t(td.width));
    td.format=gfx::PixelFormat::RGBA32F;
    td.filter=gfx::Filter::Nearest;
    td.data=grid.texels.data();
    td.label="static point light grid";
    auto replacement=dev_->createTexture(td);
    if(!replacement.valid())return false; // old atlas remains usable
    retireTarget(staticGrid_);
    staticGrid_=replacement;gridOrigin_=grid.origin;gridSize_=grid.size;
    std::fprintf(stderr,"Static lights: max %d per cell, %d x %d atlas\n",
                 grid.maxCellLights,td.width,td.height);
    return true;
}

void LightSystem::retireTarget(gfx::TextureHandle color,
                               gfx::TextureHandle depth) noexcept {
    if(!color.valid() && !depth.valid())return;
    if(targetRetirement_) {
        targetRetirement_->retire(color,depth);
        return;
    }
    // A standalone LightSystem has no shared GPU epoch to enqueue into.
    // Never delete a potentially in-flight target unless the backend proves
    // all prior submissions idle. Hosts must call this at a frame boundary;
    // a failed/unsupported barrier deliberately retains the native texture.
    try {
        if(!dev_ || !dev_->waitForResourceIdle()) {
            ++standaloneRetirementIdleFailures_;
            ++standaloneTargetOrphans_;
            return;
        }
        if(color.valid())dev_->destroyTexture(color);
        if(depth.valid())dev_->destroyTexture(depth);
    }catch(...) {
        // Never propagate cleanup exceptions; the remaining handle is
        // orphaned until its Device epoch is destroyed.
        ++standaloneTargetOrphans_;
    }
}

void LightSystem::createMap(int size) {
    if(size==mapSize_ && (size==0 || (map_.valid() && mapDepth_.valid())))
        return;
    gfx::TextureHandle next{}, nextDepth{};
    if(size>0) {
        gfx::TextureDesc td;
        td.width=td.height=size;
        td.renderTarget=true;
        td.filter=gfx::Filter::Linear;
        td.label="lightmap";
        next=dev_->createTexture(td);
        // Metal pipelines always declare a depth attachment.
        gfx::TextureDesc dd=td;
        dd.format=gfx::PixelFormat::Depth;
        dd.filter=gfx::Filter::Nearest;
        dd.label="lightmap depth";
        if(next.valid())nextDepth=dev_->createTexture(dd);
        if(!next.valid() || !nextDepth.valid()) {
            retireTarget(next,nextDepth);
            return; // retain last-good lightmap on failed replacement
        }
    }
    retireTarget(map_,mapDepth_);
    map_=next;mapDepth_=nextDepth;
    mapSize_=size;
    mapReady_=false;
}

size_t LightSystem::stream(gfx::BufferHandle buf, size_t& cursor, size_t capacity, const void* data, size_t bytes) {
    // Wrapping is safe as long as one frame uploads less than the capacity: by the time the ring
    // comes back to an offset, that frame's copy is no longer in flight. A single upload larger
    // than the ring starts at 0 and grows the buffer (updateBuffer reallocates; rare, at startup).
    cursor = (cursor + 15) & ~size_t(15);
    if (cursor + bytes > capacity) cursor = 0;
    const size_t at = cursor;
    dev_->updateBuffer(buf, data, bytes, at);
    cursor += bytes;
    return at;
}

void LightSystem::createSpotShadow(int size) {
    if(size==spotShadowSize_ && spotShadow_.valid())return;
    gfx::TextureDesc td;
    td.width=td.height=size;
    td.format=gfx::PixelFormat::Depth;
    td.renderTarget=true;td.compare=true;
    td.filter=gfx::Filter::Linear;
    td.label="spot shadow";
    auto replacement=dev_->createTexture(td);
    if(!replacement.valid())return; // preserve last-good shadow target
    retireTarget(spotShadow_);
    spotShadow_=replacement;spotShadowSize_=size;
}

void LightSystem::setQuality(LightQuality q) {
    quality_ = q;
    if (!dev_) return;
    // the light-map shader always declares the shadow sampler: keep a valid (tiny) depth texture
    createSpotShadow(q == LightQuality::High ? 512 : 16);
    // The map is low frequency (lights are soft blobs), so a small target is enough; linear
    // filtering hides the texels.
    createMap(q == LightQuality::Off ? 0 : q == LightQuality::Low ? 128 : 256);
}

void LightSystem::shutdown() {
    if (!dev_) return;
    // Renderer3D has already established a real device-idle barrier.
    // This must also work when init failed halfway through allocation.
    // Do not rely on mapSize_ matching the actual pair during rollback.
    retireTarget(map_,mapDepth_);
    map_=mapDepth_={};
    mapSize_=0;
    retireTarget(staticGrid_);
    staticGrid_={};
    retireTarget(spotShadow_);
    spotShadow_={};
    releaseNereidSecondaryReflection();
    retireTarget(reflColor_,reflDepth_);
    reflColor_=reflDepth_={};
    if(black_.valid())dev_->destroyTexture(black_);
    if(vb_.valid())dev_->destroyBuffer(vb_);
    if(haloVB_.valid())dev_->destroyBuffer(haloVB_);
    if(decalVB_.valid())dev_->destroyBuffer(decalVB_);
    if(beamVB_.valid())dev_->destroyBuffer(beamVB_);
    if(decalPipe_.valid())dev_->destroyPipeline(decalPipe_);
    if(beamPipe_.valid())dev_->destroyPipeline(beamPipe_);
    if(localVsmMapPipe_.valid())dev_->destroyPipeline(localVsmMapPipe_);
    if(localVsmMapShader_.valid())dev_->destroyShader(localVsmMapShader_);
    localVsmMapPipe_={};localVsmMapShader_={};localVsmMapAttempted_=false;clearLocalVsmLightMap();
    if(pipe_.valid())dev_->destroyPipeline(pipe_);
    if(haloPipe_.valid())dev_->destroyPipeline(haloPipe_);
    if(decalShader_.valid())dev_->destroyShader(decalShader_);
    if(beamShader_.valid())dev_->destroyShader(beamShader_);
    if(shader_.valid())dev_->destroyShader(shader_);
    if(haloShader_.valid())dev_->destroyShader(haloShader_);
    black_={};
    vb_=haloVB_=decalVB_=beamVB_={};
    decalPipe_=beamPipe_=pipe_=haloPipe_={};
    decalShader_=beamShader_=shader_=haloShader_={};
    vbCap_=smallCap_=0;
    vbCursor_=haloCursor_=beamCursor_=decalCursor_=0;
    spotShadowSize_=reflW_=reflH_=0;
    reflReady_=mapReady_=mapHasLights_=false;
    rasterSurfaceMapFence_=0;rasterSurfaceMapGrid_=false;
    dev_ = nullptr;
}

void LightSystem::begin(const Camera& cam, float aspect) {
    clearLocalVsmLightMap();
    rasterSurfaceMapFence_=0;rasterSurfaceMapGrid_=false;
    contacts_.clear();
    lights_.clear();
    haloOnly_.clear();
    decals_.clear();
    shadowLight_ = -1;
    reflReady_ = false;
    nereidReflectionSuppression_=0.f;secondaryMix_=0.f;secondaryReady_=false;
    stats_.reflection=false;stats_.reflW=stats_.reflH=0;
    stats_.nereidDualReflection=stats_.nereidReflectionPromoted=false;
    stats_.nereidSecondaryW=stats_.nereidSecondaryH=0;stats_.nereidReflectionPairBytes=0;
    focus_ = cam.target;
    {
        const mat4 v = cam.view();   // rows 0/1 of the view matrix: camera right / up in world space
        camRight_ = {v.at(0, 0), v.at(0, 1), v.at(0, 2)};
        camUp_ = {v.at(1, 0), v.at(1, 1), v.at(1, 2)};
        camForward_ = normalize(cam.target - cam.eye());
    }
    // Cover the ground the camera sees (same idea as the shadow frustum fit).
    const float w = 1000.0f, h = w / std::max(aspect, 0.1f);
    const float sx[4] = {0, w, 0, w}, sy[4] = {0, 0, h, h};
    float minX = 1e9f, maxX = -1e9f, minZ = 1e9f, maxZ = -1e9f;
    for (int i = 0; i < 4; ++i) {
        float3 g;
        if (!cam.screenToGround(sx[i], sy[i], w, h, g) || length(g - cam.target) > cam.distance * 3.0f) {
            float3 o, d;
            cam.screenRay(sx[i], sy[i], w, h, o, d);
            g = cam.target + normalize(float3{d.x, 0, d.z}) * (cam.distance * 1.6f);
        }
        minX = std::min(minX, g.x); maxX = std::max(maxX, g.x);
        minZ = std::min(minZ, g.z); maxZ = std::max(maxZ, g.z);
    }
    // margin: lights (and long spot beams) just off screen still reach into view; the soft edge stays off screen
    extent_ = std::clamp(std::max(std::max(maxX - minX, maxZ - minZ) * 1.15f + 12.0f, mapMinExtent_), 16.0f, 256.0f);
    if (mapMinExtent_ > 0) {   // centre the minimum area on the view target, not on the (small) footprint
        const float cx = std::clamp(cam.target.x, (minX + maxX) * 0.5f - extent_ * 0.25f, (minX + maxX) * 0.5f + extent_ * 0.25f);
        const float cz = std::clamp(cam.target.z, (minZ + maxZ) * 0.5f - extent_ * 0.25f, (minZ + maxZ) * 0.5f + extent_ * 0.25f);
        minX = cx - extent_ * 0.5f; maxX = cx + extent_ * 0.5f; minZ = cz - extent_ * 0.5f; maxZ = cz + extent_ * 0.5f;
    }
    // texel snapping keeps the blobs from shimmering while the camera pans
    const float texel = extent_ / float(std::max(mapSize_, 16));
    originX_ = std::floor(((minX + maxX) * 0.5f - extent_ * 0.5f) / texel) * texel;
    originZ_ = std::floor(((minZ + maxZ) * 0.5f - extent_ * 0.5f) / texel) * texel;
}

LightSystem::PreparedFrame LightSystem::capturePrepared() const {
    PreparedFrame frame;
    frame.lights=lights_;
    frame.contacts=contacts_;
    frame.nightGlow=nightGlow_;
    frame.unlitTint=unlitTint_;
    for(int i=0;i<4;++i)frame.cloud[i]=u_.cloud[i];
    frame.cloudStrength=u_.sky[0];
    frame.waterReflections=reflectOn_;
    return frame;
}

void LightSystem::swapPrepared(PreparedFrame& frame) noexcept {
    clearLocalVsmLightMap();
    lights_.swap(frame.lights);contacts_.swap(frame.contacts);
    using std::swap;
    swap(nightGlow_,frame.nightGlow);swap(unlitTint_,frame.unlitTint);
    for(int i=0;i<4;++i)swap(u_.cloud[i],frame.cloud[i]);
    swap(u_.sky[0],frame.cloudStrength);
    swap(reflectOn_,frame.waterReflections);
}

void LightSystem::replayPrepared(const PreparedFrame& frame) {
    // Called after beginScene(): never replay through a stale light-map or
    // touch the camera's projection/focus/halo basis.
    nightGlow_=frame.nightGlow;
    unlitTint_=frame.unlitTint;
    for(int i=0;i<4;++i)u_.cloud[i]=frame.cloud[i];
    u_.sky[0]=frame.cloudStrength;
    reflectOn_=frame.waterReflections;
    for(const auto& light:frame.lights)add(light);
    for(const auto& c:frame.contacts)
        addContactShadow(c.center,c.halfX,c.halfZ,c.strength,c.box,c.softness);
}

void LightSystem::add(const PointLight& l) {
    if (quality_ == LightQuality::Off || lights_.size() >= kMaxLights || l.radius <= 0.01f || l.intensity <= 0.0f) return;
    lights_.push_back(l);
}

void LightSystem::addHalo(float3 pos, float size, float3 color, float alpha) {
    if (quality_ == LightQuality::Off || size <= 0 || alpha <= 0 || haloOnly_.size() >= 4096) return;
    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) || !std::isfinite(size) || !std::isfinite(alpha)) return;
    PointLight l; l.pos = pos; l.color = color; l.halo = size; l.haloAlpha = alpha;
    haloOnly_.push_back(l);
}

bool LightSystem::prepareSpotShadow() {
    shadowLight_ = -1;
    if (quality_ != LightQuality::High || !dev_ || !spotShadow_.valid() || spotShadowSize_ < 64) return false;
    float best = 0;
    for (int i = 0; i < int(lights_.size()); ++i) {
        const PointLight& l = lights_[size_t(i)];
        if (l.shadowMode==ShadowVisibilityMode::Off || !l.spot() || l.intensity < 0.2f) continue;
        const float dx = l.pos.x - focus_.x, dz = l.pos.z - focus_.z;
        float sc = (l.rank >= 0 ? l.rank : l.intensity) * l.radius / (1.0f + std::sqrt(dx * dx + dz * dz) * 0.08f);
        if (l.key && l.key == shadowKey_) sc *= 1.6f;   // keep the same spot while it is close to the best
        if (sc > best) { best = sc; shadowLight_ = i; }
    }
    if (shadowLight_ < 0) { shadowKey_ = 0; return false; }
    const PointLight& l = lights_[size_t(shadowLight_)];
    shadowKey_ = l.key;
    const float fov = std::min(2.0f * std::acos(std::clamp(l.cosOuter, -1.0f, 1.0f)) * 1.1f, 2.6f);
    const float3 up = std::fabs(l.dir.y) > 0.95f ? float3{0, 0, 1} : float3{0, 1, 0};
    spotVP_ = mat4::perspective(fov, 1.0f, 0.25f, l.radius * 1.05f, dev_->info().clipDepthZeroToOne) * mat4::lookAt(l.pos, l.pos + l.dir, up);
    return true;
}

gfx::PassDesc LightSystem::spotShadowPass() const {
    gfx::PassDesc p;
    p.depthTarget = spotShadow_;
    p.clearColorEnabled = false;
    p.clearDepthEnabled = true;
    return p;
}

bool LightSystem::requestSpotShadowDepthReadback(gfx::Device::DepthReadFn callback) const {
    return dev_&&dev_->gpuHealthy()&&quality_==LightQuality::High&&
        shadowLight_>=0&&size_t(shadowLight_)<lights_.size()&&
        spotShadow_.valid()&&spotShadowSize_>=64&&
        dev_->readDepthTextureAsync(spotShadow_,std::move(callback));
}

bool LightSystem::ensureLocalVsmMapPipeline(){
    if(localVsmMapAttempted_)return localVsmMapPipe_.valid();
    localVsmMapAttempted_=true;
    const auto glsl=local_vsm_light_map_shader::glsl(),msl=local_vsm_light_map_shader::metal();
    if(glsl.empty()||msl.empty())return false;
    gfx::ShaderDesc sd;
    sd.glslVertex=shaders::kLightMapVS;sd.glslFragment=glsl.c_str();sd.msl=msl.c_str();
    sd.uniformSlots=1;sd.textureSlots=3;sd.requireLinkedProgram=true;sd.label="legacy local VSM ground light map";
    localVsmMapShader_=dev_->createShader(sd);
    if(!localVsmMapShader_.valid())return false;
    gfx::PipelineDesc pd;
    pd.shader=localVsmMapShader_;
    pd.attrs[0]={0,gfx::VertexFormat::Float2,0};pd.attrs[1]={1,gfx::VertexFormat::Float2,8};
    for(int i=2;i<6;++i)pd.attrs[i]={uint32_t(i),gfx::VertexFormat::Float4,uint32_t(16+(i-2)*16)};
    pd.attrCount=6;pd.stride=sizeof(MapVertex);pd.indexType=gfx::IndexType::None;
    pd.cull=gfx::CullMode::None;pd.blend=gfx::BlendMode::Additive;
    pd.depthTest=pd.depthWrite=false;pd.label="legacy local VSM ground light map";
    localVsmMapPipe_=dev_->createPipeline(pd);return localVsmMapPipe_.valid();
}
bool LightSystem::localVsmGroundRequests(const LocalShadowProjectionSet& set,
        std::vector<LocalShadowRequest>& out)const{
    out.clear();
    return dev_&&quality_==LightQuality::High&&!staticPointLightsActive()&&map_.valid()&&
        legacyLocalShadowGroundRequests(lights_,set,originX_,originZ_,extent_,mapSize_,out);
}
bool LightSystem::buildLocalVsmSurfacePacket(const LocalVsmCasterPages& owner,LocalVsmSurfacePacket& out)const{
    out={};
    if(!dev_||!dev_->gpuHealthy()||quality_!=LightQuality::High||staticPointLightsActive()||
       dev_->maxFragmentTextureSlots()<=kLocalVsmSurfaceSpotSlot||
       dev_->maxUniformBytes()<sizeof(LocalVsmSurfaceUniforms)||!owner.stats().complete||
       !owner.stats().sampleBindingReady)return false;
    const auto fence=dev_->gpuSubmissionFence();
    return packLocalVsmSurfaceLights(lights_,owner.bindingForFrame(fence),owner.projections(),fence,
        shadowLight_,spotVP_,spotShadowSize_,dev_->info().clipDepthZeroToOne,dev_->info().renderTargetFlipY,
        spotShadow_,out);
}
bool LightSystem::acceptLocalVsmLightMap(const LocalVsmCasterPages& owner){
    clearLocalVsmLightMap();
    if(!dev_||!dev_->gpuHealthy()||quality_!=LightQuality::High||staticPointLightsActive()||
       !spotShadow_.valid()||dev_->maxFragmentTextureSlots()<3||dev_->maxUniformBytes()<sizeof(LocalVsmLightMapUniforms)||
       (dev_->info().backend!=gfx::Backend::Metal&&dev_->info().backend!=gfx::Backend::Vulkan)||
       !owner.stats().complete||!owner.stats().sampleBindingReady)return false;
    const auto fence=dev_->gpuSubmissionFence();
    const auto binding=owner.bindingForFrame(fence);
    const auto& set=owner.projections();
    if(!binding.valid()||!set.valid())return false;
    try{
        auto state=std::make_shared<LocalVsmLegacyLightMapState>();state->binding=binding;
        for(size_t i=0;i<lights_.size();++i){
            const auto& l=lights_[i];
            if(!l.key||!l.virtualShadowLifetime||!shadowModeWantsMap(l.shadowMode)||
               l.sourceRadius!=0||l.halfLength!=0)continue;
            if(std::count_if(lights_.begin(),lights_.end(),[&](const PointLight& other){return other.key==l.key;})!=1)continue;
            LocalShadowSampleUniforms u;
            if(!localShadowPackSampling(binding,set,l.key,l.virtualShadowLifetime,fence,u,ShadowSourceOwner::Legacy))continue;
            bool same=true;
            for(size_t layer=0;layer<set.frame.maps.size();++layer){
                const auto& id=set.frame.maps[layer];
                if(!id.valid()||id.owner!=ShadowSourceOwner::Legacy||id.light!=l.key||id.lifetime!=l.virtualShadowLifetime)continue;
                LocalShadowProjection expected;
                const float nearPlane=std::clamp(l.radius*.001f,.001f,.05f);
                const bool ok=l.spot()?localShadowSpotProjection(id,l.pos,l.dir,l.cosOuter,nearPlane,l.radius,expected):
                    localShadowPointProjection(id,l.pos,nearPlane,l.radius,expected);
                same&=ok&&localShadowSameProjection(expected,set.projections[layer]);
            }
            if(same)state->entries.push_back({i,l.key,l.virtualShadowLifetime,u});
        }
        if(state->entries.empty()||!ensureLocalVsmMapPipeline())return false;
        localVsmMap_=std::move(state);return true;
    }catch(...){return false;}
}
void LightSystem::pickPixelLights() {
    perPixel_.assign(lights_.size(), 0);
    int n = 0;
    if (quality_ == LightQuality::High && !lights_.empty()) {
        // Brightest, biggest lights near the screen centre get the precise path.
        std::vector<std::pair<float, uint32_t>> score;
        score.reserve(lights_.size());
        for (uint32_t i = 0; i < lights_.size(); ++i) {
            const PointLight& l = lights_[i];
            float dx = l.pos.x - focus_.x, dz = l.pos.z - focus_.z;
            float lum = l.color.x * 0.3f + l.color.y * 0.55f + l.color.z * 0.15f;
            const float spotK = l.spot() ? 1.5f : 1.0f;   // beams show their cone best on the precise path
            const float keep = l.key && std::binary_search(prevKeys_.begin(), prevKeys_.end(), l.key) ? 1.6f : 1.0f;
            const float in = l.rank >= 0 ? l.rank : l.intensity;
            if (int(i) == shadowLight_ || (localVsmMap_&&localVsmMap_->find(i,l))) continue; // shadowed sources live in the map only
            score.push_back({lum * in * l.radius * spotK * keep * (1.0f + l.priority) / (1.0f + std::sqrt(dx * dx + dz * dz) * 0.08f), i});
        }
        n = std::min<int>(kMaxPixelLights, int(score.size()));
        std::partial_sort(score.begin(), score.begin() + n, score.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        prevKeys_.clear();
        for (int k = 0; k < n; ++k) {
            const PointLight& l = lights_[score[size_t(k)].second];
            if (l.key) prevKeys_.push_back(l.key);
            perPixel_[score[size_t(k)].second] = 1;
            u_.pos[k][0] = l.pos.x; u_.pos[k][1] = l.pos.y; u_.pos[k][2] = l.pos.z; u_.pos[k][3] = l.radius;
            u_.col[k][0] = l.color.x * l.intensity; u_.col[k][1] = l.color.y * l.intensity; u_.col[k][2] = l.color.z * l.intensity; u_.col[k][3] = l.cosInner;
            u_.spot[k][0] = l.dir.x; u_.spot[k][1] = l.dir.y; u_.spot[k][2] = l.dir.z; u_.spot[k][3] = l.spot() ? l.cosOuter : -2.0f;
        }
    }
    std::sort(prevKeys_.begin(), prevKeys_.end());
    u_.info[0] = float(n);
}

namespace {
constexpr float kLampShadowTan = 3.2f, kLampShadowNear = 0.3f, kLampShadowFar = 24.0f;   // 145 degrees: a lamp under a 4 m ceiling reaches 13 m
}
// The lamps that cast shadows this frame. A lamp fades in by how much nearer it is than the first one left out, so walking
// past a lamp never switches a shadow on at full strength.
size_t LightSystem::pickLampShadows() {
    lampShadows_.clear();
    if (!toonLampShadows() || quality_ == LightQuality::Off || !interiorVolumes_.empty()) return 0;
    std::vector<std::pair<float, uint32_t>> order;
    for (uint32_t i = 0; i < lights_.size(); ++i) {
        const PointLight& l = lights_[i];
        const float dx = l.pos.x - focus_.x, dz = l.pos.z - focus_.z, away = std::sqrt(dx * dx + dz * dz);
        if (l.shadowMode == ShadowVisibilityMode::Off || l.pos.y < focus_.y || away >= lampShadowRange_) continue;
        const bool walls = l.room.z > l.room.x && l.room.w > l.room.y;
        const bool sameRoom = !walls || (focus_.x >= l.room.x && focus_.x <= l.room.z && focus_.z >= l.room.y && focus_.z <= l.room.w);
        order.push_back({away + (sameRoom ? 0.0f : 4.0f), i});
    }
    std::sort(order.begin(), order.end());
    const size_t count = std::min(order.size(), size_t(lampShadowLimit_));
    const float limit = std::min(order.size() > count ? order[count].first : lampShadowRange_, lampShadowRange_);
    for (size_t k = 0; k < count; ++k)
        lampShadows_.push_back({lights_[order[k].second].pos, std::clamp((limit - order[k].first) / 1.5f, 0.0f, 1.0f)});
    return lampShadows_.size();
}

mat4 LightSystem::lampShadowMatrix(size_t tile) const {
    const float3 at = lampShadows_[tile].pos;
    return mat4::perspective(2.0f * std::atan(kLampShadowTan), 1.0f, kLampShadowNear, kLampShadowFar, dev_->info().clipDepthZeroToOne) *
           mat4::lookAt(at, at + float3{0, -1, 0}, float3{0, 0, 1});
}

// The nearest lamps for the toon shader (LightShaders.h toonLamps has the layout), measured from a point ahead of the
// view target. Lamps at almost the same place (doubled fixtures) count once, as the stronger one.
void LightSystem::packToonLamps() {
    toonLampCount_ = 0;
    if (toonLampLimit_ <= 0 || quality_ == LightQuality::Off || !interiorVolumes_.empty()) return;
    const float3 centre = focus_ + float3{camForward_.x, 0, camForward_.z} * 8.0f;
    toonOrder_.clear();
    for (uint32_t i = 0; i < lights_.size(); ++i) toonOrder_.push_back({length(lights_[i].pos - centre), i});
    std::sort(toonOrder_.begin(), toonOrder_.end());
    float reach = 1e6f;
    int count = 1;
    for (const auto& [distance, index] : toonOrder_) {
        const PointLight& l = lights_[index];
        const float3 energy = l.color * l.intensity;
        const float strength = std::max({energy.x, energy.y, energy.z});
        if (strength <= 0) continue;
        int slot = -1;
        for (int k = 1; k < count && slot < 0; ++k)
            if (length(float3{toonLamps_[k][0], toonLamps_[k][1], toonLamps_[k][2]} - l.pos) < 0.5f) slot = k;
        if (slot >= 0) continue;
        if (count > toonLampLimit_) { reach = distance; break; }
        const auto channel = [](float v) { return uint32_t(std::lround(std::clamp(v / 4.0f, 0.0f, 1.0f) * 63.0f)); };
        const uint32_t radius = uint32_t(std::clamp(std::lround(l.radius * 2.0f), 1l, 31l));
        const uint32_t down = l.spot() && l.dir.y < -0.9f ? 1u : 0u;
        const uint32_t bits = down << 23 | radius << 18 | channel(energy.x) << 12 | channel(energy.y) << 6 | channel(energy.z);
        float* lamp = toonLamps_[count++];
        lamp[0] = l.pos.x; lamp[1] = l.pos.y; lamp[2] = l.pos.z; lamp[3] = float(bits);
        float* shape = toonShape_[(count - 1) * 2];
        const bool walls = l.room.z > l.room.x && l.room.w > l.room.y;
        shape[0] = l.panelX; shape[1] = l.panelZ; shape[2] = shape[3] = 0;
        if (l.floorBeyond > 0) { shape[2] = -l.floorBeyond; shape[0] = std::clamp(l.brightness, 0.0f, 1.0f); }   // instead of a shadow tile and a panel
        else for (size_t tile = 0; tile < lampShadows_.size(); ++tile)
            if (length(lampShadows_[tile].pos - l.pos) < 0.01f) { shape[2] = float(tile + 1); shape[3] = lampShadows_[tile].strength; }
        shape[4] = walls ? l.room.x : -1e6f; shape[5] = walls ? l.room.y : -1e6f; shape[6] = walls ? l.room.z : 1e6f; shape[7] = walls ? l.room.w : 1e6f;
    }
    toonLamps_[0][0] = centre.x; toonLamps_[0][1] = centre.y; toonLamps_[0][2] = centre.z; toonLamps_[0][3] = reach;
    toonLampCount_ = std::max(count, 2);   // 2 = "on": no lamps at all is black, not the light map ramp
    if (count == 1) { toonLamps_[1][0] = centre.x; toonLamps_[1][1] = centre.y; toonLamps_[1][2] = centre.z; toonLamps_[1][3] = float(1u << 18); }
}

void LightSystem::renderMap() {
    const auto t0 = std::chrono::steady_clock::now();
    stats_ = LightStats{};
    stats_.mapSize = mapSize_;
    struct Done { LightSystem& s; std::chrono::steady_clock::time_point t0;
        ~Done() { s.stats_.mapMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } done{*this, t0};
    rasterSurfaceMapFence_=dev_?dev_->gpuSubmissionFence():0;
    rasterSurfaceMapGrid_=staticPointLightsActive();
    if(rasterSurfaceMapGrid_){mapReady_=false;u_.info[0]=0;return;}
    if(localVsmMap_&&(!dev_||localVsmMap_->binding.frameFence!=dev_->gpuSubmissionFence()||
       quality_!=LightQuality::High))clearLocalVsmLightMap();
    pickPixelLights();
    packToonLamps();
    stats_.lights = int(lights_.size());
    stats_.perPixel = int(u_.info[0]);
    if (quality_ == LightQuality::Off || !map_.valid() || !pipe_.valid()) { mapReady_ = false; return; }
    // Low: refresh every other frame; the old map stays valid because it is world-aligned.
    // Only when the map already covers this view's area: two views a frame (editor) differ.
    const float texel = extent_ / float(std::max(mapSize_, 16));
    const bool sameArea = std::fabs(originX_ - mapX_) < texel * 0.5f && std::fabs(originZ_ - mapZ_) < texel * 0.5f &&
                          std::fabs(extent_ - mapExtent_) < texel * 0.5f;
    if (quality_ == LightQuality::Low && (++mapFrame_ & 1u) && mapReady_ && sameArea) return;
    verts_.clear();
    std::vector<const LocalVsmLegacyLightMapState::Entry*> routes;
    if(localVsmMap_)routes.reserve(lights_.size());
    const float inv = 2.0f / extent_, k = 1.0f / kMapRange;
    for (size_t i = 0; i < lights_.size(); ++i) {
        const PointLight& l = lights_[i];   // every light, per-pixel ones too (they only add detail)
        const float cx = (l.pos.x - originX_) * inv - 1.0f, cy = (l.pos.z - originZ_) * inv - 1.0f, r = l.radius * inv;
        if (cx + r < -1 || cx - r > 1 || cy + r < -1 || cy - r > 1) continue;
        const float cr = std::min(l.color.x * l.intensity * k, 1.0f), cg = std::min(l.color.y * l.intensity * k, 1.0f),
                    cb = std::min(l.color.z * l.intensity * k, 1.0f);
        const float h = std::max(l.pos.y - (l.groundY > -1e8f ? l.groundY : l.pos.y - 1.0f), 0.1f);
        const float co = l.spot() ? l.cosOuter : -2.0f;
        const float gy = l.pos.y - h, sh = int(i) == shadowLight_ ? 1.0f : 0.0f;
        const MapVertex a{cx - r, cy - r, -1, -1, cr, cg, cb, 1, l.dir.x, l.dir.y, l.dir.z, h, co, l.cosInner, l.radius, 0, l.pos.x, l.pos.z, gy, sh},
                        b{cx + r, cy - r, 1, -1, cr, cg, cb, 1, l.dir.x, l.dir.y, l.dir.z, h, co, l.cosInner, l.radius, 0, l.pos.x, l.pos.z, gy, sh},
                        c{cx + r, cy + r, 1, 1, cr, cg, cb, 1, l.dir.x, l.dir.y, l.dir.z, h, co, l.cosInner, l.radius, 0, l.pos.x, l.pos.z, gy, sh},
                        d{cx - r, cy + r, -1, 1, cr, cg, cb, 1, l.dir.x, l.dir.y, l.dir.z, h, co, l.cosInner, l.radius, 0, l.pos.x, l.pos.z, gy, sh};
        verts_.insert(verts_.end(), {a, b, c, a, c, d});
        if(localVsmMap_)routes.push_back(localVsmMap_->find(i,l));
    }
    mapReady_ = true;
    mapX_ = originX_; mapZ_ = originZ_; mapExtent_ = extent_;
    mapHasLights_ = !verts_.empty();
    stats_.mapQuads = int(verts_.size() / 6);
    stats_.mapDrawn = mapHasLights_;
    if (!mapHasLights_) return; // nothing in the map: no pass, the shaders skip the fetch
    gfx::PassDesc p;
    p.colorTarget = map_;
    p.depthTarget = mapDepth_;
    p.clearColor[0] = p.clearColor[1] = p.clearColor[2] = p.clearColor[3] = 0.0f;
    p.clearColorEnabled = true;
    p.clearDepthEnabled = true;
    dev_->beginPass(p);
    dev_->setViewport({0, 0, mapSize_, mapSize_});
    LocalVsmLightMapUniforms mu{};
    std::memcpy(mu.spotVP,spotVP_.m,sizeof mu.spotVP);
    const bool z01=dev_->info().clipDepthZeroToOne;
    mu.spotInfo[0]=z01?1.f:.5f;mu.spotInfo[1]=z01?0.f:.5f;
    mu.spotInfo[2]=dev_->info().renderTargetFlipY?1.f:0.f;
    mu.spotInfo[3]=1.f/float(std::max(spotShadowSize_,1));
    const auto base=stream(vb_,vbCursor_,vbCap_,verts_.data(),verts_.size()*sizeof(MapVertex));
    auto ordinary=[&](size_t first,size_t count){
        dev_->setPipeline(pipe_);
        dev_->setUniforms(0,&mu,80);dev_->setTexture(0,spotShadow_);
        dev_->setVertexBuffer(vb_,base+first*6*sizeof(MapVertex));
        dev_->draw(uint32_t(count*6));
    };
    if(!localVsmMap_||routes.size()!=verts_.size()/6||
       !dev_->setPipelineChecked(localVsmMapPipe_)){
        if(localVsmMap_){clearLocalVsmLightMap();pickPixelLights();stats_.perPixel=int(u_.info[0]);}
        ordinary(0,verts_.size()/6);
    }else{
        // One splat per source, in original order. Only selected shadow
        // maps add a draw; all other consecutive splats remain batched.
        size_t first=0;
        while(first<routes.size()){
            const auto* entry=routes[first];
            if(!entry){
                size_t end=first+1;while(end<routes.size()&&!routes[end])++end;
                ordinary(first,end-first);first=end;continue;
            }
            if(dev_->setPipelineChecked(localVsmMapPipe_)){
                mu.local=entry->uniforms;
                dev_->setUniforms(0,&mu,sizeof mu);
                dev_->setTexture(0,spotShadow_);
                dev_->setTexture(1,localVsmMap_->binding.atlas);
                dev_->setTexture(2,localVsmMap_->binding.table);
                dev_->setVertexBuffer(vb_,base+first*6*sizeof(MapVertex));
                dev_->draw(6);
                ++stats_.localVsmMapDraws;++stats_.localVsmMapLights;
            }else ordinary(first,1);
            ++first;
        }
    }
    dev_->endPass();
}

void LightSystem::setClouds(float coverage, float strength, float scale, float offsetX, float offsetZ) {
    const float k = 0.11f * std::max(scale, 0.05f);   // ~1/9 rad per unit: clouds 20-40 units across
    u_.cloud[0] = offsetX * k; u_.cloud[1] = offsetZ * k; u_.cloud[2] = k;
    u_.cloud[3] = std::clamp(coverage, 0.0f, 1.0f);
    u_.sky[0] = coverage > 0.0f ? std::clamp(strength, 0.0f, 1.0f) : 0.0f;
}

bool LightSystem::beginReflection(int viewW, int viewH, float3 clear,int divisor) {
    reflReady_=false;
    if (!reflectionsWanted() || viewW <= 0 || viewH <= 0) return false;
    divisor=std::clamp(divisor,2,4);
    const int w = std::max(viewW / divisor, 16), h = std::max(viewH / divisor, 16);
    if(w!=reflW_ || h!=reflH_ || !reflColor_.valid() ||
       !reflDepth_.valid() || reflectionLinear_!=linearScene_) {
        gfx::TextureDesc td;
        td.width=w;td.height=h;td.renderTarget=true;
        td.filter=gfx::Filter::Linear;
        td.label="water reflection";
        td.format=linearScene_?gfx::PixelFormat::RGBA16F:gfx::PixelFormat::RGBA8;
        auto replacement=dev_->createTexture(td);
        gfx::TextureDesc dd=td;
        dd.format=gfx::PixelFormat::Depth;
        dd.filter=gfx::Filter::Nearest;
        dd.label="water reflection depth";
        auto replacementDepth=replacement.valid()?dev_->createTexture(dd):gfx::TextureHandle{};
        if(!replacement.valid() || !replacementDepth.valid()) {
            retireTarget(replacement,replacementDepth);
            return false;
        }
        retireTarget(reflColor_,reflDepth_);
        reflColor_=replacement;reflDepth_=replacementDepth;
        reflW_=w;reflH_=h;reflectionLinear_=linearScene_;
    }
    if (!reflColor_.valid() || !reflDepth_.valid()) return false;
    viewW_ = float(viewW); viewH_ = float(viewH);
    gfx::PassDesc p;
    p.colorTarget = reflColor_;
    p.depthTarget = reflDepth_;
    if (linearScene_) {
        auto decode = [](float c) { c = std::max(c, 0.0f); return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
        clear = {decode(clear.x), decode(clear.y), decode(clear.z)};
    }
    p.clearColor[0] = clear.x; p.clearColor[1] = clear.y; p.clearColor[2] = clear.z; p.clearColor[3] = 1;
    dev_->beginPass(p);
    dev_->setViewport({0, 0, w, h});
    return true;
}

void LightSystem::swapReflectionTargets(){
    using std::swap;
    swap(reflColor_,secondaryReflColor_);swap(reflDepth_,secondaryReflDepth_);
    swap(reflW_,secondaryReflW_);swap(reflH_,secondaryReflH_);
    swap(reflectionLinear_,secondaryLinear_);
}
void LightSystem::releaseNereidSecondaryReflection(){
    retireTarget(secondaryReflColor_,secondaryReflDepth_);
    secondaryReflColor_=secondaryReflDepth_={};
    secondaryReflW_=secondaryReflH_=0;secondaryReady_=false;secondaryMix_=0.f;
    stats_.nereidDualReflection=false;stats_.nereidReflectionPairBytes=0;
    stats_.nereidSecondaryW=stats_.nereidSecondaryH=0;
}
void LightSystem::orientNereidReflectionPair(int w,int h,int primary,int secondary){
    if(primary<2||primary>4||secondary<2||secondary>4||primary==secondary||w<=0||h<=0)return;
    // At fade midpoint exchange existing allocations rather than reallocating.
    if(secondaryReflColor_.valid()&&secondaryReflDepth_.valid()&&secondaryLinear_==linearScene_&&
       secondaryReflW_==std::max(w/primary,16)&&secondaryReflH_==std::max(h/primary,16)&&
       reflW_==std::max(w/secondary,16)&&reflH_==std::max(h/secondary,16)&&reflectionLinear_==linearScene_)
        swapReflectionTargets();
}
bool LightSystem::beginNereidSecondaryReflection(int w,int h,float3 clear,int divisor){
    secondaryReady_=false;reflReady_=false;
    swapReflectionTargets();
    if(beginReflection(w,h,clear,divisor))return true;
    swapReflectionTargets();return false;
}
void LightSystem::endNereidSecondaryReflection(){
    dev_->endPass();
    secondaryReady_=dev_->gpuHealthy();
    swapReflectionTargets();
    reflReady_=false;
}
bool LightSystem::promoteNereidSecondaryReflection(){
    if(!dev_||!dev_->gpuHealthy()||!secondaryReady_||
       !secondaryReflColor_.valid()||!secondaryReflDepth_.valid())return false;
    // The alternate was rendered during THIS view. A primary allocation
    // failure must not discard that valid current-camera reflection.
    swapReflectionTargets();
    reflReady_=true;secondaryReady_=false;
    stats_.reflection=true;stats_.reflW=reflW_;stats_.reflH=reflH_;
    stats_.nereidReflectionPromoted=true;
    return true;
}
void LightSystem::activateNereidDualReflection(float weight,uint64_t bytes){
    if(!reflReady_||!secondaryReady_||!dev_->gpuHealthy())return;
    secondaryMix_=std::clamp(weight,0.f,1.f);
    nereidReflectionSuppression_=0.f;
    stats_.nereidDualReflection=true;stats_.nereidReflectionPairBytes=bytes;
    stats_.nereidSecondaryW=secondaryReflW_;stats_.nereidSecondaryH=secondaryReflH_;
}
void LightSystem::bindNereidSecondaryReflection(int slot){
    if(dev_)dev_->setTexture(slot,nereidDualReflectionReady()?secondaryReflColor_:black_);
}
void LightSystem::setNereidReflectionWeight(float weight){
    nereidReflectionSuppression_=std::isfinite(weight)?1.f-std::clamp(weight,0.f,1.f):0.f;
}
void LightSystem::endReflection() {
    dev_->endPass();
    reflReady_ = dev_->gpuHealthy();
    stats_.reflection = reflReady_; stats_.reflW = reflReady_?reflW_:0; stats_.reflH = reflReady_?reflH_:0;
}

bool LightSystem::requestPlanarReflectionColorReadback(
    gfx::Device::ColorReadFn callback) const {
    return dev_ && reflReady_ && reflColor_.valid() &&
           !reflectionLinear_ && reflW_ > 0 && reflH_ > 0 &&
           dev_->readColorTextureAsync(reflColor_, std::move(callback));
}

gfx::TextureHandle LightSystem::prepareUniforms() {
    const bool useMap = mapReady_ && mapHasLights_ && quality_ != LightQuality::Off;
    u_.map[0] = mapX_; u_.map[1] = mapZ_; u_.map[2] = 1.0f / mapExtent_; u_.map[3] = useMap ? 1.0f : 0.0f;
    u_.info[1] = kMapRange;
    u_.info[2] = dev_->info().renderTargetFlipY ? 1.0f : 0.0f;
    u_.info[3] = nightGlow_;
    if (quality_ == LightQuality::Off) u_.info[0] = 0;
    // the reflection is sampled by gl_FragCoord of the main view (its size, not the half-res target)
    u_.sky[1] = reflReady_ ? 0.9f : 0.0f;
    u_.sky[2] = 1.0f / viewW_; u_.sky[3] = 1.0f / viewH_;
    u_.env[0] = quality_ == LightQuality::Medium || quality_ == LightQuality::High ? 1.0f : 0.0f;
    u_.env[1] = unlitTint_.x; u_.env[2] = unlitTint_.y; u_.env[3] = unlitTint_.z;
    const bool grid=staticPointLightsActive();
    float4 giPoint{pointScale_.x,pointScale_.y,pointScale_.z,float(indirectQuality_)},giSun{sunScale_.x,sunScale_.y,sunScale_.z,0},giSky{skyScale_.x,skyScale_.y,skyScale_.z,0};
    std::memcpy(u_.giPoint,&giPoint,sizeof giPoint);std::memcpy(u_.giSun,&giSun,sizeof giSun);std::memcpy(u_.giSky,&giSky,sizeof giSky);
    const float4 zero{};
    std::memcpy(u_.gridOrigin,grid?&gridOrigin_:&zero,sizeof(float4));
    std::memcpy(u_.gridSize,grid?&gridSize_:&zero,sizeof(float4));
    interior_volume::pack(interiorVolumes_,u_.interiorInfo,u_.interior);
    if(toonLampCount_>0&&interiorVolumes_.empty()){
        static_assert(sizeof toonLamps_==sizeof u_.interior);
        std::memcpy(u_.interior,toonLamps_,sizeof toonLamps_);
        static_assert(sizeof toonShape_==sizeof u_.lampShape);
        std::memcpy(u_.lampShape,toonShape_,sizeof toonShape_);std::memcpy(u_.lampShape,&toonRamp_,sizeof toonRamp_);
        const float4 view{kLampShadowTan,kLampShadowNear,kLampShadowFar,lampShadowLight_};std::memcpy(u_.lampShape[1],&view,sizeof view);
        u_.interiorInfo[3]=float(toonLampCount_);
    }
    u_.interiorInfo[1]=nereidReflectionSuppression_;
    u_.interiorInfo[2]=nereidDualReflectionReady()?secondaryMix_:0.f;
    return grid ? staticGrid_ : useMap ? map_ : black_;
}

void LightSystem::bind(int uniformSlot, int textureSlot, int reflectionSlot, bool mapReflections) {
    if (!dev_) return;
    const gfx::TextureHandle texture = prepareUniforms();
    if (!mapReflections) u_.env[0] = 0.0f;
    dev_->setUniforms(uniformSlot, &u_, sizeof u_);
    dev_->setTexture(textureSlot, texture);
    if (reflectionSlot >= 0) dev_->setTexture(reflectionSlot, reflReady_ ? reflColor_ : black_);
}

void LightSystem::refreshRasterSurfaceMapIfNeeded(){
    if(dev_&&rasterSurfaceMapFence_&&rasterSurfaceMapFence_==dev_->gpuSubmissionFence()&&
       rasterSurfaceMapGrid_&&!staticPointLightsActive())renderMap();
}
bool LightSystem::rasterSurfaceSnapshot(gfx::Device& d,LightUniforms& uniforms,gfx::TextureHandle& texture){
    texture={};
    if(dev_!=&d||!rasterSurfaceLightingAvailable()||!d.gpuHealthy()||
       !rasterSurfaceMapFence_||rasterSurfaceMapFence_!=d.gpuSubmissionFence()||
       (rasterSurfaceMapGrid_&&!staticPointLightsActive()))return false;
    texture=prepareUniforms();uniforms=u_;
    uniforms.sky[1]=0.f;uniforms.env[0]=0.f;
    return texture.valid();
}

bool LightSystem::rayTracingSnapshot(LightUniforms& uniforms, gfx::TextureHandle& texture) {
    if (!dev_) return false;
    texture = prepareUniforms();
    uniforms = u_;
    uniforms.sky[1] = 0.0f;
    uniforms.env[0] = 0.0f;   // the hit is shaded by rays: no light-map reflection estimate there either   // no planar water reflection lookup at a ray hit (screen-space texture)
    return texture.valid();
}

void LightSystem::addContactShadow(float3 c, float hx, float hz, float strength, bool box, float softness) {
    if (!contact_ || strength <= 0 || decals_.size() >= kMaxLights * 6) return;
    contacts_.push_back({c,hx,hz,strength,box,softness});
    const float y = c.y + 0.025f, s = box ? 1.0f : 0.0f;
    const HaloVertex v0{c.x - hx, y, c.z - hz, -1, -1, s, softness, 0, strength}, v1{c.x + hx, y, c.z - hz, 1, -1, s, softness, 0, strength},
                     v2{c.x + hx, y, c.z + hz, 1, 1, s, softness, 0, strength}, v3{c.x - hx, y, c.z + hz, -1, 1, s, softness, 0, strength};
    decals_.insert(decals_.end(), {v0, v1, v2, v0, v2, v3});
}

void LightSystem::drawHalos(const mat4& viewProj, bool decals) {
    if (dev_ && decals && !decals_.empty() && decalPipe_.valid()) {
        dev_->setPipeline(decalPipe_);
        dev_->setUniforms(0, viewProj.m, sizeof viewProj.m);
        dev_->setVertexBuffer(decalVB_, stream(decalVB_, decalCursor_, smallCap_, decals_.data(), decals_.size() * sizeof(HaloVertex)));
        dev_->draw(uint32_t(decals_.size()));
    }
    if (!dev_ || quality_ == LightQuality::Off || !haloPipe_.valid()) return;
    halos_.clear();
    for (const auto* list : {&lights_, &haloOnly_}) for (const PointLight& l : *list) {
        if (l.halo <= 0 || l.haloAlpha <= 0) continue;
        const float3 r = camRight_ * l.halo, u = camUp_ * l.halo;
        // colour in display space: keep the hue, cap the brightness
        const float m = std::max({l.color.x, l.color.y, l.color.z, 1e-3f});
        const float cr = l.color.x / m, cg = l.color.y / m, cb = l.color.z / m, a = std::min(l.haloAlpha, 1.5f);
        const float3 p0 = l.pos - r - u, p1 = l.pos + r - u, p2 = l.pos + r + u, p3 = l.pos - r + u;
        const HaloVertex v0{p0.x, p0.y, p0.z, -1, -1, cr, cg, cb, a}, v1{p1.x, p1.y, p1.z, 1, -1, cr, cg, cb, a},
                         v2{p2.x, p2.y, p2.z, 1, 1, cr, cg, cb, a}, v3{p3.x, p3.y, p3.z, -1, 1, cr, cg, cb, a};
        halos_.insert(halos_.end(), {v0, v1, v2, v0, v2, v3});
    }
    // spot shafts: a strip from the light along the beam to where it meets the ground
    beams_.clear();
    const float3 fwd = normalize(cross(camUp_, camRight_));
    for (const PointLight& l : lights_) {
        if (!l.spot() || l.beam <= 0) continue;
        const float h = std::max(l.pos.y - (l.groundY > -1e8f ? l.groundY : l.pos.y - 1.0f), 0.1f);
        const float len = l.dir.y < -0.05f ? std::min(h / -l.dir.y, l.radius) : l.radius * 0.6f;
        const float tanHalf = std::sqrt(std::max(1.0f - l.cosOuter * l.cosOuter, 0.0f)) / std::max(l.cosOuter, 0.05f);
        const float w0 = 0.25f, w1 = std::max(len * tanHalf * 1.2f, w0 * 2.0f);
        const float3 axis = l.dir * len, p0 = l.pos, p1 = l.pos + axis;
        float3 side = cross(l.dir, fwd);
        side = length(side) < 1e-3f ? camRight_ : normalize(side);
        const float m = std::max({l.color.x, l.color.y, l.color.z, 1e-3f});
        const float cr = l.color.x / m, cg = l.color.y / m, cb = l.color.z / m, a = std::min(l.beam, 1.0f);
        const float3 a0 = p0 - side * w0, a1 = p0 + side * w0, b1 = p1 + side * w1, b0 = p1 - side * w1;
        const HaloVertex v0{a0.x, a0.y, a0.z, -1, 0, cr, cg, cb, a}, v1{a1.x, a1.y, a1.z, 1, 0, cr, cg, cb, a},
                         v2{b1.x, b1.y, b1.z, 1, 1, cr, cg, cb, a}, v3{b0.x, b0.y, b0.z, -1, 1, cr, cg, cb, a};
        beams_.insert(beams_.end(), {v0, v1, v2, v0, v2, v3});
    }
    if (decals) { stats_.beams = int(beams_.size() / 6); stats_.halos = int(halos_.size() / 6); stats_.decals = int(decals_.size() / 6); }
    if (!beams_.empty() && beamPipe_.valid()) {
        dev_->setPipeline(beamPipe_);
        dev_->setUniforms(0, viewProj.m, sizeof viewProj.m);
        dev_->setVertexBuffer(beamVB_, stream(beamVB_, beamCursor_, smallCap_, beams_.data(), beams_.size() * sizeof(HaloVertex)));
        dev_->draw(uint32_t(beams_.size()));
    }
    if (halos_.empty()) return;
    dev_->setPipeline(haloPipe_);
    dev_->setUniforms(0, viewProj.m, sizeof viewProj.m);
    dev_->setVertexBuffer(haloVB_, stream(haloVB_, haloCursor_, smallCap_, halos_.data(), halos_.size() * sizeof(HaloVertex)));
    dev_->draw(uint32_t(halos_.size()));
}

} // namespace aiverse::render
