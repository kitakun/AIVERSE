// RT reflections stage 4: adapter RtScene -> material tables and the ray-query reflection kernel.
#include "RtReflections.h"

#include "Lights.h"
#include "LumaWeaveGpuPacket.h"
#include "Model.h"
#include "RtReflectionShaders.h"
#include "RtReflectionShadersMetal.h"
#include "RtScene.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace aiverse::render {

static_assert(sizeof(LightUniforms) == sizeof(float) * 716, "RtFrameResources::lightBlock mirrors LightUniforms");

float rtSrgbDecode(float c) {
    c = std::max(c, 0.0f);
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

void rtDrawObjectsFromScene(const RtScene& scene, std::vector<rt::RtDrawObject>& out) {
    out.clear();
    const auto& records = scene.instances();
    out.reserve(records.size());
    for (const RtInstanceRecord& r : records) {
        if (!r.objectId || r.userId >= rt::kRtMaxInstanceSlots) continue;
        rt::RtDrawObject o;
        o.objectId = r.objectId;
        o.row = r.userId;
        o.meshVertices = r.vertexLayout == uint8_t(RtVertexLayout::Mesh);
        if (!o.meshVertices) {
            o.model = static_cast<const Model*>(r.owner);
            o.material = static_cast<const Material*>(r.material);
            if (!o.model || !o.material) continue;
            const bool own = r.materialIndex >= 0 && size_t(r.materialIndex) < o.model->materials.size() &&
                             &o.model->materials[size_t(r.materialIndex)] == o.material;
            o.materialIndex = own ? r.materialIndex : -1;   // overrides are keyed by the Material object
        } else {
            // Custom renderers may give their mesh material an identity (one table entry per pointer);
            // never dereferenced for mesh-layout sources.
            o.material = static_cast<const Material*>(r.material);
            o.meshRoughness = r.meshRoughness;
            o.meshMetallic = r.meshMetallic;
        }
        // Row-major 3x4 -> column-major 4x4 (mat4::m[c * 4 + r]).
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 4; ++col) o.world.m[col * 4 + row] = r.transform[row * 4 + col];
        o.world.m[3] = o.world.m[7] = o.world.m[11] = 0.0f; o.world.m[15] = 1.0f;
        o.tint = float4{r.tint[0], r.tint[1], r.tint[2], r.tint[3]};
        o.transparent = (r.mask & gfx::kAccelMaskTransparent) != 0;
        o.vertexBuffer = r.geometry.vertexBuffer;
        o.indexBuffer = r.geometry.indexBuffer;
        const uint32_t stride = std::max<uint32_t>(r.geometry.vertexStride, 1u);
        if (o.meshVertices && r.geometry.vertexStride != 28u) o.vertexStride = r.geometry.vertexStride;
        o.baseVertex = uint32_t(r.geometry.vertexOffset / stride);
        o.firstIndex = uint32_t(r.geometry.indexOffset / sizeof(uint32_t));
        o.indexCount = r.geometry.indexCount;
        out.push_back(o);
    }
}

rt::RtMaterialSource rtDrawObjectMaterial(const rt::RtDrawObject& o) {
    if (!o.meshVertices && o.model && o.material) return rt::materialSource(*o.model, *o.material);
    // Renderer3D meshes: lit vertex-coloured surfaces; the draw tint is per instance.
    rt::RtMaterialSource s;
    s.constants.roughness = o.meshRoughness >= 0.0f ? std::min(o.meshRoughness, 1.0f) : 0.6f;
    s.constants.metallic = o.meshMetallic >= 0.0f ? std::min(o.meshMetallic, 1.0f) : 0.0f;
    s.constants.flags = rt::kRtMatVertexColors;
    return s;
}

std::string rtReflectionKernelGlsl(uint32_t textureCapacity) { return rtrefl::glslKernel(textureCapacity); }
bool RtReflectionPass::lumaShaderAvailable() const { return !rtrefl::rtLumaGlsl().empty(); }

// LumaWeave packet -> data words (RtReflectionShaders.h rtrLumaLights): lights (LumaGpuLight, 20 words each),
// cells (LumaGpuClusterEntry, 4 words), candidate indices padded to a multiple of 4.
static void rtLumaWords(const LumaGpuInputPacket& p, std::vector<uint32_t>& w) {
    static_assert(sizeof(LumaGpuLight) == 80 && sizeof(LumaGpuClusterEntry) == 16, "LumaWeave GPU records");
    w.assign(p.lights.size() * 20 + p.cells.size() * 4 + (p.candidateIndices.size() + 3) / 4 * 4, 0u);
    size_t o = 0;
    if (!p.lights.empty()) std::memcpy(w.data(), p.lights.data(), p.lights.size() * 80);
    o += p.lights.size() * 20;
    if (!p.cells.empty()) std::memcpy(w.data() + o, p.cells.data(), p.cells.size() * 16);
    o += p.cells.size() * 4;
    if (!p.candidateIndices.empty()) std::memcpy(w.data() + o, p.candidateIndices.data(), p.candidateIndices.size() * 4);
}
std::string rtReflectionKernelMsl(uint32_t textureCapacity) { return rtrefl::mslKernel(textureCapacity); }

bool RtReflectionPass::init(gfx::Device& dev, uint32_t textureCapacity) {
    if (dev_ == &dev && capacity_ == textureCapacity && (compute_.valid() || failed_)) return compute_.valid();
    shutdown();
    dev_ = &dev;
    capacity_ = textureCapacity;
    const auto fail = [&](std::string why) { error_ = std::move(why); failed_ = true; return false; };
#if defined(__EMSCRIPTEN__)
    return fail("hardware ray queries unavailable in WebGL2");
#else
    if (!dev.info().rayTracing) return fail("device has no ray tracing");
    if (!dev.supportsCompute()) return fail("device has no compute");
    const gfx::TextureTableCaps caps = dev.textureTableCaps();
    if (!caps.supported) return fail(std::string("bindless texture tables unavailable: ") + (caps.reason ? caps.reason : ""));
    if (!textureCapacity || textureCapacity > caps.maxTextures) return fail("texture table capacity out of range");
    const std::string glsl = rtReflectionKernelGlsl(textureCapacity);
    const std::string msl = rtReflectionKernelMsl(textureCapacity);
    gfx::ComputeDesc cd;
    cd.glsl = glsl.c_str();
    cd.msl = msl.c_str();
    cd.label = "RT reflections";
    cd.vulkanLayout = gfx::VulkanComputeLayout::TextureResourcesRayQuery;
    cd.textureTableCapacity = textureCapacity;
    compute_ = dev.createCompute(cd);
    if (!compute_.valid()) return fail("kernel unavailable: " + dev.lastError());
    for (auto [buffer, bytes, label] : {std::tuple{&lightBuffer_, sizeof(LightUniforms), "RT hit lights"},
                                        // Vulkan: GI block + probe constants in one buffer (binding 15)
                                        std::tuple{&giBuffer_, sizeof(float) * 136, "RT hit dynamic GI + probes"},
                                        // Metal: probe constants in their own buffer(4)
                                        std::tuple{&probeBuffer_, sizeof(float) * 100, "RT hit probes"},
                                        // Metal: LumaWeave words (Dynamic buffers grow in updateBuffer)
                                        std::tuple{&lumaBuffer_, size_t(64), "RT hit LumaWeave lights"}}) {
        gfx::BufferDesc bd;
        bd.type = gfx::BufferType::Storage;
        bd.usage = gfx::Usage::Dynamic;
        bd.size = bytes;
        bd.label = label;
        *buffer = dev.createBuffer(bd);
        if (!buffer->valid()) { shutdown(); return fail(std::string(label) + " buffer: " + dev.lastError()); }
        if (buffer == &giBuffer_) giBytes_ = bytes;
        if (buffer == &lumaBuffer_) lumaBytes_ = bytes;
    }
    error_.clear();
    return true;
#endif
}

void RtReflectionPass::shutdown() {
    if (dev_ && compute_.valid()) dev_->destroyCompute(compute_);
    for (gfx::BufferHandle* b : {&lightBuffer_, &giBuffer_, &probeBuffer_, &lumaBuffer_}) { if (dev_ && b->valid()) dev_->destroyBuffer(*b); *b = {}; }
    lumaWords_.clear();
    lumaLights_ = 0;
    giBytes_ = lumaBytes_ = 0;
    compute_ = {};
    failed_ = false;
    capacity_ = 0;
}

bool RtReflectionPass::ensureCapacity(gfx::BufferHandle& buffer, size_t& capacity, size_t bytes, const char* label) {
    if (buffer.valid() && capacity >= bytes) return true;
    size_t grown = std::max<size_t>(capacity, 64);
    while (grown < bytes) grown *= 2;
    gfx::BufferDesc bd;
    bd.type = gfx::BufferType::Storage;
    bd.usage = gfx::Usage::Dynamic;
    bd.size = grown;
    bd.label = label;
    const gfx::BufferHandle next = dev_->createBuffer(bd);
    if (!next.valid()) return false;
    if (buffer.valid()) dev_->destroyBuffer(buffer);   // backends defer destruction past in-flight frames
    buffer = next;
    capacity = grown;
    return true;
}

bool RtReflectionPass::dispatch(const RtFrameResources& scene, const RtReflectionView& v, const RtReflectionTargets& t) {
    if (!dev_ || !compute_.valid()) { error_ = "kernel not initialized"; return false; }
    if (!scene.available || !scene.tlas.valid() || !scene.materials.valid() || !scene.instances.valid() ||
        !scene.textures.valid()) { error_ = "scene resources unavailable"; return false; }
    if (!t.depth.valid() || !t.surfaceGbuffer.valid() || !t.reflection.valid() || !t.aux.valid() ||
        v.width < 1 || v.height < 1 || v.sceneWidth < 1 || v.sceneHeight < 1) { error_ = "targets unavailable"; return false; }
    rtrefl::Uniforms u{};
    std::memcpy(u.invViewProj, v.invViewProj, sizeof u.invViewProj);
    u.eye[0] = v.eye[0]; u.eye[1] = v.eye[1]; u.eye[2] = v.eye[2]; u.eye[3] = v.flipY ? 1.0f : 0.0f;
    u.size[0] = float(v.width); u.size[1] = float(v.height); u.size[2] = float(v.sceneWidth); u.size[3] = float(v.sceneHeight);
    u.params0[0] = v.maxRoughness; u.params0[1] = std::max(v.rayDistance, 0.01f);
    u.params0[2] = float(v.frameIndex % 1024u); u.params0[3] = v.mirrorRoughness;
    u.params1[0] = v.zeroToOne ? 1.0f : 0.0f; u.params1[1] = v.hybrid ? 0.0f : 1.0f;
    u.params1[2] = float(std::clamp(v.samplesPerPixel, 1, 4)); u.params1[3] = v.shadowRays ? 1.0f : 0.0f;
    const float len = std::sqrt(v.sunDir[0] * v.sunDir[0] + v.sunDir[1] * v.sunDir[1] + v.sunDir[2] * v.sunDir[2]);
    for (int i = 0; i < 3; ++i) {
        u.sunDir[i] = len > 0 ? v.sunDir[i] / len : (i == 1 ? 1.0f : 0.0f);
        u.sunColor[i] = v.sunColor[i]; u.skyColor[i] = v.skyColor[i]; u.groundColor[i] = v.groundColor[i];
    }
    u.sunDir[3] = v.sunIntensity;
    u.sunColor[3] = v.ambientScale;
    u.skyColor[3] = scene.environmentIntensity;
    u.groundColor[3] = scene.environmentRotation;
    u.env[0] = scene.environment.valid() ? 1.0f : 0.0f;
    u.env[1] = v.ssrAccept;
    u.env[2] = 0.01f;     // constant normal offset (world units)
    u.env[3] = 0.0015f;   // + per unit of view distance (depth precision grows with distance)
    u.ssr[0] = (!v.hybrid && v.ssrFallback && t.ssrHit.valid()) ? 1.0f : 0.0f;
    u.ssr[1] = float(std::clamp(v.bounces, 1, 4));
    u.ssr[2] = std::clamp(v.bounceMaxRoughness, 0.0f, 1.0f);
    u.ssr[3] = std::max(v.minThroughput, 0.0f);
    u.lights[0] = scene.lights && scene.lightTexture.valid() ? 1.0f : 0.0f;
    u.lights[1] = scene.dynamicGi && scene.dynamicGiAtlas.valid() ? 1.0f : 0.0f;
    u.lights[2] = scene.reflectionProbes && scene.probeAtlas.valid() ? 1.0f : 0.0f;
    u.lights[3] = v.debugInstances ? 1.0f : 0.0f;   // diagnostics: instance colours (rt/phantoms)
    u.glass[0] = v.glass ? 1.0f : 0.0f;
    u.glass[1] = float(std::clamp(v.glassLayers, 1, 4));
    u.glass[2] = std::clamp(v.glassTint, 0.0f, 1.0f);
    u.ao[0] = float(std::clamp(v.hitAoRays, 0, 2));
    u.ao[1] = std::max(v.hitAoRadius, 0.0f);
    u.ao[2] = std::clamp(v.hitAoStrength, 0.0f, 4.0f);
    u.glass[3] = float(scene.instanceRecords);   // kernel bounds (rtrRecordOk); exact as floats below 2^24
    u.ao[3] = float(scene.materialRecords);
    // LumaWeave lights (cluster grid + candidates of the frame's published packet).
    const LumaGpuInputPacket* luma = v.lumaLights && scene.luma && !scene.luma->lights.empty() &&
                                     !scene.luma->cells.empty() && lumaShaderAvailable() ? scene.luma.get() : nullptr;
    lumaLights_ = luma ? uint32_t(luma->lights.size()) : 0u;
    if (luma) {
        const auto& g = luma->uniforms;
        u.luma[0] = 1.0f; u.luma[1] = float(luma->lights.size()); u.luma[2] = g.cellSize.w;
        u.lumaOrigin[0] = g.origin.x; u.lumaOrigin[1] = g.origin.y; u.lumaOrigin[2] = g.origin.z;
        u.lumaCell[0] = g.cellSize.x; u.lumaCell[1] = g.cellSize.y; u.lumaCell[2] = g.cellSize.z; u.lumaCell[3] = g.cellSize.w;
        u.lumaDims[0] = float(g.dims[0]); u.lumaDims[1] = float(g.dims[1]); u.lumaDims[2] = float(g.dims[2]);
        u.lumaDims[3] = float(luma->cells.size());
        rtLumaWords(*luma, lumaWords_);
    } else {
        lumaWords_.clear();
    }
    u.fog[0] = v.fogColor[0]; u.fog[1] = v.fogColor[1]; u.fog[2] = v.fogColor[2]; u.fog[3] = std::max(v.fogDensity, 0.0f);
    {
        static const std::array<float, 716> noLights{};
        std::array<float, 136> gp{};
        if (u.lights[1] > 0.5f) std::copy(scene.dynamicGiBlock.begin(), scene.dynamicGiBlock.end(), gp.begin());
        if (u.lights[2] > 0.5f) std::copy(scene.probeBlock.begin(), scene.probeBlock.end(), gp.begin() + 36);
        const auto& lb = u.lights[0] > 0.5f ? scene.lightBlock : noLights;
        dev_->updateBuffer(lightBuffer_, lb.data(), sizeof(float) * lb.size(), 0);
        dev_->updateBuffer(giBuffer_, gp.data(), sizeof(float) * gp.size(), 0);
        dev_->updateBuffer(probeBuffer_, gp.data() + 36, sizeof(float) * 100, 0);
        // LumaWeave words: Vulkan = after the GI + probe block in the same buffer (binding 15, rtLumaData);
        // Metal = buffer(5). Only written while LumaWeave lights are on (off: the buffer keeps its earlier size).
        if (!lumaWords_.empty()) {
            // The buffer must hold every word the kernel may read (light count / cells in the uniforms below).
            const size_t bytes = lumaWords_.size() * sizeof(uint32_t);
            const bool metalLuma = dev_->info().backend == gfx::Backend::Metal;
            const size_t offset = metalLuma ? 0 : sizeof(float) * gp.size();
            bool written = metalLuma ? ensureCapacity(lumaBuffer_, lumaBytes_, bytes, "RT hit LumaWeave lights")
                                     : ensureCapacity(giBuffer_, giBytes_, offset + bytes, "RT hit dynamic GI + probes");
            if (written && !metalLuma && giBytes_ >= offset + bytes)   // a new Vulkan buffer needs its head again
                written = dev_->updateSharedBufferChecked(giBuffer_, gp.data(), sizeof(float) * gp.size(), 0);
            if (written)
                written = dev_->updateSharedBufferChecked(metalLuma ? lumaBuffer_ : giBuffer_, lumaWords_.data(), bytes, offset);
            if (!written) {   // never let the kernel read words that are not there
                u.luma[0] = 0.0f; u.luma[1] = 0.0f; u.lumaDims[3] = 0.0f;
                lumaLights_ = 0;
            }
        }
    }
    const bool metal = dev_->info().backend == gfx::Backend::Metal;
    if (!dev_->beginCompute(compute_)) { error_ = "beginCompute: " + dev_->lastError(); return false; }
    bool ok = dev_->bindComputeStorageTexture(rtrefl::kOutReflection, t.reflection) &&
              dev_->bindComputeStorageTexture(rtrefl::kOutAux, t.aux);
    if (ok) {
        dev_->setComputeTexture(rtrefl::kTexDepth, t.depth);
        dev_->setComputeTexture(rtrefl::kTexGbuffer, t.surfaceGbuffer);
        dev_->setComputeTexture(rtrefl::kTexSsrHit, t.ssrHit.valid() ? t.ssrHit : t.surfaceGbuffer);
        dev_->setComputeTexture(rtrefl::kTexEnvironment, scene.environment.valid() ? scene.environment : t.surfaceGbuffer);
        dev_->setComputeBuffer(rtrefl::kBufMaterials, scene.materials);
        dev_->setComputeBuffer(rtrefl::kBufInstances, scene.instances);
        dev_->setComputeBuffer(rtrefl::kBufLights, lightBuffer_);
        dev_->setComputeBuffer(rtrefl::kBufDynamicGi, giBuffer_);
        dev_->setComputeTexture(rtrefl::kTexLights, u.lights[0] > 0.5f ? scene.lightTexture : t.surfaceGbuffer);
        dev_->setComputeTexture(rtrefl::kTexDynamicGi, u.lights[1] > 0.5f ? scene.dynamicGiAtlas : t.surfaceGbuffer);
        if (metal) dev_->setComputeBuffer(rtrefl::kBufProbesMetal, probeBuffer_);
        if (metal) dev_->setComputeBuffer(rtrefl::kBufLumaMetal, lumaBuffer_);
        dev_->setComputeTexture(metal ? rtrefl::kTexProbeAtlasMetal : rtrefl::kTexProbeAtlasVulkan,
                                u.lights[2] > 0.5f ? scene.probeAtlas : t.surfaceGbuffer);
        dev_->setComputeUniforms(&u, sizeof u);
        ok = dev_->bindComputeTextureTable(scene.textures) &&
             dev_->bindComputeAccel(metal ? rtrefl::kAccelSlotMetal : rtrefl::kAccelSlotVulkan, scene.tlas) &&
             dev_->useComputeBuffers(scene.geometry.data(), uint32_t(scene.geometry.size()));
    }
    if (ok) ok = dev_->dispatchChecked(uint32_t(v.width), uint32_t(v.height));
    if (!ok) error_ = "dispatch: " + dev_->lastError();
    dev_->endCompute();
    if (ok) ++dispatches_;
    return ok;
}

} // namespace aiverse::render
