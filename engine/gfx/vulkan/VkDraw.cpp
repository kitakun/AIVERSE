// Vulkan backend: shaders, pipelines, render passes and draws.
#include "VkDevice.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <semaphore>
#include <system_error>
#include <thread>

namespace aiverse::gfx::vk {

// ---------- shaders ----------
VkShaderModule VulkanDevice::createModule(const std::vector<uint32_t>& code) {
    auto ci = vkStruct<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    ci.codeSize = code.size() * sizeof(uint32_t);
    ci.pCode = code.data();
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &ci, nullptr, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    return m;
}

namespace {
double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}

ShaderHandle VulkanDevice::createShader(const ShaderDesc& d) {
    if (!d.glslVertex || !d.glslFragment) { error_ = "shader has no GLSL source"; return {}; }
    const auto t0 = std::chrono::steady_clock::now();
    struct Count { PipelineBuildStats& s; std::chrono::steady_clock::time_point t0;
                   ~Count() { ++s.shaders; s.shaderMs += msSince(t0); } } count{buildStats_, t0};
    SpirvProgram prog;
    // The host prelude is part of the stored source, so the HDR / UByte4 variants built later keep it.
    const std::string vsrc = glslPrelude_ + d.glslVertex, fsrc = glslPrelude_ + d.glslFragment;
    if (!compileProgram(vsrc, fsrc, d.linearTarget, prog)) { error_ = prog.error; return {}; }
    VShader s;
    s.vs = vsrc; s.fs = fsrc; s.linear = d.linearTarget; s.shadowSlots = prog.shadowSlots;
    s.vert = createModule(prog.vertex);
    s.frag = createModule(prog.fragment);
    if (!s.vert || !s.frag) {
        if (s.vert) vkDestroyShaderModule(device_, s.vert, nullptr);
        if (s.frag) vkDestroyShaderModule(device_, s.frag, nullptr);
        error_ = "vkCreateShaderModule failed";
        return {};
    }
    return {shaders_.add(std::move(s))};
}

Device::ShaderJob VulkanDevice::createShaderAsync(const ShaderDesc& d) {
    if (!d.glslVertex || !d.glslFragment) return Device::createShaderAsync(d);
    // The descriptor's strings belong to the caller: copy them before the worker starts.
    struct Job {
        std::string vs, fs;
        bool linear = false, published = false, ok = false;
        std::future<SpirvProgram> program;
        ShaderHandle handle;
    };
    auto job = std::make_shared<Job>();
    job->vs = glslPrelude_ + d.glslVertex; job->fs = glslPrelude_ + d.glslFragment; job->linear = d.linearTarget;
    try {
        job->program = std::async(std::launch::async, [vs = job->vs, fs = job->fs, linear = job->linear] {
            SpirvProgram prog;
            if (!compileProgram(vs, fs, linear, prog) && prog.error.empty()) prog.error = "GLSL compilation failed";
            return prog;
        });
    } catch (const std::exception&) {
        return Device::createShaderAsync(d);   // no thread available: compile here
    }
    ++buildStats_.asyncShaders;
    // Polled on the device thread only (Device::ShaderJob contract); the modules are created here.
    return [this, job](ShaderHandle& out) {
        if (!job->published) {
            if (job->program.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
            SpirvProgram prog = job->program.get();
            job->published = true;
            if (!prog.error.empty()) { error_ = prog.error; out = {}; return true; }
            VShader s;
            s.vs = job->vs; s.fs = job->fs; s.linear = job->linear; s.shadowSlots = prog.shadowSlots;
            s.vert = createModule(prog.vertex);
            s.frag = createModule(prog.fragment);
            if (!s.vert || !s.frag) {
                if (s.vert) vkDestroyShaderModule(device_, s.vert, nullptr);
                if (s.frag) vkDestroyShaderModule(device_, s.frag, nullptr);
                error_ = "vkCreateShaderModule failed";
                out = {};
                return true;
            }
            job->handle = {shaders_.add(std::move(s))};
        }
        out = job->handle;
        return true;
    };
}

void VulkanDevice::destroyShader(ShaderHandle h) {
    VShader* s = shaders_.get(h.id);
    if (!s) return;
    pipelines_.each([&](VPipeline& p) { if (p.desc.shader.id == h.id) for (auto& v : p.variants) (void)takeFinishedPipeline(p, v, true); });
    std::vector<VkShaderModule> ms = {s->vert, s->frag, s->hdrVert, s->hdrFrag};
    for (const auto& v : s->scaled) { ms.push_back(v.second.first); ms.push_back(v.second.second); }
    deferDestroy([this, ms] { for (VkShaderModule m : ms) if (m) vkDestroyShaderModule(device_, m, nullptr); });
    shaders_.remove(h.id);
}

PipelineHandle VulkanDevice::createPipeline(const PipelineDesc& d) {
    if (d.depthAlwaysWrite && (!d.depthOnly || !d.depthTest || !d.depthWrite || d.depthEqualOnly)) {
        error_ = "Vulkan pipeline: invalid or unavailable depth-only overwrite state"; return {};
    }
    if (d.colorAttachmentCount < 1 ||
        d.colorAttachmentCount > kMaxRenderTargetColors) {
        error_ = "Vulkan: color output count must be 1..4";
        return {};
    }
    const VkSampleCountFlags samples = VkSampleCountFlags(d.sampleCount);
    const VkSampleCountFlags limits = d.depthOnly ?
        gpuProps_.limits.framebufferDepthSampleCounts :
        gpuProps_.limits.framebufferColorSampleCounts;
    if ((d.sampleCount != 1 && d.sampleCount != 2 &&
         d.sampleCount != 4 && d.sampleCount != 8 &&
         d.sampleCount != 16) || !(limits & samples)) {
        error_ = "Vulkan: unsupported multisample pipeline count";
        return {};
    }
    if (!shaders_.get(d.shader.id)) { error_ = "pipeline: invalid shader"; return {}; }
    VPipeline p;
    p.desc = d;
    return {pipelines_.add(std::move(p))};
}

void VulkanDevice::destroyPipeline(PipelineHandle h) {
    VPipeline* p = pipelines_.get(h.id);
    if (!p) return;
    for (auto& v : p->variants) (void)takeFinishedPipeline(*p, v, true);
    std::vector<VPipeline::Variant> vs = std::move(p->variants);
    deferDestroy([this, vs] { for (const auto& v : vs) vkDestroyPipeline(device_, v.pipeline, nullptr); });
    pipelines_.remove(h.id);
    if (pipelineId_ == h.id) { pipelineId_ = 0; boundPipeline_ = VK_NULL_HANDLE; }
}

// ---------- render passes ----------
VkRenderPass VulkanDevice::renderPassFor(VkFormat color, VkFormat depth, bool clearColor, bool clearDepth) {
    const uint64_t key = uint64_t(uint32_t(color)) | (uint64_t(uint32_t(depth) & 0x3FFFFFFFu) << 32) | (uint64_t(clearColor) << 62) | (uint64_t(clearDepth) << 63);
    for (const auto& r : renderPasses_) if (r.key == key) return r.pass;
    VkAttachmentDescription att[2]{};
    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, depthRef{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    uint32_t n = 0;
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    if (color != VK_FORMAT_UNDEFINED) {
        auto& a = att[n];
        a.format = color;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = clearColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        colorRef.attachment = n++;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &colorRef;
    }
    if (depth != VK_FORMAT_UNDEFINED) {
        auto& a = att[n];
        a.format = depth;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = clearDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = clearDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        depthRef.attachment = n++;
        sub.pDepthStencilAttachment = &depthRef;
    }
    VkSubpassDependency deps[2]{};
    for (int i = 0; i < 2; ++i) {   // conservative: everything before / after the pass
        deps[i].srcSubpass = i == 0 ? VK_SUBPASS_EXTERNAL : 0;
        deps[i].dstSubpass = i == 0 ? 0 : VK_SUBPASS_EXTERNAL;
        deps[i].srcStageMask = i == 0 ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
        deps[i].dstStageMask = i == 0 ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        deps[i].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        deps[i].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    }
    auto ci = vkStruct<VkRenderPassCreateInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO);
    ci.attachmentCount = n;
    ci.pAttachments = att;
    ci.subpassCount = 1;
    ci.pSubpasses = &sub;
    ci.dependencyCount = 2;
    ci.pDependencies = deps;
    VkRenderPass rp = VK_NULL_HANDLE;
    vkCreateRenderPass(device_, &ci, nullptr, &rp);
    renderPasses_.push_back({key, rp});
    return rp;
}

VkRenderPass VulkanDevice::renderPassForMrt(
        const std::array<VkFormat, kMaxRenderTargetColors>& formats,
        VkFormat depth, int colors, uint32_t clearMask, bool clearDepth,
        int samples, uint32_t resolveMask) {
    if (colors < 0 || colors > kMaxRenderTargetColors ||
        (colors < 2 && samples == 1) ||
        (colors == 0 && depth == VK_FORMAT_UNDEFINED) ||
        (samples != 1 && samples != 2 && samples != 4 &&
         samples != 8 && samples != 16) ||
        (samples == 1 && resolveMask) ||
        (resolveMask & ~((1u << colors) - 1u)))
        return VK_NULL_HANDLE;
    for (int i = 0; i < colors; ++i)
        if (formats[size_t(i)] == VK_FORMAT_UNDEFINED) return VK_NULL_HANDLE;
    for (const auto& rp : mrtRenderPasses_)
        if (rp.formats == formats && rp.depth == depth &&
            rp.colorCount == colors && rp.clearMask == clearMask &&
            rp.clearDepth == clearDepth && rp.samples == samples &&
            rp.resolveMask == resolveMask)
            return rp.pass;

    // Physical attachment order is color[0..N), actual resolves in slot order,
    // then depth. VK_ATTACHMENT_UNUSED marks colors without a resolve.
    VkAttachmentDescription attachments[2 * kMaxRenderTargetColors + 1]{};
    VkAttachmentReference colorRefs[kMaxRenderTargetColors]{};
    VkAttachmentReference resolveRefs[kMaxRenderTargetColors]{};
    for (int i = 0; i < colors; ++i) {
        auto& a = attachments[i];
        a.format = formats[size_t(i)];
        a.samples = VkSampleCountFlagBits(samples);
        a.loadOp = (clearMask & (1u << i)) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = samples > 1 ? VK_IMAGE_LAYOUT_UNDEFINED :
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        a.finalLayout = samples > 1 ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL :
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        colorRefs[i] = {uint32_t(i), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        resolveRefs[i] = {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    int count = colors;
    for (int i = 0; i < colors; ++i) {
        if (!(resolveMask & (1u << i))) continue;
        auto& a = attachments[count];
        a.format = formats[size_t(i)];
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        resolveRefs[i] = {uint32_t(count++), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkAttachmentReference depthRef{uint32_t(count), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    if (depth != VK_FORMAT_UNDEFINED) {
        auto& a = attachments[count++];
        a.format = depth;
        a.samples = VkSampleCountFlagBits(samples);
        a.loadOp = clearDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = clearDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.initialLayout = samples > 1 ? VK_IMAGE_LAYOUT_UNDEFINED :
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        a.finalLayout = samples > 1 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL :
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = uint32_t(colors);
    sub.pColorAttachments = colors ? colorRefs : nullptr;
    sub.pResolveAttachments = samples > 1 && colors ? resolveRefs : nullptr;
    if (depth != VK_FORMAT_UNDEFINED) sub.pDepthStencilAttachment = &depthRef;
    VkSubpassDependency deps[2]{};
    for (int i = 0; i < 2; ++i) {
        deps[i].srcSubpass = i == 0 ? VK_SUBPASS_EXTERNAL : 0;
        deps[i].dstSubpass = i == 0 ? 0 : VK_SUBPASS_EXTERNAL;
        deps[i].srcStageMask = i == 0 ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT :
                                        VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
        deps[i].dstStageMask = i == 0 ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT :
                                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        deps[i].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        deps[i].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    }
    auto ci = vkStruct<VkRenderPassCreateInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO);
    ci.attachmentCount = uint32_t(count);
    ci.pAttachments = attachments;
    ci.subpassCount = 1;
    ci.pSubpasses = &sub;
    ci.dependencyCount = 2;
    ci.pDependencies = deps;
    VkRenderPass result = VK_NULL_HANDLE;
    if (vkCreateRenderPass(device_, &ci, nullptr, &result) != VK_SUCCESS) {
        error_ = "Vulkan: vkCreateRenderPass MRT/MSAA failed";
        return VK_NULL_HANDLE;
    }
    mrtRenderPasses_.push_back({formats, depth, colors, clearMask, clearDepth,
                               samples, resolveMask, result});
    return result;
}

VkFramebuffer VulkanDevice::framebufferFor(VkImageView color, VkImageView depth, VkRenderPass rp, int w, int h, uint32_t colorId, uint32_t depthId) {
    for (const auto& f : framebuffers_)
        if (f.color == colorId && f.depth == depthId && f.pass == rp && f.w == w && f.h == h) return f.fb;
    VkImageView views[2];
    uint32_t n = 0;
    if (color) views[n++] = color;
    if (depth) views[n++] = depth;
    auto ci = vkStruct<VkFramebufferCreateInfo>(VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO);
    ci.renderPass = rp;
    ci.attachmentCount = n;
    ci.pAttachments = views;
    ci.width = uint32_t(w); ci.height = uint32_t(h); ci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    vkCreateFramebuffer(device_, &ci, nullptr, &fb);
    framebuffers_.push_back({colorId, depthId, rp, w, h, fb});
    return fb;
}

void VulkanDevice::beginPass(const PassDesc& d) {
    if (!recording_ || inPass_) return;
    explicitMrtPass_ = false;
    VTexture* color = nullptr;
    VTexture* depth = nullptr;
    uint32_t colorId = 0, depthId = 0;
    if (d.colorTarget.valid() || d.depthTarget.valid()) {
        color = textures_.get(d.colorTarget.id);
        depth = textures_.get(d.depthTarget.id);
        colorId = color ? d.colorTarget.id : 0;
        depthId = depth ? d.depthTarget.id : 0;
        if (color && depth && (color->width != depth->width || color->height != depth->height)) depth = nullptr, depthId = 0;
    } else {
        color = &back_; depth = &backDepth_;
        colorId = 0xFFFFFFF0u; depthId = 0xFFFFFFF1u;
    }
    passSkipped_ = !color && !depth;
    if ((color && color->samples > 1) || (depth && depth->samples > 1)) {
        error_ = "Vulkan: use beginRenderTargets for multisample attachments";
        passSkipped_ = true;
    }
    passSamples_ = 1;
    passResolveMask_ = 0;
    passColors_ = color ? 1 : 0;
    inPass_ = true;
    pipelineId_ = 0;
    boundPipeline_ = VK_NULL_HANDLE;
    descriptorsDirty_ = true;
    if (passSkipped_) return;
    const VTexture& ref = color ? *color : *depth;
    passW_ = ref.width; passH_ = ref.height;
    passColor_ = color ? color->vkFormat : VK_FORMAT_UNDEFINED;
    passFormats_.fill(VK_FORMAT_UNDEFINED);
    passFormats_[0] = passColor_;
    passDepth_ = depth ? depth->vkFormat : VK_FORMAT_UNDEFINED;
    hdrPass_ = color && color->format == PixelFormat::RGBA16F;
    VkRenderPass rp = renderPassFor(passColor_, passDepth_, d.clearColorEnabled, d.clearDepthEnabled);
    VkFramebuffer fb = framebufferFor(color ? color->view : VK_NULL_HANDLE, depth ? depth->view : VK_NULL_HANDLE, rp, passW_, passH_, colorId, depthId);
    VkClearValue clears[2];
    uint32_t n = 0;
    if (color) { std::memcpy(clears[n].color.float32, d.clearColor, sizeof d.clearColor); ++n; }
    if (depth) { clears[n].depthStencil = {d.clearDepth, 0}; ++n; }
    auto bi = vkStruct<VkRenderPassBeginInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO);
    bi.renderPass = rp;
    bi.framebuffer = fb;
    bi.renderArea = {{0, 0}, {uint32_t(passW_), uint32_t(passH_)}};
    bi.clearValueCount = n;
    bi.pClearValues = clears;
    VkCommandBuffer cb = slots_[size_t(slot_)].main;
    vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    setViewport({0, 0, passW_, passH_});
    setScissor({});
}

bool VulkanDevice::beginRenderTargets(const RenderTargetPassDesc& desc) {
    if (!validateRenderTargetPassDesc(desc) || !recording_ || inPass_) {
        error_ = "Vulkan: invalid or nested render-target pass";
        return false;
    }
    auto check = [&](const RenderTargetAttachment& a, bool wantDepth, int& w, int& h) {
        const VTexture* t = textures_.get(a.texture.id);
        if (!t || !t->image || (!t->renderTarget && !t->depth) ||
            a.mipLevel < 0 || a.arrayLayer < 0 ||
            a.mipLevel >= t->levels || a.arrayLayer >= t->layers ||
            (t->samples > 1 && (a.mipLevel != 0 || a.arrayLayer != 0 || !a.clear)) ||
            t->depth != wantDepth ||
            t->dimension == TextureDimension::Texture1D ||
            t->dimension == TextureDimension::Texture3D) return false;
        if (!wantDepth && t->format != PixelFormat::RGBA8 &&
            t->format != PixelFormat::RGBA8_sRGB &&
            t->format != PixelFormat::RGBA16F &&
            t->format != PixelFormat::RGBA32F) return false;
        if(!wantDepth&&t->format==PixelFormat::RGBA32F&&t->samples!=1)return false;
        w = std::max(1, t->width >> a.mipLevel);
        h = std::max(1, t->height >> a.mipLevel);
        return true;
    };
    VTexture* colors[kMaxRenderTargetColors]{};
    VTexture* depth = nullptr;
    int width = 0, height = 0;
    std::array<VkFormat, kMaxRenderTargetColors> activeFormats{};
    activeFormats.fill(VK_FORMAT_UNDEFINED);
    bool allHdr = desc.colorCount > 0;
    uint32_t clearMask = 0, resolveMask = 0;
    int samples = 0;
    std::array<VTexture*, kMaxRenderTargetColors> resolveTargets{};
    for (int i = 0; i < desc.colorCount; ++i) {
        const auto& a = desc.colors[size_t(i)];
        int w = 0, h = 0;
        if (!check(a, false, w, h) ||
            (width && (width != w || height != h))) {
            error_ = "Vulkan: MRT color attachment mip/extent/format invalid";
            return false;
        }
        VTexture* c = textures_.get(a.texture.id);
        if (samples && samples != c->samples) {
            error_ = "Vulkan: MRT color attachments have different sample counts";
            return false;
        }
        samples = c->samples;
        if (a.resolveTexture.valid()) {
            VTexture* r = textures_.get(a.resolveTexture.id);
            const bool validResolve = c->samples > 1 && r && r->image &&
                r->samples == 1 && r->renderTarget && !r->depth &&
                !r->compressed && r->vkFormat == c->vkFormat &&
                r->dimension == TextureDimension::Texture2D &&
                a.resolveArrayLayer == 0 &&
                a.resolveMipLevel >= 0 && a.resolveMipLevel < r->levels &&
                std::max(1, r->width >> a.resolveMipLevel) == w &&
                std::max(1, r->height >> a.resolveMipLevel) == h;
            if (!validResolve) {
                error_ = "Vulkan: MSAA resolve destination format, extent or samples invalid";
                return false;
            }
            for (int prev = 0; prev < i; ++prev)
                if (desc.colors[size_t(prev)].resolveTexture == a.resolveTexture) {
                    error_ = "Vulkan: overlapping MRT resolve destinations";
                    return false;
                }
            resolveTargets[size_t(i)] = r;
            resolveMask |= 1u << i;
        }
        colors[i] = c;
        width = w; height = h;
        activeFormats[size_t(i)] = c->vkFormat;
        allHdr &= c->format == PixelFormat::RGBA16F;
        if (a.clear) clearMask |= 1u << i;
    }
    if (desc.depth.texture.valid()) {
        int w = 0, h = 0;
        if (!check(desc.depth, true, w, h) ||
            (width && (width != w || height != h))) {
            error_ = "Vulkan: MRT depth attachment mismatch";
            return false;
        }
        if (!width) { width = w; height = h; }
        depth = textures_.get(desc.depth.texture.id);
        if (samples && samples != depth->samples) {
            error_ = "Vulkan: depth and color attachment sample counts differ";
            return false;
        }
        samples = depth->samples;
    }
    if (width < 1 || height < 1) return false;
    if (!samples) samples = 1;
    std::array<VkImageView, 2*kMaxRenderTargetColors + 1> imageViews{};
    auto makeView = [&](const VTexture* t, const RenderTargetAttachment& a,
                        VkImageView& out) {
        if (!t) return true;
        auto ci = vkStruct<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        ci.image = t->image;
        ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ci.format = t->vkFormat;
        ci.subresourceRange = {
            VkImageAspectFlags(t->depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
            uint32_t(a.mipLevel), 1, uint32_t(a.arrayLayer), 1};
        return vkCreateImageView(device_, &ci, nullptr, &out) == VK_SUCCESS;
    };
    auto cleanupViews = [&] {
        for (auto& imageView : imageViews)
            if (imageView) vkDestroyImageView(device_, imageView, nullptr);
    };
    for (int i = 0; i < desc.colorCount; ++i)
        if (!makeView(colors[i], desc.colors[size_t(i)], imageViews[i])) {
            cleanupViews();
            error_ = "Vulkan: MRT color image view creation failed";
            return false;
        }
    int nextAttachment = desc.colorCount;
    std::array<VkImageView, kMaxRenderTargetColors> resolveViews{};
    for (int i = 0; i < desc.colorCount; ++i) {
        if (!resolveTargets[size_t(i)]) continue;
        const auto& a = desc.colors[size_t(i)];
        RenderTargetAttachment ra;
        ra.texture = a.resolveTexture;
        ra.mipLevel = a.resolveMipLevel;
        ra.arrayLayer = a.resolveArrayLayer;
        if (!makeView(resolveTargets[size_t(i)], ra, imageViews[size_t(nextAttachment)])) {
            cleanupViews();
            error_ = "Vulkan: MRT resolve image view creation failed";
            return false;
        }
        resolveViews[size_t(i)] = imageViews[size_t(nextAttachment++)];
    }
    const int depthSlot = nextAttachment;
    if (depth && !makeView(depth, desc.depth, imageViews[size_t(depthSlot)])) {
        cleanupViews();
        error_ = "Vulkan: MRT depth image view creation failed";
        return false;
    }

    const VkFormat df = depth ? depth->vkFormat : VK_FORMAT_UNDEFINED;
    const bool clearDepth = depth && desc.depth.clear;
    const VkRenderPass rp = samples > 1 || desc.colorCount > 1 ?
        renderPassForMrt(activeFormats, df, desc.colorCount, clearMask,
                         clearDepth, samples, resolveMask) :
        renderPassFor(activeFormats[0], df, (clearMask & 1u) != 0, clearDepth);
    if (!rp) { cleanupViews(); return false; }
    auto fi = vkStruct<VkFramebufferCreateInfo>(VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO);
    fi.renderPass = rp;
    fi.attachmentCount = uint32_t(nextAttachment + (depth ? 1 : 0));
    fi.pAttachments = imageViews.data();
    fi.width = uint32_t(width);
    fi.height = uint32_t(height);
    fi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(device_, &fi, nullptr, &fb) != VK_SUCCESS) {
        cleanupViews();
        error_ = "Vulkan: MRT framebuffer creation failed";
        return false;
    }
    VkClearValue values[2*kMaxRenderTargetColors + 1]{};
    for (int i = 0; i < desc.colorCount; ++i)
        for (int channel = 0; channel < 4; ++channel)
            values[i].color.float32[channel] = desc.colors[size_t(i)].clearColor[channel];
    if (depth) values[depthSlot].depthStencil = {desc.clearDepth, 0};

    auto start = vkStruct<VkRenderPassBeginInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO);
    start.renderPass = rp;
    start.framebuffer = fb;
    start.renderArea = {{0,0}, {uint32_t(width), uint32_t(height)}};
    start.clearValueCount = fi.attachmentCount;
    start.pClearValues = values;
    vkCmdBeginRenderPass(slots_[size_t(slot_)].main, &start, VK_SUBPASS_CONTENTS_INLINE);
    scopedPassFb_ = fb;
    scopedPassColors_.fill(VK_NULL_HANDLE);
    for (int i = 0; i < desc.colorCount; ++i)
        scopedPassColors_[size_t(i)] = imageViews[i];
    scopedPassDepth_ = depth ? imageViews[size_t(depthSlot)] : VK_NULL_HANDLE;
    scopedPassResolves_ = resolveViews;
    passColors_ = desc.colorCount;
    passSamples_ = samples;
    passResolveMask_ = resolveMask;
    explicitMrtPass_ = true;
    inPass_ = true;
    passSkipped_ = false;
    pipelineId_ = 0;
    boundPipeline_ = VK_NULL_HANDLE;
    descriptorsDirty_ = true;
    passW_ = width;
    passH_ = height;
    passColor_ = activeFormats[0];
    passFormats_ = activeFormats;
    passDepth_ = df;
    // Legacy auto-HDR shader specialization is only valid for all-HDR MRT.
    // Heterogeneous MRT uses an explicitly typed PipelineDesc instead.
    hdrPass_ = allHdr;
    setViewport({0,0,width,height});
    setScissor({});
    return true;
}

void VulkanDevice::endPass() {
    if (!inPass_) return;
    if (!passSkipped_) {
        vkCmdEndRenderPass(slots_[size_t(slot_)].main);
        if (gpuTiming_) {
            char label[64];
            // Ordinal within the frame (p0, p1, ...): two passes of one size are reported separately.
            std::snprintf(label, sizeof label, "p%d:%dx%d%s%s%s", timingPassIndex_++, passW_, passH_, passColors_ > 1 ? "-mrt" : "",
                          passDepth_ != VK_FORMAT_UNDEFINED ? "-d" : "", hdrPass_ ? "-hdr" : "");
            timestamp(label, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        }
    }
    if (scopedPassFb_) {
        // A framebuffer must outlive command execution; destroy its views
        // only after destroying the framebuffer, on frame completion.
        const VkFramebuffer fb = scopedPassFb_;
        const auto colorViews = scopedPassColors_;
        const auto resolveViews = scopedPassResolves_;
        const VkImageView depthView = scopedPassDepth_;
        deferDestroy([this, fb, colorViews, resolveViews, depthView] {
            vkDestroyFramebuffer(device_, fb, nullptr);
            for (VkImageView view : colorViews)
                if (view) vkDestroyImageView(device_, view, nullptr);
            for (VkImageView view : resolveViews)
                if (view) vkDestroyImageView(device_, view, nullptr);
            if (depthView) vkDestroyImageView(device_, depthView, nullptr);
        });
        scopedPassFb_ = VK_NULL_HANDLE;
        scopedPassColors_.fill(VK_NULL_HANDLE);
        scopedPassResolves_.fill(VK_NULL_HANDLE);
        scopedPassDepth_ = VK_NULL_HANDLE;
    }
    inPass_ = false;
    passSkipped_ = false;
    hdrPass_ = false;
    passColors_ = 1;
    passSamples_ = 1;
    passResolveMask_ = 0;
    explicitMrtPass_ = false;
    pipelineId_ = 0;
    boundPipeline_ = VK_NULL_HANDLE;
}

// Pixel rects are top-left based; the pass is stored bottom-up (GL), so y counts from the last row.
void VulkanDevice::setViewport(const Rect& r) {
    if (!inPass_ || passSkipped_) return;
    VkViewport v{float(r.x), float(passH_ - (r.y + r.h)), float(r.w), float(r.h), 0.0f, 1.0f};
    vkCmdSetViewport(slots_[size_t(slot_)].main, 0, 1, &v);
}

void VulkanDevice::setScissor(const Rect& r) {
    if (!inPass_ || passSkipped_) return;
    VkRect2D s{{0, 0}, {uint32_t(passW_), uint32_t(passH_)}};
    if (r.w > 0 && r.h > 0) {
        int x0 = std::clamp(r.x, 0, passW_), x1 = std::clamp(r.x + r.w, 0, passW_);
        int y0 = std::clamp(passH_ - (r.y + r.h), 0, passH_), y1 = std::clamp(passH_ - r.y, 0, passH_);
        s = {{x0, y0}, {uint32_t(std::max(0, x1 - x0)), uint32_t(std::max(0, y1 - y0))}};
    }
    vkCmdSetScissor(slots_[size_t(slot_)].main, 0, 1, &s);
}

// ---------- pipelines ----------
namespace {
VkFormat attrFormat(VertexFormat f, bool uscaled) {
    switch (f) {
        case VertexFormat::Float2: return VK_FORMAT_R32G32_SFLOAT;
        case VertexFormat::Float3: return VK_FORMAT_R32G32B32_SFLOAT;
        case VertexFormat::Float4: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case VertexFormat::UByte4N: return VK_FORMAT_R8G8B8A8_UNORM;
        case VertexFormat::UByte4: return uscaled ? VK_FORMAT_R8G8B8A8_USCALED : VK_FORMAT_R8G8B8A8_UNORM;
    }
    return VK_FORMAT_R32G32B32_SFLOAT;
}

void blendState(BlendMode m, VkPipelineColorBlendAttachmentState& a) {
    a.blendEnable = m != BlendMode::Opaque;
    a.colorBlendOp = a.alphaBlendOp = VK_BLEND_OP_ADD;
    switch (m) {
        case BlendMode::Opaque: break;
        case BlendMode::Alpha:
            a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; break;
        case BlendMode::Additive:
            a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; break;
        case BlendMode::AdditiveUnweighted:
            a.srcColorBlendFactor = VK_BLEND_FACTOR_ONE; a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; break;
        case BlendMode::Premultiplied:
            a.srcColorBlendFactor = VK_BLEND_FACTOR_ONE; a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; break;
        case BlendMode::Multiply:
            a.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR; a.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO; a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; break;
        case BlendMode::Subtract:
            a.colorBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
            a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO; a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; break;
        case BlendMode::Screen:
            a.srcColorBlendFactor = VK_BLEND_FACTOR_ONE; a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; break;
    }
}
} // namespace

// Everything vkCreateGraphicsPipelines reads, kept in one place so that a worker thread can still read it after pipelineFor returned.
struct PipelineBuild {
    VkPipelineShaderStageCreateInfo stages[2]{};
    VkVertexInputBindingDescription bind{};
    VkVertexInputAttributeDescription attrs[8]{};
    VkPipelineVertexInputStateCreateInfo vi{};
    VkPipelineInputAssemblyStateCreateInfo ia{};
    VkPipelineViewportStateCreateInfo vp{};
    VkPipelineRasterizationStateCreateInfo rs{};
    VkPipelineMultisampleStateCreateInfo ms{};
    VkPipelineDepthStencilStateCreateInfo ds{};
    VkPipelineColorBlendAttachmentState ba[kMaxRenderTargetColors]{};
    VkPipelineColorBlendStateCreateInfo cbs{};
    VkDynamicState dyn[2]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{};
    VkGraphicsPipelineCreateInfo ci{};
    // The UByte4 variant of the shader, when no pipeline needed it before: compiled by the worker as well.
    std::string vs, fs;
    bool linear = false, compiles = false;
    uint64_t scaledKey = 0;
    std::pair<VkShaderModule, VkShaderModule> modules{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::future<VkPipeline> result;
};

bool VulkanDevice::takeFinishedPipeline(VPipeline& p, VPipeline::Variant& v, bool wait) {
    if (!v.pending) return true;
    if (!wait && v.pending->result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    v.pipeline = v.pending->result.get();
    const auto modules = v.pending->modules;
    if (modules.first || modules.second) {
        VShader* s = shaders_.get(p.desc.shader.id);
        const uint64_t key = v.pending->scaledKey;
        if (s && std::none_of(s->scaled.begin(), s->scaled.end(), [&](const auto& e) { return e.first == key; })) s->scaled.push_back({key, modules});
        else for (VkShaderModule m : {modules.first, modules.second}) if (m) vkDestroyShaderModule(device_, m, nullptr);
    }
    if (!v.pipeline) {
        error_ = "vkCreateGraphicsPipelines failed";
        std::fprintf(stderr, "[gfx] Vulkan pipeline %s failed\n", p.desc.label ? p.desc.label : "");
    }
    v.pending.reset();
    return true;
}

VkPipeline VulkanDevice::pipelineFor(
        VPipeline& p, const std::array<VkFormat, kMaxRenderTargetColors>& formats,
        VkFormat depth, bool hdr, int colorCount, int samples, uint32_t resolveMask) {
    const VkFormat color = formats[0];
    const uint64_t key = uint64_t(uint32_t(color)) |
        (uint64_t(uint32_t(depth) & 0x3FFFFFFFu) << 32) | (uint64_t(hdr) << 62);
    for (auto& v : p.variants)
        if (v.key == key && v.colorCount == colorCount && v.formats == formats &&
            v.samples == samples && v.resolveMask == resolveMask) {
            (void)takeFinishedPipeline(p, v, false);
            return v.pipeline;   // null while a worker compiles it
        }
    const PipelineDesc& d = p.desc;
    VShader* s = shaders_.get(d.shader.id);
    if (!s) return VK_NULL_HANDLE;
    // A variant built here inside a frame is a hitch (glslang for the HDR / UByte4 program, the driver
    // compile on a pipeline cache miss): counted for frame-stall attribution; warmPipelineColorStatus
    // builds them at load instead.
    struct Count { PipelineBuildStats& s; std::chrono::steady_clock::time_point t0;
                   ~Count() { ++s.pipelines; s.pipelineMs += msSince(t0); } } count{buildStats_, std::chrono::steady_clock::now()};
    VkShaderModule vert = s->vert, frag = s->frag;
    const auto build = std::make_shared<PipelineBuild>();
    if (hdr) {   // RGBA16F pass, LDR pipeline: the same GLSL with AIVERSE_HDR=1 (as the GL backend)
        if (!s->hdrVert && !s->hdrFailed) {
            SpirvProgram prog;
            if (compileProgram(s->vs, s->fs, true, prog)) { s->hdrVert = createModule(prog.vertex); s->hdrFrag = createModule(prog.fragment); }
            else { std::fprintf(stderr, "[gfx] HDR shader: %s\n", prog.error.c_str()); }
            s->hdrFailed = !s->hdrVert || !s->hdrFrag;
        }
        if (s->hdrFailed) return VK_NULL_HANDLE;
        vert = s->hdrVert; frag = s->hdrFrag;
    }
    if (!uscaled_) {   // UByte4 inputs read as UNORM here: rescaled shader variant
        uint32_t mask = 0;
        for (int i = 0; i < std::min(d.attrCount, 8); ++i)
            if (d.attrs[i].format == VertexFormat::UByte4 && d.attrs[i].location < 32)
                mask |= 1u << d.attrs[i].location;
        if (mask) {
            const uint64_t vkey = (uint64_t(mask) << 1) | (hdr ? 1u : 0u);
            auto it = std::find_if(s->scaled.begin(), s->scaled.end(), [&](const auto& e) { return e.first == vkey; });
            if (it == s->scaled.end() && d.buildInBackground) {
                build->vs = scaleUByte4Inputs(s->vs, mask);
                build->fs = s->fs;
                build->linear = hdr || s->linear;
                build->scaledKey = vkey;
                build->compiles = true;
            } else if (it == s->scaled.end()) {
                SpirvProgram prog;
                std::pair<VkShaderModule, VkShaderModule> modules{VK_NULL_HANDLE, VK_NULL_HANDLE};
                if (compileProgram(scaleUByte4Inputs(s->vs, mask), s->fs, hdr ? true : s->linear, prog)) {
                    modules.first = createModule(prog.vertex);
                    modules.second = createModule(prog.fragment);
                } else std::fprintf(stderr, "[gfx] UByte4 rescaled shader: %s\n", prog.error.c_str());
                s->scaled.push_back({vkey, modules});
                it = s->scaled.end() - 1;
            }
            if (!build->compiles) {
                if (!it->second.first || !it->second.second) return VK_NULL_HANDLE;
                vert = it->second.first; frag = it->second.second;
            }
        }
    }
    auto& stages = build->stages;
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vert; stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = frag; stages[1].pName = "main";

    auto& bind = build->bind = {0, d.stride, d.vertexPerInstance?VK_VERTEX_INPUT_RATE_INSTANCE:VK_VERTEX_INPUT_RATE_VERTEX};
    auto& attrs = build->attrs;
    const int ac = std::min(d.attrCount, 8);
    for (int i = 0; i < ac; ++i) attrs[i] = {d.attrs[i].location, 0, attrFormat(d.attrs[i].format, uscaled_), d.attrs[i].offset};
    auto& vi = build->vi = vkStruct<VkPipelineVertexInputStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);
    vi.vertexBindingDescriptionCount = ac > 0 ? 1 : 0;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = uint32_t(ac);
    vi.pVertexAttributeDescriptions = attrs;
    auto& ia = build->ia = vkStruct<VkPipelineInputAssemblyStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO);
    ia.topology = d.primitive == Primitive::Lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    auto& vp = build->vp = vkStruct<VkPipelineViewportStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO);
    vp.viewportCount = vp.scissorCount = 1;
    auto& rs = build->rs = vkStruct<VkPipelineRasterizationStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO);
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = d.cull == CullMode::None ? VK_CULL_MODE_NONE : d.cull == CullMode::Back ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_FRONT_BIT;
    // Viewports are not flipped (GL orientation), so GL's counter-clockwise front faces read clockwise here.
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = d.depthBiasConstant != 0 || d.depthBiasSlope != 0;
    rs.depthBiasConstantFactor = d.depthBiasConstant;
    rs.depthBiasSlopeFactor = d.depthBiasSlope;
    rs.lineWidth = 1.0f;
    auto& ms = build->ms = vkStruct<VkPipelineMultisampleStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO);
    ms.rasterizationSamples = VkSampleCountFlagBits(samples);
    auto& ds = build->ds = vkStruct<VkPipelineDepthStencilStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO);
    ds.depthTestEnable = d.depthTest && depth != VK_FORMAT_UNDEFINED;
    ds.depthWriteEnable = d.depthWrite && depth != VK_FORMAT_UNDEFINED;
    ds.depthCompareOp = d.depthAlwaysWrite ? VK_COMPARE_OP_ALWAYS :
        (d.depthEqualOnly ? VK_COMPARE_OP_EQUAL : VK_COMPARE_OP_LESS_OR_EQUAL);
    auto& ba = build->ba;
    for (int i = 0; i < colorCount; ++i) {
        blendState(d.blend, ba[i]);
        ba[i].colorWriteMask = d.colorWrite ?
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT : 0;
    }
    auto& cbs = build->cbs = vkStruct<VkPipelineColorBlendStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
    cbs.attachmentCount = uint32_t(colorCount);
    cbs.pAttachments = ba;
    auto& dy = build->dy = vkStruct<VkPipelineDynamicStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO);
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = build->dyn;
    auto& ci = build->ci = vkStruct<VkGraphicsPipelineCreateInfo>(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO);
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = &dy;
    ci.layout = pipelineLayout_;
    ci.renderPass = samples > 1 || colorCount > 1 ?
        renderPassForMrt(formats, depth, colorCount, (1u << colorCount) - 1u,
                         true, samples, resolveMask) :
        renderPassFor(color, depth, true, true);   // any compatible load-op variant
    if (d.buildInBackground) {
        static std::counting_semaphore<64> slots(std::clamp<int>(int(std::thread::hardware_concurrency()) / 2, 2, 8));
        PipelineBuild* job = build.get();   // the variant keeps it alive until the result was taken
        try {
            ++*building_;
            job->result = std::async(std::launch::async, [job, device = device_, cache = pipelineCache_, building = building_]() -> VkPipeline {
                struct Done { std::atomic<uint32_t>& count; ~Done() { --count; } } done{*building};
                slots.acquire();
                struct Release { ~Release() { slots.release(); } } release;
                if (job->compiles) {
                    SpirvProgram prog;
                    if (!compileProgram(job->vs, job->fs, job->linear, prog)) { std::fprintf(stderr, "[gfx] UByte4 rescaled shader: %s\n", prog.error.c_str()); return VK_NULL_HANDLE; }
                    const auto module = [&](const std::vector<uint32_t>& code) {
                        auto info = vkStruct<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
                        info.codeSize = code.size() * 4;
                        info.pCode = code.data();
                        VkShaderModule m = VK_NULL_HANDLE;
                        return vkCreateShaderModule(device, &info, nullptr, &m) == VK_SUCCESS ? m : VkShaderModule(VK_NULL_HANDLE);
                    };
                    job->modules = {module(prog.vertex), module(prog.fragment)};
                    if (!job->modules.first || !job->modules.second) return VK_NULL_HANDLE;
                    job->stages[0].module = job->modules.first;
                    job->stages[1].module = job->modules.second;
                }
                VkPipeline made = VK_NULL_HANDLE;
                return vkCreateGraphicsPipelines(device, cache, 1, &job->ci, nullptr, &made) == VK_SUCCESS ? made : VkPipeline(VK_NULL_HANDLE);
            });
            p.variants.push_back({key, VK_NULL_HANDLE, colorCount, formats, samples, resolveMask, build});
            return VK_NULL_HANDLE;
        } catch (const std::system_error&) {   // no thread to be had
            --*building_;
            if (job->compiles) return VK_NULL_HANDLE;
        }
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &ci, nullptr, &pipe) != VK_SUCCESS) {
        error_ = "vkCreateGraphicsPipelines failed";
        std::fprintf(stderr, "[gfx] Vulkan pipeline %s failed\n", d.label ? d.label : "");
        pipe = VK_NULL_HANDLE;
    }
    p.variants.push_back({key, pipe, colorCount, formats, samples, resolveMask, nullptr});
    return pipe;
}

Device::PipelineColorWarmStatus VulkanDevice::warmPipelineColorStatus(PipelineHandle h, PixelFormat format) {
    VPipeline* p = pipelines_.get(h.id);
    if (!p) { error_ = "warm: invalid pipeline"; return PipelineColorWarmStatus::Failed; }
    if (format != PixelFormat::RGBA16F) return PipelineColorWarmStatus::Ready;
    if (!shaders_.get(p->desc.shader.id)) return PipelineColorWarmStatus::Ready;   // async shader not published yet: nothing to build
    const PipelineDesc d = p->desc;
    const VkFormat rgba16f = vkFormat(PixelFormat::RGBA16F);
    bool failed = false;
    int matched = 0;
    // Copy: pipelineFor may create render passes (not pass configs), the list stays stable, but keep it local.
    const auto configs = passConfigs_;
    for (const auto& cfg : configs) {
        if (cfg.samples != d.sampleCount) continue;
        if (d.depthOnly) { if (cfg.colors != 0) continue; }
        else if (d.colorAttachmentCount > 1) {
            if (cfg.colors != d.colorAttachmentCount) continue;
            bool same = true;
            for (int i = 0; i < cfg.colors; ++i)
                same = same && vkFormat(i == 0 ? d.colorFormat : d.additionalColorFormats[i - 1]) == cfg.formats[size_t(i)];
            if (!same) continue;
        } else {
            // Single colour target: only the HDR scene passes (RGBA16F, or LDR pipelines in an HDR pass).
            if (cfg.colors != 1 || (!cfg.hdr && cfg.formats[0] != rgba16f)) continue;
            if (!cfg.hdr && vkFormat(d.colorFormat) != cfg.formats[0]) continue;
        }
        const bool hdr = cfg.hdr && !d.depthOnly && d.colorFormat != PixelFormat::RGBA16F;
        ++matched;
        p = pipelines_.get(h.id);
        if (!p) return PipelineColorWarmStatus::Failed;
        const size_t before = p->variants.size();
        const VkPipeline v = pipelineFor(*p, cfg.formats, cfg.depth, hdr, cfg.colors, cfg.samples, cfg.resolveMask);
        if (!v) failed = true;
        else if (p->variants.size() != before) ++buildStats_.warmedVariants;
    }
    (void)matched;   // no pass drawn yet that this pipeline fits: nothing to warm (built at its first draw)
    // A variant that cannot be built here fails the same way at its draw (and is reported there);
    // warm-up never turns a speculative configuration into a hard failure of the caller.
    if (failed) std::fprintf(stderr, "[gfx] Vulkan warm-up: a variant of pipeline %s was not built (%s)\n",
                             d.label ? d.label : "", error_.c_str());
    return PipelineColorWarmStatus::Ready;
}

void VulkanDevice::setPipeline(PipelineHandle h) {
    if (!inPass_ || passSkipped_) return;
    VPipeline* p = pipelines_.get(h.id);
    pipelineId_ = 0;
    boundPipeline_ = VK_NULL_HANDLE;
    if (!p) return;
    const bool hdr = hdrPass_ && !p->desc.depthOnly &&
                     p->desc.colorFormat != PixelFormat::RGBA16F;
    if (p->desc.sampleCount != passSamples_) {
        error_ = "Vulkan: pipeline raster sample count differs from render pass";
        return;
    }
    if (explicitMrtPass_) {
        const int expected = p->desc.depthOnly ? 0 : p->desc.colorAttachmentCount;
        if (expected != passColors_ || expected < 0 ||
            expected > kMaxRenderTargetColors) {
            error_ = "Vulkan: pipeline color output count differs from MRT pass";
            return;
        }
        for (int i = 0; i < expected; ++i) {
            const PixelFormat fmt = i == 0 ?
                p->desc.colorFormat : p->desc.additionalColorFormats[i - 1];
            if (!hdr && vkFormat(fmt) != passFormats_[size_t(i)]) {
                error_ = "Vulkan: pipeline format differs from MRT color slot";
                return;
            }
        }
    }
    // Legacy beginPass remains permissive: existing color/depth-only and sRGB
    // callers select pipeline variants by the real attachment configuration.
    const int actualColors = passColors_;
    {   // pass configurations for warmPipelineColorStatus (few distinct ones per renderer)
        const PassConfig cfg{passFormats_, passDepth_, hdrPass_, actualColors, passSamples_, passResolveMask_};
        if (passConfigs_.size() < 48 && std::find(passConfigs_.begin(), passConfigs_.end(), cfg) == passConfigs_.end())
            passConfigs_.push_back(cfg);
    }
    VkPipeline vp = pipelineFor(*p, passFormats_, passDepth_, hdr, actualColors,
                                passSamples_, passResolveMask_);
    if (!vp) {   // failed, or still being compiled: skip the draws instead of using the pipeline before it
        pipelineId_ = 0;
        boundPipeline_ = VK_NULL_HANDLE;
        return;
    }
    pipelineId_ = h.id;
    boundPipeline_ = vp;
    vkCmdBindPipeline(slots_[size_t(slot_)].main, VK_PIPELINE_BIND_POINT_GRAPHICS, vp);
    // Every graphics pipeline shares pipelineLayout_, so the current set stays valid across a pipeline
    // change (prepareDraw rebinds it with fresh dynamic offsets). Only the dummies written for unbound
    // slots depend on the shader (depth dummy for its shadow samplers): rewrite when that mask differs.
    // A05s Vulkan: a new set + 8 UBO + 32 image descriptors on every pipeline change before.
    const VShader* sh = shaders_.get(p->desc.shader.id);
    if (!currentSet_ || (sh ? sh->shadowSlots : 0u) != currentSetShadowSlots_) descriptorsDirty_ = true;
}

bool VulkanDevice::setPipelineChecked(PipelineHandle h) {
    if(!inPass_||passSkipped_||!pipelines_.get(h.id))return false;
    setPipeline(h);
    return healthy_&&pipelineId_==h.id&&boundPipeline_!=VK_NULL_HANDLE;
}

void VulkanDevice::setVertexBuffer(BufferHandle b, size_t offset) { vbId_ = b.id; vbOffset_ = offset; }
void VulkanDevice::setIndexBuffer(BufferHandle b, size_t offset) { ibId_ = b.id; ibOffset_ = offset; }

void VulkanDevice::setTexture(int slot, TextureHandle t) {
    if (slot < 0 || slot >= textureSlots_) return;
    if (const VTexture* resource = textures_.get(t.id))
        if (resource->samples > 1) {
            error_ = "Vulkan: MSAA attachments cannot be sampled directly; use a resolve target";
            t = {};
        }
    const size_t i = size_t(slot);
    if (textures_bound_[i] != t.id || views_bound_[i] || samplers_bound_[i]) {
        textures_bound_[i] = t.id;
        views_bound_[i] = 0;
        samplers_bound_[i] = 0;
        descriptorsDirty_ = true;
    }
}
bool VulkanDevice::bindTextureView(int slot, TextureViewHandle view, SamplerHandle sampler) {
    if (slot < 0 || slot >= textureSlots_) return false;
    const VTextureView* v = views_.get(view.id);
    if (!v || !textures_.get(v->parentId)) return false;
    if (sampler.valid() && !customSamplers_.get(sampler.id)) return false;
    const size_t i = size_t(slot);
    textures_bound_[i] = v->parentId;
    views_bound_[i] = view.id;
    samplers_bound_[i] = sampler.id;
    descriptorsDirty_ = true;
    return true;
}

void VulkanDevice::setUniforms(int slot, const void* data, size_t size) {
    if (slot < 0 || slot >= kUniformSlots || size == 0 || !recording_) return;
    size = std::min(size, kUniformRange);
    FrameSlot& s = slots_[size_t(slot_)];
    const size_t align = std::max<size_t>(16, size_t(gpuProps_.limits.minUniformBufferOffsetAlignment));
    size_t off = (s.uniformOffset + align - 1) / align * align;
    if (off + kUniformRange > s.uniformSize) {   // grow the ring for the rest of this frame; the old one dies with it
        VkBuffer old = s.uniforms;
        Allocation oldAlloc = s.uniformAlloc;
        deferDestroy([this, old, oldAlloc]() mutable { vkDestroyBuffer(device_, old, nullptr); memory_.release(oldAlloc); });
        s.uniformSize *= 2;
        createBufferObject(s.uniformSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, s.uniforms, s.uniformAlloc);
        uniformOffsets_.fill(0);   // earlier slots pointed into the old buffer: their data is not carried over
        off = 0;
        descriptorsDirty_ = true;
    }
    std::memcpy(static_cast<uint8_t*>(s.uniformAlloc.mapped) + off, data, size);
    s.uniformOffset = off + size;
    uniformOffsets_[size_t(slot)] = uint32_t(off);
}

bool VulkanDevice::prepareDraw() {
    if (!inPass_ || passSkipped_ || !boundPipeline_) return false;
    FrameSlot& s = slots_[size_t(slot_)];
    VkCommandBuffer cb = s.main;
    if (descriptorsDirty_) {
        if (s.descriptorPool >= s.descriptorPools.size()) {
            const uint32_t sets = 1024;
            VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, sets * kUniformSlots},
                                             {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sets * uint32_t(textureSlots_)}};
            auto pi = vkStruct<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
            pi.maxSets = sets;
            pi.poolSizeCount = 2;
            pi.pPoolSizes = sizes;
            VkDescriptorPool pool = VK_NULL_HANDLE;
            if (vkCreateDescriptorPool(device_, &pi, nullptr, &pool) != VK_SUCCESS) return false;
            s.descriptorPools.push_back(pool);
        }
        auto ai = vkStruct<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ai.descriptorPool = s.descriptorPools[s.descriptorPool];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &setLayout_;
        if (vkAllocateDescriptorSets(device_, &ai, &currentSet_) != VK_SUCCESS) {
            ++s.descriptorPool;   // pool full: next one
            return prepareDraw();
        }
        VkDescriptorBufferInfo bufs[kUniformSlots];
        VkDescriptorImageInfo imgs[kMaxTextureSlots];
        VkWriteDescriptorSet w[2]{};
        for (int i = 0; i < kUniformSlots; ++i) bufs[i] = {s.uniforms, 0, kUniformRange};
        uint32_t shadow = 0;
        if (const VPipeline* p = pipelines_.get(pipelineId_)) if (const VShader* sh = shaders_.get(p->desc.shader.id)) shadow = sh->shadowSlots;
        currentSetShadowSlots_ = shadow;
        for (int i = 0; i < textureSlots_; ++i) {
            const VTexture* t = textures_.get(textures_bound_[size_t(i)]);
            const VTexture& use = t ? *t : (shadow >> i) & 1u ? dummyDepth_ : dummy_;
            const VTextureView* view = views_.get(views_bound_[size_t(i)]);
            const VSampler* sampler = customSamplers_.get(samplers_bound_[size_t(i)]);
            imgs[i] = {sampler ? sampler->native : use.sampler,
                       view ? view->native : use.view,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        w[0].sType = w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = w[1].dstSet = currentSet_;
        w[0].dstBinding = 0;
        w[0].descriptorCount = kUniformSlots;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        w[0].pBufferInfo = bufs;
        w[1].dstBinding = kTextureBinding0;
        w[1].descriptorCount = uint32_t(textureSlots_);
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[1].pImageInfo = imgs;
        vkUpdateDescriptorSets(device_, 2, w, 0, nullptr);
        descriptorsDirty_ = false;
    }
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &currentSet_, kUniformSlots, uniformOffsets_.data());
    return true;
}

void VulkanDevice::draw(uint32_t vertexCount, uint32_t firstVertex) {
    if (!prepareDraw() || vertexCount == 0) return;
    VkCommandBuffer cb = slots_[size_t(slot_)].main;
    const VPipeline* p = pipelines_.get(pipelineId_);
    if (p->desc.attrCount > 0) {
        VkBuffer vb = resolveBuffer(vbId_, serial_);
        if (!vb) return;
        const VkDeviceSize off = vbOffset_;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb, &off);
    }
    vkCmdDraw(cb, vertexCount, 1, firstVertex, 0);
}

void VulkanDevice::drawIndexed(uint32_t indexCount, uint32_t firstIndex, int32_t baseVertex, uint32_t instances) {
    if (!prepareDraw() || indexCount == 0 || instances == 0) return;
    VkCommandBuffer cb = slots_[size_t(slot_)].main;
    const VPipeline* p = pipelines_.get(pipelineId_);
    VkBuffer ib = resolveBuffer(ibId_, serial_);
    if (!ib) return;
    if (p->desc.attrCount > 0) {
        VkBuffer vb = resolveBuffer(vbId_, serial_);
        if (!vb) return;
        // base vertex as a buffer offset (as the GL backend): gl_VertexIndex stays the plain index
        const VkDeviceSize off = VkDeviceSize(int64_t(vbOffset_) + int64_t(baseVertex) * int64_t(p->desc.stride));
        vkCmdBindVertexBuffers(cb, 0, 1, &vb, &off);
    }
    const bool u32 = p->desc.indexType == IndexType::UInt32;
    vkCmdBindIndexBuffer(cb, ib, ibOffset_, u32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(cb, indexCount, instances, firstIndex, 0, 0);
}

// Pooled rigid indexed models use the Vulkan-standard vertexOffset rule:
 // the physical VB binding stays at its page base, while the GPU adds
 // baseVertex to each fetched index. The shader-visible gl_VertexIndex is
 // therefore identical to a matching VkDrawIndexedIndirectCommand. The old
 // drawIndexed() remains untouched for other RHI clients (including morph).
void VulkanDevice::drawIndexedCanonical(uint32_t indexCount, uint32_t firstIndex,
                                        int32_t baseVertex, uint32_t instances) {
    if (!prepareDraw() || !indexCount || !instances) return;
    VkCommandBuffer cb = slots_[size_t(slot_)].main;
    const VPipeline* p = pipelines_.get(pipelineId_);
    if (!p) return;
    VkBuffer ib = resolveBuffer(ibId_, serial_);
    if (!ib) return;
    if (p->desc.attrCount > 0) {
        VkBuffer vb = resolveBuffer(vbId_, serial_);
        if (!vb) return;
        const VkDeviceSize offset = vbOffset_;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb, &offset);
    }
    const bool u32 = p->desc.indexType == IndexType::UInt32;
    vkCmdBindIndexBuffer(cb, ib, ibOffset_, u32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(cb, indexCount, instances, firstIndex, baseVertex, 0);
}

bool VulkanDevice::drawIndexedChecked(uint32_t count,uint32_t firstIndex,int32_t baseVertex,
                                      uint32_t instances,bool canonical) {
    if(!healthy_||!count||!instances||!prepareDraw())return false;
    const auto* p=pipelines_.get(pipelineId_);
    const auto* index=buffers_.get(ibId_);
    if(!p||!index||p->desc.indexType==IndexType::None)return false;
    const size_t stride=p->desc.indexType==IndexType::UInt32?4u:2u;
    if(ibOffset_>index->size||(uint64_t(firstIndex)+count)*stride>index->size-ibOffset_)return false;
    const VkBuffer ib=resolveBuffer(ibId_,serial_);
    if(!ib)return false;
    VkCommandBuffer cb=slots_[size_t(slot_)].main;
    if(p->desc.attrCount>0){
        const auto* vertex=buffers_.get(vbId_);
        const VkBuffer vb=resolveBuffer(vbId_,serial_);
        const int64_t offset=int64_t(vbOffset_)+(canonical?0:int64_t(baseVertex)*p->desc.stride);
        if(!vertex||!vb||offset<0||uint64_t(offset)>=vertex->size)return false;
        const VkDeviceSize physical=VkDeviceSize(offset);
        vkCmdBindVertexBuffers(cb,0,1,&vb,&physical);
    }
    vkCmdBindIndexBuffer(cb,ib,ibOffset_,p->desc.indexType==IndexType::UInt32?VK_INDEX_TYPE_UINT32:VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(cb,count,instances,firstIndex,canonical?baseVertex:0,0);
    return healthy_;
}

bool VulkanDevice::drawIndexedIndirect(BufferHandle commands, size_t offset,
                                         uint32_t drawCount, uint32_t stride) {
    if (!multiDrawIndirect_ || !drawCount || stride < sizeof(DrawIndexedIndirectCommand) ||
        (stride & 3u) || (offset & 3u)) return false;
    VBuffer* cmd = buffers_.get(commands.id);
    if (!cmd || cmd->type != BufferType::Indirect ||
        offset > cmd->size || size_t(drawCount - 1) * stride + sizeof(DrawIndexedIndirectCommand) > cmd->size - offset)
        return false;
    return encodeIndexedIndirect(commands, offset, drawCount, stride);
}

bool VulkanDevice::encodeIndexedIndirect(BufferHandle commands, size_t offset,
                                         uint32_t drawCount, uint32_t stride) {
    if (!prepareDraw()) return false;
    const VPipeline* p = pipelines_.get(pipelineId_);
    VkCommandBuffer cb = slots_[size_t(slot_)].main;
    VkBuffer ib = resolveBuffer(ibId_, serial_);
    VkBuffer indirect = resolveBuffer(commands.id, serial_);
    if (!ib || !indirect || !p) return false;
    if (p->desc.attrCount > 0) {
        VkBuffer vb = resolveBuffer(vbId_, serial_);
        if (!vb) return false;
        const VkDeviceSize base = vbOffset_;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb, &base);
    }
    vkCmdBindIndexBuffer(cb, ib, ibOffset_,
                         p->desc.indexType == IndexType::UInt32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
    const uint32_t maxCount = std::max(1u, gpuProps_.limits.maxDrawIndirectCount);
    for (uint32_t first = 0; first < drawCount;) {
        const uint32_t batch = std::min(maxCount, drawCount - first);
        vkCmdDrawIndexedIndirect(cb, indirect, VkDeviceSize(offset) + VkDeviceSize(first) * stride,
                                 batch, stride);
        first += batch;
    }
    return true;
}

bool VulkanDevice::drawIndexedGpuIndirect(BufferHandle arguments,
                                                 size_t offset) {
    // The caller must already bind the correct shader pipeline, materials,
    // instance uniforms and matching source VB/IB. This RHI API only consumes
    // the one GPU-authored command; it NEVER bypasses Renderer3D decisions.
    // One draw needs no multiDrawIndirect feature; the GPU-written
    // firstInstance does need drawIndirectFirstInstance.
    if(!supportsCompute() || !drawIndirectFirstInstance_ || !recording_ ||
       !inPass_ || activeComputeId_ || !healthy_ || (offset & 3u))return false;
    // Indirect and Storage buffers both carry INDIRECT usage (bufferUsage).
    const VBuffer* args = buffers_.get(arguments.id);
    if(!args || (args->type != BufferType::Indirect &&
                 args->type != BufferType::Storage) ||
       offset > args->size ||
       sizeof(DrawIndexedIndirectCommand) > args->size - offset)return false;
    // The earlier compute dispatch encodes its shader-write ->
    // indirect-command barrier (VkCompute.cpp, global memory barrier).
    return encodeIndexedIndirect(arguments,offset,1,
                                 sizeof(DrawIndexedIndirectCommand));
}

bool VulkanDevice::copyColor(TextureHandle from, TextureHandle to) {
    if (!recording_ || inPass_) return false;
    VTexture* dst = textures_.get(to.id);
    if (!dst || dst->dimension != TextureDimension::Texture2D ||
        (dst->format != PixelFormat::RGBA8 && dst->format != PixelFormat::RGBA16F) ||
        dst->levels != 1) return false;
    VTexture* src = from.valid() ? textures_.get(from.id) : &back_;
    if (!src || src->dimension != TextureDimension::Texture2D ||
        src->depth || src->width != dst->width || src->height != dst->height) return false;
    if (dst->format == PixelFormat::RGBA16F && src->format != PixelFormat::RGBA16F) return false;
    VkCommandBuffer cb = slots_[size_t(slot_)].main;
    barrierImage(cb, src->image, false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    barrierImage(cb, dst->image, false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (dst->format == PixelFormat::RGBA16F) {
        VkImageCopy region{};
        region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.extent = {uint32_t(src->width), uint32_t(src->height), 1};
        vkCmdCopyImage(cb, src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    } else {
        VkImageBlit b{};   // a blit converts formats (sRGB / float sources), as glBlitFramebuffer
        b.srcSubresource = b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        b.srcOffsets[1] = b.dstOffsets[1] = {src->width, src->height, 1};
        vkCmdBlitImage(cb, src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_NEAREST);
    }
    barrierImage(cb, dst->image, false, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrierImage(cb, src->image, false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return true;
}

} // namespace aiverse::gfx::vk
