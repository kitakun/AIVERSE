// Vulkan backend: instance, device, swapchain and the frame loop. See Vulkan.h for the conventions.
#include "../../pulse/PlatformTiming.h"
#include "VkDevice.h"
#include "VkSurface.h"
#include "VkShaderCompiler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

namespace aiverse::gfx::vk {
namespace {

constexpr uint32_t kBackColorId = 0xFFFFFFF0u, kBackDepthId = 0xFFFFFFF1u;   // framebuffer cache keys of the back buffer

bool envOn(const char* name) { const char* v = std::getenv(name); return v && v[0] && v[0] != '0'; }

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) std::fprintf(stderr, "[vulkan] %s\n", data->pMessage);
    return VK_FALSE;
}
VkDebugUtilsMessengerEXT g_messenger = VK_NULL_HANDLE;

bool hasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    for (const auto& e : list) if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

} // namespace

bool VulkanDevice::createInstance(bool wantSurface, std::string& error) {
    uint32_t api = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&api);
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, exts.data());
    std::vector<const char*> want;
    if (wantSurface) {
        const char* platformExt = surfaceExtension(window_.kind);
        if (!platformExt || !hasExtension(exts, VK_KHR_SURFACE_EXTENSION_NAME) || !hasExtension(exts, platformExt)) {
            error = "Vulkan: no surface extension for this window system"; return false;
        }
        want.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
        want.push_back(platformExt);
        surfaceInstance_ = true;
    }
    // Vendor libraries (e.g. NVIDIA NGX) may ask for extra instance extensions.
    for (const auto& name : vulkanExtensionRequests().instance)
        if (hasExtension(exts, name.c_str()) &&
            std::find_if(want.begin(), want.end(), [&](const char* w) { return name == w; }) == want.end())
            want.push_back(name.c_str());
    std::vector<const char*> layers;
    const bool validation = envOn("AIVERSE_VK_VALIDATION");
    if (validation) {
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> ls(n);
        vkEnumerateInstanceLayerProperties(&n, ls.data());
        for (const auto& l : ls) if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) layers.push_back("VK_LAYER_KHRONOS_validation");
        if (layers.empty()) std::fprintf(stderr, "[vulkan] AIVERSE_VK_VALIDATION: VK_LAYER_KHRONOS_validation is not installed\n");
        if (hasExtension(exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) want.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    auto app = vkStruct<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "AIVERSE";
    app.pEngineName = "AIVERSE";
    app.apiVersion = api >= VK_API_VERSION_1_1 ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0;
    auto ci = vkStruct<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    // Portability drivers (MoltenVK on macOS) are only enumerated with this
    // extension + flag; absent on conformant drivers, so nothing changes there.
    if (hasExtension(exts, "VK_KHR_portability_enumeration")) {
        want.push_back("VK_KHR_portability_enumeration");
        ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = uint32_t(want.size());
    ci.ppEnabledExtensionNames = want.data();
    ci.enabledLayerCount = uint32_t(layers.size());
    ci.ppEnabledLayerNames = layers.data();
    if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) { error = "Vulkan: vkCreateInstance failed"; return false; }
    if (!loadInstanceFunctions(instance_)) { error = "Vulkan: instance functions missing"; return false; }
    if (validation && !layers.empty()) {
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (create) {
            auto mi = vkStruct<VkDebugUtilsMessengerCreateInfoEXT>(VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
            mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
            mi.pfnUserCallback = debugCallback;
            create(instance_, &mi, nullptr, &g_messenger);
        }
    }
    return true;
}

bool VulkanDevice::pickDevice(std::string& error) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(instance_, &n, gpus.data());
    const char* forced = std::getenv("AIVERSE_VK_DEVICE");   // index or part of the name
    int best = -1, bestScore = -1;
    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(gpus[i], &p);
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpus[i], &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(gpus[i], &qn, qs.data());
        int family = -1;
        for (uint32_t q = 0; q < qn && family < 0; ++q) {
            if (!(qs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            VkBool32 present = VK_TRUE;
            if (surface_) vkGetPhysicalDeviceSurfaceSupportKHR(gpus[i], q, surface_, &present);
            if (present) family = int(q);
        }
        if (family < 0) continue;
        if (surface_) {
            uint32_t en = 0;
            vkEnumerateDeviceExtensionProperties(gpus[i], nullptr, &en, nullptr);
            std::vector<VkExtensionProperties> ex(en);
            vkEnumerateDeviceExtensionProperties(gpus[i], nullptr, &en, ex.data());
            if (!hasExtension(ex, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) continue;
        }
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 4 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3
                  : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 2 : 1;
        if (forced && forced[0]) {
            const bool digits = std::strspn(forced, "0123456789") == std::strlen(forced);
            if (digits ? uint32_t(std::atoi(forced)) == i : std::strstr(p.deviceName, forced) != nullptr) score += 100;
        }
        if (score > bestScore) { bestScore = score; best = int(i); queueFamily_ = uint32_t(family); computeQueue_ = (qs[size_t(family)].queueFlags & VK_QUEUE_COMPUTE_BIT)!=0; }
    }
    if (best < 0) { error = "Vulkan: no GPU with graphics and present support"; return false; }
    gpu_ = gpus[size_t(best)];
    vkGetPhysicalDeviceProperties(gpu_, &gpuProps_);

    VkPhysicalDeviceFeatures have{}, enable{};
    vkGetPhysicalDeviceFeatures(gpu_, &have);
    enable.textureCompressionBC = have.textureCompressionBC;
    // Nonzero firstInstance selects the per-draw transform in the shared
    // instance buffer. Without drawIndirectFirstInstance the indirect shader
    // would read only instance 0, so disable MDI on such devices.
    enable.multiDrawIndirect = have.multiDrawIndirect;
    enable.drawIndirectFirstInstance = have.drawIndirectFirstInstance;
    multiDrawIndirect_ = have.multiDrawIndirect && have.drawIndirectFirstInstance;
    // A single GPU-authored indirect draw needs no multiDrawIndirect, but
    // its untrusted firstInstance still requires drawIndirectFirstInstance.
    drawIndirectFirstInstance_ = have.drawIndirectFirstInstance;
    enable.textureCompressionETC2 = have.textureCompressionETC2;
    enable.textureCompressionASTC_LDR = have.textureCompressionASTC_LDR;
    enable.imageCubeArray = have.imageCubeArray;
    cubeArray_ = have.imageCubeArray;
    enable.samplerAnisotropy = have.samplerAnisotropy;
    samplerAnisotropy_ = have.samplerAnisotropy;
    // AIVERSE_VK_ROBUST=1 (debugging GPU faults, rt/fixes-m3): robustBufferAccess, plus VK_EXT_robustness2
    // robustBufferAccess2 below when the device has it. Off by default (cost); buffer device address reads
    // (RT hit records) are not covered by either -- the kernels bound those themselves (rtrRecordOk).
    const bool robust = envOn("AIVERSE_VK_ROBUST");
    if (robust) enable.robustBufferAccess = have.robustBufferAccess;
    const float priority = 1.0f;
    auto qi = vkStruct<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qi.queueFamilyIndex = queueFamily_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    const char* swapExt = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    auto di = vkStruct<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.pEnabledFeatures = &enable;
    // offscreen devices have no surface extension and no swapchain; a windowed one keeps it for later windows (Android)
    uint32_t en = 0;
    vkEnumerateDeviceExtensionProperties(gpu_, nullptr, &en, nullptr);
    std::vector<VkExtensionProperties> ex(en);
    vkEnumerateDeviceExtensionProperties(gpu_, nullptr, &en, ex.data());
    swapchainExt_ = surfaceInstance_ && hasExtension(ex, swapExt);
    std::vector<const char*> deviceExts;
    if (swapchainExt_) deviceExts.push_back(swapExt);
    for (const auto& name : vulkanExtensionRequests().device)
        if (hasExtension(ex, name.c_str())) deviceExts.push_back(name.c_str());
    // The spec requires enabling VK_KHR_portability_subset when a device advertises it (MoltenVK).
    if (hasExtension(ex, "VK_KHR_portability_subset")) deviceExts.push_back("VK_KHR_portability_subset");
    // Optional bindless texture tables (RT materials, VkTextureTable.cpp): the descriptor-indexing
    // subset below, queried through vkGetPhysicalDeviceFeatures2 (Vulkan 1.1). Absent: tables are
    // reported unavailable, nothing else changes. AIVERSE_VK_NO_BINDLESS=1 forces that path.
    auto indexing = vkStruct<VkPhysicalDeviceDescriptorIndexingFeaturesEXT>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES_EXT);
    descriptorIndexing_ = false; maxTableTextures_ = 0;
    {
        auto features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceFeatures2"));
        auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceProperties2"));
        if (!envOn("AIVERSE_VK_NO_BINDLESS") && features2 && properties2 &&
            gpuProps_.apiVersion >= VK_API_VERSION_1_1 &&
            hasExtension(ex, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME)) {
            auto query = vkStruct<VkPhysicalDeviceDescriptorIndexingFeaturesEXT>(
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES_EXT);
            auto f2 = vkStruct<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
            f2.pNext = &query;
            features2(gpu_, &f2);
            auto limits = vkStruct<VkPhysicalDeviceDescriptorIndexingPropertiesEXT>(
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES_EXT);
            auto p2 = vkStruct<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
            p2.pNext = &limits;
            properties2(gpu_, &p2);
            const uint32_t maxTextures = std::min({limits.maxDescriptorSetUpdateAfterBindSampledImages,
                                                   limits.maxDescriptorSetUpdateAfterBindSamplers,
                                                   limits.maxPerStageDescriptorUpdateAfterBindSampledImages,
                                                   limits.maxPerStageDescriptorUpdateAfterBindSamplers,
                                                   16384u});
            if (query.runtimeDescriptorArray && query.descriptorBindingPartiallyBound &&
                query.shaderSampledImageArrayNonUniformIndexing &&
                query.descriptorBindingSampledImageUpdateAfterBind &&
                query.descriptorBindingUpdateUnusedWhilePending && maxTextures >= 256) {
                indexing.runtimeDescriptorArray = VK_TRUE;
                indexing.descriptorBindingPartiallyBound = VK_TRUE;
                indexing.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
                indexing.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                indexing.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
                deviceExts.push_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
                if (gpuProps_.apiVersion < VK_API_VERSION_1_1 && hasExtension(ex, "VK_KHR_maintenance3"))
                    deviceExts.push_back("VK_KHR_maintenance3");
                descriptorIndexing_ = true;
                maxTableTextures_ = maxTextures;
            }
        }
    }
    // One pNext chain (instance API 1.1, so no VkPhysicalDeviceVulkan12Features anywhere):
    //   di -> descriptor indexing (when the bindless subset is enabled) -> buffer device address ->
    //   acceleration structure -> ray query (VkRayTracing.cpp, only when every RT feature is present).
    // The bindless extension is pushed before prepareRayTracing, so the RT retry below keeps it and
    // prepareRayTracing does not list VK_EXT_descriptor_indexing twice.
    const void* rayTracingChain = prepareRayTracing(ex, deviceExts);
    indexing.pNext = const_cast<void*>(rayTracingChain);
    di.pNext = descriptorIndexing_ ? static_cast<const void*>(&indexing) : rayTracingChain;
    auto robustness2 = vkStruct<VkPhysicalDeviceRobustness2FeaturesEXT>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT);
    if (robust && have.robustBufferAccess && hasExtension(ex, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) {
        if (auto features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceFeatures2"))) {
            auto query = vkStruct<VkPhysicalDeviceRobustness2FeaturesEXT>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT);
            auto f2 = vkStruct<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
            f2.pNext = &query;
            features2(gpu_, &f2);
            if (query.robustBufferAccess2) {
                robustness2.robustBufferAccess2 = VK_TRUE;
                robustness2.pNext = const_cast<void*>(di.pNext);
                di.pNext = &robustness2;
                deviceExts.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
            }
        }
    }
    if (robust) std::fprintf(stderr, "[gfx] Vulkan: robustBufferAccess %d, robustBufferAccess2 %d\n",
                             int(enable.robustBufferAccess), int(robustness2.robustBufferAccess2));
    if (!deviceExts.empty()) {
        di.enabledExtensionCount = uint32_t(deviceExts.size());
        di.ppEnabledExtensionNames = deviceExts.data();
    }
    VkResult created = vkCreateDevice(gpu_, &di, nullptr, &device_);
    if (created != VK_SUCCESS && rayTracing_) {   // never lose the device because of ray tracing
        std::fprintf(stderr, "[gfx] Vulkan: device creation with ray tracing failed (%d), retrying without\n", int(created));
        rayTracing_ = false;
        deviceExts.resize(rayTracingFirstExtension_);
        di.enabledExtensionCount = uint32_t(deviceExts.size());
        di.ppEnabledExtensionNames = deviceExts.empty() ? nullptr : deviceExts.data();
        indexing.pNext = nullptr;
        di.pNext = descriptorIndexing_ ? &indexing : nullptr;
        created = vkCreateDevice(gpu_, &di, nullptr, &device_);
    }
    if (created != VK_SUCCESS && descriptorIndexing_) {   // nor because of bindless texture tables
        std::fprintf(stderr, "[gfx] Vulkan: device creation with descriptor indexing failed (%d), retrying without\n", int(created));
        descriptorIndexing_ = false; maxTableTextures_ = 0;
        auto it = std::find_if(deviceExts.begin(), deviceExts.end(), [](const char* n) {
            return std::strcmp(n, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME) == 0; });
        if (it != deviceExts.end()) deviceExts.erase(it);
        di.enabledExtensionCount = uint32_t(deviceExts.size());
        di.ppEnabledExtensionNames = deviceExts.empty() ? nullptr : deviceExts.data();
        di.pNext = nullptr;
        created = vkCreateDevice(gpu_, &di, nullptr, &device_);
    }
    if (created != VK_SUCCESS) { error = "Vulkan: vkCreateDevice failed"; return false; }
    if (!loadDeviceFunctions(instance_, device_)) {
        if (vkDestroyDevice) vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        error = "Vulkan: device functions missing";
        return false;
    }
    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

    const auto& lim = gpuProps_.limits;
    textureSlots_ = int(std::min<uint32_t>({uint32_t(kMaxTextureSlots), lim.maxPerStageDescriptorSamplers, lim.maxPerStageDescriptorSampledImages,
                                            lim.maxDescriptorSetSamplers / 2u}));
    auto fail = [&](const char* why) { vkDestroyDevice(device_, nullptr); device_ = VK_NULL_HANDLE; error = why; return false; };
    if (lim.maxDescriptorSetUniformBuffersDynamic < uint32_t(kUniformSlots) || textureSlots_ < 8) return fail("Vulkan: descriptor limits too small");
    auto features = [&](VkFormat f) { VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(gpu_, f, &fp); return fp; };
    depthFormat_ = VK_FORMAT_UNDEFINED;
    for (VkFormat f : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM}) {
        const auto fp = features(f).optimalTilingFeatures;
        if ((fp & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) && (fp & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
            const bool linear = fp & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            if (depthFormat_ == VK_FORMAT_UNDEFINED || (linear && !depthLinear_)) { depthFormat_ = f; depthLinear_ = linear; }
            if (linear) break;
        }
    }
    if (depthFormat_ == VK_FORMAT_UNDEFINED) return fail("Vulkan: no sampled depth format");
    uscaled_ = features(VK_FORMAT_R8G8B8A8_USCALED).bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    // AIVERSE_VK_NO_USCALED=1 forces the fallback (tests on drivers that have USCALED).
    if (const char* e = std::getenv("AIVERSE_VK_NO_USCALED"); e && *e == '1') uscaled_ = false;
    if (!uscaled_) std::fprintf(stderr, "[gfx] Vulkan: R8G8B8A8_USCALED vertex attributes unsupported, UByte4 inputs are read as UNORM and rescaled in the vertex shader\n");
    return true;
}

// Persistent driver pipeline cache: a VkPipelineCache serialised to <cacheDir_>/pipelines-<vendor>-<device>.bin
// at teardown and handed back to vkCreatePipelineCache at the next start when its header (vendor, device,
// pipelineCacheUUID: driver version) matches this GPU. A foreign or truncated file is ignored, never fatal.
void VulkanDevice::createPipelineCache() {
    std::vector<char> data;
    if (!cacheDir_.empty()) {
        char name[64];
        std::snprintf(name, sizeof name, "/pipelines-%04x-%04x.bin", gpuProps_.vendorID, gpuProps_.deviceID);
        pipelineCachePath_ = cacheDir_ + name;
        if (std::FILE* f = std::fopen(pipelineCachePath_.c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            const long size = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (size > 32 && size < (long(512) << 20)) {
                data.resize(size_t(size));
                if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
            }
            std::fclose(f);
        }
        // VkPipelineCacheHeaderVersionOne: length, version, vendorID, deviceID, pipelineCacheUUID[16].
        if (data.size() >= 32) {
            uint32_t h[4];
            std::memcpy(h, data.data(), sizeof h);
            if (h[0] < 32 || h[1] != 1u || h[2] != gpuProps_.vendorID || h[3] != gpuProps_.deviceID ||
                std::memcmp(data.data() + 16, gpuProps_.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
                std::fprintf(stderr, "[gfx] Vulkan pipeline cache %s: other GPU or driver, rebuilt\n", pipelineCachePath_.c_str());
                data.clear();
            }
        } else data.clear();
    }
    auto pc = vkStruct<VkPipelineCacheCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
    pc.initialDataSize = data.size();
    pc.pInitialData = data.empty() ? nullptr : data.data();
    if (vkCreatePipelineCache(device_, &pc, nullptr, &pipelineCache_) != VK_SUCCESS && !data.empty()) {
        pc.initialDataSize = 0; pc.pInitialData = nullptr;   // the driver refused the blob: start empty
        data.clear();
        vkCreatePipelineCache(device_, &pc, nullptr, &pipelineCache_);
    }
    buildStats_.cacheBytesLoaded = data.size();
    if (!data.empty())
        std::fprintf(stderr, "[gfx] Vulkan pipeline cache: %.1f KB from %s\n", double(data.size()) / 1024.0, pipelineCachePath_.c_str());
}

void VulkanDevice::savePipelineCache() {
    if (pipelineCachePath_.empty() || !pipelineCache_ || !healthy_) return;
    size_t size = 0;
    if (vkGetPipelineCacheData(device_, pipelineCache_, &size, nullptr) != VK_SUCCESS || size < 32) return;
    std::vector<char> data(size);
    if (vkGetPipelineCacheData(device_, pipelineCache_, &size, data.data()) != VK_SUCCESS) return;
    data.resize(size);
    const std::string tmp = pipelineCachePath_ + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    if (std::fclose(f) != 0 || !ok) { std::remove(tmp.c_str()); return; }
    std::remove(pipelineCachePath_.c_str());   // Windows rename does not replace
    if (std::rename(tmp.c_str(), pipelineCachePath_.c_str()) != 0) std::remove(tmp.c_str());
}

bool VulkanDevice::init(const VulkanWindow& window, std::string& error) {
    window_ = window;
    if (!loadLoader()) { error = "Vulkan: loader not found"; return false; }
    const bool wantSurface = window.kind != VulkanWindow::Kind::None;
    if (!createInstance(wantSurface, error)) return false;
    if (wantSurface && createPlatformSurface(instance_, window, &surface_) != VK_SUCCESS) { error = "Vulkan: surface creation failed"; return false; }
    if (!pickDevice(error)) return false;
    memory_.init(gpu_, device_);
    finishRayTracing();

    info_.backend = Backend::Vulkan;
    switch (gpuProps_.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        info_.executionKind = GpuExecutionKind::Physical; break;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        info_.executionKind = GpuExecutionKind::Software; break;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        info_.executionKind = GpuExecutionKind::Virtual; break;
    default: info_.executionKind = GpuExecutionKind::Unknown; break;
    }
    info_.clipDepthZeroToOne = false;   // GL depth range, see translateGlsl
    info_.renderTargetFlipY = false;
    info_.name = std::string("Vulkan ") + gpuProps_.deviceName + " / " + std::to_string(VK_API_VERSION_MAJOR(gpuProps_.apiVersion)) + "." +
                 std::to_string(VK_API_VERSION_MINOR(gpuProps_.apiVersion)) + "." + std::to_string(VK_API_VERSION_PATCH(gpuProps_.apiVersion));

    createPipelineCache();
    std::vector<VkDescriptorSetLayoutBinding> b;
    for (int i = 0; i < kUniformSlots; ++i)
        b.push_back({uint32_t(i), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    for (int i = 0; i < textureSlots_; ++i)
        b.push_back({uint32_t(kTextureBinding0 + i), VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    auto li = vkStruct<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    li.bindingCount = uint32_t(b.size());
    li.pBindings = b.data();
    vkCreateDescriptorSetLayout(device_, &li, nullptr, &setLayout_);
    auto pl = vkStruct<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &setLayout_;
    vkCreatePipelineLayout(device_, &pl, nullptr, &pipelineLayout_);

    gpuTiming_ = envOn("AIVERSE_VK_GPU_TIMING");
    {
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu_, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu_, &qn, qs.data());
        const uint32_t bits = queueFamily_ < qn ? qs[queueFamily_].timestampValidBits : 0;
        if (!bits || bits>64 || !std::isfinite(gpuProps_.limits.timestampPeriod) || gpuProps_.limits.timestampPeriod <= 0.f) gpuTiming_ = false;
        else scopeTimestampBits_=bits;
        timestampNs_ = gpuProps_.limits.timestampPeriod;
        timestampMask_ = bits >= 64 ? ~0ull : ((1ull << bits) - 1ull);
    }
    std::fprintf(stderr, "[gfx] Vulkan gpuTiming=%d\n", int(gpuTiming_));
    for (auto& s : slots_) {
        if (gpuTiming_) {
            auto qi = vkStruct<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 128;
            vkCreateQueryPool(device_, &qi, nullptr, &s.timing);
        }
        auto ci = vkStruct<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        ci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        ci.queueFamilyIndex = queueFamily_;
        vkCreateCommandPool(device_, &ci, nullptr, &s.pool);
        auto ai = vkStruct<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        ai.commandPool = s.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 2;
        VkCommandBuffer cbs[2];
        vkAllocateCommandBuffers(device_, &ai, cbs);
        s.pre = cbs[0]; s.main = cbs[1];
        auto fi = vkStruct<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(device_, &fi, nullptr, &s.fence);
        auto si = vkStruct<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
        vkCreateSemaphore(device_, &si, nullptr, &s.acquired);
        s.uniformSize = 1 << 20;
        createBufferObject(s.uniformSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, s.uniforms, s.uniformAlloc);
    }
    prepareSlot();

    TextureDesc dd;
    dd.width = dd.height = 1;
    const uint8_t black[4] = {0, 0, 0, 255};
    dd.data = black;
    dd.filter = Filter::Nearest;
    {   // dummies live outside the pool: ids never reach the user
        const TextureHandle h = createTexture(dd);
        dummy_ = *textures_.get(h.id);
        textures_.remove(h.id);
    }
    TextureDesc dz;
    dz.width = dz.height = 1;
    dz.format = PixelFormat::Depth;
    dz.compare = true;
    dz.renderTarget = true;
    {
        const TextureHandle h = createTexture(dz);
        dummyDepth_ = *textures_.get(h.id);
        textures_.remove(h.id);
    }
    if (surface_) swapDirty_ = true;
    return true;
}

VulkanDevice::~VulkanDevice() {
    if (device_) destroyDeviceObjects();
    if (!instance_) return;
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (g_messenger) {
        auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy) destroy(instance_, g_messenger, nullptr);
        g_messenger = VK_NULL_HANDLE;
    }
    vkDestroyInstance(instance_, nullptr);
}

bool VulkanDevice::waitIdle() {
    if(!device_ || recording_ || inPass_) return false;
    const VkResult status=vkDeviceWaitIdle(device_);
    if(status!=VK_SUCCESS) {
        healthy_=false;
        return false;
    }
    completed_=std::max(completed_,serial_>0?serial_-1:0);
    // The GPU is idle, so pending texture readbacks can be delivered on
    // the owner thread, before their staging allocations are released.
    for(auto& slot:slots_)completeTextureCaptures(slot,true);
    deliverComputeReadbacks();collectGarbage();
    return true;
}

void VulkanDevice::destroyDeviceObjects() {
    vkDeviceWaitIdle(device_);
    // Pending staging is safe to destroy only after the GPU idle barrier.
    // Do not invoke editor callbacks during device teardown.
    for(auto& read:pixelReads_) {
        if(read.buffer)vkDestroyBuffer(device_,read.buffer,nullptr);
        memory_.release(read.alloc);
    }
    pixelReads_.clear();
    destroySwapchain();
    completed_ = ~uint64_t(0);
    for(auto& slot:slots_)completeTextureCaptures(slot,false);
    collectGarbage();
    shutdownCompute();
    shutdownRayTracing();
    for (auto& read : textureReads_) {
        if (read.buffer) vkDestroyBuffer(device_, read.buffer, nullptr);
        memory_.release(read.alloc);
    }
    textureReads_.clear();
    for(const auto& [token,fence]:retirementFences_) {
        (void)token;
        if(fence)vkDestroyFence(device_,fence,nullptr);
    }
    retirementFences_.clear();
    buffers_.each([&](VBuffer& b) { for (auto& v : b.versions) { vkDestroyBuffer(device_, v.buffer, nullptr); memory_.release(v.alloc); } });
    auto killTex = [&](VTexture& t) { if (t.view) vkDestroyImageView(device_, t.view, nullptr); if (t.image) vkDestroyImage(device_, t.image, nullptr); memory_.release(t.alloc); };
    // Views must be destroyed before the parent VkImage, after device idle.
    views_.each([&](VTextureView& v) {
        if (v.native) vkDestroyImageView(device_, v.native, nullptr);
    });
    textures_.each(killTex);
    killTex(dummy_); killTex(dummyDepth_); killTex(back_); killTex(backDepth_);
    pipelines_.each([&](VPipeline& p) { for (auto& v : p.variants) (void)takeFinishedPipeline(p, v, true); });
    shaders_.each([&](VShader& s) { for (VkShaderModule m : {s.vert, s.frag, s.hdrVert, s.hdrFrag}) if (m) vkDestroyShaderModule(device_, m, nullptr); });
    pipelines_.each([&](VPipeline& p) { for (auto& v : p.variants) vkDestroyPipeline(device_, v.pipeline, nullptr); });
    computes_.each([&](VCompute& c) {
        if (c.pipeline) vkDestroyPipeline(device_, c.pipeline, nullptr);
        if (c.layout) vkDestroyPipelineLayout(device_, c.layout, nullptr);
        if (c.descriptorLayout) vkDestroyDescriptorSetLayout(device_, c.descriptorLayout, nullptr);
        if (c.shader) vkDestroyShaderModule(device_, c.shader, nullptr);
    });
    for (auto& s : samplers_) vkDestroySampler(device_, s.sampler, nullptr);
    customSamplers_.each([&](VSampler& s) {
        if (s.native) vkDestroySampler(device_, s.native, nullptr);
    });
    for (auto& f : framebuffers_) vkDestroyFramebuffer(device_, f.fb, nullptr);
    for (auto& r : renderPasses_) vkDestroyRenderPass(device_, r.pass, nullptr);
    for (auto& r : mrtRenderPasses_) vkDestroyRenderPass(device_, r.pass, nullptr);
    for (auto& c : staging_) { vkDestroyBuffer(device_, c.buffer, nullptr); memory_.release(c.alloc); }
    for (auto& s : slots_) {
        for (auto p : s.descriptorPools) vkDestroyDescriptorPool(device_, p, nullptr);
        vkDestroyBuffer(device_, s.uniforms, nullptr); memory_.release(s.uniformAlloc);
        vkDestroyFence(device_, s.fence, nullptr);
        if (s.timing) vkDestroyQueryPool(device_, s.timing, nullptr);
        if (s.scopeTiming) vkDestroyQueryPool(device_,s.scopeTiming,nullptr);
        if (s.frameTiming) vkDestroyQueryPool(device_,s.frameTiming,nullptr);
        vkDestroySemaphore(device_, s.acquired, nullptr);
        vkDestroyCommandPool(device_, s.pool, nullptr);
    }
    vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    savePipelineCache();
    vkDestroyPipelineCache(device_, pipelineCache_, nullptr);
    memory_.shutdown();
    vkDestroyDevice(device_, nullptr);
    device_ = VK_NULL_HANDLE;
}

bool VulkanDevice::setWindow(const VulkanWindow* w) {
    vkDeviceWaitIdle(device_);
    destroySwapchain();
    if (surface_) { vkDestroySurfaceKHR(instance_, surface_, nullptr); surface_ = VK_NULL_HANDLE; }
    if (!w || w->kind == VulkanWindow::Kind::None) return true;
    if (!swapchainExt_) return false;
    window_ = *w;
    if (createPlatformSurface(instance_, *w, &surface_) != VK_SUCCESS) { surface_ = VK_NULL_HANDLE; return false; }
    VkBool32 present = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(gpu_, queueFamily_, surface_, &present);
    if (!present) { vkDestroySurfaceKHR(instance_, surface_, nullptr); surface_ = VK_NULL_HANDLE; return false; }
    swapDirty_ = true;
    return true;
}

bool VulkanDevice::createSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_, surface_, &caps) != VK_SUCCESS) return false;
    VkExtent2D ext = caps.currentExtent;
    if (ext.width == 0xFFFFFFFFu) ext = {uint32_t(std::max(1, fbW_)), uint32_t(std::max(1, fbH_))};
    // Android: any extent within min/max, the compositor scales it to the window. The platform renders at a
    // lower resolution than the screen (PlatformAndroid applyRenderScale): the swapchain follows the frame size.
    if (window_.kind == VulkanWindow::Kind::Android && fbW_ > 0 && fbH_ > 0)
        ext = {uint32_t(fbW_), uint32_t(fbH_)};
    ext.width = std::clamp(ext.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    ext.height = std::clamp(ext.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    if (ext.width == 0 || ext.height == 0) return false;   // minimized
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &n, formats.data());
    if (formats.empty()) return false;
    VkSurfaceFormatKHR fmt = formats[0];
    for (const auto& f : formats)   // UNORM: the back buffer already holds display values (as GL's default framebuffer)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { fmt = f; break; }
    if (fmt.format == VK_FORMAT_UNDEFINED) fmt = {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!window_.vsync) {
        vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_, surface_, &n, nullptr);
        std::vector<VkPresentModeKHR> modes(n);
        vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_, surface_, &n, modes.data());
        for (auto m : modes) if (m == VK_PRESENT_MODE_MAILBOX_KHR || (m == VK_PRESENT_MODE_IMMEDIATE_KHR && mode == VK_PRESENT_MODE_FIFO_KHR)) mode = m;
    }
    auto ci = vkStruct<VkSwapchainCreateInfoKHR>(VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);
    ci.surface = surface_;
    ci.minImageCount = std::max(caps.minImageCount, 2u);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount + 1, caps.maxImageCount);
    ci.imageFormat = fmt.format;
    ci.imageColorSpace = fmt.colorSpace;
    ci.imageExtent = ext;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;   // filled by a flipped blit from the back buffer
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform;
    // Pre-rotation (see rotatePresent_). Needs an RGBA8 UNORM surface format
    // that can be a storage image; otherwise the compositor rotates as before.
    // AIVERSE_VK_PRE_ROTATE=0 turns it off.
    rotatePresent_ = 0;
    if (window_.kind == VulkanWindow::Kind::Android && !rotFailed_ &&
        (caps.currentTransform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)) &&
        (caps.supportedTransforms & caps.currentTransform) &&
        (caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT)) {
        const char* off = std::getenv("AIVERSE_VK_PRE_ROTATE");
        VkFormatProperties rgba{};
        vkGetPhysicalDeviceFormatProperties(gpu_, VK_FORMAT_R8G8B8A8_UNORM, &rgba);
        bool surfaceRgba = false;
        for (const auto& f : formats)
            if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) surfaceRgba = true;
        if (!(off && *off == '0') && surfaceRgba && (rgba.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
            fmt = {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
            ci.imageFormat = fmt.format;
            ci.imageColorSpace = fmt.colorSpace;
            ci.preTransform = caps.currentTransform;
            std::swap(ext.width, ext.height);
            ci.imageExtent = ext;
            ci.imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
            rotatePresent_ = (caps.currentTransform & VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR) ? 1 : 2;
        }
    }
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    for (auto a : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR})
        if (caps.supportedCompositeAlpha & a) { ci.compositeAlpha = a; break; }
    ci.presentMode = mode;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = swapchain_;
    VkSwapchainKHR next = VK_NULL_HANDLE;
    const VkResult r = vkCreateSwapchainKHR(device_, &ci, nullptr, &next);
    destroySwapchain();
    if (r != VK_SUCCESS) return false;
    swapchain_ = next;
    swapFormat_ = fmt.format;
    swapExtent_ = ext;
    swapTransform_ = caps.currentTransform;
    swapCapsExtent_ = caps.currentExtent;
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, nullptr);
    swapImages_.resize(n);
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, swapImages_.data());
    if (rotatePresent_) {
        swapViews_.resize(n, VK_NULL_HANDLE);
        for (uint32_t k = 0; k < n; ++k) {
            auto vi = vkStruct<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
            vi.image = swapImages_[k];
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = swapFormat_;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(device_, &vi, nullptr, &swapViews_[k]) != VK_SUCCESS) { rotatePresent_ = 0; rotFailed_ = true; break; }
        }
        std::fprintf(stderr, "[gfx] Vulkan: swapchain pre-rotated (%s), %ux%u\n", rotatePresent_ == 1 ? "90" : "270", swapExtent_.width, swapExtent_.height);
    }
    swapRendered_.resize(n);
    for (auto& s : swapRendered_) { auto si = vkStruct<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO); vkCreateSemaphore(device_, &si, nullptr, &s); }
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(gpu_, swapFormat_, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) std::fprintf(stderr, "[gfx] Vulkan: swapchain format can't be a blit target\n");
    swapDirty_ = false;
    return true;
}

bool VulkanDevice::swapchainChanged() {
    VkSurfaceCapabilitiesKHR caps;
    if (!surface_ || vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_, surface_, &caps) != VK_SUCCESS) return true;
    if (caps.currentTransform != swapTransform_) return true;
    if (caps.currentExtent.width == 0xFFFFFFFFu) return false;   // the extent follows the swapchain
    return caps.currentExtent.width != swapCapsExtent_.width || caps.currentExtent.height != swapCapsExtent_.height;
}

void VulkanDevice::destroySwapchain() {
    if (!swapchain_) return;
    vkDeviceWaitIdle(device_);
    for (auto s : swapRendered_) vkDestroySemaphore(device_, s, nullptr);
    swapRendered_.clear();
    for (auto v : swapViews_) if (v) vkDestroyImageView(device_, v, nullptr);
    swapViews_.clear();
    swapImages_.clear();
    vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
}

void VulkanDevice::ensureBackBuffer(int w, int h) {
    if (back_.image && back_.width == w && back_.height == h) return;
    if (back_.image) {
        VTexture old = back_, oldDepth = backDepth_;
        deferDestroy([this, old, oldDepth]() mutable {
            for (VTexture* t : {&old, &oldDepth}) { vkDestroyImageView(device_, t->view, nullptr); vkDestroyImage(device_, t->image, nullptr); memory_.release(t->alloc); }
        });
        for (size_t i = 0; i < framebuffers_.size();) {
            if (framebuffers_[i].color == kBackColorId || framebuffers_[i].depth == kBackDepthId) {
                VkFramebuffer fb = framebuffers_[i].fb;
                deferDestroy([this, fb] { vkDestroyFramebuffer(device_, fb, nullptr); });
                framebuffers_.erase(framebuffers_.begin() + long(i));
            } else ++i;
        }
    }
    back_ = {};
    back_.format = PixelFormat::RGBA8; back_.vkFormat = VK_FORMAT_R8G8B8A8_UNORM; back_.width = w; back_.height = h; back_.renderTarget = true;
    createImage(back_, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    backDepth_ = {};
    backDepth_.format = PixelFormat::Depth; backDepth_.vkFormat = depthFormat_; backDepth_.width = w; backDepth_.height = h;
    backDepth_.depth = true; backDepth_.renderTarget = true;
    createImage(backDepth_, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    VkCommandBuffer cb = transferCmd();
    initImageLayout(back_, cb, true);
    initImageLayout(backDepth_, cb, true);
}

bool VulkanDevice::waitForResourceIdle() {
    // Frame serial counts submissions, NOT GPU completion. Only a
    // successful device-wide wait establishes the retirement fence.
    // Caller must be outside passes and before any current-frame packet
    // can borrow a model scheduled for destruction.
    if(!device_ || inPass_ || !healthy_)return false;
    const VkResult result=vkDeviceWaitIdle(device_);
    if(result!=VK_SUCCESS) {
        if(result==VK_ERROR_DEVICE_LOST)healthy_=false;
        return false;
    }
    completed_=std::max(completed_,serial_-1);
    collectGarbage();
    return true;
}

uint64_t VulkanDevice::beginResourceRetirement() {
    // Enqueue an empty ordered queue submission. The fence completes only
    // after earlier submitted graphics/transfer work on this same queue.
    // Recorded-but-unsubmitted current-frame commands are NOT included.
    if(!device_ || !healthy_ || inPass_ || !queue_)return 0;
    VkFence fence=VK_NULL_HANDLE;
    const auto info=vkStruct<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    if(vkCreateFence(device_,&info,nullptr,&fence)!=VK_SUCCESS)return 0;
    const VkResult result=vkQueueSubmit(queue_,0,nullptr,fence);
    if(result!=VK_SUCCESS) {
        if(result==VK_ERROR_DEVICE_LOST)healthy_=false;
        vkDestroyFence(device_,fence,nullptr);
        return 0;
    }
    const uint64_t token=nextRetirementToken_++;
    retirementFences_.emplace(token,fence);
    return token;
}

bool VulkanDevice::resourceRetirementComplete(uint64_t token) {
    return resourceRetirementStatus(token)==ResourceRetirementStatus::Complete;
}

ResourceRetirementStatus VulkanDevice::resourceRetirementStatus(uint64_t token) {
    const auto it=retirementFences_.find(token);
    if(it==retirementFences_.end() || !device_ || !healthy_)
        return ResourceRetirementStatus::Failed;
    const VkResult result=vkGetFenceStatus(device_,it->second);
    if(result==VK_SUCCESS)return ResourceRetirementStatus::Complete;
    if(result==VK_NOT_READY)return ResourceRetirementStatus::Pending;
    if(result==VK_ERROR_DEVICE_LOST)healthy_=false;
    return ResourceRetirementStatus::Failed;
}

void VulkanDevice::endResourceRetirement(uint64_t token) {
    const auto it=retirementFences_.find(token);
    if(it==retirementFences_.end() || !device_)return;
    if(vkGetFenceStatus(device_,it->second)!=VK_SUCCESS)return;
    vkDestroyFence(device_,it->second,nullptr);
    retirementFences_.erase(it);
}

void VulkanDevice::abandonRetirementTokenAfterIdle(uint64_t token) {
    // This API requires an earlier successful vkDeviceWaitIdle: it is
    // forbidden for failed/vkDeviceLost paths with incomplete submissions.
    const auto it=retirementFences_.find(token);
    if(it==retirementFences_.end() || !device_)return;
    vkDestroyFence(device_,it->second,nullptr);
    retirementFences_.erase(it);
}

// Bounded fence waits (rt/fixes-m3): a hung GPU must not block the process forever. AIVERSE_VK_GPU_WAIT_SECONDS
// (default 120 s: software rasterizers are slow); a timeout marks the device unhealthy like a lost device.
uint64_t VulkanDevice::gpuWaitTimeoutNs() {
    static const uint64_t ns = [] {
        const char* e = std::getenv("AIVERSE_VK_GPU_WAIT_SECONDS");
        const double v = e ? std::atof(e) : 0.0;
        return uint64_t((v > 0.0 ? v : 120.0) * 1e9);
    }();
    return ns;
}

void VulkanDevice::prepareSlot() {
    if(!healthy_)return;
    FrameSlot& s = slots_[size_t(slot_)];
    const VkResult waited=aiverse::pulse::timed(aiverse::pulse::Phase::FrameSlot, [&] { return vkWaitForFences(device_,1,&s.fence,VK_TRUE,gpuWaitTimeoutNs()); });
    if(waited==VK_TIMEOUT)std::fprintf(stderr,"[gfx] Vulkan: frame fence wait timed out (GPU hung?), device marked unhealthy\n");
    if(waited!=VK_SUCCESS){healthy_=false;collectScopeTiming(s,false);collectFrameTiming(s,false);return;}
    collectScopeTiming(s,true);
    collectFrameTiming(s,true);
    completed_=std::max(completed_,s.serial);
    collectTiming(s);
    completeTextureCaptures(s,true);
    collectGarbage();
    deliverComputeReadbacks();
    vkResetCommandPool(device_, s.pool, 0);
    for (auto p : s.descriptorPools) vkResetDescriptorPool(device_, p, 0);
    s.descriptorPool = 0;
    s.uniformOffset = 0;
    s.preRecording = false;
    for (auto& c : staging_) if (c.serial <= completed_) c.used = 0;
}

void VulkanDevice::collectGarbage() {
    // A deferred destructor may defer more work (back buffer -> framebuffers): it must not push into
    // the vector being walked (reallocation moved the running std::function away, a later entry was
    // then called empty: bad_function_call on Android). Walk a detached list, keep newcomers.
    std::vector<Garbage> pending;
    pending.swap(garbage_);
    std::vector<Garbage> keep;
    keep.reserve(pending.size());
    for (auto& g : pending) {
        if (g.serial <= completed_) { if (g.fn) g.fn(); }
        else keep.push_back(std::move(g));
    }
    for (auto& g : garbage_) keep.push_back(std::move(g));
    garbage_.swap(keep);
}

VkCommandBuffer VulkanDevice::transferCmd() {
    FrameSlot& s = slots_[size_t(slot_)];
    if (recording_ && !inPass_) return s.main;
    if (!s.preRecording) {
        auto bi = vkStruct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(s.pre, &bi);
        s.preRecording = true;
    }
    return s.pre;
}

// Called only between beginFrame/endFrame and outside render passes.
// The copy is encoded into the current main command buffer; the callback
// is dispatched on the Device owner thread once that frame slot fence signals.
bool VulkanDevice::captureTexture(TextureHandle source,CaptureFn callback) {
    if (!callback || !healthy_ || !recording_ || inPass_ || !source.valid()) return false;
    VTexture* texture=textures_.get(source.id);
    if (!texture || !texture->renderTarget || texture->depth ||
        (texture->format!=PixelFormat::RGBA8 && texture->format!=PixelFormat::RGBA8_sRGB) ||
        texture->width<=0 || texture->height<=0 ||
        texture->width>8192 || texture->height>8192) return false;
    const size_t width=size_t(texture->width), height=size_t(texture->height);
    FrameSlot::TextureCapture capture;
    capture.width=texture->width;
    capture.height=texture->height;
    if (!createBufferObject(width*height*4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            true,capture.buffer,capture.allocation)) return false;
    if (!capture.allocation.mapped) {
        vkDestroyBuffer(device_,capture.buffer,nullptr);
        memory_.release(capture.allocation);
        return false;
    }
    capture.callback=std::move(callback);
    VkCommandBuffer cb=slots_[size_t(slot_)].main;
    barrierImage(cb,texture->image,false,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.bufferOffset=0;
    copy.bufferRowLength=0;
    copy.bufferImageHeight=0;
    copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    copy.imageExtent={uint32_t(capture.width),uint32_t(capture.height),1};
    vkCmdCopyImageToBuffer(cb,texture->image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           capture.buffer,1,&copy);
    barrierImage(cb,texture->image,false,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    slots_[size_t(slot_)].textureCaptures.push_back(std::move(capture));
    return true;
}

void VulkanDevice::completeTextureCaptures(FrameSlot& slot,bool succeeded) {
    auto captures=std::move(slot.textureCaptures);
    slot.textureCaptures.clear();
    for (auto& capture:captures) {
        std::vector<uint8_t> bytes;
        if (succeeded && capture.allocation.mapped) {
            const size_t row=size_t(capture.width)*4;
            bytes.resize(row*size_t(capture.height));
            const uint8_t* source=static_cast<const uint8_t*>(capture.allocation.mapped);
            // Vulkan RHI render-target orientation matches GL (bottom-up);
            // the public capture callback always returns top-down RGBA8.
            for (int y=0;y<capture.height;++y)
                std::memcpy(bytes.data()+size_t(y)*row,
                            source+size_t(capture.height-1-y)*row,row);
        }
        if (capture.buffer) vkDestroyBuffer(device_,capture.buffer,nullptr);
        memory_.release(capture.allocation);
        if (succeeded && capture.callback)
            capture.callback(capture.width,capture.height,std::move(bytes));
    }
}

void VulkanDevice::failPendingReadsAfterDeviceLoss() {
    // Staging buffers stay owned by their entries (released at shutdown):
    // a lost device gives no completion point that proves them unused.
    // Moving the callback out makes delivery exactly-once even if a later
    // serial were ever observed complete.
    std::vector<std::pair<TextureReadFn,PixelFormat>> textures;
    for (auto& r : textureReads_)
        if (r.callback) textures.emplace_back(std::move(r.callback), r.format);
    std::vector<BufferReadFn> buffers;
    for (auto& r : computeReads_)
        if (r.callback) buffers.push_back(std::move(r.callback));
    for (auto& r : textureReads_) r.callback = nullptr;
    for (auto& r : computeReads_) r.callback = nullptr;
    for (auto& [callback, format] : textures) {
        TextureReadbackResult failed;
        failed.format = format;
        callback(std::move(failed));
    }
    for (auto& callback : buffers) callback({});
}

void VulkanDevice::deliverTextureReads() {
    // Completed serials are advanced only after a frame-slot fence is waited.
    // Never touch mapped staging data while the GPU can still write to it,
    // and never run the user's callback inside garbage collection.
    if (!healthy_) { failPendingReadsAfterDeviceLoss(); return; }
    struct Done { TextureReadFn callback; TextureReadbackResult result; };
    std::vector<Done> ready;
    for (size_t i=0; i<textureReads_.size();) {
        TextureRead& r = textureReads_[i];
        if (r.serial > completed_) { ++i; continue; }
        TextureReadbackResult result;
        result.format = r.format;
        if (healthy_ && r.alloc.mapped && r.bytes) {
            result.width = r.width;
            result.height = r.height;
            result.pixels.resize(r.bytes);
            const auto* mapped = static_cast<const uint8_t*>(r.alloc.mapped);
            const size_t row = r.height > 0 ? r.bytes / size_t(r.height) : 0;
            if (r.flipRows && row) {
                for (int y = 0; y < r.height; ++y)
                    std::memcpy(result.pixels.data() + size_t(y) * row,
                                mapped + size_t(r.height - 1 - y) * row, row);
            } else {
                std::memcpy(result.pixels.data(), mapped, r.bytes);
            }
        }
        if (r.buffer) vkDestroyBuffer(device_, r.buffer, nullptr);
        memory_.release(r.alloc);
        ready.push_back({std::move(r.callback), std::move(result)});
        textureReads_.erase(textureReads_.begin()+ptrdiff_t(i));
    }
    for (auto& item : ready)
        if (item.callback) item.callback(std::move(item.result));
}

bool VulkanDevice::waitForSubmittedGpuWork() {
    if (!device_ || !queue_ || !healthy_) return false;
    // Only call at the PRE-RENDER boundary. Current frame's recording
    // command buffer may be open, but no new draw referencing old resources
    // has been encoded. vkQueueWaitIdle covers already SUBMITTED work only.
    if (vkQueueWaitIdle(queue_) != VK_SUCCESS) {
        healthy_ = false;
        return false;
    }
    if (serial_ > 0) completed_ = std::max(completed_,serial_-1);
    deliverComputeReadbacks();
    collectGarbage(); // uses real GPU-idle confirmation, not CPU frame age
    return true;
}

// Called on the gfx device-owner thread. A frame-slot fence, never a serial
// alone, is the authority to read the asynchronous GPU transfer destination.
void VulkanDevice::deliverPixelReads() {
    std::vector<PixelRead> completed;
    for(auto it=pixelReads_.begin();it!=pixelReads_.end();) {
        if(!healthy_ || it->serial<=completed_) {
            completed.push_back(std::move(*it));
            it=pixelReads_.erase(it);
        }else ++it;
    }
    for(auto& read:completed) {
        std::vector<uint8_t> bytes;
        if(healthy_ && read.serial<=completed_ && read.alloc.mapped) {
            const auto* data=static_cast<const uint8_t*>(read.alloc.mapped);
            bytes.assign(data,data+4);
        }
        // Pending record is already removed; callbacks may schedule work.
        // A device-lost path reports an empty buffer, never fake pixels.
        if(read.buffer)vkDestroyBuffer(device_,read.buffer,nullptr);
        memory_.release(read.alloc);
        if(read.callback)read.callback(std::move(bytes));
    }
}

bool VulkanDevice::readTexturePixelAsync(TextureHandle texture,
                                         int x,int y,PixelReadFn callback) {
    if(!recording_ || inPass_ || !healthy_ || !callback ||
       pixelReads_.size()>=32u || x<0 || y<0)return false;
    const VTexture* image=textures_.get(texture.id);
    if(!image || !image->renderTarget || image->compressed ||
       image->depth || image->format!=PixelFormat::RGBA8 ||
       image->levels!=1 || x>=image->width || y>=image->height)
        return false;
    VkBuffer staging=VK_NULL_HANDLE;
    Allocation alloc;
    if(!createBufferObject(4,VK_BUFFER_USAGE_TRANSFER_DST_BIT,true,
                           staging,alloc))return false;
    if(!staging || !alloc.mapped) {
        if(staging)vkDestroyBuffer(device_,staging,nullptr);
        memory_.release(alloc);
        return false;
    }
    VkCommandBuffer cb=slots_[size_t(slot_)].main;
    barrierImage(cb,image->image,false,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,1u,0u);
    VkBufferImageCopy copy{};
    copy.bufferOffset=0;
    copy.bufferRowLength=0;
    copy.bufferImageHeight=0;
    copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    // Vulkan's current pass uses a bottom-left-oriented viewport, matching
    // the legacy GL rendering contract. Public readback pixels are top-left.
    copy.imageOffset={x,image->height-1-y,0};
    copy.imageExtent={1,1,1};
    vkCmdCopyImageToBuffer(cb,image->image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging,1,&copy);
    auto visibility=vkStruct<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    visibility.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    visibility.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,0,1,&visibility,
                         0,nullptr,0,nullptr);
    barrierImage(cb,image->image,false,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,1u,0u);
    pixelReads_.push_back({staging,alloc,serial_,std::move(callback)});
    return true;
}

void VulkanDevice::beginFrame(int w, int h) { (void)beginFrameInternal(w,h,false); }
bool VulkanDevice::beginOffscreenFrame() {
    if(!supportsOffscreenFrames()||recording_||inPass_)return false;
    return beginFrameInternal(fbW_,fbH_,true);
}
bool VulkanDevice::beginFrameInternal(int w,int h,bool offscreen) {
    if(!device_||!healthy_||recording_)return false;
    offscreenFrame_=offscreen;
    if(!offscreen){fbW_=w;fbH_=h;}
    deliverTextureReads();
    deliverPixelReads(); // previous frame-slot fence proved completion
    FrameSlot& s = slots_[size_t(slot_)];
    auto bi = vkStruct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if(vkBeginCommandBuffer(s.main,&bi)!=VK_SUCCESS){healthy_=false;offscreenFrame_=false;return false;}
    recording_ = true;
    s.scopeRecords.clear();s.scopeSubmitted=false;
    if(s.scopeTiming)vkCmdResetQueryPool(s.main,s.scopeTiming,0,ScopeTimingFrame::queryCount);
    s.timingCount=0;s.timingLabels.clear();
    s.frameTimingTags.clear();s.frameTimingSubmitted=false;s.frameTimingStarted=false;
    if(scopeTimestampBits_){   // start of the whole-frame timer (one timestamp; the end only when timeGpuFrame asked)
        if(!s.frameTiming){
            auto qi=vkStruct<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
            qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=2;
            if(vkCreateQueryPool(device_,&qi,nullptr,&s.frameTiming)!=VK_SUCCESS)s.frameTiming=VK_NULL_HANDLE;
        }
        if(s.frameTiming){
            vkCmdResetQueryPool(s.main,s.frameTiming,0,2);
            vkCmdWriteTimestamp(s.main,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,s.frameTiming,0);
            s.frameTimingStarted=true;
        }
    }
    if (!offscreen && s.timing) {
        vkCmdResetQueryPool(s.main, s.timing, 0, 128);
        s.timingCount = 0;
        s.timingLabels.clear();
        timingPassIndex_ = 0;
        timestamp("", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
    uniformOffsets_.fill(0);
    descriptorsDirty_ = true;
    if(!offscreen)ensureBackBuffer(std::max(1,w),std::max(1,h));
    swapAcquired_ = false;
    if (!offscreen && surface_ && w > 0 && h > 0) {
        if (w != swapForW_ || h != swapForH_) swapDirty_ = true;   // resized: the driver may not report it (X11)
        if (swapDirty_ || !swapchain_) { swapForW_ = w; swapForH_ = h; createSwapchain(); }
        for (int attempt = 0; swapchain_ && attempt < 2; ++attempt) {
            const VkResult r = aiverse::pulse::timed(aiverse::pulse::Phase::Drawable, [&] { return vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, s.acquired, VK_NULL_HANDLE, &swapIndex_); });
            if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) { swapAcquired_ = true; if (r == VK_SUBOPTIMAL_KHR && swapchainChanged()) swapDirty_ = true; break; }
            if (r != VK_ERROR_OUT_OF_DATE_KHR || !createSwapchain()) break;
        }
    }
    return true;
}

bool VulkanDevice::ensureRotatePipeline() {
    if (rotPipe_) return true;
    if (rotFailed_) return false;
    static const char* kRotate = R"(#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1, rgba8) uniform writeonly image2D dst;
layout(push_constant) uniform Push { int mode; } push;
void main() {
    ivec2 size = imageSize(dst);
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= size.x || p.y >= size.y) return;
    vec2 xy = (vec2(p) + 0.5) / vec2(size);
    // Swapchain pixel -> logical (landscape) screen -> bottom-up back buffer.
    vec2 s = push.mode == 1 ? vec2(xy.y, xy.x) : vec2(1.0 - xy.y, 1.0 - xy.x);
    imageStore(dst, p, textureLod(src, s, 0.0));
})";
    std::vector<uint32_t> spv;
    std::string err;
    if (!compileComputeProgram(std::string(kRotate), spv, &err)) {
        std::fprintf(stderr, "[gfx] Vulkan: pre-rotation shader failed: %s\n", err.c_str());
        rotFailed_ = true;
        return false;
    }
    VkDescriptorSetLayoutBinding b[2]{};
    b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    auto li = vkStruct<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    li.bindingCount = 2; li.pBindings = b;
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    auto pli = vkStruct<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}};
    auto poi = vkStruct<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    poi.maxSets = 2; poi.poolSizeCount = 2; poi.pPoolSizes = sizes;
    auto si = vkStruct<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.f;
    const VkShaderModule module = createModule(spv);
    bool ok = module != VK_NULL_HANDLE &&
        vkCreateDescriptorSetLayout(device_, &li, nullptr, &rotLayout_) == VK_SUCCESS;
    if (ok) {
        pli.setLayoutCount = 1; pli.pSetLayouts = &rotLayout_;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pr;
        ok = vkCreatePipelineLayout(device_, &pli, nullptr, &rotPipeLayout_) == VK_SUCCESS;
    }
    if (ok) {
        auto ci = vkStruct<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        ci.stage = vkStruct<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = rotPipeLayout_;
        ok = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &rotPipe_) == VK_SUCCESS;
    }
    if (module) vkDestroyShaderModule(device_, module, nullptr);
    ok = ok && vkCreateDescriptorPool(device_, &poi, nullptr, &rotPool_) == VK_SUCCESS &&
         vkCreateSampler(device_, &si, nullptr, &rotSampler_) == VK_SUCCESS;
    if (ok) {
        VkDescriptorSetLayout layouts[2] = {rotLayout_, rotLayout_};
        auto ai = vkStruct<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ai.descriptorPool = rotPool_; ai.descriptorSetCount = 2; ai.pSetLayouts = layouts;
        ok = vkAllocateDescriptorSets(device_, &ai, rotSets_) == VK_SUCCESS;
    }
    if (!ok) {
        std::fprintf(stderr, "[gfx] Vulkan: pre-rotation pipeline unavailable, compositor rotates\n");
        rotFailed_ = true;
        if (rotPipe_) { vkDestroyPipeline(device_, rotPipe_, nullptr); rotPipe_ = VK_NULL_HANDLE; }
        return false;
    }
    return true;
}

void VulkanDevice::present() {
    timestamp("~", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);   // end of the last pass's work
    struct Stamp { VulkanDevice* d; ~Stamp() { d->timestamp(d->rotatePresent_ ? "present-rotate" : "present-blit", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); } } stamp{this};
    VkCommandBuffer cb = slots_[size_t(slot_)].main;
    VkImage dst = swapImages_[swapIndex_];
    if (rotatePresent_ && swapIndex_ < swapViews_.size() && swapViews_[swapIndex_] && ensureRotatePipeline()) {
        // The back buffer's writes become visible to the compute read.
        barrierImage(cb, back_.image, false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        barrierImage(cb, dst, false, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        const VkDescriptorSet set = rotSets_[size_t(slot_) % 2];
        VkDescriptorImageInfo srcInfo{rotSampler_, back_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dstInfo{VK_NULL_HANDLE, swapViews_[swapIndex_], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2]{};
        for (int k = 0; k < 2; ++k) {
            w[k] = vkStruct<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            w[k].dstSet = set; w[k].dstBinding = uint32_t(k); w[k].descriptorCount = 1;
        }
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[0].pImageInfo = &srcInfo;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[1].pImageInfo = &dstInfo;
        vkUpdateDescriptorSets(device_, 2, w, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rotPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rotPipeLayout_, 0, 1, &set, 0, nullptr);
        const int32_t mode = rotatePresent_;
        vkCmdPushConstants(cb, rotPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &mode);
        vkCmdDispatch(cb, (swapExtent_.width + 7) / 8, (swapExtent_.height + 7) / 8, 1);
        barrierImage(cb, dst, false, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        return;
    }
    barrierImage(cb, back_.image, false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    barrierImage(cb, dst, false, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstSubresource = blit.srcSubresource;
    blit.srcOffsets[1] = {back_.width, back_.height, 1};
    // the back buffer is bottom-up (GL): its last row is the top of the screen
    blit.dstOffsets[0] = {0, int32_t(swapExtent_.height), 0};
    blit.dstOffsets[1] = {int32_t(swapExtent_.width), 0, 1};
    const bool same = uint32_t(back_.width) == swapExtent_.width && uint32_t(back_.height) == swapExtent_.height;
    vkCmdBlitImage(cb, back_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                   same ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    barrierImage(cb, dst, false, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    barrierImage(cb, back_.image, false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void VulkanDevice::timestamp(const std::string& label, VkPipelineStageFlagBits stage) {
    FrameSlot& s = slots_[size_t(slot_)];
    if (!s.timing || !recording_ || offscreenFrame_ || s.timingCount >= 128) return;
    vkCmdWriteTimestamp(s.main, stage, s.timing, s.timingCount++);
    s.timingLabels.push_back(label);
}

// Each label's time is the GPU time from the previous stamp to its own.
void VulkanDevice::collectTiming(FrameSlot& s) {
    if (!s.timing || s.timingCount < 2) return;
    std::vector<uint64_t> v(s.timingCount);
    if (vkGetQueryPoolResults(device_, s.timing, 0, s.timingCount, v.size() * 8, v.data(), 8,
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) { s.timingCount = 0; return; }
    auto ms = [&](uint64_t a, uint64_t b) { return double((b - a) & timestampMask_) * timestampNs_ * 1e-6; };
    for (uint32_t i = 1; i < s.timingCount; ++i) {
        auto& acc = timingAcc_[s.timingLabels[i]];
        acc.first += ms(v[i - 1], v[i]);
        acc.second += 1;
    }
    timingFrameMs_ += ms(v[0], v[s.timingCount - 1]);
    s.timingCount = 0;
    if (++timingFrames_ < 120) return;
    std::string line;
    char buf[160];
    for (const auto& [label, acc] : timingAcc_) {
        std::snprintf(buf, sizeof buf, " %s=%.2fms/x%.1f", label.c_str(), acc.first / timingFrames_, double(acc.second) / timingFrames_);
        line += buf;
    }
    std::fprintf(stderr, "[vk-gpu] frames=%d gpuFrame=%.2fms%s\n", timingFrames_, timingFrameMs_ / timingFrames_, line.c_str());
    timingAcc_.clear();
    timingFrames_ = 0;
    timingFrameMs_ = 0.0;
}

bool VulkanDevice::beginGpuScope(uint64_t tag){
    if(!device_||!healthy_||!recording_||inPass_||activeComputeId_||!scopeTimestampBits_)return false;
    auto& s=slots_[size_t(slot_)];
    if(!tag||s.scopeRecords.active()||s.scopeRecords.count()>=ScopeTimingFrame::maxScopes)return false;
    if(!s.scopeTiming){
        auto qi=vkStruct<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=ScopeTimingFrame::queryCount;
        const auto result=vkCreateQueryPool(device_,&qi,nullptr,&s.scopeTiming);
        if(result!=VK_SUCCESS){s.scopeTiming=VK_NULL_HANDLE;if(result==VK_ERROR_DEVICE_LOST)healthy_=false;return false;}
        vkCmdResetQueryPool(s.main,s.scopeTiming,0,ScopeTimingFrame::queryCount);
    }
    uint32_t query=0;if(!s.scopeRecords.begin(tag,query))return false;
    // GPU timeline boundaries, not exclusive execution or CPU busy time.
    vkCmdWriteTimestamp(s.main,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,s.scopeTiming,query);
    return true;
}
void VulkanDevice::endGpuScope(){
    if(!recording_)return;
    auto& s=slots_[size_t(slot_)];
    if(!s.scopeRecords.active())return;
    if(!healthy_||inPass_||activeComputeId_){s.scopeRecords.abandonActive();return;}
    uint32_t query=0;if(s.scopeRecords.end(query))
        vkCmdWriteTimestamp(s.main,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,s.scopeTiming,query);
}
void VulkanDevice::collectScopeTiming(FrameSlot& s,bool completed){
    if(!s.scopeSubmitted)return;
    for(uint32_t i=0;i<s.scopeRecords.count();++i){
        const auto& record=s.scopeRecords.record(i);
        double ms=0;
        if(completed&&healthy_&&record.ended){
            uint64_t ticks[2]{};
            // No WAIT_BIT: the caller has already proved the frame fence.
            const auto result=vkGetQueryPoolResults(device_,s.scopeTiming,i*2,2,sizeof(ticks),ticks,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT);
            if(result==VK_SUCCESS)ms=scopeMilliseconds(ticks[0],ticks[1],scopeTimestampBits_,timestampNs_);
            else if(result==VK_ERROR_DEVICE_LOST)healthy_=false;
        }
        if(completedScopes_.size()>=128)completedScopes_.pop_front();
        completedScopes_.push_back({record.tag,ms,ms>0});
    }
    s.scopeSubmitted=false;s.scopeRecords.clear();
}
void VulkanDevice::pollScopeTimings(){
    for(auto& s:slots_)if(s.scopeSubmitted){
        if(!healthy_){collectScopeTiming(s,false);continue;}
        const auto result=vkGetFenceStatus(device_,s.fence);
        if(result==VK_SUCCESS)collectScopeTiming(s,true);
        else if(result!=VK_NOT_READY){healthy_=false;collectScopeTiming(s,false);}
    }
}
bool VulkanDevice::timeGpuFrame(uint64_t tag){
    if(!device_||!healthy_||!recording_)return false;
    auto& s=slots_[size_t(slot_)];
    if(!s.frameTimingStarted||s.frameTimingTags.size()>=64)return false;
    s.frameTimingTags.push_back(tag);
    return true;
}
void VulkanDevice::collectFrameTiming(FrameSlot& s,bool completed){
    if(!s.frameTimingSubmitted)return;
    double ms=0;
    if(completed&&healthy_){
        uint64_t ticks[2]{};
        const auto result=vkGetQueryPoolResults(device_,s.frameTiming,0,2,sizeof(ticks),ticks,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT);
        if(result==VK_SUCCESS)ms=scopeMilliseconds(ticks[0],ticks[1],scopeTimestampBits_,timestampNs_);
        else if(result==VK_ERROR_DEVICE_LOST)healthy_=false;
    }
    for(uint64_t tag:s.frameTimingTags){
        if(completedFrameTimings_.size()>=128)completedFrameTimings_.pop_front();
        completedFrameTimings_.push_back({tag,ms,ms>0});
    }
    s.frameTimingSubmitted=false;s.frameTimingTags.clear();
}
std::vector<Device::GpuTiming> VulkanDevice::takeGpuTimings(){
    if(device_)for(auto& s:slots_)if(s.frameTimingSubmitted){
        if(!healthy_){collectFrameTiming(s,false);continue;}
        const auto result=vkGetFenceStatus(device_,s.fence);
        if(result==VK_SUCCESS)collectFrameTiming(s,true);
        else if(result!=VK_NOT_READY){healthy_=false;collectFrameTiming(s,false);}
    }
    std::vector<GpuTiming> result(completedFrameTimings_.begin(),completedFrameTimings_.end());
    completedFrameTimings_.clear();return result;
}
std::vector<Device::GpuTiming> VulkanDevice::takeGpuScopeTimings(){
    if(device_)pollScopeTimings();
    std::vector<GpuTiming> result(completedScopes_.begin(),completedScopes_.end());
    completedScopes_.clear();return result;
}

void VulkanDevice::endFrame() {
    if (!recording_) return;
    if (inPass_) endPass();
    FrameSlot& s = slots_[size_t(slot_)];
    // Unbalanced scopes are invalid, never silently extended to present.
    s.scopeRecords.abandonActive();
    if (swapAcquired_) present();
    VkBuffer readback = VK_NULL_HANDLE;
    Allocation readAlloc;
    const int cw = back_.width, ch = back_.height;
    if (!offscreenFrame_ && capture_ && cw>0 && ch>0 && back_.image) {
        createBufferObject(size_t(cw) * size_t(ch) * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, readback, readAlloc);
    }
    if (capture_ && readback && readAlloc.mapped) {
        barrierImage(s.main, back_.image, false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {uint32_t(cw), uint32_t(ch), 1};
        vkCmdCopyImageToBuffer(s.main, back_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &c);
        barrierImage(s.main, back_.image, false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    VkCommandBuffer cbs[2];
    uint32_t count = 0;
    if (s.preRecording) { vkEndCommandBuffer(s.pre); cbs[count++] = s.pre; s.preRecording = false; }
    if (s.frameTimingStarted && !s.frameTimingTags.empty())
        vkCmdWriteTimestamp(s.main, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.frameTiming, 1);
    else s.frameTimingTags.clear();
    vkEndCommandBuffer(s.main);
    cbs[count++] = s.main;
    recording_ = false;
    auto si = vkStruct<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    // present() writes the swapchain image with a blit, or a compute pass when pre-rotating
    const VkPipelineStageFlags waitStage = rotatePresent_ ? VkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)
                                                          : VkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT);
    if (swapAcquired_) {
        si.waitSemaphoreCount = 1; si.pWaitSemaphores = &s.acquired; si.pWaitDstStageMask = &waitStage;
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &swapRendered_[swapIndex_];
    }
    si.commandBufferCount = count;
    si.pCommandBuffers = cbs;
    vkResetFences(device_, 1, &s.fence);
    const VkResult submitResult=vkQueueSubmit(queue_, 1, &si, s.fence);
    s.scopeSubmitted=s.scopeRecords.count()!=0;
    s.frameTimingSubmitted=!s.frameTimingTags.empty();
    if(submitResult!=VK_SUCCESS){
        healthy_=false;swapAcquired_=false;collectScopeTiming(s,false);collectFrameTiming(s,false);
        if(readback)vkDestroyBuffer(device_,readback,nullptr);
        memory_.release(readAlloc);
        if(capture_){auto fn=std::move(capture_);capture_=nullptr;fn(0,0,{});}
        return; // Fence was reset but no submission can signal it.
    }
    s.serial = serial_;
    if (swapAcquired_) {
        auto pi = vkStruct<VkPresentInfoKHR>(VK_STRUCTURE_TYPE_PRESENT_INFO_KHR);
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &swapRendered_[swapIndex_];
        pi.swapchainCount = 1; pi.pSwapchains = &swapchain_; pi.pImageIndices = &swapIndex_;
        const VkResult r = aiverse::pulse::timed(aiverse::pulse::Phase::Present, [&] { return vkQueuePresentKHR(queue_, &pi); });
        if (r == VK_ERROR_OUT_OF_DATE_KHR || (r == VK_SUBOPTIMAL_KHR && swapchainChanged())) swapDirty_ = true;
        swapAcquired_ = false;
    }
    if (!offscreenFrame_ && capture_) {
        const VkResult waitResult=readAlloc.mapped?vkWaitForFences(device_, 1, &s.fence, VK_TRUE, gpuWaitTimeoutNs()):VK_INCOMPLETE;
        const bool captureOk=submitResult==VK_SUCCESS&&waitResult==VK_SUCCESS&&readAlloc.mapped;
        // A refused frame capture is reported (stderr reaches logcat on Android); callers only see an empty image.
        if(!captureOk)std::fprintf(stderr,"[vulkan] frame capture failed: %s (back buffer %dx%d, fence %d)\n",
                                   !back_.image?"no back buffer":!readback?"readback buffer not created":
                                   !readAlloc.mapped?"readback memory not host-mapped":"fence wait failed",
                                   cw,ch,int(waitResult));
        std::vector<uint8_t> px(captureOk?size_t(cw)*size_t(ch)*4:0);
        const size_t row = size_t(cw) * 4;
        const auto* src = static_cast<const uint8_t*>(readAlloc.mapped);
        if(captureOk)for (int y = 0; y < ch; ++y) std::memcpy(px.data() + size_t(y) * row, src + size_t(ch - 1 - y) * row, row);   // top-down
        if(readback)vkDestroyBuffer(device_, readback, nullptr);
        memory_.release(readAlloc);
        auto fn = std::move(capture_);
        capture_ = nullptr;
        fn(captureOk?cw:0, captureOk?ch:0, std::move(px));
    }
    offscreenFrame_=false;
    ++serial_;
    slot_ = (slot_ + 1) % kFramesInFlight;
    prepareSlot();
}

} // namespace aiverse::gfx::vk

namespace aiverse::gfx {

namespace {
// Per-user cache folder for windowed desktop devices (the first launch compiles every GLSL program
// and builds every pipeline; later launches load both): AIVERSE_VK_CACHE_DIR (or "off"), else
// %LOCALAPPDATA%\AIVERSE\vk-cache on Windows, $XDG_CACHE_HOME/aiverse/vk-cache or ~/.cache/aiverse/vk-cache.
// The SPIR-V entries live in a sub-folder named after the shader translator build, so a changed
// translator never reads programs it did not write.
std::string defaultVulkanCacheDir() {
    if (const char* e = std::getenv("AIVERSE_VK_CACHE_DIR"); e && *e)
        return std::string(e) == "off" || std::string(e) == "0" ? std::string() : std::string(e);
#ifdef _WIN32
    if (const char* l = std::getenv("LOCALAPPDATA"); l && *l) return std::string(l) + "\\AIVERSE\\vk-cache";
#else
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) return std::string(x) + "/aiverse/vk-cache";
    if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.cache/aiverse/vk-cache";
#endif
    return {};
}
}

std::unique_ptr<Device> createVulkanDevice(const VulkanWindow& window, std::string* error) {
    auto d = std::make_unique<vk::VulkanDevice>();
    std::string cacheDir = window.shaderCacheDir;
    const bool desktopDefault = cacheDir.empty() && window.kind != VulkanWindow::Kind::None &&
                                window.kind != VulkanWindow::Kind::Android;
    if (desktopDefault) cacheDir = defaultVulkanCacheDir();
    if (!cacheDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cacheDir, ec);
        if (ec) cacheDir.clear();
    }
    if (!cacheDir.empty()) {
        d->setPipelineCacheDirectory(cacheDir);
        vk::setShaderCacheDir(desktopDefault ? cacheDir + "/spv-" + vk::shaderTranslatorBuildId() : cacheDir);
    }
    std::string err;
    if (!d->init(window, err)) { if (error) *error = err; return nullptr; }
    return d;
}

bool vulkanSetWindow(Device& device, const VulkanWindow* window) {
    if (device.info().backend != Backend::Vulkan) return false;
    return static_cast<vk::VulkanDevice&>(device).setWindow(window);
}

} // namespace aiverse::gfx
