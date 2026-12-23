// Entry point of the game client (AiverseGame): command line, window settings, splash -> GameClient.
// The client itself (GameClient*.cpp, Client*.cpp) is also hosted by the editor's Game window.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <string>
#include <utility>

#include "engine/platform/GraphicsSettings.h"
#include "engine/platform/WindowSettings.h"
#include "ClientMods.h"
#include "ClientSplash.h"
#include "HostBoot.h"
#include "engine/platform/ContentRoot.h"
#include "engine/platform/EngineDir.h"
#include "GameClient.h"
#if !defined(NDEBUG) || defined(AIVERSE_MARKUP_RELEASE)
#include "MarkupDebugHost.h"
#if defined(__EMSCRIPTEN__) && AIVERSE_NATIVE_HOT_RELOAD
#include "engine/game/NativeHotReload.h"
#endif
#endif

using namespace aiverse;
using platform::Event;

namespace aiverse::client {
GameClient* g_client = nullptr;
}

#if defined(_WIN32)
// Dual-GPU laptops: ask the NVIDIA Optimus and AMD PowerXpress drivers to run the game on the discrete GPU.
// Windows gives every API (GL included) the integrated GPU otherwise. The drivers look these up by name
// in the executable's export table.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma comment(lib, "advapi32.lib")
#include <filesystem>

namespace {
// Some NVIDIA driver installs do not register their Vulkan driver with Windows (no VulkanDriverName on the display
// adapter), so the Vulkan loader sees only the integrated GPU. When the driver file nv-vk64.json sits next to the
// adapter's OpenGL driver, hand it to the loader for this process (VK_ADD_DRIVER_FILES). Nothing is changed when the
// user already set a Vulkan driver variable or the driver is registered.
std::wstring registryString(HKEY key, const wchar_t* name, bool* present = nullptr) {
    DWORD type = 0, bytes = 0;
    const bool found = RegQueryValueExW(key, name, nullptr, &type, nullptr, &bytes) == ERROR_SUCCESS;
    if (present) *present = found;
    if (!found || (type != REG_SZ && type != REG_MULTI_SZ && type != REG_EXPAND_SZ) || bytes == 0) return {};
    std::wstring value(bytes / sizeof(wchar_t) + 1, L'\0');
    if (RegQueryValueExW(key, name, nullptr, nullptr, reinterpret_cast<BYTE*>(value.data()), &bytes) != ERROR_SUCCESS)
        return {};
    value.resize(wcslen(value.c_str()));   // first string of a REG_MULTI_SZ
    return value;
}
void addUnregisteredNvidiaVulkanDriver() {
    for (const char* name : {"VK_ADD_DRIVER_FILES", "VK_DRIVER_FILES", "VK_ICD_FILENAMES"})
        if (const char* v = std::getenv(name); v && *v) return;
    HKEY adapters = nullptr;
    const wchar_t* classKey = L"SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, classKey, 0, KEY_READ, &adapters) != ERROR_SUCCESS) return;
    wchar_t sub[256];
    for (DWORD index = 0;; ++index) {
        DWORD length = 256;
        if (RegEnumKeyExW(adapters, index, sub, &length, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) break;
        HKEY adapter = nullptr;
        if (RegOpenKeyExW(adapters, sub, 0, KEY_READ, &adapter) != ERROR_SUCCESS) continue;
        bool registered = false;
        const std::wstring desc = registryString(adapter, L"DriverDesc");
        registryString(adapter, L"VulkanDriverName", &registered);
        const std::wstring gl = registryString(adapter, L"OpenGLDriverName");
        RegCloseKey(adapter);
        if (desc.find(L"NVIDIA") == std::wstring::npos || registered || gl.empty()) continue;
        std::error_code error;
        const std::filesystem::path driver = std::filesystem::path(gl).parent_path() / L"nv-vk64.json";
        if (!std::filesystem::exists(driver, error)) continue;
        if (_wputenv_s(L"VK_ADD_DRIVER_FILES", driver.c_str()) == 0)
            std::fprintf(stderr, "Vulkan: using the unregistered NVIDIA driver for this run\n");
        break;
    }
    RegCloseKey(adapters);
}
}
#endif

#if defined(AIVERSE_CLIENT_ACTOR)
int actorClientMain(int argc, char** argv);   // apps/actor/client.cpp
#endif
#if defined(AIVERSE_CLIENT_VOXEL)
int voxelClientMain(int argc, char** argv);   // games/voxel-sandbox/apps/client.cpp
#endif

namespace {
// The project's game.json "module": --project DIR, else the content root.
std::string projectModule(const std::string& project) {
    std::string text;
    if (!project.empty()) {
        std::ifstream file(project + "/game.json");
        std::stringstream contents;
        contents << file.rdbuf();
        text = contents.str();
    } else if (!platform::readContentFile("game.json", text)) return "";
    try { return Json::parse(text).getStr("module", ""); } catch (const std::exception&) { return ""; }
}
}

// A packaged game's own content, known before platform::run() so the module can be read from it.
void usePackagedContent(const char* argv0) {
#if defined(__EMSCRIPTEN__)
    (void)argv0;
    platform::setContentRoot("/content");
#elif defined(_WIN32) || defined(__linux__)
    if (std::getenv("AIVERSE_CONTENT")) return;
    const std::filesystem::path content = platform::hostExecutablePath(argv0).parent_path() / "content";
    std::error_code ec;
    if (std::filesystem::exists(content / "content.rpak", ec) || std::filesystem::exists(content / "game.json", ec))
        platform::setContentRoot(content.string());
#else
    (void)argv0;
#endif
}

int aiverseMain(int argc, char** argv) {
    using namespace aiverse::client;
#if defined(_WIN32)
    addUnregisteredNvidiaVulkanDriver();   // before any Vulkan instance exists
#endif
    // One client for every project: the project's data picks the host, not the executable.
    std::string project;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--project") project = argv[++i];
    if (project.empty()) usePackagedContent(argv[0]);
    const std::string module = projectModule(project);
#if defined(AIVERSE_CLIENT_ACTOR)
    if (module == "actor") return actorClientMain(argc, argv);
#elif defined(AIVERSE_GAME_NO_ACTOR_SYSTEMS)
    if (module == "actor") {
        std::fprintf(stderr, "Actor systems are not in this build; add actor-systems to packaging.engineModules\n");
        return 1;
    }
#endif
#if defined(AIVERSE_CLIENT_VOXEL)
    if (module == "voxel") return voxelClientMain(argc, argv);
#elif defined(AIVERSE_GAME_NO_VOXEL_SYSTEMS)
    if (module == "voxel") {
        std::fprintf(stderr, "Voxel systems are not in this build; add voxel-systems to packaging.engineModules\n");
        return 1;
    }
#endif
    // The desktop platform resolves its content root during run(), before window configuration.
    if (!project.empty()) {
#ifdef _WIN32
        const int error = _putenv_s("AIVERSE_CONTENT", project.c_str());
#else
        const int error = setenv("AIVERSE_CONTENT", project.c_str(), 1);
#endif
        if (error) { std::fprintf(stderr, "Could not select the project content directory\n"); return 1; }
    }
#if defined(AIVERSE_SOURCE_DIR)
    useEngineAssets(platform::resolveEngineDir(AIVERSE_SOURCE_DIR, argv[0]));   // the engine's loading screen art in dev runs on a project folder
#endif
    static GameClient client;
    static ClientBoot boot;   // splash / loading screen (ClientSplash.h)
    static size_t autostartMap = size_t(-1);
    static std::string pulseReplay;
    static bool replayFailed = false;
    g_client = &client;
    platform::AppConfig cfg;
    cfg.title = "AIVERSE";
    cfg.width = 1280; cfg.height = 760;
#ifdef AIVERSE_SPLASH_BACKGROUND   // aiversebuild: game.json splash.background, the window colour before the first frame
    cfg.clearColor[0] = float((AIVERSE_SPLASH_BACKGROUND >> 16) & 0xff) / 255.0f;
    cfg.clearColor[1] = float((AIVERSE_SPLASH_BACKGROUND >> 8) & 0xff) / 255.0f;
    cfg.clearColor[2] = float(AIVERSE_SPLASH_BACKGROUND & 0xff) / 255.0f;
#endif
    platform::AppCallbacks cb;
    cb.frame = [](gfx::Device& d, double dt) { boot.frame(d, dt); };
    if (const char* path = std::getenv("AIVERSE_PULSE_CAPTURE"); path && *path)
        cb.afterFrame = [](gfx::Device&) { client.pulseAfterFrame(); };
    cb.event = [](const Event& e) { boot.event(e); };
    cb.shutdown = [] { boot.shutdown(); };
#if !defined(NDEBUG) || defined(AIVERSE_MARKUP_RELEASE)
    // Packaged Debug uses the same standalone entry point. No Studio bridge
    // or development machine connection is necessary.
    static MarkupDebugHost markup;
    static gfx::Device* markupDevice=nullptr;
    markup.bind({
        [] {return !boot.booting() && g_client->markupCanControl();},
        [] {return g_client->markupPaused();},
        [](bool paused) {return g_client->setMarkupPaused(paused);},
        []() -> std::optional<std::uint64_t> {
            if (const auto* sim=g_client->simulation()) return std::uint64_t(sim->tick());
            return {};
        },
        [] {Event clear;clear.type=platform::EventType::FocusLost;g_client->event(clear);},
        [] {Event focus;focus.type=platform::EventType::FocusGained;g_client->event(focus);},
        []() -> std::optional<std::uint64_t> { return g_client->hostCanControl() ? std::optional<std::uint64_t>(g_client->hostMapIndex()) : std::nullopt; },
        [] { return g_client->takeMarkupContext(); },
        [] { return g_client->takeMarkupOpaqueCapture(); },
        [] { return g_client->canRenderPausedPresentation(); },
        [] { return g_client->pausedPresentationFault(); },
        {} // MARKUP owns and guards its own LivePatch session.
        ,[] { return g_client->markupReproPoint(); }
        ,[]() -> std::optional<aiverse::markup::PerfFrame> { return g_client->markupPerfSnapshot(); }
        ,[](const std::filesystem::path& dir,const aiverse::markup::ReproPoint& at,std::string& error) {
            return g_client->writeMarkupRepro(dir,at,error);
        }
#if defined(AIVERSE_BRIDGE_ORIGIN)
        ,[](aiverse::livepatch::Kind kind) {return g_client->makeLivePatchMaterialAdapter(kind);}
        ,[](const aiverse::markup::Annotation& a,const aiverse::markup::SceneContext* scene) {
            return g_client->livePatchMaterialContext(a,scene);
        }
        ,[](std::optional<std::uint64_t> target) -> std::optional<aiverse::markup::EditSchema> {
            // Read model of the running simulation's registered LivePatch
            // Object readers and writers. Keep the complete ECS generation.
            const auto* sim=g_client->simulation();
            if(!sim)return std::nullopt;
            const aiverse::Entity entity=target?aiverse::Entity{std::uint32_t(*target),std::uint32_t(*target>>32)}:aiverse::Entity{};
            if(target&&!sim->world().alive(entity))return std::nullopt;
            aiverse::markup::EditSchema schema;
            for(const auto& f:sim->liveEditFields()) {
                if(!aiverse::markup::editName(f.component)||!aiverse::markup::editName(f.field))continue;
                aiverse::markup::EditableField field{f.component,f.field,f.title,
                    f.kind==aiverse::LiveEditValue::Integer?aiverse::markup::FieldKind::Integer:
                    f.kind==aiverse::LiveEditValue::Vec3?aiverse::markup::FieldKind::Vec3:aiverse::markup::FieldKind::Number};
                std::vector<std::int64_t> raw;
                if(target&&f.read&&f.read(*sim,entity,raw)&&raw.size()==aiverse::liveEditArity(f.kind)) {
                    std::array<double,3> value{};
                    for(std::size_t i=0;i<raw.size();++i)
                        value[i]=f.kind==aiverse::LiveEditValue::Integer?double(raw[i]):aiverse::fromQ16(raw[i]).toDouble();
                    field.current=aiverse::markup::checkedFieldValue(field.kind,std::span<const double>(value.data(),raw.size()));
                }
                schema.fields.push_back(std::move(field));
            }
            schema.spawn=sim->liveEditCanSpawn();schema.remove=sim->liveEditCanRemove();
            return schema;
        }
        ,[](const aiverse::livepatch::Envelope& e,const std::vector<std::uint8_t>& payload,std::string& why) {
            return g_client->livePatchRelaunchBundle(e,payload,AIVERSE_BRIDGE_BUILD,AIVERSE_BRIDGE_PROJECT,why);
        }
#endif
        ,[] { return g_client->takeMarkupUiCoverage(); }
        ,[] { return g_client->takeMarkupReactiveCoverage(); }
        ,[] { return g_client->takeMarkupPostExecution(); }
        ,[] { return g_client->markupCameraAvailable(); }
        ,[] { return g_client->markupCameraSnapshot(); }
        ,[](float panX,float panY,float zoom,float focusX,float focusY) {
            return g_client->markupCameraNavigate(panX,panY,zoom,focusX,focusY);
        }
        ,[] { return g_client->livePatchLogicContext(); }
        ,[] { return g_client->simulation(); }
        ,[]() -> const i18n::Localization& { return g_client->markupLanguage(); }
    });
#if defined(AIVERSE_BRIDGE_ORIGIN) && defined(__EMSCRIPTEN__) && AIVERSE_NATIVE_HOT_RELOAD
    // livepatch-web-code: a browser has no build folder; the module of a code:<id> proposal comes from the bridge by
    // hash into the in-memory module folder the code: target scans (GameClientLivePatch.cpp).
    markup.setCodeSink([](const std::string& id,const std::string& sha,const std::string& bytes,std::string* why) {
        return aiverse::game::stageNativeCode(aiverse::game::nativeCodeFolder(),id,sha,bytes,why);
    });
#endif
    markup.setPauseAsync([] { return g_client && g_client->markupPauseAsync(); });   // network match: pause for everyone
    markup.setPatchAccepted([] { if (g_client) g_client->markupPatchAccepted(); });
    cb.frame = [](gfx::Device& d,double dt) {
        markupDevice=&d;
        // Metal can acquire the drawable as late as the first screen pass.
        // Restore the UI policy after submission, including cancellation.
        static bool preparingReadback=false;
        struct RestoreReadback {
            gfx::Device& device;
            bool prepared;
            ~RestoreReadback() {
                if(prepared)device.setScreenReadable(g_client&&g_client->markupUiReadsScreen());
            }
        } readback{d,std::exchange(preparingReadback,false)};
#if defined(AIVERSE_BRIDGE_ORIGIN)
        if(g_client)g_client->setLivePatchBuild(AIVERSE_BRIDGE_BUILD);
#endif
        if (markup.frame(d,dt)) {
            if (g_client) g_client->markupNetKeepAlive();   // network match: pings and pause messages go on
        } else {
            if((markup.wantsCapture()||markup.refreshRequested())&&!readback.prepared&&
               d.info().backend==gfx::Backend::Metal&&!g_client->markupUiReadsScreen()) {
                // Wait for a copyable drawable before submitting the single
                // paused frame. Leave its scene, UI and image on one serial.
                d.setScreenReadable(true);
                preparingReadback=true;
                gfx::PassDesc pass;
                d.beginPass(pass);d.endPass();
                g_client->markupNetKeepAlive();
                return;
            }
            if(markup.refreshRequested()) {
                const bool verified=g_client->renderPausedPresentation(d);
                markup.afterRefreshFrame(d,verified);
                // On an invariant failure do not issue a second pass over an
                // unknown encoder state. The original annotation remains.
                return;
            }
            if(markup.wantsCapture()) g_client->requestMarkupContext(markup.captureEpoch());
            boot.frame(d,dt);
            markup.afterGameFrame(d);
        }
    };
    cb.event = [](const Event& e) {
        if (!markup.event(e)) boot.event(e);
    };
    cb.shutdown = [] {
        if (markupDevice) markup.shutdown(*markupDevice);
        boot.shutdown();
    };
#endif
    // --howto: open "How to play"; --map N [--spectate]: jump straight into a match (CI screenshots, quick testing); --lang tag; --size WxH
    std::string previewScreen, previewParams, previewProfile, previewLua;
    static bool sizeFromArgs = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pulse-replay") {
#if defined(__EMSCRIPTEN__) || defined(__ANDROID__)
            return 2;
#else
            if (!pulseReplay.empty() || ++i >= argc || !*argv[i]) return 2;
            pulseReplay = argv[i];
            continue;
#endif
        }
        if (a == "--spectate") g_client->spectate();
        if (a == "--howto") g_client->showHowto();
        // --ui-screen name [--ui-params json] [--ui-profile json] [--ui-lua code]: one screen of the game (MCP ui_preview)
        if (a == "--ui-screen" && i + 1 < argc) previewScreen = argv[++i];
        if (a == "--ui-params" && i + 1 < argc) previewParams = argv[++i];
        if (a == "--ui-profile" && i + 1 < argc) previewProfile = argv[++i];
        if (a == "--ui-lua" && i + 1 < argc) previewLua = argv[++i];
        if (a == "--lang" && i + 1 < argc) g_client->forceLanguage(argv[++i]);
        // --size WxH: window size on desktops (e.g. 540x960 to look at a portrait game)
        if (a == "--size" && i + 1 < argc) {
            int w = 0, h = 0;
            if (std::sscanf(argv[++i], "%dx%d", &w, &h) == 2 && w > 0 && h > 0) { cfg.width = w; cfg.height = h; sizeFromArgs = true; }
        }
        if (a == "--map" && i + 1 < argc) autostartMap = size_t(std::stoul(argv[++i]));
        // --shader-warmup all|visible|after-first-frame (web URL ?shader-warmup=visible): overrides the build option
        if (a == "--shader-warmup" && i + 1 < argc) {
#ifdef _WIN32
            _putenv_s("AIVERSE_SHADER_WARMUP", argv[++i]);
#else
            setenv("AIVERSE_SHADER_WARMUP", argv[++i], 1);
#endif
        }
        // --adaptive-fake-ms <ms> (web URL ?adaptive-fake-ms=40): AIVERSE_ADAPTIVE_FAKE_MS, extra load the quality
        // governor sees on every frame (testing). tools/webgpu/record_pack.sh uses it to walk the whole quality ladder,
        // so the WGSL pack also holds the programs of the lower tiers a slow phone steps down to.
        if (a == "--adaptive-fake-ms" && i + 1 < argc) {
#ifdef _WIN32
            _putenv_s("AIVERSE_ADAPTIVE_FAKE_MS", argv[++i]);
#else
            setenv("AIVERSE_ADAPTIVE_FAKE_MS", argv[++i], 1);
#endif
        }
        // --gfx vulkan|gl: RHI backend on Windows, Linux, Android (game.json "graphics", GraphicsSettings.h)
        if (a == "--gfx" && i + 1 < argc) cfg.graphics = argv[++i];
    }
    if (!pulseReplay.empty() && (!cb.afterFrame || autostartMap == size_t(-1) || !previewScreen.empty()))
        return 2;
    if (!previewScreen.empty()) {   // Lua long strings: the JSON goes in verbatim
        auto lng = [](const std::string& t) { return "[==[" + t + "]==]"; };
        std::string code;
        if (!previewProfile.empty()) code += "profile.merge(assert(game.decode(" + lng(previewProfile) + ")))\n";
        code += "ui.preview(" + lng(previewScreen) + ", " + (previewParams.empty() ? std::string("{}") : "assert(game.decode(" + lng(previewParams) + "))") + ")\n";
        code += previewLua;
        g_client->previewScreen(code);
    }
    // AIVERSE_SPLASH=off: load in the init callback (old behaviour); full: the whole splash even with --map
    ClientBoot::Mode mode = autostartMap != size_t(-1) ? ClientBoot::Mode::LoadingOnly : ClientBoot::Mode::Full;
    if (const char* s = std::getenv("AIVERSE_SPLASH")) {
        if (std::string(s) == "off") mode = ClientBoot::Mode::Off;
        else if (std::string(s) == "full") mode = ClientBoot::Mode::Full;
    }
    if (!previewScreen.empty()) mode = ClientBoot::Mode::Off;   // previews show the screen at once
    // game.json "window": size and mode of the desktop window (WindowSettings.h). Screenshot / CI runs
    // (AIVERSE_EXIT_AFTER_FRAMES) and --size stay windowed at the asked size, so captures are the same on every machine.
    cb.configure = [](platform::AppConfig& c) {
        std::string text;
        if (!platform::readContentFile("game.json", text)) return;
        try {
            const Json game = Json::parse(text);
            platform::applyGraphicsSettings(c, game["graphics"], platform::name());
            const Json& window = game["window"];
            const bool capture = std::getenv("AIVERSE_EXIT_AFTER_FRAMES") != nullptr;
            platform::applyWindowSettings(c, window, platform::name(), sizeFromArgs || capture);
            if (capture || sizeFromArgs) c.windowMode = platform::AppConfig::WindowMode::Windowed;
        } catch (const std::exception&) {}   // a broken game.json is reported by the game itself later
    };
    cb.init = [mode](gfx::Device& d) {
        activatePlayerMods();   // game.json "mods": content overlay before any game content loads (docs/mods.md)
        boot.init(d, *g_client, mode, [] {
            if (!pulseReplay.empty()) {
                if (!g_client->autostartPulseReplay(pulseReplay, autostartMap)) {
                    std::fprintf(stderr, "[pulse] cannot start the requested match replay\n");
                    replayFailed = true;
                    platform::requestQuit();
                }
            } else if (autostartMap != size_t(-1)) g_client->autostart(autostartMap);
        });
    };
    const int result = platform::run(cfg, cb);
    return replayFailed ? 2 : result;
}
