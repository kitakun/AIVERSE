#include "PlatformCommon.h"
#include "ContentRoot.h"
#include "ContentStream.h"
#include "PluginJson.h"
#include "Plugins.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>

#include "engine/core/Hash.h"
#include "engine/data/Json.h"
#include "engine/pack/ProtectedKey.h"
#include "ProtectedContent.h"
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif
#if !defined(__APPLE__) && !defined(_WIN32) && !defined(__ANDROID__) && !defined(__EMSCRIPTEN__)
#include <sys/wait.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace aiverse::platform {
#if defined(__ANDROID__) || (defined(__APPLE__) && TARGET_OS_IPHONE)
bool setPointerLock(bool) { return false; }
bool pointerLocked() { return false; }
bool setCursorImage(const uint8_t*, int, int, int, int) { return false; }
#endif


namespace detail {
State& state() { static State s; return s; }

CaptureRequest captureRequestFromEnv() {
    CaptureRequest c;
#if defined(_WIN32)
    // _wgetenv keeps non-ASCII paths intact; convert to UTF-8 like the rest of the engine
    auto get = [](const wchar_t* n) -> std::string {
        const wchar_t* v = _wgetenv(n);
        if (!v) return {};
        std::string s;
        for (; *v; ++v) {
            uint32_t ch = uint32_t(*v);
            if (ch >= 0xD800 && ch < 0xDC00 && v[1]) { ch = 0x10000 + ((ch - 0xD800) << 10) + (uint32_t(v[1]) - 0xDC00); ++v; }
            if (ch < 0x80) s += char(ch);
            else if (ch < 0x800) { s += char(0xC0 | (ch >> 6)); s += char(0x80 | (ch & 63)); }
            else if (ch < 0x10000) { s += char(0xE0 | (ch >> 12)); s += char(0x80 | ((ch >> 6) & 63)); s += char(0x80 | (ch & 63)); }
            else { s += char(0xF0 | (ch >> 18)); s += char(0x80 | ((ch >> 12) & 63)); s += char(0x80 | ((ch >> 6) & 63)); s += char(0x80 | (ch & 63)); }
        }
        return s;
    };
    c.path = get(L"AIVERSE_SCREENSHOT");
    c.frames = std::atol(get(L"AIVERSE_EXIT_AFTER_FRAMES").c_str());
#else
    if (const char* p = std::getenv("AIVERSE_SCREENSHOT")) c.path = p;
    if (const char* n = std::getenv("AIVERSE_EXIT_AFTER_FRAMES")) c.frames = std::atol(n);
#endif
    return c;
}

bool writePPM(const std::string& path, int w, int h, const unsigned char* rgba) {
    if (path.empty() || w <= 0 || h <= 0) return false;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << w << ' ' << h << "\n255\n";
    std::string row(size_t(w) * 3, '\0');
    for (int y = h - 1; y >= 0; --y) {
        const unsigned char* src = rgba + size_t(y) * size_t(w) * 4;
        for (int x = 0; x < w; ++x) { row[size_t(x) * 3] = char(src[x * 4]); row[size_t(x) * 3 + 1] = char(src[x * 4 + 1]); row[size_t(x) * 3 + 2] = char(src[x * 4 + 2]); }
        f.write(row.data(), std::streamsize(row.size()));
    }
    return bool(f);
}
} // namespace detail

using detail::state;

namespace {
HostedView* g_hosted = nullptr;
const std::string& contentRootFor() { return g_hosted && !g_hosted->contentRoot.empty() ? g_hosted->contentRoot : state().contentRoot; }
} // namespace
void setHostedView(HostedView* view) { g_hosted = view; }
HostedView* hostedView() { return g_hosted; }

float windowWidth() { return g_hosted ? g_hosted->width : state().winW; }
float windowHeight() { return g_hosted ? g_hosted->height : state().winH; }
int framebufferWidth() { return g_hosted ? g_hosted->fbWidth : state().fbW; }
int framebufferHeight() { return g_hosted ? g_hosted->fbHeight : state().fbH; }
float dpiScale() { return g_hosted ? g_hosted->scale : state().scale; }
bool isTouchDevice() { return g_hosted ? g_hosted->touch : state().touch; }
void requestQuit() { if (g_hosted) g_hosted->quitRequested = true; else state().quit = true; }
std::string contentRoot() { return contentRootFor(); }
void setContentRoot(const std::string& dir) { state().contentRoot = dir; }
std::string userDataDir() { return state().userDir; }

// ------------------------------------------------------------------ text input
void startTextInput(const TextInputArea& area) {
    auto& S = state();
    S.textArea = area;
    S.textInput = true;
    detail::showSoftKeyboard(true, area); // also when already active: the field may have moved
}
void stopTextInput() {
    auto& S = state();
    if (!S.textInput) return;
    S.textInput = false;
    detail::showSoftKeyboard(false, S.textArea);
}
bool textInputActive() { return state().textInput; }
Insets safeAreaInsets() {
    if (g_hosted) return g_hosted->safe;
    Insets in = state().safe; // + an ad banner, so the UI never ends up under it
    in.top += state().bannerTop;
    in.bottom += state().bannerBottom;
    return in;
}
#if !defined(__ANDROID__)
bool setRenderScaleFactor(float) { return false; }   // Platform.h: Android only for now
float renderScaleFactor() { return 1.0f; }
#endif
void setFullscreen(bool on) { if (!g_hosted) detail::applyFullscreen(on); }
bool isFullscreen() {
    if (g_hosted) return false;
#if defined(__ANDROID__) || (defined(__APPLE__) && TARGET_OS_IPHONE)
    return true;
#else
    return state().fullscreen;
#endif
}
#if !defined(__EMSCRIPTEN__)
void syncUserData() {} // files are written straight to disk
#endif
float softKeyboardHeight() { return state().keyboardH; }

namespace detail {
#if !defined(__ANDROID__) && !defined(__EMSCRIPTEN__) && !(defined(__APPLE__) && TARGET_OS_IPHONE)
void showSoftKeyboard(bool, const TextInputArea&) {} // desktop: the physical keyboard is always there
#endif

#if defined(__ANDROID__) || (defined(__APPLE__) && TARGET_OS_IPHONE)
void applyFullscreen(bool) {} // apps are always fullscreen
#endif

// ------------------------------------------------------------------ native plugins glue
namespace {
// Runs at load time of the runtime (all platforms): plugins read their config from game.json, and
// provider events "app.pause"/"app.resume" (an ad or a payment sheet covers the game) become
// FocusLost/FocusGained, which the game already handles (pause, mute).
struct PluginGlue {
    PluginGlue() {
        plugins::detail::setConfigLoader([] {
            std::string text;
            return readContentFile("game.json", text) ? text : std::string();
        });
        plugins::addListener("*", [](const std::string& ev, const std::string& data) {
            if (ev == "app.log") { std::fprintf(stderr, "[plugin] %s\n", data.c_str()); return; }
            if (ev == "app.banner") {
                auto v = plugins::json::parseOr(data);
                float h = float(v["height"].num());
                auto& S = state();
                (v["position"].str() == "top" ? S.bannerTop : S.bannerBottom) = h;
                Event e; e.type = EventType::Resized; dispatch(e);
                return;
            }
            if (ev != "app.pause" && ev != "app.resume") return;
            Event e; e.type = ev == "app.pause" ? EventType::FocusLost : EventType::FocusGained;
            dispatch(e);
        });
    }
} g_pluginGlue;
int g_pluginFrames = 0;
} // namespace

void requestOpenFile(const std::string& path) { if (!path.empty()) state().openFiles.push_back(path); }

void pluginFrame() {
    if (!state().openFiles.empty()) {
        std::vector<std::string> files;
        files.swap(state().openFiles);
        for (auto& f : files) { Event e; e.type = EventType::OpenFile; e.path = f; dispatch(e); }
    }
    plugins::pump();
    // a couple of frames in, the first screen is up and interactive (Yandex Games: LoadingAPI.ready)
    if (++g_pluginFrames == 3) plugins::detail::broadcast("lifecycle", "{\"event\":\"ready\"}");
}

void setSafeArea(const Insets& in) {
    auto& S = state();
    if (in.left == S.safe.left && in.top == S.safe.top && in.right == S.safe.right && in.bottom == S.safe.bottom) return;
    S.safe = in;
    Event e; e.type = EventType::Resized; dispatch(e);
}

void setKeyboardHeight(float h) {
    auto& S = state();
    if (h < 0) h = 0;
    if (h == S.keyboardH) return;
    S.keyboardH = h;
    Event e; e.type = EventType::KeyboardChanged; dispatch(e);
}

void textInputEndedByUser() {
    auto& S = state();
    if (!S.textInput) return;
    S.textInput = false;
    Event e; e.type = EventType::TextInputEnded; dispatch(e);
}

void dispatchKeyPress(Key k) {
    Event e; e.type = EventType::KeyDown; e.key = k; dispatch(e);
    e.type = EventType::KeyUp; dispatch(e);
}

void dispatchText(const std::string& s) {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const auto* end = p + s.size();
    while (p < end) {
        uint32_t cp = *p++;
        int extra = cp >= 0xF0 ? 3 : cp >= 0xE0 ? 2 : cp >= 0xC0 ? 1 : 0;
        if (extra) cp &= (0x3Fu >> extra);
        for (; extra > 0 && p < end && (*p & 0xC0) == 0x80; --extra) cp = (cp << 6) | (*p++ & 0x3Fu);
        if (extra) continue; // truncated sequence
        if (cp == '\n' || cp == '\r') dispatchKeyPress(Key::Enter);
        else if (cp == '\b') dispatchKeyPress(Key::Backspace);
        else if (cp == '\t') dispatchKeyPress(Key::Tab);
        else if (cp >= 32 && cp != 127) { Event e; e.type = EventType::Char; e.codepoint = cp; dispatch(e); }
    }
}
} // namespace detail

namespace {
std::mutex& protectMutex() { static std::mutex m; return m; }
ProtectionStatus& protectState() { static ProtectionStatus s; return s; }
// Logs a protection failure; on Web also hands it to the page (platform/web/shell.html shows it instead of
// "see the browser console" when the game then stops).
void reportProtectionError(const std::string& message) {
    std::fprintf(stderr, "[protect] %s\n", message.c_str());
#if defined(__EMSCRIPTEN__)
    EM_ASM({ Module.aiverseFatal = UTF8ToString($0); }, message.c_str());
#endif
}

// Online key: a grant cached on this device first (if the build allows it), then the key server.
bool activateServerKey(const pack::ServerConfig& cfg, pack::Key& key, std::string& error) {
    const std::string build = pack::toHex(cfg.build.data(), cfg.build.size());
    const std::filesystem::path cache = std::filesystem::path(state().userDir) / "protected" / (build + ".grant");
    pack::ServerGrant grant;
    if (cfg.cache) {
        std::ifstream in(cache, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string ignored;
        if (!text.empty() && pack::parseGrant(text, cfg.build, grant, &ignored) && pack::unlockGrant(cfg, grant, key, &ignored))
            return true;
    }
    std::fprintf(stderr, "[protect] activating this build with the key server\n");
    if (!pack::fetchServerGrant(cfg, "", 15000, grant, &error)) return false;
    if (!pack::unlockGrant(cfg, grant, key, &error)) { pack::forgetWebGrant(cfg); return false; }
    if (cfg.cache) {
        std::error_code ec;
        std::filesystem::create_directories(cache.parent_path(), ec);
        std::ofstream out(cache, std::ios::binary | std::ios::trunc);
        out << pack::grantJson(cfg.build, grant);
        if (!out) std::fprintf(stderr, "[protect] could not keep the activation on this device\n");
        else syncUserData();
    }
    return true;
}
} // namespace

bool protectedContentKey(pack::Key& out) {
    if (pack::protectedAntiDebug() && pack::debuggerAttached()) {
        std::lock_guard<std::mutex> lock(protectMutex());
        protectState().error = "A debugger is attached to this protected game.";
        reportProtectionError(protectState().error);
        return false;
    }
    if (pack::protectedBuildKey(out)) return true;
    const pack::ServerConfig* cfg = pack::protectedServerConfig();
    if (!cfg) return false;
    std::lock_guard<std::mutex> lock(protectMutex());
    static bool tried = false;
    if (!tried) {
        tried = true;
        std::string error;
        pack::Key key{};
        // The activated key is kept only masked, inside aiverse_pack (also serves ContentReader).
        if (activateServerKey(*cfg, key, error)) pack::setActivatedContentKey(key);
        pack::wipeBytes(key.data(), key.size());
        auto& st = protectState();
        st.online = true;
        if (!pack::activatedContentKey(out)) {
            st.error = "Activation failed: " + error + ". Connect to the internet and start the game again.";
            reportProtectionError(st.error);
            return false;
        }
        return true;
    }
    return pack::activatedContentKey(out);
}

ProtectionStatus protectionStatus() {
    std::lock_guard<std::mutex> lock(protectMutex());
    return protectState();
}

namespace detail {
namespace {
std::mutex& packMutex() { static std::mutex m; return m; }

bool mountSource(std::unique_ptr<pack::Source> src, const std::string& path) {
    std::string err = "cannot open";
    pack::Key key{};
    const bool haveKey = src && protectedContentKey(key);
    auto p = src ? pack::Pack::open(std::move(src), haveKey ? &key : nullptr, &err) : nullptr;
    pack::wipeBytes(key.data(), key.size());   // the pack keeps its own masked copy
    if (!p) {
        std::fprintf(stderr, "[pack] %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    // A protected build mounts only its own encrypted content (pinned TOC digest), then verifies every read.
    if (std::string why; !pack::acceptProtectedPack(*p, &why)) {
        std::lock_guard<std::mutex> lock(protectMutex());
        protectState().error = "Game content rejected: " + why + ". Reinstall the game.";
        reportProtectionError(protectState().error);
        return false;
    }
    if (p->encrypted()) {
        std::lock_guard<std::mutex> lock(protectMutex());
        protectState().encrypted = true;
        protectState().unlocked = haveKey;
    }
    p->setName(path);
    std::fprintf(stderr, "[pack] mounted %s (%zu files%s%s)\n", path.c_str(), p->size(),
                 p->chunks().empty() ? "" : (", " + std::to_string(p->chunks().size()) + " downloadable chunks").c_str(),
                 p->encrypted() && !haveKey ? ", locked: no key, reads fail" : "");
    pack::Pack& ref = *p;
    state().packs.mount(std::move(p));
    if (!ref.chunks().empty()) {
        auto& S = state();
        S.chunks.setCacheDir(S.userDir + "/content-cache");
        S.chunks.addPack(ref);
    }
    return true;
}

// Sources: $AIVERSE_CONTENT_SOURCES first (testing, self-hosted mirrors), then game.json
// `packaging.sources`, unless the game set its own with setContentSources().
void initSources() {
    auto& S = state();
    if (S.sourcesSet) return;
    std::vector<std::string> urls;
    if (const char* env = std::getenv("AIVERSE_CONTENT_SOURCES")) {
        std::string e = env;
        for (size_t a = 0; a <= e.size();) {
            size_t b = e.find(';', a);
            if (b == std::string::npos) b = e.size();
            if (b > a) urls.push_back(e.substr(a, b - a));
            a = b + 1;
        }
    }
    std::string text;
    bool autoDownload = true;
    if (S.packs.read("game.json", text)) {
        try {
            Json game = Json::parse(text);
            const Json& p = game["packaging"];
            for (auto& u : p["sources"].items()) urls.push_back(u.str());
            autoDownload = p.getBool("autoDownload", true);
            S.contentWait = double(p.getInt("waitSeconds", 30));
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[pack] game.json: %s\n", ex.what());
        }
    }
    S.chunks.setSources(std::move(urls));
    // Default: fetch the rest of the content in the background right after start.
    if (autoDownload) S.chunks.requestAll();
}
} // namespace

bool mountPackWith(const PackOpener& open, const std::string& path) { return mountSource(open(path), path); }

void ensurePacks(const PackOpener& open) {
    auto& S = state();
    if (S.packsInit && S.packsRoot == S.contentRoot) return;
    std::lock_guard<std::mutex> lock(packMutex());
    if (S.packsInit && S.packsRoot == S.contentRoot) return;
    S.packs.clear();
    S.packsRoot = S.contentRoot;
    S.packsInit = true;
    S.chunks.clear();
    std::string path = S.contentRoot + "/content.rpak";
    if (auto src = open(path)) mountSource(std::move(src), path); // no pack = normal dev setup
    initSources();
}

// A file in a chunk that isn't here yet: queue its download. Natively the caller then waits for
// it (up to packaging.waitSeconds) so code that loads files synchronously keeps working; the web
// can't block, so there it returns at once and the file is available on a later call.
void requestChunkFor(const std::string& rel) {
    pack::Pack* p = nullptr;
    const pack::Entry* e = nullptr;
    if (state().packs.state(rel, &p, &e) != pack::PackSet::State::NotDownloaded) return;
    auto& C = state().chunks;
    C.request(*p, e->chunk);
#if !defined(__EMSCRIPTEN__)
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(int64_t(state().contentWait * 1000));
    for (;;) {
        C.poll();
        auto st = C.status(*p, e->chunk);
        if (st == pack::ChunkManager::Status::Ready || st == pack::ChunkManager::Status::Failed || st == pack::ChunkManager::Status::NotDownloaded) break;
        if (std::chrono::steady_clock::now() > until) {
            std::fprintf(stderr, "[pack] %s: still downloading after %.0f s\n", rel.c_str(), state().contentWait);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
#endif
}
namespace {
std::mutex& overlayMutex() { static std::mutex m; return m; }
std::shared_ptr<const ContentOverlay>& overlaySlot() { static std::shared_ptr<const ContentOverlay> o; return o; }
} // namespace

bool overlayRead(const std::string& rel, std::string& out, const ContentBaseReader& base) {
    std::shared_ptr<const ContentOverlay> overlay;
    {
        std::lock_guard<std::mutex> lock(overlayMutex());
        overlay = overlaySlot();
    }
    if (!overlay || !*overlay) return false;
    // Protected build: the game's own encrypted files are never replaced or patched (docs/protected-build.md).
    if (pack::isProtectedBuild() && state().packs.state(rel) != pack::PackSet::State::Missing) return false;
    return (*overlay)(rel, base, out);
}
} // namespace detail

void setContentOverlay(ContentOverlay overlay) {
    std::lock_guard<std::mutex> lock(detail::overlayMutex());
    detail::overlaySlot() = overlay ? std::make_shared<const ContentOverlay>(std::move(overlay)) : nullptr;
}

bool hasContentOverlay() {
    std::lock_guard<std::mutex> lock(detail::overlayMutex());
    return detail::overlaySlot() != nullptr;
}

void setEngineAssetsDir(const std::string& dir) { state().engineAssets = dir; }
const std::string& engineAssetsDir() { return state().engineAssets; }

#if !defined(__ANDROID__)
namespace {
std::unique_ptr<pack::Source> openStdPack(const std::string& path) { return pack::openFileSource(path); }
} // namespace

bool mountPack(const std::string& path) {
    detail::ensurePacks(openStdPack);
    std::string full = (!path.empty() && (path[0] == '/' || path.find(':') != std::string::npos)) ? path : state().contentRoot + "/" + path;
    return detail::mountPackWith(openStdPack, full);
}

std::unique_ptr<pack::Source> openLooseContent(const std::string& rel) {
    if (rel.empty() || rel.front() == '/' || rel.find_first_of(":\\") != std::string::npos ||
        rel.find(char(0)) != std::string::npos || rel.find("..") != std::string::npos) return {};
    detail::ensurePacks(openStdPack);
    if (!state().packs.empty() || hasContentOverlay() || pack::isProtectedBuild()) return {};
    return pack::openFileSource(contentRootFor() + "/" + rel);
}

static bool readOwnContentFile(const std::string& name, std::string& out) {
    // Hosts that address a project by folder ask for "<content root>/file": the same file the pack knows as "file".
    const std::string& root = contentRootFor();
    const bool underRoot = !root.empty() && name.size() > root.size() + 1 && name[root.size()] == '/' && name.compare(0, root.size(), root) == 0;
    const std::string rel = underRoot ? name.substr(root.size() + 1) : name;
    if (!state().packs.empty()) {
        if (state().packs.read(rel, out)) return true;
        detail::requestChunkFor(rel);
        if (state().packs.read(rel, out)) return true;
    }
    // Protected build: content comes only from its own encrypted pack — no loose files that could replace it.
    if (pack::isProtectedBuild()) return false;
    if (detail::readFileStd(contentRootFor() + "/" + rel, out)) return true;
    if (g_hosted && !g_hosted->engineAssets.empty() && rel.rfind("engine/", 0) == 0 &&
        detail::readFileStd(g_hosted->engineAssets + "/" + rel.substr(7), out)) return true;
    if (!state().engineAssets.empty() && rel.rfind("engine/", 0) == 0 &&
        detail::readFileStd(state().engineAssets + "/" + rel.substr(7), out)) return true;
    return detail::readFileStd(rel, out); // absolute path or relative to CWD (tools, editor)
}

bool readContentFile(const std::string& rel, std::string& out) {
    detail::ensurePacks(openStdPack);
    if (detail::overlayRead(rel, out, readOwnContentFile)) return true;
    return readOwnContentFile(rel, out);
}
#else
std::unique_ptr<pack::Source> openLooseContent(const std::string&) { return {}; }
#endif

ContentState contentState(const std::string& rel) {
    auto st = state().packs.state(rel);
    if (st == pack::PackSet::State::Ready) return ContentState::Ready;
    if (st == pack::PackSet::State::NotDownloaded) return ContentState::NotDownloaded;
    std::string tmp;
    return detail::readFileStd(contentRootFor() + "/" + rel, tmp) ? ContentState::Ready : ContentState::Missing;
}

void requestContent(const std::vector<std::string>& paths) {
    for (auto& p : paths) detail::requestChunkFor(p);
    pollContent();
}

void requestAllContent() {
    state().chunks.requestAll();
    pollContent();
}

void pollContent() { state().chunks.poll(); }

ContentProgress contentProgress() {
    pollContent();
    auto pr = state().chunks.progress();
    ContentProgress c;
    c.chunks = pr.chunks; c.ready = pr.ready; c.active = pr.active; c.failed = pr.failed;
    c.bytesTotal = pr.bytesTotal; c.bytesReady = pr.bytesReady; c.busy = pr.busy;
    for (auto& v : state().chunks.chunks()) if (!v.error.empty() && v.status == pack::ChunkManager::Status::Failed) c.error = v.error;
    return c;
}

void setContentSources(const std::vector<std::string>& urls) {
    state().sourcesSet = true;
    state().chunks.setSources(urls);
}

uint64_t contentPacksHash() {
    auto& P = state().packs;
    if (P.empty()) return 0;
    Hasher h;
    for (size_t i = 0; i < P.count(); ++i) h.u64(P.at(i).contentHash());
    return h.value();
}

#if !defined(__APPLE__) && !defined(_WIN32) && !defined(__ANDROID__) && !defined(__EMSCRIPTEN__)
std::string clipboardText() { return state().clipboard; }
void setClipboardText(const std::string& s) { state().clipboard = s; }
bool openUrl(const std::string& url) {   // desktop Linux: xdg-open, no shell (the URL is one argv entry)
    if (!detail::urlAllowed(url)) return false;
    const pid_t pid = fork();
    if (pid == 0) {
        if (fork() == 0) { execlp("xdg-open", "xdg-open", url.c_str(), static_cast<char*>(nullptr)); _exit(127); }
        _exit(0);   // the grandchild is reparented: no zombie to wait for
    }
    if (pid > 0) waitpid(pid, nullptr, 0);
    return pid > 0;
}
#endif

namespace detail {
bool urlAllowed(const std::string& url) {
    auto starts = [&](const char* p) { return url.compare(0, std::strlen(p), p) == 0; };
    if (!(starts("https://") || starts("http://") || starts("mailto:"))) return false;
    for (unsigned char c : url) if (c < 0x20 || c == 0x7f) return false;
    return true;
}
} // namespace detail

} // namespace aiverse::platform
