// In-game UI: RmlUi documents (HTML/CSS) on top of the 3D scene, rendered through the RHI.
//
// Documents are content files. Engine defaults live in engine/assets/ui (content path "engine/ui/...");
// a game overrides any file by shipping "ui/<same name>" in its folder. Relative links inside a
// document (styles, images, templates) resolve the same way, so a game can override a single
// stylesheet and keep the engine's markup, or the other way round.
//
// Units: the context works in framebuffer pixels; stylesheets should use `dp` so the layout scales
// with the display density (dp ratio = platform::dpiScale()).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/gfx/Gfx.h"
#include "engine/platform/Platform.h"
#if !defined(NDEBUG) || defined(AIVERSE_MARKUP_RELEASE)
#include "engine/markup/MarkupUiCoverage.h"
#endif

namespace Rml { class Context; class ElementDocument; }

typedef struct lua_State lua_State;

namespace aiverse::ui {

class ScreenReader;

class UiLayer {
public:
    UiLayer();
    ~UiLayer();
    UiLayer(const UiLayer&) = delete;
    UiLayer& operator=(const UiLayer&) = delete;

    // gameFont: TTF in the game's content (optional); the engine font (Latin + Cyrillic) is the fallback.
    using FileReader = std::function<bool(const std::string&, std::string&)>;
    // The first live UiLayer initialises RmlUi (fonts, files, system interface for the process); a further one gets its
    // own context and renderer on it (its gameFont/reader are not used: documents and fonts come from the first).
    // Shut further layers down before the first; after the first is gone they are inert.
    bool init(gfx::Device& dev, const char* gameFont = "fonts/ui.ttf", FileReader reader = {});
    // Embedded targets: framebuffer pixels and pixels per dp; zero sizes restore the window.
    void setViewport(int width, int height, float density);
    void shutdown();
    // Draws everything as if on a curved (convex) screen: 0 flat, 0.15 clearly bent, at most 0.4. Corners move inwards, the pointer
    // follows. Elements bend at their vertices: text and small pictures look right, a cover of the whole screen must reach ~20% beyond it.
    void setBend(float amount);

    // Returns true when the UI consumed the event (the pointer is over an interactive element, or a
    // text field has focus); the game should then ignore it.
    bool handleEvent(const platform::Event& e);
    std::string pointerCursor() const;
    bool pointerOverUi() const; // Current hover only; ignores a press captured by the UI.
    bool pointerHasAttribute(const char* name) const;   // the hovered element or an ancestor carries the attribute
    void update();   // layout + data bindings; call once per frame before render()
    void render();   // inside an active render pass, after the scene
#if !defined(NDEBUG) || defined(AIVERSE_MARKUP_RELEASE)
    // Draw once through the existing renderer and collect same-frame bounds.
    std::optional<markup::UiCoverage> renderMarkupCoverage(markup::FrameKey frame);
#endif

    // Linear blending (game.json "ui": {"blend": "linear"}, UiColor.h): translucent UI blends in linear light as in
    // a Unity project in linear colour space. render() then ends the caller's pass, draws into its own sRGB layer,
    // composites it over the target in one full-screen pass and leaves a pass on the target open again (the caller
    // still ends it). Call before loading documents (loaded images keep their encoding until reloaded). Returns
    // false, keeping the default path, when the GPU lacks sRGB render targets.
    bool setLinearBlending(bool on);
    bool linearBlending() const;
    // The pass render() draws in (linear blending reopens it): invalid handles = the screen.
    void setTarget(gfx::TextureHandle color, gfx::TextureHandle depth);

    Rml::Context* context() const;
    // Loads "engine/ui/<name>" (or the game's "ui/<name>" override). Returns null on error (logged).
    Rml::ElementDocument* loadDocument(const std::string& name);

    // LivePatch Kind::Ui: an in-memory text for the UI content file "ui/<name>" that wins over the game's file
    // and the engine default (documents, stylesheets, templates and Lua they load). Null text removes it.
    // Reload the documents (after clearDocumentCaches) to see the change. Owner thread only.
    void setFileOverlay(const std::string& path, std::shared_ptr<const std::string> text);
    std::shared_ptr<const std::string> fileOverlay(const std::string& path) const;
    bool readFile(const std::string& path, std::string& out) const;   // as documents read it (overlay first)
    void clearDocumentCaches();   // RmlUi stylesheet/template caches, before a reload of edited documents

    // Exposes a texture owned by the caller to documents as <img src="#name"/> or
    // `decorator: image(#name)`. The caller may update its pixels every frame.
    void setDynamicTexture(const std::string& name, gfx::TextureHandle tex, int width, int height, bool renderTarget = false);
    bool usesDynamicTexture(const std::string& name) const;

    // Localized documents: text nodes and attribute values that are exactly "@some.key" are passed
    // to `fn` while a document loads. After a language change, reload the documents.
    void setTranslator(std::function<std::string(const std::string& key)> fn);
    // Fallback for images that are not plain content files (e.g. packed into a texture atlas at
    // build time): returns straight-alpha RGBA8 pixels of the original image at `path`.
    using ImageSource = std::function<bool(const std::string& path, int& w, int& h, std::vector<unsigned char>& rgba)>;
    void setImageSource(ImageSource source);

    // On-screen keyboard (UiKeyboard): opens when a text field gets focus. Auto = on touch devices
    // only (or with AIVERSE_OSK=1 in the environment, to try it on a desktop).
    enum class OnScreenKeyboard { Auto, Always, Never };
    void setOnScreenKeyboard(OnScreenKeyboard mode);
    void setKeyboardLanguage(const std::string& tag);  // layout that opens first (UI language)
    bool keyboardVisible() const;

    // Lua in documents (<script>, onclick="...", rmlui.*; engine/ui/UiLua.h): call after init() and before
    // loading documents. The caller owns the state and closes it after shutdown().
    void attachLua(lua_State* L);

    // Localization (engine/i18n/README.md). A fallback font supplies glyphs the UI fonts lack (CJK,
    // Arabic, Hebrew...), read from content once (path de-duplicates). While the direction is right to
    // left every document (<body>) carries class "rtl", so stylesheets can mirror layouts; text lines
    // are shaped and reordered by the font engine either way.
    bool addFallbackFont(const std::string& path);
    // Read only when text needs a code point no loaded font has (other languages' fonts for the picker).
    void addLazyFallbackFont(const std::string& path);
    void setTextDirection(bool rtl);
    bool rightToLeft() const;
    // Text that does not fit after layout: an element whose text is wider/taller than its box, or cut
    // by an ancestor that clips (overflow hidden) or by the screen. For the localization fit check.
    struct TextOverflow {
        std::string document, element, text;   // element: tag#id.class path; text: what was laid out
        float overflowX = 0, overflowY = 0;    // px beyond the box
        bool clipped = false;                  // hidden by a clipping ancestor or the screen edge
    };
    std::vector<TextOverflow> textOverflows() const;

    float dpRatio() const;              // framebuffer pixels per dp
    bool textInputFocused() const;
    // Touch scrolling (engine/ui/UiTouchScroll.h): a finger dragged past 8 dp over an overflow: auto / scroll box
    // pans it and cancels the press under the finger; on release the box glides on and slows down. True while a
    // box is being panned or is gliding.
    bool touchScrolling() const;
    void toggleDebugger();              // RmlUi visual debugger (F8 in the client)
    // Screen reader (engine/ui/UiScreenReader.h): off by default; the host sets its narrator and settings.
    ScreenReader& screenReader();

    struct Impl;
private:
    bool processEvent(const platform::Event& e);
    bool moveTouchScroll(float dx, float dy);
    void stepTouchScroll();
    // Opens/closes the on-screen keyboard to follow the focused text field (platform::startTextInput).
    void syncTextInput();
    std::unique_ptr<Impl> impl_;
};

} // namespace aiverse::ui
