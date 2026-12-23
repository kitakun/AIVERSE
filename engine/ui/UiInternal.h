// Private RmlUi backends of UiLayer: renderer over gfx::Device and a stb_truetype font engine.
#pragma once
#include <RmlUi/Core/FontEngineInterface.h>
#include <RmlUi/Core/RenderInterface.h>
#if !defined(NDEBUG) || defined(AIVERSE_MARKUP_RELEASE)
#include "engine/markup/MarkupUiCoverage.h"
#endif

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/gfx/Gfx.h"
#include "engine/ui/UiSpareBuffers.h"
#include "engine/ui/UiLayer.h"

namespace aiverse::ui {

class UiRenderer final : public Rml::RenderInterface {
public:
    bool init(gfx::Device& dev);
    void shutdown();
    void beginFrame(int fbW, int fbH);
    void setBend(float k) { bend_ = k; }          // UiLayer::setBend
    void unbend(float& x, float& y) const;        // a point on the screen -> where the layout has it
    void setDynamicTexture(const std::string& name, gfx::TextureHandle tex, int w, int h, bool renderTarget);
    bool usesDynamicTexture(const std::string& name) const;
    // Linear blending (UiLinear.h): images become RGBA8_sRGB premultiplied in linear light and the linear
    // pipeline draws into an sRGB layer. Applies to textures loaded afterwards. False if unsupported.
    bool setLinear(bool on);
    bool linear() const { return linear_; }
    uint32_t draws() const { return draws_; }   // geometry drawn since beginFrame
#if !defined(NDEBUG) || defined(AIVERSE_MARKUP_RELEASE)
    void setMarkupCoverage(markup::UiCoverage* coverage) noexcept { markupCoverage_=coverage; }
#endif
    using ImageSource = std::function<bool(const std::string& path, int& w, int& h, std::vector<unsigned char>& rgba)>;
    void setImageSource(ImageSource s) { imageSource_ = std::move(s); }

    Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex> vertices, Rml::Span<const int> indices) override;
    void RenderGeometry(Rml::CompiledGeometryHandle geometry, Rml::Vector2f translation, Rml::TextureHandle texture) override;
    void ReleaseGeometry(Rml::CompiledGeometryHandle geometry) override;
    Rml::TextureHandle LoadTexture(Rml::Vector2i& dimensions, const Rml::String& source) override;
    Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte> source, Rml::Vector2i dimensions) override;
    void ReleaseTexture(Rml::TextureHandle texture) override;
    void EnableScissorRegion(bool enable) override;
    void SetScissorRegion(Rml::Rectanglei region) override;
    void SetTransform(const Rml::Matrix4f* transform) override;
    // Clip masks (overflow clipping inside transformed elements) as a scissor rectangle: the screen bounds of the mask
    // geometry, exact for rectangles under translate / scale transforms (rotated or rounded masks clip to their bounds)
    void EnableClipMask(bool enable) override;
    void RenderToClipMask(Rml::ClipMaskOperation operation, Rml::CompiledGeometryHandle geometry, Rml::Vector2f translation) override;

private:
    // vbCap / ibCap: capacity of a reusable buffer, 0 for a buffer that is destroyed on release
    struct Geometry { gfx::BufferHandle vb, ib; uint32_t count = 0; float lo[2] = {0, 0}, hi[2] = {0, 0}; size_t vbCap = 0, ibCap = 0; };
    gfx::BufferHandle acquireBuffer(gfx::BufferType type, const void* data, size_t size, size_t& capacity);
    void releaseBuffer(gfx::BufferType type, gfx::BufferHandle buffer, size_t capacity);
    SpareBuffers spareVb_, spareIb_;   // GL backends only, see acquireBuffer
    uint32_t frame_ = 0;
    void applyScissor();
    // linear: RGBA8_sRGB premultiplied in linear light (no decode in the shader)
    struct Texture { gfx::TextureHandle tex; bool owned = false; bool linear = false; std::string dynamicName; bool flipY = false; };
    Rml::TextureHandle createLinearImage(unsigned char* rgba, Rml::Vector2i dims);
    template <class T> static uintptr_t put(std::vector<T>& v, std::vector<uintptr_t>& freeList, T item);

    gfx::Device* dev_ = nullptr;
    gfx::ShaderHandle shader_;
    gfx::PipelineHandle pipeline_;
    gfx::TextureHandle white_;
    gfx::ShaderHandle linShader_;
    gfx::PipelineHandle linPipeline_;
    bool linear_ = false;
#if !defined(NDEBUG) || defined(AIVERSE_MARKUP_RELEASE)
    markup::UiCoverage* markupCoverage_=nullptr; // synchronous render only
#endif
    uint32_t draws_ = 0;
    std::vector<Geometry> geos_;
    std::vector<uintptr_t> freeGeos_;
    std::vector<Texture> texs_;
    std::vector<uintptr_t> freeTexs_;
    struct Dyn { gfx::TextureHandle tex; int w = 0, h = 0; bool flipY = false; };
    std::map<std::string, Dyn> dynamic_;
    ImageSource imageSource_;
    float proj_[16] = {};
    float transform_[16] = {};
    bool hasTransform_ = false;
    void bend(float& x, float& y) const;
    float bend_ = 0;
    bool scissorOn_ = false;
    Rml::Rectanglei scissor_;
    bool maskOn_ = false;
    Rml::Rectanglei mask_;
    int fbW_ = 0, fbH_ = 0;
};

// TrueType fonts through stb_truetype; glyphs are rasterized on demand into one atlas per face size.
// Any family that wasn't loaded falls back to the first loaded font, so documents never lose text.
class UiFontEngine final : public Rml::FontEngineInterface {
public:
    UiFontEngine();
    ~UiFontEngine() override;
    bool addFont(std::string data, const std::string& family, Rml::Style::FontStyle style, Rml::Style::FontWeight weight);
    // A font used only for code points the requested face lacks (per-glyph fallback). `source`
    // de-duplicates; adding drops cached faces so text re-measures with the new glyphs.
    bool addFallbackFont(std::string data, const std::string& source);
    bool hasFallbackFont(const std::string& source) const;
    // A fallback font read only when some text needs a code point no loaded font has: the fonts of
    // the game's other languages, so the language picker draws every language's own name without
    // keeping every CJK font in memory on screens that never show it.
    void addLazyFallbackFont(const std::string& source, std::function<bool(std::string&)> load);
    bool loadPendingFonts();   // true when a font was loaded

    bool LoadFontFace(const Rml::String& file_name, int face_index, bool fallback_face, Rml::Style::FontWeight weight) override;
    bool LoadFontFace(const Rml::String& file_name, int face_index, const Rml::String& family, Rml::Style::FontStyle style,
                      Rml::Style::FontWeight weight, bool fallback_face) override;   // RCSS @font-face (RmlUi 6.3)
    bool LoadFontFace(Rml::Span<const Rml::byte> data, int face_index, const Rml::String& family, Rml::Style::FontStyle style,
                      Rml::Style::FontWeight weight, bool fallback_face) override;
    Rml::FontFaceHandle GetFontFaceHandle(const Rml::String& family, Rml::Style::FontStyle style, Rml::Style::FontWeight weight, int size) override;
    Rml::FontEffectsHandle PrepareFontEffects(Rml::FontFaceHandle handle, const Rml::FontEffectList& font_effects) override;
    const Rml::FontMetrics& GetFontMetrics(Rml::FontFaceHandle handle) override;
    int GetStringWidth(Rml::FontFaceHandle handle, Rml::StringView string, const Rml::TextShapingContext& ctx, Rml::Character prior_character) override;
    int GenerateString(Rml::RenderManager& rm, Rml::FontFaceHandle face, Rml::FontEffectsHandle effects, Rml::StringView string,
                       Rml::Vector2f position, Rml::ColourbPremultiplied colour, float opacity, const Rml::TextShapingContext& ctx,
                       Rml::TexturedMeshList& mesh_list) override;
    int GetVersion(Rml::FontFaceHandle handle) override;
    void ReleaseFontResources() override;
    void Shutdown() override; // atlas textures must go before the render manager

    struct File;
    struct Face;
private:
    std::vector<std::unique_ptr<File>> files_;
    std::vector<std::unique_ptr<Face>> faces_;
    std::vector<std::pair<std::string, std::function<bool(std::string&)>>> pendingFonts_;
};

// Text that overflows its box or is clipped, for every visible document (UiTextFit.cpp).
std::vector<UiLayer::TextOverflow> collectTextOverflows(Rml::Context& context);

} // namespace aiverse::ui
