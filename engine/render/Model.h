// Models: node hierarchy, meshes, PBR materials, textures, skins and animation clips.
//
// Sources: glTF 2.0 (.gltf / .glb), Wavefront OBJ (+ .mtl), FBX (.fbx), voxels (.vox, .vxl), PLY, STL,
// 3DS, Collada (.dae), classic game formats (.mdx / .mdl, .3do, .w3d), and procedural meshes built with
// MeshBuilder (the built-in shapes). Every source ends up in the same Model structure, so the
// renderer, the animation system and the game view treat them identically.
//
// Conventions: Y up, right-handed, metres = map cells. glTF assets face +Z; the game view rotates
// them to the engine's +X forward (see GameView "forward").
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <atomic>
#include <vector>
#include "../gfx/Gfx.h"
#include "Math3D.h"
#include "MaterialTechnique.h"
#include "MaterialBlend.h"
#include "SubsurfaceBlock.h"
#include "MacroMaterialBlock.h"
#include "TextureCodec.h"
#include "GpuOwnedMemory.h"
#include "GiCpuAlphaImage.h"
#include "graph/ShaderGraph.h"
#include "graph/TextureGraphImagePins.h"
#include "ModelAlphaCoverage.h"

namespace aiverse::render {

class MeshBuilder;
class ModelTextureCache;
struct GeometryData;
struct GeometryPoolPage;
struct SunVsmSkinCatalog;
struct SunVsmBakedCatalog;
struct Model;
namespace strata { class PortableSource; }
namespace macro { struct SurfaceRayBinding; struct SurfaceRayPlanarCatalog; struct SurfaceRayTrianglePatch; class SurfaceRayStrataAliasCatalog; }

// A source-only, lazily allocated identity. Model value copies/moves must
// not keep an old Model address certified. Mutation invalidates all aliases
// of the previous revision without retaining CPU pixels or GPU handles.
class ModelImageAliasEpoch final {
    friend class strata::PortableSource;
    std::shared_ptr<const uint8_t> token_;
    std::weak_ptr<const uint8_t> pin() {
        if(!token_)token_=std::make_shared<const uint8_t>(0);
        return token_;
    }
public:
    ModelImageAliasEpoch()=default;
    ModelImageAliasEpoch(const ModelImageAliasEpoch&) noexcept {}
    ModelImageAliasEpoch(ModelImageAliasEpoch&& other) noexcept {other.invalidate();}
    ModelImageAliasEpoch& operator=(const ModelImageAliasEpoch& other) noexcept {
        if(this!=&other)invalidate();
        return *this;
    }
    ModelImageAliasEpoch& operator=(ModelImageAliasEpoch&& other) noexcept {
        invalidate();other.invalidate();return *this;
    }
    void invalidate() noexcept {token_.reset();}
};

// Only the staged PortableSource can issue this proof. It is not ownership
// of RHI resources or a GPU fence. The source and its device remain under
// the existing render-owner-thread and GPU retirement contracts.
class PortableImageAliasProof final {
    friend class strata::PortableSource;
    const Model* source_;
    const gfx::Device* device_;
    std::weak_ptr<const uint8_t> epoch_;
    std::thread::id thread_;
    uint64_t geometryRevision_,materialRevision_;
    mutable std::atomic<bool> active_{true};
    void revoke() const noexcept {active_.store(false,std::memory_order_release);}
    PortableImageAliasProof(const Model& source,const gfx::Device& device,
        std::weak_ptr<const uint8_t> epoch) noexcept;
public:
    const Model* source(const gfx::Device* device=nullptr) const noexcept;
};

enum class ShadingModel : uint8_t { Pbr, Unlit, Skin, Eye, Hair, Cloth, Toon };   // VIVID: 2..5, Toon 6 (U2 uv1.y)
// Where the team (player) colour goes:
//   Tint        whole material multiplied by the team colour (procedural shapes, simple models)
//   Mask        team mask texture, red channel 1 = team colour
//   BaseAlpha   base colour texture alpha, 0 = team colour (Warcraft III style); the material stays opaque
//   VertexAlpha vertex colour alpha, 0 = team colour
enum class TeamMode : uint8_t { None, Tint, Mask, BaseAlpha, VertexAlpha };

struct Material {
    std::shared_ptr<const graph::Program> shaderGraph;
    int graphTextures[4] = {-1,-1,-1,-1};
    std::array<GraphImagePin,4> graphSourcePins{}; // retained by material copies
    std::string name;
    ShadingModel shading = ShadingModel::Pbr;
    float4 baseColor{1, 1, 1, 1};          // linear
    float metallic = 0, roughness = 0.8f;
    float normalScale = 1, occlusionStrength = 1;
    float3 emissive{0, 0, 0};              // linear, multiplied by emissiveStrength
    float emissiveStrength = 1;
    AlphaMode alpha = AlphaMode::Opaque;
    float alphaCutoff = 0.5f;
    bool doubleSided = false;
    bool vertexOcclusion = false;          // COLOR_0 alpha stores baked local AO, not opacity
    bool backOcclusion = false;            // double-sided: COLOR_0 red stores the back-face AO (vertexColors off)
    bool vertexColors = true;              // multiply by COLOR_0
    bool castShadow = true, receiveShadow = true;
    bool transparent = false;              // drawn like DrawFlags kDrawTransparent (sorted, no depth write, depth after)
    // Blended soft edge of an alpha-tested twin (hair cards): draws only coverage below alphaCutoff, faded
    // to 0 at the edge; the Mask twin owns everything at or above it (vivid::addHumanHairFringes).
    bool coverageFringe = false;
    TeamMode team = TeamMode::None;
    float teamStrength = 1;
    // texture image indices into Model::images (-1 = none)
    int baseTex = -1, mrTex = -1, normalTex = -1, occlusionTex = -1, emissiveTex = -1, teamTex = -1;
    // KHR_texture_transform of the base colour texture, applied to every texture of the material
    float2 uvOffset{0, 0}, uvScale{1, 1};
    float uvRotation = 0;
    // unlit with a fixed directional shade in world space: colour * (shade.x + shade.y * saturate(dot(N, dir)))
    // (prop shaders of art pipelines that light every instance by its own world normals); w = 0: off
    float4 fixedLight{0, 0, 0, 0};          // xyz direction towards the light (normalized), w 1 = on
    float2 fixedShade{1, 0};                // ambient, diffuse
    float shadowDiffusion = 0;            // extra received sun-shadow radius in world units [0,1]; medium/high only
    float thinTransmission = 0;          // diffuse back-light fraction [0,1], 0 retains legacy PBR
    float sssStrength = 0;                 // artistic diffuse wrap/backlight, 0 disables
    float3 sssColor{1, 1, 1};             // linear scattering tint
    float sssScale = 0.5f;                // wrap width and backlight falloff, [0,1]
    float sssThickness = 0;               // max transmitted path in world units; 0 keeps artistic backlight
    // Universal subsurface / translucency block (Subsurface.h, docs/subsurface.md). mode None: the five
    // fields above still apply as before (legacySubsurface); any other mode replaces them.
    Subsurface subsurface;
    // Opt-in human BRDF parameters. Pbr/Unlit ignore these fields.
    // Skin: scattering/wetness; Eye: corneal IOR/tear film;
    // Hair: anisotropy/specular width.
    float2 humanProfile{0, 0};
    // Toon shading (hook 15, shading == Toon): every light picks a hard band from N.L * shadow (sun) or
    // N.L * attenuation^falloff (point / spot): above midThreshold lit (white), above shadowThreshold toonMid,
    // else toonShadow (grey; 0 for point lights). Defaults: Unity SpaceDudes "Custom Toon" (Mat_Ship1_tooned).
    float toonMidThreshold = 0.43f, toonShadowThreshold = 0.02f, toonFalloff = 0.294f, toonShadow = 0.0f;
    float3 toonMid{0.509434f, 0.509434f, 0.509434f};   // linear
    // Optional layered eye: UV centre, iris radius, refractive depth in UV units.
    // z == 0 preserves legacy Eye shading. Only the colour pass uses parallax.
    float4 eyeOptics{0, 0, 0, 0};
    // Immutable copy-on-write CPU pin set for published procedural bindings.
    // Material copies (snapshots, camera packets, static caches) retain it.
    GraphMaterialPins proceduralGraphPins;
    // Opt-in normal-driven virtual detail; no extra geometry stored in Model.
    macro::MaterialProfile macro;
    macro::ParticleMix macroParticleMix;
    int macroDerivedHeightTex = -1; // runtime-only Model image, never serialized as authored heightTex
    std::shared_ptr<const macro::SurfaceRayBinding> macroSurfaceRay; // immutable runtime-only closure + chart generations
};

// A derived height chart is valid only for the immutable decoded normal
// generation and physical parameters that produced it. Weak ownership keeps
// the identity after CPU pixels are evicted without retaining their bytes.
struct MacroNormalReliefSource {
    std::weak_ptr<const std::vector<uint8_t>> pixels;
    float normalScale=1.f,tileMetresU=1.f,tileMetresV=1.f,maxDisplacementMetres=.002f;
};
inline bool sameImagePixelGeneration(const std::weak_ptr<const std::vector<uint8_t>>& a,
                                    const std::weak_ptr<const std::vector<uint8_t>>& b) noexcept {
    const std::weak_ptr<const std::vector<uint8_t>> empty;
    return (a.owner_before(empty)||empty.owner_before(a))&&
           !a.owner_before(b)&&!b.owner_before(a);
}

// Exact alpha bytes from a successful explicit upload. The handle is bound
// to the same generation, not reconstructed from an asset/cache key.
struct UploadedModelAlphaGeneration {
    gfx::TextureHandle texture{};
    GiCpuAlphaImage image;
};
// Compact exact level-zero height channels from a successful ordinary
// RGBA8 upload. A receipt does not own or extend the GPU texture lifetime.
enum class UploadedMacroHeightEncoding : uint8_t { RedUNorm8, SignedRG16 };
struct UploadedMacroHeightGeneration {
    const gfx::Device* device=nullptr;
    gfx::TextureHandle texture{};
    uint32_t width=0,height=0;
    UploadedMacroHeightEncoding encoding=UploadedMacroHeightEncoding::RedUNorm8;
    bool repeat=false,nearest=false;
    std::vector<uint8_t> channels; // R, or interleaved high/low RG
    std::shared_ptr<const MacroNormalReliefSource> derivation;
};
inline constexpr uint32_t kUploadedMacroHeightMaxSide=512;
inline constexpr size_t kUploadedMacroHeightAutoBudget=8u*1024u*1024u;
inline constexpr size_t kUploadedMacroHeightAutoImages=32;
struct Image {
    std::shared_ptr<ModelTextureCache> textureCache;
    std::string textureKey;
    std::shared_ptr<int> textureLease;
    std::shared_ptr<const std::vector<uint8_t>> sharedRgba;
    // File-authored linear HDR, independent of session-only graph provenance.
    std::shared_ptr<const std::vector<uint16_t>> sharedRadiance16f;
    bool importedLinearRadiance = false;
    std::string name;               // file name or "#index" for embedded images
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;      // CPU copy, released after upload
    // KTX2 source: raw GPU blocks of every mip level (rgba then holds the CPU-decoded level 0
    // as a fallback). Shared so Image stays cheap to copy; null for PNG/JPEG/TGA.
    std::shared_ptr<CompressedImage> compressed;
    bool repeat = true, nearest = false;
    gfx::TextureHandle tex;
    bool borrowedTexture = false; // owner must outlive this image; never released here
    bool gpuCompressed = false;     // uploaded as GPU blocks
    bool gpuNormalXY = false;       // native BC5 normal, reconstruct positive Z
    // Opt-in VT base-colour coarse fallback. When >0, uploadImage() uploads
    // ONLY a downsampled RGBA8 version, not the full source texture.
    // Configure before the first GPU upload and after packing the source
    // into immutable virtual pages. Do not set on images also sampled by
    // non-VT materials or alpha-sensitive shader paths.
    int virtualFallbackMaxDimension = 0;
    // Alpha-preserving masked VT images keep original-resolution R8
    // coverage separately from the downsampled RGBA8 colour fallback.
    // Only configured before upload and owned by the model; the normal
    // TextureCache must never receive either reduced texture.
    bool virtualFallbackPreserveAlpha = false;
    // Opt-in deterministic CPU-authored R8 mips for spatial ray coverage.
    // Default keeps the existing backend-generated mip policy.
    bool virtualAlphaExplicitMips = false;
    gfx::TextureHandle virtualAlphaMask;
    // Derived before first upload for ordinary uncompressed alpha-test base
    // images. Cache identity includes the threshold; source alpha is unchanged.
    bool preserveAlphaCoverage = true;
    uint8_t alphaCoverageThreshold = 0;
    bool alphaCoverageMipmaps = false;
    // CPU alpha provenance of the actual uploaded colour or VT coverage texture.
    std::shared_ptr<const ModelAlphaCoverage> rayAlphaCoverage;
    gfx::TextureHandle rayAlphaTexture;
    // Native producers updating a texture in place must invalidate this
    // provenance on ALL aliases before changing its content/sampler.
    // Prefer a new immutable texture lease for streaming and hot reload.
    void invalidateRayAlphaCoverage() noexcept {rayAlphaCoverage.reset();rayAlphaTexture={};}
    bool retainAlphaVisibility = false; // opt-in before first upload; runtime only
    std::shared_ptr<const UploadedModelAlphaGeneration> uploadedAlphaVisibility;
    bool retainMacroHeightVisibility=false; // opt-in before actual upload, runtime only
    std::shared_ptr<const UploadedMacroHeightGeneration> uploadedMacroHeightVisibility;
    // Session-only procedural graph provenance. Retired slots remain empty
    // tombstones: never shift indices. Only a certified retired slot may recycle.
    bool proceduralGraphImage = false;
    bool proceduralLinearRadiance = false; // owned float HDR image, linear color sampling
    bool proceduralGraphRetired = false;
    GraphImagePin proceduralGraphPin;
    GraphImageSlotRetirement proceduralSlotRetirement;
    std::weak_ptr<const std::vector<uint8_t>> sourcePixelGeneration; // actual uploaded pixels, not a cache key
    std::shared_ptr<const MacroNormalReliefSource> macroNormalRelief; // model-owned derived RG16 height, if present
};
inline bool derivedMacroReliefMatches(const Image& height,const Image& normal,const Material& m) noexcept {
    const auto& source=height.macroNormalRelief;
    return source&&sameImagePixelGeneration(source->pixels,normal.sourcePixelGeneration)&&
        source->normalScale==m.normalScale&&source->tileMetresU==m.macro.tileMetresU&&
        source->tileMetresV==m.macro.tileMetresV&&source->maxDisplacementMetres==m.macro.maxDisplacementMetres&&
        height.width==normal.width&&height.height==normal.height;
}

// 60 bytes, one interleaved stream for every model (unskinned meshes leave joints/weights zero).
// Lightmap UVs (second UV set, Primitive::lightmapUv): unskinned primitives keep them in `joints` as two
// unorm16 values (u = joints[0] | joints[1] << 8, v = joints[2] | joints[3] << 8, range [0, 1] per mesh),
// so the vertex layout stays the same for every shader (engine/render/LightmapUv.h).
struct ModelVertex {
    float3 pos;
    float3 nrm;
    float2 uv;
    float4 tangent{1, 0, 0, 1};     // xyz tangent, w handedness
    uint32_t color = 0xffffffffu;   // RGBA8, linear
    uint8_t joints[4] = {0, 0, 0, 0};   // indices into Primitive::jointPalette
    uint8_t weights[4] = {0, 0, 0, 0};  // normalized
};
static_assert(sizeof(ModelVertex) == 60, "ModelVertex layout is shared with the shaders");

constexpr int kMaxPaletteJoints = 80;  // joint matrices per draw (3 x vec4 each, fits a 4 KB uniform block)
// Runtime facial-morph budget: >=52 ARKit-style channels plus spare slots.
// The renderer uploads a per-draw SPARSE list, so GPU vertex work scales with
// nonzero expressions rather than this maximum. GLSL/MSL U4 owns the same cap.
constexpr int kMaxMorphTargets = 64;

struct Primitive {
    uint32_t firstIndex = 0, indexCount = 0;
    int material = 0;
    std::vector<uint16_t> jointPalette;  // palette slot -> joint index of the node's skin (empty: not skinned)
    std::vector<int> variantMaterial;    // KHR_materials_variants: variant index -> material (-1 = default)
    float3 boundsMin, boundsMax;         // mesh space (bind pose)
    uint32_t firstVertex = 0, vertexCount = 0;  // vertices of this primitive (contiguous)
    int morphTargets = 0;                // 0..kMaxMorphTargets
    uint32_t morphTexel = 0;             // first texel of its deltas in Model::morphTex
    std::vector<float> morphDeltas;      // CPU: [target][vertex] position xyz, normal xyz (released after upload)
    // Generated index-only morph LODs borrow the EXACT source primitive's
    // vertex span and GPU morph texture allocation (no second upload).
    // Both remain -1 for independently authored/imported morph primitives.
    int morphAliasMesh = -1, morphAliasPrimitive = -1;
    bool lightmapUv = false;             // vertices carry lightmap UVs in `joints` (unskinned only, see ModelVertex)
    gfx::MeshletRange meshletRange{}; // borrowed from the selected STRATA source
    bool shadowBatched = false;          // cast through MeshDef::shadowBatch instead of its own shadow draw
};

// Rigid opaque primitives sharing state/textures; per-vertex weights[0] selects full-float PBR factors.
constexpr size_t kMaxMaterialPalette = 64;
struct MaterialBatch {
    Primitive primitive;
    std::vector<size_t> parts;
};

struct ModelLod {
    int mesh = -1;
    float maxPixels = 0;
    // Authored visual LOD mesh-local morph slot -> source node morph slot.
    // Compiled by an importer from exact semantic channel names; empty only
    // for morph-free LODs. Never infer channel equivalence by index.
    std::vector<int> morphSourceForTarget{};
};

struct MeshDef {
    std::string name;
    std::vector<Primitive> primitives;
    std::vector<float> weights;          // default morph weights
    // Ordered mesh-local semantic morph names supplied by an importer.
    // Empty means unavailable: never invent channel names from indices.
    std::vector<std::string> morphTargetNames;
    std::vector<ModelLod> lods;          // coarse alternatives, descending maximum projected diameter
    // One index range covering the shadowBatched primitives (contiguous, opaque, same culling):
    // drawn once in shadow passes instead of each part. Not part of `primitives`. indexCount 0 = none.
    Primitive shadowBatch;
    std::vector<MaterialBatch> materialBatches;
    float3 boundsMin, boundsMax;
    bool deformable = false;
};

struct Node {
    std::string name;
    int parent = -1;
    std::vector<int> children;
    float3 t{0, 0, 0};
    quat r;
    float3 s{1, 1, 1};
    int mesh = -1, skin = -1;
    int light = -1; // KHR_lights_punctual definition, attached to this node
    bool runtimeMutable = false; // transform/visibility can be changed by a game or editor; protect subtree from static merge
    float weights[kMaxMorphTargets] = {}; // morph weights (from the node or its mesh)
};

struct Skin {
    std::string name;
    std::vector<int> joints;          // node indices
    std::vector<mat4> inverseBind;
};

struct AnimChannel {
    enum Path : uint8_t { Translation, Rotation, Scale, Weights };
    enum Interp : uint8_t { Step, Linear, CubicSpline };
    int node = -1;
    Path path = Translation;
    Interp interp = Linear;
    std::vector<float> times;
    std::vector<float> values;        // comps floats per key; cubic: in-tangent, value, out-tangent per key
    uint8_t comps = 3;                // 3 (T, S), 4 (R), morph target count (Weights)
};

struct AnimClip {
    std::string name;
    float duration = 0;
    std::vector<AnimChannel> channels;
    // Source timeline (FBX take start / frame rate) for frame-range splits (ModelClips.h), and the
    // horizontal root speed removed by a clip sidecar's in-place conversion (units / s).
    float sourceStart = 0, sourceFps = 0, rootSpeed = 0;
};

struct ModelLight {
    enum class Type { Directional, Point, Spot };
    Type type = Type::Point;
    std::string name;
    float3 color{1, 1, 1}; // linear RGB
    float intensity = 1; // candela (point/spot), lux (directional)
    float range = 0; // zero means unbounded
    float innerCone = 0, outerCone = 0.785398163f;
};

struct BspVisibility;
struct Model {
    std::shared_ptr<const BspVisibility> bspVisibility;
    // Engine-wide model batching contract. All loaders / editors / games use the same
    // upload path, regardless of game or asset naming. Rigid static merging is opt-in:
    // a model containing gameplay-controlled nodes cannot safely infer mutability
    // from its GLB alone. The default still prepares compatible material/shadow batches.
    struct Batching {
        bool mergeRigid = false;
        // Size cull for rigid scenery with a LOD chain (grass, pebbles):
        // a node smaller than this many projected pixels (before the
        // renderer's LOD scale) is skipped in the camera/shadow passes.
        // 0 = never cull.
        float cullPixels = 0;
        // Per-asset shared GPU geometry pool admission. Inherit uses the
        // current global upload policy; Dedicated always uses separate VB/IB;
        // AllowRigidLods opts in safe rigid LODs for only this Model.
        // Backend/safe/size gates continue to take precedence.
        enum class GeometryPoolPolicy : uint8_t {
            Inherit = 0, Dedicated = 1, AllowRigidLods = 2
        };
        GeometryPoolPolicy geometryPoolPolicy = GeometryPoolPolicy::Inherit;
        // Generate missing LOD meshes during CPU preparation. Explicit
        // authored LOD chains always win; generated LODs never merge nodes.
        bool autoLod = true;
        // Dynamic CPU-authored model vertices may be patched via Device::updateBuffer.
        // Such models must own their GPU VB instead of sharing an immutable pool page.
        bool allowGeometryPool = true;
        float maxExtent = 20.0f;
        std::vector<std::string> preserveNodes; // preserve node and its descendants by exact name
        // CPU-side instance counts, not GPU draw calls (shadows and instancing differ).
        size_t primitivesBefore = 0, primitivesAfter = 0;
        bool compacted = false;
        std::string reason;
        bool independentShadowLod = false; // opt-in camera/shadow mesh selection
    } batching;
    struct AutoLodInfo {
        bool attempted = false;
        size_t generatedMeshes = 0, generatedLevels = 0;
        uint64_t addedIndices = 0;
        std::string reason; // e.g. source already has LOD, unsupported model
    } autoLod;
    bool uploadPrepared = false;
    // Monotonic content revision used by opt-in CPU caches. In-place changes to
    // bind transforms, nodes or geometry must call markGeometryChanged().
    // Material factors alone do not alter cached geometric transforms.
    // Only actual source Models own an epoch; borrowed STRATA aliases hold
    // a weak proof from their sidecar, never a texture-cache ownership lease.
    mutable ModelImageAliasEpoch imageAliasEpoch;
    std::weak_ptr<const PortableImageAliasProof> portableImageAliasProof;
    bool hasPortableImageAlias() const noexcept {
        const std::weak_ptr<const PortableImageAliasProof> empty;
        return portableImageAliasProof.owner_before(empty)||empty.owner_before(portableImageAliasProof);
    }
    uint64_t geometryRevision = 1;
    std::shared_ptr<const SunVsmSkinCatalog> sunVsmSkinCatalog;
    std::shared_ptr<const SunVsmBakedCatalog> sunVsmBakedCatalog;
    // Optional bounded, CPU-only chart certificate for the exact uploaded
    // graph geometry; never retains source vertices/indices or RHI ownership.
    std::shared_ptr<const macro::SurfaceRayPlanarCatalog> macroSurfaceRayPlanarCatalog;
    std::shared_ptr<const macro::SurfaceRayStrataAliasCatalog> macroSurfaceRayStrataAliasCatalog; // selected sidecar proof, CPU only
    void markGeometryChanged() noexcept {
        sunVsmSkinCatalog.reset();
        sunVsmBakedCatalog.reset();
        macroSurfaceRayPlanarCatalog.reset();
        macroSurfaceRayStrataAliasCatalog.reset();
        imageAliasEpoch.invalidate();
        if (++geometryRevision == 0) ++geometryRevision;
    }
    // Explicit identity revision for the materials, texture bindings, and
    // shader graphs belonging to this Model. Call after in-place edits or
    // texture content updates that preserve GPU handle IDs. Needed only for
    // the opt-in versioned material-owner cache; ordinary batching still
    // validates live GPU state each draw.
    uint64_t materialRevision = 1;
    void markMaterialChanged() noexcept {
        imageAliasEpoch.invalidate();
        if (++materialRevision == 0) ++materialRevision;
    }
    std::shared_ptr<GeometryData> geometry;
    std::string path;
    std::vector<Node> nodes;
    std::vector<ModelLight> lights; // callers select a light budget; drawModel does not add lights implicitly
    std::vector<int> order;            // node indices, parents before children (finalize())
    std::vector<mat4> bindWorld;       // node world matrices of the bind pose (finalize())
    std::vector<MeshDef> meshes;
    std::vector<Material> materials;   // never empty after loading (a default material is added)
    std::vector<Image> images;
    std::map<std::string, int> imageAliases; // asset-authored names for texture and image references
    std::vector<Skin> skins;
    std::vector<AnimClip> clips;
    MaterialTechniques materialTechniques;
    std::vector<std::string> variants; // KHR_materials_variants names
    std::vector<ModelVertex> vertices; // CPU copy, released after upload
    std::vector<uint32_t> indices;
    gfx::BufferHandle vb, ib;
    // Shared rigid geometry arena. Index values are model-relative; the renderer
    // adds gpuFirstIndex to each Primitive range and gpuBaseVertex on draw.
    // An empty page means legacy dedicated per-model buffers.
    std::shared_ptr<GeometryPoolPage> geometryPoolPage;
    uint32_t gpuBaseVertex = 0, gpuFirstIndex = 0;
    // Byte extents of the reserved rigid geometry page pair, retained after
    // uploadModel releases CPU vertices/indices. Zero for dedicated models.
    uint32_t gpuPoolVertexBytes = 0, gpuPoolIndexBytes = 0;
    float3 boundsMin, boundsMax;       // model space, bind pose (all meshes under their nodes)
    gfx::TextureHandle morphTex;       // RGBA32F deltas of every morphing primitive (2 texels per vertex and target)
    int morphTexWidth = 0;
    // Clips baked into joint matrices (bakeAnimations, Animation.h): crowds skin from a texture and
    // draw instanced. Row 0 is the bind pose; each row holds 3 texels (matrix rows) per skin joint.
    struct Baked {
        gfx::TextureHandle tex;
        int skin = -1, joints = 0, rows = 0;
        float fps = 30;
        struct Clip { int firstRow = 0, frames = 1; };
        std::vector<Clip> clips;
        std::vector<float> pending; // optional CPU preparation by a loading worker; freed after upload
    } baked;

    int findNode(const std::string& name) const;
    int findClip(const std::string& name) const;     // exact, then case-insensitive
    int findImage(const std::string& name) const;
    int findMaterial(const std::string& name) const;
    int findVariant(const std::string& name) const;
    bool skinned() const { return !skins.empty(); }
    // Children lists, evaluation order, primitive and model bounds. Loaders call it.
    void finalize();
};

inline PortableImageAliasProof::PortableImageAliasProof(const Model& source,
        const gfx::Device& device,std::weak_ptr<const uint8_t> epoch) noexcept
    :source_(&source),device_(&device),epoch_(std::move(epoch)),
     thread_(std::this_thread::get_id()),geometryRevision_(source.geometryRevision),
     materialRevision_(source.materialRevision) {}
inline const Model* PortableImageAliasProof::source(const gfx::Device* device) const noexcept {
    // Never dereference a source after its address identity expired, or on
    // a foreign thread/device. Mutations and destruction are owner-thread only.
    if(!active_.load(std::memory_order_acquire)||thread_!=std::this_thread::get_id()||
       (device&&device!=device_)||epoch_.expired())return nullptr;
    return source_->geometryRevision==geometryRevision_&&source_->materialRevision==materialRevision_
        ?source_:nullptr;
}

// Shared render-time resolution under the existing joined Model reader
// contract. Ordinary imported images and legacy untracked graph images retain
// their index semantics; tracked procedural images require the original pin.
// The material itself retains that pin for the duration of the draw.
inline constexpr size_t proceduralMaterialChannel(int Material::* slot) noexcept {
    return slot==&Material::baseTex?0:slot==&Material::normalTex?1:
           slot==&Material::mrTex?2:slot==&Material::occlusionTex?3:
           slot==&Material::emissiveTex?4:slot==&Material::teamTex?5:6;
}
// Explicit authored/imported texture assignment never inherits a procedural
// generation, even when a loader returns the same numerical index. Copies
// of the previous material retain their immutable pin set.
inline void setImportedMaterialImage(Material& material,int Material::* slot,int index){
    const auto channel=proceduralMaterialChannel(slot);
    if(channel>=6)throw std::invalid_argument("invalid imported material slot");
    if(material.proceduralGraphPins&&(*material.proceduralGraphPins)[channel]){
        auto pins=withGraphMaterialPin(material.proceduralGraphPins,channel,{});
        bool any=false;
        for(const auto& pin:*pins)if(pin){any=true;break;}
        material.proceduralGraphPins=any?std::move(pins):GraphMaterialPins{};
    }
    if(slot==&Material::normalTex){
        material.macroSurfaceRay.reset(); // an explicit assignment is not graph publication
        if(material.normalTex!=index)material.macroDerivedHeightTex=-1;
    }
    material.*slot=index;
}
// Runtime generated images are never file-cache identities, even if a
// malformed native descriptor supplies a file key or forgets its flag.
inline bool runtimeGraphImage(const Image& image)noexcept{
    return image.proceduralGraphImage||image.proceduralGraphRetired||
           bool(image.proceduralGraphPin)||image.name.rfind("#texture-graph/",0)==0;
}
inline const Image* resolveMaterialImageIndex(const Model& model,int index,
        const GraphImagePin* original=nullptr) noexcept {
    if(index<0||size_t(index)>=model.images.size())return nullptr;
    const auto& image=model.images[size_t(index)];
    if(image.proceduralGraphRetired)return nullptr;
    if(image.proceduralGraphPin&&(!original||!*original||
       original->owner_before(image.proceduralGraphPin)||
       image.proceduralGraphPin.owner_before(*original)))return nullptr;
    return &image;
}
inline const Image* resolveMaterialImage(const Model& model,const Material& material,
        int Material::* slot) noexcept {
    const auto channel=proceduralMaterialChannel(slot);
    if(channel>=6)return nullptr;
    const auto* pin=material.proceduralGraphPins?&(*material.proceduralGraphPins)[channel]:nullptr;
    const auto* image=resolveMaterialImageIndex(model,material.*slot,pin);
    return image&&(image->macroNormalRelief||(image->gpuNormalXY&&slot!=&Material::normalTex))?nullptr:image;
}
inline bool resolvedLinearColor(const Model& model,const Material& material,int Material::* slot) noexcept {
    const auto* image=resolveMaterialImage(model,material,slot);
    return image&&image->tex.valid()&&(image->proceduralLinearRadiance||image->importedLinearRadiance);
}
inline bool resolvedBc5Normal(const Model& model,const Material& material) noexcept {
    const auto* image=resolveMaterialImage(model,material,&Material::normalTex);
    return image&&image->tex.valid()&&image->gpuNormalXY;
}
inline bool resolvedLinearEmissive(const Model& model,const Material& material) noexcept {
    return resolvedLinearColor(model,material,&Material::emissiveTex);
}
inline bool resolvedLinearBaseColor(const Model& model,const Material& material) noexcept {
    return resolvedLinearColor(model,material,&Material::baseTex);
}
inline gfx::TextureHandle resolvedMaterialTexture(const Model& model,const Material& material,
        int Material::* slot,gfx::TextureHandle fallback={}) noexcept {
    const auto* image=resolveMaterialImage(model,material,slot);
    return image&&image->tex.valid()?image->tex:fallback;
}
// Explicit HDR graph slots retain the original generation pin. Imported
// sources have no pin, and naked procedural indices never resolve.
inline gfx::TextureHandle resolvedGraphSourceTexture(const Model& model,const Material& material,
        size_t slot,gfx::TextureHandle fallback={}) noexcept {
    const auto* image=slot<4?resolveMaterialImageIndex(model,material.graphTextures[slot],&material.graphSourcePins[slot]):nullptr;
    if(image&&(image->gpuNormalXY||image->macroNormalRelief))return fallback;
    if(image&&material.shaderGraph&&(material.shaderGraph->linearRadianceSlots&(1u<<slot))&&
       !(image->proceduralLinearRadiance||image->importedLinearRadiance))return fallback;
    return image&&image->tex.valid()?image->tex:fallback;
}
inline gfx::TextureHandle resolvedMaterialAlphaCoverage(const Model& model,const Material& material) noexcept {
    const auto* image=resolveMaterialImage(model,material,&Material::baseTex);
    return image?image->virtualAlphaMask:gfx::TextureHandle{};
}

using FileReader = std::function<bool(const std::string& path, std::string& out)>;

// Loads .gltf / .glb / .obj / .fbx by extension. Throws std::runtime_error with a readable message
// ("models/knight.glb: accessor 3 out of range"). Unsupported optional features are reported in
// `warnings` and skipped (morph targets, compressed meshes fall back to an error).
std::unique_ptr<Model> loadModel(const std::string& path, const FileReader& read, std::vector<std::string>* warnings = nullptr, std::shared_ptr<ModelTextureCache> textures = {});
std::unique_ptr<Model> loadGltf(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> loadObj(const std::string& path, const std::string& text, const FileReader& read, std::vector<std::string>* warnings);
// FBX (binary / ASCII) through ufbx; converted to Y up, right-handed, metres.
std::unique_ptr<Model> loadFbx(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
// Voxels: MagicaVoxel .vox (scene graph -> nodes, palette colours as vertex colours) and
// Tiberian Sun / Red Alert 2 .vxl (+ .hva section transforms next to it, + palette).
std::unique_ptr<Model> loadVox(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> loadVxl(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
// Interchange: Stanford .ply (ASCII / binary), .stl (ASCII / binary), 3D Studio .3ds, Collada .dae.
std::unique_ptr<Model> loadBsp(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> loadPly(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> loadStl(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> load3ds(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> loadDae(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
// Classic unit formats, read from the user's own copy of a game (never committed): Warcraft III
// .mdx / .mdl (+ .blp textures), Total Annihilation .3do, C&C Generals .w3d (+ .dds / .tga).
std::unique_ptr<Model> loadMdx(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> loadMdl(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> load3do(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
std::unique_ptr<Model> loadW3d(const std::string& path, const std::string& bytes, const FileReader& read, std::vector<std::string>* warnings);
// Formats the runtime does not read (.blend, .lwo, .x, .ms3d, ...) are converted to glTF on the
// host (tools/models/modelconv, assimp); the converted file sits next to the source as
// "<file>.glb" and loadModel picks it up for the original path.
bool isNativeModelFormat(const std::string& path);

// Textures of classic formats (decodeImage detects them by magic): Blizzard BLP1 / BLP2 and DDS
// (DXT1/3/5, BC4/5, uncompressed). Return false when the bytes are not that format or broken.
bool decodeBlp(const std::string& bytes, Image& out);
bool decodeDds(const std::string& bytes, Image& out);

// PNG / JPEG / TGA from memory into RGBA8. Returns false on failure.
bool decodeImage(const std::string& bytes, Image& out);
// Explicit material loader preserves EXR/RGBE in linear half float; ordinary raster decoding stays unchanged.
bool decodeMaterialImage(const std::string& bytes, Image& out);
// Bounded standard raster decode; refuses non-PNG/JPEG and preflights extent before allocation.
bool decodeTextureGraphRaster(const std::string& bytes, size_t maxPixels, Image& out);

// Builds a model from named procedural parts (one node per part). Colors of the builder are
// treated as sRGB and converted to linear vertex colors.
struct ModelPart { std::string name; const MeshBuilder* mesh; Material material; mat4 xf; };
std::unique_ptr<Model> modelFromParts(const std::string& name, const std::vector<ModelPart>& parts);

// Missing tangents for normal mapping (per-vertex, from UVs).
void generateTangents(std::vector<ModelVertex>& v, const std::vector<uint32_t>& idx, uint32_t first, uint32_t count);

// GPU resources. Textures get mipmaps. CPU copies are released unless keepCpu.
// Authoring keepPickingGeometry retains vertices/indices/morph data and only
// cutout/blended base-alpha image pixels; other texture CPU copies still release.
void prepareModelUpload(Model& m); // CPU only: safe before main-thread upload
// A speculative model import may borrow already resident shared textures,
// but must not create new entries in the live shared GPU texture cache.
// Pass publishSharedTextures=false only when an external host owns a staged
// Model and can retire the entire Model on abort after a real GPU barrier.
bool uploadModel(gfx::Device& dev, Model& m, bool keepCpu = false,
                 bool publishSharedTextures = true, bool keepPickingGeometry = false,
                 bool immutableVertexFetchOnly = false);
bool readModelImage(const std::string& path, const FileReader& read, Image& image);
// Upload one host-staged image without touching any live Model::images vector.
// Returns false if the GPU did not create a valid texture handle.
bool uploadStandaloneImage(gfx::Device& dev, Image& image);
int addImage(gfx::Device& dev, Model& m, Image img);   // extra texture for material overrides; returns index
// Unique owned model data (dedicated non-pooled vb/ib, nonborrowed images,
// morph/baked textures). Shared model texture cache and pooled geometry pages
// belong to their own owners and MUST NOT be counted through Model.
void appendModelOwnedGpuMemory(const Model& m, GpuOwnedMemoryCounter& counter);
void releaseModel(gfx::Device& dev, Model& m);

} // namespace aiverse::render
