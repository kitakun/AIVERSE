// Dynamic point lights that stay cheap on old mobile GPUs.
//
// Every tier uses a world-space light map: each frame the lights are splatted as additive radial
// quads into a small RGBA8 texture laid over the visible ground (XZ plane). The lit and model
// shaders add that light with ONE texture fetch per pixel, however many lights there are. Values
// are stored as light / kMapRange so an 8-bit target still holds overbright light. Low refreshes
// the map every other frame (the map is world-aligned, so a one-frame-old map stays in place).
// High additionally adds per-pixel detail for the kMaxPixelLights most important lights (N.L
// shaping around the map's light, specular). Every light always stays in the map, so a light moving
// in or out of the per-pixel set only changes fine detail, never the brightness (no flicker); the
// set is picked by stable importance (no fire flicker) with hysteresis on PointLight::key.
// Halos: optional camera-facing additive glows around lights (a cheap stand-in for bloom).
// Night glow: emissive materials are boosted by (1 + nightGlow) — windows light up at night.
// Spot shadow (High): the most important spot light renders a 512² depth map of the shadow
// casters; its pool in the light map is splatted with that shadow (one compare per light-map
// texel), so buildings and units cast shadows into a searchlight beam on every lit surface without
// any extra texture in the terrain / model shaders. That spot is left out of the per-pixel set.
// Reflections: glossy / metallic materials get highlights from the lights and mirror the lit ground
// along the reflected ray (Medium+, one fetch). High: water gets a real planar reflection of the
// units, buildings and light glows (mirrored pass at half resolution, terrain and effects skipped).
//
// Owned by Renderer3D (`Renderer3D::lights`): add lights between beginScene() and render().
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <span>
#include <memory>
#include "../gfx/Gfx.h"
#include "Math3D.h"
#include "ShadowVisibilityProvider.h"
#include "StaticLightGrid.h"
#include "InteriorVolumes.h"
#include "GpuOwnedMemory.h"
#include "OffscreenTargetLifetime.h"

namespace aiverse::render {
class LocalVsmCasterPages;
struct LocalVsmLegacyLightMapState;
struct LocalShadowProjectionSet;
struct LocalShadowRequest;
struct LocalVsmSurfacePacket;

enum class IndirectQuality { Off, Mobile, High };

enum class LightQuality { Off, Low, Medium, High };

struct PointLight {
    float3 pos;
    float radius = 3;            // world units; light reaches zero here
    float3 color{1, 0.75f, 0.5f};
    float intensity = 1;         // overbright allowed (clamped to kMapRange in the map)
    float priority = 0;          // added to the score when picking per-pixel lights (High)
    float halo = 0;              // > 0: camera-facing glow of this world size around pos
    float haloAlpha = 1;         // halo brightness (display space, additive)
    // Spot light (cosOuter > -1): a cone along `dir`; full light inside cosInner, none outside cosOuter.
    float3 dir{0, -1, 0};
    float cosOuter = -2, cosInner = -2;
    float groundY = -1e9f;       // ground under the light (light map projection of spots); default: pos.y - 1
    float beam = 0;              // spot: strength of the visible light shaft (display space, additive)
    uint32_t key = 0;            // stable id across frames (0 = none): keeps a per-pixel slot (hysteresis)
    float rank = -1;             // importance for the per-pixel slots (>= 0: instead of intensity, e.g. without flicker)
    // Area source for LumaWeave direct lighting (the legacy light map shades it
    // as a point at `pos`): sourceRadius > 0 = sphere, halfLength > 0 = tube
    // along `dir` (a tube is never a spot).
    float sourceRadius = 0, halfLength = 0;
    // Explicit local VSM opt-in. key must be stable/nonzero; owner advances
    // lifetime when recycling a key for another ECS light. No legacy light
    // automatically becomes a shadow caster.
    uint64_t virtualShadowLifetime=0;
    ShadowVisibilityMode shadowMode=ShadowVisibilityMode::Auto; // local VSM selection only until consumer integration

    // Toon lamps only (hook 29): a horizontal panel of these half sizes (x, z) instead of a point, and the room the light stays in
    // (min x, min z, max x, max z); an empty rectangle means no walls.
    float panelX = 0, panelZ = 0;
    float4 room{0, 0, 0, 0};
    float floorBeyond = 0;       // hook 42: > 0: farther than this sideways it only lights surfaces that face up
    float brightness = 1;        // hook 50: 0..1, dims the lit steps themselves; only with floorBeyond (such a light has no panel)

    void makeSpot(float3 direction, float coneAngleDeg, float softness = 0.6f) {
        dir = normalize(direction);
        const float half = coneAngleDeg * 0.5f * 0.0174532925f;
        cosOuter = std::cos(half);
        cosInner = std::cos(half * (1.0f - std::clamp(softness, 0.02f, 1.0f)));
    }
    bool spot() const { return cosOuter > -1.5f; }
};

// Light uniform block (U2 of the lit shader, U4 of the model shader; std140 and MSL match).
struct LightUniforms {
    float map[4];                // origin.x, origin.z, 1 / extent, enabled
    float info[4];               // x per-pixel light count, y map range, z uv flipY, w night glow
    float cloud[4];              // noise offset.xz, noise scale, coverage 0..1
    float sky[4];                // x cloud shadow strength 0..1, y water reflection strength, zw 1 / view size
    float env[4];                // x environment reflections (glossy materials sample the light map),
                                 // yzw day/night tint for unlit (2D sprite) shaders
    float pos[8][4];             // xyz, radius
    float col[8][4];             // rgb * intensity, spot cosInner
    float gridOrigin[4], gridSize[4]; // static point-light atlas, zero size disables
    float giPoint[4], giSun[4], giSky[4]; // RGB source multipliers; giPoint.w = indirect quality.
    float spot[8][4];            // spot direction xyz, cosOuter (< -1.5: point light)
    float interiorInfo[4];       // x interior volume count; y NEREID planar suppression (zero = legacy); w toon lamp entries in interior[]
    float interior[kMaxInteriorVolumes * 4][4]; // toon lamps (hook 26) or per volume: centre.xyz skyVisibility, halfSize.xyz blend, portal.xyz radius, cos/sin yaw
    // Hook 29, two entries per toon lamp: panel half sizes xz (zw unused), room min xz + max xz. Entry 0 = ramp: steps, softness of a
    // step's edge, how much the angle of the surface counts (0: round pools by distance only), how bright the low steps are (0.35 usual).
    float lampShape[kMaxInteriorVolumes * 8][4];
};

// What the lights cost this frame (Lighting window, benchmarks). Times are CPU (building and
// submitting the passes); the RHI has no GPU timers.
struct LightStats {
    int lights = 0, perPixel = 0, mapQuads = 0, halos = 0, beams = 0, decals = 0;
    int mapSize = 0, reflW = 0, reflH = 0;
    bool mapDrawn = false, reflection = false;
    bool nereidDualReflection=false,nereidReflectionPromoted=false;
    int nereidSecondaryW=0,nereidSecondaryH=0;
    uint64_t nereidReflectionPairBytes=0;
    float mapMs = 0, reflMs = 0;
    int localVsmMapLights=0,localVsmMapDraws=0; // encoded map splats, not resident pixel hits
};

class LightSystem {
public:
    static constexpr int kMaxPixelLights = 8;
    static constexpr float kMapRange = 4.0f;
    static constexpr size_t kMaxLights = 1024;

    // Borrow the owning Renderer3D pool; never create a second GPU epoch.
    // Set before init, clear only after normal lights.shutdown().
    void setTargetRetirement(OffscreenTargetRetirement* owner) noexcept {
        targetRetirement_=owner;
    }
    // Standalone hosts without a renderer-owned GPU retirement queue may
    // orphan a texture rather than free it without a proven idle barrier.
    uint64_t standaloneTargetOrphans() const noexcept { return standaloneTargetOrphans_; }
    uint64_t standaloneRetirementIdleFailures() const noexcept {
        return standaloneRetirementIdleFailures_;
    }
    bool init(gfx::Device& dev);
    void shutdown();
    void setQuality(LightQuality q);
    // The light map covers at least this many metres around the view target (0: only the camera's ground footprint).
    // A close third-person camera has a tiny footprint, so lamps further than ~10 m fell off the map; the actor client
    // asks for 128 m.
    void setMapMinExtent(float metres) { mapMinExtent_ = std::clamp(metres, 0.0f, 256.0f); }
    LightQuality quality() const { return quality_; }
    static LightQuality defaultQualityFor(const gfx::Device& dev, bool mobile);
    // Opt-in HDR replacement (High, or Medium with Mobile GI) for dynamic point-light map/detail; immutable sources only.
    // Optional baked opaque point shadows. Low/LDR keep the existing bounded dynamic path.
    bool setStaticPointLights(const std::vector<PointLight>& lights, float cellSize=2, const std::vector<StaticPointShadow>* shadows=nullptr, const StaticDiffuseField* diffuse=nullptr);
    bool setStaticLightGrid(const StaticLightGrid& grid);
    // Hosts that compile GL shaders with AIVERSE_NO_LIGHT_GRID (LightShaders.h) call this with false:
    // a non-empty grid is then refused, because the programs hold no code that reads it.
    void setStaticLightGridShaders(bool on) { staticGridShaders_ = on; }
    // Re-uploads only the atlas rows holding `changedTexels` of a grid already passed to
    // setStaticLightGrid (same layout), e.g. after StaticLightGrid::setLightScale. No rebake; baked
    // shadows stay. Falls back to a full upload when the backend rejects region updates.
    bool updateStaticLightGrid(const StaticLightGrid& grid, const std::vector<uint32_t>& changedTexels);
    void setIndirectQuality(IndirectQuality q) { indirectQuality_=q; }
    bool setStaticRadiance(float3 points, float3 sun, float3 sky);
    bool hasStaticLightGrid()const noexcept{return staticGrid_.valid();}
    bool staticPointLightsActive() const { return staticGrid_.valid() && linearScene_ && (quality_ == LightQuality::High || (quality_ == LightQuality::Medium && indirectQuality_ == IndirectQuality::Mobile)); }
    void setNightGlow(float g) { nightGlow_ = g; }   // extra emissive multiplier (0 by day)
    // Rooms that do not see the open sky (InteriorVolumes.h): the hemisphere ambient is occluded inside,
    // let in again near their doorways. At most kMaxInteriorVolumes; false (unchanged) when invalid.
    bool setInteriorVolumes(const std::vector<InteriorVolume>& volumes) {
        if (volumes.size() > size_t(kMaxInteriorVolumes)) return false;
        for (const auto& v : volumes) if (!interior_volume::validate(v).empty()) return false;
        interiorVolumes_ = volumes; return true;
    }
    const std::vector<InteriorVolume>& interiorVolumes() const { return interiorVolumes_; }
    // Toon materials shade the nearest lamps per pixel (hook 26): up to 47, packed into the interior volume slots, so it
    // only works while there are no interior volumes. Off by default; the light map stays the fallback for far lamps.
    void setToonLamps(bool on, int maxLamps = 47) { toonLampLimit_ = on ? std::clamp(maxLamps, 1, 47) : 0; }
    // Hook 34: the `lamps` (up to 4) toon lamps nearest to the view target that allow it (shadowMode not Off) cast shadows, each through
    // its own map of what is below it; they replace the sun shadow map. `range`: beyond it (metres, seen from above) a shadow has faded
    // out; `light`: what is left in a shadow (0 = black). 0 lamps = off. Not on Metal yet.
    void setToonLampShadows(int lamps, float range, float light) {
        lampShadowLimit_ = std::clamp(lamps, 0, 4); lampShadowRange_ = std::max(range, 1.0f); lampShadowLight_ = std::clamp(light, 0.0f, 1.0f);
    }
    bool toonLampShadows() const { return lampShadowLimit_ > 0 && toonLampLimit_ > 0; }
    size_t pickLampShadows();                    // before the shadow pass; how many tiles to draw
    mat4 lampShadowMatrix(size_t tile) const;    // tile 0..3 = left to right, top to bottom in a 2 x 2 atlas
    // Hook 29: steps of the ramp (1..8; 0 = the material's own cel thresholds, hook 34), softness of their edges (0..0.5), how much the surface angle counts (0..1), brightness of the low steps (0..1).
    void setToonRamp(float steps, float softness, float facing, float low) {
        toonRamp_ = {std::clamp(std::round(steps), 0.0f, 8.0f), std::clamp(softness, 0.001f, 0.5f), std::clamp(facing, 0.0f, 1.0f), std::clamp(low, 0.0f, 1.0f)};
    }
    void setUnlitTint(float3 t) { unlitTint_ = t; }  // 2D sprites have no sun: day/night is a tint
    float nightGlow() const { return nightGlow_; }
    // Cloud shadows on the sun: coverage 0..1, strength 0..1 (0 = off), drift offset in world units.
    void setClouds(float coverage, float strength, float scale, float offsetX, float offsetZ);

    // Camera-neutral prepared lighting. Capture after all scene light producers
    // have run, then replay after each secondary camera's beginScene().
    // Camera-space maps, spot selection and halo geometry remain per-view.
    struct PreparedFrame {
        struct Contact {
            float3 center;
            float halfX=0, halfZ=0, strength=0;
            bool box=false;
            float softness=0.5f;
        };
        std::vector<PointLight> lights;
        std::vector<Contact> contacts;
        float nightGlow=0;
        float3 unlitTint{1,1,1};
        float cloud[4]{};
        float cloudStrength=0;
        bool waterReflections=true;
    };
    PreparedFrame capturePrepared() const;
    // Allocation-free owner-thread exchange for aborted scene preparation.
    void swapPrepared(PreparedFrame& frame) noexcept;
    void replayPrepared(const PreparedFrame& frame);

    void begin(const Camera& cam, float aspect);  // Renderer3D::beginScene
    void add(const PointLight& l);
    void add(float3 pos, float radius, float3 color, float intensity = 1) { add(PointLight{pos, radius, color, intensity}); }
    size_t count() const { return lights_.size(); }
    std::span<const PointLight> submittedLights()const{return lights_;}
    // Glow sprite only (no light, not counted): e.g. the visible emitter of a
    // light shaded by another owner (LumaWeave). Same look as PointLight::halo.
    void addHalo(float3 pos, float size, float3 color, float alpha = 1);
    size_t haloOnlyCount() const { return haloOnly_.size(); }
    const LightStats& stats() const { return stats_; }
    // Own GPU allocations only: light maps, spot/planar reflections,
    // static light atlas, owned light-vertex streaming buffers.
    // All values are known lower bounds, not device total VRAM.
    GpuOwnedMemoryStats ownedGpuMemoryStats() const;
    void noteReflectionTime(float ms) { stats_.reflMs = ms; }

    // Renderer3D::render, after the sun shadow pass: picks the spot that gets a shadow this frame
    // (High). True: the caller renders the casters into spotShadowPass() with spotShadowMatrix().
    bool prepareSpotShadow();
    // Conservative read-only admission before the actual spot selection.
    // False means no currently submitted candidate for this pass.
    bool spotShadowRequested()const {
        return quality_==LightQuality::High&&dev_&&spotShadow_.valid()&&spotShadowSize_>=64&&
            std::any_of(lights_.begin(),lights_.end(),[](const PointLight& l){
                return l.shadowMode!=ShadowVisibilityMode::Off&&l.spot()&&l.intensity>=0.2f&&(l.rank>=0?l.rank:l.intensity)>0.f&&l.radius>0.f;
            });
    }
    void invalidateSpotShadowForFrame()noexcept{shadowLight_=-1;}
    gfx::PassDesc spotShadowPass() const;
    // Diagnostic only; call after the renderer's spot and main encoders
    // are closed. Does not expose the owned texture or wait for the GPU.
    bool requestSpotShadowDepthReadback(gfx::Device::DepthReadFn callback) const;
    int spotShadowSize() const { return spotShadowSize_; }
    const mat4& spotShadowMatrix() const { return spotVP_; }
    // Current-frame borrow, after the ordinary spot pass; no Luma ownership.
    bool acceptLocalVsmLightMap(const LocalVsmCasterPages& owner);
    bool buildLocalVsmSurfacePacket(const LocalVsmCasterPages& owner,LocalVsmSurfacePacket& out)const;
    bool localVsmGroundRequests(const LocalShadowProjectionSet&,std::vector<LocalShadowRequest>& out)const;
    void clearLocalVsmLightMap()noexcept{localVsmMap_.reset();}
    void renderMap();            // Renderer3D::render, before the main pass (own render pass)
    // After setPipeline() of a lit pipeline: light uniforms + light map texture (+ the water
    // reflection texture for the lit shader).
    // mapReflections=false: no light-map glossy reflection estimate (l_env.x = 0) for this bind (RT reflections).
    void bind(int uniformSlot = 2, int textureSlot = 1, int reflectionSlot = -1, bool mapReflections = true);
    // The same light block + light texture (static grid / light map / black) that bind() sets, for a
    // consumer outside the raster pipelines (RT reflection hits, RtReflections.h). Same values as the
    // frame's lit draws; false without a device.
    bool rayTracingSnapshot(LightUniforms& uniforms, gfx::TextureHandle& texture);
    // Borrow already rendered current-view lighting, without water or
    // approximate reflected light-map lobes.
    bool rasterSurfaceLightingAvailable()const noexcept{return dev_&&black_.valid();}
    bool rasterSurfaceSnapshot(gfx::Device& d,LightUniforms& uniforms,gfx::TextureHandle& texture);
    // Post target negotiation can change the static-grid choice.
    void refreshRasterSurfaceMapIfNeeded();

    // Planar water reflection (Renderer3D::renderReflection): High tier only.
    void setLinearScene(bool on) { linearScene_ = on; }
    void setWaterReflections(bool on) { reflectOn_ = on; }
    bool waterReflections() const { return reflectOn_; }
    bool reflectionsWanted() const { return reflectOn_ && quality_ == LightQuality::High && dev_; }
    bool beginReflection(int viewW, int viewH, float3 clearColor,int divisor=2); // opens scaled pass
    void endReflection();
    // Per prepared view; only resolved-normal (tagged NEREID) water reads it.
    void setNereidReflectionWeight(float weight);
    void releaseNereidSecondaryReflection();
    void orientNereidReflectionPair(int viewW,int viewH,int primaryDivisor,int secondaryDivisor);
    bool beginNereidSecondaryReflection(int viewW,int viewH,float3 clear,int divisor);
    void endNereidSecondaryReflection();
    bool promoteNereidSecondaryReflection();
    void activateNereidDualReflection(float secondaryWeight,uint64_t pairBytes);
    bool nereidDualReflectionReady()const{return reflReady_&&secondaryReady_&&stats_.nereidDualReflection;}
    void bindNereidSecondaryReflection(int slot);

    // Diagnostic only: read the *actual planar reflection RTT* after
    // Renderer3D::render() finishes. Fails rather than substitute screen
    // pixels when the LDR reflection target is not current/available.
    // Does not give ownership of reflColor_ to the caller.
    bool requestPlanarReflectionColorReadback(gfx::Device::ColorReadFn callback) const;
    void drawHalos(const mat4& viewProj, bool decals = true);  // inside the main pass, after the opaque scene

    // Contact shadows / AO: soft dark decals on the ground under objects (all tiers, very cheap).
    // center on the ground; half extents along world X / Z; box = rounded rectangle (buildings).
    void addContactShadow(float3 center, float halfX, float halfZ, float strength, bool box = false, float softness = 0.5f);
    void setContactShadows(bool on) { contact_ = on; }
    bool contactShadows() const { return contact_; }

private:
    // spot: direction + height above ground, cone (cosOuter, cosInner, radius) — cosOuter < -1.5 = point;
    // light position xz, ground y, shadowed flag (the spot that has the shadow map)
    struct MapVertex { float x, y, u, v, r, g, b, a, dx, dy, dz, h, co, ci, rad, pad, lx, lz, gy, sh; };
    struct HaloVertex { float x, y, z, u, v, r, g, b, a; };
    void createMap(int size);
    void retireTarget(gfx::TextureHandle color,
                      gfx::TextureHandle depth={}) noexcept;
    // Dynamic vertex data is appended (ring) instead of rewritten: Metal keeps one copy of a dynamic
    // buffer per frame in flight, so two uploads in one frame (water reflection + main pass, or the
    // editor's two views) would overwrite each other. Returns the byte offset to draw from.
    size_t stream(gfx::BufferHandle buf, size_t& cursor, size_t capacity, const void* data, size_t bytes);
    void pickPixelLights();

    gfx::Device* dev_ = nullptr;
    OffscreenTargetRetirement* targetRetirement_=nullptr; // borrowed
    uint64_t standaloneTargetOrphans_=0,standaloneRetirementIdleFailures_=0;
    gfx::ShaderHandle shader_, haloShader_;
    gfx::ShaderHandle localVsmMapShader_{};
    gfx::PipelineHandle localVsmMapPipe_{};
    bool localVsmMapAttempted_=false;
    std::shared_ptr<LocalVsmLegacyLightMapState> localVsmMap_;
    bool ensureLocalVsmMapPipeline();
    gfx::PipelineHandle pipe_, haloPipe_;
    gfx::BufferHandle vb_, haloVB_;
    size_t vbCursor_ = 0, haloCursor_ = 0, beamCursor_ = 0, decalCursor_ = 0;
    size_t vbCap_ = 0, smallCap_ = 0;
    gfx::TextureHandle map_, mapDepth_, black_, spotShadow_;
    int spotShadowSize_ = 0, shadowLight_ = -1;       // index in lights_ of the shadowed spot
    uint32_t shadowKey_ = 0;
    mat4 spotVP_;
    void createSpotShadow(int size);
    int mapSize_ = 0;
    LightQuality quality_ = LightQuality::Medium;
    IndirectQuality indirectQuality_=IndirectQuality::High;
    float3 pointScale_{1,1,1}, sunScale_{}, skyScale_{};
    float originX_ = 0, originZ_ = 0, extent_ = 64;   // wanted this frame
    float mapMinExtent_ = 0;
    float mapX_ = 0, mapZ_ = 0, mapExtent_ = 64;      // what the map texture holds
    float3 focus_, camRight_{1, 0, 0}, camUp_{0, 1, 0};
    std::vector<PointLight> lights_;
    std::vector<PointLight> haloOnly_;   // addHalo: glow sprites without light
    std::vector<PreparedFrame::Contact> contacts_;
    std::vector<uint8_t> perPixel_;
    std::vector<uint32_t> prevKeys_;   // per-pixel set of the last frame (sorted)
    std::vector<MapVertex> verts_;
    std::vector<HaloVertex> halos_, decals_;
    gfx::ShaderHandle decalShader_, beamShader_;
    gfx::PipelineHandle decalPipe_, beamPipe_;
    std::vector<HaloVertex> beams_;
    gfx::BufferHandle beamVB_;
    gfx::BufferHandle decalVB_;
    bool contact_ = true;
    gfx::TextureHandle reflColor_, reflDepth_,secondaryReflColor_,secondaryReflDepth_;
    int reflW_ = 0, reflH_ = 0,secondaryReflW_=0,secondaryReflH_=0;
    float viewW_ = 1, viewH_ = 1;
    bool linearScene_ = false, reflectionLinear_ = false;
    bool reflectOn_ = true, reflReady_ = false;
    float nereidReflectionSuppression_=0.f,secondaryMix_=0.f;
    bool secondaryLinear_=false,secondaryReady_=false;
    void swapReflectionTargets();
    gfx::TextureHandle staticGrid_;
    bool staticGridShaders_ = true;
    float4 gridOrigin_{},gridSize_{};
    LightUniforms u_{};
    gfx::TextureHandle prepareUniforms();   // fills u_; returns the light texture bind() sets
    LightStats stats_;
    float nightGlow_ = 0;
    std::vector<InteriorVolume> interiorVolumes_;
    void packToonLamps();
    float toonShape_[96][4]{};
    struct LampShadow { float3 pos; float strength = 0; };
    std::vector<LampShadow> lampShadows_;        // one per tile, this frame
    int lampShadowLimit_ = 0;
    float lampShadowRange_ = 14, lampShadowLight_ = 0.15f;
    float4 toonRamp_{4, 0.05f, 1, 0.35f};
    int toonLampLimit_ = 0, toonLampCount_ = 0;   // entries in toonLamps_, the centre included
    float toonLamps_[48][4]{};
    std::vector<std::pair<float, uint32_t>> toonOrder_;
    float3 camForward_{0, 0, 1};
    float3 unlitTint_{1, 1, 1};
    uint32_t mapFrame_ = 0;
    bool mapReady_ = false, mapHasLights_ = false;
    uint64_t rasterSurfaceMapFence_=0;
    bool rasterSurfaceMapGrid_=false;
};

} // namespace aiverse::render
