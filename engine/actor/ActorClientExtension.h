#pragma once
// Client side of the actor host extensions (private fork, branch spacedudes/actor-hooks). Header-only, presentation only:
// nothing here reads or writes the simulation, and nothing is platform specific (it builds for the web client too).
//
// A project registers one ActorClientExtension per server ActorExtension (same `name`) at static initialisation, with
// ActorClientExtensionRegistrar. apps/actor/client.cpp calls it only while the map's setup activated the extension of that name:
//   onRecord  every sub-record the server extension wrote (ActorExtension::encodeRecords) when it arrives or its bytes change;
//             a client that joins late gets the current value of every one first. `bytes` excludes the engine's version byte.
//   draw      once per frame while the scene is staged: world-space boxes, static models (ctx.model, hook 11) and point / spot lights
//             (ctx.light, hook 11).
//   camera    once per frame after the engine camera is built; return true after changing ctx.camera.
//   hud       once per frame inside the HUD window: text lines.
//   input     once per frame, before the frame's input is packed (hook 4): ctx.command(id,arg) sends a command to the server
//             extension (ActorExtension::onCommand). One command per frame; a second call in the same frame replaces the first
//             (logged once per process). The client never runs the command itself; its effect arrives through hook 3.
//   hideBox   hook 12b: true for an extension collision box (id in the extension range) the engine must not draw: collision the
//             extension presents with its own models, like "hidden": true map colliders (hook 12). Asked per box and frame while
//             the box is near the observer; any active extension answering true hides it.
//   lanLabel / lanAccepts  LAN mode (hook 8, `--lan`): the label this client advertises while it hosts, and which advertised labels it
//             will join (see lanLabelNow / lanAcceptsLabel / chooseLanHost below).
#include "engine/render/CameraBehavior.h"
#include "engine/mechanics/world/SpatialWorld.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>
namespace aiverse::render { struct Lighting; }
namespace aiverse::actor {
// Positions are world fixed-point (Vec3); the renderer draws relative to `origin` (a 32 m cell) so large worlds stay precise.
// A static model drawn by the client (hook 11): `path` is project relative (glTF / GLB), loaded and uploaded on first use and kept
// for the session. `rotation` is a unit quaternion (x,y,z,w) in the engine's right-handed Y-up space.
struct ClientModelPlacement {
    std::string path;
    Vec3 position{};
    render::quat rotation{};
    render::float3 scale{1,1,1};
    render::float4 tint{1,1,1,1};      // hook 25: multiplies the model's colours (linear; above 1 brightens dark paint), a = opacity
    render::float4 outline{0,0,0,0};   // hook 15: ink outline, rgb (linear) + width in world units; w = 0: none
    bool glow=true;                    // hook 29: false = the model's emissive parts are black, whatever light falls on them (a dead lamp)
};
// A light for this frame (hook 11). A spot has coneDegrees > 0 and shines along `direction`.
struct ClientLight {
    Vec3 position{};
    render::float3 color{1,1,1};
    float radius=8,intensity=1;
    render::float3 direction{0,-1,0};
    float coneDegrees=0;
    // Hook 29, toon lamps: half sizes (x, z) of a square ceiling panel (0,0 = a point), and the room the light cannot leave
    // (world; only x and z count). Without a room the light passes walls.
    float panelX=0,panelZ=0;
    std::optional<world::Bounds> room;
    float floorBeyond=0;                  // hook 42: > 0: walls and ceilings farther than this many metres (sideways) stay as they are
    float brightness=1;                   // hook 50: 0..1, with floorBeyond only: fades the light (`intensity` only moves the toon steps)
    bool shadows=false;                   // hook 34: may be one of the lamps that cast shadows (rules.actor.visual.lampShadows)
};
// Hook 35: what one character wears on top of its look (hair, hats, colours). Drawing only.
struct ClientCharacterWear {
    struct Part {
        std::string model,bone;            // a static model in the space of that bone of the look
        render::float4 tint{1,1,1,1};      // linear, multiplies the model's colours
        // Spring bones of a part with a skeleton: the numbers of a look's "springs" entry (without "bone"), for every chain of the model
        // whose root is named "swing.<name>". Null: the part is rigid. The same model always gets the same numbers.
        // "chains": {<name>: {...}} replaces some of them for one chain.
        Json spring;
    };
    std::vector<Part> parts;
    std::vector<std::pair<std::string,render::float3>> colors;   // material of the look's model -> its base colour (linear)
    std::vector<std::string> hiddenBones;  // these bones shrink to nothing, with everything below them: a part replaces what they carry
};
struct ClientDrawContext {
    float dt=0;uint32_t tick=0;uint8_t slot=0;
    world::Cell origin{};                 // render origin cell: local = world::relativeTo(p,origin,32)
    Vec3 observer{};                      // the local player's predicted position
    Vec3 eye{};                           // hook 37: the camera of this frame (world)
    // A box with extents `size` (metres) standing on `base` (world: centre of its bottom face), flat colour, like the engine's own markers.
    std::function<void(Vec3 base,render::float3 size,render::float4 color)> box;
    // Hook 11: static models and lights, re-submitted every frame (nothing is retained between frames except the loaded model).
    std::function<void(const ClientModelPlacement&)> placeModel;
    std::function<void(const ClientLight&)> placeLight;
    // Hook 21: where a character is drawn this frame (feet, yaw in radians); false when it is not in the snapshot or dead.
    std::function<bool(uint8_t slot,Vec3& feet,float& yaw)> characterAt;
    // Hook 25: where a bone of a drawn character is this frame (its animated pose); false without a look, a pose or the bone.
    std::function<bool(uint8_t slot,const char* bone,Vec3& at)> boneAt;
    // Hook 25: false while the camera is too close to show the local player's own body (or in first person).
    bool ownBodyShown=true;
    // Hook 15c: the frame's scene lighting (fog, sun, sky / ground ambient), staged before the frame renders; an extension
    // may change it every frame (e.g. no fog in space). Null in hosts without a renderer. Include engine/render/Renderer3D.h.
    render::Lighting* lighting=nullptr;
    // Hook 48: stops of brightness on top of the finished picture (dazzled eyes), 0 every frame; needs postfx "colorGrade". Null like `lighting`.
    float* glare=nullptr;
    void model(const ClientModelPlacement& placement) const {if(placeModel)placeModel(placement);}
    void light(const ClientLight& l) const {if(placeLight)placeLight(l);}
    void bounds(const world::Bounds& b,render::float4 color) const {
        if(!box)return;
        box(Vec3{(b.min.x+b.max.x)/2,b.min.y,(b.min.z+b.max.z)/2},{float((b.max.x-b.min.x).toDouble()),float((b.max.y-b.min.y).toDouble()),float((b.max.z-b.min.z).toDouble())},color);
    }
};
struct ClientCameraContext {
    float dt=0;uint32_t tick=0;uint8_t slot=0;
    world::Cell origin{};
    Vec3 observer{};
    render::Camera camera;                // this frame's camera (render-origin relative); edit it and return true
    render::CameraLookSettings lens;      // the project's lens (fov, near, far)
    // Hook 14 (cutscenes): set with a changed camera (return true) to play a cinematic this frame. The client then hides the
    // crosshair and sends neutral movement / fire input (weapon selection and extension commands still go through) until a
    // frame without it. Client side only: the server still accepts input, so the simulation must not rely on it.
    bool cinematic=false;
    render::float3 local(Vec3 p) const {auto v=world::relativeTo(p,origin,32);return {float(v.x.toDouble()),float(v.y.toDouble()),float(v.z.toDouble())};}
    // Puts the camera at `eye` looking at `target` (both render-origin relative, see local()), with the project's lens.
    void lookFrom(render::float3 eye,render::float3 target) {
        const render::float3 d=target-eye;const float len=std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z);
        if(!(len>1e-6f))return;
        constexpr float tau=6.28318530718f;
        render::CameraLook look;look.settings=lens;
        look.yaw=std::atan2(d.x,d.z)/tau;if(look.yaw<0)look.yaw+=1.0f;
        look.pitch=std::asin(std::clamp(d.y/len,-1.0f,1.0f))/tau;
        camera=look.camera(eye);
    }
};
struct ClientHudContext {
    float dt=0;uint32_t tick=0;uint8_t slot=0;
    bool dead=false;                                // the local character is down
    Vec3 observer{};
    std::function<void(const std::string&)> line;   // one HUD text line
    // Hook 13b: a named number for the project HUD's Lua (`state.ext[key]` in on_hud_update, see hook 13); the last value of a
    // key in a frame wins. Without a project HUD the values are dropped.
    std::function<void(const std::string& key,double value)> value;
    void set(const std::string& key,double v) const {if(value)value(key,v);}
};
struct ClientInputContext {
    float dt=0;uint32_t tick=0;uint8_t slot=0;
    // True once for each fresh press of platform::Key `key` (cast to int) since the previous frame; false while the settings
    // window is open or the game is not being played.
    std::function<bool(int key)> keyPressed;
    bool pressed(int key) const {return keyPressed&&keyPressed(key);}
    // Hook 47: true while the key is down, under the same conditions: tells a tap from a hold.
    std::function<bool(int key)> keyHeld;
    bool held(int key) const {return keyHeld&&keyHeld(key);}
    // Sends command `commandId` with a 16-bit argument in this frame's input (Input.action=Extension,
    // Input.argument=commandId<<16|arg).
    void command(uint16_t commandId,uint16_t arg=0){
        if(sent&&!warned){warned=true;std::fprintf(stderr,"actor client extension: more than one command in a frame, the last one wins\n");}
        sent=true;packed=uint32_t(commandId)<<16|arg;
    }
    bool sent=false;uint32_t packed=0;   // read by the client after the hook ran
private:
    inline static bool warned=false;
};
struct ActorClientExtension {
    std::string name;                                                              // the server ActorExtension this presents
    std::function<void(uint16_t id,std::span<const uint8_t> bytes,uint32_t tick)> onRecord;
    std::function<void(ClientDrawContext&)> draw;
    std::function<bool(ClientCameraContext&)> camera;
    std::function<void(ClientHudContext&)> hud;
    std::function<void(ClientInputContext&)> input;
    std::function<bool(uint32_t id,const world::Bounds& bounds)> hideBox;   // hook 12b, see above
    // Hook 16b: true = this extension box is one-way for the shoulder camera, like a map collider with "camera": false: its
    // sides do not push the boom in, its top face still stops it. Characters collide with it as usual. Asked again whenever
    // the extension collision table changes.
    std::function<bool(uint32_t id,const world::Bounds& bounds)> cameraIgnoresBox;
    // Hook 37: true = the shoulder camera takes no notice of this extension box at all (furniture). The extension should not draw
    // what the camera ends up inside of: see ClientDrawContext::eye.
    std::function<bool(uint32_t id,const world::Bounds& bounds)> cameraPassesBox;
    // Hook 31: true while the local character at `pos` should be seen in first person although the project uses the shoulder
    // camera, such as in a crawl space too low for it. Asked every frame.
    std::function<bool(const Vec3& pos)> firstPerson;
    // Hook 16c: camera-only slabs (ceilings the collision does not have): the shoulder boom stops on their top and bottom
    // faces, characters never touch them. Called every frame with null: return a version that changes whenever the set
    // changes; the client then calls again with a vector to fill (the extension's whole set, replacing the last one).
    std::function<uint32_t(std::vector<world::Bounds>* out)> cameraBoxes;
    // Hook 49: the same for solid camera-only boxes: all their faces hold the shoulder camera back (a big thing drawn without collision).
    std::function<uint32_t(std::vector<world::Bounds>* out)> cameraSolids;
    // LAN mode (hook 8). lanLabel is asked about once a second while this client hosts; the string is advertised on the LAN
    // (empty = stop advertising, nobody can find this host). lanAccepts decides whether a host's label is worth joining.
    // Leave both empty for the engine defaults: the label "open", and a label is accepted when it is exactly "open".
    std::function<std::string()> lanLabel;
    std::function<bool(std::string_view label)> lanAccepts;
    // Hook 21: the look of a character: a name from rules.actor.visual.looks; empty = no opinion (rules.actor.visual.look).
    std::function<std::string(uint8_t slot)> characterLook;
    // Hook 21: extra numeric parameters for the character's animation graph, asked once per frame and character.
    std::function<void(uint8_t slot,const std::function<void(const char* name,float value)>& set)> characterInputs;
    // Hook 46: the client half of ActorExtension::movePace, asked for the local player every frame.
    std::function<int32_t(uint8_t slot)> movePace;
    // Hook 43: the montage (rules.actor.visual, "montages" of the look) this character starts now, null for none. Asked once per frame.
    std::function<const char*(uint8_t slot)> characterMontage;
    // Hook 21: true = the character is not drawn now (it is aboard something, or a cutscene does without it). Drawing only.
    std::function<bool(uint8_t slot,const Vec3& feet)> hidesCharacter;
    // Hook 35: what the character in `slot` wears when it has the look named `look`; null = nothing. Asked per frame and
    // character; the pointer must stay valid until the next call.
    std::function<const ClientCharacterWear*(uint8_t slot,const std::string& look)> characterWear;
    // Hook 21: true = the server drives this slot (ActorExtension::drivesSlot): the local view turns with the character.
    std::function<bool(uint8_t slot)> followsBody;
    // Hook 22: true = the HUD needs the mouse now (a button in ui/hud.rml, which calls the Lua function actor_command(id[,arg])
    // to send an extension command). The pointer is freed and looking / shooting stop until it is false again.
    std::function<bool()> wantsCursor;
    // Hook 44: asked every frame, also when nobody plays (no pointer lock, a menu): an extension command to send (id<<16|argument), or
    // nothing. `loading`: models and pipelines still being prepared, as state.loading of the HUD.
    std::function<std::optional<uint32_t>(size_t loading,float dt)> report;
};
namespace detail { inline std::vector<ActorClientExtension>& clientExtensionRegistry(){static std::vector<ActorClientExtension> r;return r;} }
// Replaces a registration of the same name. Register before the client starts.
inline void registerActorClientExtension(ActorClientExtension e) {
    auto& r=detail::clientExtensionRegistry();
    for(auto& existing:r)if(existing.name==e.name){existing=std::move(e);return;}
    r.push_back(std::move(e));
    std::sort(r.begin(),r.end(),[](const auto& a,const auto& b){return a.name<b.name;});
}
inline const std::vector<ActorClientExtension>& actorClientExtensions(){return detail::clientExtensionRegistry();}
// The label to advertise: the first extension (by name) that provides lanLabel decides; none -> "open". Empty = do not advertise.
inline std::string lanLabelNow() {
    for(const auto& e:actorClientExtensions())if(e.lanLabel)return e.lanLabel();
    return "open";
}
// A host's label is joinable when it is non-empty and every extension that provides lanAccepts accepts it; with none, only "open".
inline bool lanAcceptsLabel(std::string_view label) {
    if(label.empty())return false;
    bool any=false;
    for(const auto& e:actorClientExtensions())if(e.lanAccepts){any=true;if(!e.lanAccepts(label))return false;}
    return any||label=="open";
}
// One host seen on the LAN: "ip:port" (what LanDiscovery::hosts() keys by), its advertised label, and when it was first seen (ms).
struct LanHostCandidate { std::string address,label;uint64_t firstSeen=0; };
// Deterministic pick among the hosts whose label `accepts` (default: lanAcceptsLabel): lowest address (IPv4 numerically, then port;
// anything else by text), then earliest seen. Returns the chosen address, or nothing.
inline std::optional<std::string> chooseLanHost(const std::vector<LanHostCandidate>& hosts,const std::function<bool(std::string_view)>& accepts={}) {
    const auto key=[](const std::string& a){
        unsigned o[4]{};unsigned port=0;char tail=0;
        if(std::sscanf(a.c_str(),"%u.%u.%u.%u:%u%c",&o[0],&o[1],&o[2],&o[3],&port,&tail)==5&&o[0]<256&&o[1]<256&&o[2]<256&&o[3]<256)
            return std::make_tuple(0,(uint64_t(o[0])<<24|o[1]<<16|o[2]<<8|o[3]),uint64_t(port),std::string());
        return std::make_tuple(1,uint64_t(0),uint64_t(0),a);
    };
    const LanHostCandidate* best=nullptr;
    for(const auto& h:hosts){
        if(!(accepts?accepts(h.label):lanAcceptsLabel(h.label)))continue;
        if(!best||key(h.address)<key(best->address)||(key(h.address)==key(best->address)&&h.firstSeen<best->firstSeen))best=&h;
    }
    if(!best)return std::nullopt;
    return best->address;
}
struct ActorClientExtensionRegistrar { explicit ActorClientExtensionRegistrar(ActorClientExtension e){registerActorClientExtension(std::move(e));} };
}
