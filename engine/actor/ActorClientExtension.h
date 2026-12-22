#pragma once
// Client side of the actor host extensions (private fork, branch spacedudes/actor-hooks). Header-only, presentation only:
// nothing here reads or writes the simulation, and nothing is platform specific (it builds for the web client too).
//
// A project registers one ActorClientExtension per server ActorExtension (same `name`) at static initialisation, with
// ActorClientExtensionRegistrar. apps/actor/client.cpp calls it only while the map's setup activated the extension of that name:
//   onRecord  every sub-record the server extension wrote (ActorExtension::encodeRecords) when it arrives or its bytes change;
//             a client that joins late gets the current value of every one first. `bytes` excludes the engine's version byte.
//   draw      once per frame while the scene is staged: world-space boxes.
//   camera    once per frame after the engine camera is built; return true after changing ctx.camera.
//   hud       once per frame inside the HUD window: text lines.
//   input     once per frame, before the frame's input is packed (hook 4): ctx.command(id,arg) sends a command to the server
//             extension (ActorExtension::onCommand). One command per frame; a second call in the same frame replaces the first
//             (logged once per process). The client never runs the command itself; its effect arrives through hook 3.
#include "engine/render/CameraBehavior.h"
#include "engine/mechanics/world/SpatialWorld.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <string>
#include <vector>
namespace aiverse::actor {
// Positions are world fixed-point (Vec3); the renderer draws relative to `origin` (a 32 m cell) so large worlds stay precise.
struct ClientDrawContext {
    float dt=0;uint32_t tick=0;uint8_t slot=0;
    world::Cell origin{};                 // render origin cell: local = world::relativeTo(p,origin,32)
    Vec3 observer{};                      // the local player's predicted position
    // A box with extents `size` (metres) standing on `base` (world: centre of its bottom face), flat colour, like the engine's own markers.
    std::function<void(Vec3 base,render::float3 size,render::float4 color)> box;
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
    Vec3 observer{};
    std::function<void(const std::string&)> line;   // one HUD text line
};
struct ClientInputContext {
    float dt=0;uint32_t tick=0;uint8_t slot=0;
    // True once for each fresh press of platform::Key `key` (cast to int) since the previous frame; false while the settings
    // window is open or the game is not being played.
    std::function<bool(int key)> keyPressed;
    bool pressed(int key) const {return keyPressed&&keyPressed(key);}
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
struct ActorClientExtensionRegistrar { explicit ActorClientExtensionRegistrar(ActorClientExtension e){registerActorClientExtension(std::move(e));} };
}
