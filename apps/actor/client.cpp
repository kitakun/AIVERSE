#include "engine/platform/TemplatesDir.h"
#include <aiverselib/net/Admission.h>
#include <unordered_set>
#include "engine/game/GameCore.h"
#include "engine/net/authority/Session.h"
#include "engine/actor/Project.h"
#include "engine/actor/ActorClientExtension.h"
#include "engine/render/AsyncModelCpuQueue.h"
#include "engine/render/CameraBehavior.h"
#include "engine/render/CameraShoulder.h"
#include "LastStandingHud.h"
#include "HostedActorClient.h"
#include "engine/ui/RaceHud.h"
#include "engine/roads/RoadView.h"
#include "engine/net/Udp.h"
#include "engine/net/WebSocket.h"
#include "apps/actor/online.h"
#ifndef __EMSCRIPTEN__
#include "engine/net/LanDiscovery.h"
#endif
#include "engine/pulse/PlatformTiming.h"
#include "engine/platform/Platform.h"
#include "engine/platform/GraphicsSettings.h"
#include "apps/client/HostBoot.h"
#include "engine/platform/InputFlow.h"
#include "engine/world/ChunkScene.h"
#include "engine/world/WorldScene.h"
#include "engine/world/TerraWeaveHorizonFrameTimingBridge.h"
#include "engine/platform/ContentReader.h"
#include "engine/render/Prisma.h"
#include "engine/render/Renderer3D.h"
#include "engine/fx/SpectraFxSceneHost.h"
#include "engine/animation/MotionWeave.h"
#include "engine/animation/SpringBones.h"
#include "engine/animation/TraversalPresentation.h"
#include "libraries/include/aiverselib/animation/AnimationCrowdSystems.h"
#include "engine/animation/AnimationBudgetPolicy.h"
#include "libraries/include/aiverselib/animation/AnimationBackendPolicy.h"
#include "libraries/include/aiverselib/animation/AnimationEventDispatch.h"
#include "libraries/include/aiverselib/animation/AnimationAssetLoader.h"
#include "engine/view/ActorAnimationEvents.h"
#include "libraries/include/aiverselib/animation/AnimationPhaseTransfer.h"
#include "engine/render/GeometryScene.h"
#include "engine/view/View.h"
#include "engine/view/VehicleBodyPresentation.h"
#include "engine/platform/Haptics.h"
#include "engine/platform/HapticSources.h"
#include "engine/view/AppearanceAuthoringService.h"
#include "engine/view/AppearanceAssetRegistry.h"
#include "engine/render/RenderDeviceLifetime.h"
#include "engine/render/ImGuiLayer.h"
#include "engine/i18n/Localization.h"
#include "imgui.h"
#include "engine/audio/Audio.h"
#include "engine/platform/EngineDir.h"
#include "engine/ui/UiLayer.h"
#include "engine/ui/UiLua.h"
#ifdef _WIN32
#include <process.h>
#elif !defined(__EMSCRIPTEN__)
#include <unistd.h>
#endif
#include <RmlUi/Core.h>
extern "C" {
#include <lua.h>
#include <lauxlib.h>
#include <lualib.h>
}
#include <fstream>
#include <unordered_map>
#include <algorithm>
#include <array>
#include <filesystem>
#include <random>
#include <iterator>
#include <chrono>
#include <set>
#include <deque>
#include <thread>
#include <optional>
#include <map>
#include <memory>
#include <cstdlib>
#include <cmath>
#include <cstdio>

using namespace aiverse;
namespace ein = aiverse::lib::gameplay::inputflow;
namespace {
render::float3 visual(Vec3 v){return {float(v.x.toDouble()),float(v.y.toDouble()),float(v.z.toDouble())};}
struct App;
void openLocalAuthority(App& app);
void connectRemote(App& app,const std::string& connect,const std::string& sessionTokenFile);
struct App {
    Json rules,map;actor::Config config;
    Json hapticsBlock;   // game.json "haptics" (engine/platform/HapticsData.h)
    std::unique_ptr<net::authority::Server> server;
    std::unique_ptr<net::authority::Client> client;
#ifndef __EMSCRIPTEN__
    net::UdpListener udp;net::WsListener ws;
    std::optional<net::OnlineHost> online;   // hook 33: the game is listed on a web server
    // --lan (hook 8, desktop only): browse the LAN, join the first accepting host, else host and advertise. See engine/actor/ActorClientExtension.h.
    struct Lan {
        bool searching=false,advertising=false;
        std::string game,debugLabel,label;bool debugLabelSet=false;
        uint16_t port=27100;uint32_t waitMs=3000;uint64_t startedAt=0,nextLabelAt=0;
        std::map<std::string,uint64_t> firstSeen;
        net::LanDiscovery discovery;
        std::string status;int shownPlayers=-1;
    } lan;
#endif
    struct RotatedBox{Vec3 center{},half{};Real yaw{};};
    std::vector<RotatedBox> rotatedBoxes;   // map colliders with "yaw": drawn as oriented boxes (collision holds their triangles)
    bool mapHasRotatedBoxes=false;          // the map has rotated colliders (their triangle ids are never drawn as plain boxes)
    std::unordered_set<uint32_t> hiddenColliders;   // map colliders with "hidden": true: collision only, not drawn (hook 12)
    // Hook 16: map colliders with "camera": false (thin safety floors under a level) and extension boxes a client extension
    // names (hook 16b) are one-way for the shoulder camera: their sides do not push the boom in (no "invisible corridor"
    // along a floor's edge), but their top still stops it, so the camera never sinks through a floor. cameraGeometry is the
    // collision without them, cameraFloors holds only them; both are refreshed whenever the collision changes.
    // Map "cameraCeilings" ([{min,max}]) and client extension cameraBoxes (hook 16c) add camera-only slabs to cameraFloors.
    std::unordered_set<uint32_t> cameraIgnoredColliders;
    std::vector<world::Bounds> mapCameraCeilings;
    uint32_t cameraBoxesSeen=0;   // sum of the extensions' cameraBoxes versions at the last refresh
    world::SpatialWorld cameraGeometry,cameraFloors;
    uint32_t extensionCameraBoxesVersion() const {
        uint32_t v=0;
        for(const auto& e:actor::actorClientExtensions())if(extensionActive(e.name)){if(e.cameraBoxes)v+=e.cameraBoxes(nullptr);if(e.cameraSolids)v+=e.cameraSolids(nullptr);}
        return v;
    }
    void refreshCameraGeometry() {
        cameraGeometry=geometry;cameraFloors.clear();
        uint32_t cameraOnlyId=0x7F000000u;   // above every collision id range: camera-only slabs
        for(const auto& b:mapCameraCeilings)cameraFloors.add({cameraOnlyId++,b});
        std::vector<world::Bounds> extensionBoxes;
        for(const auto& e:actor::actorClientExtensions())if(e.cameraBoxes&&extensionActive(e.name)) {
            extensionBoxes.clear();e.cameraBoxes(&extensionBoxes);
            for(const auto& b:extensionBoxes)cameraFloors.add({cameraOnlyId++,b});
        }
        cameraBoxesSeen=extensionCameraBoxesVersion();
        std::vector<uint32_t> oneWay(cameraIgnoredColliders.begin(),cameraIgnoredColliders.end());
        for(const auto& e:actor::actorClientExtensions())if(e.cameraIgnoresBox&&extensionActive(e.name))
            for(const auto& [id,collider]:geometry.colliders())
                if(id>=actor::kExtensionColliderBase&&id<actor::kExtensionColliderEnd&&geometry.isBoxCollider(id)&&e.cameraIgnoresBox(id,collider.bounds))oneWay.push_back(id);
        for(const auto& e:actor::actorClientExtensions())if(e.cameraPassesBox&&extensionActive(e.name))   // hook 37
            for(const auto& [id,collider]:geometry.colliders())
                if(id>=actor::kExtensionColliderBase&&id<actor::kExtensionColliderEnd&&geometry.isBoxCollider(id)&&e.cameraPassesBox(id,collider.bounds)){
                    cameraGeometry.remove(id);std::erase(oneWay,id);
                }
        for(uint32_t id:oneWay) {
            if(!geometry.isBoxCollider(id))continue;
            cameraFloors.add({id,geometry.colliders().at(id).bounds});
            cameraGeometry.remove(id);
        }
        for(const auto& e:actor::actorClientExtensions())if(e.cameraSolids&&extensionActive(e.name)) {   // hook 49
            extensionBoxes.clear();e.cameraSolids(&extensionBoxes);
            for(const auto& b:extensionBoxes)cameraGeometry.add({cameraOnlyId++,b});
        }
    }
    world::SpatialWorld geometry;world::ChunkScene chunks;std::unique_ptr<world::WorldScene> streamedScene;std::string projectRoot;
    terraweave::HorizonFrameTimingBridge horizonFrameTiming; // optional, native stream QoS
    platform::ContentReader contentReader;
    render::GeometryScene staticGeometry;
    roads::RoadView roads;bool hasRoads=false;   // map "roadNetwork": the shared spline road view (engine/roads, docs/roads.md)
    render::Renderer3D renderer;render::Prisma prisma;Json postfx;float uiBend=0;render::ImGuiLayer gui;render::Mesh cube;
    // Hook 13: the project's own HUD. When the game ships ui/hud.rml it is drawn with RmlUi (+ Lua) over the scene and
    // fed by the data model "hud" below; the ImGui status window is then a debug view (AIVERSE_ACTOR_DEBUG_HUD=1).
    struct HudSlot { int key=0; Rml::String name,icon; bool owned=false,current=false; int ammo=0,reserve=0; };
    struct HudModel {
        int health=0,maxHealth=100,healthPercent=0,ammo=0,reserve=0;
        bool armed=false,reloading=false,dead=false;
        Rml::String weapon,status;
        std::vector<HudSlot> slots=std::vector<HudSlot>(4);   // a document may name the slots before the first update
        std::vector<Rml::String> lines;   // ActorClientExtension::hud lines (e.g. the lobby portal countdown)
    };
    ui::UiLayer gameUi;lua_State* gameUiLua=nullptr;bool projectHud=false,debugHud=false,hudLuaFailed=false;
    HudModel hud;Rml::DataModelHandle hudHandle;
    fx::SpectraFxSceneHost fxScene;
    // Shared data-driven entity effects: rule per selector set, and the last
    // shot/hit counters per character life to turn them into cues.
    std::unordered_map<std::string,int> fxRules;
    struct FxCounters {uint32_t life=0,shots=0;int32_t health=0;};
    std::unordered_map<uint8_t,FxCounters> fxCounters;
    int fxRule(std::vector<std::string> selectors) {
        std::string key;for(const auto& s:selectors){key+=s;key+='|';}
        const auto it=fxRules.find(key);
        if(it!=fxRules.end())return it->second;
        const int rule=fxScene.entities().rule(selectors);
        fxRules.emplace(key,rule);
        return rule;
    }
    // Presents characters, vehicles and projectiles of the snapshot to the
    // shared SpectraFxEntityEffects; game code declares nothing here.
    void presentEntityEffects(float dt,const actor::CharacterSnapshot& local,world::Cell origin) {
        auto& fxe=fxScene.entities();
        if(!fxe.enabled())return;
        const auto at=[&](Vec3 p){return visual(world::relativeTo(p,origin,32));};
        const auto heading=[](Real yaw){const float a=float(yaw.toDouble())*6.28318530718f;return render::float3{std::sin(a),0,std::cos(a)};};
        fxe.beginFrame(dt);
        const auto& snap=client->snapshot();
        for(const auto& snapshotCharacter:snap.characters) {
            const auto& c=snapshotCharacter.slot==local.slot?local:snapshotCharacter;
            const uint64_t id=(uint64_t(1)<<40)|(uint64_t(c.slot)<<32)|c.life;
            const int rule=fxRule({"*","actor",c.slot==local.slot?"player:local":"player:remote",
                                   "team:"+std::to_string(c.team),"weapon:"+std::to_string(c.weaponIndex)});
            fx::SpectraFxEntityEffects::Pose pose{at(c.pos),heading(c.yaw)};
            fxe.entity(id,rule,pose,c.health>0,std::clamp(float(c.health)/100.0f,0.0f,1.0f));
            auto& counters=fxCounters[c.slot];
            if(counters.life==c.life) {
                if(c.shots>counters.shots) {
                    fx::SpectraFxEntityEffects::Pose muzzle=pose;
                    if(c.slot!=local.slot || localThirdPerson) {
                        // Third person: at the weapon's barrel, along the aim.
                        const float a=c.slot==local.slot?sentYaw*6.28318530718f:float(c.yaw.toDouble())*6.28318530718f;
                        const float p=c.slot==local.slot?sentPitch*6.28318530718f:float(c.pitch.toDouble())*6.28318530718f;
                        const auto weaponAt=weaponPoseFor(c,pose.position,a,p);
                        muzzle={weaponAt.muzzle,weaponAt.aim};
                    } else
                    muzzle.position=muzzle.position+render::float3{0,1.5f,0};
                    fxe.cue(id,"fired",muzzle);
                    fxe.cueAt(fxRule({"weapon:"+std::to_string(c.weaponIndex)}),"fired",muzzle);
                }
                if(c.health<counters.health) fxe.cue(id,"hit",pose);   // it was hit
            }
            counters={c.life,c.shots,c.health};
        }
        for(const auto& v:snap.vehicles)
            fxe.entity((uint64_t(2)<<40)|v.id,fxRule({"*","vehicle"}),{at(v.pos),heading(v.yaw)},
                       v.health>0,std::clamp(float(v.health)/500.0f,0.0f,1.0f));
        for(const auto& p:snap.projectiles) {
            const auto velocity=visual(p.velocity);
            fxe.entity((uint64_t(3)<<40)|p.id,
                       fxRule({"*","projectile","projectile:"+std::to_string(p.kind),
                               "weapon:"+std::to_string(p.weapon)}),
                       {at(p.pos),render::length(velocity)>1e-4f?render::normalize(velocity):render::float3{0,0,1}});
        }
        fxe.endFrame();
        static const bool debug=std::getenv("AIVERSE_FX_DEBUG")!=nullptr;
        static int frames=0;
        if(debug && ++frames%60==0) {
            const auto& es=fxe.stats();
            const auto* playback=fxScene.playback();
            const auto backend=playback?playback->backendSnapshot():fx::SpectraFxHybridPlayback::BackendSnapshot{};
            std::fprintf(stderr,"[spectrafx-entities] entities=%zu attached=%zu spawned=%llu died=%llu "
                         "cues=%llu cpuPlays=%llu gpuPlays=%llu missing=%llu gpu=%zu cpuTwin=%zu\n",
                         es.entities,es.liveAttachments,(unsigned long long)es.spawned,
                         (unsigned long long)es.died,(unsigned long long)es.cues,
                         (unsigned long long)es.cpuPlays,(unsigned long long)es.gpuPlays,
                         (unsigned long long)es.missingEffects,backend.dedicatedGpu,backend.dedicatedCpuTwin);
            if(playback) {
                const auto& ps=playback->stats();
                std::fprintf(stderr,"[spectrafx-playback] played=%llu moved=%llu failed=%llu refused=%llu missing=%llu slots=%llu\n",
                    (unsigned long long)ps.played,(unsigned long long)ps.moved,(unsigned long long)ps.failed,
                    (unsigned long long)ps.refused,(unsigned long long)ps.missing,(unsigned long long)playback->usedGpuSlots());
            }
            const auto& cpuStats=fxScene.particles().stats();
            std::fprintf(stderr,"[spectrafx-cpu] particles=%d culled=%d drawn=%d\n",
                         cpuStats.particles,cpuStats.culled,cpuStats.drawn);
            for(const auto& c:snap.characters) {
                const auto p=at(c.pos);
                std::fprintf(stderr,"[spectrafx-pose] slot=%u local=%d health=%d pos=%.2f,%.2f,%.2f\n",
                             unsigned(c.slot),c.slot==local.slot?1:0,int(c.health),p.x,p.y,p.z);
            }
        }
    }
    world::Cell fxOrigin{};
    bool fxOriginValid=false;
    // One explicit generation for this FPS host/device lifetime. Do not
    // retire it until the character, scene and renderer GPU owners stop.
    std::unique_ptr<render::RenderDeviceLifetime> gpuLifetime;
    // Universal engine View receives generic renderer packets from FPS.
    // Server/net/player semantics remain entirely in this host adapter.
    ::aiverse::View genericSceneView;
    void drawSceneMesh(const render::mat4& world,render::float4 color,
                       uint32_t flags=0) {
        ::aiverse::view::MeshObject packet;
        packet.mesh=&cube;
        packet.world=world;
        packet.color=color;
        packet.flags=flags;
        genericSceneView.submitMesh(renderer,packet);
    }
    // Third-person weapon presentation (hook 9): a procedural weapon mesh in the
    // character's hand and the muzzle the `fired` cue comes from. Presentation
    // only; the first-person overlay stays for the local player in first person
    // (and for possessed cameras/robots later).
    struct WeaponSocket {
        std::string bone="hand.R";
        std::array<float,3> offset{0,0,0},rotation{0,0,0}; // metres / degrees, hand-bone local
        float scale=1.5f; // placeholder weapon size; chunky so it reads from a shoulder camera
    };
    WeaponSocket weaponSocket;                        // rules.actor.visual.weaponSocket
    std::vector<WeaponSocket> weaponSocketWeapons;    // optional per-weapon offset/rotation
    int weaponBone=-1;                                // node of the hand bone, -1: procedural anchor
    bool localThirdPerson=false;                      // local body drawn by the shoulder camera
    std::map<uint8_t,std::pair<uint32_t,uint32_t>> weaponShotSeen; // slot -> life, shots
    std::map<uint8_t,float> weaponFlash;              // slot -> seconds of 3D muzzle flash left
    struct WeaponPose {render::mat4 world;render::float3 muzzle{},aim{0,0,1};};
    // Hook 13: loads the project's ui/hud.rml when it exists. Engine UI files ("engine/...") come from engine/assets,
    // everything else from the project folder.
    void initProjectHud(gfx::Device& device) {
        debugHud=[]{const char* e=std::getenv("AIVERSE_ACTOR_DEBUG_HUD");return e&&*e&&*e!='0';}();
        std::string probe;
        if(!platform::readContentFile(projectRoot+"/ui/hud.rml",probe))return;
        ui::UiLayer::FileReader reader=[root=projectRoot](const std::string& path,std::string& out){
            if(path.rfind("engine/",0)==0)return platform::readContentFile(path,out);
            return platform::readContentFile(root+"/"+path,out);
        };
        if(!gameUi.init(device,"fonts/ui.ttf",reader)){std::fprintf(stderr,"actor client: ui/hud.rml: UI layer init failed\n");return;}
        gameUi.setBend(uiBend);
        gameUiLua=luaL_newstate();
        ui::luaSandbox(gameUiLua,reader,{"ui/","engine/ui/lib/"});
        gameUi.attachLua(gameUiLua);
        gameUi.setTranslator([this](const std::string& key){return lang.tr(key);});
        Rml::DataModelConstructor c=gameUi.context()->CreateDataModel("hud");
        if(!c){std::fprintf(stderr,"actor client: ui/hud.rml: data model failed\n");return;}
        if(auto slot=c.RegisterStruct<HudSlot>()){
            slot.RegisterMember("key",&HudSlot::key);slot.RegisterMember("icon",&HudSlot::icon);slot.RegisterMember("name",&HudSlot::name);
            slot.RegisterMember("owned",&HudSlot::owned);slot.RegisterMember("current",&HudSlot::current);
            slot.RegisterMember("ammo",&HudSlot::ammo);slot.RegisterMember("reserve",&HudSlot::reserve);
        }
        c.RegisterArray<std::vector<HudSlot>>();
        c.RegisterArray<std::vector<Rml::String>>();
        c.Bind("health",&hud.health);c.Bind("maxHealth",&hud.maxHealth);c.Bind("healthPercent",&hud.healthPercent);
        c.Bind("ammo",&hud.ammo);c.Bind("reserve",&hud.reserve);c.Bind("armed",&hud.armed);c.Bind("reloading",&hud.reloading);
        c.Bind("dead",&hud.dead);c.Bind("weapon",&hud.weapon);c.Bind("status",&hud.status);
        c.Bind("slots",&hud.slots);c.Bind("lines",&hud.lines);
        hudHandle=c.GetModelHandle();
        lua_pushlightuserdata(gameUiLua,this);   // hook 22: actor_command(id[,arg])
        lua_pushcclosure(gameUiLua,[](lua_State* L)->int{
            auto* self=static_cast<App*>(lua_touserdata(L,lua_upvalueindex(1)));
            self->uiCommand=uint32_t(uint16_t(luaL_checkinteger(L,1)))<<16|uint16_t(luaL_optinteger(L,2,0));
            return 0;
        },1);
        lua_setglobal(gameUiLua,"actor_command");
        Rml::ElementDocument* document=gameUi.loadDocument("hud.rml");   // the project's ui/hud.rml (engine/ui/ has none)
        if(!document){std::fprintf(stderr,"actor client: ui/hud.rml did not load\n");return;}
        document->Show();
        projectHud=true;
        if(std::string menu;platform::readContentFile(projectRoot+"/ui/menu.rml",menu)) {   // hook 19
            lua_pushlightuserdata(gameUiLua,this);
            lua_pushcclosure(gameUiLua,[](lua_State* L)->int{
                auto* self=static_cast<App*>(lua_touserdata(L,lua_upvalueindex(1)));
                if(const char* action=luaL_checkstring(L,1))self->menuAction=action;
                return 0;
            },1);
            lua_setglobal(gameUiLua,"actor_menu");
            menuDocument=gameUi.loadDocument("menu.rml");
            if(!menuDocument)std::fprintf(stderr,"actor client: ui/menu.rml did not load\n");
            else {menuDocument->SetClass("host",listen);menuDocument->Hide();}
        }
    }
    void setMenuOpen(bool open) {   // hook 19
        if(!menuDocument||open==menuOpen)return;
        menuOpen=open;
        if(open){
            platform::setPointerLock(false);inputAdapter.focusLost();
            input.buttons=0;input.action=actor::Action::None;fireHeld=fireQueued=jumpQueued=aimHeld=false;
            menuDocument->SetClass("host",listen);menuDocument->Show();menuDocument->PullToFront();
        } else menuDocument->Hide();
    }
    // Starts this game again with its launch arguments (same folder, same environment), for the host's Restart.
    bool relaunch() {
#if defined(__EMSCRIPTEN__)
        return false;
#else
        if(launchArgs.empty())return false;
        std::error_code ec;std::filesystem::current_path(launchDir,ec);
        std::vector<std::string> quoted;
        for(const auto& a:launchArgs){
#ifdef _WIN32
            quoted.push_back(a.find_first_of(" \t\"")==std::string::npos?a:"\""+a+"\"");   // _spawnv joins argv with spaces
#else
            quoted.push_back(a);
#endif
        }
        std::vector<char*> argv;for(auto& a:quoted)argv.push_back(a.data());argv.push_back(nullptr);
#ifdef _WIN32
        return _spawnv(_P_NOWAIT,launchArgs[0].c_str(),argv.data())!=-1;
#else
        const pid_t pid=fork();
        if(pid==0){execv(launchArgs[0].c_str(),argv.data());_exit(127);}
        return pid>0;
#endif
#endif
    }
    bool runMenuAction() {   // hook 19; false: the game is closing, skip the rest of the frame
        const std::string action=std::exchange(menuAction,{});
        if(action=="resume")setMenuOpen(false);
        else if(action=="exit")platform::requestQuit();
        else if(action=="restart") {
            if(listen) {
                // the server goes first: its ports must be free before the new game opens them
                server.reset();
#ifndef __EMSCRIPTEN__
                std::destroy_at(&udp);std::construct_at(&udp);std::destroy_at(&ws);std::construct_at(&ws);lan.discovery.close();online.reset();
#endif
                if(!relaunch())std::fprintf(stderr,"actor client: restart could not start the game again\n");
                platform::requestQuit();
                quitting=true;
            } else if(client) {
                client->disconnect();
                setMenuOpen(false);setMenuOpen(true);
            }
        }
        if(action=="exit")quitting=true;
        return !quitting;
    }
    bool quitting=false;   // hook 19: Exit / Restart asked the platform to quit; frames draw nothing more
    static void readWeaponSocket(const Json& j,WeaponSocket& out) {
            if(!j.isObject())return;
            for(const char* key:{"offset","rotation"}) {
                if(!j[key].isArray())continue;
                auto& dst=key[0]=='o'?out.offset:out.rotation;
                size_t i=0;
                for(const auto& v:j[key].items())if(i<3)dst[i++]=float(v.toDouble(0.0));
            }
    }
    void loadWeaponSocket() {
        const auto read=readWeaponSocket;
        const auto& socket=rules["actor"]["visual"]["weaponSocket"];
        weaponSocket={};weaponSocketWeapons.clear();weaponBone=-1;
        if(socket.isObject()) {
            if(const auto bone=socket.getStr("bone");!bone.empty())weaponSocket.bone=bone;
            read(socket,weaponSocket);
            weaponSocket.scale=std::clamp(float(socket["scale"].toDouble(1.5)),0.1f,10.f);
            for(const auto& w:socket["weapons"].items()) {
                weaponSocketWeapons.emplace_back();
                read(w,weaponSocketWeapons.back());
            }
        }
        if(!characterModel)return;
        const auto lower=[](std::string v){for(auto& ch:v)ch=char(std::tolower((unsigned char)ch));return v;};
        for(const auto& name:{weaponSocket.bone,std::string("hand.R"),std::string("hand_r"),std::string("RightHand"),
                              std::string("mixamorig:RightHand"),std::string("Right Hand")}) {
            for(size_t i=0;i<characterModel->nodes.size()&&weaponBone<0;++i)
                if(lower(characterModel->nodes[i].name)==lower(name))weaponBone=int(i);
            if(weaponBone>=0)break;
        }
        if(weaponBone<0)std::fprintf(stderr,"FPS weapon socket: no hand bone '%s' in the character model, using the body anchor\n",weaponSocket.bone.c_str());
    }
    // 0 pistol, 1 rifle, 2 shotgun: same classification as the first-person overlay.
    static int weaponKind(const actor::WeaponConfig& w){return w.pellets>1?2:(w.range>=700_fx?1:0);}
    static float weaponMuzzleZ(int kind){return kind==2?0.8f:(kind==1?0.83f:0.22f);}
    // `hand` is the character world matrix times the hand bone (nullptr: no bone, the weapon is
    // anchored on the body and follows the aim). Weapon space: +Z forward, origin at the grip.
    WeaponPose weaponPose(const actor::CharacterSnapshot& c,render::float3 position,float yaw,float pitch,
                          const render::mat4* hand,const WeaponSocket* own=nullptr) const {
        const WeaponSocket& weaponSocket=own?*own:this->weaponSocket;
        const auto& weapon=config.weapons[std::min(size_t(c.weaponIndex),config.weapons.size()-1)];
        const auto aim=render::mat4::rotateY(yaw)*render::mat4::rotateX(-pitch);
        WeaponPose out;
        const auto size=render::mat4::scale({weaponSocket.scale,weaponSocket.scale,weaponSocket.scale});
        if(hand) {
            const auto* extra=c.weaponIndex<weaponSocketWeapons.size()?&weaponSocketWeapons[c.weaponIndex]:nullptr;
            const float rad=0.017453292f;
            std::array<float,3> o=weaponSocket.offset,r=weaponSocket.rotation;
            if(extra)for(int i=0;i<3;++i){o[i]+=extra->offset[i];r[i]+=extra->rotation[i];}
            out.world=*hand*render::mat4::translate({o[0],o[1],o[2]})*render::mat4::rotateY(r[1]*rad)
                *render::mat4::rotateX(r[0]*rad)*render::mat4::rotateZ(r[2]*rad)*size;
        } else {
            const float height=float(actor::stanceHeight(c,config.motor).toDouble());
            out.world=render::mat4::translate(position+render::mat4::rotateY(yaw).transformDir({-0.4f,height*0.66f,0.3f}))*aim*size;
        }
        out.muzzle=out.world.transformPoint({0,0,weaponMuzzleZ(weaponKind(weapon))});
        out.aim=render::normalize(aim.transformDir({0,0,1}));
        return out;
    }
    // Same body transform as the character draw, for effects that run before it.
    WeaponPose weaponPoseFor(const actor::CharacterSnapshot& c,render::float3 position,float yaw,float pitch) {
        const auto found=characterEntities.find(c.slot);
        const float bodyYaw=c.slot==client->predicted().slot?ownBodyYaw()*6.28318530718f:yaw;   // the hand belongs to the body, the shot to the aim
        if(const auto* body=characterLook(c.slot);body&&body->weaponBone>=0&&found!=characterEntities.end()) {
            const auto* posed=characterPresentation.tryGetConst<motionweave::AnimationPoseComponent>(found->second);
            if(posed&&posed->valid&&size_t(body->weaponBone)<posed->matrices.size()) {
                // Rigs carry unit scales on their bones: keep the hand's place and direction only.
                const auto hand=render::mat4::translate(position+render::float3{0,body->heightOffset,0})*render::mat4::rotateY(bodyYaw)
                    *render::mat4::scale({body->scale,body->scale,body->scale})*posed->matrices[size_t(body->weaponBone)];
                const auto at=hand.transformPoint({0,0,0});
                const auto x=render::normalize(hand.transformDir({1,0,0})),y=render::normalize(hand.transformDir({0,1,0})),z=render::normalize(hand.transformDir({0,0,1}));
                render::mat4 frame;
                const render::float3 axes[3]={x,y,z};
                for(int col=0;col<3;++col){frame.at(0,col)=axes[col].x;frame.at(1,col)=axes[col].y;frame.at(2,col)=axes[col].z;}
                frame.at(0,3)=at.x;frame.at(1,3)=at.y;frame.at(2,3)=at.z;
                return weaponPose(c,position,yaw,pitch,&frame,&body->socket);
            }
        }
        if(weaponBone>=0 && !characterBakedCrowd && found!=characterEntities.end()) {
            const auto* posed=characterPresentation.tryGetConst<motionweave::AnimationPoseComponent>(found->second);
            if(posed && posed->valid && size_t(weaponBone)<posed->matrices.size()) {
                auto world=render::mat4::translate(position+render::float3{0,characterHeightOffset,0})
                    *render::mat4::rotateY(bodyYaw)*render::mat4::scale({characterScale,characterScale,characterScale});
                if(config.locomotion) {
                    const auto& traversal=characterPresentation.get<Traversal>(found->second);
                    if(traversal.wall>0 || traversal.pull>0)world=world*traversal.body();
                }
                const auto hand=world*posed->matrices[weaponBone];
                return weaponPose(c,position,yaw,pitch,&hand);
            }
        }
        return weaponPose(c,position,yaw,pitch,nullptr);
    }
    // Hook 36: rules.actor.weapons[i].look = {"model": GLB (+Z forward), "scale", "grip": the point of the model that lies in the palm
    // (default: its origin), "icon": HUD sprite}.
    const Json& weaponLook(size_t index) const {return rules["actor"]["weapons"][index]["look"];}
    void drawWeapon(gfx::Device& device,::aiverse::view::ScenePacketBatch& batch,const actor::CharacterSnapshot& c,const WeaponPose& pose,float flash) {
        const auto& weapon=config.weapons[std::min(size_t(c.weaponIndex),config.weapons.size()-1)];
        const int kind=weaponKind(weapon);
        // Staged with the characters, in the same ordered View stream.
        const auto box=[&](const render::mat4& world,render::float4 color,float emissive) {
            ::aiverse::view::MeshObject packet;
            packet.mesh=&cube;packet.world=world;packet.color=color;packet.emissive=emissive;
            batch.add(std::move(packet));
        };
        const auto part=[&](render::float3 center,render::float3 size,render::float4 color) {
            box(pose.world*render::mat4::translate({center.x,center.y-size.y*0.5f,center.z})
                *render::mat4::scale(size),color,0.f);
        };
        const render::float4 steel{0.32f,0.35f,0.4f,1},dark{0.14f,0.15f,0.17f,1};
        const Json& custom=weaponLook(c.weaponIndex);
        if(const std::string file=custom.getStr("model");!file.empty()) {
            if(const render::Model* model=extensionModel(device,file)) {
                const float size=float(custom["scale"].toDouble(1.0));
                ::aiverse::view::Object packet;
                packet.id=uint64_t(2)<<40|c.slot;packet.generation=1;
                packet.draw.model=model;packet.draw.world=pose.world*render::mat4::scale({size,size,size});
                if(const auto& grip=custom["grip"];grip.isArray()) {
                    float at[3]{};size_t i=0;
                    for(const auto& v:grip.items())if(i<3)at[i++]=-float(v.toDouble(0.0));
                    packet.draw.world=packet.draw.world*render::mat4::translate({at[0],at[1],at[2]});
                }
                packet.draw.outline={0,0,0,0.009f};
                batch.add(std::move(packet));
            }
        } else if(kind==0) {
            part({0,0.02f,0.1f},{0.05f,0.07f,0.22f},steel);
            part({0,-0.06f,0.0f},{0.045f,0.11f,0.06f},dark);
        } else if(kind==1) {
            part({0,0.02f,0.25f},{0.06f,0.09f,0.55f},steel);
            part({0,0.03f,0.65f},{0.03f,0.03f,0.36f},dark);
            part({0,-0.02f,-0.15f},{0.05f,0.12f,0.22f},dark);
            part({0,-0.08f,0.1f},{0.04f,0.1f,0.05f},dark);
        } else {
            part({0,0.02f,0.2f},{0.07f,0.09f,0.45f},steel);
            part({0,0.03f,0.6f},{0.045f,0.045f,0.4f},dark);
            part({0,-0.02f,-0.12f},{0.06f,0.12f,0.26f},dark);
        }
        if(flash>0) {
            const float size=0.12f+flash*1.2f;
            box(pose.world*render::mat4::translate({0,-size*0.5f,weaponMuzzleZ(kind)+size*0.5f})
                *render::mat4::scale({size,size,size*1.6f}),{1.f,0.85f,0.3f,1},4.f);
        }
    }
    // Client-only visual ECS: never add float poses to the authoritative FPS Simulation.
    World characterPresentation;
    std::unique_ptr<render::Model> characterModel;
    // Static models placed by client extensions (hook 11), keyed by project-relative path; a failed load stays null (warned once).
    // Hook 21: imported on worker threads and uploaded here, a few milliseconds per frame. A model drawn before it is ready is
    // skipped and moves to the front of the queue; rules.actor.visual.preload lists files ("a.glb") and folders ("dir/") to
    // load in the background from the start.
    std::map<std::string,std::unique_ptr<render::Model>> extensionModels;
    std::set<std::string> requestedModels;
    std::shared_ptr<render::ModelTextureCache> modelTextures=std::make_shared<render::ModelTextureCache>();
    static bool readModelFile(const std::string& file,std::string& text){return platform::readContentFile(file,text);}
#ifndef __EMSCRIPTEN__
    render::AsyncModelCpuQueue modelQueue;
#else
    std::deque<std::string> modelQueue;   // the browser build has no threads: one import per frame, urgent ones first
#endif
    void requestModel(const std::string& path,render::ModelLoadPriority priority) {
        if(extensionModels.count(path))return;
#ifndef __EMSCRIPTEN__
        requestedModels.insert(path);
        modelQueue.request(projectRoot+"/"+path,readModelFile,modelTextures,priority);
#else
        const bool urgent=priority!=render::ModelLoadPriority::Background;
        const auto queued=std::find(modelQueue.begin(),modelQueue.end(),path);
        if(queued!=modelQueue.end()) {
            if(!urgent||requestedModels.count(path))return;   // already waiting, already urgent
            modelQueue.erase(queued);
        }
        if(urgent){requestedModels.insert(path);modelQueue.push_front(path);}else modelQueue.push_back(path);
#endif
    }
    const render::Model* extensionModel(gfx::Device&,const std::string& path) {
        if(const auto found=extensionModels.find(path);found!=extensionModels.end())return found->second.get();
        requestModel(path,render::ModelLoadPriority::Visible);
        return nullptr;
    }
    // Hook 45: until everything of rules.actor.visual.preload and the first scene's shaders are ready the game is "opening": the
    // project's HUD covers the screen (state.opening), the player stands still, and models and looks load as fast as they can.
    bool opening=false;float openingReady=0,openingSeconds=0;
    size_t modelsWaiting() const {
#ifndef __EMSCRIPTEN__
        return requestedModels.size();
#else
        return modelQueue.size();
#endif
    }
    void updateOpening(float dt) {
        if(!opening)return;
        constexpr float kSettled=0.4f,kLongest=60;   // seconds: the shaders of a model are only known once it has been drawn
        openingSeconds+=dt;
        openingReady=client->ready()&&modelsWaiting()==0&&renderer.pendingPipelineCompiles()==0?openingReady+dt:0;
        if(openingReady<kSettled&&openingSeconds<kLongest)return;
        opening=false;
        std::fprintf(stderr,"actor client: open after %.1f s, %zu models\n",openingSeconds,extensionModels.size());
    }
    void preloadModels() {
#ifndef __EMSCRIPTEN__
        modelQueue.setWorkerCount(std::clamp<size_t>(std::thread::hardware_concurrency()/2,1,4));
        modelQueue.setMaxQueued(4096);
#endif
        for(const auto& entry:rules["actor"]["visual"]["preload"].items()) {
            const std::string path=entry.str();
            if(path.empty()||path.back()!='/'){requestModel(path,render::ModelLoadPriority::Background);continue;}
            std::error_code ec;   // a folder needs a real file system; elsewhere its models load on first use
            for(const auto& file:std::filesystem::directory_iterator(projectRoot+"/"+path,ec))
                if(file.path().extension()==".glb")requestModel(path+file.path().filename().string(),render::ModelLoadPriority::Background);
        }
    }
    // AIVERSE_FRAME_LOG=<ms>: every frame that took longer, with what it spent the time on, and a summary every 10 seconds.
    struct FrameLog {
        using Clock=std::chrono::steady_clock;
        const char* setting=std::getenv("AIVERSE_FRAME_LOG");
        double limitMs=setting?std::max(1.0,std::atof(setting)):0;
        Clock::time_point start{},mark{};
        std::vector<std::pair<std::string,double>> parts;
        std::vector<double> frames;
        double longestTick=0;Clock::time_point tickStart{};
        void tickBegin(){if(setting)tickStart=Clock::now();}
        void tickEnd(){if(setting)longestTick=std::max(longestTick,ms(Clock::now()-tickStart));}
        static double ms(Clock::duration d){return std::chrono::duration<double,std::milli>(d).count();}
        void begin(){
            if(!setting)return;
            const auto now=Clock::now();
            if(start!=Clock::time_point{}){
                const double total=ms(now-start);frames.push_back(total);
                if(total>limitMs){
                    std::fprintf(stderr,"[frame] %.1f ms:",total);
                    for(const auto& [name,time]:parts)if(time>=0.5)std::fprintf(stderr," %s %.1f",name.c_str(),time);
                    std::fprintf(stderr," between %.1f\n",ms(now-mark));
                }
                double sum=0;for(double f:frames)sum+=f;
                if(sum>=10000){
                    std::sort(frames.begin(),frames.end());
                    std::fprintf(stderr,"[frame] 10 s: average %.1f, 99%% %.1f, worst %.1f ms, %zu frames, longest tick %.1f ms\n",sum/double(frames.size()),frames[frames.size()*99/100],frames.back(),frames.size(),longestTick);
                    frames.clear();longestTick=0;
                }
            }
            start=mark=now;parts.clear();pulse::platformTiming.enabled=true;pulse::platformTiming.ms={};
        }
        // What the device waited for inside the last part: the GPU to finish an older frame, or the screen.
        void waits(){
            if(!setting)return;
            using Phase=pulse::Phase;
            for(const auto& [phase,name]:{std::pair{Phase::FrameSlot,"(gpu wait)"},std::pair{Phase::Present,"(present)"},std::pair{Phase::Drawable,"(screen wait)"}})
                parts.emplace_back(name,pulse::platformTiming.ms[size_t(phase)]);
        }
        void part(const char* name){if(!setting)return;const auto now=Clock::now();parts.emplace_back(name,ms(now-mark));mark=now;}
    } frameLog;
    void uploadReadyModels(gfx::Device& device) {
#ifdef __EMSCRIPTEN__
        if(modelQueue.empty())return;
        const std::string path=modelQueue.front();modelQueue.pop_front();requestedModels.erase(path);
        std::vector<std::string> warnings;
        auto model=render::loadModel(projectRoot+"/"+path,readModelFile,&warnings,modelTextures);
        if(model&&!render::uploadModel(device,*model)){render::releaseModel(device,*model);model.reset();}
        if(!model)std::fprintf(stderr,"actor client: model %s did not load%s%s\n",path.c_str(),warnings.empty()?"":": ",warnings.empty()?"":warnings.back().c_str());
        extensionModels[path]=std::move(model);
#else
        const auto start=std::chrono::steady_clock::now();
        render::AsyncModelCpuQueue::Prepared ready;
        while(std::chrono::steady_clock::now()-start<std::chrono::milliseconds(opening?8:4)&&modelQueue.pollReady(ready)) {
            const std::string path=ready.source.substr(projectRoot.size()+1);
            if(ready.model&&!render::uploadModel(device,*ready.model)){render::releaseModel(device,*ready.model);ready.model.reset();}
            if(!ready.model)std::fprintf(stderr,"actor client: model %s did not load%s%s\n",path.c_str(),ready.warnings.empty()?"":": ",ready.warnings.empty()?"":ready.warnings.back().c_str());
            requestedModels.erase(path);
            extensionModels[path]=std::move(ready.model);
            frameLog.part(path.c_str()+path.rfind('/')+1);
        }
#endif
    }
    // Hook 21: the server moves this character (a bot in the player's seat).
    bool serverDrives(uint8_t slot) const {
        for(const auto& e:actor::actorClientExtensions())if(e.followsBody&&extensionActive(e.name)&&e.followsBody(slot))return true;
        return false;
    }
    // The way the own body is drawn: with the camera, or where the server's bot turns it.
    float drivenYaw=0,drivenReach=8;
    float ownBodyYaw() const {return serverDrives(client->predicted().slot)?drivenYaw:look.yaw;}
    // Yaw and pitch (turns) that put the crosshair of the raised shoulder camera on what the bot aims at. Without a near target the point
    // lies a few metres ahead of it, so the view shows the floor in front and not the ceiling.
    std::pair<float,float> drivenView(const actor::CharacterSnapshot& self,float dt) {
        constexpr float kTurn=6.28318530718f,kNear=4,kFar=14;
        const float yaw=float(self.yaw.toDouble())*kTurn,pitch=float(self.pitch.toDouble())*kTurn;
        const render::float3 ahead{std::sin(yaw)*std::cos(pitch),std::sin(pitch),std::cos(yaw)*std::cos(pitch)};
        const float eye=float(actor::stanceHeight(self,config.motor).toDouble())-0.1f;
        const auto fixed=[](float n){return fromQ16(int64_t(std::lround(double(n)*kQ16One)));};
        const auto hit=geometry.cast(self.pos+Vec3{{},fixed(eye),{}},{fixed(ahead.x*kFar),fixed(ahead.y*kFar),fixed(ahead.z*kFar)});
        float reach=hit.hit?kFar*float(hit.fraction.toDouble()):kFar;
        bool atSomebody=false;
        for(const auto& other:client->snapshot().characters) {
            if(other.slot==self.slot||other.health<=0)continue;
            const auto way=visual(other.pos-self.pos)+render::float3{0,1.2f-eye,0};
            const float along=render::dot(way,ahead);
            if(along>1&&render::length(way-ahead*along)<1){reach=std::min(reach,along);atSomebody=true;}
        }
        drivenReach+=(std::clamp(reach,kNear,kFar)-drivenReach)*(1.f-std::exp(-dt*4.f));
        const float side=(shoulder.left?1.f:-1.f)*shoulder.profile.shoulder,heading=look.yaw*kTurn;
        const render::float3 pivot{std::cos(heading)*side,(shoulderHeight>0?shoulderHeight:shoulder.profile.height)+shoulderAbove,-std::sin(heading)*side};
        const auto way=render::float3{0,eye,0}+ahead*drivenReach-pivot;
        // A bot may stare straight up or down at a point it stands on; with nobody there the view stays between a look at the floor and level.
        const float tilt=std::atan2(way.y,std::hypot(way.x,way.z))/kTurn;
        return {std::atan2(way.x,way.z)/kTurn,atSomebody?std::clamp(tilt,-.12f,.08f):std::clamp(tilt,-.07f,-.015f)};
    }
    // Seconds between the two snapshots the view moves through; a late one is walked at its own speed, not in one short jump.
    double snapshotSpan() const {
        const double normal=1.0/config.snapshotRate;
        return previousSnapshot.tick&&received.tick>previousSnapshot.tick?std::clamp(double(received.tick-previousSnapshot.tick)/config.tickRate,normal,3*normal):normal;
    }
    float shownYaw(const actor::CharacterSnapshot& c,float interpolation) const {   // turns
        for(const auto& old:previousSnapshot.characters)if(old.slot==c.slot&&old.life==c.life&&old.health>0)return render::lerpTurns(float(old.yaw.toDouble()),float(c.yaw.toDouble()),interpolation);
        return float(c.yaw.toDouble());
    }
    // Its keys are not ours, so prediction would stand it up and stop it between two snapshots: show it between the last two instead.
    void followSnapshots(actor::CharacterSnapshot& actor,double dt) const {
        const auto& latest=client->snapshot();const bool fresh=latest.tick!=lastSnapshotTick;
        const auto& before=fresh?received:previousSnapshot;const auto& now=fresh?latest:received;
        const double age=fresh?0:snapshotAge+dt;
        for(const auto& self:now.characters) {
            if(self.slot!=actor.slot||self.life!=actor.life)continue;
            actor.pos=self.pos;actor.velocity=self.velocity;actor.crouched=self.crouched;actor.prone=self.prone;actor.grounded=self.grounded;
            for(const auto& old:before.characters)
                if(old.slot==self.slot&&old.life==self.life&&(self.pos-old.pos).lengthSq()<9_fx)
                    actor.pos=old.pos+(self.pos-old.pos)*fromQ16(int64_t(std::min(1.0,age/(fresh?1.0/config.snapshotRate:snapshotSpan()))*65536));
        }
    }
    // Hook 38: the curved black border (postfx lensDistortion "bounce") hangs on a loose spring: turning and moving set it off.
    float shoulderHeight=0,shoulderAbove=0;
    float filmMargin=0,extensionGlare=0;
    float edgeYaw=0,edgePitch=0;render::float2 edgeAt{0,0},edgeSpeed{0,0};
    void swayScreenEdge(float dt,render::float3 velocity) {
        dt=std::clamp(dt,1e-4f,.05f);
        float turned=look.yaw-edgeYaw;turned-=std::round(turned);
        const float tilted=look.pitch-edgePitch;edgeYaw=look.yaw;edgePitch=look.pitch;
        const float angle=look.yaw*6.28318530718f,right=-(velocity.x*std::cos(angle)-velocity.z*std::sin(angle)),ahead=velocity.x*std::sin(angle)+velocity.z*std::cos(angle);
        const render::float2 pull{std::clamp(turned/dt*1.1f+right*.05f,-1.f,1.f),std::clamp(tilted/dt*1.4f+velocity.y*.06f+ahead*.035f,-1.f,1.f)};
        constexpr float stiff=150,loose=6.5f;   // about 2 swings a second, gone after half a second or so
        edgeSpeed.x+=((pull.x-edgeAt.x)*stiff-edgeSpeed.x*loose)*dt;edgeSpeed.y+=((pull.y-edgeAt.y)*stiff-edgeSpeed.y*loose)*dt;
        edgeAt.x+=edgeSpeed.x*dt;edgeAt.y+=edgeSpeed.y*dt;
        prisma.setEdgeSway(edgeAt);
        filmMargin=std::clamp(filmMargin+(cinematicActive?dt:-dt)/.5f,0.f,1.f);   // a cutscene: wider black edges above and below
        prisma.setFilmMargin(filmMargin*filmMargin*(3-2*filmMargin));
    }
    // Hook 29: a model's materials with every emissive part black, for placements with glow = false. Emission below zero takes away
    // the paint and the light on exactly the parts that would glow, also where a texture says which those are.
    std::map<std::string,std::vector<render::Material>> darkMaterials;
    const std::vector<render::Material>& unlitMaterials(const std::string& path,const render::Model& model) {
        auto& out=darkMaterials[path];
        if(out.size()!=model.materials.size()){out=model.materials;for(auto& m:out){m.emissive=m.emissive*-16.f;}}
        return out;
    }
    // Hook 27: a look may live in its own file ({"file": "data/looks/x.json"}), read when a character first wears it.
    std::map<std::string,Json> lookFiles;
    // Hook 35: a "model" next to "file" replaces the one in the file, so variants of a character share their animations.
    const Json& lookDefinition(const Json& entry) {
        const std::string file=entry.getStr("file"),variant=entry.getStr("model");
        if(file.empty())return entry;
        const auto known=lookFiles.find(file+"|"+variant);
        if(known!=lookFiles.end())return known->second;
        std::string text;Json parsed=Json::object();
        if(!platform::readContentFile(projectRoot+"/"+file,text))std::fprintf(stderr,"actor client: look file %s not found\n",file.c_str());
        else try{parsed=Json::parse(text);}catch(const std::exception& e){std::fprintf(stderr,"actor client: %s: %s\n",file.c_str(),e.what());}
        if(!variant.empty())parsed.set("model",Json::string(variant));
        return lookFiles.emplace(file+"|"+variant,std::move(parsed)).first->second;
    }
    // Hook 21: character looks (rules.actor.visual.looks: name -> {model, scale, heightOffset, animationGraph, montages,
    // weaponSocket}), one per character kind. Loaded on first use, or ahead of time through rules.actor.visual.preload; a
    // character keeps the box fallback until its look is ready. rules.actor.visual.look names the default look.
    struct CharacterLook {
        const render::Model* model=nullptr;
        bool failed=false;
        std::shared_ptr<const render::AnimationGraph> graph;
        std::map<std::string,std::shared_ptr<const motionweave::MontageDefinition>> montages;
        float scale=1,heightOffset=0;
        int weaponBone=-1;
        WeaponSocket socket;
        std::vector<motionweave::SpringBoneChain> springs;   // hook 25
    };
    std::map<std::string,CharacterLook> characterLooks;
    std::map<uint8_t,std::map<std::string,float>> characterSmoothed;   // eased graph parameters per slot
    std::map<uint8_t,std::vector<motionweave::SpringBoneState>> characterSprings;   // hook 25, one per chain of the look
    struct WornPart {   // hook 35: a part with spring bones on one character
        const render::Model* model=nullptr;
        std::vector<motionweave::SpringBoneState> springs;
        std::vector<render::mat4> bones;   // alive until the frame is rendered
    };
    std::map<uint8_t,std::map<std::string,WornPart>> wornParts;
    std::map<std::string,std::vector<motionweave::SpringBoneChain>> wornSprings;   // per part model
    const std::vector<motionweave::SpringBoneChain>& springsOf(const std::string& path,const render::Model& model,const Json& spring) {
        const auto [found,fresh]=wornSprings.try_emplace(path);
        if(fresh)for(const auto& node:model.nodes) {
            if(node.name.rfind("swing.",0)!=0||(node.parent>=0&&model.nodes[size_t(node.parent)].name.rfind("swing.",0)==0))continue;
            Json def=spring;for(const auto& [key,value]:spring["chains"][node.name.substr(6)].members())def.set(key,value);
            def.set("bone",Json::string(node.name));
            try{found->second.push_back(motionweave::compileSpringBones(model,def));}
            catch(const std::exception& error){std::fprintf(stderr,"actor client: %s: %s\n",path.c_str(),error.what());}
        }
        return found->second;
    }
    std::map<uint8_t,std::string> characterLookOf;                     // look each presentation entity was built with
    std::string characterLookName(uint8_t slot) const {
        for(const auto& e:actor::actorClientExtensions())if(e.characterLook&&extensionActive(e.name))
            if(auto name=e.characterLook(slot);!name.empty())return name;
        return rules["actor"]["visual"].getStr("look");
    }
    const actor::ClientCharacterWear* characterWear(uint8_t slot) const {   // hook 35
        for(const auto& e:actor::actorClientExtensions())if(e.characterWear&&extensionActive(e.name))
            if(const auto* wear=e.characterWear(slot,characterLookName(slot)))return wear;
        return nullptr;
    }
    std::map<uint8_t,std::vector<render::Material>> wornMaterials;   // hook 35: alive until the frame is rendered
    // Hook 35, after the pose is final: hides bones, recolours materials and adds the parts to `packets`.
    void dressCharacter(gfx::Device& device,uint8_t slot,const actor::ClientCharacterWear& wear,render::ModelDraw& draw,
                        std::vector<render::mat4>& bones,::aiverse::view::ScenePacketBatch& packets,float dt) {
        const render::Model& model=*draw.model;
        for(const auto& name:wear.hiddenBones) {
            const int root=model.findNode(name);
            if(root<0)continue;
            const auto at=bones[size_t(root)].transformPoint({0,0,0});
            for(size_t n=0;n<bones.size()&&n<model.nodes.size();++n) {
                int up=int(n);
                while(up>=0&&up!=root)up=model.nodes[size_t(up)].parent;
                if(up==root)bones[n]=render::mat4::translate(at)*render::mat4::scale({1e-4f,1e-4f,1e-4f});
            }
        }
        if(!wear.colors.empty()) {
            auto& materials=wornMaterials[slot];materials=model.materials;
            for(auto& m:materials)for(const auto& [name,color]:wear.colors)if(m.name==name)m.baseColor={color.x,color.y,color.z,m.baseColor.w};
            draw.materials=&materials;
        }
        uint64_t index=0;
        for(const auto& part:wear.parts) {
            ++index;
            const render::Model* worn=extensionModel(device,part.model);
            const int bone=model.findNode(part.bone);
            if(!worn||bone<0||size_t(bone)>=bones.size())continue;
            ::aiverse::view::Object packet;
            packet.id=uint64_t(1)<<40|uint64_t(slot)<<8|index;packet.generation=1;
            packet.draw.model=worn;packet.draw.world=draw.world*bones[size_t(bone)];
            packet.draw.outline=draw.outline;packet.draw.tint=part.tint;
            if(part.spring.isObject()&&!worn->skins.empty()) {
                const auto& chains=springsOf(part.model,*worn,part.spring);
                auto& mine=wornParts[slot][part.model];
                if(mine.model!=worn){mine={};mine.model=worn;}
                mine.bones=worn->bindWorld;mine.springs.resize(chains.size());
                for(size_t s=0;s<chains.size();++s)motionweave::updateSpringBones(chains[s],mine.springs[s],packet.draw.world,mine.bones,dt);
                packet.draw.nodeWorld=&mine.bones;
            }
            packets.add(std::move(packet));
        }
    }
    bool extensionHidesCharacter(uint8_t slot,const Vec3& feet) const {
        for(const auto& e:actor::actorClientExtensions())if(e.hidesCharacter&&extensionActive(e.name)&&e.hidesCharacter(slot,feet))return true;
        return false;
    }
    // The slot's look when it is loaded; null: none configured, still loading, or broken.
    const CharacterLook* characterLook(uint8_t slot) const {
        const auto found=characterLooks.find(characterLookName(slot));
        return found!=characterLooks.end()&&found->second.graph?&found->second:nullptr;
    }
    void updateCharacterLooks(gfx::Device& device) {
        const auto& defs=rules["actor"]["visual"]["looks"];
        if(!defs.isObject())return;
        std::set<std::string> wanted;
        for(const auto& c:client->snapshot().characters)wanted.insert(characterLookName(c.slot));
        for(const auto& [name,entry]:defs.members()) {
            auto& look=characterLooks[name];
            if(look.graph||look.failed||(entry.has("file")&&!wanted.count(name)&&!opening))continue;
            const Json& def=lookDefinition(entry);
            const std::string file=def.getStr("model");
            const auto known=extensionModels.find(file);
            if(!wanted.count(name)&&(known==extensionModels.end()||!known->second))continue;   // neither in use nor preloaded
            const render::Model* model=extensionModel(device,file);
            if(!model){look.failed=known!=extensionModels.end();continue;}
            try {
                look.model=model;
                look.scale=float(def["scale"].toDouble(1.0));look.heightOffset=float(def["heightOffset"].toDouble(0.0));
                for(const auto& [action,montage]:def["montages"].members())
                    look.montages[action]=motionweave::compileMontageAsset(*model,montage);
                const auto& socket=def["weaponSocket"];
                look.socket=weaponSocket;
                readWeaponSocket(socket,look.socket);
                look.socket.scale=float(socket["scale"].toDouble(look.socket.scale));
                look.weaponBone=model->findNode(socket.getStr("bone","hand.R"));
                look.springs.clear();
                for(const auto& spring:def["springs"].items())look.springs.push_back(motionweave::compileSpringBones(*model,spring));
                look.graph=render::AnimationGraph::compile(*model,def["animationGraph"]);
                return;   // one per frame: a new crew comes with a dozen of them
            } catch(const std::exception& error) {
                std::fprintf(stderr,"actor client: look %s: %s (box fallback)\n",name.c_str(),error.what());
                look.failed=true;look.graph.reset();
            }
        }
    }
    std::shared_ptr<const render::AnimationGraph> characterGraph;
    ::aiverse::view::AppearanceAssetRegistry characterAppearanceRegistry;
    ::aiverse::view::AppearanceAssetRegistry::Snapshot characterAppearance;
    std::map<uint8_t,Entity> characterEntities;
    using Traversal=lib::animation::TraversalPresentation;
    Traversal localTraversal;
    uint32_t traversalLife=0;
    std::map<uint8_t,uint32_t> characterLives;
    std::map<uint8_t,actor::view::ReplicatedAnimationActions> characterActions;
    std::map<uint8_t,net::authority::TraversalPose> characterPose;   // hook 23: last frame's, to start a roll / dash montage once
    std::map<std::string,std::shared_ptr<const motionweave::MontageDefinition>> characterMontages;
    float characterScale=1.f,characterHeightOffset=0.f;
    bool characterBakedCrowd=false,characterBakeAvailable=false;
    bool characterAnimationStatsEnabled=false;
    motionweave::AnimationBackendPreference backendPreference=
        motionweave::AnimationBackendPreference::Auto;
    motionweave::AnimationBackendOptions backendOptions{};
    std::unique_ptr<motionweave::MotionWeaveScheduler> characterScheduler;
    motionweave::MotionWeaveScheduleStats lastAnimationStats{};
    std::filesystem::path characterGraphFile;
    std::filesystem::file_time_type characterGraphStamp{};
    bool characterGraphHasStamp=false;
    unsigned animationReloadFrame=0;
    i18n::Localization lang;
    ein::InputFlow actions;
    platform::InputFlowAdapter inputAdapter{actions};
    platform::inputflow_config::UserProfiles userProfiles;
    ein::InputFlow projectActions;
    bool settingsOpen=false;
    // Hook 19: the project's pause menu (ui/menu.rml, optional). Esc toggles it; its buttons call the Lua function
    // actor_menu("resume" | "restart" | "exit"), handled at the start of the next frame. Restart: a host shuts its server
    // down and starts the game again with the arguments it was launched with; a joined player leaves the session.
    Rml::ElementDocument* menuDocument=nullptr;bool menuOpen=false;std::string menuAction;
    bool hudCursor=false;std::optional<uint32_t> uiCommand;   // hook 22: an extension asked for the mouse; actor_command from the HUD's Lua
    uint64_t seed=1;   // of a session this client hosts (offline or listen); actorClientMain: --seed N, else random
    std::vector<std::string> launchArgs;std::filesystem::path launchDir;   // argv and the working folder at launch
    std::string rebindContext, settingsError;
    std::uint64_t rebindMapping=0;
    ein::RebindPolicy rebindPolicy=ein::RebindPolicy::Swap;
    actor::Input input;
    float aimBlend=0;   // hook 17: 0 = normal view, 1 = aim view
    bool fireHeld=false,fireQueued=false,jumpQueued=false,aimHeld=false,prone=false;uint32_t buySelection=0;
    audio::AudioEngine audio;double stepSound=0,viewTime=0;uint32_t lastReload=0;
    std::map<uint8_t,std::pair<uint32_t,uint32_t>> heardShots;
    uint32_t shownShots=0,shownHits=0,shownLife=0;
    double flash=0,hitFlash=0;
    double accumulated=0;bool listen=false;
    render::CameraLook look;render::CameraChaseSettings chase;
    render::CameraShoulder shoulder;
    uint32_t shoulderLife=0;
    // Hook 10: shoulder-camera aim convergence. The world point under the crosshair (camera ray vs collision and
    // characters); the sent yaw / pitch aim the character at it. sentYaw / sentPitch = the last submitted aim (turns).
    bool aimValid=false;Vec3 aimPoint{};float sentYaw=0,sentPitch=0;
    net::authority::Snapshot previousSnapshot,received;uint32_t lastSnapshotTick=0;double snapshotAge=0;
    std::set<int> heldKeys;   // hook 47
    std::vector<int> framePresses;   // platform::Key values pressed since the last frame (ActorClientExtension::input)
    std::vector<std::string> activeExtensions;uint32_t extensionTableSeen=0;   // actor extensions the map's setup activated (ActorClientExtension.h)
    bool extensionActive(const std::string& name) const {return std::find(activeExtensions.begin(),activeExtensions.end(),name)!=activeExtensions.end();}
    bool cinematicActive=false;   // hook 14: an extension camera played a cutscene last frame (no crosshair, neutral input)
    bool extensionHidesBox(uint32_t id,const world::Bounds& b) const {   // hook 12b: an active client extension presents this box itself
        for(const auto& e:actor::actorClientExtensions())if(e.hideBox&&extensionActive(e.name)&&e.hideBox(id,b))return true;
        return false;
    }

    // Data-driven semantic mapping: games may replace this context with their own JSON assets.
    // These defaults reproduce the reference FPS controls; the network command layout is unchanged.
    void configureInput() {
        std::string error;
        if(!platform::inputflow_config::installAsset(actions,platform::inputflow_presets::characterReference(),&error))
            throw std::runtime_error("FPS InputFlow preset: "+error);
    }

    void loadInputConfig() {
        namespace cfg=platform::inputflow_config;
        std::string text,error;
        // A project asset is a complete mapping scheme. Never store authored
        // keys inside the OS user profile.
        if(platform::readContentFile(projectRoot+"/input/actions.json",text)){
            try{
                cfg::Asset asset;
                if(!cfg::readAsset(Json::parse(text),asset,&error) ||
                   !cfg::installAsset(actions,asset,&error))
                    std::fprintf(stderr,"InputFlow asset ignored: %s\n",error.c_str());
            }catch(const std::exception& ex){
                std::fprintf(stderr,"InputFlow asset ignored: %s\n",ex.what());
            }
        }
        projectActions=actions; // reloading player settings must preserve project defaults
        userProfiles.setScope(platform::userDataDir(),projectRoot);
        if(!userProfiles.load(0,actions,&error))
            std::fprintf(stderr,"InputFlow profile ignored: %s\n",error.c_str());
        configureHaptics();
    }
    // Haptic feedback (engine/platform/Haptics.h): project rules + the player's preference from the InputFlow
    // profile. Sources are presentation copies: the local character's health / shots and, with a local
    // authority, the driven vehicle's step telemetry. Never feeds the simulation.
    platform::haptics::PlayerTracker hapticPlayer;
    platform::haptics::VehicleTracker hapticVehicle;
    uint32_t hapticVehicleId=0,hapticVehicleTick=0;double hapticVehicleDt=0;
    void configureHaptics() {
        namespace hp=platform::haptics;
        hp::Config config=hp::defaultConfig();std::string error;
        if(hapticsBlock.isObject()&&!hp::parseConfig(hapticsBlock,config,&error)){
            std::fprintf(stderr,"game.json haptics: %s (built-in defaults used)\n",error.c_str());
            config=hp::defaultConfig();
        }
        hp::system().configure(config);
        hp::system().setSettings(userProfiles.hapticSettings(0));
    }
    void presentHaptics(double dt,const actor::CharacterSnapshot& actor) {
        namespace hp=platform::haptics;
        std::vector<hp::SourceEvent> events;
        hapticPlayer.update(actor.health,actor.shots,actor.life,events);
        const lib::mechanics::VehicleTelemetry* telemetry=nullptr;uint32_t tick=0;
        if(server&&actor.vehicle){
            const Simulation& sim=server->simulation();
            const Entity e=server->module().vehicleEntity(sim,actor.vehicle);
            if(e.valid())telemetry=server->module().vehicleTelemetry(e);
            tick=sim.tick();
        }
        if(!telemetry){hapticVehicle.reset();hapticVehicleId=0;hapticVehicleDt=0;}
        else {
            if(hapticVehicleId!=actor.vehicle){hapticVehicle.reset();hapticVehicleId=actor.vehicle;hapticVehicleDt=0;hapticVehicleTick=tick;}
            hapticVehicleDt+=dt;
            if(tick!=hapticVehicleTick){   // telemetry changes once per tick: rates over the time since the last one
                hapticVehicle.update(*telemetry,float(hapticVehicleDt),events);
                hapticVehicleTick=tick;hapticVehicleDt=0;
            }
        }
        for(const auto& e:events)hp::system().trigger(e.event,e.magnitude);
        hp::system().update(float(dt));
    }
    void drawHapticSettings() {
        namespace hp=platform::haptics;
        hp::Settings s=hp::system().settings();
        bool save=false;
        save|=ImGui::Checkbox("Vibration",&s.enabled);ImGui::SameLine();
        save|=ImGui::Checkbox("Gamepad",&s.gamepad);ImGui::SameLine();
        save|=ImGui::Checkbox("Phone",&s.phone);
        if(ImGui::SliderFloat("Vibration strength",&s.strength,0.0f,2.0f,"%.2f"))hp::system().setSettings(s);
        save|=ImGui::IsItemDeactivatedAfterEdit();
        if(save){
            hp::system().setSettings(s);
            if(userProfiles.setHaptics(0,s,&settingsError)){settingsError.clear();platform::syncUserData();}
        }
    }
    // One transactional path for both single-player FPS and future couch co-op.
    bool rebindInput(const std::string& context,std::uint64_t id,ein::Control control,
                     ein::RebindPolicy policy) {
        return userProfiles.rebind(0,actions,context,id,control,policy,&settingsError);
    }
    // Presentation-only in-game rebinding. Authored actions.json is never changed by players.
    void drawInputSettings() {
        if(!settingsOpen)return;
        ImGui::SetNextWindowSize({600,570},ImGuiCond_FirstUseEver);
        if(!ImGui::Begin("InputFlow Settings (F10)",&settingsOpen)){
            ImGui::End();return;
        }
        ImGui::TextWrapped("Click Rebind, then press a keyboard key or mouse/gamepad button. "
                           "Overrides are saved per player and project; Escape cancels capture.");
        if(ImGui::Button("Resume (click viewport to capture mouse)")){
            settingsOpen=false;rebindMapping=0;
        }
        ImGui::SameLine();
        if(ImGui::Button("Restore project defaults")){
            if(userProfiles.reset(0,actions,projectActions,&settingsError)){
                settingsError.clear();
                rebindMapping=0;
                platform::syncUserData();
            }
        }
        int policy=int(rebindPolicy);
        if(ImGui::Combo("Binding conflicts",&policy,
                        "Allow duplicate\0Reject duplicate\0Swap keys\0\0"))
            rebindPolicy=ein::RebindPolicy(policy);
        drawHapticSettings();
        if(!settingsError.empty())ImGui::TextWrapped("Input: %s",settingsError.c_str());
        const auto conflicts=actions.conflicts();
        if(!conflicts.empty() && ImGui::CollapsingHeader("Detected conflicts")) {
            for(const auto& c:conflicts) {
                ImGui::TextWrapped("%s:%s / %s:%s %s",c.higherContext.c_str(),
                    c.higherAction.c_str(),c.lowerContext.c_str(),
                    c.lowerAction.c_str(),c.shadowed?"(shadowed)":"(shared)");
            }
        }
        ImGui::Separator();
        if(ImGui::BeginChild("##bindings")) {
            for(const auto& name:actions.registeredContexts()) {
                const auto* context=actions.context(name);
                if(!context)continue;
                const std::string header=name+(actions.isContextActive(name)?" (active)":" (inactive)");
                if(!ImGui::CollapsingHeader(header.c_str(),ImGuiTreeNodeFlags_DefaultOpen))continue;
                for(const auto& mapping:context->mappings) {
                    ImGui::PushID(name.c_str());
                    ImGui::PushID(int(mapping.id)); // stable mapping id for runtime profile
                    const auto binding=platform::inputflow_config::detail::writeControl(mapping.control).dump(0);
                    ImGui::Text("%s  %s",mapping.action.c_str(),binding.c_str());
                    ImGui::SameLine();
                    if(ImGui::SmallButton("Rebind")){
                        rebindContext=name;rebindMapping=mapping.id;settingsError.clear();
                    }
                    if(rebindMapping==mapping.id&&rebindContext==name) {
                        ImGui::TextDisabled("Waiting for key / mouse / gamepad...");
                    }
                    for(const auto& sibling:context->mappings)
                        if(sibling.id!=mapping.id&&sibling.control==mapping.control)
                            ImGui::TextDisabled("Conflict: another action uses this control.");
                    ImGui::PopID();
                    ImGui::PopID();
                }
            }
        }
        ImGui::EndChild();
        ImGui::End();
        if(!settingsOpen)rebindMapping=0;
    }
    bool finishRebind(ein::Control control){
        if(!rebindMapping)return false;
        const bool ok=rebindInput(rebindContext,rebindMapping,control,rebindPolicy);
        rebindMapping=0;rebindContext.clear();
        return ok;
    }
    void init(gfx::Device& device) {
        gpuLifetime=std::make_unique<render::RenderDeviceLifetime>(device);
        configureInput();
        loadInputConfig();
        renderer.setGpuDeviceLease(gpuLifetime->lease());
        // LENS camera blocks (CameraBehavior.h, presets in CameraPresets.h): rules "camera", the map's on top.
        const auto cameraBlock=[&](const char* key){
            Json block=render::resolveCameraPreset(rules["camera"][key]);
            if(!block.isObject())block=Json::object();
            const Json mapCameraBlock=render::resolveCameraPreset(map["camera"][key]);
            for(const auto& [k,v]:mapCameraBlock.members())block.set(k,v);
            return block;};
        look.settings=render::cameraLookFrom(cameraBlock("firstPerson"));
        chase=render::cameraChaseFrom(cameraBlock("chase"));
        shoulder=render::CameraShoulder::from(cameraBlock("shoulder"));
        shoulderAbove=std::clamp(float(cameraBlock("shoulder")["above"].toDouble(0)),0.f,5.f);
        if(render::Renderer3D::mobileGlslBackend(device)) {
            // GLES / WebGL, as apps/client/GameClient.cpp: this host never sets a static light grid, and Edge on D3D11 needed
            // 60 s for each lit program with its code inside, 10 s without, 1.3 s with the one-tap sun shadow as well.
            device.setGlslPrelude("#define AIVERSE_NO_LIGHT_GRID 1\n");
            renderer.lights.setStaticLightGridShaders(false);
            renderer.setMobileShadowFilter(true);
            if(device.info().backend==gfx::Backend::GLES3)device.setDeferredShaderBuild(true);   // built when first drawn
        }
        renderer.init(device);renderer.setShadowQuality(render::ShadowQuality::Low);
        renderer.lights.setQuality(render::LightSystem::defaultQualityFor(device,platform::isTouchDevice()));
        renderer.lights.setMapMinExtent(128.0f);   // lamps down a corridor stay lit, not only those near the close shoulder camera   // per-pixel lamps on desktop GPUs (AIVERSE_LIGHTS overrides)
        // Hook 26: toon materials shade the nearest lamps per pixel, with the directional shadow map as the lamps' shadow.
        if(rules["actor"]["visual"].getBool("toonLamps",false))
            renderer.lights.setToonLamps(true,render::Renderer3D::mobileGlslBackend(device)?24:47);
        if(const auto& ramp=rules["actor"]["visual"]["toonRamp"];ramp.isObject())   // hook 29
            renderer.lights.setToonRamp(float(ramp["steps"].toDouble(4)),float(ramp["softness"].toDouble(0.05)),float(ramp["facing"].toDouble(1)),float(ramp["steps"].toDouble(4)<0.5?ramp["bright"].toDouble(1):ramp["low"].toDouble(0.35)));
        // Hook 34: the lamps' own shadows, and the project's screen effects (game.json "postfx", docs/prisma.md); the UI stays outside.
        if(const auto& shadows=rules["actor"]["visual"]["lampShadows"];shadows.isObject()) {
            const bool weak=render::Renderer3D::mobileGlslBackend(device);
            renderer.setShadowMapSize(int(shadows.getInt(weak?"weakSize":"size",weak?1024:2048)));renderer.setShadowQuality(render::ShadowQuality::High);
            renderer.lights.setToonLampShadows(int(shadows.getInt(weak?"weakLamps":"lamps",weak?2:4)),float(shadows["range"].toDouble(14)),float(shadows["light"].toDouble(0.15)));
        }
        // Hook 40: a material seen for the first time is compiled in the background; it appears when it is ready (HUD: state.loading).
        if(!render::Renderer3D::mobileGlslBackend(device))renderer.setAsyncPipelineCompiles(true);
        prisma.setGpuDeviceLease(gpuLifetime->lease());prisma.init(device);
        {std::vector<std::string> issues;prisma.configure(postfx,map["postfx"],&issues);for(const auto& issue:issues)std::fprintf(stderr,"actor client: postfx: %s\n",issue.c_str());}
        prisma.setQuality(render::Prisma::defaultQualityFor(device,platform::isTouchDevice()));
        if(!fxScene.init(device,
             [this](const std::string& p,std::string& out) {
                 return platform::readContentFile(projectRoot+"/"+p,out);
             },projectRoot+"/")) {
            std::fprintf(stderr,"SpectraFX FPS scene: %s\n",
                         fxScene.lastError().c_str());
        }
        // Data-declared entity effects (rules/map "spectraFx", inline
        // "spectraFx" on rules fps.weapons -> selector "weapon:<index>").
        if(!fxScene.configureEntityEffects(rules,map,
               {{"weapon:",&rules["actor"]["weapons"],"id"}}))
            std::fprintf(stderr,"SpectraFX entity effects: %s\n",
                         fxScene.lastError().c_str());
        if (const auto file=map.getStr("geometryScene"); !file.empty()) {
            auto reader=[&](const std::string& path,std::string& text){return platform::readContentFile(projectRoot+"/"+path,text);};
            std::string text;if(!reader(file,text))throw std::runtime_error("geometryScene: file not found: "+file);
            staticGeometry.load(device,Json::parse(text),reader);
        }
        if(map["roadNetwork"].isObject()) {   // the same spline roads as every other client (rules "roadTypes": cellMeters 1 on a metre map)
            roads.init(device,rules["roadTypes"],[this](const std::string& path,std::string& text){return platform::readContentFile(projectRoot+"/"+path,text);});
            roads.setMap(map);hasRoads=true;
        }
        gui.init(device,"engine/fonts/ui.ttf",17);
        render::MeshBuilder builder;builder.color(render::rgba(255,255,255)).box({0,0.5f,0},{1,1,1});cube=builder.upload(device);
        loadAnimatedCharacter(device);
        loadWeaponSocket();
        preloadModels();
        lang.load([](const auto& path,auto& out){return platform::readContentFile(path,out);},"en",{"engine/lang"});
        initProjectHud(device);   // after the language table: "@key" texts are translated while the document loads
        opening=projectHud;
        Simulation sim({1,config.tickRate,0},std::make_unique<game::GameCore>());actor::provideProjectFiles(sim,contentReader);sim.setup(rules,map);
        geometry=actor::host(sim).collision();activeExtensions=actor::host(sim).extensionNames();
        rotatedBoxes.clear();hiddenColliders.clear();cameraIgnoredColliders.clear();mapHasRotatedBoxes=false;
        // "hidden": true (hook 12): collision only, never drawn by the game view (art comes from models; the editor still shows it).
        for(const auto& b:map["colliders"].items()) {
            const bool hidden=b.getBool("hidden",false);
            if(!b.getBool("camera",true))cameraIgnoredColliders.insert(uint32_t(b.getInt("id",0)));
            if(b.has("yaw")) {
                mapHasRotatedBoxes=true;
                if(!hidden)rotatedBoxes.push_back({world::worldVector(b["center"],100000_fx),world::worldVector(b["half"],100000_fx),b["yaw"].fx()});
            } else if(hidden)hiddenColliders.insert(uint32_t(b.getInt("id",0)));
        }
        mapCameraCeilings.clear();
        for(const auto& b:map["cameraCeilings"].items())
            mapCameraCeilings.push_back({world::worldVector(b["min"],100000_fx),world::worldVector(b["max"],100000_fx)});
        refreshCameraGeometry();
        if(map["world"].getBool("async"))streamedScene=std::make_unique<world::WorldScene>(map["world"],contentReader);
        else chunks.configure(map["world"]);
        audio::AudioConfig ac;
        if(const char* mode=std::getenv("AIVERSE_AUDIO")){ac.openDevice=std::string(mode)!="off";ac.nullBackend=std::string(mode)=="null";}
        if(const char* wav=std::getenv("AIVERSE_AUDIO_CAPTURE"))ac.capturePath=wav;
        audio.init(ac);std::string bank,error;
        if(platform::readContentFile(projectRoot+"/audio.json",bank)||platform::readContentFile("engine/actor_audio.json",bank))if(!audio.loadBank(Json::parse(bank),[](const auto& file,auto& out){return platform::readContentFile(file,out);},&error))std::fprintf(stderr,"FPS audio: %s\n",error.c_str());
    }

    // Source-owned resource publication; MotionWeave and the presentation
    // ECS remain the sole pose/clock authority for every remote player.
    bool publishCharacterAppearance(const render::Model& model,
                                    const Json& fallbackGraph,
                                    std::string& error) {
        ::aiverse::view::AppearanceAssetRegistry::Request request;
        request.model=&model;
        request.sourceId=1; // registry asset key; NOT an individual actor ID
        request.appearance=rules["actor"]["visual"];
        request.materialLibrary=rules["actor"]["visual"]["materialLibrary"];
        request.animationGraph=characterGraphFile.empty()
            ?fallbackGraph:Json::string(characterGraphFile.string());
        if(!model.path.empty())request.sources.push_back(model.path);
        if(!characterGraphFile.empty()) {
            request.sources.push_back(characterGraphFile.string());
            request.graphReader=[](const std::string& path,std::string& out) {
                std::ifstream stream(path,std::ios::binary);
                if(!stream)return false;
                // Bounded read: a failed oversized edit must keep last-good.
                std::string bytes(256u*1024u+1u,'\0');
                stream.read(bytes.data(),std::streamsize(bytes.size()));
                const auto count=stream.gcount();
                if(stream.bad() || count>256*1024)return false;
                bytes.resize(size_t(count));
                out=std::move(bytes);
                return true;
            };
        }
        return characterAppearanceRegistry.publish(
            "fpsCharacter",request,{},
            [](const std::string& warning) {
                std::fprintf(stderr,"FPS appearance: %s\n",warning.c_str());
            },&error);
    }

    // Opt-in model for FPS remote players. Existing box fallback remains when
    // fps.visual.model is unset or the asset fails to load.
    void loadAnimatedCharacter(gfx::Device& device) {
        if(!gpuLifetime || !gpuLifetime->lease().validFor(device))
            throw std::logic_error("FPS animated character GPU device generation expired");
        const auto& view=rules["actor"]["visual"];
        const std::string file=view.getStr("model");
        if (file.empty()) return;
        // Own partially uploaded assets until the graph and optional bake
        // have compiled successfully; otherwise release their GPU buffers.
        std::unique_ptr<render::Model> pendingModel;
        try {
            std::vector<std::string> warnings;
            auto reader=[](const std::string& path,std::string& text) {
                return platform::readContentFile(path,text);
            };
            pendingModel=render::loadModel(projectRoot+"/"+file,reader,&warnings);
            auto& model=pendingModel;
            if (!model || !render::uploadModel(device,*model))
                throw std::runtime_error("model upload failed");
            Json def=view["animationGraph"];
            if (!def.isObject()) {
                // Generate a useful idle/walk graph from imported clip names.
                // Projects can supply their own full graph with parameters.
                Json nodes=Json::array();
                Json bind=Json::object();
                bind.set("id",Json::string("bind"));
                bind.set("kind",Json::string("bind"));
                nodes.push(bind);
                std::string output="bind";
                const int idle=model->findClip("Idle")>=0?model->findClip("Idle"):model->findClip("Stand");
                const int move=model->findClip("Run")>=0?model->findClip("Run"):model->findClip("Walk");
                auto addClip=[&](const char* id,int index){
                    Json node=Json::object();
                    node.set("id",Json::string(id));
                    node.set("kind",Json::string("clip"));
                    node.set("clip",Json::string(model->clips[size_t(index)].name));
                    nodes.push(node);
                };
                if (idle>=0) {addClip("idle",idle);output="idle";}
                if (move>=0) {
                    addClip("move",move);
                    if (output=="bind")output="move";
                    else {
                        Json blend=Json::object();
                        blend.set("id",Json::string("locomotion"));
                        blend.set("kind",Json::string("blend"));
                        blend.set("a",Json::string("idle"));
                        blend.set("b",Json::string("move"));
                        blend.set("parameter",Json::string("moving"));
                        nodes.push(blend);
                        output="locomotion";
                    }
                }
                def=Json::object();
                def.set("nodes",nodes);
                def.set("output",Json::string(output));
                def.set("parameters",Json::parse(R"({"moving":0,"speed":0})"));
            }
            // Optional project-local hot-reloadable graph asset; file revisions
            // never affect authoritative FPS simulation or networking.
            const auto graphFile=view.getStr("graphFile");
            if(!graphFile.empty()) {
                const auto local=std::filesystem::path(graphFile).lexically_normal();
                if(local.is_absolute() || local.empty() ||
                   *local.begin()==".." ||
                   graphFile.find("..")!=std::string::npos)
                    throw std::invalid_argument("animation graphFile escapes project");
                characterGraphFile=std::filesystem::path(projectRoot)/local;
            }
            // Both the initial file and later edits use the same immutable
            // appearance transaction (materials, node overrides, graph).
            std::string appearanceError;
            if(!publishCharacterAppearance(*model,def,appearanceError))
                throw std::runtime_error("FPS appearance: "+appearanceError);
            characterAppearance=characterAppearanceRegistry.find("fpsCharacter");
            if(!characterAppearance || !characterAppearance->graph)
                throw std::runtime_error("FPS appearance has no animation graph");
            const auto compiled=characterAppearance->graph;
            if(!characterGraphFile.empty()) {
                std::error_code ec;
                characterGraphStamp=std::filesystem::last_write_time(characterGraphFile,ec);
                characterGraphHasStamp=!ec;
            }
            // Authoring uses Workspace animations/montage/*.json. Opt-in
            // cosmetic montages never drive hit, reload or damage authority.
            const auto& montagePaths=view["montages"];
            if(!montagePaths.isNull() && !montagePaths.isObject())
                throw std::invalid_argument("actor.visual.montages must be an object");
            for(const char* action:{"shot","reload","death"}) {
                const std::string file=montagePaths.getStr(action);
                if(file.empty())continue;
                try {
                    const auto relative=std::filesystem::path(file).lexically_normal();
                    if(relative.empty() || relative.is_absolute() ||
                       *relative.begin()==".." || file.find("..")!=std::string::npos)
                        throw std::invalid_argument("montage path escapes project");
                    std::string text;
                    if(!platform::readContentFile(
                        (std::filesystem::path(projectRoot)/relative).string(),text))
                        throw std::runtime_error("montage file unavailable");
                    characterMontages[action]=motionweave::compileMontageAsset(
                        *model,Json::parse(text));
                }catch(const std::exception& e){
                    std::fprintf(stderr,"FPS MotionWeave montage %s: %s\n",action,e.what());
                }
            }
            // Complex imported controllers always use palette/graph evaluation.
            // Simple clip crowds can use the existing instanced GPU baked skinning.
            // MotionWeave chooses CPU Graph for complex rig/IK/controllers and
            // GPU-baked sampling for sufficiently populated simple crowds.
            // "bakedCrowd":true remains a backwards-compatible forced GPU hint.
            const auto preference=view.getStr("animationMode",
                view.getBool("bakedCrowd",false)?"gpu":"auto");
            backendPreference=motionweave::parseAnimationBackend(preference);
            backendOptions.gpuEnterActors=size_t(std::clamp<int64_t>(
                view.getInt("gpuEnterActors",24),1,1000));
            backendOptions.gpuExitActors=size_t(std::clamp<int64_t>(
                view.getInt("gpuExitActors",12),0,999));
            characterAnimationStatsEnabled=view.getBool("animationStats",false);
            const bool custom=view["animationGraph"].isObject() ||
                !characterGraphFile.empty();
            const bool hasSimpleClips=model->findClip("Idle")>=0 ||
                model->findClip("Stand")>=0 || model->findClip("Walk")>=0 ||
                model->findClip("Run")>=0;
            backendOptions.requiresCustomGraph=custom || !characterMontages.empty();
            characterBakeAvailable=
                backendPreference!=motionweave::AnimationBackendPreference::CpuGraph &&
                !backendOptions.requiresCustomGraph && hasSimpleClips && model->skinned() &&
                render::bakeAnimations(device,*model);
            backendOptions.gpuAvailable=characterBakeAvailable;
            characterBakedCrowd=characterBakeAvailable &&
                backendPreference==motionweave::AnimationBackendPreference::GpuBaked;
            const double scale=view["scale"].toDouble(1.0);
            if (std::isfinite(scale) && scale>0.001 && scale<100)
                characterScale=float(scale);
            const double offset=view["heightOffset"].toDouble(0.0);
            if (std::isfinite(offset) && std::abs(offset)<100)
                characterHeightOffset=float(offset);
            characterGraph=compiled;
            characterModel=std::move(model);
            for (const auto& warning:warnings)
                std::fprintf(stderr,"FPS animation import: %s\n",warning.c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr,"FPS animation disabled (box fallback): %s\n",e.what());
            if(pendingModel)render::releaseModel(device,*pendingModel);
            if(characterModel)render::releaseModel(device,*characterModel);
            characterGraph.reset();
            characterAppearance.reset();
            characterAppearanceRegistry.clear();
            characterModel.reset();
            characterBakeAvailable=false;
            characterBakedCrowd=false;
            characterGraphFile.clear();
            characterMontages.clear();
        }
    }
    bool showRemoteDeathMontage(const actor::CharacterSnapshot& remote) const {
        const auto* body=characterLook(remote.slot);
        if(characterBakedCrowd || remote.health>0 || (!characterModel&&!body))return false;
        const auto& montages=body?body->montages:characterMontages;
        const auto death=montages.find("death");
        const auto actor=characterEntities.find(remote.slot);
        if(death==montages.end() || actor==characterEntities.end())return false;
        const auto* slots=characterPresentation.tryGetConst<
            motionweave::AnimationMontageSlotsComponent>(actor->second);
        if(!slots)return false;
        for(const auto& player:slots->players)
            if(motionweave::MontagePlayer::active(player) && motionweave::MontagePlayer::slot(player)==death->second->slot)return true;
        return false;
    }
    void updateCharacterAnimations(double dt,const actor::CharacterSnapshot& local) {
        if ((!characterModel || !characterGraph) && characterLooks.empty()) return;
        const auto& actors=client->snapshot().characters;
        size_t remoteCount=0;
        for(const auto& remote:actors)
            if(remote.slot!=local.slot && remote.health>0)++remoteCount;
        backendOptions.visibleActors=remoteCount;
        const auto oldBackend=characterBakedCrowd?
            motionweave::AnimationBackend::GpuBaked:
            motionweave::AnimationBackend::CpuGraph;
        const auto nextBackend=motionweave::selectAnimationBackend(
            backendPreference,oldBackend,backendOptions);
        std::map<uint8_t,float> phaseHandoff;
        if((nextBackend==motionweave::AnimationBackend::GpuBaked)!=
            characterBakedCrowd) {
            // Transfer clip phase before recreating presentation components.
            // More complex controller/montage graphs never enter GPU mode.
            for(const auto& remote:actors) {
                const auto found=characterEntities.find(remote.slot);
                if(found==characterEntities.end())continue;
                std::optional<float> phase;
                if(characterBakedCrowd) {
                    const auto* crowd=characterPresentation.tryGetConst<
                        motionweave::AnimationCrowdComponent>(found->second);
                    if(crowd)
                        phase=motionweave::captureBakedClipPhase(
                            crowd->playback,*characterModel);
                } else {
                    const auto* player=characterPresentation.tryGetConst<
                        motionweave::AnimationPlayerComponent>(found->second);
                    if(player && player->instance)
                        phase=motionweave::captureGraphClipPhase(
                            *player->instance,*characterModel,
                            render::length(visual(remote.velocity))>.1f);
                }
                if(phase)phaseHandoff.emplace(remote.slot,*phase);
            }
            characterBakedCrowd=
                nextBackend==motionweave::AnimationBackend::GpuBaked;
            characterPresentation=World{};
            characterEntities.clear();
            characterLives.clear();
            // Keep characterActions: confirmed snapshot event history must
            // not reset merely because a rendering backend changed.
        }
        if(!characterGraphFile.empty() && ++animationReloadFrame%30u==0u) {
            std::error_code ec;
            const auto stamp=std::filesystem::last_write_time(characterGraphFile,ec);
            if(!ec && (!characterGraphHasStamp || stamp!=characterGraphStamp)) {
                characterGraphStamp=stamp;
                characterGraphHasStamp=true;
                characterAppearanceRegistry.invalidateSources(
                    {characterGraphFile.string()});
                std::string error;
                if(publishCharacterAppearance(*characterModel,Json{},error)) {
                    characterAppearance=characterAppearanceRegistry.find("fpsCharacter");
                    const auto compiled=characterAppearance->graph;
                    if(compiled!=characterGraph) {
                        // MotionWeave owns graph rebind semantics for ANY
                        // presentation source, independent of host genre.
                        // This does not create a second player or evaluator.
                        for(const auto& [slot,entity]:characterEntities) {
                            (void)slot;
                            (void)motionweave::rebindAnimationPresentationGraph(
                                characterPresentation,entity,
                                *characterModel,compiled);
                        }
                        characterGraph=compiled;
                    }
                } else
                    std::fprintf(stderr,
                        "FPS appearance hot reload (last good retained): %s\n",
                        error.c_str());
            }
        }
        std::set<uint8_t> presentSlots;
        for (const auto& remote:actors) {
            if (remote.slot==local.slot && !shoulder.enabled) continue;
            presentSlots.insert(remote.slot);
            const CharacterLook* body=characterLook(remote.slot);
            const std::string lookName=body?characterLookName(remote.slot):std::string();
            if(!body && !characterModel)continue;
            if(auto built=characterEntities.find(remote.slot);built!=characterEntities.end()&&characterLookOf[remote.slot]!=lookName) {
                characterPresentation.destroy(built->second);   // the look finished loading or changed
                characterEntities.erase(built);characterSprings.erase(remote.slot);wornParts.erase(remote.slot);
            }
            characterLookOf[remote.slot]=lookName;
            const auto& montages=body?body->montages:characterMontages;
            Entity e;
            const auto found=characterEntities.find(remote.slot);
            if (found==characterEntities.end()) {
                e=characterPresentation.create();
                characterEntities.emplace(remote.slot,e);
                characterPresentation.add<Traversal>(e);
                if(characterBakedCrowd) {
                    auto& crowd=characterPresentation.add<motionweave::AnimationCrowdComponent>(e);
                    crowd.model=characterModel.get();
                    if(const auto phase=phaseHandoff.find(remote.slot);
                       phase!=phaseHandoff.end())
                        crowd.initialNormalizedPhase=phase->second;
                    crowd.idle=characterModel->findClip("Idle");
                    if(crowd.idle<0)crowd.idle=characterModel->findClip("Stand");
                    crowd.walk=characterModel->findClip("Walk");
                    crowd.run=characterModel->findClip("Run");
                    if(crowd.walk<0)crowd.walk=crowd.run;
                    crowd.death=characterModel->findClip("Death");
                    characterPresentation.add<motionweave::AnimationCrowdSampleComponent>(e);
                } else {
                    auto& asset=characterPresentation.add<motionweave::AnimationAssetComponent>(e);
                    asset.model=body?body->model:characterModel.get();
                    asset.graph=body?body->graph:characterGraph;
                    characterPresentation.add<motionweave::AnimationPlayerComponent>(e);
                    characterPresentation.add<motionweave::AnimationPoseComponent>(e);
                    if(const auto phase=phaseHandoff.find(remote.slot);
                       phase!=phaseHandoff.end())
                        characterPresentation.add<motionweave::AnimationPhaseSeedComponent>(
                            e,motionweave::AnimationPhaseSeedComponent{phase->second});
                    characterPresentation.add<motionweave::AnimationInputsComponent>(e);
                    characterPresentation.add<motionweave::AnimationGraphNotifiesComponent>(e);
                    if(!montages.empty())
                        characterPresentation.add<motionweave::AnimationMontageSlotsComponent>(e);
                    characterPresentation.add<motionweave::AnimationBudgetComponent>(e);
                    characterPresentation.add<motionweave::AnimationSignificanceComponent>(e);
                }
            } else e=found->second;
            const auto knownLife=characterLives.find(remote.slot);
            const bool respawn=knownLife==characterLives.end() ||
                knownLife->second!=remote.life;
            characterLives[remote.slot]=remote.life;
            auto& traversal=characterPresentation.get<Traversal>(e);
            if(respawn || remote.health<=0 || remote.vehicle){traversal={};characterPose.erase(remote.slot);}
            std::string evadeMontage;
            if(config.locomotion && remote.health>0 && !remote.vehicle) {
                using Pose=net::authority::TraversalPose;
                auto pose=client->snapshot().traversal[remote.slot];
                if(remote.slot==local.slot) {
                    using Mode=lib::mechanics::LocomotionMode;
                    const auto mode=client->predictedLocomotion().state.mode;
                    pose=mode==Mode::WallRun?Pose::WallRun:mode==Mode::Grapple?Pose::Grapple:
                        mode==Mode::Dash&&config.motor.rollTicks?(actor::rolling(client->predictedLocomotion())?Pose::Roll:Pose::Dash):Pose::None;
                }
                if((pose==Pose::Roll||pose==Pose::Dash)&&pose!=characterPose[remote.slot]) {   // hook 23: montages rollForward .. dashRight
                    const auto velocity=visual(remote.velocity);
                    const float turn=remote.slot==local.slot?sentYaw*6.28318530718f:float(remote.yaw.toDouble()*6.283185307179586);
                    const float ahead=velocity.x*std::sin(turn)+velocity.z*std::cos(turn),left=velocity.x*std::cos(turn)-velocity.z*std::sin(turn);
                    evadeMontage=std::string(pose==Pose::Roll?"roll":"dash")+
                        (std::abs(ahead)>=std::abs(left)?(ahead>=0?"Forward":"Back"):(left>0?"Left":"Right"));
                }
                characterPose[remote.slot]=pose;
                traversal.update(pose==Pose::WallRun?Traversal::Move::WallRun:
                                 pose==Pose::Grapple?Traversal::Move::Grapple:Traversal::Move::Normal,
                                 visual(remote.velocity),float(dt));
            }
            // These are confirmed server snapshot counters. Repeated and
            // out-of-order snapshots cannot restart cosmetic montages.
            auto triggers=characterActions[remote.slot].observe({
                client->snapshot().tick,remote.life,remote.shots,
                remote.reloadUntil,remote.health});
            const auto speed=render::length(visual(remote.velocity));
            if(characterBakedCrowd) {
                auto& crowd=characterPresentation.get<motionweave::AnimationCrowdComponent>(e);
                if(respawn){crowd.playback={};crowd.playing=-2;}
                crowd.speed=speed;
                crowd.dead=remote.health<=0;
            } else {
                auto& player=characterPresentation.get<motionweave::AnimationPlayerComponent>(e);
                if(respawn)player.restart=true;
                if(auto* slots=characterPresentation.tryGet<motionweave::AnimationMontageSlotsComponent>(e)) {
                    if(respawn)slots->players.clear();
                    // Hook 39: the server does not say where a hit came from, so the reactions take turns.
                    static constexpr const char* hits[]{"hitFront","hitLeft","hitBack","hitRight"};
                    const char* hitMontage=hits[(client->snapshot().tick/7+remote.slot)%4];
                    const char* asked=nullptr;   // hook 43
                    for(const auto& ext:actor::actorClientExtensions())
                        if(!asked&&ext.characterMontage&&extensionActive(ext.name))asked=ext.characterMontage(remote.slot);
                    for(const auto& [enabled,action] : std::initializer_list<std::pair<bool,const char*>>{
                        {asked!=nullptr,asked},{!evadeMontage.empty(),evadeMontage.c_str()},{triggers.hurt,hitMontage},{triggers.death,"death"},{triggers.reload,"reload"},{triggers.fire,"shot"}}) {
                        if(!enabled)continue;
                        const auto asset=montages.find(action);
                        if(asset!=montages.end())
                            motionweave::playAnimationSlot(*slots,asset->second);
                    }
                }
                auto& inputs=characterPresentation.get<motionweave::AnimationInputsComponent>(e).overrides;
                inputs.values.clear();
                inputs.set("speed",speed);
                if(config.locomotion)traversal.writeParameters(inputs);
                inputs.set("moving",speed>.1f?1.f:0.f);
                inputs.set("dead",remote.health<=0?1.f:0.f);
                inputs.set("grounded",remote.grounded?1.f:0.f);
                inputs.set("reloading",remote.reloadUntil?1.f:0.f);
                if(body) {
                    // Hook 21: eased 0..1 parameters: moving, ahead (1 forward, 0 back), rightward, sideways (share of strafing),
                    // running, crouching, armed, plus the extensions' own (characterInputs).
                    auto& eased=characterSmoothed[remote.slot];
                    if(respawn)eased.clear();
                    const float blend=1.f-std::exp(-float(std::clamp(dt,0.,.25))*12.f);
                    const auto ease=[&](const char* name,float target) {
                        const auto [entry,fresh]=eased.try_emplace(name,target);
                        if(!fresh)entry->second+=(target-entry->second)*blend;
                        inputs.set(name,entry->second);
                    };
                    const auto velocity=visual(remote.velocity);
                    const float turn=remote.slot==local.slot?sentYaw*6.28318530718f:float(remote.yaw.toDouble()*6.283185307179586);
                    const float ahead=velocity.x*std::sin(turn)+velocity.z*std::cos(turn),left=velocity.x*std::cos(turn)-velocity.z*std::sin(turn);
                    const float flat=std::hypot(ahead,left);
                    ease("moving",flat>.3f?1.f:0.f);
                    if(flat>.3f) {
                        ease("ahead",ahead>=-.1f*flat?1.f:0.f);ease("rightward",left<0?1.f:0.f);
                        ease("sideways",std::abs(left)/(std::abs(left)+std::abs(ahead)));
                    } else for(const char* name:{"ahead","rightward","sideways"})ease(name,eased.count(name)?eased[name]:(name[0]=='a'?1.f:0.f));
                    ease("crouching",remote.crouched?1.f:0.f);
                    ease("armed",remote.owned&(1u<<remote.weaponIndex)?1.f:0.f);
                    for(const auto& ext:actor::actorClientExtensions())if(ext.characterInputs&&extensionActive(ext.name))
                        ext.characterInputs(remote.slot,[&](const char* name,float value){ease(name,value);});
                }
                auto& significance=characterPresentation.get<motionweave::AnimationSignificanceComponent>(e);
                const float distance=render::length(visual(remote.pos-local.pos));
                significance.pixels=720.f*1.8f/std::max(1.f,distance);
                significance.importance=remote.team==local.team?1.25f:1.f;
                significance.visible=remote.health>0 || showRemoteDeathMontage(remote);
            }
        }
        // Drop view entities no longer present in the replicated actor set.
        // Reused actor slots then get a fresh visual player and montage clock.
        for(auto it=characterEntities.begin();it!=characterEntities.end();) {
            if(!presentSlots.contains(it->first)) {
                characterPresentation.destroy(it->second);
                characterLives.erase(it->first);
                characterActions.erase(it->first);characterSmoothed.erase(it->first);characterSprings.erase(it->first);wornParts.erase(it->first);characterPose.erase(it->first);characterLookOf.erase(it->first);
                it=characterEntities.erase(it);
            } else ++it;
        }
        if(characterBakedCrowd)
            motionweave::stepAnimationCrowd(characterPresentation,
                float(std::clamp(dt,0.,.25)));
        else {
            motionweave::AnimationBudgetPolicy budget;
            budget.fullRateSlots=32;budget.mediumRateSlots=96;
            motionweave::assignAnimationBudgets(characterPresentation,budget);
            // Persistent workers are created lazily when a sufficiently
            // populated palette/graph scene actually needs CPU animation.
            if(characterEntities.size()>=16 && !characterScheduler)
                characterScheduler=std::make_unique<motionweave::MotionWeaveScheduler>();
            if(characterScheduler)
                lastAnimationStats=motionweave::MotionWeave::update(
                    characterPresentation,float(std::clamp(dt,0.,.25)),
                    *characterScheduler);
            else {
                motionweave::MotionWeave::update(characterPresentation,
                    float(std::clamp(dt,0.,.25)));
                lastAnimationStats={};
            }
            motionweave::dispatchAnimationCues(characterPresentation,
                [&](const motionweave::AnimationCue& cue) {
                    if(cue.name!="step" && cue.name!="footstep" && cue.name!="land")
                        return; // weapon hits/reloads remain server-authoritative
                    for(const auto& [slot,entity]:characterEntities)
                        if(entity==cue.entity) {
                            for(const auto& remote:client->snapshot().characters)
                                if(remote.slot==slot && remote.health>0) {
                                    audio::PlayParams params;params.positional=true;
                                    params.x=float(remote.pos.x.toDouble());
                                    params.y=float(remote.pos.y.toDouble());
                                    params.z=float(remote.pos.z.toDouble());
                                    audio.play("step",params);
                                }
                            break;
                        }
                });
        }
    }
    void event(const platform::Event& e) {
        using E=platform::EventType; using K=platform::Key;
        gui.handleEvent(e);
        if(e.type==E::KeyDown&&e.key==K::F10&&!e.repeat){
            settingsOpen=!settingsOpen;
            rebindMapping=0;
            platform::setPointerLock(false);
            inputAdapter.focusLost();
            fireHeld=fireQueued=jumpQueued=aimHeld=false;input.buttons=0;
            return;
        }
        if(e.type==E::KeyUp)heldKeys.erase(int(e.key));
        else if(e.type==E::KeyDown&&e.key!=K::Unknown)heldKeys.insert(int(e.key));
        if(e.type==E::KeyDown&&!e.repeat&&!settingsOpen&&e.key!=K::Unknown&&framePresses.size()<16)framePresses.push_back(int(e.key));
        if(settingsOpen) {
            if(rebindMapping && e.type==E::KeyDown && !e.repeat) {
                if(e.key==K::Escape){rebindMapping=0;rebindContext.clear();}
                else if(e.key!=K::Unknown)
                    finishRebind({ein::Device::Keyboard,int(e.key)});
            }else if(rebindMapping && e.type==E::MouseDown && e.button>=0 && e.button<=4){
                finishRebind({ein::Device::MouseButton,e.button});
            }else if(e.type==E::KeyDown && e.key==K::Escape) {
                settingsOpen=false;rebindMapping=0;rebindContext.clear();
            }
            if(e.type!=E::FocusLost)return;
        }
        if(e.type==E::FocusLost){
            platform::setPointerLock(false);inputAdapter.focusLost();
            input.buttons=0;input.action=actor::Action::None;
            fireHeld=fireQueued=jumpQueued=aimHeld=false;
            return;
        }
        if(menuDocument) {   // hook 19: Esc toggles the pause menu, which then owns mouse and keyboard
            if(e.type==E::KeyDown&&e.key==K::Escape&&!e.repeat){setMenuOpen(!menuOpen);return;}
            if(menuOpen){gameUi.handleEvent(e);return;}
        }
        if(hudCursor&&e.type!=E::KeyDown&&e.type!=E::KeyUp){gameUi.handleEvent(e);return;}   // hook 22
        if(e.type==E::KeyDown&&e.key==K::Escape){
            platform::setPointerLock(false);inputAdapter.focusLost();
            input.buttons=0;input.action=actor::Action::None;
            fireHeld=fireQueued=jumpQueued=aimHeld=false;
            return;
        }
        if(e.type==E::MouseDown&&e.button==0&&!platform::pointerLocked())
            platform::setPointerLock(true);
        // Gameplay context is only fed while the viewport owns the pointer lock.
        if(platform::pointerLocked()||e.type==E::KeyUp||e.type==E::MouseUp)
            inputAdapter.onEvent(e);
    }
#ifndef __EMSCRIPTEN__
    // The listen server, as --listen starts it (also used by --lan when nobody else is hosting).
    void startListening() {
        openLocalAuthority(*this);
        if(!udp.open(lan.port)||!ws.open(uint16_t(lan.port+1)))throw std::runtime_error("cannot open listen server");
        listen=true;
    }
    void lanSearchFrame(gfx::Device& device,double dt,uint64_t now) {
        if(!lan.startedAt){
            lan.startedAt=now;
            if(!lan.discovery.browse(lan.game))std::fprintf(stderr,"[actor client] lan: cannot browse the network, hosting instead\n");
            else std::fprintf(stderr,"[actor client] lan: searching for a game (%u ms)\n",lan.waitMs);
        }
        lan.discovery.update(now);
        for(const auto& [address,host]:lan.discovery.hosts())lan.firstSeen.emplace(address,now);
        if(now-lan.startedAt>=lan.waitMs){
            std::vector<actor::LanHostCandidate> candidates;
            for(const auto& [address,host]:lan.discovery.hosts()){
                candidates.push_back({address,host.label,lan.firstSeen[address]});
                std::fprintf(stderr,"[actor client] lan: host %s label \"%s\"%s\n",address.c_str(),host.label.c_str(),actor::lanAcceptsLabel(host.label)?"":" (skipped)");
            }
            lan.discovery.close();lan.searching=false;
            if(const auto chosen=actor::chooseLanHost(candidates)){
                std::fprintf(stderr,"[actor client] lan: joining udp://%s\n",chosen->c_str());
                lan.status="LAN: joined "+*chosen;
                connectRemote(*this,"udp://"+*chosen,{});
            } else {
                startListening();
                std::fprintf(stderr,"[actor client] lan: no open game found, hosting on udp %u\n",unsigned(lan.port));
                lanHostUpdate(now);
            }
            return;   // the next frame is the first real one
        }
        device.beginFrame(platform::framebufferWidth(),platform::framebufferHeight());
        gui.newFrame(dt);
        ImGui::SetNextWindowPos({16,16});ImGui::SetNextWindowBgAlpha(0.65f);
        ImGui::Begin("##lan",nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoInputs);
        ImGui::TextUnformatted("Searching for a game...");ImGui::End();
        gfx::PassDesc pass;pass.clearColor[0]=0.2f;pass.clearColor[1]=0.28f;pass.clearColor[2]=0.36f;
        device.beginPass(pass);gui.render();device.endPass();device.endFrame();
    }
    // While hosting under --lan: re-evaluate the label once a second and keep the advertisement in step; answer queries every frame.
    void lanHostUpdate(uint64_t now) {
        if(now>=lan.nextLabelAt){
            lan.nextLabelAt=now+1000;
            const auto label=lan.debugLabelSet?lan.debugLabel:actor::lanLabelNow();
            if(label.empty()){if(lan.advertising){lan.discovery.close();lan.advertising=false;lan.label.clear();std::fprintf(stderr,"[actor client] lan: stopped advertising\n");}}
            else if(!lan.advertising||label!=lan.label){
                lan.advertising=lan.discovery.advertise(lan.game,label,lan.port);lan.label=label;
                std::fprintf(stderr,lan.advertising?"[actor client] lan: advertising \"%s\" on udp %u\n":"[actor client] lan: cannot advertise (\"%s\", udp %u)\n",label.c_str(),unsigned(lan.port));
            }
        }
        lan.discovery.update(now);
        if(server){
            int players=0;for(size_t i=1;i<=map["players"].size();++i)if(server->occupied(uint8_t(i)))++players;
            if(players!=lan.shownPlayers){lan.shownPlayers=players;std::fprintf(stderr,"[actor client] lan: hosting, %d player(s)\n",players);}
            lan.status="LAN: hosting \""+lan.label+"\", "+std::to_string(players)+" player(s)";
        }
    }
#endif
    void frame(gfx::Device& device,double dt, std::optional<unsigned> fixedSteps = {}) {
        const auto frameStarted=terraweave::HorizonFrameTimingBridge::Clock::now();
        frameLog.begin();
        if((!menuAction.empty()&&!runMenuAction())||quitting)return;   // hook 19
        // Shader variants invalidated by quality/instance changes belong
        // to the host Device and retire only after real GPU completion.
        if(renderer.pendingProgramRetirements()!=0)
            renderer.collectRetiredPrograms();
        if(renderer.pendingTargetRetirements()!=0)
            renderer.collectRetiredTargets();
        if(renderer.hasPendingModelPipelineJobs())
            renderer.pollPendingModelPipelineJobs();
        const auto now=net::nowMs();
#ifndef __EMSCRIPTEN__
        if(lan.searching){lanSearchFrame(device,dt,now);return;}
        if(listen&&!lan.game.empty())lanHostUpdate(now);
        if(listen) {
            auto admit=[&](auto connections){for(auto& conn:connections){uint8_t slot=0;for(size_t i=2;i<=map["players"].size();++i)if(!map["players"][i-1].getBool("bot",false)&&!server->occupied(uint8_t(i))){slot=uint8_t(i);break;}if(slot)server->attach(slot,std::move(conn));else conn->close();}};
            admit(udp.poll(now));admit(ws.poll(now));
            if(online){actor::updateOnline(*online,*server,map,now);admit(online->poll(now));}
        }
#endif
        client->updateStreaming();client->poll(now);if(server)server->poll(now);
        frameLog.part("network");
        uploadReadyModels(device);updateCharacterLooks(device);updateOpening(float(std::min(dt,0.25)));
        frameLog.part("looks");
        bool cursor=false;   // hook 22
        for(const auto& e:actor::actorClientExtensions())if(e.wantsCursor&&extensionActive(e.name)&&e.wantsCursor())cursor=true;
        if(cursor!=hudCursor){hudCursor=cursor;if(!menuOpen&&!settingsOpen)platform::setPointerLock(!cursor);}
        const bool playing=platform::pointerLocked() && !settingsOpen && !menuOpen;
        if(settingsOpen) {
            platform::pollGamepads();
            if(rebindMapping){
                for(int pad=0;pad<platform::kMaxGamepads && rebindMapping;++pad){
                    const auto& state=platform::gamepad(pad);
                    if(!state.connected)continue;
                    for(int button=0;button<int(platform::PadButton::Count);++button){
                        if(state.pressed(platform::PadButton(button))){
                            finishRebind({ein::Device::GamepadButton,button,pad});break;
                        }
                    }
                    for(int axis=0;axis<int(platform::PadAxis::Count)&&rebindMapping;++axis)
                        if(std::abs(state.axis(platform::PadAxis(axis)))>0.8f)
                            finishRebind({ein::Device::GamepadAxis,axis,pad});
                }
            }
        }
        if(playing){
            inputAdapter.pollGamepads();
            const auto events=actions.update(float(std::min(dt,0.25)));
            for(const auto& e:events){
                if(e.phase!=ein::Phase::Triggered)continue;
                const auto& name=e.action;
                if(name=="Jump")jumpQueued=true;
                else if(name=="Fire")fireQueued=true;
                else if(name=="Prone")prone=!prone;
                else if(name=="Frag")input.action=actor::Action::Frag;
                else if(name=="Smoke")input.action=actor::Action::Smoke;
                else if(name=="Flash")input.action=actor::Action::Flash;
                else if(name=="Heal")input.action=actor::Action::Heal;
                else if(name=="Interact")input.action=actor::Action::Interact;
                else if(name=="Drop")input.action=actor::Action::Drop;
                else if(name=="Plant")input.action=actor::Action::Plant;
                else if(name=="Vault")input.action=actor::Action::Vault;
                else if(name=="Buy"){
                    input.action=actor::Action::Buy;input.argument=buySelection;
                    input.buttons=(input.buttons&~uint32_t(actor::WeaponMask))|actor::selectWeapon(buySelection);
                }else if(name=="Weapon1"||name=="Weapon2"||name=="Weapon3"||name=="Weapon4"){
                    buySelection=uint32_t(name.back()-'1');
                    input.buttons=(input.buttons&~uint32_t(actor::WeaponMask))|actor::selectWeapon(buySelection);
                }else if(name=="Attach1"||name=="Attach2"||name=="Attach3"){
                    input.action=actor::Action::Attach;input.argument=6+uint32_t(name.back()-'1');
                }
            }
            auto held=[&](const char* name){const auto* state=actions.state(name);return state&&state->active;};
            fireHeld=held("Fire");aimHeld=held("Aim");
            if(const auto* mouse=actions.state("Look");mouse&&mouse->active)
                look.motion(mouse->value.x,mouse->value.y,aimHeld);
            if(const auto* stick=actions.state("LookStick");stick&&stick->active){
                const float pxPerSecond=1400.0f;
                const float scaled=float(std::min(dt,0.25))*pxPerSecond;
                look.motion(stick->value.x*scaled,stick->value.y*scaled,aimHeld);
            }
        }else{
            inputAdapter.focusLost();heldKeys.clear();
            input.buttons=0;input.action=actor::Action::None;
            fireHeld=fireQueued=jumpQueued=aimHeld=false;
        }
        if(playing||(hudCursor&&!settingsOpen&&!menuOpen)){
            // Hook 4: extension commands for this frame's input (ActorClientExtension::input).
            for(const auto& e:actor::actorClientExtensions())if(e.input&&extensionActive(e.name)) {
                actor::ClientInputContext ic;ic.dt=float(std::min(dt,0.25));ic.tick=client->snapshot().tick;ic.slot=client->predicted().slot;
                ic.keyPressed=[&](int key){return std::find(framePresses.begin(),framePresses.end(),key)!=framePresses.end();};
                ic.keyHeld=[&](int key){return heldKeys.contains(key);};
                e.input(ic);
                if(ic.sent){input.action=actor::Action::Extension;input.argument=ic.packed;}
            }
        }
        if(input.action==actor::Action::None)for(const auto& e:actor::actorClientExtensions())if(e.report&&extensionActive(e.name))   // hook 44
            if(const auto command=e.report(renderer.pendingPipelineCompiles()+requestedModels.size(),float(std::min(dt,0.25)))){input.action=actor::Action::Extension;input.argument=*command;break;}
        if(uiCommand){input.action=actor::Action::Extension;input.argument=*uiCommand;uiCommand.reset();}   // hook 22
        // Hook 21: the server drives this character: look where it looks.
        if(serverDrives(client->predicted().slot))
            for(const auto& self:client->snapshot().characters)if(self.slot==client->predicted().slot&&self.health>0) {
                const float blend=1.f-std::exp(-float(std::min(dt,0.25))*6.f);
                const auto turnTo=[blend](float& yaw,float to){float turn=to-yaw;turn-=std::round(turn);yaw+=turn*blend;yaw-=std::floor(yaw);};
                turnTo(drivenYaw,float(self.yaw.toDouble()));
                const auto view=shoulder.enabled?drivenView(self,float(std::min(dt,0.25))):std::pair{float(self.yaw.toDouble()),float(self.pitch.toDouble())*0.5f};
                turnTo(look.yaw,view.first);
                look.pitch+=(view.second-look.pitch)*blend;
            }
        framePresses.clear();
        auto held=[&](const char* name){const auto* state=actions.state(name);return state&&state->active;};
        if (fixedSteps) accumulated=double(*fixedSteps)/config.tickRate;
        else accumulated+=std::min(dt,0.25);
        int budget=8;
        while(accumulated>=1.0/config.tickRate&&budget--){
            const auto* move=actions.state("Move");
            input.forward=move?int32_t(std::clamp(move->value.y,-1.0f,1.0f)*1000):0;
            input.right=move?int32_t(std::clamp(move->value.x,-1.0f,1.0f)*1000):0;
            input.buttons&=uint32_t(actor::WeaponMask);
            if(jumpQueued)input.buttons|=actor::Jump;
            if(aimHeld)input.buttons|=actor::Aim;
            if(prone)input.buttons|=actor::Prone;
            if(fireHeld||fireQueued)input.buttons|=actor::Fire;
            if(held("Crouch"))input.buttons|=actor::Crouch;
            if(held("Sprint"))input.buttons|=config.motor.rollTicks?actor::Dash:actor::Sprint;   // hook 23: with rolls, Shift is the quick dash
            if(held("Reload"))input.buttons|=actor::Reload;
            if(config.melee.enabled){
                if(held("Melee"))input.buttons|=actor::Melee;
                if(held("Block"))input.buttons|=actor::Block;
                if(held("LockOn"))input.buttons|=actor::LockOn;
            }
            if(config.locomotion){
                if(held("Dash"))input.buttons|=actor::Dash;
                if(held("Grapple"))input.buttons|=actor::Grapple;
                if(held("Glide"))input.buttons|=actor::Glide;
            }
            if(cinematicActive||opening){input.forward=0;input.right=0;input.buttons&=uint32_t(actor::WeaponMask);}   // hook 14: a cutscene plays
            // Testing (screenshots): AIVERSE_FPS_WATCH=1 turns the view to the nearest living remote character.
            static const bool watchRemote=std::getenv("AIVERSE_FPS_WATCH")!=nullptr;
            if(watchRemote) {
                const auto& self=client->predicted();float best=1e9f;
                for(const auto& other:client->snapshot().characters) {
                    if(other.slot==self.slot||other.health<=0)continue;
                    const auto d=visual(other.pos-self.pos);
                    const bool hidden=geometry.cast(self.pos+Vec3{{},1_fx,{}},other.pos-self.pos).hit;
                    const float dist=render::length(d)+(hidden?1000.0f:0.0f);   // prefer characters in sight
                    if(dist>0.5f&&dist<best){best=dist;look.yaw=std::atan2(d.x,d.z)/6.28318530718f;if(look.yaw<0)look.yaw+=1;look.pitch=-0.01f;}
                }
            }
            float aimYaw=look.yaw,aimPitch=look.pitch;
            if(localThirdPerson&&aimValid) {
                // Aim from the character's eye (the server's shot origin) at the point under the crosshair, not along the
                // camera direction: the camera sits a shoulder offset away, so a parallel ray lands beside the crosshair.
                const auto& self=client->predicted();
                if(self.health>0&&!self.vehicle) {
                    const auto from=self.pos+Vec3{{},actor::stanceHeight(self,config.motor)-Real::fromRatio(1,10),{}};
                    const double dx=(aimPoint.x-from.x).toDouble(),dy=(aimPoint.y-from.y).toDouble(),dz=(aimPoint.z-from.z).toDouble();
                    const double flat=std::hypot(dx,dz);
                    if(flat>0.5) {   // a point almost above / below the eye keeps the camera direction
                        aimYaw=float(std::atan2(dx,dz)/6.283185307179586);if(aimYaw<0)aimYaw+=1;
                        aimPitch=float(std::atan2(dy,flat)/6.283185307179586);
                        // Walking stays relative to the camera heading: turn the move vector back by the yaw correction.
                        float delta=aimYaw-look.yaw;delta-=std::round(delta);
                        const float radians=delta*6.28318530718f,c=std::cos(radians),s=std::sin(radians);
                        const float f=float(input.forward),r=float(input.right);
                        input.forward=int32_t(std::clamp(std::lround(f*c-r*s),-1000L,1000L));
                        input.right=int32_t(std::clamp(std::lround(f*s+r*c),-1000L,1000L));
                    }
                }
            }
            if(serverDrives(client->predicted().slot))
                for(const auto& self:client->snapshot().characters)if(self.slot==client->predicted().slot){aimYaw=float(self.yaw.toDouble());aimPitch=float(self.pitch.toDouble());}
            sentYaw=aimYaw;sentPitch=aimPitch;
            input.yaw=fromQ16(int64_t(aimYaw*65536));input.pitch=fromQ16(int64_t(aimPitch*65536));
            int32_t pace=1000;   // hook 46
            for(const auto& e:actor::actorClientExtensions())if(e.movePace&&extensionActive(e.name))pace=std::min(pace,e.movePace(client->predicted().slot));
            client->setPace(pace);
            if(client->submit(input)){
                fireQueued=jumpQueued=false;
                input.action=actor::Action::None;
                input.buttons&=~uint32_t(actor::Jump|actor::WeaponMask);
            }
            if(server){
                frameLog.tickBegin();server->poll(now);const bool stepped=server->step();frameLog.tickEnd();
                if(!stepped){accumulated=0;break;}
                client->poll(now);
            }
            accumulated-=1.0/config.tickRate;
        }
        // Streamed WorldScene GPU ownership is retired only at this
        // real device-frame boundary, before any new scene submissions.
        if(streamedScene && streamedScene->pendingGpuRetirements()!=0)
            (void)streamedScene->collectRetired(device);
        if(staticGeometry.pendingGpuRetirements()!=0)
            (void)staticGeometry.collectRetired(device);
        frameLog.part("simulation");
        device.beginFrame(platform::framebufferWidth(),platform::framebufferHeight());
        frameLog.part("wait");
        // GPU query belongs to this FPS frame's command buffer. Unsupported
        // backends transparently use measured CPU callback time only.
        horizonFrameTiming.begin(device,streamedScene.get());
        gui.newFrame(dt);
        auto actor=client->predicted();viewTime+=dt;
        if(serverDrives(actor.slot))followSnapshots(actor,dt);
        // Actor extensions: the server's collision changes reach the drawn / line-of-sight geometry too, and the extensions' records are delivered.
        if(client->extensionTableVersion()!=extensionTableSeen){extensionTableSeen=client->extensionTableVersion();actor::applyExtensionBoxes(geometry,client->extensionTable().boxes);refreshCameraGeometry();std::fprintf(stderr,"[actor client] extension collision table #%u at tick %u: %zu boxes, %zu nav regions\n",extensionTableSeen,client->snapshot().tick,client->extensionTable().boxes.size(),client->extensionTable().nav.size());}
        for(const auto& record:client->takeExtensionRecords())
            for(const auto& e:actor::actorClientExtensions())if(e.name==record.extension&&e.onRecord)
                e.onRecord(record.id,{reinterpret_cast<const uint8_t*>(record.bytes.data()),record.bytes.size()},record.tick);
        presentHaptics(std::clamp(dt,0.0,0.25),actor);
        updateCharacterAnimations(dt,actor);
        if(actor.reloadUntil&&!lastReload)audio.play("reload");
        lastReload=actor.reloadUntil;
        stepSound+=dt;
        if(actor.grounded&&actor.health>0&&!actor.prone&&!actor.vehicle&&actor.velocity.xz().lengthSq()>1_fx&&stepSound>0.38){audio.play("step");stepSound=0;}
        for(const auto& remote:client->snapshot().characters){
            auto it=heardShots.find(remote.slot);
            if(it!=heardShots.end()&&it->second.first==remote.life&&remote.shots>it->second.second){
                audio::PlayParams params;params.positional=remote.slot!=actor.slot;params.x=float(remote.pos.x.toDouble());params.y=float(remote.pos.y.toDouble());params.z=float(remote.pos.z.toDouble());
                params.volume=(remote.attachments[remote.weaponIndex]&2)?0.22f:0.7f;
                if(params.positional&&geometry.cast(actor.pos+Vec3{{},1_fx,{}},remote.pos-actor.pos).hit)params.volume*=0.25f;
                audio.play("shot"+std::to_string(remote.weaponIndex),params);
            }
            heardShots[remote.slot]={remote.life,remote.shots};
        }
        flash=std::max(0.0,flash-dt);hitFlash=std::max(0.0,hitFlash-dt);
        // Local predicted shot presentation only; never publish another
        // network or authoritative event. Four FX requests per frame max.
        const uint32_t fxLocalShots=shownLife==actor.life &&
            actor.shots>shownShots?std::min(uint32_t(actor.shots-shownShots),4u):0u;
        if(shownLife==actor.life) {
            if(actor.shots>shownShots)flash=0.09;
            if(actor.hits>shownHits)hitFlash=0.18;
        }
        shownLife=actor.life;shownShots=actor.shots;shownHits=actor.hits;
        const auto& weapon=config.weapons[std::min(size_t(actor.weaponIndex),config.weapons.size()-1)];
        snapshotAge+=dt;

        if(client->snapshot().tick!=lastSnapshotTick) {
            if(frameLog.setting&&lastSnapshotTick&&(snapshotAge>2.5/config.snapshotRate||(client->snapshot().tick-lastSnapshotTick)*config.snapshotRate>2*config.tickRate))
                std::fprintf(stderr,"[snapshot] the world stood still for %.0f ms, then moved %u ticks at once (%llu refused so far)\n",snapshotAge*1000,client->snapshot().tick-lastSnapshotTick,(unsigned long long)client->refusedSnapshots());
            previousSnapshot=received;received=client->snapshot();lastSnapshotTick=received.tick;snapshotAge=0;
        }
        const float interpolation=float(std::min(1.0,snapshotAge/snapshotSpan()));
        world::Cell origin=geometry.cell(actor.pos);
        bool fxOriginReady=true;
        if(fxOriginValid && origin!=fxOrigin) {
            if(!fxScene.resetScene()) fxOriginReady=false;
        }
        if(fxOriginReady) {
            fxOrigin=origin;
            fxOriginValid=true;
        }
        // If a reset could not safely run outside a GPU encoder, do not
        // enqueue or render VFX in mismatched floating-origin coordinates.
        // The next frame retries the reset before accepting new FX.
        Vec3 eye=actor.pos+Vec3{{},actor::stanceHeight(actor,config.motor)-Real::fromRatio(1,10),{}};
        auto localEye=visual(world::relativeTo(eye,origin,32));
        auto cameraLook=look;cameraLook.pitch+=float(actor.recoil.toDouble());
        auto cam=cameraLook.camera(localEye);
        bool showLocalBody=false;
        if(actor.life!=shoulderLife || actor.vehicle || actor.health<=0)shoulder.reset();
        shoulderLife=actor.life;
        if(shoulder.enabled && extensionCameraBoxesVersion()!=cameraBoxesSeen)refreshCameraGeometry();   // hook 16c
        bool closeView=false;   // hook 31
        for(const auto& e:actor::actorClientExtensions())if(e.firstPerson&&extensionActive(e.name)&&e.firstPerson(actor.pos))closeView=true;
        if(closeView)shoulder.reset();
        if(shoulder.enabled && !closeView && !actor.vehicle && actor.health>0) {
            namespace boom=lib::gameplay::camera;
            const auto translation=Vec3{}-world::relativeTo(Vec3{},origin,32);
            const auto probe=[&](boom::V3 start,boom::V3 direction,float distance,float radius) {
                const auto fixed=[](float n){return fromQ16(int64_t(std::llround(double(n)*kQ16One)));};
                const Vec3 p{fixed(start.x),fixed(start.y),fixed(start.z)};
                const Vec3 d{fixed(direction.x*distance),fixed(direction.y*distance),fixed(direction.z*distance)};
                const auto r=fixed(radius);
                const auto hit=cameraGeometry.cast(translation+p,d,{r,r,r});
                float reach=hit.hit?distance*float(hit.fraction.toDouble()):distance;
                // hook 16: floor / ceiling slabs stop the boom only on their top and bottom faces, never on their sides
                const auto floor=cameraFloors.cast(translation+p,d,{r,r,r});
                if(floor.hit&&(floor.normal.y>Real::fromRatio(1,2)||floor.normal.y<Real::fromRatio(-1,2)))reach=std::min(reach,distance*float(floor.fraction.toDouble()));
                return reach;
            };
            const auto standingHeight=shoulder.profile.height;
            const float stance=std::min(standingHeight,float((eye.y-actor.pos.y).toDouble()));
            shoulderHeight=shoulderHeight<=0?stance:shoulderHeight+(stance-shoulderHeight)*(1.f-std::exp(-float(std::clamp(dt,0.,.25))*12.f));   // crouching glides
            // Hook 37: "above" puts the end of the boom over the head, so the character does not hide what the crosshair points at. The
            // boom rises along its length, from the head to the raised camera: it passes under a doorway, and the closer the camera is
            // pushed the lower it sits.
            const float boomLength=shoulder.profile.distance,lift=shoulderAbove;
            const auto rising=[&](boom::V3 start,boom::V3 direction,float distance,float radius) {
                if(distance!=boomLength)return probe(start,direction,distance,radius);   // sideways, to the shoulder
                const boom::V3 way=direction*distance+boom::V3{0,lift,0};
                const float length=boom::length(way);
                return length>1e-3f?probe(start,way*(1.f/length),length,radius)/length*distance:distance;
            };
            shoulder.profile.height=std::min(standingHeight,shoulderHeight);
            showLocalBody=shoulder.evaluate(visual(world::relativeTo(actor.pos,origin,32)),
                                            look.yaw,look.pitch,float(dt),rising,cam);
            if(showLocalBody)cam.target.y+=lift*shoulder.state.distance/boomLength;
            shoulder.profile.height=standingHeight;
        }
        localThirdPerson=showLocalBody;
        aimValid=false;
        if(showLocalBody) {
            // Crosshair ray: camera position and forward through the collision and the other characters. It starts at the
            // character's depth (hits between the camera and the character, such as the camera's own boom, do not count).
            const auto fixed=[](double n){return fromQ16(int64_t(std::llround(n*kQ16One)));};
            const auto originWorld=Vec3{}-world::relativeTo(Vec3{},origin,32);
            const auto camEye=cam.eye();const auto camFwd=render::normalize(cam.target-camEye);
            const double sx=originWorld.x.toDouble()+camEye.x,sy=originWorld.y.toDouble()+camEye.y,sz=originWorld.z.toDouble()+camEye.z;
            const double dirX=camFwd.x,dirY=camFwd.y,dirZ=camFwd.z;
            const double ex=eye.x.toDouble(),ey=eye.y.toDouble(),ez=eye.z.toDouble();
            const double begin=std::max(0.0,(ex-sx)*dirX+(ey-sy)*dirY+(ez-sz)*dirZ);
            constexpr double kReach=300.0;
            double reach=kReach;
            const Vec3 rayStart{fixed(sx+dirX*begin),fixed(sy+dirY*begin),fixed(sz+dirZ*begin)};
            const auto hit=geometry.cast(rayStart,Vec3{fixed(dirX*(kReach-begin)),fixed(dirY*(kReach-begin)),fixed(dirZ*(kReach-begin))});
            if(hit.hit)reach=begin+(kReach-begin)*hit.fraction.toDouble();
            for(const auto& other:client->snapshot().characters) {
                if(other.slot==actor.slot||other.health<=0)continue;
                const auto bounds=actor::actorBounds(other,config.motor);
                const double lo[3]{bounds.min.x.toDouble()-sx,bounds.min.y.toDouble()-sy,bounds.min.z.toDouble()-sz};
                const double hi[3]{bounds.max.x.toDouble()-sx,bounds.max.y.toDouble()-sy,bounds.max.z.toDouble()-sz};
                const double dir[3]{dirX,dirY,dirZ};
                double tNear=begin,tFar=reach;
                for(int axis=0;axis<3&&tNear<=tFar;++axis) {   // slab test
                    if(std::fabs(dir[axis])<1e-9){if(lo[axis]>0||hi[axis]<0)tNear=tFar+1;continue;}
                    double t0=lo[axis]/dir[axis],t1=hi[axis]/dir[axis];
                    if(t0>t1)std::swap(t0,t1);
                    tNear=std::max(tNear,t0);tFar=std::min(tFar,t1);
                }
                if(tNear<=tFar)reach=tNear;
            }
            aimPoint={fixed(sx+dirX*reach),fixed(sy+dirY*reach),fixed(sz+dirZ*reach)};
            aimValid=true;
        }
        if(traversalLife!=actor.life || actor.health<=0 || actor.vehicle || !config.locomotion)
            localTraversal={};
        traversalLife=actor.life;
        if(config.locomotion && actor.health>0 && !actor.vehicle) {
            using Mode=lib::mechanics::LocomotionMode;
            const auto& predicted=client->predictedLocomotion();
            const auto mode=predicted.life==actor.life?predicted.state.mode:Mode::Ground;
            localTraversal.update(mode==Mode::WallRun?Traversal::Move::WallRun:
                                  mode==Mode::Grapple?Traversal::Move::Grapple:Traversal::Move::Normal,
                                  visual(actor.velocity),float(dt));
            localTraversal.applyCamera(cam);
        }
        // Race: chase camera behind the driven car, interpolated between the last two snapshots.
        const actor::Vehicle* ride=nullptr;const actor::Vehicle* rideBefore=nullptr;
        if(actor.vehicle&&client->snapshot().race.enabled){
            for(const auto& v:received.vehicles)if(v.id==actor.vehicle)ride=&v;
            for(const auto& v:previousSnapshot.vehicles)if(v.id==actor.vehicle)rideBefore=&v;
        }
        if(ride){
            auto at=visual(world::relativeTo(ride->pos,origin,32));float yaw=float(ride->yaw.toDouble());
            if(rideBefore){auto from=visual(world::relativeTo(rideBefore->pos,origin,32));at=from+(at-from)*interpolation;yaw=render::lerpTurns(float(rideBefore->yaw.toDouble()),yaw,interpolation);}
            cam=render::chaseCamera(at,yaw,chase);localEye=cam.eye();
        }
        bool cinematicNow=false;   // hook 14: an extension plays a cutscene this frame
        for(const auto& e:actor::actorClientExtensions())if(e.camera&&extensionActive(e.name)) {
            actor::ClientCameraContext cc;cc.dt=float(dt);cc.tick=client->snapshot().tick;cc.slot=actor.slot;cc.origin=origin;cc.observer=actor.pos;cc.camera=cam;cc.lens=look.settings;
            if(e.camera(cc)){cam=cc.camera;localEye=cam.eye();cinematicNow=cinematicNow||cc.cinematic;}
        }
        cinematicActive=cinematicNow;
        {   // hook 17: the aim view (Aim held) blends in and out over 150 ms with a cubic ease instead of snapping
            constexpr float kAimBlendSeconds=0.15f;
            aimBlend=std::clamp(aimBlend+(aimHeld?1.f:-1.f)*float(dt)/kAimBlendSeconds,0.f,1.f);
            if(cinematicActive)aimBlend=0;
            const float aimFov=(weapon.range>=700_fx||(actor.attachments[actor.weaponIndex]&1))?0.28f:0.65f;
            const float t=aimBlend,eased=t<0.5f?4*t*t*t:1-std::pow(-2*t+2,3.f)/2;
            if(eased>0)cam.fovY+=(aimFov-cam.fovY)*eased;
        }
        audio::ListenerPose listener;auto globalEye=visual(eye);listener.pos[0]=globalEye.x;listener.pos[1]=globalEye.y;listener.pos[2]=globalEye.z;auto forward=render::normalize(cam.target-cam.eye());listener.forward[0]=forward.x;listener.forward[1]=forward.y;listener.forward[2]=forward.z;audio.setListener(listener);
        if(fxOriginReady && fxScene.enabled()) {
            // FPS-specific visual cue ID 1: local weapon fired; opt-in only.
            for(uint32_t i=0;i<fxLocalShots;++i) {
                fx::SpectraFxCue cue{};
                cue.id=1;
                cue.action=fx::SpectraFxCue::Action::Play;
                cue.position=localEye+forward*0.8f;
                cue.direction=forward;
                if(localThirdPerson) {
                    const auto weaponAt=weaponPoseFor(actor,visual(world::relativeTo(actor.pos,origin,32)),
                        sentYaw*6.28318530718f,sentPitch*6.28318530718f);
                    cue.position=weaponAt.muzzle;cue.direction=weaponAt.aim;
                }
                fxScene.enqueueCue(std::move(cue),true,fxScene.cueEpoch());
            }
            presentEntityEffects(float(std::clamp(dt,0.0,0.1)),actor,origin);
        }
        if(streamedScene)streamedScene->update(device,{&actor.pos,1});
        // Prepare GPU particle evolution outside render passes.
        if(fxOriginReady) fxScene.prepareGpu(float(std::clamp(dt,0.0,0.1)),cam);
        if(renderer.lights.toonLampShadows()) {   // casters around the player stay in the frame, also those behind the camera
            const auto here=visual(world::relativeTo(actor.pos,origin,32));
            renderer.setShadowBounds(here+render::float3{-14,-4,-14},here+render::float3{14,8,14});
        }
        genericSceneView.beginScene(renderer,cam,
            device.framebufferWidth(),device.framebufferHeight());
        if(fxOriginReady)
            fxScene.prepareCpu(float(std::clamp(dt,0.0,0.1)),cam,renderer.viewProj(),
                               device.framebufferWidth(),device.framebufferHeight());
        if(streamedScene)streamedScene->draw(renderer,origin,32);
        staticGeometry.draw(renderer);
        if(hasRoads){roads.collectRetired(device);roads.setWorldShift(visual(world::relativeTo(Vec3{},origin,32)));roads.draw(renderer,[](float,float){return 0.f;});}
        chunks.update(actor.pos,2,2,[&](const auto& file,auto& data){return platform::readContentFile(projectRoot+"/"+file,data);});
        for(const auto& [cell,boxes]:chunks.chunks())for(const auto& b:boxes) {
            (void)cell;
            auto base=Vec3{(b.min.x+b.max.x)/2,b.min.y,(b.min.z+b.max.z)/2};
            auto transform=render::mat4::translate(visual(world::relativeTo(base,origin,32)))*render::mat4::scale(visual(b.max-b.min));
            drawSceneMesh(transform,{0.4f,0.46f,0.5f,1});
        }
        Vec3 extent{600_fx,600_fx,600_fx};
        for(const auto& r:rotatedBoxes)if((r.center-actor.pos).xz().lengthSq()<extent.x*extent.x) {
            auto base=r.center-Vec3{{},r.half.y,{}};
            auto transform=render::mat4::translate(visual(world::relativeTo(base,origin,32)))*render::mat4::rotateY(float(r.yaw.toDouble())*6.28318530718f)*render::mat4::scale(visual(r.half*2_fx));
            drawSceneMesh(transform,{0.4f,0.46f,0.5f,1});
        }
        for(auto id:geometry.query({actor.pos-extent,actor.pos+extent})) {
            if(chunks.enabled()&&id!=1&&id<actor::kBuildingColliderBase)continue;   // generated buildings are not in the chunk files
            if(id>=actor::kRotatedColliderBase&&id<actor::kExtensionColliderBase&&mapHasRotatedBoxes)continue;
            if(hiddenColliders.contains(id))continue;   // "hidden": true map colliders (hook 12)
            if(id>=actor::kExtensionColliderBase&&id<actor::kExtensionColliderEnd&&extensionHidesBox(id,geometry.colliders().at(id).bounds))continue;   // hook 12b      // triangles of rotated boxes: drawn above (extension boxes are plain boxes: drawn here)
            const auto& b=geometry.colliders().at(id).bounds;
            // Draw relative to the observer before converting coordinates to floating point.
            auto base=Vec3{(b.min.x+b.max.x)/2,b.min.y,(b.min.z+b.max.z)/2};
            auto transform=render::mat4::translate(visual(world::relativeTo(base,origin,32)))*render::mat4::scale(visual(b.max-b.min));
            drawSceneMesh(transform,id==1?render::float4{0.18f,0.23f,0.22f,1}:render::float4{0.4f,0.46f,0.5f,1});
        }
        // Stage remote character draws in one ordered View stream. Their
        // Poses are authored by characterPresentation above; the generic
        // View must never evaluate those graphs a second time.
        // Maintain prepared-packet LOD state without duplicating ECS clocks.
        genericSceneView.beginPreparedFrame();
        ::aiverse::view::ScenePacketBatch remotePackets;
        remotePackets.reserve(client->snapshot().characters.size());
        for(const auto& remote:client->snapshot().characters)
            if((remote.slot!=actor.slot || (showLocalBody && remote.life==actor.life)) &&
               (remote.health>0 || showRemoteDeathMontage(remote)) && !extensionHidesCharacter(remote.slot,remote.pos)) {
            auto position=visual(world::relativeTo(remote.pos,origin,32));
            for(const auto& old:previousSnapshot.characters)if(old.slot==remote.slot&&old.life==remote.life&&old.health>0) {
                auto before=visual(world::relativeTo(old.pos,origin,32));position=before+(position-before)*interpolation;break;
            }
            if(remote.slot==actor.slot)position=visual(world::relativeTo(actor.pos,origin,32));
            bool animated=false;
            const CharacterLook* body=characterLook(remote.slot);
            if(characterModel || body) {
                const float characterScale=body?body->scale:this->characterScale,characterHeightOffset=body?body->heightOffset:this->characterHeightOffset;
                const render::Model* drawn=body?body->model:characterModel.get();
                const auto found=characterEntities.find(remote.slot);
                if(found!=characterEntities.end()) {
                    render::ModelDraw draw;
                    draw.model=drawn;
                    if(body)draw.outline={0,0,0,0.011f};
                    // Snapshot owns material/node overrides for the entire
                    // ordered submit; characterModel owns the GPU resources.
                    if(!body && characterAppearance) {
                        draw.materials=&characterAppearance->materials;
                        draw.nodeMaterial=&characterAppearance->nodeMaterial;
                        draw.variant=characterAppearance->variant;
                        draw.geometry=characterAppearance->geometry;
                    }
                    draw.persistentId=uint64_t(remote.slot);
                    const float yaw=remote.slot==actor.slot?ownBodyYaw()*6.28318530718f:
                        shownYaw(remote,interpolation)*6.28318530718f;
                    draw.world=render::mat4::translate(position+render::float3{0,characterHeightOffset,0})
                        *render::mat4::rotateY(yaw)
                        *render::mat4::scale({characterScale,characterScale,characterScale});
                    if(config.locomotion) {
                        const auto& traversal=characterPresentation.get<Traversal>(found->second);
                        if(traversal.wall>0 || traversal.pull>0)draw.world=draw.world*traversal.body();
                    }
                    draw.team=remote.team==actor.team?render::float3{.1f,.5f,.9f}:render::float3{.9f,.2f,.1f};
                    const auto submitCharacter=[&](const render::ModelDraw& packetDraw) {
                        ::aiverse::view::Object packet;
                        // The generic published Asset is the source of
                        // material, geometry and Model revision identity.
                        // The native host supplies only the current resolved
                        // pose/bake, world transform and appearance overrides.
                        const bool published=!body && characterAppearance &&
                            characterAppearance->model==characterModel.get() &&
                            characterAppearance->packetWithBindings(
                                packetDraw.world,{},nullptr,packet);
                        if(published) {
                            packet.draw.persistentId=packetDraw.persistentId;
                            packet.draw.team=packetDraw.team;
                            packet.draw.pose=packetDraw.pose;
                            packet.draw.nodeWorld=packetDraw.nodeWorld;
                            packet.draw.baked=packetDraw.baked;
                        } else packet.draw=packetDraw; // old unbound fallback
                        packet.id=remote.slot;
                        packet.generation=remote.life;
                        packet.animationModel=drawn;
                        packet.animationModelGeneration=!body&&characterAppearance
                            ?characterAppearance->modelPublicationGeneration:0;
                        // Animation was evaluated ONCE in the host's
                        // presentation World. A published Asset may contain
                        // a Graph, but prepared packets must not create a
                        // competing View-owned evaluator.
                        packet.graph.reset();
                        remotePackets.add(std::move(packet));
                    };
                    if(characterBakedCrowd) {
                        const auto* sample=characterPresentation.tryGetConst<
                            motionweave::AnimationCrowdSampleComponent>(found->second);
                        if(sample && sample->valid) {
                            draw.baked=&sample->sample;
                            submitCharacter(draw);
                            animated=true;
                        }
                    } else {
                        auto* posed=characterPresentation.tryGet<
                            motionweave::AnimationPoseComponent>(found->second);
                        if(posed && posed->valid) {
                            if(body&&!body->springs.empty()) {   // hook 25
                                auto& springs=characterSprings[remote.slot];springs.resize(body->springs.size());
                                for(size_t s=0;s<springs.size();++s)motionweave::updateSpringBones(body->springs[s],springs[s],draw.world,posed->matrices,float(dt));
                            }
                            if(body)if(const auto* wear=characterWear(remote.slot))dressCharacter(device,remote.slot,*wear,draw,posed->matrices,remotePackets,float(dt));
                            draw.nodeWorld=&posed->matrices;
                            draw.pose=&posed->local;
                            submitCharacter(draw);
                            animated=true;
                        }
                    }
                }
            }
            if(remote.health>0) {
                // Every drawn character holds its weapon (hook 9); remotes also in first person.
                // The local weapon points where the shot goes (the sent aim, converged on the crosshair).
                const float yaw=(remote.slot==actor.slot?sentYaw:shownYaw(remote,interpolation))*6.28318530718f;
                const float pitch=remote.slot==actor.slot?sentPitch*6.28318530718f:float(remote.pitch.toDouble()*6.283185307179586);
                auto& seen=weaponShotSeen[remote.slot];
                float& flashLeft=weaponFlash[remote.slot];
                if(seen.first==remote.life && remote.shots>seen.second)flashLeft=0.09f;
                seen={remote.life,remote.shots};
                flashLeft=std::max(0.f,flashLeft-float(dt));
                if(remote.owned&(1u<<remote.weaponIndex))   // fists only: nothing in the hand
                    drawWeapon(device,remotePackets,remote,weaponPoseFor(remote,position,yaw,pitch),flashLeft);
            }
            if(!animated) {
                auto transform=render::mat4::translate(position)*render::mat4::scale({0.6f,float(actor::stanceHeight(remote,config.motor).toDouble()),0.6f});
                ::aiverse::view::MeshObject fallback;
                fallback.mesh=&cube;
                fallback.world=transform;
                fallback.color=remote.team==actor.team
                    ?render::float4{0.1f,0.5f,0.9f,1}
                    :render::float4{0.9f,0.2f,0.1f,1};
                remotePackets.add(std::move(fallback));
            }
        }
        // Precomputed model/mesh packets are intentionally NOT passed to
        // View::update: the client has already advanced MotionWeave once
        // and copying them into another presentation World would double
        // animate or reset montage/phase state.
        genericSceneView.submitPackets(renderer,remotePackets);
        // Generic ordered View packet stream: the host creates ordinary
        // geometry draws without exposing gameplay meaning to the renderer.
        ::aiverse::view::ScenePacketBatch worldPackets;
        worldPackets.reserve(
            client->snapshot().loot.size()+client->snapshot().vehicles.size()+
            client->snapshot().projectiles.size()+
            client->snapshot().lastStanding.crates.size()+1);
        auto box=[&](Vec3 pos,render::float3 size,render::float4 color){
            ::aiverse::view::MeshObject item;
            item.mesh=&cube;
            item.world=render::mat4::translate(
                visual(world::relativeTo(pos,origin,32)))*
                render::mat4::scale(size);
            item.color=color;
            worldPackets.add(item);
        };
        for(const auto& loot:client->snapshot().loot)box(loot.pos,{0.35f,0.35f,0.35f},{0.9f,0.75f,0.15f,1});
        for(const auto& v:client->snapshot().vehicles)if(v.health>0){
            // Oriented car body; in a race each racer's car has its own colour (own car: gold).
            render::float4 color{0.2f,0.5f,0.25f,1};
            if(client->snapshot().race.enabled){static const render::float4 palette[8]={{0.85f,0.2f,0.2f,1},{0.2f,0.45f,0.9f,1},{0.25f,0.75f,0.35f,1},{0.9f,0.55f,0.15f,1},{0.65f,0.3f,0.85f,1},{0.2f,0.75f,0.8f,1},{0.85f,0.85f,0.85f,1},{0.35f,0.35f,0.4f,1}};
                color=v.driver==client->snapshot().localSlot?render::float4{0.95f,0.78f,0.2f,1}:palette[(v.driver+7)%8];}
            ::aiverse::view::MeshObject item;item.mesh=&cube;
            const render::float3 ground=visual(world::relativeTo(v.pos,origin,32));
            const float yawRad=float(v.yaw.toDouble())*6.28318530718f;
            const render::float3 forward{std::sin(yawRad),0,std::cos(yawRad)};
            // V1 suspension (VehicleBodyPresentation.h): with a local authoritative server the typed vehicle's body
            // pitches, rolls and drops, and each wheel follows its spring (kerbs included via the step telemetry).
            // A remote client's snapshot carries no body state: the body stays level there (docs/fps.md).
            ::aiverse::view::VehicleBodyPose body;const vehicles::VehicleType* bodyType=nullptr;
            if(server){
                const Simulation& sim=server->simulation();const auto& host=server->module();
                const Entity e=host.vehicleEntity(sim,v.id);
                if(const auto* drive=e.valid()?vehicles::driveOf(sim.world(),e):nullptr)
                    if((bodyType=host.vehicleType(drive->type))){
                        const auto* t=host.vehicleTelemetry(e);
                        body=t?::aiverse::view::vehicleBodyPose(bodyType->def,drive->controller,*t) : ::aiverse::view::vehicleBodyPose(bodyType->def,drive->controller);
                    }
            }
            const render::mat4 frame=::aiverse::view::vehicleBodyFrame(body,ground,forward,1);
            // suspended types: a narrower body above the wheels so the wheels show beside it; others keep the plain box
            item.world=body.active?frame*render::mat4::translate(ground)*render::mat4::rotateY(yawRad)*render::mat4::translate({0,0.45f,0})*render::mat4::scale({1.5f,0.95f,4})
                                  :render::mat4::translate(ground)*render::mat4::rotateY(yawRad)*render::mat4::scale({2,1.4f,4});
            item.color=color;worldPackets.add(item);
            if(body.active&&bodyType)for(uint8_t i=0;i<body.wheels;++i){
                // wheel: a dark box at its hub (radius above the ground, rest place + spring lift), oriented with the body
                const auto& wd=bodyType->def.wheeled.wheels[i];const float r=float(wd.radius.toDouble());
                const auto hub=::aiverse::view::vehicleWheelHub(body,i,ground,forward,1,{float(wd.offset.x.toDouble()),r,float(wd.offset.z.toDouble())});
                ::aiverse::view::MeshObject wheel;wheel.mesh=&cube;wheel.color={0.08f,0.08f,0.09f,1};
                const render::mat4 tilt=frame*render::mat4::rotateY(yawRad);
                wheel.world=render::mat4::translate(hub)*render::mat4::translate(-tilt.transformPoint({0,0,0}))*tilt*render::mat4::translate({0,-r,0})*render::mat4::scale({0.3f,2*r,2*r});
                worldPackets.add(wheel);
            }
        }
        for(auto projectile:client->snapshot().projectiles){
            for(const auto& old:previousSnapshot.projectiles)if(old.id==projectile.id&&old.kind==projectile.kind){projectile.pos=old.pos+(projectile.pos-old.pos)*fromQ16(int64_t(interpolation*65536));break;}
            if(projectile.kind==4){auto r=float(config.systems.smokeRadius.toDouble());box(projectile.pos-Vec3{{},config.systems.smokeRadius,{}},{r*2,r*2,r*2},{0.65f,0.68f,0.7f,1});}
            else if(const auto& sprite=rules["actor"]["visual"]["projectileSprite"];!projectile.kind&&sprite.isObject()) {
                // Hook 21: a camera-facing model (a textured quad facing +Z) and a small light instead of the yellow box.
                const auto at=visual(world::relativeTo(projectile.pos,origin,32));
                if(const auto* model=extensionModel(device,sprite.getStr("model"))) {
                    const auto toEye=render::normalize(cam.eye()-at);const float size=float(sprite["size"].toDouble(0.5));
                    ::aiverse::view::Object packet;packet.id=0x45600000ull+projectile.id;packet.generation=1;packet.draw.model=model;
                    packet.draw.world=render::mat4::translate(at)*render::mat4::rotateY(std::atan2(toEye.x,toEye.z))*render::mat4::rotateX(-std::asin(std::clamp(toEye.y,-1.f,1.f)))*render::mat4::scale({size,size,size});
                    worldPackets.add(std::move(packet));
                }
                if(const auto& glow=sprite["light"];glow.isObject()) {
                    render::PointLight lamp;lamp.pos=at;lamp.radius=float(glow["radius"].toDouble(3));lamp.intensity=float(glow["intensity"].toDouble(1));
                    if(glow["color"].isArray())lamp.color={float(glow["color"][size_t(0)].toDouble()),float(glow["color"][size_t(1)].toDouble()),float(glow["color"][size_t(2)].toDouble())};
                    renderer.lights.add(lamp);
                }
            }
            else box(projectile.pos,{0.15f,0.15f,0.15f},projectile.kind?render::float4{0.2f,0.3f,0.15f,1}:render::float4{1,0.8f,0.2f,1});
        }
        if(client->snapshot().match.planted)box(client->snapshot().match.bombPos,{0.4f,0.3f,0.3f},{1,0.2f,0.1f,1});
        extensionGlare=0;   // hook 48
        for(const auto& e:actor::actorClientExtensions())if(e.draw&&extensionActive(e.name)) {
            actor::ClientDrawContext dc;dc.dt=float(dt);dc.tick=client->snapshot().tick;dc.slot=actor.slot;dc.origin=origin;dc.observer=actor.pos;dc.box=box;
            {const auto e=cam.eye();const auto fixed=[](float v){return fromQ16(int64_t(std::llround(double(v)*65536)));};
             dc.eye=Vec3{}-world::relativeTo(Vec3{},origin,32)+Vec3{fixed(e.x),fixed(e.y),fixed(e.z)};}dc.lighting=&renderer.lighting;dc.glare=&extensionGlare;
            uint64_t extensionModelId=0x45580000ull;
            dc.characterAt=[&](uint8_t slot,Vec3& feet,float& yaw){
                for(const auto& c:client->snapshot().characters)if(c.slot==slot&&c.health>0) {
                    const bool own=slot==actor.slot;
                    feet=own?actor.pos:c.pos;yaw=(own?sentYaw:shownYaw(c,interpolation))*6.28318530718f;
                    if(!own)for(const auto& old:previousSnapshot.characters)if(old.slot==slot&&old.life==c.life&&old.health>0)
                        feet=old.pos+(c.pos-old.pos)*fromQ16(int64_t(interpolation*65536));
                    return true;
                }
                return false;
            };
            dc.ownBodyShown=showLocalBody;
            dc.boneAt=[&](uint8_t slot,const char* bone,Vec3& at){
                Vec3 feet;float yaw=0;const auto* body=characterLook(slot);const auto found=characterEntities.find(slot);
                if(!body||found==characterEntities.end()||!dc.characterAt(slot,feet,yaw))return false;
                const auto* posed=characterPresentation.tryGetConst<motionweave::AnimationPoseComponent>(found->second);
                const int node=body->model->findNode(bone);
                if(!posed||!posed->valid||node<0||size_t(node)>=posed->matrices.size())return false;
                if(slot==actor.slot)yaw=ownBodyYaw()*6.28318530718f;   // as the body is drawn
                const auto p=(render::mat4::translate({0,body->heightOffset,0})*render::mat4::rotateY(yaw)*render::mat4::scale({body->scale,body->scale,body->scale})
                    *posed->matrices[size_t(node)]).transformPoint({0,0,0});
                const auto fixed=[](float v){return fromQ16(int64_t(std::lround(double(v)*65536)));};
                at=feet+Vec3{fixed(p.x),fixed(p.y),fixed(p.z)};
                return true;
            };
            dc.placeModel=[&](const actor::ClientModelPlacement& placement){
                const render::Model* model=extensionModel(device,placement.path);
                if(!model)return;
                ::aiverse::view::Object packet;
                packet.id=++extensionModelId;packet.generation=1;
                packet.draw.model=model;
                packet.draw.world=render::mat4::trs(visual(world::relativeTo(placement.position,origin,32)),placement.rotation,placement.scale);
                packet.draw.outline=placement.outline;packet.draw.tint=placement.tint;
                if(!placement.glow)packet.draw.materials=&unlitMaterials(placement.path,*model);
                worldPackets.add(std::move(packet));
            };
            dc.placeLight=[&](const actor::ClientLight& light){
                render::PointLight lamp;
                lamp.pos=visual(world::relativeTo(light.position,origin,32));
                lamp.radius=light.radius;lamp.color=light.color;lamp.intensity=light.intensity;
                if(light.coneDegrees>0)lamp.makeSpot(light.direction,light.coneDegrees);
                lamp.shadowMode=light.shadows?render::ShadowVisibilityMode::Auto:render::ShadowVisibilityMode::Off;
                lamp.panelX=light.panelX;lamp.panelZ=light.panelZ;lamp.floorBeyond=light.floorBeyond;lamp.brightness=light.brightness;
                if(light.room){const auto lo=visual(world::relativeTo(light.room->min,origin,32)),hi=visual(world::relativeTo(light.room->max,origin,32));lamp.room={lo.x,lo.z,hi.x,hi.z};}
                renderer.lights.add(lamp);
            };
            e.draw(dc);
        }
        genericSceneView.submitPackets(renderer,worldPackets);
        worldPackets.clear();
        // Preserve the original intermediate zone wall ordering. Its host
        // primitive adapter can migrate later without moving this pass.
        actor::view::drawZoneWall(renderer,cube,client->snapshot().lastStanding,actor.pos,origin,visual);
        for(const auto& c:client->snapshot().lastStanding.crates)box(c,{1.2f,1.2f,1.2f},{0.95f,0.6f,0.1f,1});
        genericSceneView.submitPackets(renderer,worldPackets);
        gfx::PassDesc pass;pass.clearColor[0]=0.2f;pass.clearColor[1]=0.28f;pass.clearColor[2]=0.36f;
        swayScreenEdge(float(dt),visual(actor.velocity));prisma.setGlare(extensionGlare);
        prisma.collectGpuRetirements();renderer.render(pass,&prisma);
        if(fxOriginReady) fxScene.render(renderer.lighting,renderer.viewProj(),cam,&renderer);
        renderer.resolvePrisma();
        const bool armed=(actor.owned&(1u<<actor.weaponIndex))!=0;   // false: fists (rules.actor.startWeapons, hook 10)
        std::vector<std::string> extensionLines;
        Json extensionValues=Json::object();   // hook 13b: state.ext of the HUD's on_hud_update
        for(const auto& e:actor::actorClientExtensions())if(e.hud&&extensionActive(e.name)) {
            actor::ClientHudContext hc;hc.dt=float(dt);hc.tick=client->snapshot().tick;hc.slot=actor.slot;hc.observer=actor.pos;hc.dead=actor.health<=0;
            hc.line=[&extensionLines](const std::string& line){extensionLines.push_back(line);};
            hc.value=[&extensionValues](const std::string& key,double v){extensionValues.set(key,Json::number(std::isfinite(v)?v:0.0,4));};
            e.hud(hc);
        }
        if(projectHud) {   // hook 13: the data model of the project's ui/hud.rml
            hud.health=std::max(0,int(actor.health));hud.maxHealth=100;hud.healthPercent=std::clamp(hud.health,0,100);
            hud.armed=armed;hud.ammo=actor.ammo;hud.reserve=actor.reserve;hud.reloading=armed&&actor.reloadUntil!=0;hud.dead=actor.health<=0;
            hud.weapon=armed?lang.tr(weapon.nameKey):Rml::String();
            hud.status=!client->ready()?lang.tr("actor.connecting"):!client->connected()?lang.tr("actor.disconnected"):Rml::String();
#ifndef __EMSCRIPTEN__
            if(hud.status.empty())hud.status=lan.status;
#endif
            hud.slots.resize(std::min<size_t>(config.weapons.size(),8));
            for(size_t i=0;i<hud.slots.size();++i) {
                const bool inHand=i==actor.weaponIndex;   // the others keep their rounds in storedAmmo (four slots)
                hud.slots[i]={int(i+1),lang.tr(config.weapons[i].nameKey),weaponLook(i).getStr("icon"),(actor.owned&(1u<<i))!=0,armed&&inHand,
                              inHand?actor.ammo:i<4?actor.storedAmmo[i]:0,inHand?actor.reserve:i<4?actor.storedReserve[i]:0};
            }
            hud.lines.assign(extensionLines.begin(),extensionLines.end());
            hudHandle.DirtyAllVariables();
            // Lua UI logic (sprite animations, eases): the HUD may define on_hud_update(dt, state); state mirrors the data
            // model with `current` = 0-based slot in hand (-1: fists). The document is rmlui.contexts[1].documents[<body id>].
            if(gameUiLua&&!hudLuaFailed){
                lua_getglobal(gameUiLua,"on_hud_update");
                if(lua_isfunction(gameUiLua,-1)){
                    Json state=Json::object(),slots=Json::array();
                    for(const auto& s:hud.slots){Json slot=Json::object();slot.set("key",Json::number(int64_t(s.key)));slot.set("name",Json::string(s.name));slot.set("icon",Json::string(s.icon));slot.set("owned",Json::fromBool(s.owned));slots.push(std::move(slot));}
                    state.set("health",Json::number(int64_t(hud.health)));state.set("maxHealth",Json::number(int64_t(hud.maxHealth)));
                    state.set("armed",Json::fromBool(hud.armed));state.set("dead",Json::fromBool(hud.dead));
                    state.set("current",Json::number(int64_t(hud.armed?int(actor.weaponIndex):-1)));
                    state.set("selected",Json::number(int64_t(actor.weaponIndex)));   // the chosen slot even when it is empty (fists)
                    state.set("slots",std::move(slots));
                    state.set("opening",Json::fromBool(opening));   // hook 45
                    state.set("loading",Json::number(int64_t(renderer.pendingPipelineCompiles()+requestedModels.size())));   // hook 40
                    state.set("ext",std::move(extensionValues));
                    lua_pushnumber(gameUiLua,lua_Number(dt));ui::luaPushJson(gameUiLua,state);
                    if(lua_pcall(gameUiLua,2,0,0)!=LUA_OK){
                        std::fprintf(stderr,"actor client: ui/hud.rml on_hud_update: %s (HUD Lua disabled)\n",lua_tostring(gameUiLua,-1));
                        lua_pop(gameUiLua,1);hudLuaFailed=true;
                    }
                } else lua_pop(gameUiLua,1);
            }
        }
        if(!projectHud||debugHud){   // ImGui status window: the HUD of projects without ui/hud.rml, else a debug view
        ImGui::SetNextWindowPos({16,16});ImGui::SetNextWindowBgAlpha(0.65f);
        ImGui::Begin("##fps",nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoInputs);
        auto text=armed?lang.tr("actor.status",i18n::Args().num("health",actor.health).num("ammo",actor.ammo).num("reserve",actor.reserve).num("tick",client->snapshot().tick))
                       :lang.tr("actor.statusUnarmed",i18n::Args().num("health",actor.health).num("tick",client->snapshot().tick));
        if(!client->snapshot().race.enabled)ImGui::TextUnformatted(text.c_str());   // a race shows its own HUD (engine/ui/RaceHud.h), no weapons
        if((streamedScene&&!streamedScene->status().complete())||(server&&server->module().streamingStatus()&&!server->module().streamingStatus()->complete()))ImGui::TextUnformatted(lang.tr("actor.worldLoading").c_str());
        if(!client->snapshot().race.enabled){
        if(armed) {
            ImGui::TextUnformatted(lang.tr(weapon.nameKey).c_str());
            if(actor.reloadUntil)ImGui::TextUnformatted(lang.tr("actor.reloading").c_str());
            else if(actor.ammo==0)ImGui::TextUnformatted(lang.tr("actor.empty").c_str());
        }
        for(size_t i=0;i<config.weapons.size();++i) {
            auto label=lang.tr("actor.weaponSlot",i18n::Args().num("slot",int(i+1)).str("weapon",lang.tr(config.weapons[i].nameKey)));
            ImGui::TextColored(armed&&i==actor.weaponIndex?ImVec4(1,0.8f,0.3f,1):ImVec4(0.6f,0.65f,0.7f,1),"%s",label.c_str());
        }
        }   // !client->snapshot().race.enabled
        ImGui::PushTextWrapPos(580);ImGui::TextUnformatted(lang.tr(!client->ready()?"actor.connecting":client->snapshot().race.enabled?"race.controls":"actor.controls").c_str());ImGui::PopTextWrapPos();
        if(!client->connected())ImGui::TextUnformatted(lang.tr("actor.disconnected").c_str());
#ifndef __EMSCRIPTEN__
        if(!lan.status.empty())ImGui::TextUnformatted(lan.status.c_str());
#endif
        if(client->snapshot().winner)ImGui::TextUnformatted(lang.tr("actor.finished").c_str());
        if(characterModel && characterAnimationStatsEnabled) {
            ImGui::Text("MotionWeave: %s (%zu visible)",
                characterBakedCrowd?"GPU baked":"CPU graph",
                backendOptions.visibleActors);
            if(!characterBakedCrowd) {
                ImGui::Text("Workers %zu | Safe %zu | Callback %zu | Jobs %zu",
                    lastAnimationStats.workerThreads,lastAnimationStats.parallelEntities,
                    lastAnimationStats.serialEntities,lastAnimationStats.batches);
                ImGui::Text("Pose %.3fms | Callback %.3fms | Est. work %zu",
                    lastAnimationStats.workerPhaseMs,lastAnimationStats.serialPhaseMs,
                    lastAnimationStats.estimatedSafeCost);
            }
        }
        if(config.systems.enabled&&!client->snapshot().race.enabled){
            auto stats=lang.tr("actor.systems.status",i18n::Args().num("armor",actor.armor).num("money",actor.money));ImGui::TextUnformatted(stats.c_str());
            if(actor.downed)ImGui::TextUnformatted(lang.tr("actor.downed").c_str());
            if(actor.health<=0)ImGui::TextUnformatted(lang.tr("actor.dead").c_str());
            if(actor.activeAction!=actor::Action::None){auto remaining=std::max(0,int(actor.actionUntil)-int(client->snapshot().tick));ImGui::TextUnformatted(lang.tr("actor.action",i18n::Args().num("seconds",(remaining+int(config.tickRate)-1)/int(config.tickRate))).c_str());}
            ImGui::PushTextWrapPos(580);ImGui::TextUnformatted(lang.tr("actor.systems.controls").c_str());ImGui::PopTextWrapPos();
            if(held("ShowInventory"))for(auto item:actor.bag){
                std::string name;   // hook 7: project items are named by rules.actor.items (nameKey through the lang table, else the plain name)
                if(const auto it=config.items.find(item.type);actor::isProjectItem(item.type)&&it!=config.items.end())name=!it->second.nameKey.empty()?lang.tr(it->second.nameKey):it->second.name;
                else name=lang.tr("actor.item."+std::to_string(item.type));
                ImGui::TextUnformatted(lang.tr("actor.item",i18n::Args().str("name",name).num("count",item.count)).c_str());
            }
            if(config.mode=="bomb")ImGui::TextUnformatted(lang.tr("actor.round",i18n::Args().num("round",client->snapshot().round).num("a",client->snapshot().match.scoreA).num("b",client->snapshot().match.scoreB).num("bomb",client->snapshot().match.planted?std::max(0,int(client->snapshot().match.bombExplodes)-int(client->snapshot().tick))/int(config.tickRate):0)).c_str());
        }
        for(const auto& line:extensionLines)ImGui::TextUnformatted(line.c_str());
        ImGui::End();
        }   // !projectHud||debugHud
        drawInputSettings();
        auto* draw=ImGui::GetForegroundDrawList();float x=platform::windowWidth()/2,y=platform::windowHeight()/2;
        if(!ride&&!cinematicActive){   // no crosshair and no weapon while racing at the wheel or in a cutscene (hook 14)
        draw->AddLine({x-5,y},{x+5,y},IM_COL32_WHITE,1.5f);draw->AddLine({x,y-5},{x,y+5},IM_COL32_WHITE,1.5f);
        if(hitFlash>0) {
            for(float sign:{-1.f,1.f}){draw->AddLine({x+sign*8,y+8},{x+sign*14,y+14},IM_COL32(255,100,60,255),2);draw->AddLine({x+sign*8,y-8},{x+sign*14,y-14},IM_COL32(255,100,60,255),2);}
        }
        // Procedural placeholder viewmodel: distinct silhouettes, no external art dependency.
        // Shoulder camera: the weapon is a mesh in the character's hand instead (hook 9).
        float w=float(platform::windowWidth()),h=float(platform::windowHeight());
        float gx=w*(aimHeld?0.5f:0.65f),gy=h*(aimHeld?0.65f:0.79f)+float(flash)*110;
        if(actor.velocity.xz().lengthSq()>1_fx)gy+=std::sin(float(viewTime)*10)*3;
        if(actor.reloadUntil)gy+=45+std::sin(float(viewTime)*8)*20;
        float barrel=weapon.pellets>1?35.f:(weapon.range>=700_fx?13.f:22.f);
        // Vehicles aside, a shoulder camera squeezed against a wall hides the body for a moment: no overlay gun then either.
        if(!localThirdPerson&&armed&&(!shoulder.enabled||actor.vehicle)) {
        draw->AddQuadFilled({gx-38,h},{gx+70,h},{gx+35,gy+45},{gx-25,gy+45},IM_COL32(44,51,59,255));
        draw->AddRectFilled({gx-barrel,gy},{gx+barrel,gy+105},IM_COL32(80,91,103,255),4);
        draw->AddRectFilled({gx-5,gy-5},{gx+5,gy+10},IM_COL32(160,175,185,255),2);
        if(flash>0){draw->AddTriangleFilled({gx-35,gy-10},{gx+30,gy-5},{gx,gy-70},IM_COL32(255,210,70,230));draw->AddLine({gx,gy-30},{x,y},IM_COL32(255,225,140,150),1.5f);}
        }   // !localThirdPerson
        if(aimHeld&&(weapon.range>=700_fx||(actor.attachments[actor.weaponIndex]&1))){
            float radius=h*0.38f;draw->AddRectFilled({0,0},{x-radius,h},IM_COL32_BLACK);draw->AddRectFilled({x+radius,0},{w,h},IM_COL32_BLACK);draw->AddRectFilled({x-radius,0},{x+radius,y-radius},IM_COL32_BLACK);draw->AddRectFilled({x-radius,y+radius},{x+radius,h},IM_COL32_BLACK);draw->AddCircle({x,y},radius,IM_COL32_BLACK,64,12);draw->AddLine({x-radius,y},{x+radius,y},IM_COL32_BLACK);draw->AddLine({x,y-radius},{x,y+radius},IM_COL32_BLACK);
        }
        for(const auto& cloud:client->snapshot().projectiles)if(cloud.kind==4&&(actor.pos-cloud.pos).lengthSq()<config.systems.smokeRadius*config.systems.smokeRadius)draw->AddRectFilled({0,0},{w,h},IM_COL32(165,170,175,250));
        if(actor.blindUntil>client->snapshot().tick){auto remain=actor.blindUntil-client->snapshot().tick;auto alpha=int(std::min(1.0,double(remain)/std::max(1u,config.systems.flashTicks))*255);draw->AddRectFilled({0,0},{w,h},IM_COL32(255,255,255,alpha));}
        }   // !ride
        actor::view::drawLastStandingHud(lang,client->snapshot(),actor,config);
        ui::drawRaceHud(lang,client->snapshot().race,client->snapshot().tick,config.tickRate);
        if(projectHud){gameUi.update();gameUi.render();}   // hook 13: under the ImGui crosshair and debug windows
        gui.render();device.endPass();
        frameLog.part("draw");
        device.endFrame();
        frameLog.part("submit");frameLog.waits();
        horizonFrameTiming.finish(streamedScene.get(),frameStarted);
    }
    void shutdown(gfx::Device& device) {
        if(!gpuLifetime || !gpuLifetime->lease().validFor(device))
            throw std::logic_error("FPS shutdown GPU device generation expired");
        horizonFrameTiming.detach(device);
        fxScene.shutdown();
        characterScheduler.reset();
        characterEntities.clear();
        characterLives.clear();
        characterActions.clear();
        characterMontages.clear();
        characterGraph.reset();
        characterAppearance.reset();
        characterAppearanceRegistry.clear();
        if(characterModel) {
            render::releaseModel(device,*characterModel);
            characterModel.reset();
        }

#ifndef __EMSCRIPTEN__
        modelQueue.shutdown();
#endif
        characterLooks.clear();
        for(auto& [path,model]:extensionModels)if(model)render::releaseModel(device,*model);
        extensionModels.clear();modelTextures->shutdown(device);
        if(streamedScene)streamedScene->shutdown(device);
        localTraversal={};traversalLife=0;
        server.reset();client.reset();
#ifndef __EMSCRIPTEN__
        lan.discovery.close();
#endif
        staticGeometry.shutdown(device);
        if(hasRoads)roads.shutdown(device);
        platform::setPointerLock(false);
        audio.shutdown();gameUi.shutdown();if(gameUiLua){lua_close(gameUiLua);gameUiLua=nullptr;}projectHud=false;gui.shutdown();prisma.shutdown();renderer.shutdown();
        device.destroyBuffer(cube.vb);
        device.destroyBuffer(cube.ib);
        // gfx::Device is still alive: all known FPS device allocations have
        // been submitted for release before the old generation is retired.
        gpuLifetime->retire();
        gpuLifetime.reset();
    }
};
void configureProject(App& app,const std::string& project,const actor::Project& data) {
    app.projectRoot=project;
    app.contentReader=platform::makeContentReader(project);
    app.rules=data.rules;
    app.map=data.map;
    app.config=actor::readConfig(app.rules);
    app.hapticsBlock=data.manifest["haptics"];app.postfx=data.manifest["postfx"];app.uiBend=float(data.manifest["ui"]["bend"].toDouble(0));
}
void openLocalAuthority(App& app) {
    app.server=std::make_unique<net::authority::Server>(app.rules,app.map,app.seed,app.contentReader);
    auto pair=net::makeLoopbackPair();
    app.server->attach(1,std::move(pair.first));
    app.client=std::make_unique<net::authority::Client>(app.rules,app.map,std::move(pair.second),app.contentReader);
}
// The one way a client joins a server (--connect and --lan alike).
void connectRemote(App& app,const std::string& connect,const std::string& sessionTokenFile) {
    auto conn=net::connectTo(connect);if(!conn)throw std::runtime_error("invalid server address");
    if(!sessionTokenFile.empty()){std::ifstream tokenFile(sessionTokenFile);std::string token;std::getline(tokenFile,token);if(!tokenFile||!aiverse::lib::session::detail::tokenValid(token))throw std::runtime_error("invalid session token file");conn=std::make_unique<aiverse::lib::session::ClientAdmission>(std::move(conn),std::move(token));}
    app.client=std::make_unique<net::authority::Client>(app.rules,app.map,std::move(conn),app.contentReader);
}
struct ActorViewScope {
    platform::HostedView* previous=platform::hostedView();
    ImGuiContext* context=ImGui::GetCurrentContext();
    explicit ActorViewScope(platform::HostedView& view){platform::setHostedView(&view);}
    ~ActorViewScope(){platform::setHostedView(previous);ImGui::SetCurrentContext(context);}
};
class StudioActorClient final : public client::HostedActorClient {
public:
    StudioActorClient(gfx::Device& device,const std::string& project,const std::string& assets,size_t mapIndex)
        :device_(device) {
        view_.contentRoot=project;
        view_.engineAssets=assets;
        ActorViewScope scope(view_);
        const auto data=actor::readProject([&](const auto& file,auto& text){
            return platform::readContentFile(project+"/"+file,text);
        },mapIndex);
        configureProject(app_,project,data);
        openLocalAuthority(app_);
    }
    ~StudioActorClient() override {
        if(initialized_) {
            ActorViewScope scope(view_);
            device_.waitForResourceIdle();
            app_.shutdown(device_);
        }
    }
    Simulation& simulation() override {return app_.server->simulation();}
    const render::GeometryScene* staticGeometry() const override {
        return initialized_ ? &app_.staticGeometry : nullptr;
    }
    unsigned localPlayerSlot() const override {
        return app_.client && app_.client->ready() ? app_.client->snapshot().localSlot : 0;
    }
    bool paused() const override {return paused_;}
    void pause(bool value) override {
        if(value && !paused_) {
            platform::Event lost{};
            lost.type=platform::EventType::FocusLost;
            event(lost);
        }
        paused_=value;
        stepPending_=false;
        app_.accumulated=0;
    }
    void step() override {if(paused_)stepPending_=true;}
    void frame(int w,int h,float pw,float ph,double dt) override {
        view_.fbWidth=w;view_.fbHeight=h;
        view_.width=pw;view_.height=ph;view_.scale=float(w)/pw;
        ActorViewScope scope(view_);
        if(!initialized_) {app_.init(device_);initialized_=true;}
        const auto before=simulation().tick();
        // No optional local: GCC -Wmaybe-uninitialized flags copying a disengaged std::optional<unsigned>.
        if(paused_) app_.frame(device_,dt,stepPending_?1u:0u);
        else app_.frame(device_,dt);
        if(simulation().tick()!=before) stepPending_=false;
    }
    void event(const platform::Event& event) override {
        if(initialized_) {ActorViewScope scope(view_);app_.event(event);}
    }
private:
    gfx::Device& device_;
    platform::HostedView view_;
    App app_;
    bool initialized_=false,paused_=false,stepPending_=false;
};
}
std::unique_ptr<client::HostedActorClient> client::HostedActorClient::open(gfx::Device& device,
        const std::string& project,const std::string& assets,size_t mapIndex) {
    return std::make_unique<StudioActorClient>(device,project,assets,mapIndex);
}
// Actor projects (game.json "module": "actor") in the one game client (apps/client/main.cpp dispatches here).
int actorClientMain(int argc,char** argv) {
    try {
#ifdef __EMSCRIPTEN__
        // main returns before the first frame in a browser: the app lives as long as the page.
        App& app=*new App;client::HostBoot& boot=*new client::HostBoot;
        const std::string engineRoot;
#else
        App app;client::HostBoot boot;auto engineRoot=platform::resolveEngineDir(AIVERSE_SOURCE_DIR,argv[0]);
#endif
        app.launchDir=std::filesystem::current_path();app.seed=std::random_device{}();
        for(int i=0;i<argc;++i)app.launchArgs.push_back(i==0?std::filesystem::absolute(argv[0]).string():std::string(argv[i]));   // hook 19 restart
        size_t mapIndex=0;bool lanMode=false;
#ifndef __EMSCRIPTEN__
        actor::OnlineArgs online;
#endif
        std::string graphics;   // --gfx vulkan|gl (GraphicsSettings.h; AIVERSE_GFX wins)
        std::string sessionTokenFile,project,connect;
        for(int i=1;i<argc;++i){std::string arg=argv[i];if(arg=="--project"&&i+1<argc)project=argv[++i];else if(arg=="--connect"&&i+1<argc)connect=argv[++i];else if(arg=="--map-index"&&i+1<argc){const std::string index=argv[++i];if(index.empty()||index.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("Invalid map index");mapIndex=std::stoull(index);}else if(arg=="--session-token-file"&&i+1<argc)sessionTokenFile=argv[++i];else if(arg=="--listen")app.listen=true;
#ifndef __EMSCRIPTEN__
            else if(arg=="--lan")lanMode=true;
            else if(online.read(argc,argv,i)){}
            else if(arg=="--lan-wait-ms"&&i+1<argc){const std::string v=argv[++i];if(v.empty()||v.size()>7||v.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("Invalid --lan-wait-ms");app.lan.waitMs=uint32_t(std::stoul(v));}
            else if(arg=="--port"&&i+1<argc){const std::string v=argv[++i];if(v.empty()||v.size()>5||v.find_first_not_of("0123456789")!=std::string::npos||std::stoul(v)<1||std::stoul(v)>65534)throw std::runtime_error("Invalid --port");app.lan.port=uint16_t(std::stoul(v));}
            else if(arg=="--lan-label"&&i+1<argc){app.lan.debugLabel=argv[++i];app.lan.debugLabelSet=true;}   // hidden: test the label rules by hand
#else
            else if(arg=="--lan"||arg=="--lan-wait-ms"||arg=="--lan-label")throw std::runtime_error("--lan is not available in the browser: join by address");
#endif
            else if(arg=="--seed"&&i+1<argc){const std::string v=argv[++i];if(v.empty()||v.size()>18||v.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("Invalid --seed");app.seed=std::stoull(v);}
            else if(arg=="--gfx"&&i+1<argc)graphics=argv[++i];else throw std::runtime_error("usage: AiverseGame --project DIR [--map-index N] [--seed N] [--connect udp://host:27100 | --listen | --lan [--lan-wait-ms N]] [--port N] [--session-token-file FILE] [--gfx vulkan|gl] [--online wss://SERVER|off] [--online-name TEXT] [--online-unlisted] [--online-no-map] (--online hosts)");}
#ifndef __EMSCRIPTEN__
        if(online.asked()&&connect.empty()&&!lanMode)app.listen=true;
#endif
        if(project.empty()) {   // a packaged game: its own content; a bare engine build: the sample
            std::string manifest;
            project=platform::readContentFile("game.json",manifest)?platform::contentRoot():aiverse::platform::templatesDir(engineRoot)+"/fps_training";
        }
        project=std::filesystem::absolute(project).string();
        if(!engineRoot.empty())std::filesystem::current_path(engineRoot);
        if(!sessionTokenFile.empty()&&(app.listen||connect.empty()))throw std::runtime_error("session token requires --connect");
        if(!connect.empty())lanMode=false;   // an explicit address wins over --lan
        if(lanMode&&app.listen)throw std::runtime_error("choose --listen or --lan");
        if(app.listen&&!connect.empty())throw std::runtime_error("choose --listen or --connect");
        auto data=actor::readProject([&](const auto& file,auto& text){return platform::readContentFile(project+"/"+file,text);},mapIndex);
        configureProject(app,project,data);
        if(lanMode) {
#ifndef __EMSCRIPTEN__
            // Nothing is created yet: the first frames browse the LAN, then join a host or become one (App::lanSearchFrame).
            app.lan.searching=true;app.lan.game=data.manifest.getStr("id");if(app.lan.game.empty())app.lan.game="aiverse.actor";
#endif
        } else if(connect.empty()) {
            openLocalAuthority(app);
#ifndef __EMSCRIPTEN__
            if(app.listen&&(!app.udp.open(app.lan.port)||!app.ws.open(uint16_t(app.lan.port+1))))throw std::runtime_error("cannot open listen server");
            if(app.listen)if(auto options=online.options(data,mapIndex))app.online.emplace(std::move(*options));
#endif
        } else connectRemote(app,connect,sessionTokenFile);
        platform::AppConfig cfg;cfg.title="AIVERSE FPS";cfg.width=1280;cfg.height=720;
        // RHI backend: --gfx, else game.json "graphics" (same rules as apps/client/main.cpp).
        cfg.graphics=graphics;platform::applyGraphicsSettings(cfg,data.manifest["graphics"],platform::name());
        // The shared loading screen (game.json "splash"; apps/client/HostBoot.h) shows while the app loads.
        client::useEngineAssets(engineRoot);
        platform::AppCallbacks cb;boot.install(cb,app,data.manifest["splash"],project);
        return platform::run(cfg,cb);
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
