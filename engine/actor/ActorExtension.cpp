// Actor host extension hooks: registry, extension context, collision / navigation synchronisation, hash and save.
// See ActorExtension.h. Every ActorHost entry point below is a no-op while extensions_ is empty.
#include "ActorModule.h"
#include <algorithm>
#include <stdexcept>
namespace aiverse::actor {
namespace {
std::vector<ActorExtension>& registry() { static std::vector<ActorExtension> r; return r; }
bool sameBounds(const world::Bounds& a,const world::Bounds& b) { return a.min==b.min&&a.max==b.max; }
}
void registerActorExtension(ActorExtension extension) {
    if(extension.name.empty())throw std::invalid_argument("actor extension: a name is required");
    auto& r=registry();
    for(auto& existing:r)if(existing.name==extension.name){existing=std::move(extension);return;}
    r.push_back(std::move(extension));
}
std::vector<ActorExtension> actorExtensionsFor(const Json& rules,const Json& map) {
    std::vector<ActorExtension> out;
    for(const auto& e:registry())if(!e.wants||e.wants(rules,map))out.push_back(e);
    std::sort(out.begin(),out.end(),[](const auto& a,const auto& b){return a.name<b.name;});
    return out;
}
// ---------------------------------------------------------------- context
uint32_t ActorExtensionContext::tick() const { return sim.tick(); }
Random& ActorExtensionContext::rng() {
    if(setup_)throw std::logic_error("actor extension: the sim RNG is tick-only; derive setup geometry from map data (the client sets up with its own seed)");
    return sim.rng();
}
const world::SpatialWorld& ActorExtensionContext::collision() const { return host_.collision_; }
Config& ActorExtensionContext::config() {
    if(!setup_)throw std::logic_error("actor extension: config is setup-only");
    return host_.config_;
}
uint32_t ActorExtensionContext::addBox(world::Bounds bounds) { return host_.addExtensionBox(sim,bounds); }
bool ActorExtensionContext::removeBox(uint32_t id) { return host_.removeExtensionBox(sim,id); }
bool ActorExtensionContext::declareNavRegion(world::Bounds bounds,Vec3 door) {
    if(!setup_)return false;
    host_.buildingRegions_.push_back({bounds,door,{},{}});
    return true;
}
// ---------------------------------------------------------------- host
uint32_t ActorHost::addExtensionBox(Simulation& sim,world::Bounds b) {
    auto* table=sim.world().resource<ActorExtensionBoxes>();
    if(!table||table->next>=kExtensionColliderEnd)return 0;
    for(auto c:{b.min.x,b.min.z,b.max.x,b.max.z})if(fxAbs(c)>config_.worldLimit)return 0;
    const uint32_t id=table->next;
    if(!collision_.add({id,b}))return 0;
    table->boxes[id]=b;table->next=id+1;
    return id;
}
bool ActorHost::removeExtensionBox(Simulation& sim,uint32_t id) {
    auto* table=sim.world().resource<ActorExtensionBoxes>();
    if(!table||!table->boxes.erase(id))return false;
    collision_.remove(id);
    return true;
}
// The SpatialWorld (host member, not World state) follows the World resource: after rollback or load a door that was open
// at the snapshot is solid again. Meshes are rebuilt whenever collision changed: a navmesh is bound to the exact collision
// hash it was built from (lib::bots::navPath refuses a stale one), so every mesh is rebuilt, not only the extension regions.
void ActorHost::syncExtensionCollision(Simulation& sim) {
    if(extensions_.empty())return;
    if(const auto* table=sim.world().resourceConst<ActorExtensionBoxes>()){
        std::vector<uint32_t> drop;
        for(const auto& [id,c]:collision_.colliders())
            if(id>=kExtensionColliderBase&&id<kExtensionColliderEnd){
                const auto it=table->boxes.find(id);
                if(it==table->boxes.end()||!sameBounds(it->second,c.bounds))drop.push_back(id);
            }
        for(auto id:drop)collision_.remove(id);
        for(const auto& [id,b]:table->boxes)if(!collision_.colliders().contains(id)&&!collision_.add({id,b}))
            throw std::logic_error("actor extension: a saved box is invalid");
    }
    if(collision_.mutationVersion()!=extensionNavVersion_){
        std::string error;
        if(!rebuildBotNavigation(&error))throw std::runtime_error(error);
        extensionNavVersion_=collision_.mutationVersion();
    }
}
void ActorHost::setupExtensions(Simulation& sim,const Json& rules,const Json& map) {
    extensions_=actorExtensionsFor(rules,map);
    firstExtensionRegion_=buildingRegions_.size();
    extensionRules_.reset();extensionMap_.reset();
    if(extensions_.empty())return;
    if(streamManifest_.getBool("async"))throw JsonError("actor extensions: not supported with an async world stream");
    extensionRules_=std::make_shared<const Json>(rules);extensionMap_=std::make_shared<const Json>(map);
    sim.world().setResource<ActorExtensionBoxes>();
    for(auto& e:extensions_)if(e.setup){ActorSetupContext ctx(*this,sim,rules,map,true);e.setup(ctx);}
    sim.addStateRestoredHook([this](Simulation& s){syncExtensionCollision(s);});
}
void ActorHost::tickExtensions(Simulation& sim) {
    for(auto& e:extensions_)if(e.tick){ActorTickContext ctx(*this,sim,*extensionRules_,*extensionMap_,false);e.tick(ctx);}
    syncExtensionCollision(sim);
}
void ActorHost::hashExtensions(const Simulation& sim,Hasher& hash) const {
    if(extensions_.empty())return;
    hash.section("actor.extensions");
    if(const auto* table=sim.world().resourceConst<ActorExtensionBoxes>()){
        hash.u32(table->next);hash.u64(table->boxes.size());
        for(const auto& [id,b]:table->boxes){
            hash.u32(id);
            for(auto v:{b.min.x,b.min.y,b.min.z,b.max.x,b.max.y,b.max.z})hash.fx(v);
        }
    }
    for(const auto& e:extensions_){hash.str(e.name);if(e.hashState)e.hashState(sim,hash);}
}
bool ActorHost::serializeExtensions(Simulation& sim,Archive& archive) {
    if(extensions_.empty())return true;
    ActorExtensionBoxes table;std::vector<std::pair<uint32_t,world::Bounds>> list;
    if(archive.writing()){
        if(const auto* t=sim.world().resourceConst<ActorExtensionBoxes>())table=*t;
        for(const auto& [id,b]:table.boxes)list.emplace_back(id,b);
    }
    archive(table.next);
    const uint32_t n=archive.count(list.size(),28);
    if(!archive.ok()||n>100000)return false;
    if(!archive.writing())list.resize(n);
    for(auto& [id,b]:list){archive(id);io(archive,b.min);io(archive,b.max);}
    if(!archive.ok())return false;
    if(!archive.writing())for(const auto& [id,b]:list){
        if(id<kExtensionColliderBase||id>=kExtensionColliderEnd||id>=table.next||!table.boxes.emplace(id,b).second)return false;
    }
    for(auto& e:extensions_){
        std::string name=e.name;archive(name);
        if(!archive.ok()||name!=e.name){archive.fail();return false;}
        if(archive.writing()){if(e.save)e.save(sim,archive);}
        else if(e.load&&!e.load(sim,archive)){archive.fail();return false;}
    }
    if(!archive.ok())return false;
    if(!archive.writing())sim.world().setResource<ActorExtensionBoxes>(std::move(table));
    return true;
}
}
