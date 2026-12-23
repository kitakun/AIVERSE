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
    // Hook 27: of the extensions whose predecessors all ran, the first by name goes next.
    std::vector<ActorExtension> ordered;ordered.reserve(out.size());
    const auto waits=[&](const ActorExtension& e){return std::any_of(out.begin(),out.end(),[&](const ActorExtension& o){return std::find(e.after.begin(),e.after.end(),o.name)!=e.after.end();});};
    while(!out.empty()){
        const auto next=std::find_if(out.begin(),out.end(),[&](const ActorExtension& e){return !waits(e);});
        if(next==out.end())throw std::logic_error("actor extension: the 'after' lists form a cycle through "+out.front().name);
        ordered.push_back(std::move(*next));out.erase(next);
    }
    return ordered;
}
Real gravityScaleAt(const std::map<uint32_t,ActorGravityZone>& zones,Vec3 p) {
    for(const auto& [id,z]:zones){const auto& b=z.bounds;
        if(p.x>=b.min.x&&p.x<=b.max.x&&p.y>=b.min.y&&p.y<=b.max.y&&p.z>=b.min.z&&p.z<=b.max.z)return z.scale;}
    return 1_fx;
}
void provideProjectFiles(Simulation& sim,std::function<bool(const std::string&,std::string&)> read) {
    if(read)sim.world().setResource<ActorProjectFiles>(ActorProjectFiles{std::move(read)});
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
uint32_t ActorExtensionContext::declareNavRegion(world::Bounds bounds,Vec3 door) { return host_.declareExtensionRegion(sim,bounds,door,setup_); }
bool ActorExtensionContext::removeNavRegion(uint32_t id) { return !setup_&&host_.removeExtensionRegion(sim,id); }
uint32_t ActorExtensionContext::spawnLoot(Vec3 pos,int32_t itemId,int32_t count) { return host_.spawnExtensionLoot(sim,pos,itemId,count,setup_); }
bool ActorExtensionContext::removeLoot(uint32_t id) { return !setup_&&host_.removeExtensionLoot(sim,id); }
bool ActorExtensionContext::botSees(uint8_t slot,uint8_t other) const { return !setup_&&host_.botSees(sim,slot,other); }
bool ActorExtensionContext::botPathBlocked(uint8_t slot) const { return !setup_&&host_.botPathBlocked(sim,slot); }
bool ActorExtensionContext::readFile(const std::string& path,std::string& out) const { return host_.projectFiles_&&host_.projectFiles_(path,out); }
bool ActorExtensionContext::damage(uint8_t source,uint8_t target,int32_t amount) {
    if(setup_||amount<=0||!target||target>host_.characterCount(sim)||source>host_.characterCount(sim))return false;
    auto victim=host_.character(sim,target);
    if(victim.health<=0)return false;
    host_.damage(sim,source,victim,amount);return true;
}
bool ActorExtensionContext::setGravityZone(uint32_t id,world::Bounds b,Real scale) {
    auto* table=sim.world().resource<ActorExtensionBoxes>();
    if(!table)return false;
    if(scale==1_fx)return table->gravity.erase(id)>0;
    if(scale<Real::fromRatio(1,20)||scale>4_fx||!(b.min.x<b.max.x&&b.min.y<b.max.y&&b.min.z<b.max.z))return false;
    if(table->gravity.size()>=1024&&!table->gravity.contains(id))return false;
    table->gravity[id]={b,scale};return true;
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
uint32_t ActorHost::declareExtensionRegion(Simulation& sim,world::Bounds b,Vec3 door,bool setup) {
    if(setup){   // unchanged: no validation, not World state
        buildingRegions_.push_back({b,door,{},{}});
        return uint32_t(buildingRegions_.size()-firstExtensionRegion_);
    }
    auto* table=sim.world().resource<ActorExtensionBoxes>();
    if(!table||table->regionsDeclared>=4096)return 0;
    const Real limit=config_.worldLimit;
    for(auto c:{b.min.x,b.min.z,b.max.x,b.max.z})if(fxAbs(c)>limit)return 0;
    if(!(b.min.x<b.max.x&&b.min.y<b.max.y&&b.min.z<b.max.z)||fxAbs(b.min.y)>1000_fx||fxAbs(b.max.y)>1000_fx)return 0;
    if((b.max.x-b.min.x)*(b.max.z-b.min.z)*4_fx>60000_fx)return 0;   // navmesh cell budget at 0.5 m cells
    if(setupRegionCount_+size_t(table->regionsDeclared)+1>4096)return 0;
    const uint32_t id=uint32_t(setupRegionCount_)+(++table->regionsDeclared);
    table->regions[id]={b,door};
    return id;
}
bool ActorHost::removeExtensionRegion(Simulation& sim,uint32_t id) {
    auto* table=sim.world().resource<ActorExtensionBoxes>();
    return table&&table->regions.erase(id)>0;
}
// Hook 7. Only project items rules.actor.items declares; a refused call changes nothing.
uint32_t ActorHost::spawnExtensionLoot(Simulation& sim,Vec3 pos,int32_t item,int32_t count,bool setup) {
    if(!isProjectItem(item)||!config_.items.contains(item)||count<1||count>20)return 0;
    for(auto c:{pos.x,pos.y,pos.z})if(fxAbs(c)>config_.worldLimit)return 0;
    Loot l{0,pos,item,count};
    if(setup){
        if(setupLoot_.size()>=kMaxLoot)return 0;
        setupLoot_.push_back(l);return 1;
    }
    if(sim.world().countExisting<Loot>()>=kMaxLoot)return 0;
    l.id=state(sim).nextObject++;spawnLoot(sim,l);return l.id;
}
bool ActorHost::removeExtensionLoot(Simulation& sim,uint32_t id) {
    World& w=sim.world();
    for(const Entity e:lootEntities(sim)){
        if(w.tryGetConst<Loot>(e)->id!=id)continue;
        if(!reportRegionChange(sim,e,world::RegionDirtyKind::Retire))throw std::logic_error("regionOwnership: dirty loot retire rejected");
        w.destroy(e);return true;
    }
    return false;
}
void ActorHost::noteShot(uint8_t source,Vec3 from,Vec3 to,int32_t damage,Real radius) {
    if(shotsWanted_&&pendingShots_.size()<4096)pendingShots_.push_back({source,from,to,damage,radius});
}
Real ActorHost::gravityScale(const Simulation& sim,Vec3 pos) const {
    if(extensions_.empty())return 1_fx;
    const auto* table=sim.world().resourceConst<ActorExtensionBoxes>();
    return table&&!table->gravity.empty()?gravityScaleAt(table->gravity,pos):1_fx;
}
void ActorHost::noteInventory(uint8_t slot,int32_t item,int32_t delta,InventoryReason reason) {
    if(ledgerWanted_&&isProjectItem(item)&&delta&&pendingInventory_.size()<4096)pendingInventory_.push_back({slot,item,delta,reason});
}
void ActorHost::noteBagLost(const CharacterRef& a) {
    if(ledgerWanted_)for(const auto& i:a.bag)noteInventory(a.slot,i.type,-i.count,InventoryReason::Death);
}
// buildingRegions_ = generated buildings, setup regions, then the World's tick-time regions in id order.
bool ActorHost::applyExtensionRegions(const Simulation& sim) {
    const auto* table=sim.world().resourceConst<ActorExtensionBoxes>();
    const size_t base=firstExtensionRegion_+setupRegionCount_;
    std::vector<uint32_t> ids;if(table)for(const auto& [id,r]:table->regions)ids.push_back(id);
    bool same=ids==tickRegionIds_&&buildingRegions_.size()==base+ids.size();
    if(same)for(size_t i=0;i<ids.size();++i){
        const auto& r=table->regions.at(ids[i]);const auto& have=buildingRegions_[base+i];
        if(!sameBounds(r.bounds,have.bounds)||!(r.door==have.door)){same=false;break;}
    }
    if(same)return false;
    buildingRegions_.resize(base);
    for(auto id:ids){const auto& r=table->regions.at(id);buildingRegions_.push_back({r.bounds,r.door,{},{}});}
    tickRegionIds_=std::move(ids);
    return true;
}
// The SpatialWorld (host member, not World state) follows the World resource: after rollback or load a door that was open
// at the snapshot is solid again. Meshes are rebuilt whenever collision changed: a navmesh is bound to the exact collision
// hash it was built from (lib::bots::navPath refuses a stale one), so every mesh is rebuilt, not only the extension regions.
bool applyExtensionBoxes(world::SpatialWorld& collision,const std::map<uint32_t,world::Bounds>& boxes) {
    std::vector<uint32_t> drop;bool ok=true;
    for(const auto& [id,c]:collision.colliders())
        if(id>=kExtensionColliderBase&&id<kExtensionColliderEnd){
            const auto it=boxes.find(id);
            if(it==boxes.end()||!sameBounds(it->second,c.bounds))drop.push_back(id);
        }
    for(auto id:drop)collision.remove(id);
    for(const auto& [id,b]:boxes)if(!collision.colliders().contains(id)&&!collision.add({id,b}))ok=false;
    return ok;
}
void ActorHost::syncExtensionCollision(Simulation& sim) {
    if(extensions_.empty())return;
    if(const auto* table=sim.world().resourceConst<ActorExtensionBoxes>()){
        if(!applyExtensionBoxes(collision_,table->boxes))throw std::logic_error("actor extension: a saved box is invalid");
    }
    const bool regionsChanged=applyExtensionRegions(sim);
    if(regionsChanged||collision_.mutationVersion()!=extensionNavVersion_){
        std::string error;
        if(!rebuildBotNavigation(&error))throw std::runtime_error(error);
        extensionNavVersion_=collision_.mutationVersion();
    }
}
void ActorHost::setupExtensions(Simulation& sim,const Json& rules,const Json& map) {
    extensions_=actorExtensionsFor(rules,map);
    firstExtensionRegion_=buildingRegions_.size();setupRegionCount_=0;tickRegionIds_.clear();
    extensionRules_.reset();extensionMap_.reset();
    setupLoot_.clear();pendingInventory_.clear();ledgerWanted_=false;pendingShots_.clear();shotsWanted_=false;
    for(const auto& e:extensions_){ledgerWanted_|=bool(e.onInventoryChange);shotsWanted_|=bool(e.onShot);}
    if(extensions_.empty())return;
    if(streamManifest_.getBool("async"))throw JsonError("actor extensions: not supported with an async world stream");
    extensionRules_=std::make_shared<const Json>(rules);extensionMap_=std::make_shared<const Json>(map);
    sim.world().setResource<ActorExtensionBoxes>();
    for(auto& e:extensions_)if(e.setup){ActorSetupContext ctx(*this,sim,rules,map,true);e.setup(ctx);}
    setupRegionCount_=buildingRegions_.size()-firstExtensionRegion_;
    sim.addStateRestoredHook([this](Simulation& s){syncExtensionCollision(s);});
}
void ActorHost::tickExtensions(Simulation& sim) {
    // Hook 7: inventory changes of this tick, before the commands and every tick.
    auto changes=std::move(pendingInventory_);pendingInventory_.clear();
    for(const auto& c:changes)for(auto& e:extensions_)if(e.onInventoryChange){ActorTickContext ctx(*this,sim,*extensionRules_,*extensionMap_,false);e.onInventoryChange(ctx,c.slot,c.item,c.delta,c.reason);}
    // Hook 28.
    auto shots=std::move(pendingShots_);pendingShots_.clear();
    for(const auto& s:shots)for(auto& e:extensions_)if(e.onShot){ActorTickContext ctx(*this,sim,*extensionRules_,*extensionMap_,false);e.onShot(ctx,s);}
    // Hook 4: commands consumed from the characters' stored inputs earlier in this tick, before any extension tick.
    auto pending=std::move(pendingCommands_);pendingCommands_.clear();
    for(const auto& p:pending){
        bool accepted=false;
        for(auto& e:extensions_)if(e.onCommand&&(!p.dead||e.deadCommands)&&std::find(e.commands.begin(),e.commands.end(),p.id)!=e.commands.end()){
            accepted=true;ActorTickContext ctx(*this,sim,*extensionRules_,*extensionMap_,false);e.onCommand(ctx,p.slot,p.id,p.arg);
        }
        if(!accepted)++droppedCommands_;
    }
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
        if(table->regionsDeclared){   // tick-time regions only: maps that never declare one hash as before
            hash.u32(table->regionsDeclared);hash.u64(table->regions.size());
            for(const auto& [id,r]:table->regions){
                hash.u32(id);
                for(auto v:{r.bounds.min.x,r.bounds.min.y,r.bounds.min.z,r.bounds.max.x,r.bounds.max.y,r.bounds.max.z,r.door.x,r.door.y,r.door.z})hash.fx(v);
            }
        }
    }
    if(const auto* table=sim.world().resourceConst<ActorExtensionBoxes>();table&&!table->gravity.empty()){
        hash.u64(table->gravity.size());
        for(const auto& [id,z]:table->gravity){hash.u32(id);hash.v3(z.bounds.min);hash.v3(z.bounds.max);hash.fx(z.scale);}
    }
    for(const auto& e:extensions_){hash.str(e.name);if(e.hashState)e.hashState(sim,hash);}
}
// ---------------------------------------------------------------- replication (hook 3)
// Table record: version, next id, boxes (id, min, max), nav regions (min, max, door). The same bytes while nothing changed, so the
// snapshot-delta layer sends it once and again only after a box or region changed.
bool ActorRecordSink::put(uint16_t id,std::string_view bytes) {
    if(bytes.size()>kExtensionRecordMax)return false;
    records[id]=std::string(bytes);return true;
}
ActorOnlineReport ActorHost::onlineReport(const Simulation& sim,bool wantPlan) const {
    ActorOnlineReport report;report.wantPlan=wantPlan;
    for(const auto& e:extensions_)if(e.online)e.online(sim,report);
    return report;
}
std::vector<std::string> ActorHost::extensionNames() const {
    std::vector<std::string> names;for(const auto& e:extensions_)names.push_back(e.name);return names;
}
namespace {
void encodeGravity(Archive& a,const std::map<uint32_t,ActorGravityZone>& zones) {
    a.count(zones.size(),32);
    for(const auto& [id,z]:zones){uint32_t i=id;auto lo=z.bounds.min,hi=z.bounds.max;auto s=z.scale;a(i);io(a,lo);io(a,hi);a(s);}
}
bool decodeGravity(Archive& a,std::map<uint32_t,ActorGravityZone>& zones) {
    const uint32_t n=a.count(0,32);
    if(!a.ok()||n>1024)return false;
    zones.clear();
    for(uint32_t k=0;k<n;++k){uint32_t id=0;ActorGravityZone z;a(id);io(a,z.bounds.min);io(a,z.bounds.max);a(z.scale);if(!a.ok()||!zones.emplace(id,z).second)return false;}
    return true;
}
}
std::string encodeExtensionTableDelta(const ActorExtensionTable& from,const ActorExtensionTable& to) {
    std::string out;Archive a(&out);uint8_t version=kExtensionRecordVersion;a(version);uint32_t next=to.next;a(next);
    std::vector<uint32_t> gone;std::vector<std::pair<uint32_t,world::Bounds>> added;
    for(const auto& [id,b]:from.boxes)if(const auto it=to.boxes.find(id);it==to.boxes.end()||!sameBounds(it->second,b))gone.push_back(id);
    for(const auto& [id,b]:to.boxes)if(const auto it=from.boxes.find(id);it==from.boxes.end()||!sameBounds(it->second,b))added.emplace_back(id,b);
    a.count(gone.size(),4);for(auto id:gone)a(id);
    a.count(added.size(),28);for(auto& [id,b]:added){a(id);io(a,b.min);io(a,b.max);}
    a.count(to.nav.size(),28);for(auto r:to.nav){io(a,r.bounds.min);io(a,r.bounds.max);io(a,r.door);}
    encodeGravity(a,to.gravity);
    return out;
}
bool applyExtensionTableDelta(ActorExtensionTable& table,const std::string& bytes) {
    Archive a(bytes);uint8_t version=0;a(version);
    if(!a.ok()||version!=kExtensionRecordVersion)return false;
    ActorExtensionTable t=table;a(t.next);
    const uint32_t gone=a.count(0,4);if(!a.ok()||gone>t.boxes.size())return false;
    for(uint32_t k=0;k<gone;++k){uint32_t id=0;a(id);if(!a.ok()||!t.boxes.erase(id))return false;}
    const uint32_t added=a.count(0,28);if(!a.ok()||added>100000)return false;
    for(uint32_t k=0;k<added;++k){
        uint32_t id=0;world::Bounds b;a(id);io(a,b.min);io(a,b.max);
        if(!a.ok()||id<kExtensionColliderBase||id>=kExtensionColliderEnd||id>=t.next||!t.boxes.emplace(id,b).second)return false;
    }
    const uint32_t nav=a.count(0,28);if(!a.ok()||nav>4096)return false;
    t.nav.clear();
    for(uint32_t k=0;k<nav;++k){ActorExtensionNav r;io(a,r.bounds.min);io(a,r.bounds.max);io(a,r.door);if(!a.ok())return false;t.nav.push_back(r);}
    if(!decodeGravity(a,t.gravity)||a.remaining())return false;
    table=std::move(t);return true;
}
void ActorHost::extensionNet(const Simulation& sim,uint8_t slot,ActorExtensionNet& out,bool withTable) const {
    out={};
    if(extensions_.empty())return;
    if(withTable){
        Archive a(&out.table);uint8_t version=kExtensionRecordVersion;a(version);
        ActorExtensionBoxes none;const auto* t=sim.world().resourceConst<ActorExtensionBoxes>();if(!t)t=&none;
        uint32_t next=t->next;a(next);
        a.count(t->boxes.size(),28);
        for(const auto& [id,b]:t->boxes){uint32_t i=id;auto lo=b.min,hi=b.max;a(i);io(a,lo);io(a,hi);}
        const size_t first=std::min(firstExtensionRegion_,buildingRegions_.size());
        a.count(buildingRegions_.size()-first,28);
        for(size_t i=first;i<buildingRegions_.size();++i){auto lo=buildingRegions_[i].bounds.min,hi=buildingRegions_[i].bounds.max,door=buildingRegions_[i].door;io(a,lo);io(a,hi);io(a,door);}
        encodeGravity(a,t->gravity);
    }
    for(size_t i=0;i<extensions_.size()&&i<4096;++i){
        if(!extensions_[i].encodeRecords)continue;
        ActorRecordSink sink;sink.slot=slot;extensions_[i].encodeRecords(sim,sink);
        for(const auto& [id,bytes]:sink.records)out.records[uint32_t(i)<<16|id]=std::string(1,char(kExtensionRecordVersion))+bytes;
    }
}
bool decodeExtensionTable(const std::string& bytes,ActorExtensionTable& out) {
    Archive a(bytes);uint8_t version=0;a(version);
    if(!a.ok()||version!=kExtensionRecordVersion)return false;
    ActorExtensionTable t;a(t.next);
    const uint32_t n=a.count(0,28);
    if(!a.ok()||n>100000)return false;
    for(uint32_t k=0;k<n;++k){
        uint32_t id=0;world::Bounds b;a(id);io(a,b.min);io(a,b.max);
        if(!a.ok()||id<kExtensionColliderBase||id>=kExtensionColliderEnd||id>=t.next||!t.boxes.emplace(id,b).second)return false;
    }
    const uint32_t m=a.count(0,28);
    if(!a.ok()||m>4096)return false;
    for(uint32_t k=0;k<m;++k){ActorExtensionNav r;io(a,r.bounds.min);io(a,r.bounds.max);io(a,r.door);if(!a.ok())return false;t.nav.push_back(r);}
    if(!a.ok()||!decodeGravity(a,t.gravity)||a.remaining())return false;
    out=std::move(t);return true;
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
    {   // tick-time nav regions
        std::vector<std::pair<uint32_t,ActorExtensionRegion>> regions;
        if(archive.writing())for(const auto& [id,r]:table.regions)regions.emplace_back(id,r);
        archive(table.regionsDeclared);
        const uint32_t m=archive.count(regions.size(),40);
        if(!archive.ok()||m>4096||table.regionsDeclared>4096)return false;
        if(!archive.writing())regions.resize(m);
        for(auto& [id,r]:regions){archive(id);io(archive,r.bounds.min);io(archive,r.bounds.max);io(archive,r.door);}
        if(!archive.ok())return false;
        if(!archive.writing())for(const auto& [id,r]:regions){
            if(id<=setupRegionCount_||id>setupRegionCount_+table.regionsDeclared||!table.regions.emplace(id,r).second)return false;
        }
    }
    if(archive.writing())encodeGravity(archive,table.gravity);else if(!decodeGravity(archive,table.gravity))return false;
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
