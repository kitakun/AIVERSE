// Actor host extension hooks (engine/actor/ActorExtension.h): setup boxes, tick-time removal, hash, save / rollback, nav.
// The test extension builds a closed 8 m room (4 walls, one doorway on +Z filled by a door box), declares it as a nav region
// and removes the door at map testRoom.openAt. Its state is one World resource, hashed and saved by the extension.
struct TestRoomState { uint32_t doorId=0;bool open=false; };
Vec3 roomAt(double x,double y,double z){return {Real::fromRatio(int64_t(x*100),100),Real::fromRatio(int64_t(y*100),100),Real::fromRatio(int64_t(z*100),100)};}
void testRoomSetup(actor::ActorSetupContext& c) {
    const auto& block=c.map["testRoom"];
    auto at=roomAt;auto box=[&](double x0,double y0,double z0,double x1,double y1,double z1){return c.addBox({at(x0,y0,z0),at(x1,y1,z1)});};
    CHECK(box(-4.2,0,-4.2,4.2,3,-3.8)&&box(-4.2,0,-4.2,-3.8,3,4.2)&&box(3.8,0,-4.2,4.2,3,4.2)&&   // south, west, east
          box(-4.2,0,3.8,-1,3,4.2)&&box(1,0,3.8,4.2,3,4.2));                                       // north, either side of the doorway
    CHECK(c.addBox({at(-4.2,0,-4.2),at(-4.1,0.1,-4.1)})!=0);                                           // ids ascend, are never reused
    TestRoomState state;state.doorId=box(-1,0,3.8,1,3,4.2);CHECK(state.doorId>=actor::kExtensionColliderBase);
    c.sim.world().setResource<TestRoomState>(state);
    CHECK(c.declareNavRegion({at(-8.2,-1,-8.2),at(8.2,5,8.2)},at(0,0.01,5.7)));
    if(block.has("bots"))c.config().bots=block["bots"];
    bool threw=false;try{(void)c.rng();}catch(const std::logic_error&){threw=true;}CHECK(threw);   // setup geometry never from the sim RNG
    CHECK(!c.removeBox(12345));
}
void testRoomTick(actor::ActorTickContext& c) {
    auto* s=c.sim.world().resource<TestRoomState>();
    if(!s->open&&c.tick()>=uint32_t(c.map["testRoom"].getInt("openAt",40))){CHECK(c.removeBox(s->doorId));CHECK(!c.removeBox(s->doorId));s->open=true;(void)c.rng().next();CHECK(!c.declareNavRegion({},{}));}
}
actor::ActorExtension testRoomExtension() {
    actor::ActorExtension e;e.name="test.room";
    e.wants=[](const Json&,const Json& map){return map["testRoom"].isObject();};
    e.access=[]{SystemAccess a;a.writeResource<TestRoomState>();return a;};
    e.setup=testRoomSetup;e.tick=testRoomTick;
    e.hashState=[](const Simulation& sim,Hasher& h){const auto* s=sim.world().resourceConst<TestRoomState>();h.u32(s->doorId);h.u32(s->open);};
    e.save=[](const Simulation& sim,Archive& a){auto s=*sim.world().resourceConst<TestRoomState>();a(s.doorId,s.open);};
    e.load=[](Simulation& sim,Archive& a){TestRoomState s;a(s.doorId,s.open);if(!a.ok())return false;sim.world().setResource<TestRoomState>(s);return true;};
    return e;
}
namespace {
Json roomRules(){return Json::parse(R"({"actor":{"tickRate":30,"mode":"deathmatch","worldLimit":128,"mechanics":{"enabled":true}}})");}
Json roomMap(const std::string& block,const std::string& players,const std::string& spawns,const std::string& loot="[]"){
    return Json::parse(R"({"players":)"+players+R"(,"spawns":)"+spawns+R"(,"loot":)"+loot+R"(,"colliders":[{"id":1,"min":[-128,-2,-128],"max":[128,0,128]}])"+(block.empty()?"":R"(,"testRoom":)"+block)+"}");
}
void drive(Simulation& sim,uint8_t slot,Real yaw,int32_t forward=1000){
    actor::Input in;in.sequence=sim.tick()+1;in.viewTick=sim.tick();in.forward=forward;in.yaw=yaw;
    auto c=actor::command(slot,in);c.tick=sim.tick();sim.inject(c);
}
bool insideRoom(Vec3 p){return fxAbs(p.x)<Real::fromRatio(38,10)&&fxAbs(p.z)<Real::fromRatio(38,10);}
}
void actorExtensions() {
    auto rules=roomRules();
    const std::string twoHumans=R"([{"team":1},{"team":2}])";
    // 1. Nothing registered / registered but not wanted: checksum and save bytes are those of the unextended host.
    auto plain=roomMap("",twoHumans,"[[0,0.01,8],[-30,0.01,-30]]");
    auto before=simulation(rules,plain);for(int i=0;i<20;++i){drive(*before,1,Real::fromRatio(1,2));before->step();}
    const auto beforeChecksum=before->checksum();const auto beforeBytes=before->serialize();
    actor::registerActorExtension(testRoomExtension());
    auto after=simulation(rules,plain);for(int i=0;i<20;++i){drive(*after,1,Real::fromRatio(1,2));after->step();}
    CHECK(after->checksum()==beforeChecksum&&after->serialize()==beforeBytes&&!after->world().resourceConst<actor::ActorExtensionBoxes>());
    CHECK(actor::actorExtensionsFor(rules,plain).empty());
    // 2. Setup boxes block the motor (slot 1 walks -Z into the door from outside), 3. removal at tick N lets it through.
    const std::string block=R"({"openAt":40})";
    auto map=roomMap(block,twoHumans,"[[0,0.01,8],[-30,0.01,-30]]");
    auto sim=simulation(rules,map);auto& host=actor::host(*sim);
    CHECK(host.collision().colliders().size()==1+7);
    const auto* table=sim->world().resourceConst<actor::ActorExtensionBoxes>();CHECK(table&&table->boxes.size()==7&&table->boxes.begin()->first==actor::kExtensionColliderBase);
    const auto doorId=sim->world().resourceConst<TestRoomState>()->doorId;CHECK(host.collision().colliders().contains(doorId));
    Real z39{};
    for(int i=0;i<39;++i){drive(*sim,1,Real::fromRatio(1,2));sim->step();}
    z39=character(*sim,1).pos.z;
    CHECK(z39>Real::fromRatio(45,10)&&z39<Real::fromRatio(65,10));                    // stopped at the door (door face 4.2 + radius), never through
    CHECK(host.collision().colliders().contains(doorId));
    for(int i=0;i<3;++i){drive(*sim,1,Real::fromRatio(1,2));sim->step();}        // ticks 39..41: the door goes at tick 40
    CHECK(!host.collision().colliders().contains(doorId)&&sim->world().resourceConst<TestRoomState>()->open);
    for(int i=0;i<60;++i){drive(*sim,1,Real::fromRatio(1,2));sim->step();}
    CHECK(character(*sim,1).pos.z<Real::fromRatio(2,1));                                // walked into the room and across it
    // 4. The extension state is part of the hash: differs from the unextended map, stable across two runs.
    auto fresh=simulation(rules,map),plainFresh=simulation(rules,plain);
    CHECK(fresh->checksum()!=plainFresh->checksum());
    auto run=[&](uint32_t ticks){auto s=simulation(rules,map);Hasher h;for(uint32_t i=0;i<ticks;++i){drive(*s,1,Real::fromRatio(1,2));s->step();h.u64(s->checksum());}return h.value();};
    CHECK(run(80)==run(80));
    auto doorOpenedTwo=simulation(rules,roomMap(R"({"openAt":41})",twoHumans,"[[0,0.01,8],[-30,0.01,-30]]"));
    CHECK(doorOpenedTwo->checksum()!=fresh->checksum());   // the map text is part of the content hash
    // 5. Save at T (before the mutation), restore, same checksum at T+K with the mutation in between: fresh sim, in place, rollback.
    auto original=simulation(rules,map);
    for(int i=0;i<30;++i){drive(*original,1,Real::fromRatio(1,2));original->step();}
    const auto saved=original->serialize();CHECK(!saved.empty());
    SimSnapshot snap;original->saveState(snap);
    for(int i=0;i<30;++i){drive(*original,1,Real::fromRatio(1,2));original->step();}
    const auto target=original->checksum();const auto doorOpen=!actor::host(*original).collision().colliders().contains(doorId);CHECK(doorOpen);
    auto restored=simulation(rules,map);CHECK(restored->deserialize(saved)&&restored->tick()==30);
    CHECK(actor::host(*restored).collision().colliders().contains(doorId));
    for(int i=0;i<30;++i){drive(*restored,1,Real::fromRatio(1,2));restored->step();}
    CHECK(restored->checksum()==target&&!actor::host(*restored).collision().colliders().contains(doorId));
    CHECK(original->deserialize(saved));                                               // in place, the door had been removed
    CHECK(original->tick()==30&&actor::host(*original).collision().colliders().contains(doorId));
    for(int i=0;i<30;++i){drive(*original,1,Real::fromRatio(1,2));original->step();}
    CHECK(original->checksum()==target);
    original->loadState(snap);                                                          // rollback (snapshot copy of the World)
    CHECK(original->tick()==30&&actor::host(*original).collision().colliders().contains(doorId));
    for(int i=0;i<30;++i){drive(*original,1,Real::fromRatio(1,2));original->step();}
    CHECK(original->checksum()==target&&!actor::host(*original).collision().colliders().contains(doorId));
    // A corrupt extension block is refused.
    auto corrupt=saved;corrupt[corrupt.size()/2]^=0x5a;auto victim=simulation(rules,map);CHECK(!victim->deserialize(corrupt));
    // 6. Library bots: confined by the closed door, out after it opens (navmesh rebuilt at the tick boundary).
    const std::string botBlock=R"({"openAt":90,"bots":{}})";
    auto botMap=roomMap(botBlock,R"([{"team":1},{"team":2,"bot":true}])","[[-40,0.01,-40],[0,0.01,0]]",R"([{"pos":[0,0.01,12],"type":1,"count":1}])");
    auto bots=simulation(rules,botMap);auto& botHost=actor::host(*bots);
    const auto builds=botHost.navigationRebuilds();CHECK(builds>=1);
    for(int i=0;i<89;++i){bots->step();CHECK(insideRoom(character(*bots,2).pos));}   // sealed: never leaves
    {lib::bots::ActorState st;const auto ch=character(*bots,2);CHECK(lib::bots::loadFps(bots->world().tryGet<actor::BotMemory>(ch.entity)->bytes,st));
     CHECK(st.decision==lib::bots::ActorDecision::Blocked);}                       // no path from inside to the door point while it is closed
    CHECK(botHost.navigationRebuilds()==builds);
    bots->step();bots->step();CHECK(botHost.navigationRebuilds()==builds+1);        // the door went: meshes rebuilt once
    bool out=false;uint32_t outTick=0;
    for(int i=0;i<600&&!out;++i){bots->step();if(character(*bots,2).pos.z>Real::fromRatio(45,10)){out=true;outTick=bots->tick();}}
    CHECK(out);std::printf("actor extension bot: left the room at tick %u (door opened at 90)\n",outTick);
    uint32_t lootTick=0;                                                           // and it goes on to the loot outside (the goal that drew it out)
    for(int i=0;i<900&&!lootTick;++i){bots->step();if(lootOf(*bots).empty())lootTick=bots->tick();}
    CHECK(lootTick&&character(*bots,2).pos.z>Real::fromRatio(45,10));std::printf("actor extension bot: picked up the loot outside at tick %u\n",lootTick);
    auto botTwin=simulation(rules,botMap);for(uint32_t i=0;i<bots->tick();++i)botTwin->step();CHECK(botTwin->checksum()==bots->checksum());
    // Save inside the sealed phase, restore, run through the opening: identical.
    auto botA=simulation(rules,botMap);for(int i=0;i<50;++i)botA->step();const auto botBytes=botA->serialize();CHECK(!botBytes.empty());
    for(int i=0;i<150;++i)botA->step();
    auto botB=simulation(rules,botMap);CHECK(botB->deserialize(botBytes));for(int i=0;i<150;++i)botB->step();
    CHECK(botB->checksum()==botA->checksum()&&character(*botB,2).pos==character(*botA,2).pos);
    std::puts("actor extension hooks passed");
}
