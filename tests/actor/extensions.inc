// Actor host extension hooks (engine/actor/ActorExtension.h): setup boxes, tick-time removal, hash, save / rollback, nav.
// The test extension builds a closed 8 m room (4 walls, one doorway on +Z filled by a door box), declares it as a nav region
// and removes the door at map testRoom.openAt. Its state is one World resource, hashed and saved by the extension.
struct TestRoomState { uint32_t doorId=0;bool open=false;uint32_t counter=0;bool pinned=false; };   // counter: +1 every 10 ticks up to 8, replicated as extension record 1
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
    if(c.tick()>0&&c.tick()%10==0&&s->counter<8&&!s->pinned)++s->counter;
    if(!s->open&&c.tick()>=uint32_t(c.map["testRoom"].getInt("openAt",40))){CHECK(c.removeBox(s->doorId));CHECK(!c.removeBox(s->doorId));s->open=true;(void)c.rng().next();CHECK(c.declareNavRegion({},{})==0);}
}
// Hook 4. 1: toggle door (open it), 2: set counter to arg (pins it), 3: counter += arg (pins it; not idempotent, so it shows double delivery).
std::vector<std::array<uint32_t,3>> commandLog;   // slot, id, arg of every delivered command
void testRoomCommand(actor::ActorExtensionContext& c,uint8_t slot,uint16_t id,uint16_t arg) {
    auto* s=c.sim.world().resource<TestRoomState>();
    commandLog.push_back({slot,id,arg});(void)c.rng().next();
    if(id==1&&!s->open){CHECK(c.removeBox(s->doorId));s->open=true;}
    else if(id==2){s->counter=arg;s->pinned=true;}
    else if(id==3){s->counter+=arg;s->pinned=true;}
}
actor::ActorExtension testRoomExtension() {
    actor::ActorExtension e;e.name="test.room";
    e.wants=[](const Json&,const Json& map){return map["testRoom"].isObject();};
    e.access=[]{SystemAccess a;a.writeResource<TestRoomState>();return a;};
    e.setup=testRoomSetup;e.tick=testRoomTick;e.commands={1,2,3};e.onCommand=testRoomCommand;
    e.hashState=[](const Simulation& sim,Hasher& h){const auto* s=sim.world().resourceConst<TestRoomState>();h.u32(s->doorId);h.u32(s->open);h.u32(s->counter);h.u32(s->pinned);};
    e.save=[](const Simulation& sim,Archive& a){auto s=*sim.world().resourceConst<TestRoomState>();a(s.doorId,s.open,s.counter,s.pinned);};
    e.load=[](Simulation& sim,Archive& a){TestRoomState s;a(s.doorId,s.open,s.counter,s.pinned);if(!a.ok())return false;sim.world().setResource<TestRoomState>(s);return true;};
    e.encodeRecords=[](const Simulation& sim,actor::ActorRecordSink& sink){
        const auto* s=sim.world().resourceConst<TestRoomState>();
        std::string counter;Archive a(&counter);uint32_t value=s->counter;a(value);
        sink.put(1,counter);sink.put(2,"constant");
    };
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
// Hook 3 over the authority protocol: collision changes and extension records reach remote clients and late joiners.
void extensionReplication() {
    auto rules=roomRules();
    auto map=roomMap(R"({"openAt":40})",R"([{"team":1},{"team":2}])","[[0,0.01,8],[-30,0.01,-30]]");
    net::authority::Server server(rules,map);auto pair=net::makeLoopbackPair({30,8,42});
    CHECK(server.attach(1,std::move(pair.first)));net::authority::Client client(rules,map,std::move(pair.second));
    const auto doorId=server.simulation().world().resourceConst<TestRoomState>()->doorId;
    CHECK(client.collision().colliders().contains(doorId));
    std::vector<net::authority::Client::ExtensionRecord> got;
    bool gonePrev=false,doorShownGone=false;int measured=0;Real worst{};
    uint64_t now=0;
    auto pump=[&](uint64_t until,bool walk,net::authority::Client* second=nullptr){
        for(;now<until;now+=5){
            const auto before=client.predicted().pos;const auto tickBefore=client.snapshot().tick;
            client.poll(now);server.poll(now);if(second)second->poll(now);
            if(client.snapshot().tick!=tickBefore&&gonePrev){++measured;worst=fxMax(worst,(client.predicted().pos-before).lengthSq());}
            gonePrev=!client.collision().colliders().contains(doorId);doorShownGone|=gonePrev;
            for(auto& r:client.takeExtensionRecords())got.push_back(std::move(r));
            if(now%20==0){
                actor::Input i;i.forward=walk?1000:0;i.yaw=Real::fromRatio(1,2);client.submit(i);
                if(second){actor::Input j;second->submit(j);}
                server.step();
            }
        }
    };
    // 1. The door box is solid on the client until the server removes it (tick 40), then the client's collision loses it too.
    pump(400,true);
    CHECK(client.ready()&&server.simulation().tick()>10);
    CHECK(client.collision().colliders().contains(doorId)==false||server.simulation().tick()<40);
    pump(2500,true);
    CHECK(server.simulation().tick()>100);
    CHECK(!client.collision().colliders().contains(doorId)&&doorShownGone);
    CHECK(client.extensionTable().boxes.size()==6&&!client.extensionTable().boxes.contains(doorId)&&client.extensionTableVersion()>=1);
    // The doorway is open for prediction: the client walked through it and the server's authoritative pose agrees.
    CHECK(client.predicted().pos.z<Real::fromRatio(2,1));
    pump(3200,false);
    CHECK(client.pending()==0||client.predicted().pos.z<Real::fromRatio(2,1));
    const auto authoritative=character(server.simulation(),1).pos;
    CHECK((client.predicted().pos-authoritative).lengthSq()<Real::fromRatio(1,100));
    CHECK(measured>5&&worst<Real::fromRatio(1,400));   // once the client knows the opening, no snapshot moves its predicted pose by more than 5 cm
    std::printf("actor extension replication: door gone on the client, predicted-vs-authoritative worst correction^2 %.6f m over %d snapshots\n",worst.toDouble(),measured);
    // 2. Extension records: counter (id 1) delivered on change only, the constant (id 2) once.
    int64_t last=-1;uint32_t deliveries=0,constants=0;
    for(const auto& r:got){
        CHECK(r.extension=="test.room");
        if(r.id==1){Archive a(r.bytes);uint32_t v=0;a(v);CHECK(a.ok()&&int64_t(v)>last);last=v;++deliveries;}
        else if(r.id==2){CHECK(r.bytes=="constant");++constants;}
        else CHECK(false);
    }
    CHECK(deliveries>=3&&deliveries<=9&&last==8&&constants==1);
    CHECK(server.simulation().world().resourceConst<TestRoomState>()->counter==8);
    // 3. A late joiner (after the door opened and the counter finished) gets the table and every record on join.
    auto pair2=net::makeLoopbackPair({30,8,43});
    CHECK(server.attach(2,std::move(pair2.first)));net::authority::Client late(rules,map,std::move(pair2.second));
    CHECK(late.collision().colliders().contains(doorId));     // its own setup knows the door
    pump(4000,false,&late);
    CHECK(late.ready());
    CHECK(!late.collision().colliders().contains(doorId)&&late.extensionTable().boxes.size()==6&&late.extensionTable().nav.size()==1);
    CHECK(late.extensionTable().nav[0].bounds.max==roomAt(8.2,5,8.2)&&late.extensionTable().nav[0].door==roomAt(0,0.01,5.7));
    auto lateRecords=late.takeExtensionRecords();
    CHECK(lateRecords.size()==2&&lateRecords[0].id==1&&lateRecords[1].id==2);
    {Archive a(lateRecords[0].bytes);uint32_t v=0;a(v);CHECK(a.ok()&&v==8);}
    std::puts("actor extension replication passed");
}
// Hook 4: commands in the input stream (Input.action=Extension, argument=commandId<<16|arg16).
void command(Simulation& sim,uint8_t slot,uint16_t id,uint16_t arg){
    actor::Input in;in.sequence=sim.tick()+1;in.viewTick=sim.tick();in.action=actor::Action::Extension;in.argument=actor::packExtensionCommand(id,arg);
    auto c=actor::command(slot,in);c.tick=sim.tick();sim.inject(c);
}
void idle(Simulation& sim,uint8_t slot){drive(sim,slot,Real::fromRatio(1,2),0);}
void extensionCommands() {
    auto rules=roomRules();
    auto map=roomMap(R"({"openAt":100000})",R"([{"team":1},{"team":2}])","[[0,0.01,8],[-30,0.01,-30]]");
    // Every run steps `ticks`; `send(tick)` may add a command for slot 1 instead of the plain idle input.
    auto run=[&](uint32_t ticks,auto&& send){
        auto s=simulation(rules,map);
        for(uint32_t i=0;i<ticks;++i){if(!send(*s,i))idle(*s,1);s->step();}
        return s;
    };
    auto plain=run(20,[](Simulation&,uint32_t){return false;});
    const auto doorId=plain->world().resourceConst<TestRoomState>()->doorId;
    // Unknown id and a slot without a character change nothing (identical to the run that sent plain inputs).
    commandLog.clear();
    auto unknown=run(20,[](Simulation& s,uint32_t i){if(i==5){command(s,1,999,3);return true;}return false;});
    CHECK(unknown->checksum()==plain->checksum()&&commandLog.empty()&&actor::host(*unknown).droppedExtensionCommands()==1);
    auto ghost=run(20,[](Simulation& s,uint32_t i){if(i==5){command(s,5,1,0);}return false;});
    CHECK(ghost->checksum()==plain->checksum()&&commandLog.empty());
    // Command 1 opens the door at that very tick; the state hash changes.
    auto opened=run(20,[](Simulation& s,uint32_t i){if(i==5){command(s,1,1,0);return true;}return false;});
    CHECK(!actor::host(*opened).collision().colliders().contains(doorId)&&opened->world().resourceConst<TestRoomState>()->open);
    CHECK(opened->checksum()!=plain->checksum()&&commandLog.size()==1&&commandLog[0][0]==1&&commandLog[0][1]==1&&commandLog[0][2]==0);
    {auto s=simulation(rules,map);for(uint32_t i=0;i<5;++i){idle(*s,1);s->step();}
     CHECK(actor::host(*s).collision().colliders().contains(doorId));
     command(*s,1,1,0);s->step();CHECK(!actor::host(*s).collision().colliders().contains(doorId));}   // gone after the tick that applied it
    // Command 2 with arg 7 sets the counter record's source (pinned against the tick's own +1).
    auto set=run(40,[](Simulation& s,uint32_t i){if(i==3){command(s,1,2,7);return true;}return false;});
    CHECK(set->world().resourceConst<TestRoomState>()->counter==7&&actor::host(*set).droppedExtensionCommands()==0);
    // Hook 22: a dead character's command is dropped, unless the extension asks for those too.
    for(bool deadCommands:{false,true}){
        auto e=testRoomExtension();e.deadCommands=deadCommands;actor::registerActorExtension(std::move(e));
        auto s=simulation(rules,map);idle(*s,1);s->step();
        auto* health=s->world().tryGet<actor::CharacterHealth>(actor::host(*s).characterEntity(*s,1));
        CHECK(health!=nullptr);health->health=0;health->respawnAt=1000000;
        command(*s,1,2,9);s->step();
        CHECK((s->world().resourceConst<TestRoomState>()->counter==9)==deadCommands);
    }
    actor::registerActorExtension(testRoomExtension());
    // Exactly once: the same input stream resimulated from a saved state, from a serialized state and after a rollback.
    auto stream=[](Simulation& s,uint32_t at){   // commands 3 at ticks 12 and 15 (counter += 5 each), one door command
        if(at==12||at==15){command(s,1,3,5);return true;}
        if(at==18){command(s,1,1,0);return true;}
        return false;
    };
    auto straight=simulation(rules,map);SimSnapshot snap;std::string saved;
    for(uint32_t i=0;i<40;++i){
        if(i==10){straight->saveState(snap);saved=straight->serialize();}
        if(!stream(*straight,i))idle(*straight,1);straight->step();
    }
    const auto target=straight->checksum();
    CHECK(straight->world().resourceConst<TestRoomState>()->counter==11);   // 1 (the tick-10 increment before the first command) + 2 x 5, not doubled by anything
    CHECK(straight->world().resourceConst<TestRoomState>()->open);
    auto resim=[&](Simulation& s){for(uint32_t i=10;i<40;++i){if(!stream(s,i))idle(s,1);s.step();}};
    commandLog.clear();
    straight->loadState(snap);CHECK(straight->tick()==10&&actor::host(*straight).collision().colliders().contains(doorId));
    resim(*straight);CHECK(straight->checksum()==target&&commandLog.size()==3&&straight->world().resourceConst<TestRoomState>()->counter==11);
    auto restored=simulation(rules,map);CHECK(restored->deserialize(saved)&&restored->tick()==10);
    resim(*restored);CHECK(restored->checksum()==target);
    // Over the authority protocol: a client command reaches the server extension; the door and the counter reach the client.
    auto pair=net::makeLoopbackPair({30,8,44});
    net::authority::Server server(rules,map);CHECK(server.attach(1,std::move(pair.first)));net::authority::Client client(rules,map,std::move(pair.second));
    std::vector<net::authority::Client::ExtensionRecord> got;uint64_t now=0;int sent=0;
    for(;now<3000;now+=5){
        client.poll(now);server.poll(now);
        for(auto& r:client.takeExtensionRecords())got.push_back(std::move(r));
        if(now%20==0){
            actor::Input i;
            if(client.ready()&&server.simulation().tick()>30&&sent==0){i.action=actor::Action::Extension;i.argument=actor::packExtensionCommand(2,7);sent=1;}
            else if(sent==1&&client.ready()){i.action=actor::Action::Extension;i.argument=actor::packExtensionCommand(1,0);sent=2;}
            client.submit(i);server.step();
        }
    }
    CHECK(sent==2&&server.simulation().world().resourceConst<TestRoomState>()->open);
    CHECK(!client.collision().colliders().contains(doorId)&&client.extensionTable().boxes.size()==6);
    int64_t last=-1;for(const auto& r:got)if(r.id==1){Archive a(r.bytes);uint32_t v=0;a(v);CHECK(a.ok());last=v;}
    CHECK(last==7);
    std::puts("actor extension commands passed");
}
// Hook 2b: nav regions declared and removed at tick time. The "ship" extension holds the bot in a small pen (setup boxes), and at
// map testShip.buildAt it removes the pen, builds a 24 m room with a door gap on +Z and declares the room's nav region; at
// removeAt it removes the region again. Mode "mass" instead adds 200 boxes and 20 regions in that one tick.
struct ShipState { uint32_t pen[4]{};uint32_t region=0;bool built=false,removed=false; };
actor::ActorExtension shipExtension() {
    actor::ActorExtension e;e.name="test.ship";
    e.wants=[](const Json&,const Json& map){return map["testShip"].isObject();};
    e.access=[]{SystemAccess a;a.writeResource<ShipState>();return a;};
    e.setup=[](actor::ActorSetupContext& c){
        auto at=roomAt;ShipState s;
        s.pen[0]=c.addBox({at(-11.2,0,-11.2),at(-10.8,3,-8.8)});s.pen[1]=c.addBox({at(-9.2,0,-11.2),at(-8.8,3,-8.8)});
        s.pen[2]=c.addBox({at(-11.2,0,-11.2),at(-8.8,3,-10.8)});s.pen[3]=c.addBox({at(-11.2,0,-9.2),at(-8.8,3,-8.8)});
        for(auto id:s.pen)CHECK(id!=0);
        c.sim.world().setResource<ShipState>(s);
        c.config().bots=c.map["testShip"]["bots"];
        CHECK(c.declareNavRegion({at(-2,-1,-2),at(2,5,2)},at(0,0.01,3))==1);    // a setup region: id 1, not World state
        CHECK(!c.removeNavRegion(1));
    };
    e.tick=[](actor::ActorTickContext& c){
        auto* s=c.sim.world().resource<ShipState>();const auto& block=c.map["testShip"];auto at=roomAt;
        if(!s->built&&c.tick()>=uint32_t(block.getInt("buildAt",100))){
            s->built=true;
            if(block.getBool("mass")){
                const auto before=c.collision().colliders().size();
                for(int i=0;i<200;++i)CHECK(c.addBox({at(-100+(i%20)*4,0,-60+(i/20)*4),at(-99+(i%20)*4,1,-59+(i/20)*4)})!=0);
                CHECK(c.collision().colliders().size()==before+200);
                for(int i=0;i<20;++i)CHECK(c.declareNavRegion({at(-100+i*8,-1,-62),at(-93+i*8,3,-52)},at(-97+i*8,0.01,-50))==uint32_t(2+i));
                CHECK(c.declareNavRegion({},{})==0&&c.declareNavRegion({at(1,1,1),at(0,0,0)},{})==0&&c.declareNavRegion({at(0,0,0),at(500,1,500)},{})==0);   // invalid
                return;
            }
            for(auto id:s->pen)CHECK(c.removeBox(id));
            CHECK(c.addBox({at(-12.2,0,-12.2),at(12.2,3,-11.8)})&&c.addBox({at(-12.2,0,-12.2),at(-11.8,3,12.2)})&&c.addBox({at(11.8,0,-12.2),at(12.2,3,12.2)})&&
                  c.addBox({at(-12.2,0,11.8),at(-1.5,3,12.2)})&&c.addBox({at(1.5,0,11.8),at(12.2,3,12.2)}));
            if(!block.getBool("noRegion")){s->region=c.declareNavRegion({at(-16,-1,-16),at(16,5,16)},at(0,0.01,14.5));CHECK(s->region==2);}
        }
        const auto removeAt=uint32_t(block.getInt("removeAt",0));
        if(removeAt&&s->built&&!s->removed&&c.tick()>=removeAt){s->removed=true;CHECK(c.removeNavRegion(s->region));CHECK(!c.removeNavRegion(s->region));}
    };
    e.hashState=[](const Simulation& sim,Hasher& h){const auto* s=sim.world().resourceConst<ShipState>();h.u32(s->region);h.u32(s->built);h.u32(s->removed);for(auto id:s->pen)h.u32(id);};
    e.save=[](const Simulation& sim,Archive& a){auto s=*sim.world().resourceConst<ShipState>();a(s.pen[0],s.pen[1],s.pen[2],s.pen[3],s.region,s.built,s.removed);};
    e.load=[](Simulation& sim,Archive& a){ShipState s;a(s.pen[0],s.pen[1],s.pen[2],s.pen[3],s.region,s.built,s.removed);if(!a.ok())return false;sim.world().setResource<ShipState>(s);return true;};
    return e;
}
void extensionTickNav() {
    actor::registerActorExtension(shipExtension());
    auto rules=roomRules();
    auto withBlock=[&](const std::string& block){
        return Json::parse(R"({"players":[{"team":1},{"team":2,"bot":true}],"spawns":[[-40,0.01,-40],[-10,0.01,-10]],"loot":[{"pos":[-20,0.01,30],"type":1,"count":1}],"colliders":[{"id":1,"min":[-128,-2,-128],"max":[128,0,128]}],"testShip":)"+block+"}");
    };
    const std::string base=R"("bots":{},"buildAt":100)";
    auto inRoom=[](Vec3 p){return fxAbs(p.x)<Real::fromRatio(118,10)&&fxAbs(p.z)<Real::fromRatio(118,10);};
    auto navCount=[](Simulation& s){actor::ActorExtensionNet net;actor::host(s).extensionNet(s,1,net);actor::ActorExtensionTable t;CHECK(actor::decodeExtensionTable(net.table,t));return t.nav.size();};
    auto runTo=[&](Simulation& s,uint32_t tick){while(s.tick()<tick)s.step();};
    auto mapA=withBlock("{"+base+"}"),mapNoRegion=withBlock("{"+base+R"(,"noRegion":true})"),mapRemoved=withBlock("{"+base+R"(,"removeAt":150})");
    // The bot is penned until tick 100; with the region declared at tick 100 it finds the door and goes out.
    auto a=simulation(rules,mapA);auto& host=actor::host(*a);
    CHECK(navCount(*a)==1);                                             // the setup region only
    runTo(*a,95);CHECK(inRoom(character(*a,2).pos)&&navCount(*a)==1);
    const auto checksum99=a->checksum();runTo(*a,99);
    const auto rebuilds=host.navigationRebuilds();
    a->step();a->step();CHECK(a->world().resourceConst<actor::ActorExtensionBoxes>()->regions.size()==1&&navCount(*a)==2&&host.navigationRebuilds()==rebuilds+1);
    (void)checksum99;
    bool out=false;uint32_t outTick=0;
    for(int i=0;i<900&&!out;++i){a->step();if(character(*a,2).pos.z>Real::fromRatio(125,10)){out=true;outTick=a->tick();}}
    CHECK(out);std::printf("actor extension tick nav: bot left the ship room at tick %u (region declared at 100)\n",outTick);
    // Without the region the bot stays in the room (straight steering into the wall).
    auto none=simulation(rules,mapNoRegion);runTo(*none,100+uint32_t(outTick)-100+200);
    CHECK(inRoom(character(*none,2).pos)&&navCount(*none)==1);
    // The state hash differs at tick 100 between declaring and not declaring.
    auto a101=simulation(rules,mapA),n101=simulation(rules,mapNoRegion);runTo(*a101,101);runTo(*n101,101);CHECK(a101->checksum()!=n101->checksum());
    // Save at 90, load, run to 200: the same hash as the straight run; also a save with the region in it, and a rollback.
    auto straight=simulation(rules,mapA);SimSnapshot snap;std::string saved90,saved120;
    for(uint32_t i=0;i<200;++i){if(i==90){straight->saveState(snap);saved90=straight->serialize();}if(i==120)saved120=straight->serialize();straight->step();}
    const auto target=straight->checksum();
    auto r90=simulation(rules,mapA);CHECK(r90->deserialize(saved90)&&r90->tick()==90&&navCount(*r90)==1);runTo(*r90,200);CHECK(r90->checksum()==target&&navCount(*r90)==2);
    auto r120=simulation(rules,mapA);CHECK(r120->deserialize(saved120)&&navCount(*r120)==2);runTo(*r120,200);CHECK(r120->checksum()==target&&character(*r120,2).pos==character(*straight,2).pos);
    straight->loadState(snap);CHECK(straight->tick()==90&&navCount(*straight)==1);runTo(*straight,200);CHECK(straight->checksum()==target&&navCount(*straight)==2);
    auto corrupt=saved120;corrupt[corrupt.size()/2]^=0x5a;auto victim=simulation(rules,mapA);CHECK(!victim->deserialize(corrupt));
    // Removal at 150: the bot is still in the room then and, as with no region, never leaves; the hash differs from the run without removal.
    auto rem=simulation(rules,mapRemoved);runTo(*rem,149);CHECK(inRoom(character(*rem,2).pos)&&navCount(*rem)==2);
    runTo(*rem,152);CHECK(navCount(*rem)==1&&rem->world().resourceConst<actor::ActorExtensionBoxes>()->regions.empty());
    runTo(*rem,100+outTick-100+200);CHECK(inRoom(character(*rem,2).pos));
    auto keep=simulation(rules,mapA);runTo(*keep,200);auto rem200=simulation(rules,mapRemoved);runTo(*rem200,200);CHECK(keep->checksum()!=rem200->checksum());
    auto remSaved=simulation(rules,mapRemoved);for(int i=0;i<160;++i)remSaved->step();const auto bytes=remSaved->serialize();auto remLoaded=simulation(rules,mapRemoved);
    CHECK(remLoaded->deserialize(bytes)&&navCount(*remLoaded)==1);runTo(*remSaved,260);runTo(*remLoaded,260);CHECK(remLoaded->checksum()==remSaved->checksum());
    // 200 boxes and 20 regions in one tick: one navmesh rebuild.
    auto mass=simulation(rules,withBlock(R"({"bots":{},"buildAt":50,"mass":true})"));auto& massHost=actor::host(*mass);
    runTo(*mass,50);const auto before=massHost.navigationRebuilds();mass->step();
    CHECK(mass->world().resourceConst<actor::ActorExtensionBoxes>()->boxes.size()==4+200&&mass->world().resourceConst<actor::ActorExtensionBoxes>()->regions.size()==20);
    CHECK(massHost.navigationRebuilds()==before+1&&navCount(*mass)==21);
    runTo(*mass,60);CHECK(massHost.navigationRebuilds()==before+1);        // nothing changed afterwards: no rebuild
    std::printf("actor extension tick nav: 200 boxes + 20 regions -> %llu navmesh rebuild(s)\n",(unsigned long long)(massHost.navigationRebuilds()-before));
    std::puts("actor extension tick nav passed");
}
// Hook 7: project items 300..399 (rules.actor.items), loot spawned by an extension, the inventory ledger.
struct ItemLogEntry{uint32_t tick,slot;int32_t item,delta;uint8_t reason;bool operator==(const ItemLogEntry&)const=default;};
std::vector<ItemLogEntry> itemLog;std::vector<uint32_t> itemSpawns;   // ledger deliveries; ids / refusals of the tick-time spawns
actor::ActorExtension itemsExtension() {
    actor::ActorExtension e;e.name="test.items";
    e.wants=[](const Json&,const Json& map){return map["testItems"].isObject();};
    e.setup=[](actor::ActorSetupContext& c){
        CHECK(c.spawnLoot(roomAt(0,0.01,20),301,2)==1);                 // setup: queued, spawned after the map's own loot
        CHECK(c.spawnLoot(roomAt(0,0.01,20),399,1)==0&&c.spawnLoot(roomAt(0,0.01,20),5,1)==0&&c.spawnLoot(roomAt(0,0.01,20),301,0)==0);
        CHECK(!c.removeLoot(1));                                         // tick only
    };
    e.tick=[](actor::ActorTickContext& c){
        if(c.tick()==10){
            const auto a=c.spawnLoot(roomAt(1,0.01,8),301,3),b=c.spawnLoot(roomAt(-1,0.01,8),302,1);
            itemSpawns={a,b,c.spawnLoot(roomAt(1,0.01,8),399,1),c.spawnLoot(roomAt(1,0.01,8),301,21),c.spawnLoot(roomAt(1,0.01,8),100,1),c.spawnLoot(roomAt(1e6,0,0),301,1)};
        }
        if(c.tick()==60){const auto id=c.spawnLoot(roomAt(5,0.01,8),302,1);CHECK(id&&c.removeLoot(id)&&!c.removeLoot(id));}   // spawn then remove at tick time
    };
    e.onInventoryChange=[](actor::ActorExtensionContext& c,uint8_t slot,int32_t item,int32_t delta,actor::InventoryReason reason){
        itemLog.push_back({c.tick(),slot,item,delta,uint8_t(reason)});
    };
    return e;
}
void act(Simulation& sim,uint8_t slot,actor::Action action,uint32_t argument=0){
    actor::Input in;in.sequence=sim.tick()+1;in.viewTick=sim.tick();in.action=action;in.argument=argument;in.yaw=Real::fromRatio(1,2);
    auto c=actor::command(slot,in);c.tick=sim.tick();sim.inject(c);
}
// The same inputs every run: Interact at 12 and 14 (both pickups), Buy / Attach / Heal aimed at 301 at 20..24, Drop 301 at 30.
void itemInputs(Simulation& sim,bool noise=true){
    const auto t=sim.tick();
    if(t==12||t==14)act(sim,1,actor::Action::Interact);
    else if(noise&&t==20)act(sim,1,actor::Action::Buy,301);
    else if(noise&&t==21)act(sim,1,actor::Action::Attach,301);
    else if(noise&&t==22)act(sim,1,actor::Action::Heal,301);
    else if(t==30)act(sim,1,actor::Action::Drop,301);
    else idle(sim,1);
}
void extensionProjectItems() {
    actor::registerActorExtension(itemsExtension());
    auto rules=roomRules();
    rules.set("actor",Json::parse(R"({"tickRate":30,"mode":"deathmatch","worldLimit":128,"mechanics":{"enabled":true},
        "items":[{"id":301,"name":"junk","maxStack":5},{"id":302,"name":"fuel","maxStack":1,"weight":3}]})"));
    auto map=roomMap("",R"([{"team":1},{"team":2}])","[[0,0.01,8],[-30,0.01,-30]]");
    map.set("testItems",Json::parse("{}"));
    const auto bagOf=[](Simulation& s,int32_t type){int32_t n=0;for(auto i:character(s,1).bag)if(i.type==type)n+=i.count;return n;};
    const auto lootCount=[](Simulation& s,int32_t type){int32_t n=0;for(auto l:lootOf(s))if(l.type==type)n+=l.count;return n;};
    itemLog.clear();itemSpawns.clear();
    auto sim=simulation(rules,map);
    CHECK(lootCount(*sim,301)==2&&lootOf(*sim).size()==1);                // the setup-time loot
    for(int i=0;i<9;++i){itemInputs(*sim);sim->step();}
    CHECK(lootOf(*sim).size()==1);
    for(int i=0;i<2;++i){itemInputs(*sim);sim->step();}                // tick 10 spawns during the 11th step
    CHECK(itemSpawns.size()==6&&itemSpawns[0]&&itemSpawns[1]&&itemSpawns[1]>itemSpawns[0]&&!itemSpawns[2]&&!itemSpawns[3]&&!itemSpawns[4]&&!itemSpawns[5]);
    CHECK(lootCount(*sim,301)==5&&lootCount(*sim,302)==1);
    while(sim->tick()<18){itemInputs(*sim);sim->step();}
    CHECK(bagOf(*sim,301)==3&&bagOf(*sim,302)==1&&lootCount(*sim,301)==2&&lootCount(*sim,302)==0);   // picked up: 301 x3 stacked, 302 x1
    CHECK(itemLog.size()==2&&itemLog[0].slot==1&&itemLog[0].item==301&&itemLog[0].delta==3&&itemLog[0].reason==uint8_t(actor::InventoryReason::Pickup)&&
          itemLog[1].item==302&&itemLog[1].delta==1&&itemLog[1].reason==uint8_t(actor::InventoryReason::Pickup)&&itemLog[0].tick<=itemLog[1].tick);
    // Buy / Attach / Heal aimed at a project item change nothing (compared with a run that never sends them).
    {   const auto keepLog=itemLog;auto quiet=simulation(rules,map);auto noisy=simulation(rules,map);
        const auto actorHash=[](Simulation& x){Hasher h;actor::host(x).hashState(x,h);return h.value();};
        while(quiet->tick()<40){itemInputs(*quiet,false);quiet->step();itemInputs(*noisy,true);noisy->step();}
        // The checksum covers the command stream and the hit-rewind history keeps the last inputs for 12 ticks, so compare the
        // actor state once those have aged out.
        CHECK(actorHash(*quiet)==actorHash(*noisy)&&bagOf(*noisy,301)==0&&bagOf(*noisy,302)==1&&lootCount(*noisy,301)==5);
        itemLog=keepLog;   // the ledger is global to the test: the twin runs wrote into it too
    }
    while(sim->tick()<40){itemInputs(*sim);sim->step();}
    CHECK(bagOf(*sim,301)==0&&bagOf(*sim,302)==1&&lootCount(*sim,301)==5);                       // dropped: the stack of 3 is back as loot
    CHECK(itemLog.size()==3&&itemLog[2].item==301&&itemLog[2].delta==-3&&itemLog[2].reason==uint8_t(actor::InventoryReason::Drop));
    // Bad rules are refused at load: out-of-range id, duplicate id, items without mechanics, a map loot entry nobody declared.
    auto refused=[&](const char* actorJson,Json m){bool threw=false;auto r=roomRules();r.set("actor",Json::parse(actorJson));try{(void)simulation(r,m);}catch(const JsonError&){threw=true;}return threw;};
    const std::string mech=R"("tickRate":30,"mode":"deathmatch","worldLimit":128,"mechanics":{"enabled":true})";
    CHECK(refused(("{"+mech+R"(,"items":[{"id":250,"name":"x"}]})").c_str(),map)&&refused(("{"+mech+R"(,"items":[{"id":400,"name":"x"}]})").c_str(),map));
    CHECK(refused(("{"+mech+R"(,"items":[{"id":301,"name":"a"},{"id":301,"name":"b"}]})").c_str(),map));
    CHECK(refused(("{"+mech+R"(,"items":[{"id":301,"name":"a","maxStack":21}]})").c_str(),map)&&refused(("{"+mech+R"(,"items":[{"id":301}]})").c_str(),map));
    CHECK(refused(R"({"tickRate":30,"mode":"deathmatch","worldLimit":128,"items":[{"id":301,"name":"a"}]})",map));
    auto badLoot=roomMap("",R"([{"team":1},{"team":2}])","[[0,0.01,8],[-30,0.01,-30]]",R"([{"pos":[3,0.01,8],"type":399,"count":1}])");
    CHECK(refused(("{"+mech+R"(,"items":[{"id":301,"name":"a"}]})").c_str(),badLoot));
    auto goodLoot=roomMap("",R"([{"team":1},{"team":2}])","[[0,0.01,8],[-30,0.01,-30]]",R"([{"pos":[3,0.01,8],"type":301,"count":2}])");
    {auto s=simulation(rules,goodLoot);CHECK(lootCount(*s,301)==2);}                              // map data may place project items too
    // Save at tick 5 -> load -> run to 100 equals the straight run; so does a rollback.
    auto straight=simulation(rules,map);Hasher straightHash;
    SimSnapshot snap;auto saved=std::string();
    itemLog.clear();
    for(int i=0;i<100;++i){if(i==5){saved=straight->serialize();straight->saveState(snap);}itemInputs(*straight);straight->step();straightHash.u64(straight->checksum());}
    const auto straightLog=itemLog;CHECK(!saved.empty()&&straightLog.size()==3);
    auto loaded=simulation(rules,map);CHECK(loaded->deserialize(saved)&&loaded->tick()==5);
    itemLog.clear();Hasher loadedHash;
    for(int i=5;i<100;++i){itemInputs(*loaded);loaded->step();}
    CHECK(loaded->checksum()==straight->checksum()&&itemLog==straightLog);
    straight->loadState(snap);CHECK(straight->tick()==5);
    for(int i=5;i<100;++i){itemInputs(*straight);straight->step();}
    CHECK(straight->checksum()==loaded->checksum());
    CHECK(bagOf(*loaded,302)==1&&lootCount(*loaded,301)==5);
    // Death (deathmatch respawn) replaces the bag: the ledger says so.
    {auto d=simulation(rules,map);itemLog.clear();
     while(d->tick()<18){itemInputs(*d);d->step();}
     CHECK(bagOf(*d,302)==1);itemLog.clear();
     {auto c=character(*d,1);c.health=0;}
     for(int i=0;i<200&&bagOf(*d,302)==1;++i){idle(*d,1);d->step();}
     CHECK(bagOf(*d,302)==0&&bagOf(*d,301)==0);
     int32_t lost=0;for(const auto& l:itemLog)if(l.reason==uint8_t(actor::InventoryReason::Death)&&l.slot==1)lost+=l.delta;CHECK(lost==-4);}
    std::puts("actor extension project items passed");
}
// Hook 5: bot goals. Map block testGoal.mode: 0 never returns a goal, 7 returns true with active=false (both: the stock bot), 1 patrol over three
// waypoints (the extension's tick advances at 1.5 m), 2 engage slot 1 and fire, 3 look at slot 1 and never fire, 4 hold (and a wall at wallAt),
// 5 go to a point outside the sealed test room and send command 2 / arg 7 at tick 20, 6 walk to the loot and press Interact.
// The behaviour state is one World resource (waypoint index), changed in `tick`; botGoal only reads it.
struct GoalState { uint32_t wp=0;bool sees=false,blocked=false,wallBuilt=false,drives=false; };
Vec3 goalWaypoint(uint32_t i){static const Vec3 w[3]={roomAt(-5,0.01,-20),roomAt(-5,0.01,-5),roomAt(-20,0.01,-5)};return w[i%3];}
actor::ActorExtension goalExtension() {
    actor::ActorExtension e;e.name="test.goal";
    e.wants=[](const Json&,const Json& map){return map["testGoal"].isObject();};
    e.access=[]{SystemAccess a;a.writeResource<GoalState>();return a;};
    e.setup=[](actor::ActorSetupContext& c){
        c.sim.world().setResource<GoalState>();
        if(!c.map["testRoom"].isObject())c.config().bots=Json::parse("{}");
        CHECK(!c.botSees(2,1)&&!c.botPathBlocked(2));                                   // queries are tick-time
    };
    e.botGoal=[](actor::ActorExtensionContext& c,uint8_t slot,actor::BotGoal& out){
        const auto mode=c.map["testGoal"].getInt("mode");const auto* s=std::as_const(c.sim).world().resourceConst<GoalState>();
        if(slot==1&&mode==8){out.active=true;out.direct=true;out.moveTo=roomAt(0,0.01,12);return true;}   // hook 20
        if(slot!=2||mode==0)return false;
        const Simulation& rs=c.sim;const auto player=actor::host(c.sim).character(rs,1).pos;
        out.active=mode!=7;
        if(mode==1)out.moveTo=goalWaypoint(s->wp);
        else if(mode==2){out.targetSlot=1;out.fire=true;}
        else if(mode==3){out.targetSlot=1;out.lookAt=player+Vec3{{},1_fx,{}};}
        else if(mode==5){out.moveTo=roomAt(0,0.01,12);if(c.tick()==20){out.command=2;out.commandArg=7;}}
        else if(mode==6){for(const auto& l:actor::host(c.sim).loot(rs)){out.moveTo=l.pos;break;}out.interact=true;}
        (void)c.rng();
        return true;
    };
    e.drivesSlot=[](const Simulation& sim,uint8_t slot){return slot==1&&sim.world().resourceConst<GoalState>()->drives;};
    e.tick=[](actor::ActorTickContext& c){
        auto* s=c.sim.world().resource<GoalState>();s->drives=c.map["testGoal"].getInt("mode")==8;const auto mode=c.map["testGoal"].getInt("mode");
        const Simulation& rs=c.sim;const auto bot=actor::host(c.sim).character(rs,2).pos;
        if(mode==1&&(bot-goalWaypoint(s->wp)).xz().length()<=Real::fromRatio(3,2))s->wp=(s->wp+1)%3;
        s->sees=c.botSees(2,1);s->blocked=c.botPathBlocked(2);
        CHECK(!c.botSees(2,2)&&!c.botSees(0,1)&&!c.botSees(2,9)&&!c.botPathBlocked(0));
        if(mode==4&&!s->wallBuilt&&c.tick()>=uint32_t(c.map["testGoal"].getInt("wallAt",1000000))){CHECK(c.addBox({roomAt(-1,0,-6),roomAt(1,3,6)}));s->wallBuilt=true;}
    };
    e.hashState=[](const Simulation& sim,Hasher& h){const auto* s=sim.world().resourceConst<GoalState>();h.u32(s->wp);h.u32(s->sees);h.u32(s->blocked);h.u32(s->wallBuilt);};
    e.save=[](const Simulation& sim,Archive& a){auto s=*sim.world().resourceConst<GoalState>();a(s.wp,s.sees,s.blocked,s.wallBuilt);};
    e.load=[](Simulation& sim,Archive& a){GoalState s;a(s.wp,s.sees,s.blocked,s.wallBuilt);if(!a.ok())return false;sim.world().setResource<GoalState>(s);return true;};
    return e;
}
void extensionBotGoals() {
    actor::registerActorExtension(testRoomExtension());actor::registerActorExtension(goalExtension());
    auto rules=roomRules();
    auto plainRules=Json::parse(R"({"actor":{"tickRate":30,"mode":"deathmatch","worldLimit":128,"mechanics":{"enabled":true},"bots":{}}})");
    auto mapOf=[](const std::string& goal,const std::string& spawns,const std::string& loot="[]",const std::string& room=""){
        return Json::parse(R"({"players":[{"team":1},{"team":2,"bot":true}],"spawns":)"+spawns+R"(,"loot":)"+loot+R"(,"colliders":[{"id":1,"min":[-128,-2,-128],"max":[128,0,128]}])"+
            (goal.empty()?"":R"(,"testGoal":)"+goal)+(room.empty()?"":R"(,"testRoom":)"+room)+"}");
    };
    auto runTo=[](Simulation& s,uint32_t tick){while(s.tick()<tick)s.step();};
    auto botBytes=[](Simulation& s){return s.world().tryGet<actor::BotMemory>(character(s,2).entity)->bytes;};
    const std::string face="[[10,0.01,0],[-10,0.01,0]]";   // player east, bot west (it starts looking the other way)
    // 1. No goal: the bot is the stock bot, step for step (position, yaw, shots, bot memory), for "no goal" and "goal inactive".
    const std::string ahead="[[-10,0.01,15],[-10,0.01,0]]";   // player in front of the bot: the stock bot sees and shoots it
    auto stock=simulation(plainRules,mapOf("",ahead));runTo(*stock,150);
    CHECK(character(*stock,2).shots>0);
    for(int mode:{0,7}){
        auto x=simulation(rules,mapOf("{\"mode\":"+std::to_string(mode)+"}",ahead));runTo(*x,150);
        CHECK(character(*x,2).pos==character(*stock,2).pos&&character(*x,2).yaw==character(*stock,2).yaw&&character(*x,2).shots==character(*stock,2).shots&&botBytes(*x)==botBytes(*stock));
    }
    // Hook 20: a slot whose player sends input is driven by the goal in mode 8 (straight to the point), and stays the player's in mode 0.
    for(int mode:{0,8}){
        auto x=simulation(rules,mapOf("{\"mode\":"+std::to_string(mode)+"}","[[0,0.01,0],[-100,0.01,-100]]"));
        const auto from=character(*x,1).pos;
        while(x->tick()<200){idle(*x,1);x->step();}
        CHECK(character(*x,1).lastSequence>0);
        const auto at=character(*x,1).pos;
        if(mode==8)CHECK((at-roomAt(0,0.01,12)).xz().length()<2_fx);
        else CHECK((at-from).xz().length()<1_fx);
    }
    // 2. Patrol over three waypoints: visited in order, within 1.5 m, and again around the loop.
    const std::string patrolMap="[[60,0.01,60],[-20,0.01,-20]]";
    auto patrol=simulation(rules,mapOf(R"({"mode":1})",patrolMap));
    uint32_t next=0,visits=0;uint32_t visitTick[6]{};
    for(int i=0;i<900&&visits<6;++i){
        patrol->step();
        if((character(*patrol,2).pos-goalWaypoint(next)).xz().length()<=Real::fromRatio(3,2)){visitTick[visits++]=patrol->tick();next=(next+1)%3;}
    }
    CHECK(visits==6&&visitTick[0]<visitTick[1]&&visitTick[1]<visitTick[2]&&visitTick[2]<visitTick[3]);
    CHECK(patrol->world().resourceConst<GoalState>()->wp<3);
    std::printf("actor extension bot goals: waypoints visited at ticks %u %u %u, then %u %u %u\n",visitTick[0],visitTick[1],visitTick[2],visitTick[3],visitTick[4],visitTick[5]);
    // 3. Engage with fire: shoots. Look without fire: looks at the player (yaw east = 0.25 turn, pitch level) and never shoots.
    auto fire=simulation(rules,mapOf(R"({"mode":2})",face));runTo(*fire,150);CHECK(character(*fire,2).shots>0);
    auto look=simulation(rules,mapOf(R"({"mode":3})",face));runTo(*look,150);
    CHECK(character(*look,2).shots==0&&fxAbs(lib::bots::turnDelta(character(*look,2).yaw,Real::fromRatio(1,4)))<Real::fromRatio(1,100));
    CHECK((character(*look,2).pos-roomAt(-10,0.01,0)).length()<Real::fromRatio(1,2));   // hold position
    std::printf("actor extension bot goals: fire shots %u, look-only shots %u yaw %f\n",character(*fire,2).shots,character(*look,2).shots,character(*look,2).yaw.toDouble());
    // 4. botSees: true in the open, false once a wall box stands between them (the bot sees through the engine's own collision).
    auto see=simulation(rules,mapOf(R"({"mode":4,"wallAt":60})",face));
    runTo(*see,30);CHECK(see->world().resourceConst<GoalState>()->sees);
    runTo(*see,61);CHECK(see->world().resourceConst<GoalState>()->wallBuilt);
    see->step();CHECK(!see->world().resourceConst<GoalState>()->sees);
    // 5. botPathBlocked and a command in a goal: the bot in the sealed test room (door opens at 90) wants a point outside.
    commandLog.clear();
    auto room=simulation(rules,mapOf(R"({"mode":5})","[[-40,0.01,-40],[0,0.01,0]]","[]",R"({"openAt":90,"bots":{}})"));
    runTo(*room,60);CHECK(room->world().resourceConst<GoalState>()->blocked&&insideRoom(character(*room,2).pos));
    runTo(*room,200);CHECK(!room->world().resourceConst<GoalState>()->blocked);
    runTo(*room,500);CHECK(character(*room,2).pos.z>Real::fromRatio(45,10));
    CHECK(commandLog.size()==1&&commandLog[0][0]==2&&commandLog[0][1]==2&&commandLog[0][2]==7&&room->world().resourceConst<TestRoomState>()->counter==7);
    // 6. Interact: it walks to the medkit and picks it up.
    auto loot=simulation(rules,mapOf(R"({"mode":6})","[[60,0.01,60],[-20,0.01,-20]]",R"([{"pos":[-20,0.01,-8],"type":1,"count":1}])"));
    CHECK(lootOf(*loot).size()==1);runTo(*loot,300);CHECK(lootOf(*loot).empty());
    // 7. Save at 50, load, run to 300: the straight run (patrol, so the waypoint index is state).
    auto straight=simulation(rules,mapOf(R"({"mode":1})",patrolMap));std::string saved;
    for(uint32_t i=0;i<300;++i){if(i==50)saved=straight->serialize();straight->step();}
    auto loaded=simulation(rules,mapOf(R"({"mode":1})",patrolMap));CHECK(loaded->deserialize(saved)&&loaded->tick()==50);runTo(*loaded,300);
    CHECK(loaded->checksum()==straight->checksum()&&character(*loaded,2).pos==character(*straight,2).pos&&botBytes(*loaded)==botBytes(*straight));
    std::puts("actor extension bot goals passed");
}
// Hook 10: rules.actor.startWeapons. [] = fists only, a pickup arms the character; absent = the old all-weapons loadout.
void startWeaponsLoadout() {
    const auto rulesWith=[](const char* start) {
        const std::string text=std::string(R"({"actor":{"tickRate":20,"mode":"deathmatch","weapons":[{"damage":25,"magazine":30,"intervalTicks":1},{"damage":20,"magazine":10,"price":500}],"mechanics":{"enabled":true})")+
            (*start?std::string(",\"startWeapons\":")+start:std::string())+"}}";
        return Json::parse(text);
    };
    auto map=Json::parse(R"({"players":[{"team":1},{"team":2}],"spawns":[[0,0.01,0],[0,0.01,10]],"colliders":[{"id":1,"min":[-100,-2,-100],"max":[100,0,100]}],"loot":[{"pos":[1,0.01,0],"type":100}]})");
    const auto drive=[](std::unique_ptr<Simulation>& sim,uint32_t buttons,actor::Action action=actor::Action::None) {
        actor::Input in;in.sequence=sim->tick()+1;in.viewTick=sim->tick();in.buttons=buttons;in.action=action;
        auto c=actor::command(1,in);c.tick=sim->tick();sim->inject(c);sim->step();
    };
    // Empty loadout: no firing, no reload; any slot can be selected (an empty one means fists); a pickup arms the character.
    auto sim=simulation(rulesWith("[]"),map);
    CHECK(character(*sim,1).owned==0&&character(*sim,2).owned==0&&character(*sim,1).weaponIndex==0);
    for(int i=0;i<10;++i)drive(sim,actor::Fire);
    CHECK(character(*sim,1).shots==0);
    drive(sim,uint32_t(2u<<5));CHECK(character(*sim,1).weaponIndex==1&&character(*sim,1).owned==0);
    for(int i=0;i<5;++i)drive(sim,actor::Fire);
    CHECK(character(*sim,1).shots==0);
    drive(sim,uint32_t(1u<<5));CHECK(character(*sim,1).weaponIndex==0&&character(*sim,1).owned==0);
    character(*sim,1).ammo=5;
    for(int i=0;i<6;++i)drive(sim,actor::Reload);
    CHECK(character(*sim,1).ammo==5&&character(*sim,1).reloadUntil==0);
    drive(sim,0,actor::Action::Interact);
    CHECK(lootOf(*sim).empty()&&character(*sim,1).owned==1&&character(*sim,1).weaponIndex==0&&character(*sim,1).ammo==30);
    for(int i=0;i<5;++i)drive(sim,actor::Fire);
    CHECK(character(*sim,1).shots>0);
    // Save / restore keeps the mask; a restored twin follows the same checksum.
    auto bare=simulation(rulesWith("[]"),map);for(int i=0;i<5;++i)drive(bare,0);
    const auto bytes=bare->serialize();auto twin=simulation(rulesWith("[]"),map);CHECK(twin->deserialize(bytes));
    CHECK(character(*twin,1).owned==0&&twin->checksum()==bare->checksum());
    // Only the rifle (index 1): exactly that bit, and it is the weapon in hand.
    auto rifle=simulation(rulesWith("[1]"),map);
    CHECK(character(*rifle,1).owned==2&&character(*rifle,2).owned==2&&character(*rifle,1).weaponIndex==1&&character(*rifle,1).ammo==10);
    // Absent: the old loadout (every weapon, the first in hand), and only owned weapons can be selected.
    auto all=simulation(rulesWith(""),map);
    CHECK(character(*all,1).owned==3&&character(*all,1).weaponIndex==0&&character(*all,1).ammo==30);
    character(*all,1).owned=1;drive(all,uint32_t(2u<<5));CHECK(character(*all,1).weaponIndex==0);
    // Invalid lists are refused.
    for(const char* bad:{"[2]","[-1]","[0,0]","[0,1,0,1,0]","\"x\"","[\"a\"]"}) {
        bool threw=false;try{simulation(rulesWith(bad),map);}catch(const JsonError&){threw=true;}
        CHECK(threw);
    }
    std::puts("actor startWeapons loadout passed");
}
// Hook 11: the draw context forwards static models and lights to the client, and does nothing when the client gave no callbacks.
void clientDrawPlacements() {
    actor::ClientDrawContext idle;
    idle.model({"content/a.glb",Vec3{},render::quat{},{1,1,1}});idle.light({});   // unset callbacks: no-op, no crash
    actor::ClientDrawContext dc;int models=0,lights=0;std::string path;render::float3 scale{};float cone=0;
    dc.placeModel=[&](const actor::ClientModelPlacement& m){++models;path=m.path;scale=m.scale;};
    dc.placeLight=[&](const actor::ClientLight& l){++lights;cone=l.coneDegrees;};
    actor::ClientModelPlacement placement;placement.path="content/a.glb";placement.scale={2,3,4};
    dc.model(placement);actor::ClientLight lamp;lamp.coneDegrees=90;dc.light(lamp);dc.light(lamp);
    CHECK(models==1&&lights==2&&path=="content/a.glb"&&scale.x==2&&scale.y==3&&scale.z==4&&cone==90);
    std::puts("actor client static models and lights passed");
}
// Hooks 27, 28 and 30: running order, project files, shot reports, damage, gravity zones and table differences.
std::vector<std::string> orderLog;std::vector<actor::ActorShot> shotLog;std::string fileText;
actor::ActorExtension plainExtension(std::string name,std::vector<std::string> after) {
    actor::ActorExtension e;e.name=name;e.after=std::move(after);
    e.wants=[](const Json&,const Json& map){return map["plainTest"].isObject();};
    e.setup=[name](actor::ActorSetupContext& c){
        orderLog.push_back(name);
        if(name!="plain.b")return;
        fileText.clear();c.readFile("data/one.json",fileText);std::string none;CHECK(!c.readFile("data/none.json",none));
        CHECK(!c.damage(0,1,5));
    };
    if(name=="plain.b"){
        e.onShot=[](actor::ActorExtensionContext&,const actor::ActorShot& s){shotLog.push_back(s);};
        e.commands={77,78};
        e.onCommand=[](actor::ActorExtensionContext& c,uint8_t slot,uint16_t id,uint16_t arg){
            if(id==77){CHECK(c.damage(slot,uint8_t(arg),30));CHECK(!c.damage(slot,9,30)&&!c.damage(slot,uint8_t(arg),0));}
            else CHECK(c.setGravityZone(5,{roomAt(-20,-1,-20),roomAt(20,30,20)},Real::fromRatio(int64_t(arg),100)));
        };
    }
    return e;
}
void extensionServices() {
    static actor::ActorExtensionRegistrar a(plainExtension("plain.a",{"plain.c","not.active"})),b(plainExtension("plain.b",{})),c(plainExtension("plain.c",{"plain.b"}));
    auto rules=roomRules();auto map=roomMap("",R"([{"team":1},{"team":2}])","[[0,0.01,8],[0,0.01,0]]");map.set("plainTest",Json::object());
    const auto order=actor::actorExtensionsFor(rules,map);
    CHECK(order.size()==3&&order[0].name=="plain.b"&&order[1].name=="plain.c"&&order[2].name=="plain.a");
    {   // a cycle is an error, not an arbitrary order
        auto cyclic=plainExtension("plain.b",{"plain.a"});actor::registerActorExtension(cyclic);
        bool threw=false;try{(void)actor::actorExtensionsFor(rules,map);}catch(const std::logic_error&){threw=true;}CHECK(threw);
        actor::registerActorExtension(plainExtension("plain.b",{}));
    }
    int reads=0;
    const world::AssetReader reader=[&](const std::string& path,std::string& out){++reads;if(path!="data/one.json")return false;out="{}";return true;};
    orderLog.clear();
    net::authority::Server server(rules,map,1,reader);
    CHECK((orderLog==std::vector<std::string>{"plain.b","plain.c","plain.a"})&&fileText=="{}"&&reads==2);
    auto pair=net::makeLoopbackPair({30,8,42});CHECK(server.attach(1,std::move(pair.first)));
    net::authority::Client client(rules,map,std::move(pair.second),reader);CHECK(reads==4);
    uint64_t now=0;uint32_t action=0;
    auto pump=[&](uint64_t ms,uint32_t buttons=0){
        for(const auto until=now+ms;now<until;now+=5){
            client.poll(now);server.poll(now);
            if(now%20==0){
                actor::Input i;i.yaw=Real::fromRatio(1,2);i.buttons=buttons;
                if(action){i.action=actor::Action::Extension;i.argument=action;action=0;}
                client.submit(i);server.step();
            }
        }
    };
    pump(600);CHECK(client.ready());
    // Shots: one report per shot, from the shooter's eye to the character it hit.
    shotLog.clear();pump(40,actor::Fire);pump(400);
    CHECK(!shotLog.empty()&&shotLog[0].source==1&&shotLog[0].damage>0&&shotLog[0].from.z>roomAt(0,0,7).z&&shotLog[0].to.z<roomAt(0,0,1).z&&shotLog[0].to.z>roomAt(0,0,-1).z);
    pump(400);
    // Damage: through the usual path, so health falls by the amount.
    const auto health=character(server.simulation(),2).health;CHECK(health>30);
    action=actor::packExtensionCommand(77,2);pump(400);CHECK(character(server.simulation(),2).health==health-30);
    // Gravity zone: a jump rises much higher, and the client predicts it.
    auto jump=[&]{Real top{};pump(40,actor::Jump);for(int i=0;i<60;++i){pump(20);top=fxMax(top,character(server.simulation(),1).pos.y);}
        pump(3000);return top;};
    const Real normal=jump();
    action=actor::packExtensionCommand(78,25);pump(400);
    CHECK(client.extensionTable().gravity.size()==1&&client.extensionTable().gravity.at(5).scale==Real::fromRatio(1,4));
    const Real high=jump();CHECK(high>normal*2);
    CHECK((client.predicted().pos-character(server.simulation(),1).pos).lengthSq()<Real::fromRatio(1,100));
    const auto saved=server.simulation().serialize();const auto sum=server.simulation().checksum();
    auto twin=simulation(rules,map);CHECK(twin->deserialize(saved)&&twin->checksum()==sum);
    action=actor::packExtensionCommand(78,100);pump(400);CHECK(client.extensionTable().gravity.empty());
    // Differences: small, exact, and refused for a table they do not belong to.
    actor::ActorExtensionTable from,to;
    for(uint32_t i=0;i<2000;++i)from.boxes[actor::kExtensionColliderBase+i]={roomAt(i,0,0),roomAt(i+1,1,1)};
    from.next=actor::kExtensionColliderBase+2000;from.nav.push_back({{roomAt(0,0,0),roomAt(1,1,1)},roomAt(2,0,0)});
    to=from;to.boxes.erase(actor::kExtensionColliderBase+700);to.boxes[to.next]={roomAt(0,2,0),roomAt(1,3,1)};++to.next;
    const auto delta=actor::encodeExtensionTableDelta(from,to);auto applied=from;
    CHECK(delta.size()<150&&actor::applyExtensionTableDelta(applied,delta));
    CHECK(applied.next==to.next&&applied.boxes.size()==to.boxes.size()&&!applied.boxes.contains(actor::kExtensionColliderBase+700)&&applied.boxes.contains(to.next-1)&&applied.nav.size()==1);
    CHECK(!actor::applyExtensionTableDelta(applied,delta)&&applied.next==to.next);
    std::printf("actor extension services passed: jump %.2f m, at a quarter of the gravity %.2f m, door change %zu bytes\n",normal.toDouble(),high.toDouble(),delta.size());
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
    extensionReplication();
    extensionCommands();
    extensionTickNav();
    extensionProjectItems();
    extensionBotGoals();
    startWeaponsLoadout();
    clientDrawPlacements();
    extensionServices();
    std::puts("actor extension hooks passed");
}
