// Opt-in rules `locomotion` (character-locomotion modes in the actor host): dash, wall run, grapple, save/restore,
// client prediction. Without the block the plain motor runs and no locomotion state or bytes exist.
void locomotionModes() {
    using lib::mechanics::LocomotionMode;
    auto open=Json::parse(R"({"players":[{"team":1},{"team":2}],"spawns":[[0,0.01,0],[-40,0.01,-40]],
        "colliders":[{"id":1,"min":[-100,-2,-100],"max":[100,0,100]},{"id":2,"min":[-2,10,8],"max":[2,12,12]}]})");
    auto wall=Json::parse(R"({"players":[{"team":1},{"team":2}],"spawns":[[2.6,0.01,-30],[-40,0.01,-40]],
        "colliders":[{"id":1,"min":[-100,-2,-100],"max":[100,0,100]},{"id":2,"min":[3,0,-40],"max":[4,8,40]}]})");
    auto plain=Json::parse(R"({"actor":{"tickRate":60,"mode":"deathmatch"}})");
    auto modes=Json::parse(R"({"actor":{"tickRate":60,"mode":"deathmatch"},"locomotion":{"airDashes":1}})");
    auto step=[](Simulation& sim,actor::Input i){i.sequence=sim.tick()+1;i.viewTick=sim.tick();auto c=actor::command(1,i);c.tick=sim.tick();sim.inject(c);sim.step();};
    auto mode=[](Simulation& sim){return fpsModule(sim).locomotion(sim,1)->state.mode;};
    actor::Input idle,dash;dash.buttons=actor::Dash;
    // Without the block: no state, Dash does nothing, the plain motor keeps the body still.
    auto sim=simulation(plain,open);CHECK(!fpsModule(*sim).locomotion(*sim,1));
    for(int i=0;i<10;++i)step(*sim,idle);
    auto before=character(*sim,1).pos;step(*sim,dash);CHECK(character(*sim,1).pos==before);
    // Invalid settings fail with the rules path.
    bool threw=false;
    try{actor::readConfig(Json::parse(R"({"actor":{},"locomotion":{"dashEndSpeedMilli":20000}})"));}
    catch(const JsonError& e){threw=std::string(e.what()).find("rules.locomotion.dashEndSpeedMilli")!=std::string::npos;}
    CHECK(threw);
    // Dash: one per press (held button), 14 m/s for 10 ticks along the view (yaw 0 = +z), the body stays on the ground.
    sim=simulation(modes,open);CHECK(fpsModule(*sim).locomotion(*sim,1));
    for(int i=0;i<10;++i)step(*sim,idle);CHECK(character(*sim,1).grounded);
    const auto start=character(*sim,1).pos;step(*sim,dash);CHECK(mode(*sim)==LocomotionMode::Dash);
    for(int i=0;i<9;++i)step(*sim,dash);
    auto moved=character(*sim,1).pos-start;
    CHECK(moved.z>2_fx&&moved.z<Real::fromRatio(26,10)&&fxAbs(moved.x)<Real::fromRatio(1,100)&&fxAbs(moved.y)<Real::fromRatio(1,10));
    for(int i=0;i<5;++i)step(*sim,dash);CHECK(mode(*sim)==LocomotionMode::Ground&&character(*sim,1).grounded);
    // Save mid-dash and restore: same checksum, same locomotion state.
    sim=simulation(modes,open);for(int i=0;i<10;++i)step(*sim,idle);step(*sim,dash);step(*sim,dash);
    auto bytes=sim->serialize();auto restored=simulation(modes,open);CHECK(restored->deserialize(bytes)&&restored->checksum()==sim->checksum());
    CHECK(mode(*restored)==LocomotionMode::Dash);
    for(int i=0;i<12;++i){step(*sim,idle);step(*restored,idle);CHECK(restored->checksum()==sim->checksum());}
    // Hook 23: with motor.roll the Jump button rolls (3.8 m in 24 ticks, on the ground, untouchable for 18), Dash stays the short move.
    {
        auto rolls=Json::parse(R"({"actor":{"tickRate":60,"mode":"deathmatch","motor":{"roll":{"distance":3.8,"ticks":24,"cooldownTicks":6,"invulnerableTicks":18}}},
            "locomotion":{"airDashes":0,"dashSpeedMilli":10000,"dashEndSpeedMilli":0,"dashTicks":12,"dashCooldownTicks":18}})");
        auto range=open;range.set("spawns",Json::parse("[[0,0.01,0],[0,0.01,-6]]"));
        auto s=simulation(rolls,range);
        // One tick; slot 2 stands 6 m behind and may shoot along +z, the way slot 1 rolls.
        auto both=[&](actor::Input one,bool shoot){
            actor::Input two;two.sequence=s->tick()+1;two.viewTick=s->tick();if(shoot)two.buttons=actor::Fire;
            auto c=actor::command(2,two);c.tick=s->tick();s->inject(c);step(*s,one);
        };
        auto shotHurts=[&]{const int32_t health=character(*s,1).health;both(idle,true);return character(*s,1).health<health;};
        for(int i=0;i<10;++i)both(idle,false);
        CHECK(shotHurts());for(int i=0;i<10;++i)both(idle,false);
        actor::Input roll;roll.buttons=actor::Jump;
        const auto from=character(*s,1).pos;both(roll,false);
        CHECK(mode(*s)==LocomotionMode::Dash&&actor::rolling(*fpsModule(*s).locomotion(*s,1)));
        const auto saved=s->serialize();auto copy=simulation(rolls,range);CHECK(copy->deserialize(saved)&&actor::rolling(*fpsModule(*copy).locomotion(*copy,1)));
        CHECK(!shotHurts());
        for(int i=0;i<18;++i)both(idle,false);
        CHECK(shotHurts()&&mode(*s)==LocomotionMode::Dash);
        for(int i=0;i<12;++i)both(idle,false);
        auto way=character(*s,1).pos-from;
        CHECK(mode(*s)==LocomotionMode::Ground&&way.z>Real::fromRatio(37,10)&&way.z<Real::fromRatio(41,10)&&fxAbs(way.x)<Real::fromRatio(1,100)&&fxAbs(way.y)<Real::fromRatio(1,10));
        const auto next=character(*s,1).pos;both(dash,false);
        CHECK(mode(*s)==LocomotionMode::Dash&&!actor::rolling(*fpsModule(*s).locomotion(*s,1))&&shotHurts());
        for(int i=0;i<20;++i)both(idle,false);
        way=character(*s,1).pos-next;CHECK(way.z>Real::fromRatio(19,10)&&way.z<Real::fromRatio(22,10));
        bool refused=false;try{actor::readConfig(Json::parse(R"({"actor":{"motor":{"roll":{}}}})"));}catch(const JsonError&){refused=true;}
        CHECK(refused);   // needs the locomotion block
    }
    auto plainSim=simulation(plain,open);auto plainBytes=plainSim->serialize();CHECK(bytes.size()>plainBytes.size()); // only the block appends bytes
    // Wall run: sprint along the wall (x = 3), jump; the body runs along it and stays up far longer than a jump.
    sim=simulation(modes,wall);for(int i=0;i<10;++i)step(*sim,idle);
    actor::Input run;run.forward=1000;run.buttons=actor::Sprint;for(int i=0;i<40;++i)step(*sim,run);
    auto jump=run;jump.buttons|=actor::Jump;step(*sim,jump);
    bool ran=false;for(int i=0;i<5;++i){step(*sim,run);ran|=mode(*sim)==LocomotionMode::WallRun;}
    CHECK(ran);for(int i=0;i<40;++i)step(*sim,run);
    CHECK(mode(*sim)==LocomotionMode::WallRun&&character(*sim,1).pos.y>Real::fromRatio(1,2)&&!character(*sim,1).grounded);
    // Grapple (pull): aim up at the block, hold the button; the body is pulled up to the hook and lets go there.
    sim=simulation(modes,open);for(int i=0;i<10;++i)step(*sim,idle);
    actor::Input hook;hook.pitch=Real::fromRatio(12,100);hook.buttons=actor::Grapple;
    step(*sim,hook);CHECK(mode(*sim)==LocomotionMode::Grapple&&fpsModule(*sim).locomotion(*sim,1)->anchored);
    const auto anchor=fpsModule(*sim).locomotion(*sim,1)->anchor;CHECK(anchor.y>9_fx&&anchor.y<=10_fx);
    Real highest=character(*sim,1).pos.y;
    for(int i=0;i<90&&mode(*sim)==LocomotionMode::Grapple;++i){step(*sim,hook);highest=fxMax(highest,character(*sim,1).pos.y);}
    CHECK(mode(*sim)!=LocomotionMode::Grapple&&highest>6_fx&&!fpsModule(*sim).locomotion(*sim,1)->anchored);
    // Releasing the button lets go at once.
    sim=simulation(modes,open);for(int i=0;i<10;++i)step(*sim,idle);step(*sim,hook);step(*sim,hook);step(*sim,idle);
    CHECK(mode(*sim)!=LocomotionMode::Grapple);
    // Opt-in map contacts use the same motor on authoritative and predicted actors.
    const auto pool=Json::parse(R"({"players":[{"team":1},{"team":2}],"spawns":[[0,0.01,0],[-40,0.01,-40]],
        "colliders":[{"id":1,"min":[-100,-2,-100],"max":[100,0,100]}],
        "nereidWater":{"surfaces":[{"id":1,"kind":"pool","center":[0,0,0],"halfExtents":[3,3],"surfaceY":2.5,"bottomY":0}]}})");
    const auto ledge=Json::parse(R"({"players":[{"team":1},{"team":2}],"spawns":[[0,0.8,0],[-40,0.01,-40]],
        "colliders":[{"id":1,"min":[-100,-2,-100],"max":[100,0,100]},{"id":2,"ledge":true,"min":[-2,0,0.35],"max":[2,2.5,3]}]})");
    const auto replay=[&](const Json& map,LocomotionMode expected,actor::Input input){
        auto live=simulation(modes,map);
        live->world().enableCowSnapshots(true);
        for(int n=0;n<6;++n)step(*live,idle);
        CHECK(mode(*live)==expected);
        auto copy=simulation(modes,map);
        CHECK(copy->deserialize(live->serialize())&&copy->checksum()==live->checksum());
        SimSnapshot saved;
        live->saveState(saved);
        for(int n=0;n<36;++n){
            const auto i=n==0?input:idle;
            step(*live,i);step(*copy,i);
            CHECK(live->checksum()==copy->checksum());
        }
        live->loadState(saved);
        CHECK(mode(*live)==expected);
        for(int n=0;n<36;++n)step(*live,n==0?input:idle);
        CHECK(live->checksum()==copy->checksum());
        return live;
    };
    actor::Input climb;climb.buttons=actor::Jump;
    auto hanging=replay(ledge,LocomotionMode::Ledge,climb);
    CHECK(character(*hanging,1).grounded&&character(*hanging,1).pos.y>=Real::fromRatio(249,100));
    CHECK(character(*hanging,1).pos.z>Real::fromRatio(35,100));
    auto swimming=replay(pool,LocomotionMode::Swim,idle);
    CHECK(character(*swimming,1).pos.y>Real::fromRatio(1,2));
    actor::Input dive;dive.buttons=actor::Crouch;
    for(int n=0;n<45;++n)step(*swimming,dive);
    CHECK(fpsModule(*swimming).locomotion(*swimming,1)->state.submerged);
    actor::Input leave;leave.forward=1000;
    for(int n=0;n<120;++n)step(*swimming,leave);
    CHECK(character(*swimming,1).pos.z>3_fx&&mode(*swimming)!=LocomotionMode::Swim);
    auto drop=simulation(modes,ledge);
    for(int n=0;n<6;++n)step(*drop,idle);
    step(*drop,dive);CHECK(mode(*drop)==LocomotionMode::Air);
    for(int n=0;n<32;++n)step(*drop,dive);
    CHECK(mode(*drop)==LocomotionMode::Ground);
    auto manual=modes;
    manual.member("locomotion").set("autoLedgeGrab",Json::fromBool(false));
    auto reaching=simulation(manual,ledge);
    for(int n=0;n<4;++n)step(*reaching,idle);
    CHECK(mode(*reaching)==LocomotionMode::Air);
    actor::Input grab;grab.action=actor::Action::Interact;
    step(*reaching,grab);
    CHECK(mode(*reaching)==LocomotionMode::Ledge);
    auto screened=ledge;
    screened.member("colliders").push(Json::parse(R"({"id":3,"min":[-2,0,0.32],"max":[2,4,0.34]})"));
    auto blocked=simulation(modes,screened);
    for(int n=0;n<6;++n)step(*blocked,idle);
    CHECK(mode(*blocked)==LocomotionMode::Air);
    auto translated=open;
    translated.set("entities",Json::parse(R"([{"id":42,"pos":[10,5],"components":{"Transform":{"y":1},
        "NereidWater":{"kind":"pool","center":[-10,0,-5],"halfExtents":[2,2],"surfaceY":1,"bottomY":-1}}}])"));
    auto wet=simulation(modes,translated);
    for(int n=0;n<6;++n)step(*wet,idle);
    CHECK(mode(*wet)==LocomotionMode::Swim);
    translated.member("entities").at(0).member("components").member("NereidWater").set("enabled",Json::fromBool(false));
    auto dry=simulation(modes,translated);
    for(int n=0;n<6;++n)step(*dry,idle);
    CHECK(mode(*dry)==LocomotionMode::Ground);
    auto tagged=ledge;
    tagged.member("colliders").at(1).set("ledge",Json::fromBool(false));
    auto unmarked=simulation(modes,tagged);
    for(int n=0;n<45;++n)step(*unmarked,idle);
    CHECK(mode(*unmarked)==LocomotionMode::Ground);
    tagged.member("colliders").at(1).set("ledge",Json::string("yes"));
    bool badTag=false;
    try{(void)simulation(modes,tagged);}catch(const JsonError&){badTag=true;}
    CHECK(badTag);
    auto nonOpted=simulation(plain,pool);
    for(int n=0;n<8;++n)step(*nonOpted,idle);
    CHECK(character(*nonOpted,1).grounded&&!fpsModule(*nonOpted).locomotion(*nonOpted,1));
    for(const auto* m:{&ledge,&pool}){
        net::authority::Server server(modes,*m);
        auto pair=net::makeLoopbackPair({30,8,42});
        CHECK(server.attach(1,std::move(pair.first)));
        net::authority::Client client(modes,*m,std::move(pair.second));
        for(uint64_t now=0;now<2400;now+=5){
            client.poll(now);server.poll(now);
            if(now%20==0){client.submit(idle);server.step();}
        }
        CHECK(client.ready()&&server.rejected()==0);
        CHECK(client.predictedLocomotion().state.mode==(m==&ledge?LocomotionMode::Ledge:LocomotionMode::Swim));
        CHECK(client.predictedLocomotion().state.mode==mode(server.simulation()));
        CHECK((client.predicted().pos-character(server.simulation(),1).pos).length()<Real::fromRatio(1,10));
    }
    // Client prediction: the server sends the own locomotion bytes; the predicted pose and mode follow the server.
    for(const auto* rules:{&plain,&modes}){
        net::authority::Server server(*rules,open);auto pair=net::makeLoopbackPair({30,8,42});
        CHECK(server.attach(1,std::move(pair.first)));net::authority::Client client(*rules,open,std::move(pair.second));
        for(uint64_t now=0;now<4000;now+=5){
            client.poll(now);server.poll(now);
            if(now%20==0){
                actor::Input i;i.forward=now<2400?1000:0;
                if(now>=1000&&now<1100)i.buttons=actor::Dash;
                if(now>=1600&&now<1640)i.buttons|=actor::Jump;
                client.submit(i);server.step();
            }
        }
        for(uint64_t now=4000;now<4600;now+=5){client.poll(now);server.poll(now);if(now%20==0){client.submit({});server.step();}}
        CHECK(client.ready()&&server.rejected()==0);
        const auto& own=character(server.simulation(),1);
        CHECK((client.predicted().pos-own.pos).length()<Real::fromRatio(1,10));
        if(rules==&modes){
            CHECK(!client.snapshot().locomotion.empty());
            CHECK(client.predictedLocomotion().state.mode==fpsModule(server.simulation()).locomotion(server.simulation(),1)->state.mode);
            CHECK(own.pos.z>10_fx);
        }else CHECK(client.snapshot().locomotion.empty());
    }
}
