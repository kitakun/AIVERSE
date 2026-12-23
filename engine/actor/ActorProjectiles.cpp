// Actor programmed projectiles (projectile programs: homing, split, bounce, pierce) over Projectile entities.
#include "ActorModule.h"
#include "engine/mechanics/EcsSweepQuerySystems.h"
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace aiverse::actor {

// Shared per-projectile implementation. No gameplay state is mirrored into
// another projectile owner while this function runs. All direct effects
// (damage, shields, loot, hit events, scripted bullet branches) execute at
// the original time, before the next projectile is advanced.
bool ActorHost::stepProgrammedProjectile(Simulation& sim,Projectile& p,
                                     std::vector<Projectile>& children,
                                     std::size_t liveCount) {
    auto& state_=state(sim);
    const Vec3 up{Real{},1_fx,Real{}};
    auto& s=p.program;
        const auto& weapon=config_.weapons[p.weapon];const auto& f=weapon.flight;
        bool alive=s.distanceLeft>Real{}&&s.lifetimeLeft>Real{};
        struct Candidate {Entity id;Vec3 centre;world::Bounds bounds;};
        auto candidates=[&](){
            std::vector<Candidate> out;
            const auto poses=livePoses(sim);
            const uint8_t ownerTeam=poses[p.owner-1].team;
            for(const auto& actor:poses){
                const Entity id{actor.slot,actor.life};
                if(actor.slot==p.owner||actor.health<=0||projectile::seen(s,id))continue;
                if(!config_.friendlyFire&&actor.team==ownerTeam)continue;
                auto bounds=actorBounds(actor,config_.motor);
                out.push_back({id,(bounds.min+bounds.max)/2_fx,bounds});
            }
            for(const auto& v:vehicles(sim))if(v.health>0&&v.driver!=p.owner){
                const Entity id{201u+v.id,0};
                if(!projectile::seen(s,id))out.push_back({id,v.pos+up, {v.pos-Vec3{1_fx,Real{},2_fx},v.pos+Vec3{1_fx,2_fx,2_fx}}});
            }
            std::sort(out.begin(),out.end(),[](const auto& a,const auto& b){return a.id.index<b.id.index;});
            return out;
        };
        auto spawn=[&](projectile::Branch branch){
            if(liveCount+children.size()>=256)return;
            Projectile child=p;child.id=state_.nextObject++;
            child.program=std::move(branch.state);child.programSpeed=branch.speed;child.programTarget=branch.target;
            child.velocity=child.program.direction*child.programSpeed+up*child.program.verticalSpeed;
            child.remaining=child.program.distanceLeft;
            children.push_back(std::move(child));
        };
        auto split=[&](size_t i){projectile::split(s,p.programSpeed,f,i,up,spawn);};
        Real time=fxMin(sim.dt(),s.lifetimeLeft);
        while(alive&&time>Real{}) {
            Real dt=projectile::sliceTime(s,p.programSpeed,time,s.ballistic);
            for(size_t i=0;i<s.cursor;++i){const auto& m=f.modifiers[i];
                if(m.kind!=projectile::ProjectileModKind::Split||!m.timed||(s.consumed&(1u<<i)))continue;
                if(s.age>=m.after)split(i);else dt=fxMin(dt,m.after-s.age);
            }
            auto targets=candidates();
            if(f.homing)for(const auto& t:targets)if(t.id==p.programTarget){
                auto heading=fxNormalize(t.centre-p.pos);if(heading.lengthSq()>Real{})s.direction=heading;
            }
            Vec3 delta=projectile::displacement(s,p.programSpeed,up,dt);
            Real length=projectile::magnitude(delta);
            if(length>s.distanceLeft){auto ratio=s.distanceLeft/length;delta=delta*ratio;dt*=ratio;length=s.distanceLeft;}
            Real fraction=1_fx;std::optional<Candidate> victim;
            const Vec3 extent{s.radius,s.radius,s.radius};
            // The same sweep query now serves actor physical/projectile-program
            // flight and any other native game. Endpoint hits and stable
            // target-ID ties preserve the original resolver semantics.
            const auto swept=lib::mechanics::selectSweptProjectileContact(
                targets,p.pos,delta,extent,
                [](const Candidate& t) {return t.bounds;},
                [](const Candidate& a,const Candidate& b) {
                    return a.id.index<b.id.index;
                });
            if(swept) {fraction=swept.fraction;victim=*swept.target;}
            uint32_t wall=0;
            if(f.blockTerrain){
                const auto end=p.pos+delta;
                world::Bounds bounds{{fxMin(p.pos.x,end.x),fxMin(p.pos.y,end.y),fxMin(p.pos.z,end.z)},
                                     {fxMax(p.pos.x,end.x),fxMax(p.pos.y,end.y),fxMax(p.pos.z,end.z)}};
                bounds.min=bounds.min-extent;bounds.max+=extent;
                for(auto id:collision_.query(bounds)){
                    bool passed=false;for(uint8_t i=0;i<p.piercedCount;++i)passed|=p.pierced[i]==id;
                    if(passed)continue;
                    auto hit=collision_.castCollider(id,p.pos,delta,extent);
                    if(hit.hit&&hit.fraction<=fraction&&(!wall||hit.fraction<fraction||id<wall)){
                        fraction=hit.fraction;wall=id;victim.reset();
                    }
                }
            }
            const Real elapsed=dt*fraction;
            const Vec3 stepFrom=p.pos;
            p.pos+=delta*fraction;s.verticalSpeed-=s.gravity*gravityScale(sim,p.pos)*elapsed;
            noteShot(p.owner,stepFrom,p.pos,p.damage);   // hook 28
            s.distanceLeft=fxMax(Real{},s.distanceLeft-length*fraction);
            s.lifetimeLeft=fxMax(Real{},s.lifetimeLeft-elapsed);s.age+=elapsed;time-=elapsed;
            if(wall){
                auto material=penetrable_.find(wall);
                if(material!=penetrable_.end()&&p.penetration>=material->second&&p.piercedCount<8){
                    p.penetration-=material->second;p.damage=p.damage*3/4;p.pierced[p.piercedCount++]=wall;
                }else alive=false;
            }else if(victim){
                if(s.hit.size()>=256){alive=false;break;}
                s.hit.push_back(victim->id);
                const Real scale=s.damageScale;
                auto branch=projectile::contact(s,p.programSpeed,f,split,[&](Real radius)->std::optional<projectile::Target>{
                    std::optional<projectile::Target> result;Real best=radius;
                    for(const auto& t:candidates()){
                        auto offset=t.centre-p.pos;auto distance=offset.length();
                        if(distance>best)continue;
                        if(f.blockTerrain&&collision_.cast(p.pos,offset,extent).hit)continue;
                        if(!result||distance<best||(distance==best&&t.id.index<result->id.index)){
                            best=distance;result=projectile::Target{t.id,fxNormalize(offset)};
                        }
                    }
                    return result;
                });
                if(branch)spawn(std::move(*branch));
                int32_t amount=int32_t((Real::fromInt(p.damage)*scale).floorInt());
                if(victim->id.gen){
                    auto actor=character(sim,uint8_t(victim->id.index));bool head=false;
                    if(config_.systems.enabled){
                        auto relative=p.pos.y-actor.pos.y;auto height=stanceHeight(actor,config_.motor);
                        head=relative>height*Real::fromRatio(4,5);
                        if(head)amount=int32_t((Real::fromInt(amount)*weapon.headMultiplier).floorInt());
                        else if(relative<height*Real::fromRatio(2,5))amount=int32_t((Real::fromInt(amount)*weapon.limbMultiplier).floorInt());
                    }
                    damage(sim,p.owner,actor,amount,head);
                }else damageVehicle(sim,p.owner,victim->id.index-201u,amount);
                sim.emit({1,p.owner,{}, {},int32_t(victim->id.index),p.pos});
                alive=!branch&&projectile::pass(s,f);
            }
            alive=alive&&s.distanceLeft>Real{}&&s.lifetimeLeft>Real{}&&
                fxAbs(p.pos.x)<=config_.worldLimit&&fxAbs(p.pos.y)<=config_.worldLimit&&fxAbs(p.pos.z)<=config_.worldLimit;
            if(alive)for(size_t i=0;i<s.cursor;++i){const auto& m=f.modifiers[i];
                if(m.kind==projectile::ProjectileModKind::Split&&m.timed&&!(s.consumed&(1u<<i))&&s.age>=m.after)split(i);
            }
        }
        p.velocity=s.direction*p.programSpeed+up*s.verticalSpeed;p.remaining=s.distanceLeft;
    return alive;
}

void ActorHost::tickProjectilePrograms(Simulation& sim) {
    // Ascending id (creation order). A projectile that ends is removed after the pass (no other projectile is
    // read meanwhile); branches spawned this tick are appended after all existing ones, in spawn order.
    World& world=sim.world();
    std::vector<Projectile> children;
    const auto ordered=projectileEntities(sim);
    std::size_t liveCount=ordered.size();
    std::vector<Entity> expired;
    for(const Entity e:ordered) {
        auto* p=world.tryGet<Projectile>(e);
        if(!p||!p->program.enabled)continue;
        if(!stepProgrammedProjectile(sim,*p,children,liveCount)) {
            sim.emit(SimEvent::motionFinished(e,p->pos,p->owner));
            expired.push_back(e);
            --liveCount;   // the removed shot no longer counts against the limit for later branches
        }
    }
    for(const Entity e:expired)world.destroy(e);
    for(auto& child:children)spawnProjectile(sim,std::move(child));
}
}
