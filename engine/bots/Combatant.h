#pragma once
#include "engine/bots/Config.h"
#include "engine/bots/Navigation.h"
#include "engine/bots/NavMesh.h"
#include "engine/actor/ActorModule.h"
#include "engine/core/FixedMath.h"
#include <limits>
#include <vector>
namespace aiverse::lib::bots {
enum class ActorDecision : uint8_t {Idle,Patrol,Investigate,Engage,Reload,Retreat,Zone,Blocked};
struct ActorConfig {
    uint32_t reactionTicks=12,memoryTicks=180,sensorTicks=6,navigationBudget=2048;
    Real sightRange=80_fx,halfFov=Real::fromRatio(1,5),turnPerTick=Real::fromRatio(1,60);
    Real aimTolerance=Real::fromRatio(1,200),aimError=Real::fromRatio(1,2000);
    Real preferredRange=15_fx,arrivalRadius=1_fx;
    int32_t retreatHealth=25,strafe=250;
};
inline bool valid(const ActorConfig& c){
    return c.navigationBudget>=16&&c.navigationBudget<=8192&&c.reactionTicks<=3600&&c.memoryTicks<=36000&&c.sensorTicks>=1&&c.sensorTicks<=3600&&
        c.sightRange>=1_fx&&c.sightRange<=10000_fx&&c.halfFov>=Real::fromRatio(1,360)&&c.halfFov<=Real::fromRatio(1,2)&&
        c.turnPerTick>Real{}&&c.turnPerTick<=Real::fromRatio(1,2)&&c.aimTolerance>=Real{}&&c.aimTolerance<=Real::fromRatio(1,8)&&
        c.aimError>=Real{}&&c.aimError<=Real::fromRatio(1,8)&&c.preferredRange>=1_fx&&c.preferredRange<=10000_fx&&
        c.arrivalRadius>=Real::fromRatio(1,10)&&c.arrivalRadius<=10_fx&&c.retreatHealth>=0&&c.retreatHealth<=100&&c.strafe>=0&&c.strafe<=1000;
}
inline ActorConfig combatantConfig(const Json& j) {
    keys(j,{"preset","navigationBudget","reactionTicks","memoryTicks","sensorTicks","sightRange","halfFov","turnPerTick","aimTolerance","aimError","preferredRange","arrivalRadius","retreatHealth","strafe"});
    ActorConfig c;auto p=preset(j);
    if(p=="easy"){c.reactionTicks=30;c.turnPerTick=Real::fromRatio(1,120);c.aimError=Real::fromRatio(1,500);c.strafe=0;}
    else if(p=="hard"){c.reactionTicks=6;c.sensorTicks=3;c.turnPerTick=Real::fromRatio(1,40);c.aimError={};c.strafe=400;}
    else if(p=="guard"){c.preferredRange=30_fx;c.strafe=0;c.retreatHealth=40;}
    else if(p=="rusher"){c.preferredRange=5_fx;c.strafe=150;c.retreatHealth=10;}
    else if(p=="survivor"){c.preferredRange=25_fx;c.retreatHealth=60;}
    else if(p!="normal")throw JsonError("bots.preset: unknown combatant preset '"+p+"'");
    c.navigationBudget=uint32_t(integer(j,"navigationBudget",c.navigationBudget,16,8192));
    c.reactionTicks=uint32_t(integer(j,"reactionTicks",c.reactionTicks,0,3600));
    c.memoryTicks=uint32_t(integer(j,"memoryTicks",c.memoryTicks,0,36000));c.sensorTicks=uint32_t(integer(j,"sensorTicks",c.sensorTicks,1,3600));
    c.sightRange=number(j,"sightRange",c.sightRange,1_fx,10000_fx);c.halfFov=number(j,"halfFov",c.halfFov,Real::fromRatio(1,360),Real::fromRatio(1,2));
    c.turnPerTick=number(j,"turnPerTick",c.turnPerTick,fromQ16(1),Real::fromRatio(1,2));
    c.aimTolerance=number(j,"aimTolerance",c.aimTolerance,Real{},Real::fromRatio(1,8));
    c.aimError=number(j,"aimError",c.aimError,Real{},Real::fromRatio(1,8));
    c.preferredRange=number(j,"preferredRange",c.preferredRange,1_fx,10000_fx);c.arrivalRadius=number(j,"arrivalRadius",c.arrivalRadius,Real::fromRatio(1,10),10_fx);
    c.retreatHealth=int32_t(integer(j,"retreatHealth",c.retreatHealth,0,100));c.strafe=int32_t(integer(j,"strafe",c.strafe,0,1000));return c;
}
struct ActorState {
    uint8_t slot=0,target=0;uint32_t life=0,targetLife=0,lastTick=0,lastSensor=0,acquired=0,lastSeen=0,sequence=0;
    bool initialized=false;Vec3 lastKnown{};uint32_t patrol=0;ActorDecision decision=ActorDecision::Idle;
};
inline bool valid(const ActorState& s){
    return uint8_t(s.decision)<=uint8_t(ActorDecision::Blocked)&&s.patrol<512&&
        s.lastKnown.x>= -100000_fx&&s.lastKnown.x<=100000_fx&&s.lastKnown.y>= -100000_fx&&s.lastKnown.y<=100000_fx&&s.lastKnown.z>= -100000_fx&&s.lastKnown.z<=100000_fx&&
        (!s.initialized||(s.slot>0&&s.life>0&&s.lastSensor<=s.lastTick&&s.acquired<=s.lastTick&&s.lastSeen<=s.lastTick))&&
        ((s.target==0)==(s.targetLife==0));
}
inline Vec3 flat(Vec3 v){v.y={};return v;}
inline Real wrapTurn(Real angle){angle-=Real::fromInt(angle.toInt());if(angle<Real{})angle+=1_fx;return angle;}
inline Real turnDelta(Real to,Real from){auto d=wrapTurn(to-from);return d>Real::fromRatio(1,2)?d-1_fx:d;}
template<class C> Vec3 eye(const C& a,const actor::MotorConfig& c){return a.pos+Vec3{{},actor::stanceHeight(a,c)-Real::fromRatio(1,10),{}};}
template<class C> Vec3 center(const C& a,const actor::MotorConfig& c){return a.pos+Vec3{{},actor::stanceHeight(a,c)/2,{}};}
template<class A,class B> bool visible(const A& self,const B& other,const actor::ActorHost& module,const ActorConfig& c){
    if(other.slot==self.slot||other.team==self.team||other.health<=0)return false;
    auto delta=center(other,module.config().motor)-eye(self,module.config().motor);auto distance=delta.length();
    if(distance>c.sightRange)return false;
    if(distance>Real{}&&actor::direction(self.yaw,self.pitch).dot(delta)/distance<fxCosTurns(c.halfFov))return false;
    return !module.collision().cast(eye(self,module.config().motor),delta).hit;
}
// Line of sight for project goals (hook 5, ActorExtension.h): both alive, within sightRange, nothing solid between eye and centre.
// No field-of-view cone and no team test: the project decides whom to look at, the engine only answers whether it can be seen.
template<class A,class B> bool lineOfSight(const A& self,const B& other,const actor::ActorHost& module,const ActorConfig& c){
    if(other.slot==self.slot||other.health<=0||self.health<=0)return false;
    auto delta=center(other,module.config().motor)-eye(self,module.config().motor);
    if(delta.length()>c.sightRange)return false;
    return !module.collision().cast(eye(self,module.config().motor),delta).hit;
}
// `characters`: every character in slot order (views from actor::ActorHost::character or snapshots).
template<class A,class Characters> bool friendlyInLine(const A& self,const Characters& characters,const actor::ActorHost& module,Real yaw,Real pitch,Real distance){
    auto start=eye(self,module.config().motor),delta=actor::direction(yaw,pitch)*distance;
    for(const auto& a:characters)if(a.slot!=self.slot&&a.team==self.team&&a.health>0){
        Real fraction;Vec3 normal;if(world::intersect(start,delta,actor::actorBounds(a,module.config().motor),fraction,normal))return true;
    }
    return false;
}
// Run once before the authoritative simulation step; return one ordinary input Command.
// `drive` (hook 5): a project goal. The engine then does not pick a target, patrol, chase a remembered target, retreat, strafe or head for
// the zone: `objective` is the move target (nullopt: hold), `drive->targetSlot` the only character engaged (when in line of sight), it fires
// only with `drive->fire`, and it looks at `drive->lookAt`, else at that target, else along the path. Reload, nav and aiming stay here.
// State is explicit: save it alongside Simulation, or through a game-owned NativeState record.
inline std::optional<Command> combatantCommand(Simulation& sim,const actor::ActorHost& module,uint8_t slot,const ActorConfig& c,const Waypoints& nodes,ActorState& state,std::optional<Vec3> objective={},const NavMesh* navigation=nullptr,const actor::BotGoal* drive=nullptr) {
    const Simulation& view=sim;if(!slot||slot>module.characterCount(view)||!valid(c)||!valid(state)||!valid(nodes)||sim.result()!=0)return {};
    if(objective&&(objective->x< -100000_fx||objective->x>100000_fx||objective->y< -100000_fx||objective->y>100000_fx||objective->z< -100000_fx||objective->z>100000_fx))return {};
    // Read-only views of every character in slot order (the same order and fields as the former State::actors).
    std::vector<actor::ConstCharacterRef> characters;characters.reserve(module.characterCount(view));
    module.forEachCharacter(view,[&](actor::ConstCharacterRef a){characters.push_back(a);});
    const auto& self=characters[slot-1];const auto tick=sim.tick();
    if(state.initialized&&(state.slot!=slot||tick<=state.lastTick))return {};
    auto s=state;
    if(!s.initialized||s.life!=self.life){s={};s.slot=slot;s.life=self.life;s.initialized=true;}
    s.lastTick=tick;s.decision=ActorDecision::Idle;
    actor::Input input;input.yaw=self.yaw;input.pitch=self.pitch;input.viewTick=tick;
    auto seq=std::max(s.sequence,self.lastSequence);if(seq==UINT32_MAX)return {};s.sequence=seq+1;input.sequence=s.sequence;
    const actor::ConstCharacterRef* target=nullptr;
    if(drive){
        if(drive->targetSlot&&*drive->targetSlot>=1&&*drive->targetSlot<=characters.size()&&self.blindUntil<=tick&&lineOfSight(self,characters[*drive->targetSlot-1],module,c))
            target=&characters[*drive->targetSlot-1];
    }else{
    // Recheck current target each tick for LOS; new sightings are sampled at the configured cadence.
    for(const auto& a:characters)if(a.slot==s.target&&a.life==s.targetLife&&visible(self,a,module,c))target=&a;
    if(self.blindUntil>tick)target=nullptr;
    if(self.blindUntil<=tick&&!target&&(!state.initialized||tick-s.lastSensor>=c.sensorTicks)){
        s.lastSensor=tick;Real best=c.sightRange*c.sightRange;
        for(const auto& a:characters)if(visible(self,a,module,c)){
            auto d=(a.pos-self.pos).lengthSq();if(!target||d<best||(d==best&&a.slot<target->slot)){best=d;target=&a;}
        }
    }
    }
    if(target){
        if(s.target!=target->slot||s.targetLife!=target->life){s.acquired=tick;s.target=target->slot;s.targetLife=target->life;}
        s.lastKnown=target->pos;s.lastSeen=tick;
    }else if(drive?bool(s.target):(s.target&&tick-s.lastSeen>=c.memoryTicks)){s.target=0;s.targetLife=0;}
    std::optional<Vec3> goal=objective;std::optional<Vec3> look;
    if(goal)s.decision=ActorDecision::Patrol;
    if(!drive&&!goal&&nodes.empty()&&navigation&&!navigation->polygons.empty()){
        auto current=navPolygonAt(*navigation,self.pos);
        if(current){
            const auto component=navigation->polygons[*current].component;
            if(component<navigation->components.size()&&!navigation->components[component].empty()){
                const auto& choices=navigation->components[component];auto index=choices[(size_t(slot)*997+size_t(s.patrol)*67)%choices.size()];
                if((navigation->polygons[index].center-self.pos).xz().length()<=c.arrivalRadius){s.patrol=(s.patrol+1)%512;index=choices[(size_t(slot)*997+size_t(s.patrol)*67)%choices.size()];}
                goal=navigation->polygons[index].center;s.decision=ActorDecision::Patrol;
            }
        }
    }
    if(!drive&&!goal&&!nodes.empty()){
        s.patrol%=uint32_t(nodes.size());if((nodes[s.patrol].point-self.pos).xz().length()<=c.arrivalRadius)s.patrol=(s.patrol+1)%uint32_t(nodes.size());
        goal=nodes[s.patrol].point;s.decision=ActorDecision::Patrol;
    }
    if(!drive&&s.target){goal=s.lastKnown;s.decision=ActorDecision::Investigate;}
    if(target){
        look=drive&&drive->aimAt?*drive->aimAt:center(*target,module.config().motor);s.decision=ActorDecision::Engage;
        if(!drive&&(target->pos-self.pos).xz().length()<=c.preferredRange)goal.reset();
    }
    const bool reload=self.ammo==0&&self.reserve>0;
    const bool retreat=!drive&&target&&(self.health<=c.retreatHealth||reload||self.reloadUntil>tick);
    if(retreat){
        s.decision=ActorDecision::Retreat;std::optional<Vec3> cover;Real best{};
        for(const auto& node:nodes)if(node.cover){
            auto at=node.point+Vec3{{},module.config().motor.height/2,{}};
            if(!module.collision().cast(eye(*target,module.config().motor),at-eye(*target,module.config().motor)).hit)continue;
            auto d=(node.point-self.pos).lengthSq();
            if(!cover||d<best){cover=node.point;best=d;}
        }
        goal=cover?cover:std::optional<Vec3>(self.pos+fxNormalize(flat(self.pos-target->pos))*5_fx);
    }
    // Safe-zone movement has priority over chasing and stationary shooting.
    const auto& cfg=module.config();
    const auto& weapon=self.weaponIndex<cfg.weapons.size()?cfg.weapons[self.weaponIndex]:cfg.weapon;
    if(drive){}   // a project goal owns movement: no zone override
    else if(cfg.lastStanding){   // phased last-standing zone: head for the announced circle when outside 90 % of it
        auto view=module.lastStandingView(sim,slot);
        if(view.enabled&&(self.pos.xz()-view.target.center).length()>view.target.radius*Real::fromRatio(9,10)){goal=Vec3{view.target.center.x,self.pos.y,view.target.center.y};s.decision=ActorDecision::Zone;}
    }else if(cfg.mode=="lastStanding"){
        auto elapsed=tick>cfg.zoneStart?std::min(tick-cfg.zoneStart,cfg.zoneDuration):0;
        auto radius=cfg.zoneRadius+(cfg.zoneEndRadius-cfg.zoneRadius)*Real::fromRatio(elapsed,cfg.zoneDuration);
        if((self.pos-cfg.zoneCenter).xz().length()>radius*Real::fromRatio(9,10)){goal=cfg.zoneCenter;s.decision=ActorDecision::Zone;}
    }
    if(reload){input.buttons|=actor::Reload;if(s.decision!=ActorDecision::Zone&&s.decision!=ActorDecision::Retreat)s.decision=ActorDecision::Reload;}
    if(goal&&!(drive&&drive->direct)){
        auto next=navigation?navStep(*navigation,module.collision(),self.pos,*goal,c.navigationBudget):waypointStep(module.collision(),nodes,self.pos,*goal,cfg.motor.radius,cfg.motor.height,c.navigationBudget);
        if(!next){s.decision=ActorDecision::Blocked;goal.reset();}
        else goal=next;
    }
    if(drive&&drive->lookAt)look=*drive->lookAt;
    if(!look&&goal)look=*goal+Vec3{{},cfg.motor.height-Real::fromRatio(1,10),{}};
    if(look){
        auto delta=*look-eye(self,cfg.motor);auto desired=wrapTurn(fxAtan2Turns(delta.x,delta.z));auto pitch=fxAtan2Turns(delta.y,delta.xz().length());
        Real error{};
        if(target){error=slot%2?c.aimError:-c.aimError;desired=wrapTurn(desired+error);pitch+=error;}
        // Alignment is measured against the engaged target, which a project goal may not be looking at.
        auto aimYaw=desired,aimPitch=pitch;auto aimDistance=delta.length();
        if(drive&&target){
            auto toTarget=(drive->aimAt?*drive->aimAt:center(*target,cfg.motor))-eye(self,cfg.motor);
            aimYaw=wrapTurn(wrapTurn(fxAtan2Turns(toTarget.x,toTarget.z))+error);aimPitch=fxAtan2Turns(toTarget.y,toTarget.xz().length())+error;aimDistance=toTarget.length();
        }
        input.yaw=wrapTurn(self.yaw+fxClamp(turnDelta(desired,self.yaw),-c.turnPerTick,c.turnPerTick));
        input.pitch=fxClamp(self.pitch+fxClamp(pitch-self.pitch,-c.turnPerTick,c.turnPerTick),Real::fromRatio(-24,100),Real::fromRatio(24,100));
        if(target&&!retreat&&!reload&&self.reloadUntil==0&&self.ammo>0&&tick>=self.switchUntil&&
           (weapon.automatic||(!self.fireHeld&&tick>=self.nextFire))&&tick-s.acquired>=c.reactionTicks&&(!drive||drive->fire)&&
           fxAbs(turnDelta(aimYaw,input.yaw))<=c.aimTolerance&&fxAbs(aimPitch-input.pitch)<=c.aimTolerance&&
           aimDistance<=weapon.range&&!friendlyInLine(self,characters,module,input.yaw,input.pitch,aimDistance+cfg.motor.radius))input.buttons|=actor::Fire;
    }
    const auto arrival=navigation?fxMin(navigation->config.cellSize/8,Real::fromRatio(1,10)):c.arrivalRadius;
    if(goal&&(self.pos-*goal).xz().length()>arrival){
        auto wish=fxNormalize(flat(*goal-self.pos));
        input.forward=int32_t((wish.dot(actor::direction(input.yaw,{}))*1000).floorInt());
        input.right=int32_t((wish.dot(actor::direction(input.yaw-Real::fromRatio(1,4),{}))*1000).floorInt());
    }else if(!drive&&target&&s.decision==ActorDecision::Engage){
        auto strafe=((tick/60+slot)%2)?c.strafe:-c.strafe;
        auto offset=actor::direction(input.yaw-Real::fromRatio(1,4),{})*Real::fromRatio(strafe,1000);
        if(clearPath(module.collision(),self.pos,self.pos+offset,cfg.motor.radius,cfg.motor.height))input.right=strafe;
    }
    input.forward=std::clamp(input.forward,-1000,1000);input.right=std::clamp(input.right,-1000,1000);
    if(self.health<=0){input.forward=input.right=0;input.buttons=0;s.target=0;s.targetLife=0;s.decision=ActorDecision::Idle;}
    state=s;return actor::command(slot,input);
}
}
