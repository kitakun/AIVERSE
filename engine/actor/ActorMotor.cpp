#include "ActorModule.h"
#include "engine/mechanics/LocomotionMap.h"
#include "engine/core/FixedMath.h"

namespace aiverse::actor {
Vec3 direction(Real yaw,Real pitch) {
    auto cp=fxCosTurns(pitch);return {fxSinTurns(yaw)*cp,fxSinTurns(pitch),fxCosTurns(yaw)*cp};
}
namespace {
constexpr auto skin=Real::fromRatio(1,1000);
Vec3 slide(Vec3 center,Vec3 delta,Vec3 half,const world::SpatialWorld& world,bool& grounded) {
    for(int i=0;i<4&&delta.lengthSq() > Real{};++i) {
        auto hit=world.cast(center,delta,half);
        if(!hit.hit){center+=delta;break;}
        auto length=delta.length();
        auto fraction=fxMax(Real{},hit.fraction-(q16(length)?skin/length:Real{}));
        center+=delta*fraction;
        delta=delta*(1_fx-fraction);
        if(hit.normal.y>Real{})grounded=true;
        auto into=delta.dot(hit.normal);
        if(into>=Real{})break; // initial penetration is not a valid spawn
        delta=delta-hit.normal*into;
    }
    return center;
}
}
void moveBody(MotorBody& a,const Input& in,const MotorConfig& c,const world::SpatialWorld& w,Real dt,Real limit) {
    if(a.health<=0||a.vehicle||a.frozen)return;
    a.yaw=in.yaw;a.pitch=in.pitch;
    bool crouch=(in.buttons&Crouch)!=0;
    bool prone=(in.buttons&Prone)!=0||a.downed;
    if(a.prone&&!prone){auto b=bodyBounds(a.pos,stanceHeight(false,a.downed,a.crouched,c),c);b.min.y+=skin;if(w.blocked(b))prone=true;}
    a.prone=prone;
    if(a.crouched&&!crouch) {
        auto b=bodyBounds(a.pos,stanceHeight(a.prone,a.downed,false,c),c);b.min.y+=skin;
        if(w.blocked(b))crouch=true;
    }
    a.crouched=crouch;
    auto height=stanceHeight(a,c);
    Vec3 half{c.radius,height/2,c.radius},center=a.pos+Vec3{{},height/2,{}};
    auto forward=direction(in.yaw,{}),right=direction(in.yaw-Real::fromRatio(1,4),{});
    Vec3 wish=forward*Real::fromRatio(in.forward,1000)+right*Real::fromRatio(in.right,1000);
    auto length=wish.length();if(length>1_fx)wish=wish/length;
    auto speed=(a.prone||a.downed)?c.speed/4:crouch?c.speed/2:(in.buttons&Sprint)?c.sprintSpeed:c.speed;
    if(in.buttons&Aim)speed=speed/2;
    if(a.climbing){bool ground=false;auto end=slide(center,{{},Real::fromRatio(in.forward,1000)*c.speed*dt,{}},half,w,ground);a.pos=end-Vec3{{},height/2,{}};a.velocity={};return;}
    auto horizontal=wish*speed*dt;
    if((in.buttons&Jump)&&a.grounded&&!crouch&&!a.prone)a.velocity.y=c.jumpSpeed;
    a.velocity.y-=c.gravity*dt;
    bool ground=false;
    auto before=center;
    center=slide(center,{{},a.velocity.y*dt,{}},half,w,ground);
    if(center.y!=before.y+a.velocity.y*dt)a.velocity.y={};
    auto base=center;
    center=slide(center,horizontal,half,w,ground);
    // Step up only while supported, with ceiling and landing clearance.
    if((a.grounded||ground)&&c.stepHeight>Real{}&&(center-base-horizontal).lengthSq()>skin*skin) {
        Vec3 up{{},c.stepHeight,{}};
        if(!w.cast(base,up,half).hit) {
            bool steppedGround=false;
            auto stepped=slide(base+up,horizontal,half,w,steppedGround);
            auto down=w.cast(stepped,{{},-c.stepHeight-skin*2,{}},half);
            if(down.hit&&down.normal.y>Real{} && (stepped-base).xz().lengthSq()>(center-base).xz().lengthSq()) {
                stepped.y-=(c.stepHeight+skin*2)*down.fraction-skin;
                center=stepped;ground=true;
            }
        }
    }
    a.pos=center-Vec3{{},height/2,{}};
    a.pos.x=fxClamp(a.pos.x,-limit,limit);a.pos.z=fxClamp(a.pos.z,-limit,limit);
    a.pos.y=fxClamp(a.pos.y,-limit,limit);
    a.velocity.x=wish.x*speed;a.velocity.z=wish.z*speed;a.grounded=ground;
}
namespace {
// slide() with the support (normal.y > 0) and ceiling (normal.y < 0) normals the sweep touched.
Vec3 slideReport(Vec3 center,Vec3 delta,Vec3 half,const world::SpatialWorld& world,bool& grounded,Vec3& groundNormal,bool& ceiling) {
    for(int i=0;i<4&&delta.lengthSq() > Real{};++i) {
        auto hit=world.cast(center,delta,half);
        if(!hit.hit){center+=delta;break;}
        auto length=delta.length();
        auto fraction=fxMax(Real{},hit.fraction-(q16(length)?skin/length:Real{}));
        center+=delta*fraction;
        delta=delta*(1_fx-fraction);
        if(hit.normal.y>Real{}){grounded=true;groundNormal=hit.normal;}
        if(hit.normal.y<Real{})ceiling=true;
        auto into=delta.dot(hit.normal);
        if(into>=Real{})break;
        delta=delta-hit.normal*into;
    }
    return center;
}
}
void io(Archive& a,LocomotionBody& l){lib::mechanics::io(a,l.state);a(l.anchor,l.groundNormal,l.buttons,l.life,l.anchored,l.ceiling);}
bool valid(const LocomotionBody& l){
    auto inside=[](Vec3 v,Real m){return fxAbs(v.x)<=m&&fxAbs(v.y)<=m&&fxAbs(v.z)<=m;};
    return lib::mechanics::valid(l.state)&&inside(l.anchor,100000_fx)&&inside(l.groundNormal,2_fx)&&(l.buttons&~(kButtonBits|kRollingBit))==0&&
        l.anchored==(l.state.mode==lib::mechanics::LocomotionMode::Grapple);
}
void hashLocomotionBody(Hasher& h,const LocomotionBody& l){
    lib::mechanics::hashLocomotion(h,l.state);h.v3(l.anchor);h.v3(l.groundNormal);h.u32(l.buttons);h.u32(l.life);h.u32(uint32_t(l.anchored)|uint32_t(l.ceiling)<<1);
}
void moveBodyModes(MotorBody& a,LocomotionBody& l,const Input& in,const MotorConfig& c,const lib::mechanics::LocomotionModeConfig& modes,const world::SpatialWorld& w,Real dt,Real limit,const world::LocomotionMap* contacts) {
    using namespace lib::mechanics;
    if(a.health<=0||a.vehicle||a.frozen)return;
    if(l.life!=a.life){l=LocomotionBody{};l.life=a.life;}   // a new life starts a new locomotion state
    a.yaw=in.yaw;a.pitch=in.pitch;
    // Stance: the same rules as moveBody.
    bool crouch=(in.buttons&Crouch)!=0;
    bool prone=(in.buttons&Prone)!=0||a.downed;
    if(a.prone&&!prone){auto b=bodyBounds(a.pos,stanceHeight(false,a.downed,a.crouched,c),c);b.min.y+=skin;if(w.blocked(b))prone=true;}
    a.prone=prone;
    if(a.crouched&&!crouch){auto b=bodyBounds(a.pos,stanceHeight(a.prone,a.downed,false,c),c);b.min.y+=skin;if(w.blocked(b))crouch=true;}
    a.crouched=crouch;
    auto height=stanceHeight(a,c);
    Vec3 half{c.radius,height/2,c.radius},center=a.pos+Vec3{{},height/2,{}};
    auto forward=direction(in.yaw,{}),right=direction(in.yaw-Real::fromRatio(1,4),{});
    Vec3 wish=forward*Real::fromRatio(in.forward,1000)+right*Real::fromRatio(in.right,1000);
    auto length=wish.length();if(length>1_fx)wish=wish/length;
    auto speed=(a.prone||a.downed)?c.speed/4:crouch?c.speed/2:(in.buttons&Sprint)?c.sprintSpeed:c.speed;
    if(in.buttons&Aim)speed=speed/2;
    const uint32_t buttons=in.buttons,previous=l.buttons;l.buttons=buttons;
    if(a.climbing){bool ground=false;auto end=slide(center,{{},Real::fromRatio(in.forward,1000)*c.speed*dt,{}},half,w,ground);a.pos=end-Vec3{{},height/2,{}};a.velocity={};return;}
    // The motor's speed, jump and gravity drive the policy's ground/air core; the rest comes from rules `locomotion`.
    auto config=modes;config.motion.groundSpeed=config.motion.airSpeed=fxMin(speed,100_fx);config.motion.jumpSpeed=c.jumpSpeed;config.motion.gravity=c.gravity;
    LocomotionInput li;li.wish={wish.x,wish.z};li.facing={forward.x,forward.z};
    li.jumpPressed=(buttons&Jump)&&!crouch&&!a.prone&&!c.rollTicks;
    li.dashPressed=(buttons&Dash)&&!(previous&Dash);
    // Hook 23: a roll is a dash with its own numbers, chosen when it starts and remembered in kRollingBit.
    const bool rollPressed=c.rollTicks&&(buttons&Jump)&&!(previous&Jump)&&!a.prone;
    const bool asRoll=l.state.mode==LocomotionMode::Dash?(previous&kRollingBit)!=0:rollPressed;
    if(rollPressed)li.dashPressed=true;
    if(asRoll){config.dashEnabled=true;config.dashSpeed=c.rollSpeed;config.dashEndSpeed=fxMin(config.dashEndSpeed,c.rollSpeed);config.dashTicks=c.rollTicks;config.dashCooldownTicks=c.rollCooldownTicks;}
    li.jumpHeld=(buttons&Glide)!=0;
    auto& e=li.env;e.grounded=a.grounded;e.groundNormal=a.grounded?l.groundNormal:Vec3{Real{},1_fx,Real{}};e.ceiling=l.ceiling;
    if(contacts){
        contacts->sample(e,w,config,a.pos,c.radius);
        if(crouch&&l.state.mode!=LocomotionMode::Ledge)e.ledge=false;
        if(e.ledge){
            li.grabPressed=in.action==Action::Interact;
            li.dropPressed=crouch;
            // Leave clearance for fixed-point rounding on the rise before sweeping forward.
            if(l.state.mode==LocomotionMode::Ledge) e.ledgeHeight+=skin;
        }
        if(e.waterDepth>Real{}){
            li.vertical=crouch?-1_fx:(buttons&Jump)?1_fx:0_fx;
            if(l.state.mode==LocomotionMode::Swim)li.jumpPressed=li.jumpPressed&&!(previous&Jump);
        }
    }
    // Side walls: short probes along the wish and both sides of the horizontal velocity (wall slide / wall run).
    if(!a.grounded){
        const auto v=l.state.motion.velocity;Vec3 along{v.x,{},v.z};
        Vec3 probes[3]={Vec3{wish.x,{},wish.z},{},{}};
        if(along.lengthSq()>Real::fromRatio(1,100)){along=fxNormalize(along);probes[1]={along.z,{},Real{}-along.x};probes[2]={Real{}-along.z,{},along.x};}
        for(const auto& d:probes){
            if(d.lengthSq()<Real::fromRatio(1,100))continue;
            auto hit=w.cast(center,fxNormalize(d)*(c.radius/2),half);
            if(hit.hit&&fxAbs(hit.normal.y)<Real::fromRatio(1,2)){e.wallContact=true;e.wallId=int64_t(hit.id);e.contactNormal=fxNormalize(Vec3{hit.normal.x,{},hit.normal.z});break;}
        }
    }
    // Grapple: a press casts the view ray; while attached the stored point is reported every tick.
    if(l.anchored&&l.state.mode==LocomotionMode::Grapple){
        e.grappleAnchor=true;e.grappleOffset=l.anchor-center;li.grappleReleased=!(buttons&Grapple);
        if(e.grappleOffset==Vec3{})e.grappleOffset={Real{},fromQ16(1),Real{}};
    }else if((buttons&Grapple)&&!(previous&Grapple)&&modes.grappleEnabled&&modes.grappleMaxLength>Real{}){
        const auto eye=a.pos+Vec3{{},height*Real::fromRatio(9,10),{}},ray=direction(in.yaw,in.pitch)*modes.grappleMaxLength;
        auto hit=w.cast(eye,ray,{});
        if(hit.hit){
            const auto point=eye+ray*hit.fraction;
            if(point!=center){li.grapplePressed=true;e.grappleAnchor=true;e.grappleOffset=point-center;l.anchor=point;}
        }
    }
    const uint32_t tick=l.state.initialized?l.state.lastTick+1:1;
    auto result=stepLocomotion(config,l.state,li,tick,dt);
    if(!result){a.velocity={};return;}   // rejected report (out-of-range geometry): stand still, state untouched
    if(asRoll&&result->mode==LocomotionMode::Dash)l.buttons|=kRollingBit;
    l.anchored=result->mode==LocomotionMode::Grapple;
    if(!l.anchored)l.anchor={};
    // Sweep: vertical, then horizontal with the motor's step-up (same order as moveBody).
    auto v=result->velocity;bool ground=false,ceiling=false;Vec3 normal{Real{},1_fx,Real{}};
    auto before=center;
    center=slideReport(center,{{},v.y*dt,{}},half,w,ground,normal,ceiling);
    if(center.y!=before.y+v.y*dt)v.y={};
    auto base=center;auto horizontal=Vec3{v.x,{},v.z}*dt;
    center=slideReport(center,horizontal,half,w,ground,normal,ceiling);
    if((a.grounded||ground)&&c.stepHeight>Real{}&&(center-base-horizontal).lengthSq()>skin*skin) {
        Vec3 up{{},c.stepHeight,{}};
        if(!w.cast(base,up,half).hit) {
            bool steppedGround=false;
            auto stepped=slide(base+up,horizontal,half,w,steppedGround);
            auto down=w.cast(stepped,{{},-c.stepHeight-skin*2,{}},half);
            if(down.hit&&down.normal.y>Real{} && (stepped-base).xz().lengthSq()>(center-base).xz().lengthSq()) {
                stepped.y-=(c.stepHeight+skin*2)*down.fraction-skin;
                center=stepped;ground=true;normal=down.normal;
            }
        }
    }
    // The policy does not pull a grounded body down, so support is probed: a short downward cast keeps contact
    // (and snaps onto it) while the body is not rising.
    if(!ground&&v.y<=Real{}){
        const Real probe=Real::fromRatio(5,100);auto down=w.cast(center,{{},Real{}-probe,{}},half);
        if(down.hit&&down.normal.y>Real{}){center.y-=fxMax(Real{},probe*down.fraction-skin);ground=true;normal=down.normal;}
    }
    a.pos=center-Vec3{{},height/2,{}};
    a.pos.x=fxClamp(a.pos.x,-limit,limit);a.pos.z=fxClamp(a.pos.z,-limit,limit);a.pos.y=fxClamp(a.pos.y,-limit,limit);
    a.velocity=v;a.grounded=ground;l.groundNormal=ground?normal:Vec3{Real{},1_fx,Real{}};l.ceiling=ceiling&&v.y==Real{};
}
Command command(uint8_t slot,const Input& i) {
    Command c;c.type=kInputCommand;c.player=slot;c.seq=i.sequence;
    c.args={i.forward,i.right,q16(i.yaw),q16(i.pitch),int64_t(i.buttons),int64_t(i.viewTick),int64_t(i.action),int64_t(i.argument)};return c;
}
bool decodeInput(const Command& c,Input& out) {
    if(c.type!=kInputCommand||c.args.size()!=8||!c.units.empty()||c.target.valid())return false;
    const auto& a=c.args;
    if(a[0]<-1000||a[0]>1000||a[1]<-1000||a[1]>1000||a[2]<0||a[2]>=kQ16One ||
       a[3]<-kQ16One/4+64||a[3]>kQ16One/4-64||a[4]<0||(a[4]&~int64_t(kButtonBits))!=0||((a[4]&224)>>5)>4||a[5]<0||a[5]>UINT32_MAX||a[6]<0||(a[6]>int64_t(Action::Vault)&&a[6]!=int64_t(Action::Extension))||a[7]<0||a[7]>UINT32_MAX)return false;
    out={int32_t(a[0]),int32_t(a[1]),fromQ16(a[2]),fromQ16(a[3]),uint32_t(a[4]),uint32_t(a[5]),c.seq,Action(a[6]),uint32_t(a[7])};return true;
}
void io(Archive& a,Input& i){a(i.forward,i.right,i.yaw,i.pitch,i.buttons,i.viewTick,i.sequence,i.action,i.argument);}
void io(Archive& a,CharacterSnapshot& p) {
    a(p.slot,p.team,p.pos,p.velocity,p.yaw,p.pitch,p.health,p.ammo,p.reserve,p.kills,p.reloadUntil,p.nextFire,p.respawnAt,
      p.lastInputTick,p.lastSequence,p.life,p.weaponIndex,p.storedAmmo,p.storedReserve,p.shots,p.hits,p.switchUntil,p.fireHeld,p.grounded,p.crouched,p.input,p.armor,p.money,p.owned,p.attachments,p.recoil,p.aiming,p.prone,p.downed,p.climbing,p.frozen,p.bleedUntil,p.blindUntil,p.vehicle,p.lastDamage,p.activeAction,p.actionUntil,p.actionTarget,p.actionOrigin,p.bag);
}
void ioMelee(Archive& a,CharacterSnapshot& p) {
    a(p.melee.attack,p.melee.queued,p.melee.started,p.melee.queuedAt,p.melee.lastTick,p.melee.initialized,p.melee.hitTargets,
      p.parryUntil,p.staggerUntil,p.lockTarget,p.blockHeld,p.meleeHasTip,p.meleeTip);
}
}
