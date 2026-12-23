#pragma once
#include "CameraBehavior.h"
#include "engine/gameplay/ThirdPersonCamera.h"

namespace aiverse::render {
// LENS adapter. Target and obstacle query share the current view origin.
// Angles use turns like CameraLook, positive pitch looks up.
struct CameraShoulder {
    lib::gameplay::camera::BoomProfile profile{};
    lib::gameplay::camera::BoomState state{};
    bool enabled=false, left=false;
    void reset() { state={}; }
    static CameraShoulder from(const Json& block) {
        CameraShoulder result;
        result.enabled=block.getBool("enabled");
        result.left=block.getBool("left");
        auto& p=result.profile;
        p.distance=std::clamp(float(block["distance"].toDouble(p.distance)),0.1f,100.f);
        p.minDistance=std::clamp(float(block["minDistance"].toDouble(p.minDistance)),0.01f,p.distance);
        p.height=std::clamp(float(block["height"].toDouble(p.height)),-10.f,10.f);
        p.shoulder=std::clamp(float(block["offset"].toDouble(p.shoulder)),0.f,10.f);
        p.probeRadius=std::clamp(float(block["radius"].toDouble(p.probeRadius)),0.01f,2.f);
        p.pushOutResponse=std::clamp(float(block["pushOutResponse"].toDouble(p.pushOutResponse)),0.1f,100.f);
        p.pushOutDelay=std::clamp(float(block["pushOutDelay"].toDouble(p.pushOutDelay)),0.f,10.f);
        p.sideResponse=std::clamp(float(block["sideResponse"].toDouble(p.sideResponse)),0.f,100.f);
        p.fov=std::clamp(float(block["fov"].toDouble(p.fov)),5.f,120.f);
        return result;
    }
    // View-angle mode (actor host): the boom takes the player's view yaw / pitch (turns) directly.
    bool evaluate(float3 target,float yaw,float pitch,float dt,
                  const lib::gameplay::camera::SweepQuery& sweep,Camera& out) {
        namespace boom=lib::gameplay::camera;
        if(!enabled || !std::isfinite(dt) || dt<0)return false;
        const float heading=yaw*360.f;
        boom::BoomInput input;
        input.target={target.x,target.y,target.z};
        input.targetYaw=heading;
        input.lookYaw=state.initialized?boom::wrapDegrees(heading-state.yaw):0.f;
        input.lookPitch=-pitch*360.f-(state.initialized?state.pitch:10.f);
        input.dt=std::min(dt,1.f);
        return run(input,sweep,out);
    }
    // Heading mode (profile.headingResponse > 0): the boom trails the target's heading (turns); lookYaw / lookPitch
    // are this frame's look deltas in degrees (an orbit around the heading that returns after profile.recenterAfter).
    bool evaluateHeading(float3 target,float heading,float lookYaw,float lookPitch,bool moving,float dt,
                         const lib::gameplay::camera::SweepQuery& sweep,Camera& out) {
        namespace boom=lib::gameplay::camera;
        if(!enabled || !std::isfinite(dt) || dt<0 || !std::isfinite(lookYaw) || !std::isfinite(lookPitch))return false;
        boom::BoomInput input;
        input.target={target.x,target.y,target.z};
        input.targetYaw=heading*360.f;
        input.lookYaw=lookYaw;input.lookPitch=lookPitch;input.moving=moving;
        input.dt=std::min(dt,1.f);
        return run(input,sweep,out);
    }
private:
    bool run(lib::gameplay::camera::BoomInput& input,const lib::gameplay::camera::SweepQuery& sweep,Camera& out) {
        namespace boom=lib::gameplay::camera;
        // The boom uses +X for right. With a +Z viewing direction,
        // the LENS screen-right vector is -X.
        state.shoulderSign=left?1.f:-1.f;
        boom::BoomPose pose;
        bool blocked=false;
        float lastHit=profile.distance;
        const auto probe=[&](boom::V3 origin,boom::V3 dir,float distance,float radius) {
            if(!sweep)return distance;
            const float hit=sweep(origin,dir,distance,radius);
            if(!std::isfinite(hit) || hit<0) {blocked=true;return 0.f;}
            lastHit=hit;
            return hit;
        };
        if(!boom::updateBoom(state,profile,{},input,probe,pose) || blocked || lastHit<profile.minDistance)return false;
        const float3 eye{pose.eye.x,pose.eye.y,pose.eye.z};
        const auto f=boom::forwardFrom(state.yaw,state.pitch);
        out.usePose=false;
        out.distance=1;
        out.target=eye+float3{f.x,f.y,f.z};
        out.yaw=state.yaw*kCameraDeg+3.14159265359f;
        out.pitch=state.pitch*kCameraDeg;
        out.fovY=pose.fov*kCameraDeg;
        return true;
    }
public:
};
} // namespace aiverse::render
