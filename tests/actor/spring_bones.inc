// Spring bones: rest in the animated pose, lag behind the body, keep bone lengths, settle, survive teleports and skipped poses,
// and behave alike at 30 and 144 frames a second.
#include "engine/animation/SpringBones.h"
void springBones() {
    using namespace aiverse::lib::animation;
    using render::float3; using render::mat4;
    render::Model model;
    for(int i=0;i<4;++i){render::Node n;n.name="b"+std::to_string(i);n.parent=i-1;if(i<3)n.children={i+1};model.nodes.push_back(n);}
    std::vector<mat4> pose;for(int i=0;i<4;++i)pose.push_back(mat4::translate({0,1.6f-0.1f*float(i),0}));
    const auto at=[](const mat4& m){return float3{m.at(0,3),m.at(1,3),m.at(2,3)};};
    const auto close=[](float3 a,float3 b,float e){return render::length(a-b)<e;};
    const auto chain=compileSpringBones(model,Json::parse(R"({"bone":"b0","inert":0.8})"));
    CHECK(chain.bones.size()==4&&chain.bones[3].parent==2);
    bool threw=false;try{compileSpringBones(model,Json::parse(R"({"bone":"none"})"));}catch(const std::invalid_argument&){threw=true;}CHECK(threw);
    // Runs along +x at 5 m/s for `run` seconds, then stands; returns the tip's lag at the end of the run and after `rest` seconds.
    const auto play=[&](const SpringBoneChain& c,float fps,size_t node){
        SpringBoneState s;float x=0;std::pair<float,float> lag;const float dt=1/fps;
        for(int f=0;f<int(5*fps);++f){
            if(f<int(fps))x+=5*dt;
            const auto world=mat4::translate({x,0,0});auto m=pose;updateSpringBones(c,s,world,m,dt);
            if(!c.floats)for(int i=1;i<4;++i)CHECK(std::abs(render::length(at(m[size_t(i)])-at(m[size_t(i-1)]))-0.1f)<1e-3f);
            if(f==int(fps)-1)lag.first=at(m[node]).x;
            if(f==int(5*fps)-1)lag.second=at(m[node]).x;
        }
        return lag;
    };
    const auto slow=play(chain,30,3),fast=play(chain,144,3);
    CHECK(slow.first<-0.05f&&fast.first<-0.05f&&std::abs(slow.first-fast.first)<0.03f);
    CHECK(std::abs(slow.second)<0.02f&&std::abs(fast.second)<0.02f);
    const auto hover=compileSpringBones(model,Json::parse(R"({"bone":"b3","float":true,"reach":0.1})"));
    const auto drift=play(hover,60,3);CHECK(drift.first<-0.01f&&drift.first>-0.101f&&std::abs(drift.second)<0.01f);
    const auto loose=compileSpringBones(model,Json::parse(R"({"bone":"b2","float":true,"reach":0.1,"slide":0,"lean":3})"));
    CHECK(std::abs(play(loose,60,2).first)<1e-3f&&play(loose,60,3).first>0.01f);   // stays put, what hangs below swings
    const auto scalp=compileSpringBones(model,Json::parse(R"({"bone":"b0","rootTurn":0})"));
    {SpringBoneState s;std::vector<mat4> m;for(int f=0;f<40;++f){m=pose;updateSpringBones(scalp,s,mat4::translate({float(f)*0.08f,0,0}),m,1/60.f);}
     CHECK(close(m[0].transformDir({0,1,0}),{0,1,0},1e-4f)&&at(m[3]).x<-0.03f);}
    // "stretch": a bone gives way along its own direction, up and down on a hanging chain, and comes back.
    const auto rubber=compileSpringBones(model,Json::parse(R"({"bone":"b0","stretch":0.5,"inert":0.3})"));
    {SpringBoneState s;std::vector<mat4> m;const auto length=[&]{return render::length(at(m[1])-at(m[0]));};
     for(int f=0;f<20;++f){m=pose;updateSpringBones(rubber,s,mat4::translate({0,float(f)*0.05f,0}),m,1/60.f);}
     CHECK(length()>0.105f);
     for(int f=0;f<240;++f){m=pose;updateSpringBones(rubber,s,mat4::translate({0,0.95f,0}),m,1/60.f);}
     CHECK(std::abs(length()-0.1f)<2e-3f);}
    // "keepOut": swinging down onto the head (its middle at b0) stops there; without it the chain folds over it.
    {float least[2];int k=0;for(const char* def:{R"({"bone":"b1","inert":0,"stiffness":0})",R"({"bone":"b1","inert":0,"stiffness":0,"center":[0,0.1,0],"keepOut":0.95})"}) {
        const auto hair=compileSpringBones(model,Json::parse(def));SpringBoneState s;std::vector<mat4> m;least[k]=1;
        for(int f=0;f<30;++f){m=pose;updateSpringBones(hair,s,mat4::translate({float(f)*0.05f,float(f)*-0.08f,0}),m,1/60.f);least[k]=std::min(least[k],render::length(at(m[3])-float3{0,1.7f,0}));}
        ++k;}
     CHECK(least[0]<0.3f&&least[1]>0.4f*0.95f-1e-3f);}
    // Standing still changes nothing; a teleport does not whip the hair; a pose that was not refreshed is not bent twice.
    SpringBoneState s;auto m=pose;
    for(int i=0;i<30;++i){m=pose;updateSpringBones(chain,s,mat4::translate({0,0,0}),m,1/60.f);}
    for(size_t i=0;i<4;++i)CHECK(close(at(m[i]),at(pose[i]),1e-3f));
    m=pose;updateSpringBones(chain,s,mat4::translate({500,0,0}),m,1/60.f);
    for(size_t i=0;i<4;++i)CHECK(close(at(m[i]),at(pose[i]),1e-2f));
    for(int i=0;i<120;++i)updateSpringBones(chain,s,mat4::translate({500,0,0}),m,1/60.f);
    for(size_t i=0;i<4;++i)CHECK(close(at(m[i]),at(pose[i]),1e-2f));
}
