#include "engine/net/OnlineHost.h"
#include "engine/data/Json.h"
#include <algorithm>
#include <cstdio>

namespace aiverse::net {
namespace {
constexpr uint64_t kRetryMs=5000,kStateMs=5000,kLiveMs=250,kArriveMs=10000;
std::string jsonText(const std::string& text) {
    std::string out="\"";
    for(const char c:text){
        if(c=='"'||c=='\\'){out+='\\';out+=c;}
        else if(uint8_t(c)<0x20)out+=' ';
        else out+=c;
    }
    return out+"\"";
}
Bytes bytes(const std::string& text){return Bytes(text.begin(),text.end());}
}
void OnlineHost::say(std::string text) {
    if(text==status_)return;
    status_=std::move(text);std::fprintf(stderr,"[online] %s\n",status_.c_str());
}
void OnlineHost::read(uint64_t now) {
    Bytes message;
    while(control_&&control_->recv(message)){
        try{
            const Json json=Json::parse(std::string(message.begin(),message.end()));
            const std::string type=json["type"].str();
            if(type=="registered"){registered_=true;stateAt_=liveAt_=0;sentPlace_=0;sentState_.clear();say("listed as "+json["id"].str());}
            else if(type=="refused"){refused_=true;say("the server refuses the game: "+json["reason"].str());}
            else if(type=="join"){
                const std::string token=json["token"].str();
                if(token.empty()||token.size()>64||token.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789")!=std::string::npos||arriving_.size()>=16)continue;
                if(auto conn=connectTo(options_.server+"/relay/host/"+token))arriving_.emplace_back(std::move(conn),now+kArriveMs);
            }
        }catch(const std::exception&){}   // not our protocol: ignored
    }
}
void OnlineHost::update(uint64_t now,const std::function<Report(bool)>& report) {
    if(refused_)return;
    if(!control_){
        if(now<retryAt_)return;
        control_=connectTo(options_.server+"/host");
        if(!control_){refused_=true;say("bad server address "+options_.server);return;}
        registered_=false;
        control_->send(bytes("{\"type\":\"register\",\"name\":"+jsonText(options_.name)+",\"dataHash\":"+jsonText(options_.dataHash)+",\"mapIndex\":"+std::to_string(options_.mapIndex)+
            ",\"maxPlayers\":"+std::to_string(options_.maxPlayers)+",\"listed\":"+(options_.listed?"true":"false")+",\"liveMap\":"+(options_.liveMap?"true":"false")+"}"));
    }
    control_->update(now);read(now);
    if(control_->state()==ConnState::Closed){
        control_.reset();registered_=false;retryAt_=now+kRetryMs;
        if(!refused_)say("no connection to "+options_.server+", trying again");
        return;
    }
    if(!registered_||now<liveAt_)return;
    liveAt_=now+kLiveMs;
    Report r=report(false);
    if(options_.liveMap&&r.placeId!=sentPlace_&&r.placeId!=0)r=report(true);
    const std::string state="{\"type\":\"state\",\"phase\":"+jsonText(r.phase)+(r.place.empty()?"":",\"ship\":"+jsonText(r.place))+",\"players\":"+std::to_string(r.players)+"}";
    if(state!=sentState_||now>=stateAt_){control_->send(bytes(state));sentState_=state;stateAt_=now+kStateMs;}
    if(!options_.liveMap){return;}
    if(r.placeId!=sentPlace_){
        if(r.placeId!=0)control_->send(bytes("{\"type\":\"ship\",\"data\":"+r.plan+"}"));
        sentPlace_=r.placeId;
    }
    if(r.placeId!=0)control_->sendLatest(bytes("{\"type\":\"live\",\"data\":"+r.live+"}"));
}
std::vector<std::unique_ptr<Conn>> OnlineHost::poll(uint64_t now) {
    std::vector<std::unique_ptr<Conn>> ready;
    for(auto& [conn,until]:arriving_){
        conn->update(now);
        if(conn->state()==ConnState::Connected)ready.push_back(std::move(conn));
        else if(now>until)conn->close();
    }
    std::erase_if(arriving_,[](const auto& a){return !a.first||a.first->state()==ConnState::Closed;});
    return ready;
}
}
