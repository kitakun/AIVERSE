// Hosting online (hook 33), shared by the client that hosts and the dedicated server: the arguments, and what the web server is told.
#pragma once
#include "engine/actor/ActorModule.h"
#include "engine/actor/Project.h"
#include "engine/net/OnlineHost.h"
#include "engine/net/authority/Session.h"
#include <cstdio>
#include <optional>

namespace aiverse::actor {
// The same rules on both sides: only then can a browser join. The map is compared when it connects.
inline std::string projectDataHash(const Project& project) {
    uint64_t hash=14695981039346656037ull;
    for(const char c:project.rules.dump(0))hash=(hash^uint8_t(c))*1099511628211ull;
    char text[17];std::snprintf(text,sizeof text,"%016llx",static_cast<unsigned long long>(hash));return text;
}
// --online URL ("off": never), --online-name TEXT, --online-unlisted, --online-no-map. Without --online: game.json "online": {"server"}.
struct OnlineArgs {
    std::string server,name;bool unlisted=false,noMap=false;
    bool asked() const {return !server.empty()&&server!="off";}
    bool read(int argc,char** argv,int& i) {
        const std::string arg=argv[i];
        if(arg=="--online"&&i+1<argc)server=argv[++i];
        else if(arg=="--online-name"&&i+1<argc)name=argv[++i];
        else if(arg=="--online-unlisted")unlisted=true;
        else if(arg=="--online-no-map")noMap=true;
        else return false;
        return true;
    }
    std::optional<net::OnlineHost::Options> options(const Project& project,size_t mapIndex) const {
        const Json& set=project.manifest["online"];
        net::OnlineHost::Options o;
        o.server=server.empty()?set.getStr("server"):server;
        if(o.server.empty()||o.server=="off")return {};
        while(o.server.back()=='/')o.server.pop_back();
        o.name=!name.empty()?name:set.getStr("name",project.manifest.getStr("title","A game"));
        o.dataHash=projectDataHash(project);o.mapIndex=int(mapIndex);
        o.listed=!unlisted&&set.getBool("listed",true);o.liveMap=!noMap&&set.getBool("liveMap",true);
        o.maxPlayers=0;
        for(const Json& player:project.map["players"].items())o.maxPlayers+=player.getBool("bot",false)?0:1;
        return o;
    }
};
inline std::string jsonObject(const std::map<std::string,std::string>& values) {
    std::string out="{";
    for(const auto& [name,value]:values){if(out.size()>1)out+=',';out+='"'+name+"\":"+value;}
    return out+"}";
}
inline void updateOnline(net::OnlineHost& online,net::authority::Server& server,const Json& map,uint64_t now) {
    online.update(now,[&](bool plan){
        const ActorOnlineReport told=server.module().onlineReport(server.simulation(),plan);
        net::OnlineHost::Report r;
        r.phase=told.phase;r.place=told.place;r.placeId=told.placeId;r.live=jsonObject(told.live);
        if(plan)r.plan=jsonObject(told.plan);
        for(size_t i=1;i<=map["players"].size();++i)r.players+=!map["players"][i-1].getBool("bot",false)&&server.occupied(uint8_t(i))?1:0;
        return r;
    });
}
}
