// A hosted game on a web server (hook 33): the host connects outwards, tells the server about the game and gets a connection for every
// player who joins there. The server only copies messages; the game stays the authority. Protocol: JSON messages on one WebSocket
// (register, state, ship, live; the server answers registered, refused and join {token}), then one WebSocket per player at
// /relay/host/<token> that carries the game's own messages.
#pragma once
#include "engine/net/Conn.h"
#include <functional>
#include <optional>

namespace aiverse::net {
class OnlineHost {
public:
    struct Options {
        std::string server;                 // "wss://name" or "ws://localhost:5080", without a path
        std::string name="SpaceDudes",dataHash;
        int maxPlayers=4,mapIndex=0;
        bool listed=true,liveMap=true;
    };
    struct Report {
        std::string phase="Lobby",place;    // place: what the list shows ("Mining rig"), empty: none
        int players=0;
        uint32_t placeId=0;                 // changes with the place; 0: none
        std::string plan,live;              // JSON objects for the live map
    };
    explicit OnlineHost(Options options):options_(std::move(options)) {}
    // Every frame. `report` is only called when something is due; its argument: the plan is wanted as well.
    void update(uint64_t now,const std::function<Report(bool plan)>& report);
    std::vector<std::unique_ptr<Conn>> poll(uint64_t now);   // players who arrived through the server
    const std::string& status() const {return status_;}      // for the log and the HUD; empty: nothing to say
private:
    void read(uint64_t now);
    void say(std::string text);
    Options options_;
    std::unique_ptr<Conn> control_;
    std::vector<std::pair<std::unique_ptr<Conn>,uint64_t>> arriving_;   // and when to give up
    bool registered_=false,refused_=false;
    uint64_t retryAt_=0,stateAt_=0,liveAt_=0;
    uint32_t sentPlace_=0;
    std::string sentState_,status_;
};
}
