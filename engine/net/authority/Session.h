#pragma once
#include "engine/net/Conn.h"
#include "engine/actor/ActorModule.h"
#include "engine/core/SnapshotDelta.h"
#include <deque>
#include <filesystem>
#include <array>
#include <map>
#include <optional>

namespace aiverse::actor { class ActorPersistentSession; }

namespace aiverse::net::authority {
constexpr uint32_t kProtocol=6;   // 6: RaceView in snapshots
uint64_t contentId(const Json& rules,const Json& map);
// Only the visible pose travels to other players. Contact points, control
// input and the complete mode machine remain private to the owning player.
enum class TraversalPose : uint8_t { None, WallRun, Grapple, Roll, Dash };
struct Snapshot {
    uint32_t tick=0,ack=0;uint8_t localSlot=0;int32_t winner=0;
    std::vector<actor::CharacterSnapshot> characters;
    std::vector<actor::Projectile> projectiles;std::vector<actor::Loot> loot;std::vector<actor::Vehicle> vehicles;actor::RoundState match;uint32_t round=1;
    actor::LastStandingView lastStanding;
    lib::systems::GearLoadout gear;   // own gear (fps.gear)
    lib::mechanics::RaceView race;        // own race standing (map "race")
    std::array<TraversalPose,201> traversal{}; // indexed by visible character slot
    std::string locomotion;               // own actor::LocomotionBody bytes (rules `locomotion`), empty otherwise
    std::string extTable;                 // actor extensions (ActorExtension.h): box / nav-region table record, empty without an extension
    std::map<uint32_t,std::string> extRecords;   // extension sub-records (extension index << 16 | id) -> version byte + bytes
};
Bytes encodeSnapshot(const Snapshot& snapshot);
bool decodeSnapshot(const Bytes&,Snapshot& out);
// Snapshot <-> stable records (0 = globals, kind << 28 | id: characters by slot, projectiles / loot / vehicles by id)
// for snapshot-delta. Servers send deltas against the newest snapshot the client acknowledged (its input viewTick).
lib::delta::RecordSet snapshotRecords(const Snapshot& snapshot);
bool recordsSnapshot(const lib::delta::RecordSet& records,Snapshot& out);
struct SnapshotStats{uint64_t packets=0,bytes=0,fullBytes=0,fullPackets=0;};
// Conn binding is the identity boundary: a client never sends a player slot or position.
// Production hosts must authenticate/admit the connection before attach().
class Server {
public:
    Server(const Json& rules,const Json& map,uint64_t seed=1,world::AssetReader reader={});
    ~Server();
    // Enable before attaching any connection; create and resume are explicit.
    bool enablePersistence(const std::filesystem::path& directory,const std::array<uint8_t,16>& uuid,
                           bool resume,size_t budget=64u*1024u*1024u,bool async=false);
    enum class RecoveryStatus { Idle, Loading, Ready, Cancelled, Failed, Busy };
    struct RecoveryProgress {std::string phase;uint64_t checkpointBytes=0,checkpointTotal=0,walBytes=0,frames=0,sequence=0;};
    RecoveryStatus beginPersistenceRecovery(const std::filesystem::path& directory,
        const std::array<uint8_t,16>& uuid,size_t budget=64u*1024u*1024u,bool async=false);
    RecoveryStatus pollPersistenceRecovery();
    RecoveryProgress persistenceRecoveryProgress()const;
    void cancelPersistenceRecovery();
    // Required startup gate for persistent streamed worlds. No ticks or
    // peers before the restored positions' collision/navigation are ready.
    bool pollPersistenceContent();
    const std::string& persistenceContentError()const{return persistenceContentError_;}
    bool persistenceFailed()const{return persistenceFailed_;}
    bool checkpointWorld(uint64_t retainRevisions=65536);
    bool pollWorldCheckpoint();
    bool persistencePending()const;
    uint32_t finalizedTick()const;
    bool attach(uint8_t slot,std::unique_ptr<Conn> connection);
    void poll(uint64_t now);
    bool step();
    void broadcast();
    Simulation& simulation(){return simulation_;}
    actor::ActorHost& module(){return actor::host(simulation_);}
    bool occupied(uint8_t slot) const;
    uint64_t rejected()const{return rejected_;}
    const SnapshotStats& snapshotStats()const{return stats_;}
private:
    struct Peer { uint8_t slot=0;std::unique_ptr<Conn> conn;std::deque<actor::Input> inputs;uint32_t lastReceived=0;bool ready=false;uint64_t born=0;lib::delta::DeltaSender delta;uint32_t sentExtTable=0; };
    actor::ActorExtensionTable extTable_;std::string extTableBytes_;uint32_t extTableSerial_=0;   // hook 30b: the last table broadcast; peers remember its serial
    Simulation simulation_;
    uint64_t content_=0,rejected_=0;
    SnapshotStats stats_;
    std::vector<Peer> peers_;
    std::unique_ptr<actor::ActorPersistentSession> persistence_;
    std::string persistenceIdentity_,persistenceContentError_;
    std::optional<world::WorldAssets> persistenceAssets_;
    world::AssetReader persistenceReader_;
    bool contentPending_=false;
    bool verifyPersistenceContent();
    void failPersistenceContent(std::string);
    bool persistenceFailed_=false,inputsStaged_=false,persistenceSupported_=false,publishingFinalized_=false,recoveringPersistence_=false;
};
class Client {
public:
    Client(const Json& rules,const Json& map,std::unique_ptr<Conn> connection,world::AssetReader reader={});
    void updateStreaming();
    const world::AsyncChunkStream::Status* streamingStatus()const{return streamedCollision_?&streamedCollision_->status():nullptr;}
    void poll(uint64_t now);
    bool submit(actor::Input input);
    void setPace(int32_t pace){pace_=std::clamp(pace,0,1000);}   // hook 46: of the local player
    const Snapshot& snapshot()const{return latest_;}
    const actor::CharacterSnapshot& predicted()const{return predicted_;}
    // Predicted locomotion mode state (rules `locomotion`); default-constructed without it.
    const actor::LocomotionBody& predictedLocomotion()const{return predictedLocomotion_;}
    // Actor extensions (hook 3). collision() is what prediction runs against: the map's plus the server's extension boxes.
    const world::SpatialWorld& collision()const{return collision_;}
    const actor::ActorExtensionTable& extensionTable()const{return extTable_;}
    uint32_t extensionTableVersion()const{return extTableVersion_;}   // grows whenever the applied table changed
    // Extension sub-records that arrived or changed since the last call (full table on join), oldest first.
    struct ExtensionRecord{std::string extension;uint16_t id=0;std::string bytes;uint32_t tick=0;};
    std::vector<ExtensionRecord> takeExtensionRecords(){return std::exchange(extInbox_,{});}
    const std::map<uint32_t,std::string>& extensionRecords()const{return extSeen_;}   // latest bytes per (extension index << 16 | id)
    bool ready()const{return ready_;}
    bool connected()const{return conn_->state()!=ConnState::Closed;}
    void disconnect(){conn_->close();}   // leave the session (pause menu, hook 19); connected() turns false
    uint32_t nextSequence()const{return sequence_+1;}
    size_t pending()const{return pending_.size();}
    uint64_t refusedSnapshots()const{return refusedSnapshots_;}   // did not decode or validate
private:
    actor::Config config_;
    uint64_t refusedSnapshots_=0;
    world::SpatialWorld collision_;
    std::shared_ptr<const world::LocomotionMap> locomotionMap_;
    std::unique_ptr<Conn> conn_;
    Snapshot latest_;
    int32_t pace_=1000;
    actor::CharacterSnapshot predicted_;
    actor::LocomotionBody predictedLocomotion_;
    std::deque<actor::Input> pending_;
    uint32_t sequence_=0;
    bool ready_=false,sentHello_=false;
    uint64_t content_=0;
    lib::delta::DeltaReceiver delta_;
    std::unique_ptr<world::CollisionStream> streamedCollision_;
    std::vector<std::string> extNames_;actor::ActorExtensionTable extTable_,incomingExtTable_;bool incomingExtChanged_=false;uint32_t extTableVersion_=0;   // incoming: the last ExtensionTable message
    std::map<uint32_t,std::string> extSeen_;std::vector<ExtensionRecord> extInbox_;
    void applyExtensions();
    void predict(const actor::Input&);
};
}
