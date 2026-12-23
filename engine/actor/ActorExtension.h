#pragma once
// Actor host extension hooks (private fork, branch spacedudes/actor-hooks).
//
// A project registers stateless ActorExtension records (static initialisation, ActorExtensionRegistrar). The actor host
// runs every extension whose wants(rules,map) is true, in ascending name order (hook 27: an extension may ask to run after others):
//   setup  once, after map colliders and generated buildings exist and before spawns, bots and navmeshes are built
//   tick   once per authoritative tick, after the "actor" system, at the tick boundary (no actor system is iterating)
//   onCommand  player commands (hook 4, below), delivered at the same tick boundary just before every extension's tick
// Extension state is ECS data: a World resource (or components) owned by the extension. The host takes part in
// hashState / serializeState / rollback by calling the extension's hashState / save / load. Collision changed through
// the context lives in the World resource ActorExtensionBoxes (hashed, saved, rolled back with the World); the host's
// SpatialWorld is derived from it and re-synchronised after every state restore, so rollback and save/load stay exact.
// Nothing here is active when no extension wants the map: bytes, hashes and systems are those of the unextended host.
#include "engine/sim/Simulation.h"
#include "engine/mechanics/world/SpatialWorld.h"
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <memory>
#include <optional>
#include <vector>
namespace aiverse::actor {
class ActorHost;
struct Config;
// Collider ids of extension boxes (map colliders < 0x40000000, buildings 0x40000000.., rotated triangles 0x50000000..).
constexpr uint32_t kExtensionColliderBase=0x60000000,kExtensionColliderEnd=0x70000000;
// World resource, present only on maps with an active extension: the static boxes the extensions added and their ids.
// A nav region declared (or removed) at tick time lives in the same resource; regions declared in setup are not state (setup
// is re-run on every host) and keep their ids 1..N, tick-time ids continue from N+1 and are never reused.
struct ActorExtensionRegion { world::Bounds bounds;Vec3 door{}; };
// Hook 30: a volume with its own gravity (rules.actor.motor.gravity * scale). Characters inside it (feet), shells and grenades use it;
// the client gets it with the box table and predicts with the same numbers. Overlapping zones: the lowest id wins.
struct ActorGravityZone { world::Bounds bounds;Real scale=1_fx; };
Real gravityScaleAt(const std::map<uint32_t,ActorGravityZone>& zones,Vec3 pos);
// Hook 27: how project extensions read the project's files (one file per item, room or behaviour, loaded when first needed).
// Whoever builds a Simulation sets this World resource before Simulation::setup; the host takes it from there. Not state.
struct ActorProjectFiles { std::function<bool(const std::string& path,std::string& out)> read; };
void provideProjectFiles(Simulation& sim,std::function<bool(const std::string&,std::string&)> read);
// Hook 28: one shot, pellet or flight step of a projectile (from != to), or an explosion (radius > 0, from == to).
struct ActorShot { uint8_t source=0;Vec3 from{},to{};int32_t damage=0;Real radius{}; };
struct ActorExtensionBoxes {
    std::map<uint32_t,world::Bounds> boxes;
    uint32_t next=kExtensionColliderBase;   // ids are never reused
    uint32_t regionsDeclared=0;             // tick-time regions ever declared (0: nothing below is hashed or saved beyond a zero)
    std::map<uint32_t,ActorExtensionRegion> regions;
    std::map<uint32_t,ActorGravityZone> gravity;   // hook 30; empty: not hashed
};
// What an extension may do. Setup and tick share the type; config is setup-only, rng is tick-only (see below).
class ActorExtensionContext {
public:
    Simulation& sim;
    const Json& rules;
    const Json& map;
    bool setupPhase() const { return setup_; }
    uint32_t tick() const;
    // Tick phase only: the simulation RNG (saved, hashed, rolled back). In the setup phase this throws: the client re-runs
    // setup in a private Simulation with its own seed, so setup geometry must come from rules/map data (a seed in the
    // extension's map block), never from the sim RNG.
    Random& rng();
    const world::SpatialWorld& collision() const;
    // Setup only: the parsed actor rules, to switch on opt-in host features for the map (for example `bots`).
    Config& config();
    // Static axis-aligned box in the extension id range; returns its collider id, 0 when invalid or out of ids.
    uint32_t addBox(world::Bounds bounds);
    bool removeBox(uint32_t id);   // false when `id` is not an extension box
    // A navmesh region like a generated building's: library bots standing in `bounds` get a navmesh built from the collision
    // and leave through `door` (a point just outside the entrance) when their goal lies outside the bounds. Setup or tick;
    // returns the region id, 0 when invalid (bounds must be ordered, inside the world limit and within the navmesh cell budget).
    // Tick-time regions are World state (hashed, saved, rolled back). Navmeshes are rebuilt once, at the end of the extension
    // tick, after any number of boxes / regions changed.
    uint32_t declareNavRegion(world::Bounds bounds,Vec3 door);
    bool removeNavRegion(uint32_t id);   // tick-declared regions only; false for a setup region or an unknown id
    // Hook 7: a loot object holding a project item (id 300..399 declared in rules.actor.items; count 1..20). Returns the loot id
    // (ascending, never reused), 0 when refused: unknown or out-of-range item, bad count, position outside the world limit, loot
    // limit reached. Tick: the object exists at once and is World state (hashed, saved, rolled back, replicated like map loot).
    // Setup: spawned after the map's own loot, in call order; the id is not known yet, so the return value is only nonzero/zero
    // (1 on success) and removeLoot cannot name it. The host's extension system already declares write access to Loot.
    uint32_t spawnLoot(Vec3 pos,int32_t itemId,int32_t count=1);
    bool removeLoot(uint32_t id);   // tick only; false for an unknown id (loot someone picked up is gone)
    // Hook 5: what the engine's bot perception knows (tick phase, inside `botGoal`; false in setup, without `bots`, or for a bad slot).
    // botSees: `slot` is alive, `other` is alive, within the bot's sightRange and nothing solid is between eye and centre (collision,
    // including extension boxes); no field-of-view cone and no team test. botPathBlocked: the bot's last navigation request found no path
    // (BotMemory decision Blocked, so the answer is saved and rolled back with the bot).
    bool botSees(uint8_t slot,uint8_t other) const;
    bool botPathBlocked(uint8_t slot) const;
    // Hook 27: a project file (path relative to the project folder). False when it does not exist or the host has no reader (tests).
    // Its bytes must not decide anything the server and client do not already agree on: list its hash in the rules (they are compared
    // when a client connects) and check it. Meant for setup and quiet moments, not for every tick.
    bool readFile(const std::string& path,std::string& out) const;
    // Hook 28, tick only: damage like a hit from slot "source" (0: nobody): armour, death, kill credit and events included.
    // False in setup, for a bad slot or a dead target. The extension must declare the write access.
    bool damage(uint8_t source,uint8_t target,int32_t amount);
    // Hook 30: sets (scale != 1) or removes (scale == 1) the gravity zone "id"; scale 0.05..4. Setup or tick; World state.
    bool setGravityZone(uint32_t id,world::Bounds bounds,Real scale);
private:
    friend class ActorHost;
    ActorExtensionContext(ActorHost& host,Simulation& s,const Json& r,const Json& m,bool setup):sim(s),rules(r),map(m),host_(host),setup_(setup) {}
    ActorHost& host_;
    bool setup_;
};
using ActorSetupContext=ActorExtensionContext;
using ActorTickContext=ActorExtensionContext;
// Replication to clients (hook 3). Every sub-record is {uint16 id, bytes}; the engine prefixes one version byte
// (kExtensionRecordVersion) and the snapshot-delta layer resends it only when its bytes changed since the client's
// acknowledged snapshot (the whole table on join). Written per receiving player (`slot`), usually the same bytes for all.
constexpr uint8_t kExtensionRecordVersion=1;
constexpr size_t kExtensionRecordMax=60000;   // bytes per sub-record (the delta layer caps a record at 64 KiB)
struct ActorRecordSink {
    uint8_t slot=0;                                  // the receiving player
    bool put(uint16_t id,std::string_view bytes);    // false (and nothing stored) when too large; a repeated id replaces
    std::map<uint16_t,std::string> records;
};
// A nav region an extension declared in setup (replicated so a late joiner and tools see the same regions the server has).
struct ActorExtensionNav { world::Bounds bounds;Vec3 door{}; };
// Decoded extension collision record: the box table, and the nav regions.
struct ActorExtensionTable {
    std::map<uint32_t,world::Bounds> boxes;uint32_t next=kExtensionColliderBase;
    std::vector<ActorExtensionNav> nav;
    std::map<uint32_t,ActorGravityZone> gravity;
};
bool decodeExtensionTable(const std::string& bytes,ActorExtensionTable& out);
// Hook 30b: only what changed between two tables, so one door does not resend a whole ship. applyExtensionTableDelta changes
// the table only when the bytes are valid for it.
std::string encodeExtensionTableDelta(const ActorExtensionTable& from,const ActorExtensionTable& to);
bool applyExtensionTableDelta(ActorExtensionTable& table,const std::string& bytes);
// Makes the extension-range colliders of `collision` equal to `boxes` (host re-sync after a restore; a client applying the
// server's table). False when a box was refused by the SpatialWorld (the others are still applied).
bool applyExtensionBoxes(world::SpatialWorld& collision,const std::map<uint32_t,world::Bounds>& boxes);
// What the server replicates per player: the table record and the extension sub-records keyed (extension index << 16 | id).
struct ActorExtensionNet { std::string table;std::map<uint32_t,std::string> records; };
// Hook 7: why a project item entered or left an inventory. Consumed is reserved: the engine never consumes project items.
enum class InventoryReason:uint8_t { Pickup=1,Drop=2,Consumed=3,Death=4 };
// Hook 5: what a project's behaviour tree wants one bot to do this tick. Transient: built by `botGoal` each tick, never stored.
// The engine's combatant library keeps the HOW: navmesh path following (re-planned every tick toward the live `moveTo`), aiming at
// its turn rate and error, reload timing, door / stair handling. While a goal is active the engine's own choices (loot, patrol,
// chasing a remembered target, retreat, strafing, the last-standing zone) are off: the tree decides those.
struct BotGoal {
    bool active=false;                 // false: the engine's own decision logic runs unchanged this tick
    std::optional<Vec3> moveTo;        // nav target (nullopt: hold position)
    std::optional<Vec3> lookAt;        // point to look at (nullopt: at targetSlot when it is in sight, else along the path)
    std::optional<uint8_t> targetSlot; // character to engage: needs line of sight (ctx.botSees); nullopt: nobody
    bool fire=false;                   // fire at targetSlot once reaction time passed and the aim is aligned and the weapon is ready
    bool sprint=false,crouch=false;
    std::optional<uint16_t> command;   // hook 4 command delivered this tick (before extension ticks), as if the bot had sent Action::Extension
    std::optional<uint16_t> commandArg;
    bool interact=false;               // press Interact (pick up loot, use)
    bool melee=false;                  // hook 32: press Melee (the swing goes where the character looks)
    enum class Evade:uint8_t { None,Roll,Dash };
    Evade evade=Evade::None;           // hook 23: start a roll (rules.actor.motor.roll) or a quick dash this tick, toward evadeDirection
    Vec3 evadeDirection{};             // horizontal, world space; replaces the walking direction of this tick
    std::optional<Vec3> aimAt;         // hook 23: with targetSlot: aim here instead of at its centre (to lead a target with slow shots)
    bool direct=false;                 // hook 20: moveTo is a waypoint the project already planned: walk straight at it, no engine path check
};
// Hook 33: what a hosted game tells an online server (engine/net/OnlineHost.h) for its list and its live map. Every extension fills in
// what it knows; `plan` and `live` hold JSON values by name.
struct ActorOnlineReport {
    std::string phase="Lobby",place;           // place: where the game takes place now, as the list shows it; empty: nowhere special
    uint32_t placeId=0;                        // changes with the place
    bool wantPlan=false;                       // the plan of the place is wanted (once per place)
    std::map<std::string,std::string> plan,live;
};
// One project feature, as a registration record (like game::HostSystemsKind): plain data and callbacks over the World, no class
// hierarchy (tools/ecs/check_ecs.py forbids `virtual` in simulation code). The record is stateless; extension state is World data.
// Every callback except `name` is optional.
struct ActorExtension {
    std::string name;                                                   // unique; registration order does not matter, name order does
    std::function<bool(const Json& rules,const Json& map)> wants;      // empty: always
    std::vector<std::string> after;                                     // hook 27: run after these (names not active on the map are ignored; a cycle is an error)
    std::function<SystemAccess()> access;                               // World access the tick needs beyond the host defaults (reads of characters, loot, projectiles, vehicles)
    std::function<void(ActorSetupContext&)> setup;
    std::function<void(ActorTickContext&)> tick;
    std::function<void(const Simulation&,Hasher&)> hashState;
    std::function<void(const Simulation&,Archive&)> save;               // writes the extension state, nothing else
    std::function<bool(Simulation&,Archive&)> load;                     // reads exactly what save wrote
    std::function<void(const Simulation&,ActorRecordSink&)> encodeRecords;   // state for clients (see ActorClientExtension.h); read-only
    // Hook 4: commands from players. A player sends Input{action=Action::Extension, argument=commandId<<16|arg16}
    // (one per input, so one per tick at most). The server drops an id no active extension lists in `commands`, a command
    // of a slot without a living character, and any malformed input; nothing reaches an extension otherwise. Delivery is at
    // the tick boundary of the tick that applied the input, before any extension `tick`, in slot order then extension name order;
    // the command is consumed from the character's stored input, so it is applied exactly once under rollback and resimulation.
    // Clients never run onCommand: their prediction ignores the action, and the effect arrives through hook 3.
    // onCommand runs in the tick context (addBox / removeBox / rng / sim); declare World writes in `access`.
    std::vector<uint16_t> commands;
    std::function<void(ActorExtensionContext&,uint8_t slot,uint16_t commandId,uint16_t arg)> onCommand;
    // Hook 22: also deliver onCommand for characters that are dead (e.g. a vote to start over). Default: dropped.
    bool deadCommands=false;
    // Hook 7: project item ledger. Called for items 300..399 only, at the tick boundary of the tick that changed the inventory
    // (after the `actor` system, before onCommand and every extension `tick`), in the order the changes happened. delta > 0: the
    // slot gained that many (Pickup); delta < 0: lost them (Drop onto the ground, or Death: the bag is replaced when the character
    // respawns / a bomb round resets). The queue is a transient of the tick, not state: a rollback re-simulation re-delivers it.
    // To read the carried totals instead, query CharacterInventory::bag of CharacterIndex::bySlot[slot-1] through ctx.sim.
    std::function<void(ActorExtensionContext&,uint8_t slot,int32_t itemId,int32_t delta,InventoryReason reason)> onInventoryChange;
    // Hook 5: bot goals. Called once per living library-bot slot per authoritative tick, in slot order, inside the actor system just before
    // the bot adapter builds that slot's Input (so before the tick's extension `tick`; a command in the goal is delivered with this tick's
    // commands). Extensions run in name order; the first that returns true with out.active wins. Treat `ctx.sim` as READ-ONLY (World
    // writes are not declared for this stage): read the extension's World state, ctx.rng() is allowed, change behaviour-tree state in `tick`.
    // Not called for race bots or humans. When it returns false / inactive, bytes and behaviour are those of the unextended host.
    std::function<bool(ActorExtensionContext&,uint8_t slot,BotGoal& out)> botGoal;
    // Hook 18: hold a character in place (a cutscene, a teleport in progress). Asked per living character every tick in the actor
    // system, before its input is applied; true from any active extension freezes it for this tick exactly like a bomb-mode
    // freeze: no movement, no stance change, no firing, only Prone survives. Read-only: decide from the extension's World state.
    // Empty or false everywhere: bytes and behaviour are those of the unextended host.
    std::function<bool(const Simulation&,uint8_t slot)> holdsCharacter;
    // Hook 43: true = the hands are busy: the weapon does nothing this tick (no shot, blow, reload or change), moving goes on.
    std::function<bool(const Simulation&,uint8_t slot)> holdsHands;
    // Hook 46: how fast this character walks and runs now, in thousandths (1000 = as always, 0..1000). The slowest answer counts. The
    // client half (ActorClientExtension::movePace) must answer the same for the local player, or prediction and server disagree.
    std::function<int32_t(const Simulation&,uint8_t slot)> movePace;
    // Hook 20: true = `botGoal` drives this slot this tick even when a player is connected to it (an autopilot); the player's own
    // input is replaced. Needs `rules.actor.bots` (Config::bots). Asked per character every tick; read-only like holdsCharacter.
    std::function<bool(const Simulation&,uint8_t slot)> drivesSlot;
    // Hook 28: every shot, pellet, projectile step and explosion of this tick, in the order they happened, after onInventoryChange
    // and before onCommand. For things without a collider (a lamp, a glass pane). A transient of the tick, like the item ledger.
    std::function<void(ActorExtensionContext&,const ActorShot&)> onShot;
    // Hook 33: read-only, a few times a second while the game is hosted online. Never part of the simulation.
    std::function<void(const Simulation&,ActorOnlineReport&)> online;
};
constexpr uint32_t packExtensionCommand(uint16_t commandId,uint16_t arg){return uint32_t(commandId)<<16|arg;}
// Replaces an extension of the same name. Register before any Simulation is set up.
void registerActorExtension(ActorExtension);
struct ActorExtensionRegistrar { explicit ActorExtensionRegistrar(ActorExtension e) { registerActorExtension(std::move(e)); } };
// The registered extensions that want this rules/map pair, in running order: by name, each one after those it names in "after".
std::vector<ActorExtension> actorExtensionsFor(const Json& rules,const Json& map);
}
