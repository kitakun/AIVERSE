#pragma once
// Actor host extension hooks (private fork, branch spacedudes/actor-hooks).
//
// A project registers stateless ActorExtension records (static initialisation, ActorExtensionRegistrar). The actor host
// runs every extension whose wants(rules,map) is true, in ascending name order:
//   setup  once, after map colliders and generated buildings exist and before spawns, bots and navmeshes are built
//   tick   once per authoritative tick, after the "actor" system, at the tick boundary (no actor system is iterating)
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
#include <memory>
#include <vector>
namespace aiverse::actor {
class ActorHost;
struct Config;
// Collider ids of extension boxes (map colliders < 0x40000000, buildings 0x40000000.., rotated triangles 0x50000000..).
constexpr uint32_t kExtensionColliderBase=0x60000000,kExtensionColliderEnd=0x70000000;
// World resource, present only on maps with an active extension: the static boxes the extensions added and their ids.
struct ActorExtensionBoxes {
    std::map<uint32_t,world::Bounds> boxes;
    uint32_t next=kExtensionColliderBase;   // ids are never reused
};
// What an extension may do. Setup and tick share the type; declareNavRegion and config are setup-only,
// rng is tick-only (see below).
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
    // Setup only: a navmesh region like a generated building's: library bots standing in `bounds` get a navmesh built from
    // the collision (rebuilt after every collision change) and leave through `door` (a point just outside the entrance)
    // when their goal lies outside the bounds. False outside setup.
    bool declareNavRegion(world::Bounds bounds,Vec3 door);
private:
    friend class ActorHost;
    ActorExtensionContext(ActorHost& host,Simulation& s,const Json& r,const Json& m,bool setup):sim(s),rules(r),map(m),host_(host),setup_(setup) {}
    ActorHost& host_;
    bool setup_;
};
using ActorSetupContext=ActorExtensionContext;
using ActorTickContext=ActorExtensionContext;
// One project feature, as a registration record (like game::HostSystemsKind): plain data and callbacks over the World, no class
// hierarchy (tools/ecs/check_ecs.py forbids `virtual` in simulation code). The record is stateless; extension state is World data.
// Every callback except `name` is optional.
struct ActorExtension {
    std::string name;                                                   // unique; registration order does not matter, name order does
    std::function<bool(const Json& rules,const Json& map)> wants;      // empty: always
    std::function<SystemAccess()> access;                               // World access the tick needs beyond the host defaults (reads of characters, loot, projectiles, vehicles)
    std::function<void(ActorSetupContext&)> setup;
    std::function<void(ActorTickContext&)> tick;
    std::function<void(const Simulation&,Hasher&)> hashState;
    std::function<void(const Simulation&,Archive&)> save;               // writes the extension state, nothing else
    std::function<bool(Simulation&,Archive&)> load;                     // reads exactly what save wrote
};
// Replaces an extension of the same name. Register before any Simulation is set up.
void registerActorExtension(ActorExtension);
struct ActorExtensionRegistrar { explicit ActorExtensionRegistrar(ActorExtension e) { registerActorExtension(std::move(e)); } };
// The registered extensions that want this rules/map pair, sorted by name.
std::vector<ActorExtension> actorExtensionsFor(const Json& rules,const Json& map);
}
