#pragma once
// Spring bones: hair, ornaments and other soft parts that lag behind the body. Presentation only, runs after the animation
// graph on the pose's model-space node matrices.
//
// chain: the bone and everything below it hang from the bone's own (animated) place and swing like Unity's Dynamic Bone
//        (Verlet, elasticity towards the animated shape, stiffness as a limit, bone lengths kept).
// float: something loose on the bone: it leans away from the movement, and slides out of place if `slide` lets it.
#include "engine/render/Model.h"
#include "engine/data/Json.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace aiverse::lib::animation {
struct SpringBoneChain {
    struct Bone { int node = -1, parent = -1; };   // parent: index in bones, -1 for the root
    std::vector<Bone> bones;
    bool floats = false;
    // Per step of a 60 Hz frame: share of the speed lost, pull to the animated shape; inert: share of the body's movement the
    // bones follow at once (1: no lag); stiffness 0..1 narrows how far a bone may leave its animated place.
    float damping = 0.1f, elasticity = 0.03f, stiffness = 0.1f, inert = 0.8f;
    float stretch = 0;    // chain only: share of its length by which a bone may grow or shrink
    float rootTurn = 1;   // chain only: how much the root bone turns after its child (0: a scalp stays on its head)
    // chain only: the middle of what the chain lies on (a head), in the space of the root's parent, and the share of its animated
    // distance from there that a bone always keeps. 0: nothing in the way.
    render::float3 center;
    float keepOut = 0;
    int parentNode = -1;
    float reach = 0.12f, lean = 1.5f, slide = 1;   // float only: greatest lag in metres, radians per metre of lag, share of the lag it moves
};

struct SpringBoneState {
    struct Bone { render::float3 position, velocity; render::mat4 animated, written; };
    std::vector<Bone> bones;
    render::float3 anchor;
    bool ready = false;
};

inline SpringBoneChain compileSpringBones(const render::Model& model, const Json& def) {
    SpringBoneChain out;
    const auto number = [&](const char* key, float fallback, float most) {
        const float v = float(def[key].toDouble(fallback));
        if (!(v >= 0 && v <= most)) throw std::invalid_argument(std::string("springs.") + key + ": out of range");
        return v;
    };
    out.floats = def.getBool("float", false);
    out.damping = number("damping", out.damping, 1);
    out.elasticity = number("elasticity", out.elasticity, 1);
    out.stiffness = number("stiffness", out.stiffness, 1);
    out.inert = number("inert", out.inert, 1);
    out.reach = number("reach", out.reach, 10);
    out.lean = number("lean", out.lean, 20);
    out.slide = number("slide", out.slide, 1);
    out.rootTurn = number("rootTurn", out.rootTurn, 1);
    out.stretch = number("stretch", out.stretch, 1);
    out.keepOut = number("keepOut", out.keepOut, 1);
    if (const Json& at = def["center"]; at.isArray() && at.size() == 3) out.center = {float(at[size_t(0)].toDouble()), float(at[size_t(1)].toDouble()), float(at[size_t(2)].toDouble())};
    const std::string name = def.getStr("bone");
    int root = -1;
    for (size_t i = 0; i < model.nodes.size() && root < 0; ++i) if (model.nodes[i].name == name) root = int(i);
    if (root < 0) throw std::invalid_argument("springs: no bone '" + name + "' in the model");
    out.bones.push_back({root, -1});
    out.parentNode = model.nodes[size_t(root)].parent;
    for (size_t i = 0; i < out.bones.size(); ++i)   // parents come before their children
        for (const int child : model.nodes[size_t(out.bones[i].node)].children) out.bones.push_back({child, int(i)});
    return out;
}

namespace spring_detail {
inline render::float3 origin(const render::mat4& m) { return {m.at(0, 3), m.at(1, 3), m.at(2, 3)}; }
inline render::quat turn(render::float3 from, render::float3 to) {
    const float lengths = render::length(from) * render::length(to);
    if (lengths < 1e-12f) return {};
    const render::float3 axis = render::cross(from, to);
    const float w = lengths + render::dot(from, to);
    if (w < 1e-6f * lengths) return {};   // opposite: no single shortest turn
    return render::qnormalize({axis.x, axis.y, axis.z, w});
}
// m turned about its own origin and moved to `place`.
inline render::mat4 placed(const render::mat4& m, const render::quat& q, render::float3 place) {
    render::mat4 out = m;
    for (int c = 0; c < 3; ++c) {
        const render::float3 axis = q.rotate({m.at(0, c), m.at(1, c), m.at(2, c)});
        out.at(0, c) = axis.x; out.at(1, c) = axis.y; out.at(2, c) = axis.z;
    }
    out.at(0, 3) = place.x; out.at(1, 3) = place.y; out.at(2, 3) = place.z;
    return out;
}
}  // namespace spring_detail

// Moves the chain's bones in `matrices` (model space, one per node). `world` places the model this frame; `dt` seconds.
inline void updateSpringBones(const SpringBoneChain& chain, SpringBoneState& state, const render::mat4& world,
                              std::vector<render::mat4>& matrices, float dt) {
    using namespace spring_detail;
    using render::float3;
    using render::mat4;
    const size_t count = chain.bones.size();
    for (const auto& bone : chain.bones) if (size_t(bone.node) >= matrices.size()) return;
    const bool fresh = !state.ready || state.bones.size() != count;
    if (fresh) state.bones.assign(count, {});
    std::vector<mat4> pose(count);   // the animated bones in the world
    for (size_t i = 0; i < count; ++i) {
        // A pose the animation budget did not refresh still holds what was written last frame.
        mat4& now = matrices[size_t(chain.bones[i].node)];
        auto& bone = state.bones[i];
        if (fresh || std::memcmp(&now, &bone.written, sizeof now) != 0) bone.animated = now;
        pose[i] = world * bone.animated;
    }
    const bool blocked = chain.keepOut > 0 && !chain.floats && chain.parentNode >= 0 && size_t(chain.parentNode) < matrices.size();
    const float3 middle = blocked ? (world * matrices[size_t(chain.parentNode)]).transformPoint(chain.center) : float3{};
    const float3 anchor = origin(pose[0]);
    float3 move = anchor - state.anchor;
    state.anchor = anchor;
    if (fresh) {
        for (size_t i = 0; i < count; ++i) state.bones[i].position = origin(pose[i]);
        state.ready = true;
        move = {};
    } else if (render::length(move) > 2.0f) {   // teleport, or the render origin changed cell: take the bones along
        for (auto& bone : state.bones) bone.position = bone.position + move;
        move = {};
    }
    dt = std::clamp(dt, 0.0f, 0.1f);
    const int steps = std::max(1, int(std::ceil(dt * 60.0f)));
    const float step = dt / float(steps), frames = step * 60.0f;
    // the pull is an acceleration: with the square of the step the lag is the same at every frame rate
    const float keep = std::pow(1.0f - chain.damping, frames), pull = chain.elasticity * frames * frames;
    if (step > 1e-6f) for (int s = 0; s < steps; ++s) {
        // the body's movement is spread over the steps; the animated pose is this frame's in all of them
        const float3 behind = move * (float(steps - 1 - s) / float(steps)), carried = move * (chain.inert / float(steps));
        for (size_t i = 0; i < count; ++i) {
            auto& bone = state.bones[i];
            const int parent = chain.bones[i].parent;
            const float3 rest = origin(pose[i]) - behind;
            if (parent < 0 && !chain.floats) { bone.position = rest; continue; }
            if (parent >= 0 && chain.floats) continue;   // rides on the root
            const float3 start = bone.position + carried;
            bone.position = start + bone.velocity * (keep * step);
            const float3 hinge = parent >= 0 ? state.bones[size_t(parent)].position : float3{};
            const float3 arm = parent >= 0 ? origin(pose[i]) - origin(pose[size_t(parent)]) : float3{};
            const float3 shape = parent >= 0 ? hinge + arm : rest;
            bone.position = bone.position + (shape - bone.position) * pull;
            const float most = parent >= 0 ? render::length(arm) * (1.0f - chain.stiffness) * 2.0f : chain.reach;
            const float3 off = bone.position - shape;
            if (const float reached = render::length(off); reached > most) bone.position = shape + off * (most / reached);
            if (parent >= 0) {
                const float3 out = bone.position - hinge;
                const float whole = render::length(arm);
                if (const float reached = render::length(out); reached > 1e-6f) bone.position = hinge + out * (std::clamp(reached, whole * (1 - chain.stretch), whole * (1 + chain.stretch)) / reached);
                if (blocked) {
                    const float3 from = bone.position - (middle - behind);
                    const float least = render::length(rest - (middle - behind)) * chain.keepOut;
                    if (const float reached = render::length(from); reached < least && reached > 1e-6f) bone.position = bone.position + from * (least / reached - 1);
                }
            }
            bone.velocity = (bone.position - start) * (1.0f / step);
        }
    }
    const mat4 back = world.inverse();
    std::vector<render::quat> turned(count);
    float3 root;
    for (size_t i = 0; i < count; ++i) {
        const int parent = chain.bones[i].parent;
        float3 place = state.bones[i].position;
        if (chain.floats) {
            if (parent < 0) {
                const float3 lag = place - origin(pose[0]);
                turned[0] = turn({0, 1, 0}, {lag.x * chain.lean, 1, lag.z * chain.lean});
                place = origin(pose[0]) + lag * chain.slide;
                root = place;
            } else {
                turned[i] = turned[0];
                place = root + turned[0].rotate(origin(pose[i]) - origin(pose[0]));
            }
        } else {
            if (parent >= 0) turned[i] = turned[size_t(parent)];
            int child = -1, children = 0;
            for (size_t c = i + 1; c < count; ++c) if (chain.bones[c].parent == int(i)) { child = int(c); ++children; }
            if (children == 1) {   // points at its only child
                const float3 arm = turned[i].rotate(origin(pose[size_t(child)]) - origin(pose[i]));
                const render::quat follow = turn(arm, state.bones[size_t(child)].position - place);
                turned[i] = render::qnormalize((parent < 0 ? render::nlerp({}, follow, chain.rootTurn) : follow) * turned[i]);
            }
        }
        mat4& now = matrices[size_t(chain.bones[i].node)];
        now = back * placed(pose[i], turned[i], place);
        state.bones[i].written = now;
    }
}
}  // namespace aiverse::lib::animation
