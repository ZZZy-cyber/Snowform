#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <vector>

// Flat-ended vertical cylindrical punch for the laboratory drop. Its guide
// carries transverse reactions; the punch receives every vertical impulse.
struct GuidedPunch {
    using V = Eigen::Vector3d;
    V centre;
    double vz, impulse_z, radius, half_height, mass, friction;

    GuidedPunch(const double* state, const double* spec) :
        centre(state), vz(state[5]), impulse_z(state[15]), radius(spec[0]/2),
        half_height(spec[3]/2), mass(spec[1]), friction(spec[2]) {}

    double distance(const V& position, V& normal) const {
        const V rel = position - centre;
        const double r = rel.head<2>().norm();
        const double side = r-radius, cap = std::abs(rel.z())-half_height;
        V radial = V::Zero();
        if (r > 0) radial.head<2>() = rel.head<2>()/r;
        const V axial = V::UnitZ() * (rel.z() < 0 ? -1. : 1.);
        if (side > 0 && cap > 0) {
            const double length = std::hypot(side, cap);
            normal = (side*radial+cap*axial)/length;
            return length;
        }
        normal = side > cap ? radial : axial;
        return std::max(side, cap);
    }

    void interact(V& velocity, double m, const V& normal, double limit) {
        const V relative = velocity-vz*V::UnitZ();
        const double vn = relative.dot(normal);
        if (vn >= limit) return;
        auto inverse_mass = [&](const V& dir) { return 1./m+dir.z()*dir.z()/mass; };
        const double j = (limit-vn)/inverse_mass(normal);
        V impulse = j*normal, tangent = relative-vn*normal;
        const double vt = tangent.norm();
        if (vt > 1.e-12) {
            tangent /= vt;
            impulse -= std::min(friction*j, vt/inverse_mass(tangent))*tangent;
        }
        velocity += impulse/m;
        vz -= impulse.z()/mass;
        impulse_z -= impulse.z();
    }

    void exclude(V& position, V& velocity, double m) {
        V normal;
        const double gap = distance(position, normal);
        if (gap >= 0.) return;
        position -= (gap-1.e-8)*normal;
        interact(velocity, m, normal, 0.);
    }

    template<typename Nodes, typename Grid>
    void advance(Nodes& nodes, const std::vector<std::size_t>& active,
                 const Grid& grid, double dt, double g) {
        vz -= dt*g;
        struct Pair { std::size_t id; V normal; double limit; };
        std::vector<Pair> contacts;
        for (auto id : active) {
            const auto& node = nodes[id];
            if (node.mass < 1.e-12) continue;
            const auto col = id/grid.shape.z();
            const V position = grid.origin + grid.dx*V(col/grid.shape.y(), col%grid.shape.y(), id%grid.shape.z());
            V normal;
            const double gap = distance(position, normal);
            if (gap <= dt*(std::abs(vz)+node.velocity.norm()))
                contacts.push_back({id, normal, -std::max(0.,gap)/dt});
        }
        for (int sweep=0; sweep<4; ++sweep) {
            for (std::size_t k=0; k<contacts.size(); ++k) {
                const auto& hit = contacts[sweep%2 ? contacts.size()-1-k : k];
                auto& node = nodes[hit.id];
                interact(node.velocity, node.mass, hit.normal, hit.limit);
            }
        }
        vz = std::max(vz, -std::max(0.,centre.z()-half_height)/dt);
        centre.z() += vz*dt;
    }

    void store(double* state) const {
        state[2] = centre.z();
        state[5] = vz;
        state[15] = impulse_z;
    }
};
