// Explicit 3-D material point method. Arrays shared with NumPy are C-contiguous.
#include "mpm_material.hpp"
#include "mpm_crush.hpp"
#include "mpm_cube.hpp"
#include "mpm_punch.hpp"
#include <optional>
#include <chrono>
#include <Eigen/Core>
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec = Eigen::Vector3d;
using Mat = Eigen::Matrix3d;
using RowMat = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using snowmpm::Material;
using snowmpm::History;

struct Grid {
    Eigen::Vector3i shape;
    Vec origin;
    double dx;
    const double *height, *normal;

    std::size_t index(int i, int j, int k) const {
        return (static_cast<std::size_t>(i) * shape.y() + j) * shape.z() + k;
    }

    // Bilinear surface for the residual subcell penetration correction.
    double surface(const Vec &x, Vec &unit_normal) const {
        Eigen::Vector2d cell = (x.head<2>() - origin.head<2>()) / dx;
        Eigen::Vector2i low = cell.array().floor().cast<int>();
        if ((low.array() < 0).any() || (low.array() + 1 >= shape.head<2>().array()).any())
            throw std::runtime_error("particle left the terrain height field");
        Eigen::Vector2d t = cell - low.cast<double>();
        unit_normal.setZero();
        double h = 0;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const auto column = static_cast<std::size_t>(low.x() + i) * shape.y() + low.y() + j;
                const double w = (i ? t.x() : 1 - t.x()) * (j ? t.y() : 1 - t.y());
                h += w * height[column];
                unit_normal += w * Eigen::Map<const Vec>(normal + 3 * column);
            }
        }
        unit_normal.normalize();
        return h;
    }
};

struct Stencil {
    Eigen::Vector3i low;
    Vec offset;  // particle position measured from its lowest stencil node, in cells
    double w[3][3], dw[3][3];

    void set(const Vec &x, const Grid &grid) {
        const Vec cell = (x - grid.origin) / grid.dx;
        if (!cell.allFinite() || (cell.array() < .5).any() ||
            (cell.array() >= grid.shape.cast<double>().array() - 1.5).any())
            throw std::runtime_error("particle stencil left the grid; enlarge the simulation bounds");
        low = (cell.array() - .5).floor().cast<int>();
        offset = cell - low.cast<double>();
        for (int d = 0; d < 3; ++d) {
            const double f = offset[d];
            w[d][0] = .5 * (1.5 - f) * (1.5 - f);
            w[d][1] = .75 - (f - 1.) * (f - 1.);
            w[d][2] = .5 * (f - .5) * (f - .5);
            dw[d][0] = (f - 1.5) / grid.dx;
            dw[d][1] = 2. * (1. - f) / grid.dx;
            dw[d][2] = (f - .5) / grid.dx;
        }
    }

    template<class Function>
    void visit(const Grid &grid, Function visit_node) const {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double xy = w[0][i] * w[1][j];
                auto index = grid.index(low.x() + i, low.y() + j, low.z());
                for (int k = 0; k < 3; ++k) {
                    const double weight = xy * w[2][k];
                    if (weight == 0.) continue;
                    const Vec gradient(dw[0][i] * w[1][j] * w[2][k],
                                       w[0][i] * dw[1][j] * w[2][k], xy * dw[2][k]);
                    const Vec r = grid.dx * (Vec(i, j, k) - offset);
                    visit_node(index + k, weight, gradient, r);
                }
            }
        }
    }
};

struct Node {
    double mass = 0;
    Vec velocity = Vec::Zero();  // momentum until grid normalization
};

// A separating node receives no impulse. The magnitude of the tangential
// impulse is bounded by mu times the normal impulse (static and kinetic slip).
void contact(Vec &velocity, const Vec &normal, double normal_limit, double mu) {
    const double vn = velocity.dot(normal);
    if (vn >= normal_limit) return;
    const double impulse = normal_limit - vn;
    Vec tangent = velocity - vn * normal;
    const double speed = tangent.norm();
    if (speed > 0.) tangent *= std::max(0., 1. - mu * impulse / speed);
    velocity = tangent + normal_limit * normal;
}

// A candidate particle uses the same interpolated velocity here and in G2P.
// Enforce predicted normal non-penetration before differentiating that field
// for F and J. Returning the impulse via these same weights conserves momentum.
void resolve_loading_face(std::vector<Node>& nodes, const Grid& grid,
                       std::optional<GuidedPunch>& punch, std::optional<DropCube>& cube,
                       const Vec& old_centre, const Eigen::Quaterniond& old_q, double dt,
                       const std::vector<Stencil>& stencils, const double* x,
                       const double* vol0, const double* J, double half_extent) {
    const double half=punch ? punch->radius : cube->half;
    const double height=punch ? punch->half_height : cube->half;
    const double mass=punch ? punch->mass : cube->mass;
    const bool sliding=cube && cube->guided_x;
    const Vec normal=old_q*(sliding ? Vec(Vec::UnitX()) : Vec(-Vec::UnitZ()));
    const Vec prior_velocity=punch ? Vec(0.,0.,punch->vz) : cube->v;
    struct Constraint {
        std::array<std::size_t,27> id;
        std::array<double,27> w;
        int count=0;
        double inverse=0.,limit=0.;
        Vec arm;
    };
    std::vector<Constraint> faces;
    for(std::size_t a=0;a<stencils.size();++a) {
        Constraint f;
        f.arm=Eigen::Map<const Vec>(x+3*a)-old_centre;
        const double gap=normal.dot(f.arm)-height;
        if (gap < -1.e-6 || gap > 1.5*grid.dx)continue;
        const Vec local=old_q.conjugate()*f.arm;
        if(punch ? local.head<2>().squaredNorm()>half*half
                 : (sliding ? local.tail<2>().cwiseAbs().maxCoeff() : local.head<2>().cwiseAbs().maxCoeff())>half)continue;
        const double clearance=gap-half_extent*std::cbrt(vol0[a]*J[a]);
        f.limit=-std::max(0.,clearance)/dt;
        if(f.limit < -2.*(1.+prior_velocity.norm()))continue;
        stencils[a].visit(grid,[&](std::size_t id,double w,const Vec&,const Vec&){
            f.id[f.count]=id; f.w[f.count++]=w;
        });
        f.inverse=cube ? cube->effective(f.arm,normal,0.) : 1./mass;
        for(int k=0;k<f.count;++k){
            // Every positive-weight node has mass from the candidate itself.
            f.inverse+=f.w[k]*f.w[k]/nodes[f.id[k]].mass;
        }
        faces.push_back(f);
    }
    for(int sweep=0;sweep<4;++sweep)for(std::size_t i=0;i<faces.size();++i){
        const auto& f=faces[sweep%2 ? faces.size()-1-i : i];
        double speed=0.;
        for(int k=0;k<f.count;++k)
            speed+=f.w[k]*nodes[f.id[k]].velocity.dot(normal);
        const double wall=punch ? punch->vz*normal.z() : (cube->v+cube->omega.cross(f.arm)).dot(normal);
        if(speed>=wall+f.limit)continue;
        const Vec impulse=((wall+f.limit-speed)/f.inverse)*normal;
        for(int k=0;k<f.count;++k)nodes[f.id[k]].velocity+=f.w[k]/nodes[f.id[k]].mass*impulse;
        if(punch){punch->vz-=impulse.z()/mass;punch->impulse_z-=impulse.z();}
        else cube->react(f.arm,impulse);
    }
    if(punch)punch->centre.z()+=dt*(punch->vz-prior_velocity.z());
    else{
        cube->x+=dt*(cube->v-prior_velocity);
        const double spin=cube->omega.norm();
        if(spin>1.e-12)
            cube->q=(Eigen::Quaterniond(Eigen::AngleAxisd(dt*spin,cube->omega/spin))*old_q).normalized();
        else cube->q=old_q;
    }
}
} // namespace

static const char* advance(
    int n, double* x, double* v, double* fe, double* tau, double* affine,
    double* J, double* history, unsigned char* lost, const unsigned char* layer,
    const double* mass, const double* vol0, const double* materials,
    const double* grid_origin, const int* grid_shape, const double* height, const double* normal,
    double dx, double dt_max, double duration, double cfl, double gravity,
    double mu_slope, double mu_flat, double toe_x, double alpha_scale, int* step_count, double* box_state,const double* box_spec,const double* crush_spec=nullptr, bool guided_cylinder=false, bool post_yield_softening=false, bool dense_network=false, bool subcell_contact=false, bool volumetric_cap=false, bool relax_cap=false, double* geometry_audit=nullptr, bool guided_x=false, bool frictional_bed=false, double* crack_opening=nullptr, bool compacted_tension=false, double* observation=nullptr) {
    static thread_local std::string error;
    try {
        if (n <= 0 || !(dx > 0.) || !(dt_max > 0.) || !(duration >= 0.) ||
            !(cfl > 0. && cfl <= 1.) || !(gravity >= 0.) ||
            !(mu_slope >= 0.) || !(mu_flat >= 0.) || !(alpha_scale > 0.) ||
            !std::isfinite(dx + dt_max + duration + gravity + mu_slope + mu_flat + toe_x + alpha_scale))
            throw std::invalid_argument("invalid MPM solver controls");
        const Grid grid{Eigen::Map<const Eigen::Vector3i>(grid_shape),
                        Eigen::Map<const Vec>(grid_origin), dx, height, normal};
        if ((grid.shape.array() < 4).any() || !grid.origin.allFinite())
            throw std::invalid_argument("grid needs at least four nodes along each axis");
        std::size_t grid_size = 1;
        for (int d = 0; d < 3; ++d) {
            if (grid_size > std::numeric_limits<std::size_t>::max() / grid.shape[d])
                throw std::overflow_error("grid size exceeds address space");
            grid_size *= grid.shape[d];
        }
        std::array<Material, 2> material;
        std::array<double, 2> wave_speed;
        for (int i = 0; i < 2; ++i) {
            const double* a = materials + 8*i;
            material[i] = {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]};
            const double modulus = a[1] * (1.-a[2]) / ((1.+a[2]) * (1.-2.*a[2]));
            wave_speed[i] = std::sqrt(modulus / a[0]);
            if (!(wave_speed[i] > 0.) || !std::isfinite(wave_speed[i]))
                throw std::invalid_argument("material has invalid elastic wave speed");
        }
        for (int a = 0; a < n; ++a) {
            if (layer[a] > 1 || !(mass[a] > 0.) || !(vol0[a] > 0.) || !(J[a] > 0.) ||
                !std::isfinite(mass[a] + vol0[a] + J[a] + history[a]))
                throw std::invalid_argument("invalid material-point state");
        }
        std::optional<snowmpm::PoreCrush> crush;
        if(crush_spec) {
            crush.emplace(snowmpm::PoreCrush{crush_spec[0],crush_spec[1],crush_spec[2]});
            if (subcell_contact && !(crush_spec[8]>=0. && crush_spec[8]<=.5))
                throw std::invalid_argument("invalid material-point half extent");
            crush->volumetric_cap=volumetric_cap;
            crush->compacted_tension=compacted_tension;
            if (relax_cap) {
                crush->relaxation_s=crush_spec[9];
                crush->relaxed_cap_fraction=crush_spec[10];
                if (!(crush->relaxation_s>0. && crush->relaxed_cap_fraction>0. && crush->relaxed_cap_fraction<=1.))
                    throw std::invalid_argument("invalid pressure relaxation");
            }
            if (frictional_bed) {
                if (!relax_cap || !(crush_spec[11]>0 && crush_spec[12]>=0 && crush_spec[13]>=0))
                    throw std::invalid_argument("invalid shear or bed law");
                crush->critical_slope=crush_spec[11];
                crush->shear_cohesion=crush_spec[12];
            }
            if (dense_network) {
                crush->dense_tensile_gain=crush_spec[5];
                crush->dense_modulus_gain=crush_spec[6];
                crush->network_onset_density=crush_spec[7];
            }
            if (post_yield_softening) {
                crush->residual_ratio=crush_spec[3];
                crush->softening_log_strain=crush_spec[4];
            }
            if(!(crush->locking_density>std::max(material[0].density,material[1].density))
               || (dense_network && !(crush->network_onset_density>0 && crush->network_onset_density<crush->locking_density))
               || !(crush->dense_modulus_gain>=0) || !(crush->dense_tensile_gain>=0)
               || !(crush->residual_ratio>0 && crush->residual_ratio<=1) || !(crush->softening_log_strain>0)
               || !(crush->hardening_ratio>0) || !(crush->tensile_strength>=0))
                throw std::invalid_argument("invalid pore-collapse material parameters");
        }
        std::optional<DropCube> cube;
        std::optional<GuidedPunch> punch;
        if (box_state && guided_cylinder) {
            if (!(box_spec[0]>0 && box_spec[1]>0 && box_spec[2]>=0 && box_spec[3]>0))
                throw std::invalid_argument("invalid guided cylinder");
            punch.emplace(box_state, box_spec);
        } else if(box_state) {
            if(!box_spec || !(box_spec[0]>0) || !(box_spec[1]>0) || !(box_spec[2]>=0))
                throw std::invalid_argument("invalid impactor dimensions, mass or friction");
            cube.emplace(box_state,box_spec);
            cube->guided_x=guided_x;
            if(!cube->q.coeffs().allFinite() || std::abs(cube->q.norm()-1.)>1.e-5 ||
                !cube->x.allFinite() || !cube->v.allFinite() || !cube->omega.allFinite())
                throw std::invalid_argument("invalid impactor pose or velocity");
        }
        std::vector<Node> nodes(grid_size);
        std::vector<std::size_t> active;
        active.reserve(std::min(grid_size, static_cast<std::size_t>(n)*27));
        std::vector<Stencil> stencils(n);
        *step_count = 0;
        double time = 0;
        while (time < duration) {
            using Clock=std::chrono::steady_clock;
            auto started=observation ? Clock::now() : Clock::time_point{};
            double signal_speed = 0;
            for (int a = 0; a < n; ++a) {
                // Upper bound from reference and current particle density.
                double local = Eigen::Map<const Vec>(v + 3*a).norm()
                             + wave_speed[layer[a]] * std::sqrt(std::max(1., J[a]));
                if (dense_network && crush->dense_modulus_gain>0.) {
                    local*=std::sqrt(1.+crush->dense_modulus_gain);
                }
                if (!std::isfinite(local)) throw std::runtime_error("nonfinite MPM signal speed");
                signal_speed = std::max(signal_speed, local);
            }
            if(punch)signal_speed=std::max(signal_speed,std::abs(punch->vz));
            if(cube)signal_speed=std::max(signal_speed,cube->v.norm()+std::sqrt(3.)*cube->half*cube->omega.norm());
            const double dt = std::min({duration - time, dt_max, cfl * dx / signal_speed});
            if (!(time + dt > time)) throw std::runtime_error("CFL timestep underflow");
            for (int a = 0; a < n; ++a) {
                auto &s = stencils[a];
                s.set(Eigen::Map<const Vec>(x + 3*a), grid);
                const Vec mv = mass[a] * Eigen::Map<const Vec>(v + 3*a);
                const Mat mC = mass[a] * Eigen::Map<const RowMat>(affine + 9*a);
                // V sigma = V0 tau, with tau the Kirchhoff stress.
                const Mat stress_impulse = -dt * vol0[a] * Eigen::Map<const RowMat>(tau + 9*a);
                s.visit(grid, [&](std::size_t index, double w, const Vec &grad, const Vec &r) {
                    auto &node = nodes[index];
                    if (node.mass == 0.) active.push_back(index);
                    node.mass += w * mass[a];
                    node.velocity += w * (mv + mC * r) + stress_impulse * grad;
                });
            }
            for (auto index : active) {
                auto &node = nodes[index];
                node.velocity /= node.mass;
                node.velocity.z() -= dt * gravity;
                // In the rough-bed experiment solve the bed after the body impulse.
                if(frictional_bed)continue;
                const auto column = index / grid.shape.z();
                const int k = static_cast<int>(index % grid.shape.z());
                const Vec terrain_normal = Eigen::Map<const Vec>(normal + 3 * column);
                const double gap = (grid.origin.z() + k * dx - height[column]) * terrain_normal.z();
                const double limit = -std::max(0., gap) / dt;
                const double node_x = grid.origin.x() + (column / grid.shape.y()) * dx;
                contact(node.velocity, terrain_normal, limit, node_x < toe_x ? mu_slope : mu_flat);
            }
            const Vec old_centre=punch ? punch->centre : (cube ? cube->x : Vec::Zero());
            const Eigen::Quaterniond old_q=cube ? cube->q : Eigen::Quaterniond::Identity();
            if(punch)punch->advance(nodes,active,grid,dt,gravity);
            if(cube)cube->advance(nodes,active,grid,dt,gravity,crush ? 0. : .6);
            if (subcell_contact && (punch || cube))
                resolve_loading_face(nodes,grid,punch,cube,old_centre,old_q,dt,stencils,x,vol0,J,crush_spec[8]);
            if(frictional_bed) {
                for(auto index:active) {
                    auto& node=nodes[index];
                    const auto col=index/grid.shape.z();
                    const int k=index%grid.shape.z();
                    const Vec norm=Eigen::Map<const Vec>(normal+3*col);
                    const double gap=(grid.origin.z()+k*dx-height[col])*norm.z();
                    const double limit=-std::max(0.,gap)/dt;
                    const double vn=node.velocity.dot(norm);
                    if(vn>=limit)continue;
                    const double normal_jump=limit-vn;
                    const Vec tangent=node.velocity-vn*norm;
                    // A finite roughness traction acts only on loaded ground nodes,
                    // proportional to covered area. Unload or exceed it and snow may leave or slip.
                    const double area=std::min(dx*dx,node.mass/(material[0].density*dx));
                    const double budget=mu_flat*normal_jump+dt*crush_spec[13]*area/node.mass;
                    const double factor=tangent.norm()>0 ? std::max(0.,1.-budget/tangent.norm()) : 0.;
                    node.velocity=norm*limit+factor*tangent;
                }
            }
            for (int a = 0; a < n; ++a) {
                Vec velocity = Vec::Zero();
                Mat L = Mat::Zero(), moment = Mat::Zero();
                stencils[a].visit(grid, [&](std::size_t index, double w, const Vec &grad, const Vec &r) {
                    const Vec &u = nodes[index].velocity;
                    velocity += w * u;
                    L.noalias() += u * grad.transpose();
                    moment.noalias() += w * u * r.transpose();
                });
                const Mat increment = Mat::Identity() + dt * L;
                const double jacobian = J[a] * increment.determinant();
                if (!(jacobian > 0.) || !std::isfinite(jacobian))
                    throw std::runtime_error("inverted material point; reduce dt_max or CFL");
                const Mat trial = increment * Eigen::Map<const RowMat>(fe + 9*a);
                History state{history[a], static_cast<bool>(lost[a])};
                Mat elastic, stress;
                if(crush) snowmpm::update_crush(material[layer[a]],*crush,jacobian,trial,state.h,elastic,stress,dt,
                    crack_opening ? crack_opening+a : nullptr, dx);
                else snowmpm::update_material(material[layer[a]], layer[a] == 1, alpha_scale,
                                         trial, state, elastic, stress);
                Eigen::Map<RowMat>{fe + 9*a} = elastic;
                Eigen::Map<RowMat>{tau + 9*a} = stress;
                // For quadratic B-splines, each particle's APIC moment matrix is dx²/4 I.
                Eigen::Map<RowMat>{affine + 9*a} = (4. / (dx * dx)) * moment;
                J[a] = jacobian;
                history[a] = state.h;
                lost[a] = state.cohesion_lost;
                Vec position = Eigen::Map<const Vec>(x + 3*a) + dt * velocity;
                if (!position.allFinite()) throw std::runtime_error("nonfinite material-point position");
                Vec unit_normal;
                const double ground = grid.surface(position, unit_normal);
                const Vec before_projection = position;
                if (position.z() < ground) {
                    if(observation){ observation[0]=std::max(observation[0],(ground-position.z())*unit_normal.z()); ++observation[1]; }
                    position.z() = ground;
                    contact(velocity, unit_normal, 0., position.x() < toe_x ? mu_slope : mu_flat);
                }
                if(punch) punch->exclude(position,velocity,mass[a]);
                if(cube) {
                    const Vec before_box=position;
                    cube->exclude(position,velocity,mass[a]);
                    if(observation && position!=before_box) {
                        observation[2]=std::max(observation[2],(position-before_box).norm());
                        ++observation[3];
                    }
                }
                if (geometry_audit) {
                    double* sample=geometry_audit+11*a;
                    Eigen::Map<RowMat> total(sample);
                    total=(increment*total).eval();
                    const double residual=(position-before_projection).norm();
                    sample[9]+=residual;
                    sample[10]=std::max(sample[10],residual);
                }
                Eigen::Map<Vec>{x + 3*a} = position;
                Eigen::Map<Vec>{v + 3*a} = velocity;
            }
            for (auto index : active) nodes[index] = Node{};
            active.clear();
            ++*step_count;
            time += dt;
            if(observation) {
                double elapsed=std::chrono::duration<double>(Clock::now()-started).count();
                observation[4]+=elapsed;
                observation[5]=std::max(observation[5],elapsed);
            }
        }
        if(punch)punch->store(box_state);
        if(cube)cube->store(box_state);
        return nullptr;
    } catch (const std::exception &exception) {
        error = exception.what();
        return error.c_str();
    }
}

extern "C" const char* snow_advance(
    int n, double* x, double* v, double* fe, double* tau, double* affine,
    double* J, double* history, unsigned char* lost, const unsigned char* layer,
    const double* mass, const double* vol0, const double* materials,
    const double* grid_origin, const int* grid_shape, const double* height, const double* normal,
    double dx, double dt_max, double duration, double cfl, double gravity,
    double mu_slope, double mu_flat, double toe_x, double alpha_scale, int* step_count) {
    return advance(n,x,v,fe,tau,affine,J,history,lost,layer,mass,vol0,materials,grid_origin,grid_shape,height,normal,dx,dt_max,duration,cfl,gravity,mu_slope,mu_flat,toe_x,alpha_scale,step_count,nullptr,nullptr);
}

extern "C" const char* snow_impact_advance(
    int n, double* x, double* v, double* fe, double* tau, double* affine,
    double* J, double* history, unsigned char* lost, const unsigned char* layer,
    const double* mass, const double* vol0, const double* materials,
    const double* grid_origin, const int* grid_shape, const double* height, const double* normal,
    double dx, double dt_max, double duration, double cfl, double gravity,
    double mu_slope, double mu_flat, double toe_x, double alpha_scale, int* step_count,double* box_state,const double* box_spec) {
    return advance(n,x,v,fe,tau,affine,J,history,lost,layer,mass,vol0,materials,grid_origin,grid_shape,height,normal,dx,dt_max,duration,cfl,gravity,mu_slope,mu_flat,toe_x,alpha_scale,step_count,box_state,box_spec);
}

extern "C" const char* snow_pore_observed_advance(
    int n, double* x, double* v, double* fe, double* tau, double* affine,
    double* J, double* history, unsigned char* lost, const unsigned char* layer,
    const double* mass, const double* vol0, const double* materials,
    const double* grid_origin, const int* grid_shape, const double* height, const double* normal,
    double dx, double dt_max, double duration, double cfl, double gravity,
    double mu_slope, double mu_flat, double toe_x, double alpha_scale, int* step_count,double* box_state,const double* box_spec,const double* crush_spec, int mode, double* geometry_audit, double* observation) {
    // Low bits retain the original three-parameter API: 0 preload, 1 cube, 2 punch, 3 horizontally guided cube.
    const int body = mode & 3;
    constexpr int post_yield_softening=4, dense_network=8, particle_contact=16, volume_history=32, relaxing_cap=64;
    return advance(n,x,v,fe,tau,affine,J,history,lost,layer,mass,vol0,materials,grid_origin,grid_shape,height,normal,dx,dt_max,duration,cfl,gravity,mu_slope,mu_flat,toe_x,alpha_scale,step_count,body?box_state:nullptr,box_spec,crush_spec,body==2,(mode & post_yield_softening)!=0, (mode & dense_network)!=0, (mode & particle_contact)!=0, (mode & volume_history)!=0, (mode & relaxing_cap)!=0, (mode & 256) ? nullptr : geometry_audit,body==3,(mode & 128)!=0,
        (mode & 256) ? geometry_audit : nullptr, (mode & 512)!=0, observation);
}

extern "C" const char* snow_pore_audited_advance(
    int n, double* x, double* v, double* fe, double* tau, double* affine,
    double* J, double* history, unsigned char* lost, const unsigned char* layer,
    const double* mass, const double* vol0, const double* materials,
    const double* grid_origin, const int* grid_shape, const double* height, const double* normal,
    double dx, double dt_max, double duration, double cfl, double gravity,
    double mu_slope, double mu_flat, double toe_x, double alpha_scale, int* step_count,double* box_state,const double* box_spec,const double* crush_spec, int mode, double* geometry_audit) {
    return snow_pore_observed_advance(n,x,v,fe,tau,affine,J,history,lost,layer,mass,vol0,
        materials,grid_origin,grid_shape,height,normal,dx,dt_max,duration,cfl,gravity,
        mu_slope,mu_flat,toe_x,alpha_scale,step_count,box_state,box_spec,crush_spec,mode,geometry_audit,nullptr);
}

extern "C" const char* snow_pore_advance(
    int n, double* x, double* v, double* fe, double* tau, double* affine,
    double* J, double* history, unsigned char* lost, const unsigned char* layer,
    const double* mass, const double* vol0, const double* materials,
    const double* grid_origin, const int* grid_shape, const double* height, const double* normal,
    double dx, double dt_max, double duration, double cfl, double gravity,
    double mu_slope, double mu_flat, double toe_x, double alpha_scale, int* step_count,double* box_state,const double* box_spec,const double* crush_spec, int mode) {
    return snow_pore_audited_advance(n,x,v,fe,tau,affine,J,history,lost,layer,mass,vol0,
        materials,grid_origin,grid_shape,height,normal,dx,dt_max,duration,cfl,gravity,
        mu_slope,mu_flat,toe_x,alpha_scale,step_count,box_state,box_spec,crush_spec,mode,nullptr);
}
