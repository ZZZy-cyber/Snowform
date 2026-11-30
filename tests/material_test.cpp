#include "../mpm_crush.hpp"
#include "../mpm_punch.hpp"
#include <Eigen/Geometry>
#include <iostream>
#include <stdexcept>

using Eigen::Matrix3d;
using namespace snowmpm;

static void check(bool pass, const char* name) {
    if (!pass) throw std::runtime_error(name);
}

static Matrix3d hydrostatic(double trial_pressure, const Material& m) {
    return Matrix3d::Identity() * std::exp(-trial_pressure / (3.0 * bulk_modulus(m)));
}

static double pressure(const Matrix3d& tau) { return -tau.trace() / 3.0; }

static Matrix3d hencky_strain(const Matrix3d& tensor) {
    Eigen::JacobiSVD<Matrix3d> svd(tensor, Eigen::ComputeFullU);
    return svd.matrixU() * svd.singularValues().array().log().matrix().asDiagonal() * svd.matrixU().transpose();
}

int main() {
    // Gaume et al. 2018, Exp_02, Pa. Each test begins with an independent sample.
    const Material slab{255, 8.5e6, 0.3, 75000, 0.05, 0.5, 30, 0};
    const Material weak{100, 1.0e6, 0.3, 22000, 0.20, 0.5, 0.07, 250};
    Matrix3d elastic, tau;
    History state = initial_history(slab);
    check(std::abs(slab.p0 - consolidation_pressure(slab, state)) < 1e-9, "initial cap");
    Matrix3d rotation = Eigen::AngleAxisd(0.6, Eigen::Vector3d(1, 3, -1).normalized()).toRotationMatrix();
    update_material(slab, false, 1, rotation, state, elastic, tau);
    check(tau.norm() < 1e-7 && (elastic - rotation).norm() < 1e-12, "stress-free rotation");

    Matrix3d small_load = hydrostatic(3200, slab);
    const double initial_h = state.h;
    update_material(slab, false, 1, small_load, state, elastic, tau);
    check(std::abs(pressure(tau) - 3200) < 1e-7 && state.h == initial_h, "Hooke elasticity");
    update_material(slab, false, 1, small_load.inverse() * elastic, state, elastic, tau);
    check(tau.norm() < 1e-7 && state.h == initial_h, "recoverable strain");

    update_material(slab, false, 1, hydrostatic(80000, slab), state, elastic, tau);
    check(std::abs(pressure(tau) - 75000) < 1e-5, "compression intercept");
    check(consolidation_pressure(slab, state) > slab.p0, "compaction hardening");

    state = initial_history(slab);
    Matrix3d mixed = hydrostatic(20000, slab);
    mixed(0, 1) = 0.03;
    update_material(slab, false, 1, mixed, state, elastic, tau);
    const double p = pressure(tau);
    const double q2 = 1.5 * (tau + p * Matrix3d::Identity()).squaredNorm();
    const double residual = (1 + 2 * slab.beta) * q2 + slab.M * slab.M * (p + slab.beta * slab.p0) * (p - slab.p0);
    check(std::abs(residual) / (slab.p0 * slab.p0) < 1e-10 && q2 > 0, "mixed shear-pressure return");
    const Matrix3d gradient = 3.0 * (1 + 2 * slab.beta) * (tau + p * Matrix3d::Identity()) -
        (slab.M * slab.M / 3.0) * (2 * p - (1 - slab.beta) * slab.p0) * Matrix3d::Identity();
    const Matrix3d plastic_increment = hencky_strain(mixed) - hencky_strain(elastic);
    const double gamma = plastic_increment.cwiseProduct(gradient).sum() / gradient.squaredNorm();
    check(gamma > 0 && (plastic_increment - gamma * gradient).norm() < 1e-12, "associated flow rule");
    History rotated_state = initial_history(slab);
    Matrix3d rotated_elastic, rotated_tau;
    update_material(slab, false, 1, rotation * mixed, rotated_state, rotated_elastic, rotated_tau);
    check((rotated_tau - rotation * tau * rotation.transpose()).norm() < 1e-6 &&
          (rotated_elastic - rotation * elastic).norm() < 1e-10, "frame-indifferent mixed plasticity");

    state = initial_history(weak);
    const double increment = 30;
    update_material(weak, true, 1, hydrostatic(weak.p0 + increment, weak), state, elastic, tau);
    check(consolidation_pressure(weak, state) < weak.p0 && !state.cohesion_lost, "weak layer softens under compression");
    History fine = initial_history(weak);
    update_material(weak, true, 0.5, hydrostatic(weak.p0 + increment, weak), fine, elastic, tau);
    check(std::abs((state.h - initial_history(weak).h) - 2 * (fine.h - initial_history(weak).h)) < 1e-11,
          "softening length scale");

    update_material(weak, true, 1, hydrostatic(30000, weak), state, elastic, tau);
    check(state.cohesion_lost && consolidation_pressure(weak, state) == 0, "weak-layer collapse");
    update_material(weak, true, 1, hydrostatic(10000, weak), state, elastic, tau);
    check(tau.norm() < 1e-8 && consolidation_pressure(weak, state) > 0, "frictional recompaction at zero cap");
    update_material(weak, true, 1, hydrostatic(10000, weak), state, elastic, tau);
    check(pressure(tau) > 0 && state.cohesion_lost, "compacted snow carries pressure");
    update_material(weak, true, 1, hydrostatic(-2500, weak), state, elastic, tau);
    check(std::abs(pressure(tau)) < 1e-7 && state.cohesion_lost, "no regained tensile strength");

    state = initial_history(slab);
    update_material(slab, false, 1, hydrostatic(-10000, slab), state, elastic, tau);
    check(std::abs(pressure(tau) + slab.beta * slab.p0) < 1e-6 && state.cohesion_lost, "slab tensile rupture");

    // Crush in one direction without prescribing a lateral plastic displacement.
    const Material loose{125, 100000, .02, 2000, 0, 1, 1, 0};
    const PoreCrush pores{510, .5, 110};
    Matrix3d indentation = Matrix3d::Identity();
    indentation(2, 2) = .75;
    double collapse = 0;
    update_crush(loose, pores, .75, indentation, collapse, elastic, tau);
    const Matrix3d plastic = elastic.inverse() * indentation;
    check(collapse > .1 && std::abs(plastic(2,2) - std::exp(-collapse)) < 1e-8,
          "directional pore closure records irreversible shortening");
    check(std::abs(plastic(0,0)-1.) + std::abs(plastic(1,1)-1.) < 1e-10,
          "unconfined lateral directions do not widen plastically");
    const double used = (1.-std::exp(-collapse))/(1.-loose.density/pores.locking_density);
    const double cap = loose.p0*(1.+pores.hardening_ratio*std::pow(used/(1.-used),2));
    check(std::abs(-tau(2,2)/.75 - cap) < 1e-4, "current-volume hardening pressure");
    double rotated_collapse = 0;
    update_crush(loose, pores, .75, rotation*indentation, rotated_collapse, rotated_elastic, rotated_tau);
    check(std::abs(collapse-rotated_collapse) < 1e-10 &&
          (rotation*tau*rotation.transpose()-rotated_tau).norm() < 1e-7, "objective crushing");
    const double saved = collapse;
    update_crush(loose, pores, plastic.determinant(), Matrix3d::Identity(), collapse, elastic, tau);
    check(collapse == saved && tau.norm() < 1e-10, "unloaded porous sample retains crush history");

    // With the same pore space, prior irreversible shortening reduces the
    // initial load-bearing contribution while keeping a positive residual cap.
    PoreCrush softened{510,.02,110,.28,.08};
    const double previous_crush=.22;
    double h_soft=previous_crush, h_intact=previous_crush;
    const PoreCrush intact{510,.02,110};
    Matrix3d elastic_soft,tau_soft,tau_intact;
    update_crush(loose,softened,.75,indentation,h_soft,elastic_soft,tau_soft);
    update_crush(loose,intact,.75,indentation,h_intact,elastic,tau_intact);
    check(tau_soft(2,2)<0. && tau_soft(2,2)>tau_intact(2,2) && h_soft>h_intact,
          "post-yield softening reduces resistance and retains compressive support");
    const double permanent=h_soft;
    update_crush(loose,softened,.75,Matrix3d::Identity(),h_soft,elastic_soft,tau_soft);
    check(h_soft==permanent && tau_soft.norm()<1.e-9,"unloading cannot restore crushed structure");

    PoreCrush volume_cap=pores;
    volume_cap.volumetric_cap=true;
    double volume_history=0.;
    Matrix3d isochoric=Matrix3d::Identity();
    isochoric(0,0)=1.6;
    isochoric(1,1)=1./1.6;
    update_crush(loose,volume_cap,1.,isochoric,volume_history,elastic,tau);
    check(std::abs(volume_history-std::max(0.,std::log(elastic.determinant())))<1.e-8,
          "pore closure counts the net plastic volume under mixed strain");
    volume_history=0.;
    update_crush(loose,volume_cap,.75,indentation,volume_history,elastic,tau);
    check(volume_history>0. && std::abs(volume_history-std::log(elastic.determinant()/.75))<1.e-8,
          "uniaxial closure agrees with the permanent Jacobian");

    PoreCrush loose_network{510,.02,110};
    PoreCrush packed_network=loose_network;
    packed_network.network_onset_density=160.;
    packed_network.dense_modulus_gain=.5;
    packed_network.dense_tensile_gain=4000.;
    // At fixed total volume a compressed network converts overstress into
    // irreversible shortening, while an unloaded network has no driving stress.
    PoreCrush relaxing=packed_network;
    relaxing.relaxation_s=.02;
    relaxing.relaxed_cap_fraction=.025;
    double plain_h=.8, relaxed_h=.8;
    Matrix3d elastic_plain,stress_plain;
    const Matrix3d confined=Matrix3d::Identity()*.965;
    const double volume_J=std::exp(-.8)*confined.determinant();
    update_crush(loose,packed_network,volume_J,confined,plain_h,elastic_plain,stress_plain,.004);
    update_crush(loose,relaxing,volume_J,confined,relaxed_h,elastic,tau,.004);
    check(tau.norm()<=stress_plain.norm() && relaxed_h>=plain_h,
          "relaxing a compressed network cannot add compressive energy");
    const double unloaded_h=relaxed_h;
    update_crush(loose,relaxing,std::exp(-unloaded_h),Matrix3d::Identity(),relaxed_h,elastic,tau,.004);
    check(tau.norm()<1.e-9 && unloaded_h==relaxed_h,"zero overstress produces no creep");
    double compacted=.8, reference=.8;
    Matrix3d reloading=Matrix3d::Identity();
    reloading(2,2)=.999;
    Matrix3d base_tau;
    update_crush(loose,loose_network,std::exp(-reference)*.999,reloading,reference,elastic,base_tau);
    update_crush(loose,packed_network,std::exp(-compacted)*.999,reloading,compacted,elastic,tau);
    check(tau(2,2)<base_tau(2,2) && compacted==reference,
          "permanently densified skeleton stiffens on a small reload");
    update_crush(loose,packed_network,.999,reloading,compacted,elastic,tau);
    check(tau.isApprox(base_tau,1.e-10),
          "directional crush history alone cannot activate dense elastic stiffness");

    PoreCrush frictional=pores;
    frictional.critical_slope=1.02;frictional.shear_cohesion=55.;
    Matrix3d shear_trial=Matrix3d::Identity();
    shear_trial(0,1)=.025;
    double base_h=0.,shear_h=0.;
    Matrix3d unbounded_e,unbounded_tau;
    update_crush(loose,pores,1.,shear_trial,base_h,unbounded_e,unbounded_tau);
    update_crush(loose,frictional,1.,shear_trial,shear_h,elastic,tau);
    const double mean=tau.trace()/3.;
    const double equivalent=std::sqrt(1.5)*(tau-mean*Matrix3d::Identity()).norm();
    check(std::abs(equivalent-frictional.shear_cohesion-frictional.critical_slope*std::max(0.,-mean))<1e-7,
          "overstressed shear reaches the pressure-dependent frictional envelope");
    check(std::abs(tau.trace()-unbounded_tau.trace())<1e-7 &&
          std::abs(elastic.determinant()-unbounded_e.determinant())<1e-8,
          "non-dilatant shear preserves pressure and elastic volume");

    double cylinder_state[16] = {};
    double cylinder_spec[] = {.048, 2., .32, .12};
    cylinder_state[2] = .19;
    // The optional increase in intact strength under compaction must not heal
    // a previously open crack, including after irreversible pore collapse.
    Material fresh_series{150.,105000.,.008,4150.,1000.,1.,1.6,0.};
    PoreCrush stronger=packed_network;
    stronger.compacted_tension=true;
    const double wc=2.*fresh_series.xi/fresh_series.beta;
    double full_open=wc, closed=0., packed_history=.8, intact_history=.8;
    Matrix3d pull=1.03*Matrix3d::Identity(), separated_tau, compact_tau;
    update_crush(fresh_series,stronger,.45,pull,packed_history,elastic,separated_tau,0.,&full_open,.008);
    update_crush(fresh_series,stronger,.45,pull,intact_history,elastic,compact_tau,0.,&closed,.008);
    check(full_open==wc && separated_tau.norm()<1.e-9 && compact_tau.trace()>0.,
          "compacted crack faces regain no tensile traction at full opening");
    GuidedPunch punch(cylinder_state, cylinder_spec);
    Eigen::Vector3d normal;
    check(std::abs(punch.distance({0,0,.125},normal)-.005) < 1e-10 &&
          normal.isApprox(-Eigen::Vector3d::UnitZ()), "flat base of experimental cylinder");
    check(std::abs(punch.distance({.030,0,.122},normal)-.01) < 1e-10 &&
          normal.isApprox(Eigen::Vector3d(.6,0,-.8)), "round punch corner distance");
    punch.vz = -1.;
    Eigen::Vector3d snow_velocity = Eigen::Vector3d::Zero();
    punch.interact(snow_velocity, .04, -Eigen::Vector3d::UnitZ(), 0.);
    check(std::abs(punch.vz-snow_velocity.z()) < 1.e-12 &&
          std::abs(2.*(punch.vz+1.) + .04*snow_velocity.z()) < 1.e-12,
          "inelastic punch contact conserves vertical momentum");
    bool rejected = false;
    try {
        update_material(slab, false, 1, -Matrix3d::Identity(), state, elastic, tau);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "inverted element rejected");
    std::cout << "Material tests passed: elasticity, objectivity, mixed-mode return, slab hardening, "
                 "weak-layer softening, mesh scaling, collapse and cohesionless reloading.\n";
}
