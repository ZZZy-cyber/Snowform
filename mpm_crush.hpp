#pragma once
#include "mpm_material.hpp"

namespace snowmpm {
// Isotropic principal-stress crushing. Each yielded compressive direction
// shortens plastically. Free transverse directions have zero plastic strain.
struct PoreCrush {
    double locking_density, hardening_ratio, tensile_strength;
    double residual_ratio = 1., softening_log_strain = .1;
    double dense_tensile_gain=0., dense_modulus_gain=0.;
    double network_onset_density=0.;
    double critical_slope=0., shear_cohesion=0.;
    bool volumetric_cap=false, compacted_tension=false;
    double relaxation_s=0., relaxed_cap_fraction=1.;
};

inline void update_crush(const Material &material, const PoreCrush &law, double J,
                         const Eigen::Matrix3d &trial, double &collapse,
                         Eigen::Matrix3d &elastic, Eigen::Matrix3d &stress, double dt=0.,
                         double* opening=nullptr, double band_width=0.) {
    using Vec = Eigen::Vector3d;
    if (!(trial.determinant() > 0.) || !trial.allFinite())
        throw std::runtime_error("invalid trial elastic deformation");

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(trial, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Vec strain = svd.singularValues().array().log();

    const double pore_volume = 1. - material.density/law.locking_density;
    // Use true permanent volume (Jp = J / det(Fe_trial)) for the load-bearing
    // network. A large distortional strain alone does not make the snow dense.
    double network=0.;
    if (law.network_onset_density>0.) {
        const double compact_density=material.density*std::exp(strain.sum()-std::log(J));
        const double fraction=std::clamp((compact_density-law.network_onset_density)/
                              (law.locking_density-law.network_onset_density),0.,1.);
        network=fraction*fraction;
    }
    const double stiffness=1.+law.dense_modulus_gain*network;
    const double twoG = 2 * shear_modulus(material)*stiffness;
    const double lambda = (bulk_modulus(material)-2*shear_modulus(material)/3.)*stiffness;
    double tensile=law.tensile_strength+law.dense_tensile_gain*network;
    // Optional loss of the initial bonded framework under permanent shortening.
    // Freeze bond strength at the start of this substep; pore hardening stays implicit.
    const double bonded = law.residual_ratio == 1. ? 1. : law.residual_ratio +
        (1.-law.residual_ratio)*std::exp(-collapse/law.softening_log_strain);
    auto strength = [&](double history) {
        const double used = -std::expm1(-history)/pore_volume;
        const double ratio = used/std::max(1.e-8, 1.-used);
        // The cap is a Cauchy pressure. Work in Kirchhoff stresses for the return.
        if (law.network_onset_density>0.) {
            const double ratio2=ratio*ratio;
            return J*material.p0*(bonded+law.hardening_ratio*ratio2*ratio2);
        }
        if (law.residual_ratio==1.)
            return J * material.p0 * (1. + law.hardening_ratio*ratio*ratio);
        return J * (material.p0 * (bonded + law.hardening_ratio*ratio*ratio));
    };
    const Vec trial_tau = (twoG*strain).array() + lambda*strain.sum();
    Vec tau = trial_tau;
    if (opening) {
        // beta and xi in the series entry point are macroscopic peak tensile
        // traction (Pa) and mode-I fracture energy (J/m²). Opening is irreversible.
        // A linear traction-opening curve dissipates peak * wc / 2 per unit area.
        // Calibrated new-snow option: intact compacted material can carry
        // more tension. Keep the reference critical opening fixed, so a
        // fully separated point never regains traction when compressed.
        const double wc=2.*material.xi/material.beta;
        const double peak=material.beta+
            (law.compacted_tension ? law.dense_tensile_gain*network : 0.);
        const double normal_modulus=twoG+lambda;
        const double remaining=std::max(0.,1.-*opening/wc);
        const double over=trial_tau.maxCoeff()/J-peak*remaining;
        if (over>0. && remaining>0.) {
            const double unloading=normal_modulus/(J*band_width)-peak/wc;
            const double increment=unloading>0. ? over/unloading : wc-*opening;
            *opening=std::min(wc,*opening+increment);
        }
        tensile=peak*std::max(0.,1.-*opening/wc);
    }

    if (trial_tau.minCoeff() < -strength(collapse) || trial_tau.maxCoeff() > J*tensile) {
        // For a fixed active set, offset = lambda * sum(elastic log strains).
        // Free axes keep the trial strain; yielded axes keep the limiting stress.
        auto project = [&](double history, Vec &elastic_strain, Vec &principal_stress) {
            const double low = -strength(history), high = J*tensile;
            double offset = lambda*strain.sum();
            for (int iteration = 0; iteration < 6; ++iteration) {
                double sum = 0;
                int fixed = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    const double test = twoG*strain[axis] + offset;
                    if (test < low || test > high) {
                        sum += std::clamp(test, low, high)/twoG;
                        ++fixed;
                    } else {
                        sum += strain[axis];
                    }
                }
                const double next = lambda*sum/(1. + lambda*fixed/twoG);
                const bool converged = std::abs(next-offset) < 1.e-9;
                offset = next;
                if (converged) break;
            }
            principal_stress = (twoG*strain).array() + offset;
            principal_stress = principal_stress.cwiseMax(low).cwiseMin(high);
            elastic_strain = (principal_stress.array()-offset)/twoG;
            // A shearing or dilating point need not close its pores. Track the
            // largest irreversible volume loss, including all three directions.
            if (law.volumetric_cap)
                return std::max(0.,elastic_strain.sum()-std::log(J)-collapse);
            return (elastic_strain-strain).cwiseMax(0.).sum();
        };
        Vec corrected;
        const double increment = project(collapse, corrected, tau);
        if (increment > 1.e-10) {
            // Find a history consistent with the yield pressure at the end of the step.
            double lo = collapse, hi = collapse+increment, history = hi;
            for (int iteration = 0; iteration < 18; ++iteration) {
                const double residual = history - collapse - project(history, corrected, tau);
                if (std::abs(residual) < 1.e-8) break;
                if (residual > 0.) hi = history;
                else lo = history;
                const double proposal = history-residual;
                history = (proposal > lo && proposal < hi) ? proposal : .5*(lo+hi);
            }
            collapse += project(history, corrected, tau);
        }
        elastic = svd.matrixU()*corrected.array().exp().matrix().asDiagonal()*svd.matrixV().transpose();
    } else {
        elastic = trial;
    }
    if (law.relaxation_s>0. && network>0.) {
        // Exponential integration of compressive overstress relaxation in the
        // packed skeleton. The equilibrium pressure hardens with permanent
        // pore closure, so the material can still support a static load.
        const double equilibrium=-law.relaxed_cap_fraction*strength(collapse);
        const Vec excess=(equilibrium-tau.array()).max(0.).matrix();
        if (excess.maxCoeff()>0.) {
            const Vec old_tau=tau;
            tau+=(-std::expm1(-dt*std::sqrt(network)/law.relaxation_s))*excess;
            auto compliance=[&](const Vec& t)->Vec{
                return (t.array()-lambda*t.sum()/(twoG+3.*lambda))/twoG;
            };
            const Vec corrected=compliance(tau);
            collapse+=std::max(0.,(corrected-compliance(old_tau)).sum());
            elastic=svd.matrixU()*corrected.array().exp().matrix().asDiagonal()*svd.matrixV().transpose();
        }
    }
    if (law.critical_slope>0.) {
        // Non-dilatant frictional slip. Preserve mean stress and elastic volume.
        const double mean=tau.mean();
        const Vec deviator=tau.array()-mean;
        const double q=std::sqrt(1.5)*deviator.norm();
        const double yield=J*law.shear_cohesion+law.critical_slope*std::max(0.,-mean);
        if (q>yield) {
            tau=(mean+(yield/q)*deviator.array()).matrix();
            const Vec logs=(tau.array()-lambda*tau.sum()/(twoG+3.*lambda))/twoG;
            elastic=svd.matrixU()*logs.array().exp().matrix().asDiagonal()*svd.matrixV().transpose();
        }
    }
    stress = svd.matrixU()*tau.asDiagonal()*svd.matrixU().transpose();
}
} // namespace snowmpm
