#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace snowmpm {

// SI units. M is the critical-state slope, not the terrain friction coefficient.
struct Material {
    double density, young, poisson, p0, beta, M, xi, alpha;
};

struct History {
    double h;           // Preconsolidation offset plus signed plastic log volume.
    bool cohesion_lost; // Failure is irreversible on the timescale of a dry avalanche.
};

inline double bulk_modulus(const Material& m) {
    return m.young / (3.0 * (1.0 - 2.0 * m.poisson));
}
inline double shear_modulus(const Material& m) {
    return m.young / (2.0 * (1.0 + m.poisson));
}

inline void validate_material(const Material& m) {
    for (double value : {m.density, m.young, m.poisson, m.p0, m.beta, m.M, m.xi, m.alpha}) {
        if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite snow material parameter");
    }
    if (m.density <= 0 || m.young <= 0 || m.poisson <= -1 || m.poisson >= 0.5 ||
        m.p0 < 0 || m.beta < 0 || m.M <= 0 || m.xi <= 0 || m.alpha < 0) {
        throw std::invalid_argument("Invalid elastic, strength or hardening parameter");
    }
}

inline History initial_history(const Material& m) {
    validate_material(m);
    return {-std::asinh(m.p0 / bulk_modulus(m)) / m.xi, m.p0 == 0.0};
}

inline double consolidation_pressure(const Material& m, const History& history) {
    const double cap = bulk_modulus(m) * std::sinh(m.xi * std::max(-history.h, 0.0));
    if (!std::isfinite(cap)) throw std::runtime_error("Snow consolidation pressure overflow");
    return cap;
}

// Gaume et al. (2018), eqs. 3, 12-17. In centered ellipse coordinates the
// compliance-metric projection scales p by 1/(1+y) and q by 1/(1+ratio*y).
// Eliminating the two stresses leaves a monotone scalar equation for y >= 0.
inline double return_multiplier(double u, double v, double ratio) {
    const double radial_excess = std::hypot(u, v) - 1.0;
    if (radial_excess <= 0) return 0.0;
    double lower = radial_excess / std::max(1.0, ratio);
    double upper = radial_excess / std::min(1.0, ratio);
    double y = lower;
    for (int iteration = 0; iteration < 64; ++iteration) {
        const double dp = 1.0 + y, dq = 1.0 + ratio * y;
        const double p = u / dp, q = v / dq;
        const double residual = p * p + q * q - 1.0;
        if (std::abs(residual) <= 2e-12) return y;
        if (residual > 0) lower = y; else upper = y;
        const double slope = -2.0 * (p * p / dp + q * q * ratio / dq);
        const double candidate = y - residual / slope;
        y = (candidate > lower && candidate < upper) ? candidate : 0.5 * (lower + upper);
    }
    throw std::runtime_error("Snow plastic return did not converge");
}

// The return uses the yield surface at the start of the increment; history
// evolves after projection, as in Gaume et al., eqs. 18-19. Input trial is Fe.
inline void update_material(const Material& m, bool weak, double alpha_scale,
                            const Eigen::Matrix3d& trial, History& history,
                            Eigen::Matrix3d& elastic, Eigen::Matrix3d& tau) {
    const double determinant = trial.determinant();
    if (!std::isfinite(determinant) || determinant <= 0.0 || !std::isfinite(history.h) ||
        !std::isfinite(alpha_scale) || alpha_scale <= 0) {
        throw std::runtime_error("Invalid snow deformation or softening scale");
    }
    const double K = bulk_modulus(m), G = shear_modulus(m);
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(trial, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (svd.singularValues().minCoeff() <= 0) throw std::runtime_error("Singular snow deformation");
    const Eigen::Vector3d strain = svd.singularValues().array().log();
    const double p_trial = -K * strain.sum();
    const Eigen::Vector3d dev_trial = (2.0 * G) * (strain.array() - strain.mean()).matrix();
    const double q_trial = std::sqrt(1.5) * dev_trial.norm();
    const double cap = consolidation_pressure(m, history);
    const double beta = history.cohesion_lost ? 0.0 : m.beta;
    const double shape = 1.0 + 2.0 * beta;
    const double center = 0.5 * (1.0 - beta) * cap;
    const double radius = 0.5 * (1.0 + beta) * cap;
    const double q_scaled = q_trial * std::sqrt(shape) / m.M;
    const bool yielding = std::hypot(p_trial - center, q_scaled) > radius;

    double p = p_trial;
    Eigen::Vector3d deviator = dev_trial;
    if (yielding) {
        if (radius == 0.0) {
            p = 0.0;
            deviator.setZero();
        } else {
            const double ratio = 3.0 * G * shape / (K * m.M * m.M);
            const double y = return_multiplier((p_trial - center) / radius, q_scaled / radius, ratio);
            p = center + (p_trial - center) / (1.0 + y);
            deviator /= 1.0 + ratio * y;
        }
        const Eigen::Vector3d corrected = (deviator.array() / (2.0 * G) - p / (3.0 * K)).matrix();
        elastic = svd.matrixU() * corrected.array().exp().matrix().asDiagonal() * svd.matrixV().transpose();
        // Negative plastic log-volume denotes compaction. Before failure weak
        // snow instead softens under either sign of this plastic increment.
        const double plastic_volume = (p - p_trial) / K;
        history.h += (weak && !history.cohesion_lost)
            ? m.alpha * alpha_scale * std::abs(plastic_volume) : plastic_volume;
        if (!history.cohesion_lost && history.h >= 0.0) {
            // Resolve complete softening as a transition to the zero cap. This
            // applies also to a slab ruptured in tension: it cannot rebond on contact.
            history.h = 0.0;
            history.cohesion_lost = true;
        }
    } else {
        elastic = trial;
    }
    tau = svd.matrixU() * (deviator.array() - p).matrix().asDiagonal() * svd.matrixU().transpose();
    if (!elastic.allFinite() || !tau.allFinite() || !std::isfinite(history.h)) {
        throw std::runtime_error("Nonfinite snow constitutive result");
    }
}

}  // namespace snowmpm
