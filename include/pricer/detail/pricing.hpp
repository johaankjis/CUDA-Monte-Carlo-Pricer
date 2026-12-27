#pragma once

#include "pricer/pricing.hpp"

#include <cmath>
#include <optional>
#include <stdexcept>

#ifdef __CUDACC__
#define PRICER_HOST_DEVICE __host__ __device__
#else
#define PRICER_HOST_DEVICE
#endif

namespace pricer::detail {

inline void validate_option(const OptionSpec& option) {
    if ((option.kind != OptionKind::Call && option.kind != OptionKind::Put) ||
        !std::isfinite(option.spot) || option.spot <= 0.0 ||
        !std::isfinite(option.strike) || option.strike <= 0.0 ||
        !std::isfinite(option.maturity_years) || option.maturity_years < 0.0 ||
        !std::isfinite(option.rate) || !std::isfinite(option.dividend_yield) ||
        !std::isfinite(option.volatility) || option.volatility < 0.0) {
        throw std::invalid_argument(
            "require finite parameters, positive spot and strike, and nonnegative maturity and volatility");
    }
}

inline void validate_config(const MonteCarloConfig& config) {
    if (config.paths < 2) {
        throw std::invalid_argument("Monte Carlo requires at least two paths");
    }
}

inline double require_finite(double value) {
    if (!std::isfinite(value)) {
        throw std::overflow_error("pricing calculation exceeded the supported numerical range");
    }
    return value;
}

struct PayoffModel {
    OptionKind kind;
    double log_discounted_spot;
    double log_discounted_strike;
    double diffusion;

    PRICER_HOST_DEVICE double payoff(double normal) const {
        const double spot = log_discounted_spot + diffusion * normal;
        const double high = kind == OptionKind::Call ? spot : log_discounted_strike;
        const double low = kind == OptionKind::Call ? log_discounted_strike : spot;
        if (high <= low) {
            return 0.0;
        }
        // expm1 preserves the difference near the strike. The log form also
        // avoids an overflowing intermediate when the payoff still fits.
        return ::exp(high + ::log(-::expm1(low - high)));
    }
};

// The caller validates the option first.
inline PayoffModel make_payoff_model(const OptionSpec& option) {
    const double diffusion = require_finite(option.volatility * std::sqrt(option.maturity_years));
    const double log_spot = std::log(option.spot) - option.dividend_yield * option.maturity_years;
    return {option.kind, require_finite(log_spot - (0.5 * diffusion) * diffusion),
            require_finite(std::log(option.strike) - option.rate * option.maturity_years),
            diffusion};
}

inline std::optional<double> deterministic_price(const OptionSpec& option) {
    if (option.maturity_years == 0.0) {
        const double intrinsic = option.kind == OptionKind::Call ? option.spot - option.strike
                                                                : option.strike - option.spot;
        return intrinsic > 0.0 ? intrinsic : 0.0;
    }
    if (option.volatility == 0.0) {
        return require_finite(make_payoff_model(option).payoff(0.0));
    }
    return std::nullopt;
}

inline MonteCarloResult deterministic_result(double price, std::uint64_t paths) {
    return {price, 0.0, 0.0, price, price, paths};
}

struct Moments {
    std::uint64_t count = 0;
    double mean = 0.0;
    double m2 = 0.0;

    PRICER_HOST_DEVICE void add(double sample) {
        ++count;
        const double delta = sample - mean;
        mean += delta / static_cast<double>(count);
        m2 += delta * (sample - mean);
    }

    PRICER_HOST_DEVICE void merge(const Moments& other) {
        if (other.count == 0) {
            return;
        }
        if (count == 0) {
            *this = other;
            return;
        }
        const auto total = count + other.count;
        const double weight = static_cast<double>(other.count) / static_cast<double>(total);
        const double delta = other.mean - mean;
        m2 += other.m2 + (delta * weight) * delta * static_cast<double>(count);
        mean += delta * weight;
        count = total;
    }
};

inline MonteCarloResult finalize(const Moments& samples, std::uint64_t expected_paths) {
    if (samples.count != expected_paths || samples.count < 2) {
        throw std::logic_error("observation count does not match requested paths");
    }
    if (samples.m2 < 0.0) {
        throw std::runtime_error("pricing calculation yielded a negative second moment");
    }
    const double variance = require_finite(samples.m2 / static_cast<double>(samples.count - 1));
    const double standard_error = std::sqrt(variance / static_cast<double>(samples.count));
    const double half_width = 1.959963984540054 * standard_error;
    return {require_finite(samples.mean), variance, standard_error,
            require_finite(samples.mean - half_width), require_finite(samples.mean + half_width),
            samples.count};
}

}  // namespace pricer::detail

#undef PRICER_HOST_DEVICE
