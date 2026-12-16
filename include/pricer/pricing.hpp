#pragma once

#include <cstdint>

namespace pricer {

enum class OptionKind { Call, Put };

struct OptionSpec {
    OptionKind kind;
    double spot;
    double strike;
    double maturity_years;
    double rate;
    double dividend_yield;
    double volatility;
};

struct MonteCarloConfig {
    std::uint64_t paths;
    std::uint64_t seed;
};

struct MonteCarloResult {
    double estimate;
    double sample_variance;
    double standard_error;
    double ci95_low;
    double ci95_high;
    std::uint64_t paths;
};

double black_scholes(const OptionSpec& option);
MonteCarloResult monte_carlo_cpu(const OptionSpec& option, const MonteCarloConfig& config);

}  // namespace pricer
