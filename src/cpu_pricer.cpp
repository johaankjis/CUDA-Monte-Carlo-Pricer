#include "pricer/detail/pricing.hpp"
#include "pricer/pricing.hpp"

#include <cstdint>
#include <random>

namespace pricer {

MonteCarloResult monte_carlo_cpu(const OptionSpec& option, const MonteCarloConfig& config) {
    detail::validate_option(option);
    detail::validate_config(config);

    const auto det = detail::deterministic_price(option);
    if (det) {
        return detail::deterministic_result(*det, config.paths);
    }

    const auto model = detail::make_payoff_model(option);
    std::mt19937_64 rng(config.seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    detail::Moments moments;
    for (std::uint64_t i = 0; i < config.paths; ++i) {
        moments.add(model.payoff(normal(rng)));
    }

    return detail::finalize(moments, config.paths);
}

}  // namespace pricer
