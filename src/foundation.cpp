#include "pricer/pricing.hpp"

#include <stdexcept>

namespace pricer {

#ifndef PRICER_HAS_ANALYTICAL
double black_scholes(const OptionSpec&) {
    throw std::runtime_error("Black-Scholes implementation is pending");
}
#endif

#ifndef PRICER_HAS_CPU
MonteCarloResult monte_carlo_cpu(const OptionSpec&, const MonteCarloConfig&) {
    throw std::runtime_error("CPU Monte Carlo implementation is pending");
}
#endif

}  // namespace pricer
