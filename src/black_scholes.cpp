#include "pricer/detail/pricing.hpp"
#include "pricer/pricing.hpp"

#include <cmath>

namespace pricer {

double black_scholes(const OptionSpec& option) {
    detail::validate_option(option);

    const auto det = detail::deterministic_price(option);
    if (det) {
        return *det;
    }

    const double S = option.spot;
    const double K = option.strike;
    const double T = option.maturity_years;
    const double r = option.rate;
    const double q = option.dividend_yield;
    const double sigma = option.volatility;

    const double sqrtT = std::sqrt(T);
    const double sigma_sqrtT = detail::require_finite(sigma * sqrtT);

    const double d1 = detail::require_finite(
        (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sigma_sqrtT);
    const double d2 = d1 - sigma_sqrtT;

    // N(x) = 0.5 * erfc(-x / sqrt(2))
    const auto normal_cdf = [](double x) -> double {
        return 0.5 * std::erfc(-x / M_SQRT2);
    };

    const double Nd1 = normal_cdf(d1);
    const double Nd2 = normal_cdf(d2);
    const double Nnd1 = normal_cdf(-d1);
    const double Nnd2 = normal_cdf(-d2);

    const double discount = detail::require_finite(std::exp(-r * T));
    const double yield_discount = detail::require_finite(std::exp(-q * T));

    double price;
    if (option.kind == OptionKind::Call) {
        price = S * yield_discount * Nd1 - K * discount * Nd2;
    } else {
        price = K * discount * Nnd2 - S * yield_discount * Nnd1;
    }

    return detail::require_finite(price);
}

}  // namespace pricer
