#include "pricer/pricing.hpp"
#include "pricer/detail/pricing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pricer {

double black_scholes(const OptionSpec& option) {
    detail::validate_option(option);
    if (const auto deterministic = detail::deterministic_price(option)) {
        return *deterministic;
    }

    // The analytical reference can use wider intermediates where available.
    const long double spot = option.spot;
    const long double strike = option.strike;
    const long double maturity = option.maturity_years;
    const long double rate_time = static_cast<long double>(option.rate) * maturity;
    const long double yield_time = static_cast<long double>(option.dividend_yield) * maturity;
    const long double diffusion = static_cast<long double>(option.volatility) * std::sqrt(maturity);
    const long double log_spot = std::log(spot);
    const long double log_strike = std::log(strike);
    const long double log_ratio = std::abs(spot - strike) <= 0.5L * strike
                                      ? std::log1p((spot - strike) / strike)
                                      : log_spot - log_strike;
    const long double log_moneyness = log_ratio + (rate_time - yield_time);
    const long double discounted_spot = std::exp(log_spot - yield_time);
    const long double discounted_strike = std::exp(log_strike - rate_time);

    const long double sqrt_two = std::sqrt(2.0L);
    long double price;
    if (log_moneyness == 0) {
        // At the forward strike the CDF difference has a single erf form.
        price = discounted_spot * std::erf(diffusion / (2 * sqrt_two));
    } else {
        const long double center = log_moneyness / diffusion;
        const long double d1 = center + diffusion / 2;
        const long double d2 = center - diffusion / 2;
        const auto cdf = [sqrt_two](long double x) { return 0.5L * std::erfc(-x / sqrt_two); };
        price = option.kind == OptionKind::Call
                    ? discounted_spot * cdf(d1) - discounted_strike * cdf(d2)
                    : discounted_strike * cdf(-d2) - discounted_spot * cdf(-d1);
    }
    if (!std::isfinite(price) || price > std::numeric_limits<double>::max()) {
        throw std::overflow_error("Black-Scholes price exceeded the supported numerical range");
    }
    return static_cast<double>(std::max(0.0L, price));
}

}  // namespace pricer
