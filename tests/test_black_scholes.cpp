#include "pricer/detail/pricing.hpp"
#include "pricer/pricing.hpp"

#include "test_support.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

// ATM fixture: S=100, K=100, T=1, r=0.05, q=0, sigma=0.2
pricer::OptionSpec atm_call() {
    return {pricer::OptionKind::Call, 100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
}

pricer::OptionSpec atm_put() {
    return {pricer::OptionKind::Put, 100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
}

void test_atm_call() {
    const double price = pricer::black_scholes(atm_call());
    require_near(price, 10.4505835721856, 1e-10, "ATM call");
}

void test_atm_put() {
    const double price = pricer::black_scholes(atm_put());
    require_near(price, 5.5735260222570, 1e-10, "ATM put");
}

void test_put_call_parity() {
    // C - P = S*exp(-q*T) - K*exp(-r*T)
    const double C = pricer::black_scholes(atm_call());
    const double P = pricer::black_scholes(atm_put());
    const double S = 100.0, K = 100.0, T = 1.0, r = 0.05, q = 0.0;
    const double lhs = C - P;
    const double rhs = S * std::exp(-q * T) - K * std::exp(-r * T);
    require_near(lhs, rhs, 1e-10, "put-call parity no yield");
}

void test_put_call_parity_with_yield() {
    pricer::OptionSpec spec_call{pricer::OptionKind::Call, 100.0, 100.0, 1.0, 0.05, 0.03, 0.2};
    pricer::OptionSpec spec_put{pricer::OptionKind::Put, 100.0, 100.0, 1.0, 0.05, 0.03, 0.2};
    const double C = pricer::black_scholes(spec_call);
    const double P = pricer::black_scholes(spec_put);
    const double S = 100.0, K = 100.0, T = 1.0, r = 0.05, q = 0.03;
    const double lhs = C - P;
    const double rhs = S * std::exp(-q * T) - K * std::exp(-r * T);
    require_near(lhs, rhs, 1e-10, "put-call parity with yield");
}

void test_zero_maturity() {
    // ITM call: S > K
    pricer::OptionSpec itm_call{pricer::OptionKind::Call, 110.0, 100.0, 0.0, 0.05, 0.0, 0.2};
    const double price = pricer::black_scholes(itm_call);
    require_near(price, 10.0, 1e-10, "zero maturity ITM call");

    // OTM call: S < K
    pricer::OptionSpec otm_call{pricer::OptionKind::Call, 90.0, 100.0, 0.0, 0.05, 0.0, 0.2};
    require_near(pricer::black_scholes(otm_call), 0.0, 1e-10, "zero maturity OTM call");

    // ITM put
    pricer::OptionSpec itm_put{pricer::OptionKind::Put, 90.0, 100.0, 0.0, 0.05, 0.0, 0.2};
    require_near(pricer::black_scholes(itm_put), 10.0, 1e-10, "zero maturity ITM put");

    // ATM at zero maturity
    pricer::OptionSpec atm_zero{pricer::OptionKind::Call, 100.0, 100.0, 0.0, 0.05, 0.0, 0.2};
    require_near(pricer::black_scholes(atm_zero), 0.0, 1e-10, "zero maturity ATM call");
}

void test_zero_volatility() {
    // Zero vol, ITM call: deterministic forward, discount payoff
    pricer::OptionSpec spec{pricer::OptionKind::Call, 100.0, 90.0, 1.0, 0.05, 0.0, 0.0};
    const double expected = 100.0 * std::exp(0.05) - 90.0;
    const double discounted = expected * std::exp(-0.05);
    // Actually S*exp((r-q)*T) - K discounted: exp(-rT)*(S*exp((r-q)*T) - K) = S*exp(-qT) - K*exp(-rT)
    const double exact = 100.0 * std::exp(0.0) - 90.0 * std::exp(-0.05);
    require_near(pricer::black_scholes(spec), exact, 1e-10, "zero vol ITM call");

    // Zero vol, OTM call
    pricer::OptionSpec otm{pricer::OptionKind::Call, 90.0, 100.0, 1.0, 0.05, 0.0, 0.0};
    require_near(pricer::black_scholes(otm), 0.0, 1e-10, "zero vol OTM call");

    // Zero vol, ITM put
    pricer::OptionSpec put_itm{pricer::OptionKind::Put, 90.0, 100.0, 1.0, 0.05, 0.0, 0.0};
    const double put_exact = 100.0 * std::exp(-0.05) - 90.0;
    require_near(pricer::black_scholes(put_itm), put_exact, 1e-10, "zero vol ITM put");
}

void test_invalid_parameters() {
    // Negative spot
    bool caught = false;
    try {
        pricer::OptionSpec bad{pricer::OptionKind::Call, -100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
        pricer::black_scholes(bad);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "negative spot should throw");

    // Zero strike
    caught = false;
    try {
        pricer::OptionSpec bad{pricer::OptionKind::Call, 100.0, 0.0, 1.0, 0.05, 0.0, 0.2};
        pricer::black_scholes(bad);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "zero strike should throw");

    // Negative maturity
    caught = false;
    try {
        pricer::OptionSpec bad{pricer::OptionKind::Call, 100.0, 100.0, -1.0, 0.05, 0.0, 0.2};
        pricer::black_scholes(bad);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "negative maturity should throw");

    // Negative volatility
    caught = false;
    try {
        pricer::OptionSpec bad{pricer::OptionKind::Call, 100.0, 100.0, 1.0, 0.05, 0.0, -0.2};
        pricer::black_scholes(bad);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "negative volatility should throw");

    // Infinite spot
    caught = false;
    try {
        pricer::OptionSpec bad{pricer::OptionKind::Call, INFINITY, 100.0, 1.0, 0.05, 0.0, 0.2};
        pricer::black_scholes(bad);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "infinite spot should throw");

    // NaN rate
    caught = false;
    try {
        pricer::OptionSpec bad{pricer::OptionKind::Call, 100.0, 100.0, 1.0, NAN, 0.0, 0.2};
        pricer::black_scholes(bad);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "NaN rate should throw");
}

void test_dividend_yield() {
    // Higher dividend yield should lower call price, raise put price
    pricer::OptionSpec no_div{pricer::OptionKind::Call, 100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
    pricer::OptionSpec with_div{pricer::OptionKind::Call, 100.0, 100.0, 1.0, 0.05, 0.03, 0.2};
    const double p0 = pricer::black_scholes(no_div);
    const double p1 = pricer::black_scholes(with_div);
    require(p1 < p0, "dividend yield should lower call price");

    pricer::OptionSpec put_no_div{pricer::OptionKind::Put, 100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
    pricer::OptionSpec put_with_div{pricer::OptionKind::Put, 100.0, 100.0, 1.0, 0.05, 0.03, 0.2};
    const double pp0 = pricer::black_scholes(put_no_div);
    const double pp1 = pricer::black_scholes(put_with_div);
    require(pp1 > pp0, "dividend yield should raise put price");
}

void test_tiny_at_the_money_volatility() {
    const pricer::OptionSpec option{pricer::OptionKind::Call, 100, 100, 1, 0, 0, 1e-20};
    require_near(pricer::black_scholes(option), 3.989422804014327e-19, 1e-33,
                 "ATM formula preserves the small positive time value");
}

}  // namespace

int main() {
    test_atm_call();
    test_atm_put();
    test_put_call_parity();
    test_put_call_parity_with_yield();
    test_zero_maturity();
    test_zero_volatility();
    test_invalid_parameters();
    test_dividend_yield();
    test_tiny_at_the_money_volatility();
    return 0;
}
