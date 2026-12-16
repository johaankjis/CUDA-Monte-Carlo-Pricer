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

// Representative call/put cases with adequate expected nonzero payoffs
pricer::OptionSpec representative_call() {
    return {pricer::OptionKind::Call, 100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
}

pricer::OptionSpec representative_put() {
    return {pricer::OptionKind::Put, 100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
}

void test_reproducibility() {
    // Same seed produces same result
    pricer::MonteCarloConfig cfg{1000, 42};
    const auto r1 = pricer::monte_carlo_cpu(atm_call(), cfg);
    const auto r2 = pricer::monte_carlo_cpu(atm_call(), cfg);
    require(r1.estimate == r2.estimate, "same seed should give same estimate");
    require(r1.sample_variance == r2.sample_variance, "same seed should give same variance");
    require(r1.paths == r2.paths, "same seed should give same path count");
}

void test_path_count_preserved() {
    pricer::MonteCarloConfig cfg{10000, 123};
    const auto r = pricer::monte_carlo_cpu(atm_call(), cfg);
    require(r.paths == 10000, "paths should match requested count");
}

void test_deterministic_zero_maturity() {
    pricer::OptionSpec spec{pricer::OptionKind::Call, 110.0, 100.0, 0.0, 0.05, 0.0, 0.2};
    pricer::MonteCarloConfig cfg{1000, 42};
    const auto r = pricer::monte_carlo_cpu(spec, cfg);
    require_near(r.estimate, 10.0, 1e-10, "zero maturity MC call");
    require_near(r.sample_variance, 0.0, 1e-10, "zero maturity MC variance");
    require_near(r.standard_error, 0.0, 1e-10, "zero maturity MC se");
    require_near(r.ci95_low, 10.0, 1e-10, "zero maturity MC ci low");
    require_near(r.ci95_high, 10.0, 1e-10, "zero maturity MC ci high");
    require(r.paths == 1000, "zero maturity MC paths");
}

void test_deterministic_zero_volatility() {
    // Zero vol, ITM call: S*exp(-qT) - K*exp(-rT)
    pricer::OptionSpec spec{pricer::OptionKind::Call, 100.0, 90.0, 1.0, 0.05, 0.0, 0.0};
    pricer::MonteCarloConfig cfg{1000, 42};
    const auto r = pricer::monte_carlo_cpu(spec, cfg);
    const double expected = 100.0 * std::exp(0.0) - 90.0 * std::exp(-0.05);
    require_near(r.estimate, expected, 1e-10, "zero vol MC call");
    require_near(r.sample_variance, 0.0, 1e-10, "zero vol MC variance");
    require_near(r.standard_error, 0.0, 1e-10, "zero vol MC se");
    require(r.paths == 1000, "zero vol MC paths");
}

void test_invalid_parameters() {
    // Less than 2 paths
    bool caught = false;
    try {
        pricer::MonteCarloConfig cfg{1, 42};
        pricer::monte_carlo_cpu(atm_call(), cfg);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "less than 2 paths should throw");

    // Zero paths
    caught = false;
    try {
        pricer::MonteCarloConfig cfg{0, 42};
        pricer::monte_carlo_cpu(atm_call(), cfg);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "zero paths should throw");

    // Invalid option
    caught = false;
    try {
        pricer::OptionSpec bad{pricer::OptionKind::Call, -100.0, 100.0, 1.0, 0.05, 0.0, 0.2};
        pricer::MonteCarloConfig cfg{1000, 42};
        pricer::monte_carlo_cpu(bad, cfg);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "invalid option in MC should throw");
}

void test_finite_statistics() {
    pricer::MonteCarloConfig cfg{100000, 99};
    const auto r = pricer::monte_carlo_cpu(atm_call(), cfg);
    require(std::isfinite(r.estimate), "estimate should be finite");
    require(std::isfinite(r.sample_variance), "variance should be finite");
    require(std::isfinite(r.standard_error), "standard error should be finite");
    require(std::isfinite(r.ci95_low), "ci95_low should be finite");
    require(std::isfinite(r.ci95_high), "ci95_high should be finite");
    require(r.sample_variance >= 0.0, "variance should be nonnegative");
    require(r.standard_error >= 0.0, "standard error should be nonnegative");
    require(r.ci95_low <= r.estimate, "ci low <= estimate");
    require(r.ci95_high >= r.estimate, "ci high >= estimate");
}

void test_known_moments() {
    // Independently verify Welford against known observations
    pricer::detail::Moments m;
    // Sequence: 2, 4, 4, 4, 5, 5, 7, 9
    m.add(2.0);
    m.add(4.0);
    m.add(4.0);
    m.add(4.0);
    m.add(5.0);
    m.add(5.0);
    m.add(7.0);
    m.add(9.0);

    require(m.count == 8, "count should be 8");
    // mean = 40/8 = 5.0
    require_near(m.mean, 5.0, 1e-14, "known mean");
    // sample variance = M2/(N-1), M2 = sum(x_i - mean)^2 = 9+1+1+1+0+0+4+16 = 32
    // sample variance = 32/7
    const double expected_var = 32.0 / 7.0;
    require_near(m.m2, 32.0, 1e-14, "known M2");
    require_near(m.m2 / static_cast<double>(m.count - 1), expected_var, 1e-14, "known sample variance");
}

void test_constant_moments() {
    pricer::detail::Moments m;
    m.add(3.0);
    m.add(3.0);
    m.add(3.0);
    require(m.count == 3, "constant count");
    require_near(m.mean, 3.0, 1e-14, "constant mean");
    require_near(m.m2, 0.0, 1e-14, "constant M2");
}

void test_fixed_seed_call_agreement() {
    // 262144 paths, fixed seed, check |estimate - analytical| < 5*SE + 1e-10
    const std::uint64_t paths = 262144;
    const std::uint64_t seed = 42;
    const double analytical = pricer::black_scholes(representative_call());
    pricer::MonteCarloConfig cfg{paths, seed};
    const auto r = pricer::monte_carlo_cpu(representative_call(), cfg);
    const double err = std::abs(r.estimate - analytical);
    const double bound = 5.0 * r.standard_error + 1e-10;
    require(err < bound, "call: price error within 5 SE + 1e-10");
    require(r.standard_error > 0.0, "call: positive SE for stochastic case");
    require(std::isfinite(r.ci95_low) && std::isfinite(r.ci95_high), "call: finite CI");
}

void test_fixed_seed_put_agreement() {
    const std::uint64_t paths = 262144;
    const std::uint64_t seed = 42;
    const double analytical = pricer::black_scholes(representative_put());
    pricer::MonteCarloConfig cfg{paths, seed};
    const auto r = pricer::monte_carlo_cpu(representative_put(), cfg);
    const double err = std::abs(r.estimate - analytical);
    const double bound = 5.0 * r.standard_error + 1e-10;
    require(err < bound, "put: price error within 5 SE + 1e-10");
    require(r.standard_error > 0.0, "put: positive SE for stochastic case");
}

void test_different_seeds_differ() {
    pricer::MonteCarloConfig cfg1{10000, 1};
    pricer::MonteCarloConfig cfg2{10000, 2};
    const auto r1 = pricer::monte_carlo_cpu(atm_call(), cfg1);
    const auto r2 = pricer::monte_carlo_cpu(atm_call(), cfg2);
    require(r1.estimate != r2.estimate, "different seeds should give different estimates");
}

void test_ci95_width() {
    // CI width should be approximately 2 * 1.959963984540054 * SE
    pricer::MonteCarloConfig cfg{100000, 77};
    const auto r = pricer::monte_carlo_cpu(atm_call(), cfg);
    const double ci_width = r.ci95_high - r.ci95_low;
    const double expected_width = 2.0 * 1.959963984540054 * r.standard_error;
    require_near(ci_width, expected_width, 1e-12, "CI95 width");
}

void test_put_with_yield() {
    pricer::OptionSpec spec{pricer::OptionKind::Put, 100.0, 100.0, 1.0, 0.05, 0.03, 0.2};
    pricer::MonteCarloConfig cfg{262144, 100};
    const double analytical = pricer::black_scholes(spec);
    const auto r = pricer::monte_carlo_cpu(spec, cfg);
    const double err = std::abs(r.estimate - analytical);
    const double bound = 5.0 * r.standard_error + 1e-10;
    require(err < bound, "put with yield: price error within 5 SE + 1e-10");
}

}  // namespace

int main() {
    test_reproducibility();
    test_path_count_preserved();
    test_deterministic_zero_maturity();
    test_deterministic_zero_volatility();
    test_invalid_parameters();
    test_finite_statistics();
    test_known_moments();
    test_constant_moments();
    test_fixed_seed_call_agreement();
    test_fixed_seed_put_agreement();
    test_different_seeds_differ();
    test_ci95_width();
    test_put_with_yield();
    return 0;
}
