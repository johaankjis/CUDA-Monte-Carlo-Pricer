#include "pricer/cuda.hpp"
#include "test_support.hpp"

#include <cstdint>
#include <stdexcept>

namespace {

using namespace pricer;

void test_engine(CudaEngine engine) {
    OptionSpec option{OptionKind::Call, 100, 100, 1, 0.05, 0, 0.2};
    for (std::uint64_t paths : {2, 3, 255, 256, 257, 511, 512, 513, 65537}) {
        auto session = make_cuda_session(engine, option, paths);
        const auto trial = session->run(42);
        require(trial.result.paths == paths, "CUDA path count");
        require(std::isfinite(trial.result.estimate), "CUDA finite estimate");
        require(trial.result.sample_variance >= 0, "CUDA nonnegative variance");
        require(trial.device_ms.has_value() && *trial.device_ms >= 0, "CUDA event timer");
        require(trial.blocks != 0 && trial.threads_per_block == 256, "CUDA launch geometry");
    }

    for (auto kind : {OptionKind::Call, OptionKind::Put}) {
        option.kind = kind;
        constexpr std::uint64_t paths = 262145;
        auto session = make_cuda_session(engine, option, paths);
        const double exact = black_scholes(option);
        for (std::uint64_t seed : {42, 9123}) {
            const auto first = session->run(seed).result;
            session->run(seed + 1);
            const auto repeated = session->run(seed).result;
            require(first.estimate == repeated.estimate && first.sample_variance == repeated.sample_variance,
                    "same CUDA engine, session and seed should reproduce statistics");
            require(first.standard_error > 0, "CUDA sampling test needs nonzero variance");
            require_near(first.estimate, exact, 5 * first.standard_error + 1e-10,
                         "CUDA Monte Carlo agrees with Black-Scholes");
            require_near(first.ci95_high - first.estimate,
                         1.959963984540054 * first.standard_error, 1e-12, "CUDA confidence interval");
        }
    }
}

}  // namespace

int main() {
    const pricer::OptionSpec option{pricer::OptionKind::Call, 100, 95, 0, 0.05, 0, 0.20};
    for (const auto engine : {pricer::monte_carlo_cuda_naive, pricer::monte_carlo_cuda_optimized}) {
        const auto deterministic = engine(option, {257, 42});
        require(deterministic.estimate == 5 && deterministic.paths == 257 &&
                    deterministic.standard_error == 0 && deterministic.ci95_low == 5 &&
                    deterministic.ci95_high == 5, "CUDA deterministic branch");
        bool rejected = false;
        try {
            engine(option, {1, 42});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "CUDA rejects one path");
    }
    try {
        test_engine(pricer::CudaEngine::Naive);
        test_engine(pricer::CudaEngine::Optimized);
    } catch (const pricer::CudaUnavailable& error) {
        std::cerr << error.what() << '\n';
        return 77;
    }
}
