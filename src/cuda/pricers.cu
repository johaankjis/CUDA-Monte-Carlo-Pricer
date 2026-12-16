#include "pricer/cuda.hpp"

namespace pricer {

std::unique_ptr<CudaSession> make_cuda_session(CudaEngine, const OptionSpec&, std::uint64_t) {
    throw CudaUnavailable("CUDA implementation is pending");
}

MonteCarloResult monte_carlo_cuda_naive(const OptionSpec& option, const MonteCarloConfig& config) {
    return make_cuda_session(CudaEngine::Naive, option, config.paths)->run(config.seed).result;
}

MonteCarloResult monte_carlo_cuda_optimized(const OptionSpec& option, const MonteCarloConfig& config) {
    return make_cuda_session(CudaEngine::Optimized, option, config.paths)->run(config.seed).result;
}

}  // namespace pricer
