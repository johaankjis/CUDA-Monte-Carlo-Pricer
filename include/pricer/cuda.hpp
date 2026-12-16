#pragma once

#include "pricer/pricing.hpp"

#include <memory>
#include <optional>
#include <stdexcept>

namespace pricer {

class CudaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class CudaUnavailable : public CudaError {
public:
    using CudaError::CudaError;
};

enum class CudaEngine { Naive, Optimized };

struct CudaTrial {
    MonteCarloResult result;
    std::optional<double> device_ms;
    unsigned blocks;
    unsigned threads_per_block;
};

class CudaSession {
public:
    virtual ~CudaSession() = default;
    virtual CudaTrial run(std::uint64_t seed) = 0;
};

// The session is used serially on the creating thread. It owns reusable resources.
std::unique_ptr<CudaSession> make_cuda_session(CudaEngine engine, const OptionSpec& option,
                                               std::uint64_t paths);
MonteCarloResult monte_carlo_cuda_naive(const OptionSpec& option, const MonteCarloConfig& config);
MonteCarloResult monte_carlo_cuda_optimized(const OptionSpec& option,
                                           const MonteCarloConfig& config);

}  // namespace pricer
