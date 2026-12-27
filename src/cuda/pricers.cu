#include "pricer/cuda.hpp"
#include "pricer/detail/pricing.hpp"

#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace pricer {
namespace {

using detail::Moments;
using detail::PayoffModel;
using Count = std::uint64_t;
constexpr unsigned block_size = 256;
constexpr unsigned warp_size = 32;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw CudaError(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check_curand(curandStatus_t status, const char* operation) {
    if (status != CURAND_STATUS_SUCCESS) {
        throw CudaError(std::string(operation) + ": cuRAND status " + std::to_string(status));
    }
}

unsigned device_multiprocessors() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        throw CudaUnavailable("an NVIDIA GPU and compatible CUDA driver are required");
    }
    check_cuda(status, "cudaGetDeviceCount");
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    int multiprocessors = 0;
    check_cuda(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device),
               "cudaDeviceGetAttribute(multiprocessor count)");
    return static_cast<unsigned>(multiprocessors);
}

template <typename Value>
std::size_t byte_size(Count count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Value)) {
        throw std::overflow_error("CUDA buffer size exceeds the addressable range");
    }
    return static_cast<std::size_t>(count) * sizeof(Value);
}

Count blocks_for(Count paths) {
    return paths / block_size + (paths % block_size != 0);
}

Count even_count(Count paths) {
    if (paths == std::numeric_limits<Count>::max()) {
        throw std::overflow_error("cuRAND normal count cannot be rounded up");
    }
    return paths + (paths % 2);
}

class Stream {
public:
    Stream() {
        check_cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "cudaStreamCreate");
    }
    ~Stream() { cudaStreamDestroy(value); }

    cudaStream_t value{};
};

class Event {
public:
    Event() { check_cuda(cudaEventCreate(&value), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(value); }

    cudaEvent_t value{};
};

template <typename Value>
class DeviceBuffer {
public:
    explicit DeviceBuffer(Count elements) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&value), byte_size<Value>(elements)),
                   "cudaMalloc");
    }
    ~DeviceBuffer() { cudaFree(value); }

    Value* value = nullptr;
};

class Generator {
public:
    explicit Generator(cudaStream_t stream) {
        check_curand(curandCreateGenerator(&value, CURAND_RNG_PSEUDO_XORWOW),
                     "curandCreateGenerator(XORWOW)");
        try {
            check_curand(curandSetStream(value, stream), "curandSetStream");
            check_curand(curandSetGeneratorOrdering(value, CURAND_ORDERING_PSEUDO_LEGACY),
                         "curandSetGeneratorOrdering");
        } catch (...) {
            curandDestroyGenerator(value);
            throw;
        }
    }
    ~Generator() { curandDestroyGenerator(value); }

    curandGenerator_t value{};
};

__global__ void naive_discounted_payoffs(PayoffModel model, const double* normals,
                                        double* payoffs, Count paths) {
    const auto stride = static_cast<Count>(gridDim.x) * blockDim.x;
    Count index = static_cast<Count>(blockIdx.x) * blockDim.x + threadIdx.x;
    while (index < paths) {
        payoffs[index] = model.payoff(normals[index]);
        if (paths - index <= stride) {
            break;
        }
        index += stride;
    }
}

struct PartialView {
    Count* counts;
    double* means;
    double* m2s;

    __device__ Moments read(unsigned index) const {
        return {counts[index], means[index], m2s[index]};
    }

    __device__ void write(unsigned index, const Moments& moments) const {
        counts[index] = moments.count;
        means[index] = moments.mean;
        m2s[index] = moments.m2;
    }
};

struct Partials {
    explicit Partials(unsigned size) : counts(size), means(size), m2s(size) {}

    PartialView view() const { return {counts.value, means.value, m2s.value}; }

    DeviceBuffer<Count> counts;
    DeviceBuffer<double> means;
    DeviceBuffer<double> m2s;
};

__device__ Moments warp_reduce(Moments moments) {
    const unsigned lane = threadIdx.x % warp_size;
    for (unsigned offset = warp_size / 2; offset != 0; offset /= 2) {
        const Moments other{
            __shfl_down_sync(0xffffffff, static_cast<unsigned long long>(moments.count), offset),
            __shfl_down_sync(0xffffffff, moments.mean, offset),
            __shfl_down_sync(0xffffffff, moments.m2, offset)};
        if (lane < offset) {
            moments.merge(other);
        }
    }
    return moments;
}

__device__ Moments block_reduce(Moments moments) {
    constexpr unsigned warps = block_size / warp_size;
    // Share scalar arrays so shared storage needs no dynamic initialization.
    __shared__ Count counts[warps];
    __shared__ double means[warps];
    __shared__ double m2s[warps];
    const PartialView partials{counts, means, m2s};
    const unsigned lane = threadIdx.x % warp_size;
    const unsigned warp = threadIdx.x / warp_size;

    moments = warp_reduce(moments);
    if (lane == 0) {
        partials.write(warp, moments);
    }
    __syncthreads();
    if (warp == 0) {
        moments = warp_reduce(lane < warps ? partials.read(lane) : Moments{});
    }
    return moments;
}

__global__ void philox_fused_payoffs(PayoffModel model, Count paths, Count seed,
                                    PartialView output, Moments* final_result) {
    const auto stride = static_cast<Count>(gridDim.x) * blockDim.x;
    const auto thread = static_cast<Count>(blockIdx.x) * blockDim.x + threadIdx.x;
    Moments moments;
    if (thread < paths) {
        curandStatePhilox4_32_10_t state;
        curand_init(seed, thread, 0, &state);
        Count index = thread;
        while (true) {
            const double2 normals = curand_normal2_double(&state);
            moments.add(model.payoff(normals.x));
            if (paths - index <= stride) {
                break;
            }
            index += stride;
            moments.add(model.payoff(normals.y));
            if (paths - index <= stride) {
                break;
            }
            index += stride;
        }
    }
    moments = block_reduce(moments);
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            *final_result = moments;
        } else {
            output.write(blockIdx.x, moments);
        }
    }
}

__global__ void reduce_payoff_moments(PartialView input, unsigned size, PartialView output,
                                      Moments* final_result) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const Moments moments = block_reduce(index < size ? input.read(index) : Moments{});
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            *final_result = moments;
        } else {
            output.write(blockIdx.x, moments);
        }
    }
}

class DeterministicSession final : public CudaSession {
public:
    explicit DeterministicSession(MonteCarloResult result) : result_(result) {}
    CudaTrial run(Count) override { return {result_, std::nullopt, 0, 0}; }

private:
    MonteCarloResult result_;
};

class GpuSession : public CudaSession {
protected:
    GpuSession(const OptionSpec& option, Count paths, unsigned blocks)
        : model_(detail::make_payoff_model(option)), paths_(paths), blocks_(blocks) {}

    void start() {
        check_cuda(cudaEventRecord(start_.value, stream_.value), "cudaEventRecord(start)");
    }

    void stop() {
        check_cuda(cudaEventRecord(stop_.value, stream_.value), "cudaEventRecord(stop)");
    }

    void sync() {
        check_cuda(cudaStreamSynchronize(stream_.value), "cudaStreamSynchronize");
    }

    CudaTrial finish(const Moments& moments) {
        float device_ms = 0.0F;
        check_cuda(cudaEventElapsedTime(&device_ms, start_.value, stop_.value),
                   "cudaEventElapsedTime");
        return {detail::finalize(moments, paths_), device_ms, blocks_, block_size};
    }

    PayoffModel model_;
    Count paths_;
    unsigned blocks_;
    Stream stream_;

private:
    Event start_;
    Event stop_;
};

class NaiveSession final : public GpuSession {
public:
    NaiveSession(const OptionSpec& option, Count paths)
        : GpuSession(option, paths, static_cast<unsigned>(std::min<Count>(blocks_for(paths), 65535))),
          generated_(even_count(paths)), normals_(generated_), payoffs_(paths),
          host_payoffs_(byte_size<double>(paths) / sizeof(double)), generator_(stream_.value) {}

    CudaTrial run(Count seed) override {
        check_curand(curandSetPseudoRandomGeneratorSeed(generator_.value, seed),
                     "curandSetPseudoRandomGeneratorSeed");
        check_curand(curandSetGeneratorOffset(generator_.value, 0), "curandSetGeneratorOffset");
        start();
        check_curand(curandGenerateNormalDouble(generator_.value, normals_.value,
                                                static_cast<std::size_t>(generated_), 0.0, 1.0),
                     "curandGenerateNormalDouble");
        naive_discounted_payoffs<<<blocks_, block_size, 0, stream_.value>>>(
            model_, normals_.value, payoffs_.value, paths_);
        check_cuda(cudaGetLastError(), "naive_discounted_payoffs launch");
        stop();
        check_cuda(cudaMemcpyAsync(host_payoffs_.data(), payoffs_.value, byte_size<double>(paths_),
                                   cudaMemcpyDeviceToHost, stream_.value), "copy naive payoffs");
        sync();

        Moments moments;
        for (double payoff : host_payoffs_) {
            moments.add(payoff);
        }
        return finish(moments);
    }

private:
    Count generated_;
    DeviceBuffer<double> normals_;
    DeviceBuffer<double> payoffs_;
    std::vector<double> host_payoffs_;
    Generator generator_;
};

class OptimizedSession final : public GpuSession {
public:
    OptimizedSession(const OptionSpec& option, Count paths, unsigned multiprocessors)
        : GpuSession(option, paths, static_cast<unsigned>(
                                       std::min<Count>(blocks_for(paths), Count{8} * multiprocessors))),
          first_(blocks_), second_(static_cast<unsigned>(blocks_for(blocks_))), result_(1) {}

    CudaTrial run(Count seed) override {
        start();
        auto input = first_.view();
        auto output = second_.view();
        philox_fused_payoffs<<<blocks_, block_size, 0, stream_.value>>>(
            model_, paths_, seed, input, result_.value);
        check_cuda(cudaGetLastError(), "philox_fused_payoffs launch");
        unsigned remaining = blocks_;
        while (remaining > 1) {
            const auto blocks = static_cast<unsigned>(blocks_for(remaining));
            reduce_payoff_moments<<<blocks, block_size, 0, stream_.value>>>(
                input, remaining, output, result_.value);
            check_cuda(cudaGetLastError(), "reduce_payoff_moments launch");
            remaining = blocks;
            std::swap(input, output);
        }
        stop();

        Moments moments;
        check_cuda(cudaMemcpyAsync(&moments, result_.value, sizeof(moments), cudaMemcpyDeviceToHost,
                                   stream_.value), "copy optimized aggregate");
        sync();
        return finish(moments);
    }

private:
    Partials first_;
    Partials second_;
    DeviceBuffer<Moments> result_;
};

}  // namespace

std::unique_ptr<CudaSession> make_cuda_session(CudaEngine engine, const OptionSpec& option,
                                               std::uint64_t paths) {
    detail::validate_option(option);
    detail::validate_config({paths, 0});
    if (engine != CudaEngine::Naive && engine != CudaEngine::Optimized) {
        throw std::invalid_argument("unknown CUDA pricing engine");
    }
    if (const auto price = detail::deterministic_price(option)) {
        return std::make_unique<DeterministicSession>(detail::deterministic_result(*price, paths));
    }
    const auto multiprocessors = device_multiprocessors();
    if (engine == CudaEngine::Naive) {
        return std::make_unique<NaiveSession>(option, paths);
    }
    return std::make_unique<OptimizedSession>(option, paths, multiprocessors);
}

MonteCarloResult monte_carlo_cuda_naive(const OptionSpec& option, const MonteCarloConfig& config) {
    return make_cuda_session(CudaEngine::Naive, option, config.paths)->run(config.seed).result;
}

MonteCarloResult monte_carlo_cuda_optimized(const OptionSpec& option, const MonteCarloConfig& config) {
    return make_cuda_session(CudaEngine::Optimized, option, config.paths)->run(config.seed).result;
}

}  // namespace pricer
