#include "build_provenance.hpp"
#include "pricer/cuda.hpp"
#include "pricer/detail/pricing.hpp"
#include "pricer/pricing.hpp"

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <string>
#include <string_view>
#include <unordered_map>

namespace {

using Clock = std::chrono::steady_clock;

struct Request {
    std::string backend = "cpu";
    pricer::OptionSpec option{pricer::OptionKind::Call, 100.0, 100.0, 1.0, 0.05, 0.0, 0.20};
    pricer::MonteCarloConfig simulation{1000000, 42};
    std::uint64_t warmups = 0;
    std::uint64_t trials = 1;
};

bool cuda_backend(std::string_view backend) {
    return backend == "cuda_naive" || backend == "cuda_optimized";
}

void write_string(std::string_view value) {
    std::cout << '"';
    constexpr std::string_view digits = "0123456789abcdef";
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') {
            std::cout << '\\' << static_cast<char>(c);
        } else if (c < 0x20) {
            std::cout << "\\u00" << digits[c >> 4] << digits[c & 15];
        } else {
            std::cout << static_cast<char>(c);
        }
    }
    std::cout << '"';
}

void write_record_start(std::string_view status) {
    std::cout << "{\"schema_version\":1,\"status\":";
    write_string(status);
    std::cout << ",\"commit\":";
    if (pricer::build::commit[0] == '\0') {
        std::cout << "null";
    } else {
        write_string(pricer::build::commit);
    }
    std::cout << ",\"dirty\":" << pricer::build::dirty_json;
}

std::uint64_t parse_count(const std::string& value) {
    std::uint64_t result = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument("expected an unsigned integer, received " + value);
    }
    return result;
}

double parse_number(const std::string& value) {
    char* end = nullptr;
    const double result = std::strtod(value.c_str(), &end);
    if (end == value.c_str() || *end != '\0' || !std::isfinite(result)) {
        throw std::invalid_argument("expected a finite number, received " + value);
    }
    return result;
}

Request parse_request(int argc, char** argv, bool benchmark) {
    Request request;
    if (benchmark) {
        request.warmups = 3;
        request.trials = 10;
    }
    std::unordered_map<std::string, std::string> values;
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 == argc || !values.emplace(argv[i], argv[i + 1]).second) {
            throw std::invalid_argument("missing value or duplicate option " + std::string(argv[i]));
        }
    }
    for (const auto& [key, value] : values) {
        if (key == "--backend") {
            request.backend = value;
        } else if (key == "--kind") {
            if (value != "call" && value != "put") {
                throw std::invalid_argument("kind must be call or put");
            }
            request.option.kind = value == "call" ? pricer::OptionKind::Call : pricer::OptionKind::Put;
        } else if (key == "--spot") {
            request.option.spot = parse_number(value);
        } else if (key == "--strike") {
            request.option.strike = parse_number(value);
        } else if (key == "--maturity-years") {
            request.option.maturity_years = parse_number(value);
        } else if (key == "--rate") {
            request.option.rate = parse_number(value);
        } else if (key == "--dividend-yield") {
            request.option.dividend_yield = parse_number(value);
        } else if (key == "--volatility") {
            request.option.volatility = parse_number(value);
        } else if (key == "--paths") {
            request.simulation.paths = parse_count(value);
        } else if (key == "--seed") {
            request.simulation.seed = parse_count(value);
        } else if (benchmark && key == "--warmups") {
            request.warmups = parse_count(value);
        } else if (benchmark && key == "--trials") {
            request.trials = parse_count(value);
        } else {
            throw std::invalid_argument("unknown option " + key);
        }
    }
    if (request.backend != "cpu" && request.backend != "black_scholes" &&
        !cuda_backend(request.backend)) {
        throw std::invalid_argument("unknown backend " + request.backend);
    }
    if (benchmark && (request.backend == "black_scholes" || request.trials == 0)) {
        throw std::invalid_argument("benchmark requires a Monte Carlo backend and positive trial count");
    }
    return request;
}

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void write_trial(const Request& request, const pricer::CudaTrial& trial, double analytical,
                 double wall_ms, double setup_ms, bool benchmark, std::uint64_t index,
                 std::uint64_t seed) {
    const auto& o = request.option;
    const auto& result = trial.result;
    const bool monte_carlo = request.backend != "black_scholes";
    write_record_start("ok");
    std::cout << ",\"backend\":";
    write_string(request.backend);
    std::cout << ",\"timing_scope\":\"" << (benchmark ? "warm_invocation" : "one_shot")
              << "\",\"trial_index\":" << index
              << ",\"parameters\":{\"kind\":\""
              << (o.kind == pricer::OptionKind::Call ? "call" : "put")
              << "\",\"spot\":" << o.spot << ",\"strike\":" << o.strike
              << ",\"maturity_years\":" << o.maturity_years << ",\"rate\":" << o.rate
              << ",\"dividend_yield\":" << o.dividend_yield << ",\"volatility\":" << o.volatility
              << "},\"paths\":" << result.paths << ",\"seed\":";
    if (monte_carlo) {
        std::cout << seed;
    } else {
        std::cout << "null";
    }
    std::cout << ",\"estimate\":" << result.estimate << ",\"analytical_price\":" << analytical
              << ",\"absolute_error\":" << std::abs(result.estimate - analytical)
              << ",\"sample_variance\":" << result.sample_variance
              << ",\"standard_error\":" << result.standard_error
              << ",\"ci95_low\":" << result.ci95_low << ",\"ci95_high\":" << result.ci95_high
              << ",\"wall_ms\":" << wall_ms << ",\"setup_ms\":" << setup_ms
              << ",\"device_ms\":";
    if (trial.device_ms) {
        std::cout << *trial.device_ms;
    } else {
        std::cout << "null";
    }
    std::cout << ",\"launch\":";
    if (trial.blocks != 0) {
        std::cout << "{\"blocks\":" << trial.blocks << ",\"threads_per_block\":"
                  << trial.threads_per_block << '}';
    } else {
        std::cout << "null";
    }
    std::cout << "}\n";
}

void run(const Request& request, bool benchmark) {
#ifndef PRICER_HAS_CUDA
    if (cuda_backend(request.backend)) {
        throw pricer::CudaUnavailable("this build has no CUDA backend");
    }
#endif
    if (request.backend == "black_scholes") {
        const auto start = Clock::now();
        const double price = pricer::black_scholes(request.option);
        const double wall_ms = milliseconds(start);
        write_trial(request, {pricer::detail::deterministic_result(price, 0), {}, 0, 0},
                    price, wall_ms, 0, false, 0, 0);
        return;
    }

    pricer::detail::validate_option(request.option);
    pricer::detail::validate_config(request.simulation);
    const double analytical = pricer::black_scholes(request.option);
    const auto setup_start = Clock::now();
    std::unique_ptr<pricer::CudaSession> session;
#ifdef PRICER_HAS_CUDA
    if (cuda_backend(request.backend)) {
        const auto engine = request.backend == "cuda_naive" ? pricer::CudaEngine::Naive
                                                            : pricer::CudaEngine::Optimized;
        session = pricer::make_cuda_session(engine, request.option, request.simulation.paths);
    }
#endif
    const double setup_ms = session ? milliseconds(setup_start) : 0.0;
    const auto invoke = [&](std::uint64_t seed) -> pricer::CudaTrial {
        if (session) {
            return session->run(seed);
        }
        return {pricer::monte_carlo_cpu(request.option, {request.simulation.paths, seed}), {}, 0, 0};
    };
    for (std::uint64_t i = 0; i < request.warmups; ++i) {
        invoke(request.simulation.seed + i);
    }
    for (std::uint64_t i = 0; i < request.trials; ++i) {
        const auto seed = request.simulation.seed + i;
        const auto start = Clock::now();
        const auto trial = invoke(seed);
        const auto end = Clock::now();
        if (!benchmark) {
            session.reset();
        }
        const double wall_ms = benchmark
                                   ? std::chrono::duration<double, std::milli>(end - start).count()
                                   : milliseconds(setup_start);
        write_trial(request, trial, analytical, wall_ms, setup_ms, benchmark, i, seed);
    }
}

void write_error(const char* status, const std::exception& error) {
    write_record_start(status);
    std::cout << ",\"error\":";
    write_string(error.what());
    std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::cout.imbue(std::locale::classic());
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    const std::string_view command = argc > 1 ? argv[1] : "--help";
    try {
        if (command == "--help" || command == "help") {
            std::cout << "pricer info | price [options] | benchmark [options]\n"
                         "Options: --backend black_scholes|cpu|cuda_naive|cuda_optimized\n"
                         "         --kind call|put --spot N --strike N --maturity-years N --rate N\n"
                         "         --dividend-yield N --volatility N --paths N --seed N\n"
                         "Benchmark only: --warmups N --trials N\n";
            return 0;
        }
        if (command == "info" && argc == 2) {
#ifdef PRICER_HAS_CUDA
            const char* cuda_enabled = "true";
#else
            const char* cuda_enabled = "false";
#endif
            write_record_start("ok");
            std::cout << ",\"cuda_enabled\":" << cuda_enabled << "}\n";
            return 0;
        }
        if (command != "price" && command != "benchmark") {
            throw std::invalid_argument("expected price, benchmark, or info");
        }
        const bool benchmark = command == "benchmark";
        run(parse_request(argc, argv, benchmark), benchmark);
        return 0;
    } catch (const std::invalid_argument& error) {
        write_error("invalid_input", error);
        return 2;
    } catch (const pricer::CudaUnavailable& error) {
        write_error("unavailable", error);
        return 3;
    } catch (const std::overflow_error& error) {
        write_error("numerical_error", error);
        return 4;
    } catch (const std::exception& error) {
        write_error("backend_error", error);
        return 5;
    }
}
