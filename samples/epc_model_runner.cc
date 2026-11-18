// SPDX-FileCopyrightText: Copyright (c) 2026 SpaceMiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Runs a bundle produced by epc_cli, in a process that links
// neither onnxruntime nor the EP. That is the point of the sample: the only
// non-system libraries it needs are libspacemit_epc_runtime.so and
// libspacemit_core.so, which is what makes "compile once, run anywhere the core
// library resolves" something you can check rather than something you assert.
//
//   epc_model_runner --model <bundle-dir> [options]
//
//     --input NAME=FILE   input payload, raw little-endian elements. Repeatable;
//                         an input left out is filled with a deterministic ramp,
//                         so a bare run is still a meaningful smoke test.
//     --output-dir DIR    where the output payloads are written. Left out, the
//                         run writes no payloads and prints a checksum per output
//                         instead, which keeps a plain smoke run side-effect free
//                         while still being comparable between two runs.
//     --runs N            timed runs per context (default 1)
//     --warmup N          untimed runs before them (default 1)
//     --contexts N        number of run contexts (default 1)
//     --parallel          drive the contexts from N threads at once, which the
//                         runtime refuses when it cannot guarantee isolation
//     --info              print the IO signature and target summary, then stop
//     --dump-dir DIR      write group dumps under DIR/ctx_<n> (only when the
//                         bundle was compiled with dump instrumentation)
//     --profile-prefix PREFIX  enable core profiling with this output prefix
//
// Dump and profile default to SPACEMIT_EP_DUMP_TENSORS and
// SPACEMIT_EP_DEBUG_PROFILE. Explicit CLI values override them independently.
//
// It reports latency and working-set figures because a run that only says "it
// finished" cannot be compared with anything. Under qemu those numbers describe
// the emulator, not the target: they are useful for spotting a regression
// between two runs of the same setup and for nothing else.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "spacemit_epc_runtime.h"

namespace {

using spacemit::core::SpineDType;
using spacemit::core::SpineMemref;

void PrintUsage(const char * program) {
    std::printf(
        "Usage: %s --model <bundle-dir> [options]\n"
        "\n"
        "  --model DIR         bundle directory produced by epc_cli\n"
        "  --input NAME=FILE   raw little-endian input payload (repeatable)\n"
        "  --output-dir DIR    where outputs are written (default: no payload files)\n"
        "  --runs N            timed runs per context (default 1)\n"
        "  --warmup N          untimed runs before them (default 1)\n"
        "  --contexts N        number of run contexts (default 1)\n"
        "  --parallel          run the contexts concurrently\n"
        "  --info              print the IO signature and target summary\n"
        "  --no-verify-weights skip only the weights SHA256 (trusted bundles)\n"
        "  --dump-dir DIR      group dump directory\n"
        "  --profile-prefix PREFIX  enable core profiling with this output prefix\n"
        "  -h, --help          this message\n"
        "\n"
        "Dump/profile defaults: SPACEMIT_EP_DUMP_TENSORS / SPACEMIT_EP_DEBUG_PROFILE.\n"
        "Explicit CLI values override the corresponding environment variable;\n"
        "an empty value disables that option.\n",
        program);
}

size_t ElementSize(SpineDType dtype) {
    switch (dtype) {
        case SpineDType::kFloat16:
        case SpineDType::kInt16:
            return 2;
        case SpineDType::kFloat64:
        case SpineDType::kInt64:
            return 8;
        case SpineDType::kFloat32:
        case SpineDType::kInt32:
            return 4;
        case SpineDType::kInt8:
        case SpineDType::kUInt8:
            return 1;
    }
    return 0;
}

const char * DTypeName(SpineDType dtype) {
    switch (dtype) {
        case SpineDType::kFloat16:
            return "f16";
        case SpineDType::kFloat32:
            return "f32";
        case SpineDType::kFloat64:
            return "f64";
        case SpineDType::kInt8:
            return "i8";
        case SpineDType::kUInt8:
            return "u8";
        case SpineDType::kInt16:
            return "i16";
        case SpineDType::kInt32:
            return "i32";
        case SpineDType::kInt64:
            return "i64";
    }
    return "?";
}

int64_t Numel(const std::vector<int64_t> & shape) {
    int64_t elements = 1;
    for (const int64_t dim : shape) {
        elements *= dim;
    }
    return elements;
}

size_t BytesOf(const spacemit::epc::SpineTensorDesc & desc) {
    return static_cast<size_t>(Numel(desc.shape)) * ElementSize(desc.dtype);
}

std::string Describe(const spacemit::epc::SpineTensorDesc & desc) {
    std::string shape;
    for (size_t i = 0; i < desc.shape.size(); ++i) {
        shape += (i == 0 ? "" : "x") + std::to_string(desc.shape[i]);
    }
    return desc.name + " " + DTypeName(desc.dtype) + " [" + shape + "] " + std::to_string(desc.bytes) + " bytes";
}

// One tensor's storage, allocated through the runtime's own allocator.
//
// A std::vector is only max_align_t aligned -- 16 bytes on this target -- and
// the model's descriptors require `SpineTensorDesc::alignment`, which is the
// cache line. The runtime checks that and refuses a buffer which does not meet
// it, so a consumer bringing its own storage has to ask for it the same way the
// runtime does. Doing it here is the point of the sample: it shows the contract
// instead of working around it.
class AlignedBuffer {
  public:
    explicit AlignedBuffer(size_t bytes) :
        data_(static_cast<uint8_t *>(spacemit::core::Alloc(static_cast<int64_t>(bytes), 0))),
        size_(bytes) {
        if (data_ == nullptr) {
            throw std::runtime_error("cannot allocate " + std::to_string(bytes) + " bytes");
        }
    }

    ~AlignedBuffer() {
        if (data_ != nullptr) {
            spacemit::core::Free(data_, 0);
        }
    }

    AlignedBuffer(const AlignedBuffer &)             = delete;
    AlignedBuffer & operator=(const AlignedBuffer &) = delete;

    uint8_t * data() const { return data_; }

    size_t size() const { return size_; }

  private:
    uint8_t * data_{ nullptr };
    size_t    size_{ 0 };
};

// A deterministic, non-constant pattern. Zero-filled inputs would let a model
// that ignores its input look correct.
void FillDeterministic(uint8_t * data, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    }
}

// Reads `path` into `out`, which is already the size the model declared: the
// payload length is part of the contract, not something to discover from the
// file.
bool ReadWholeFile(const std::string & path, AlignedBuffer * out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "error: cannot open %s\n", path.c_str());
        return false;
    }
    file.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(out->size()));
    if (!file || static_cast<size_t>(file.gcount()) != out->size()) {
        std::fprintf(stderr, "error: %s is %lld bytes but the model expects %zu\n", path.c_str(),
                     static_cast<long long>(file.gcount()), out->size());
        return false;
    }
    return true;
}

struct LatencyStats {
    size_t count{ 0 };
    double min_ms{ 0 };
    double mean_ms{ 0 };
    double median_ms{ 0 };
    double p90_ms{ 0 };
    double max_ms{ 0 };
};

// Nearest-rank percentiles on a sorted copy. With a handful of runs an
// interpolated percentile would imply precision the sample does not have.
LatencyStats Summarize(std::vector<double> samples_ms) {
    LatencyStats stats;
    if (samples_ms.empty()) {
        return stats;
    }
    std::sort(samples_ms.begin(), samples_ms.end());
    stats.count  = samples_ms.size();
    stats.min_ms = samples_ms.front();
    stats.max_ms = samples_ms.back();

    double sum = 0;
    for (const double sample : samples_ms) {
        sum += sample;
    }
    stats.mean_ms = sum / static_cast<double>(samples_ms.size());

    const auto at = [&](double quantile) {
        const auto index = static_cast<size_t>(quantile * static_cast<double>(samples_ms.size() - 1) + 0.5);
        return samples_ms[std::min(index, samples_ms.size() - 1)];
    };
    stats.median_ms = at(0.5);
    stats.p90_ms    = at(0.9);
    return stats;
}

// FNV-1a, 64 bit. A change detector, not a cryptographic digest: the point is to
// let two runs of the same setup be compared without staging files, and the
// sample has no business pulling in a hash implementation for that.
uint64_t Fnv1a64(const uint8_t * data, size_t size) {
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string HumanBytes(size_t bytes) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return buffer;
}

// Peak and current working set, in bytes, from /proc/self/status.
//
// VmHWM is a high-water mark over the whole process lifetime -- loading the
// model and every run so far -- which is what "peak working set" means, and why
// it is read at the end rather than sampled. VmRSS is where the process is now:
// the gap between the two is the part the run contexts cost, which is the number
// a capacity plan actually wants.
bool ReadWorkingSet(size_t * peak_bytes, size_t * current_bytes) {
    std::ifstream status("/proc/self/status");
    if (!status) {
        return false;
    }
    bool        have_peak    = false;
    bool        have_current = false;
    std::string line;
    while (std::getline(status, line)) {
        const auto parse = [&line](const char * key, size_t * out) {
            const size_t length = std::strlen(key);
            if (line.compare(0, length, key) != 0) {
                return false;
            }
            // The kernel reports kB; strtoull skips the spaces after the colon.
            *out = static_cast<size_t>(std::strtoull(line.c_str() + length, nullptr, 10)) * 1024;
            return true;
        };
        if (parse("VmHWM:", peak_bytes)) {
            have_peak = true;
        }
        if (parse("VmRSS:", current_bytes)) {
            have_current = true;
        }
    }
    return have_peak && have_current;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string                        bundle_dir;
    std::map<std::string, std::string> input_files;
    std::string                        output_dir;
    std::string                        dump_dir;
    std::string                        profile_prefix;
    int                                runs     = 1;
    int                                warmup   = 1;
    int                                contexts = 1;
    bool                               parallel = false;
    bool                               info     = false;
    spacemit::epc::SpineModelOptions model_options;

    if (const char * value = std::getenv("SPACEMIT_EP_DUMP_TENSORS")) {
        dump_dir = value;
    }
    if (const char * value = std::getenv("SPACEMIT_EP_DEBUG_PROFILE")) {
        profile_prefix = value;
    }

    for (int i = 1; i < argc; ++i) {
        const char * flag = argv[i];
        auto         take = [&](std::string * out) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s needs a value\n", flag);
                return false;
            }
            *out = argv[++i];
            return true;
        };
        std::string value;
        if (std::strcmp(flag, "-h") == 0 || std::strcmp(flag, "--help") == 0) {
            PrintUsage(argv[0]);
            return 0;
        } else if (std::strcmp(flag, "--model") == 0) {
            if (!take(&bundle_dir)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--input") == 0) {
            if (!take(&value)) {
                return 2;
            }
            const auto equals = value.find('=');
            if (equals == std::string::npos) {
                std::fprintf(stderr, "error: --input expects NAME=FILE, got '%s'\n", value.c_str());
                return 2;
            }
            input_files[value.substr(0, equals)] = value.substr(equals + 1);
        } else if (std::strcmp(flag, "--output-dir") == 0) {
            if (!take(&output_dir)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--dump-dir") == 0) {
            if (!take(&dump_dir)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--profile-prefix") == 0) {
            if (!take(&profile_prefix)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--runs") == 0) {
            if (!take(&value)) {
                return 2;
            }
            runs = std::atoi(value.c_str());
        } else if (std::strcmp(flag, "--warmup") == 0) {
            if (!take(&value)) {
                return 2;
            }
            warmup = std::atoi(value.c_str());
        } else if (std::strcmp(flag, "--contexts") == 0) {
            if (!take(&value)) {
                return 2;
            }
            contexts = std::atoi(value.c_str());
        } else if (std::strcmp(flag, "--parallel") == 0) {
            parallel = true;
        } else if (std::strcmp(flag, "--no-verify-weights") == 0) {
            model_options.weights_verification = spacemit::epc::SpineWeightsVerification::kSkipWeights;
        } else if (std::strcmp(flag, "--info") == 0) {
            info = true;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", flag);
            PrintUsage(argv[0]);
            return 2;
        }
    }
    if (bundle_dir.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        PrintUsage(argv[0]);
        return 2;
    }
    if (runs < 1 || contexts < 1) {
        std::fprintf(stderr, "error: --runs and --contexts must be at least 1\n");
        return 2;
    }
    if (warmup < 0) {
        std::fprintf(stderr, "error: --warmup must not be negative\n");
        return 2;
    }

    try {
        auto model = spacemit::epc::SpineModel::Load(bundle_dir, model_options);

        std::string concurrency_reason;
        const bool  concurrent = model->ConcurrencySupported(&concurrency_reason);
        std::printf("target      %s\n", model->TargetSummary().c_str());
        std::printf("grid        %u\n", model->GridSize());
        std::printf("sites       %lld\n", static_cast<long long>(model->SiteCount()));
        std::printf("arena       %zu bytes per context\n", model->ForwardArenaBytes());
        std::printf("concurrency %s (%s)\n", concurrent ? "supported" : "serialized", concurrency_reason.c_str());
        for (const auto & desc : model->Inputs()) {
            std::printf("input       %s\n", Describe(desc).c_str());
        }
        for (const auto & desc : model->Outputs()) {
            std::printf("output      %s\n", Describe(desc).c_str());
        }
        if (info) {
            return 0;
        }

        std::vector<std::unique_ptr<AlignedBuffer>> input_storage;
        input_storage.reserve(model->Inputs().size());
        for (const auto & desc : model->Inputs()) {
            input_storage.push_back(std::make_unique<AlignedBuffer>(BytesOf(desc)));
            const auto file = input_files.find(desc.name);
            if (file == input_files.end()) {
                FillDeterministic(input_storage.back()->data(), input_storage.back()->size());
                continue;
            }
            if (!ReadWholeFile(file->second, input_storage.back().get())) {
                return 1;
            }
        }

        // One set of output buffers per context, so two contexts never write the
        // same memory -- which is what makes running them in parallel a test of
        // isolation rather than a data race.
        std::vector<std::vector<std::unique_ptr<AlignedBuffer>>> outputs(static_cast<size_t>(contexts));
        for (auto & per_context : outputs) {
            per_context.reserve(model->Outputs().size());
            for (const auto & desc : model->Outputs()) {
                per_context.push_back(std::make_unique<AlignedBuffer>(BytesOf(desc)));
            }
        }

        spacemit::epc::SpineRunOptions run_options;
        run_options.dump_dir = dump_dir;
        run_options.profile_prefix = profile_prefix;

        std::vector<std::unique_ptr<spacemit::epc::SpineRunContext>> run_contexts;
        run_contexts.reserve(static_cast<size_t>(contexts));
        for (int i = 0; i < contexts; ++i) {
            if (!profile_prefix.empty() && contexts > 1) {
                run_options.profile_prefix = profile_prefix + "_ctx_" + std::to_string(i);
            }
            run_contexts.push_back(model->CreateRunContext(run_options));
        }

        std::vector<std::vector<double>> timings(static_cast<size_t>(contexts));
        auto                             run_one = [&](int index) {
            auto & context = *run_contexts[static_cast<size_t>(index)];

            std::vector<SpineMemref> inputs;
            inputs.reserve(model->Inputs().size());
            for (size_t i = 0; i < model->Inputs().size(); ++i) {
                inputs.push_back(model->Inputs()[i].View(input_storage[i]->data()));
            }
            std::vector<SpineMemref> memrefs;
            memrefs.reserve(model->Outputs().size());
            for (size_t o = 0; o < model->Outputs().size(); ++o) {
                memrefs.push_back(model->Outputs()[o].View(outputs[static_cast<size_t>(index)][o]->data()));
            }
            const auto run_once = [&] {
                context.Run(inputs.data(), static_cast<int64_t>(inputs.size()), memrefs.data(),
                                                        static_cast<int64_t>(memrefs.size()));
            };

            // The first run on a fresh context pays for faulting in its arena
            // and its pointer tables. That cost is real but it is paid once, so
            // it is measured separately rather than averaged into the steady
            // state.
            for (int run = 0; run < warmup; ++run) {
                run_once();
            }
            auto & samples = timings[static_cast<size_t>(index)];
            samples.reserve(static_cast<size_t>(runs));
            for (int run = 0; run < runs; ++run) {
                const auto start = std::chrono::steady_clock::now();
                run_once();
                const auto end = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            }
        };

        const auto wall_start = std::chrono::steady_clock::now();
        if (parallel && contexts > 1) {
            std::vector<std::exception_ptr> errors(static_cast<size_t>(contexts));
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(contexts));
            for (int i = 0; i < contexts; ++i) {
                threads.emplace_back([&, i] {
                    try {
                        run_one(i);
                    } catch (...) {
                        errors[static_cast<size_t>(i)] = std::current_exception();
                    }
                });
            }
            for (auto & thread : threads) {
                thread.join();
            }
            for (const auto & error : errors) {
                if (error) {
                    std::rethrow_exception(error);
                }
            }
        } else {
            for (int i = 0; i < contexts; ++i) {
                run_one(i);
            }
        }
        const auto wall_end = std::chrono::steady_clock::now();

        // Latency per context, then the same figures over every sample: with
        // several contexts the aggregate is the one that says whether running
        // them together cost anything.
        std::vector<double> all_samples;
        for (size_t i = 0; i < timings.size(); ++i) {
            const LatencyStats stats = Summarize(timings[i]);
            std::printf("ctx %-8zu min %.3f  mean %.3f  median %.3f  p90 %.3f  max %.3f ms  (%zu runs, %d warmup)\n", i,
                        stats.min_ms, stats.mean_ms, stats.median_ms, stats.p90_ms, stats.max_ms, stats.count, warmup);
            all_samples.insert(all_samples.end(), timings[i].begin(), timings[i].end());
        }
        const LatencyStats aggregate = Summarize(all_samples);
        if (timings.size() > 1) {
            std::printf(
                "all ctxs     min %.3f  mean %.3f  median %.3f  p90 %.3f  max %.3f ms  (%zu runs over %zu "
                "contexts)\n",
                aggregate.min_ms, aggregate.mean_ms, aggregate.median_ms, aggregate.p90_ms, aggregate.max_ms,
                aggregate.count, timings.size());
        }
        std::printf("wall         %.3f ms%s\n",
                    std::chrono::duration<double, std::milli>(wall_end - wall_start).count(),
                    parallel && contexts > 1 ? " (contexts in parallel)" : "");

        // Context 0's buffer: every context computed the same thing, and
        // --parallel is what checks that they were kept apart while doing so.
        if (!output_dir.empty()) {
            std::filesystem::create_directories(output_dir);
        }
        for (size_t o = 0; o < model->Outputs().size(); ++o) {
            const auto & output = model->Outputs()[o];
            const auto * data   = outputs.front()[o]->data();
            const size_t bytes  = outputs.front()[o]->size();
            if (output_dir.empty()) {
                std::printf("output      %s %zu bytes  checksum 0x%016llx (fnv1a64, not written)\n",
                            output.name.c_str(), bytes, static_cast<unsigned long long>(Fnv1a64(data, bytes)));
                continue;
            }
            const auto    path = (std::filesystem::path(output_dir) / (output.name + ".bin")).string();
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            if (!file) {
                std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
                return 1;
            }
            file.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(bytes));
            std::printf("output      %s (%zu bytes)\n", path.c_str(), bytes);
        }

        size_t peak_bytes    = 0;
        size_t current_bytes = 0;
        if (ReadWorkingSet(&peak_bytes, &current_bytes)) {
            std::printf("peak ws     %s (VmHWM)\n", HumanBytes(peak_bytes).c_str());
            std::printf("current ws  %s (VmRSS)\n", HumanBytes(current_bytes).c_str());
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
