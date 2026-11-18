// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "session.h"
#include <chrono>
#include <exception>
#include <iostream>
#include <thread>

namespace spacemit::testing {
std::vector<RunResult> RunDataset(const Options & options, const std::vector<Sample> & samples, bool epc) {
    std::vector<std::unique_ptr<Session>> sessions;
    for (size_t i = 0; i < options.contexts; ++i) {
        sessions.push_back(epc ? CreateEpcSession(options) : CreateOnnxSession(options));
    }
    std::vector<RunResult>          results(samples.size());
    std::vector<std::exception_ptr> errors(options.contexts);
    std::vector<std::thread>        workers;
    auto                            join = [&] {
        for (auto & thread : workers) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    };
    size_t begin = 0;
    try {
        for (size_t context = 0; context < options.contexts; ++context) {
            const size_t end =
                begin + samples.size() / options.contexts + (context < samples.size() % options.contexts);
            workers.emplace_back([&, context, begin, end] {
                try {
                    for (size_t i = begin; i < end; ++i) {
                        try {
                            auto start         = std::chrono::steady_clock::now();
                            results[i].outputs = sessions[context]->Run(samples[i].inputs);
                            results[i].milliseconds =
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                                    .count();
                        } catch (const std::exception & e) {
                            throw std::runtime_error(samples[i].id + ": " + e.what());
                        }
                    }
                } catch (...) {
                    errors[context] = std::current_exception();
                }
            });
            begin = end;
        }
    } catch (...) {
        join();
        throw;
    }
    join();
    for (const auto & error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    double total = 0;
    for (const auto & result : results) {
        total += result.milliseconds;
    }
    std::cout << (epc ? "epc_model" : "onnx_model") << " samples=" << samples.size() << " contexts=" << options.contexts
              << " mean_run_ms=" << total / samples.size() << '\n';
    return results;
}

void SaveOutputs(const std::filesystem::path &  root,
                 const std::string &            side,
                 const std::vector<Sample> &    samples,
                 const std::vector<RunResult> & results) {
    if (root.empty()) {
        return;
    }
    for (size_t i = 0; i < samples.size(); ++i) {
        auto dir = root / side / samples[i].id;
        std::filesystem::create_directories(dir);
        for (size_t j = 0; j < results[i].outputs.size(); ++j) {
            WriteNpy(dir / ("output_" + std::to_string(j) + ".npy"), results[i].outputs[j]);
        }
    }
}
}  // namespace spacemit::testing
