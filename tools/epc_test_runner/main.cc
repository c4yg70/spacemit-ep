// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "session.h"
#include <iostream>

using namespace spacemit::testing;

int main(int argc, char ** argv) {
    try {
        const auto options = ParseOptions(argc, argv, false);
        if (options.help) {
            PrintUsage(false);
            return 0;
        }
        const auto samples = LoadTestDataset(options);
        if (!options.output_dir.empty()) {
            for (const auto & sample : samples) {
                const auto source = std::filesystem::canonical(options.dataset / sample.id);
                for (const auto * side : { "epc_model", "onnx_model" }) {
                    const auto output = std::filesystem::weakly_canonical(options.output_dir / side / sample.id);
                    Require(output != source, "Output directory overlaps the reference case: " + source.string());
                }
            }
        }
        std::vector<RunResult> epc, onnx;
        if (!options.epc_model.empty()) {
            epc = RunDataset(options, samples, true);
        }
        if (!options.onnx_model.empty()) {
            onnx = RunDataset(options, samples, false);
        }
        if (!epc.empty()) {
            SaveOutputs(options.output_dir, "epc_model", samples, epc);
        }
        if (!onnx.empty()) {
            SaveOutputs(options.output_dir, "onnx_model", samples, onnx);
        }
        size_t       compared = 0, failed = 0, unchecked = 0;
        const auto & actual  = epc.empty() ? onnx : epc;
        auto         compare = [&](size_t sample, size_t output, const Tensor & reference) {
            auto metrics = Compare(actual[sample].outputs.at(output), reference, options.atol, options.rtol);
            ++compared;
            failed += !metrics.passed;
            std::cout << samples[sample].id << "/output_" << output << (metrics.passed ? " PASS" : " FAIL")
                      << " cosine=" << metrics.cosine << " max_abs=" << metrics.max_abs
                      << " max_rel=" << metrics.max_rel << " mismatches=" << metrics.mismatches
                      << " nonfinite=" << metrics.nonfinite << '\n';
        };
        for (size_t i = 0; i < samples.size(); ++i) {
            if (options.inference_only) {
                unchecked += actual[i].outputs.size();
            } else if (!epc.empty() && !onnx.empty()) {
                Require(epc[i].outputs.size() == onnx[i].outputs.size(), "EPC/ONNX output count mismatch");
                for (size_t j = 0; j < epc[i].outputs.size(); ++j) {
                    compare(i, j, onnx[i].outputs[j]);
                }
            } else {
                for (const auto & reference : samples[i].references) {
                    Require(reference.first < actual[i].outputs.size(), "Reference output index exceeds model outputs");
                    compare(i, reference.first, reference.second);
                }
                unchecked += actual[i].outputs.size() - samples[i].references.size();
            }
        }
        std::cout << (failed ? "FAIL" : "OK") << " samples=" << samples.size() << " compared=" << compared
                  << " failed=" << failed << " unchecked=" << unchecked << '\n';
        if (unchecked) {
            std::cout << "Outputs without references were executed but not checked for accuracy.\n";
        }
        return failed ? 1 : 0;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 2;
    }
}
