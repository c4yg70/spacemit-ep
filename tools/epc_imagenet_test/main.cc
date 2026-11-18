// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "session.h"
#include <algorithm>
#include <iostream>

using namespace spacemit::testing;

int main(int argc, char ** argv) {
    try {
        const auto options = ParseOptions(argc, argv, true);
        if (options.help) {
            PrintUsage(true);
            return 0;
        }
        const auto samples = LoadImageNetDataset(options);
        const auto results = RunDataset(options, samples, !options.epc_model.empty());
        size_t     top1 = 0, top5 = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            Require(!results[i].outputs.empty(), "ImageNet model has no outputs");
            const auto & scores = results[i].outputs[0];
            Require(scores.shape.size() == 1 || (scores.shape.size() == 2 && scores.shape[0] == 1),
                    "Classification output_0 must have shape [C] or [1,C]");
            const auto classes = ElementCount(scores.shape);
            const auto label   = samples[i].label + (classes == 1001 ? 1 : 0);
            Require(label < classes, "ImageNet label outside output classes");
            const auto best = TopK(scores, std::min<size_t>(5, classes));
            top1 += static_cast<size_t>(best.front()) == label;
            top5 += std::find(best.begin(), best.end(), static_cast<int>(label)) != best.end();
        }
        std::cout << "samples=" << samples.size() << " top1=" << 100.0 * top1 / samples.size()
                  << "% top5=" << 100.0 * top5 / samples.size() << "%\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 2;
    }
}
