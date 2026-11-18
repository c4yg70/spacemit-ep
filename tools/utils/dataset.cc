// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "dataset.h"
#include <algorithm>
#include <fstream>

namespace spacemit::testing {
namespace fs = std::filesystem;

namespace {
std::vector<std::string> Lines(const fs::path & file) {
    std::ifstream stream(file);
    Require(bool(stream), "Cannot open " + file.string());
    std::vector<std::string> result;
    std::string              line;
    while (std::getline(stream, line)) {
        const auto begin = line.find_first_not_of(" \t\r");
        Require(begin != std::string::npos, "Empty line in " + file.string());
        result.push_back(line.substr(begin, line.find_last_not_of(" \t\r") - begin + 1));
    }
    Require(stream.eof(), "Read failure: " + file.string());
    return result;
}
}  // namespace

std::vector<Sample> LoadTestDataset(const Options & options) {
    std::vector<fs::path> directories;
    for (const auto & entry : fs::directory_iterator(options.dataset)) {
        const auto name = entry.path().filename().string();
        if (entry.is_directory() && (name.rfind("test_case_", 0) == 0 || name.rfind("case_", 0) == 0)) {
            directories.push_back(entry.path());
        }
    }
    std::sort(directories.begin(), directories.end());
    Require(!directories.empty(), "Dataset has no test_case_* directories");
    std::vector<Sample> samples;
    for (const auto & dir : directories) {
        Sample sample;
        sample.id        = dir.filename().string();
        const auto files = IndexedNpyFiles(dir, "input_");
        Require(!files.empty(), "No input NPY files in " + dir.string());
        for (const auto & item : files) {
            Require(item.first == sample.inputs.size(), "Input indices must be contiguous from zero: " + dir.string());
            sample.inputs.push_back(ReadNpy(item.second));
        }
        if (!options.inference_only && (options.epc_model.empty() || options.onnx_model.empty())) {
            for (const auto & item : IndexedNpyFiles(dir, "output_")) {
                sample.references.emplace(item.first, ReadNpy(item.second));
            }
        }
        samples.push_back(std::move(sample));
    }
    return samples;
}

std::vector<Sample> LoadImageNetDataset(const Options & options) {
    auto files  = Lines(options.dataset / "img_list.txt");
    auto labels = Lines(options.dataset / "img_label.txt");
    Require(!files.empty() && files.size() == labels.size(), "Image and label lists must have equal nonzero lengths");
    const size_t        count = options.num ? std::min(options.num, files.size()) : files.size();
    std::vector<Sample> samples;
    for (size_t i = 0; i < count; ++i) {
        Sample sample;
        sample.id    = files[i];
        sample.label = ParseIndex(labels[i]);
        Require(sample.label < 1000, "ImageNet labels must be in [0, 999]");
        fs::path relative(files[i]);
        Require(relative.is_relative() && relative.extension() == ".npy", "Image list needs relative NPY paths");
        for (const auto & part : relative) {
            Require(part != "..", "Image path must stay within dataset");
        }
        auto tensor = ReadNpy(options.dataset / relative);
        Normalize(tensor, options.mean, options.scale);
        sample.inputs.push_back(std::move(tensor));
        samples.push_back(std::move(sample));
    }
    return samples;
}
}  // namespace spacemit::testing
