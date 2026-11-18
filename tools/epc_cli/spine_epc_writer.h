// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Turns one region's artifacts into the three files of a bundle, inside a
// staging directory. It never publishes: the caller that knows whether the whole
// model was admitted owns that decision.

#include <string>
#include <vector>

#include "epc_cli/spine_epc_sink.h"

namespace spacemit::epc {

class SpineEpcWriter : public SpineEpcSink {
  public:
    SpineEpcWriter(std::string staging_dir, bool keep_generated_source, bool bundle_core_lib);
    ~SpineEpcWriter() override = default;

    // Writes model.so / weights.safetensors / model.json under the staging directory.
    // A second call throws: a bundle describes exactly one region, so two
    // exports mean the model did not stay on the single-region contract and the
    // artifacts on disk would be a mixture of two.
    void Export(const SpineEpcArtifacts & artifacts) override;

    bool Exported() const { return exported_; }

    const std::string & SharedObjectPath() const { return shared_object_path_; }

    const std::string & WeightsPath() const { return weights_path_; }

    const std::string & ManifestPath() const { return manifest_path_; }

    const std::vector<std::string> & Warnings() const { return warnings_; }

  private:
    std::string              staging_dir_;
    bool                     keep_generated_source_{ false };
    bool                     bundle_core_lib_{ false };
    bool                     exported_{ false };
    std::string              shared_object_path_;
    std::string              weights_path_;
    std::string              manifest_path_;
    std::vector<std::string> warnings_;
};

// Renders the manifest text for one region. Exposed so that the format can be
// checked against the reader without producing a whole bundle.
std::string BuildSpineEpcManifestText(const SpineEpcArtifacts & artifacts,
                                      const std::string &       target_core_arch,
                                      const std::string &       dso_sha256,
                                      const std::string &       weights_sha256);

}  // namespace spacemit::epc
