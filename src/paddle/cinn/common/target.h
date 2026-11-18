// Copyright (c) 2021 CINN Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <array>
#include <ostream>
#include <string>
#include <variant>
#include <vector>
#include "paddle/cinn/adt/adt.h"
#include "paddle/cinn/common/arch.h"
#include "spert.hpp"
#include "spine_kernel_ext/inc/spine_kernel_artifacts.h"

namespace cinn {
namespace common {

struct Target {
  /**
   * The operating system used by the target. Determines which system calls to
   * generate.
   */
  enum class OS : int {
    Unk = -1,
    Linux,
    Windows,
  };

  enum class Bit : int {
    Unk = -1,
    k32,
    k64,
  };

  OS os{OS::Unk};
  Arch arch{UnknownArch{}};
  Bit bits{Bit::Unk};

  // Runtime-owned backend identity. All CC-core resources and ISA extensions
  // used by Spine selection/lowering are queried from this handle on demand.
  spert::BackendHandle _backend_handle{};

  uint32_t kernel_capabilities{backends::NativeSpeKernelCapabilities()};
  uint32_t num_threads{0};

  enum class Feature : int {
    JIT = 0,
    Debug,
  };

  /**
   * The library used by the target.
   */
  enum class Lib : int {
    Unk = -1,
    MKL,
  };
  std::vector<Feature> features;
  std::vector<Lib> libs;

  explicit Target(OS o = OS::Linux,
                  Arch a = UnknownArch{},
                  Bit b = Bit::Unk,
                  const std::vector<Feature>& features = {},
                  const std::vector<Lib>& libs = {});

  bool defined() const {
    return os != OS::Unk && IsDefined(arch) && bits != Bit::Unk;
  }

  //! Get the Runtime architecture, it is casted to integer to avoid header file
  //! depending.
  spert::BackendHandle backend_handle() const { return _backend_handle; }

  int runtime_arch() const;

  int max_num_threads() const;

  int get_multi_processor_count() const;

  int get_max_threads_per_sm() const;

  int get_max_blocks_per_sm() const;

  int get_target_bits() const;

  std::vector<Lib> get_target_libs() const;

  bool get_supports_cooperative_launch() const;

  std::string arch_str() const;

  std::string device_name_str() const;

  bool operator==(const Target& other) const;
  bool operator!=(const Target& other) const { return !(*this == other); }
  friend std::ostream& operator<<(std::ostream& os, const Target& target);
};

/// Named targets bind their corresponding runtime backend by default. Resource
/// and ISA properties remain owned by spert and are queried through the handle.
/// Explicit handles are retained, including generic simulation instances.
/// K1: A60, IME1, VLEN256.
struct SpacemiTK1Target : public Target {
    explicit SpacemiTK1Target(spert::BackendHandle backend_handle = spert::backend("spacemit-k1"),
                              OS os = OS::Linux)
        : Target(os, UnknownArch{}, Bit::k64) {
        this->_backend_handle = backend_handle;
    }
};

/// K3 AI cores: A100, IME2, VLEN1024.
struct SpacemiTK3Target : public Target {
    explicit SpacemiTK3Target(spert::BackendHandle backend_handle = spert::backend("spacemit-k3"),
                              OS os = OS::Linux)
        : Target(os, UnknownArch{}, Bit::k64) {
        this->_backend_handle = backend_handle;
    }
};

/// K3 general-purpose cores: X100, IME1, VLEN256.
struct SpacemiTK3X100Target : public Target {
    explicit SpacemiTK3X100Target(spert::BackendHandle backend_handle = spert::backend("spacemit-k3-x100"),
                                  OS os = OS::Linux)
        : Target(os, UnknownArch{}, Bit::k64) {
        this->_backend_handle = backend_handle;
    }
};

/// Select by the runtime core architecture without replacing the supplied
/// backend instance. Missing or unsupported backends are rejected explicitly.
Target MakeSpacemiTTarget(spert::BackendHandle backend_handle = spert::default_backend(),
                          Target::OS os = Target::OS::Linux);

const Target& UnkTarget();

const Target& DefaultHostTarget();

const Target& DefaultNVGPUTarget();

const Target& DefaultHygonDcuHipTarget();

const Target& DefaultHygonDcuSyclTarget();

const Target& DefaultDeviceTarget();

const Target& DefaultCustomDeviceTarget();

const Target& DefaultTarget();

int GetMaxThreads();

int GetMaxBlocks();

}  // namespace common
}  // namespace cinn
