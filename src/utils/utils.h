// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
// core/spine_exception.h owns FMT_HEADER_ONLY and must be the first fmt consumer
// in the translation unit: fmt decides header-only vs. linked at its FIRST
// inclusion, so a bare <fmt/...> include ahead of it would leave the TU
// referencing symbols no library in this build provides.
#include "core/spine_exception.h"

#include <absl/algorithm/container.h>
#include <absl/container/btree_set.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/container/inlined_vector.h>
#include <absl/status/status.h>
#include <absl/status/statusor.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <absl/strings/str_split.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <fmt/chrono.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#define UNUSED_PARAMETER(parameter) static_cast<void>(parameter)

// clang-format off
#ifdef _MSC_VER
#define SPINE_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__CLANG__)
#define SPINE_FORCE_INLINE inline __attribute__((always_inline))
#else
#define SPINE_FORCE_INLINE inline
#endif
// clang-format on

namespace spacemit::utils {

// SPINE_THROW_EX / SPINE_EXPECT / SPINE_WARN_EX and typed exception wrappers
// come from core/spine_exception.h
// (included above). They are used unqualified throughout the EP, exactly as
// before the move.

inline std::ostream & Log(const std::string & message) {
    return std::cerr << message;
}

template <typename... Args> using spine_hash_map = std::unordered_map<Args...>;
template <typename... Args> using spine_hash_set = absl::flat_hash_set<Args...>;

template <typename T> inline T ceil_divide(T x, T y) {
    return (x + y - 1) / y;
}

template <typename T> inline T ceil_align(T x, T y) {
    return ((x + y - 1) / y) * y;
}

int SetSchedAffinity(const std::vector<int> & cpu_ids);

template <typename T> std::optional<T> ParseEnvironmentVariable(const std::string & name) {
    const char * value_cstr = std::getenv(name.c_str());
    if (!value_cstr) {
        return {};
    }
    if constexpr (std::is_same_v<T, std::string>) {
        return std::string(value_cstr);
    } else {
        std::istringstream iss{ value_cstr };
        T                  parsed_value;
        if (!(iss >> parsed_value) || !iss.eof()) {
            return {};
        }
        return parsed_value;
    }
}

template <typename T> T ParseEnvironmentVariableWithDefault(const std::string & name, const T & default_value) {
    const auto parsed = ParseEnvironmentVariable<T>(name);
    if (parsed.has_value()) {
        return *parsed;
    }

    return default_value;
}

std::string ResolveSpacemitEpDumpPath(const std::string & default_path, const std::string & artifact_name);

bool        FloatEqual(float lhs, float rhs, float epsilon = 1e-6f);
std::string SanitizeFileName(const std::string & file_name, size_t max_length = 100);
uint16_t    hexStringToUint16(const std::string & hexStr);
}  // namespace spacemit::utils

#ifdef NDEBUG
#define SPINE_LOG(level, ...)
#else
#define SPINE_LOG(level, ...) ::spacemit::utils::Log(fmt::format(__VA_ARGS__))
#endif
