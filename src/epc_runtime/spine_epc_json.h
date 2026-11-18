// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Private syntax/type helpers shared by the manifest and safetensors readers.
// No JSON types cross the public runtime API or the core boundary.
#include <algorithm>
#include <charconv>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/spine_exception.h"

namespace spacemit::epc::json_detail {
using Json = nlohmann::json;

inline void Require(bool valid, const std::string & path, const std::string & reason) {
    if (!valid) {
        SPINE_THROW_EX("{}: {}", path, reason);
    }
}

inline Json Parse(const std::string & text, const std::string & path) {
    // nlohmann treats raw NUL as EOF. Reject it before parsing so bytes after
    // it cannot hide a second value; a JSON \u0000 escape remains valid data.
    Require(text.find('\0') == std::string::npos, path, "raw NUL is not valid JSON");
    std::vector<std::set<std::string>> keys;
    try {
        return Json::parse(text, [&](int depth, Json::parse_event_t event, Json & value) {
            Require(depth <= 64, path, "JSON nesting exceeds 64 levels");
            if (event == Json::parse_event_t::object_start) {
                keys.emplace_back();
            } else if (event == Json::parse_event_t::key) {
                Require(keys.back().insert(value.get<std::string>()).second, path,
                        "duplicate key '" + value.get<std::string>() + "'");
            } else if (event == Json::parse_event_t::object_end) {
                keys.pop_back();
            }
            return true;
        });
    } catch (const Json::exception & error) {
        SPINE_THROW_EX("{}: {}", path, error.what());
    }
}

inline void Keys(const Json &                            object,
                 const std::string &                     path,
                 std::initializer_list<std::string_view> required,
                 std::initializer_list<std::string_view> optional = {}) {
    Require(object.is_object(), path, "expected object");
    for (const auto key : required) {
        Require(object.contains(std::string(key)), path, "missing field '" + std::string(key) + "'");
    }
    for (auto it = object.begin(); it != object.end(); ++it) {
        Require(std::find(required.begin(), required.end(), it.key()) != required.end() ||
                    std::find(optional.begin(), optional.end(), it.key()) != optional.end(),
                path, "unknown field '" + it.key() + "'");
    }
}

inline std::string String(const Json & value, const std::string & path) {
    Require(value.is_string(), path, "expected string");
    return value.get<std::string>();
}

inline uint64_t UIntString(const Json &        value,
                           const std::string & path,
                           uint64_t            maximum = std::numeric_limits<uint64_t>::max(),
                           int                 base    = 10) {
    const auto   text  = String(value, path);
    const size_t start = base == 16 ? 2 : 0;
    Require(text.size() > start && (base != 16 || text.substr(0, 2) == "0x"), path, "expected unsigned integer string");
    if (base == 16) {
        Require(text.size() <= 18, path, "hexadecimal uint64 exceeds 16 digits");
    }
    if (base == 10) {
        Require(text == "0" || text.front() != '0', path, "non-canonical decimal integer");
    }
    uint64_t   result = 0;
    const auto parsed = std::from_chars(text.data() + start, text.data() + text.size(), result, base);
    Require(parsed.ec == std::errc() && parsed.ptr == text.data() + text.size() && result <= maximum, path,
            "integer is invalid or out of range");
    return result;
}

inline uint64_t UIntNumber(const Json & value, const std::string & path, uint64_t maximum) {
    Require(value.is_number_unsigned() || (value.is_number_integer() && value.get<int64_t>() >= 0), path,
            "expected non-negative integer number");
    const auto result = value.get<uint64_t>();
    Require(result <= maximum, path, "integer out of range");
    return result;
}

inline bool Flag(const Json & value, const std::string & path) {
    Require(value.is_boolean(), path, "expected boolean");
    return value.get<bool>();
}

inline bool LowerHex(const std::string & value) {
    return !value.empty() && std::all_of(value.begin(), value.end(),
                                         [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

inline std::string Digest(const Json & value, const std::string & path) {
    auto text = String(value, path);
    Require(text.size() == 64 && LowerHex(text), path, "expected 64 lowercase hexadecimal digits");
    return text;
}
}  // namespace spacemit::epc::json_detail
