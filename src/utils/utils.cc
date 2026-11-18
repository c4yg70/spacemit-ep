// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include <pthread.h>
#include <sched.h>

#include "core/env.h"

namespace spacemit::utils {

int SetSchedAffinity(const std::vector<int> & cpu_ids) {
    if (cpu_ids.size() == 0) {
        return 0;
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    pthread_t main_thread = pthread_self();
    for (size_t i = 0; i < cpu_ids.size(); i++) {
        CPU_SET(cpu_ids[i], &cpuset);
    }
    int s = pthread_setaffinity_np(main_thread, sizeof(cpu_set_t), &cpuset);
    if (s != 0) {
        SPINE_THROW_EX("Spine Executor Set thread affinity error.");
    }
    return 0;
}

std::string ResolveSpacemitEpDumpPath(const std::string & default_path, const std::string & artifact_name) {
    const auto prefix = ParseEnvironmentVariableWithDefault<std::string>(::spacemit::core::SPACEMIT_EP_DUMP_PREFIX, "");
    return prefix.empty() ? default_path : prefix + "_" + artifact_name;
}

bool FloatEqual(float lhs, float rhs, float epsilon) {
    return std::fabs(lhs - rhs) < epsilon;
}

std::string SanitizeFileName(const std::string & file_name, size_t max_length) {
    auto s = file_name;
    for (char & c : s) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')) {
            c = '_';
        }
    }

    if (s.size() > max_length) {
        s = s.substr(0, max_length);
    }

    return s;
}

uint16_t hexStringToUint16(const std::string & hexStr) {
    try {
        size_t pos = 0;
        if (hexStr.substr(0, 2) == "0x" || hexStr.substr(0, 2) == "0X") {
            pos = 2;
        }
        unsigned long result = std::stoul(hexStr.substr(pos), nullptr, 16);
        if (result > std::numeric_limits<uint16_t>::max()) {
            SPINE_THROW_EX("Converted value is out of range for uint16_t");
        }
        return static_cast<uint16_t>(result);
    } catch (const std::invalid_argument & e) {
        SPINE_THROW_EX("Invalid hexadecimal string");
    } catch (const std::out_of_range & e) {
        throw;
    }
}

}  // namespace spacemit::utils
