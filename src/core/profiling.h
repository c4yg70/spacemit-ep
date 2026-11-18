// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace spacemit::core {

#ifdef __riscv
using SpineTimePoint = long long;
SpineTimePoint GetTimeNow();
#else
using SpineTimePoint = std::chrono::high_resolution_clock::time_point;

inline long long SpineTimeDiffMicroSeconds(SpineTimePoint start_time) {
    auto end_time = std::chrono::high_resolution_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
}

inline long long SpineTimeDiffMicroSeconds(SpineTimePoint start_time, SpineTimePoint end_time) {
    return std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
}

inline SpineTimePoint GetTimeNow() {
    return std::chrono::high_resolution_clock::now();
}
#endif

enum SpineEventCategory { SESSION_EVENT = 0, NODE_EVENT, KERNEL_EVENT, API_EVENT, EVENT_CATEGORY_MAX };

struct SpineEventRecord {
    SpineEventRecord() = default;

    SpineEventRecord(SpineEventCategory                              category,
                     int                                             process_id,
                     int                                             thread_id,
                     std::string &&                                  event_name,
                     long long                                       time_stamp,
                     long long                                       duration,
                     std::unordered_map<std::string, std::string> && event_args) :
        cat(category),
        pid(process_id),
        tid(thread_id),
        name(std::move(event_name)),
        ts(time_stamp),
        dur(duration),
        args(std::move(event_args)) {}

    SpineEventRecord(SpineEventCategory                                   category,
                     int                                                  process_id,
                     int                                                  thread_id,
                     const std::string &                                  event_name,
                     long long                                            time_stamp,
                     long long                                            duration,
                     const std::unordered_map<std::string, std::string> & event_args) :
        cat(category),
        pid(process_id),
        tid(thread_id),
        name(event_name),
        ts(time_stamp),
        dur(duration),
        args(event_args) {}

    SpineEventRecord(const SpineEventRecord & other)             = default;
    SpineEventRecord(SpineEventRecord && other) noexcept         = default;
    SpineEventRecord & operator=(const SpineEventRecord & other) = default;
    SpineEventRecord & operator=(SpineEventRecord && other)      = default;

    SpineEventCategory                           cat = SpineEventCategory::API_EVENT;
    int                                          pid = -1;
    int                                          tid = -1;
    std::string                                  name{};
    long long                                    ts  = 0;
    long long                                    dur = 0;
    std::unordered_map<std::string, std::string> args{};
};

using SpineEvents = std::vector<SpineEventRecord>;

class SpineProfile {
  public:
    SpineProfile(const std::string & file_name, const int64_t thread_num = 1);
    ~SpineProfile();

    void StartProfiling();

    SpineTimePoint StartPoint(ptrdiff_t tid);

    void EndPoint(SpineEventCategory                                                 category,
                  const std::string &                                                event_name,
                  const SpineTimePoint &                                             start_time,
                  const std::initializer_list<std::pair<std::string, std::string>> & event_args,
                  ptrdiff_t                                                          tid);

    std::string EndProfiling();

  private:
    bool                        enabled_{ false };
    std::mutex                  mutex_;
    int64_t                     thread_num_{ 1 };
    size_t                      max_num_events_{ 1000 * 1000 };
    SpineTimePoint              profiling_start_time_;
    std::vector<SpineEvents>    thread_events_;
    std::vector<SpineTimePoint> thread_start_points_;

    std::string profile_stream_file_;
#if defined(__wasm__)
    /*
   * The simplest way to emit profiling data in WebAssembly is to print out to console,
   * since browsers can't access to a file system directly.
   * TODO: Consider MEMFS or IndexedDB instead of console.
   */
    std::ostream & profile_stream_{ std::cout };
#else
    std::ofstream profile_stream_;
#endif
};

// clang-format off
#ifdef SPINE_KERNEL_DEBUG_PROFILE_ENABLE
#ifdef SPINE_KERNEL_DEBUG_PROFILE_DETAIL_ENABLE
#define SPINE_KERNEL_DEBUG_PROFILE(profile_block, doc_string, context, thread_idx, ...)                 \
            {                                                                                                   \
                auto __node_start_point__ =                                                                     \
                    context->spine_profile ? context->spine_profile->StartPoint(context->GetTid(thread_idx)) : ::spacemit::core::SpineTimePoint(); \
                profile_block;                                                                                  \
                if (context->spine_profile)                                                                     \
                    context->spine_profile->EndPoint(::spacemit::core::SpineEventCategory::KERNEL_EVENT, doc_string,              \
                                                     __node_start_point__, { __VA_ARGS__ }, context->GetTid(thread_idx));        \
            }
#else
#define SPINE_KERNEL_DEBUG_PROFILE(profile_block, doc_string, context, thread_idx, ...)                 \
            {                                                                                                   \
                auto __node_start_point__ =                                                                     \
                    context->spine_profile ? context->spine_profile->StartPoint(context->GetTid(thread_idx)) : ::spacemit::core::SpineTimePoint(); \
                profile_block;                                                                                  \
                if (context->spine_profile)                                                                     \
                    context->spine_profile->EndPoint(::spacemit::core::SpineEventCategory::KERNEL_EVENT, doc_string,              \
                                                     __node_start_point__, {}, context->GetTid(thread_idx));                     \
            }
#endif
#else
#define SPINE_KERNEL_DEBUG_PROFILE(profile_block, doc_string, context, thread_idx, ...) profile_block
#endif
// clang-format on

}  // namespace spacemit::core
