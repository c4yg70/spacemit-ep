// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/profiling.h"

#include <unistd.h>

// clang-format off
#if defined(__MACH__) || defined(__wasm__) || defined(_AIX)
#include <pthread.h>
#else
#include <sys/syscall.h>
#endif
#include <fstream>

// clang-format on

namespace spacemit::core {

namespace {
static constexpr const char * event_category_names_[EVENT_CATEGORY_MAX] = { "Session", "Node", "Kernel", "Api" };

unsigned int GetProcessId() {
#if defined(__MACH__) || defined(__wasm__) || defined(_AIX)
    return static_cast<unsigned int>(getpid());
#else
    return static_cast<unsigned int>(syscall(SYS_getpid));
#endif
}

unsigned int GetThreadId() {
#if defined(__MACH__)
    uint64_t tid64;
    pthread_threadid_np(NULL, &tid64);
    return static_cast<unsigned int>(tid64);
#elif __FreeBSD__
    long tid;
    thr_self(&tid);
    return static_cast<unsigned int>(tid);
#elif defined(__wasm__) || defined(_AIX)
    return static_cast<unsigned int>(pthread_self());
#else
    return static_cast<unsigned int>(syscall(SYS_gettid));
#endif
}

#ifdef __riscv

// clang-format off
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wregister"
#endif

#define CLK_MHZ 24ll

#ifdef __ASSEMBLY__
#define __ASM_STR(x) x
#else
#define __ASM_STR(x) #x
#endif

#define CSR_TIME 0xc01

#define csr_read(csr)                                                              \
  ({                                                                             \
      register unsigned long __v;                                                \
      __asm__ __volatile__("csrr %0, " __ASM_STR(csr) : "=r"(__v) : : "memory"); \
      __v;                                                                       \
  })

// clang-format on

static inline SpineTimePoint get_cycles(void) {
    return (SpineTimePoint) csr_read(CSR_TIME);
}
#endif

}  // namespace

#ifdef __riscv
SpineTimePoint GetTimeNow() {
    return get_cycles();
}
#endif

SpineProfile::SpineProfile(const std::string & file_name, const int64_t thread_num) :
    thread_num_(std::max(int64_t(1), thread_num)),
    profile_stream_file_(file_name) {
    thread_events_.resize(thread_num);
    for (int64_t i = 0; i < thread_num; i++) {
        thread_events_[i].reserve(max_num_events_);
    }
}

SpineProfile::~SpineProfile() {}

void SpineProfile::StartProfiling() {
#ifdef __riscv
    profiling_start_time_ = get_cycles();
#else
    profiling_start_time_ = std::chrono::high_resolution_clock::now();
#endif

    enabled_ = true;
}

SpineTimePoint SpineProfile::StartPoint(ptrdiff_t tid) {
#ifdef __riscv
    return get_cycles();
#else
    auto start_time = std::chrono::high_resolution_clock::now();
    return start_time;
#endif
}

void SpineProfile::EndPoint(SpineEventCategory                                                 category,
                            const std::string &                                                event_name,
                            const SpineTimePoint &                                             start_time,
                            const std::initializer_list<std::pair<std::string, std::string>> & event_args,
                            ptrdiff_t                                                          tid) {
    if (tid >= thread_num_) {
        return;
    }
#ifdef __riscv
    long long dur = get_cycles() - start_time;
    long long ts  = start_time - profiling_start_time_;
    dur /= CLK_MHZ;
    ts /= CLK_MHZ;
#else
    long long dur = SpineTimeDiffMicroSeconds(start_time);
    long long ts  = SpineTimeDiffMicroSeconds(profiling_start_time_, start_time);
#endif

    auto & cur_events = thread_events_[tid];

    SpineEventRecord event(category, GetProcessId(), static_cast<int>(tid), event_name, ts, dur,
                           { event_args.begin(), event_args.end() });
    if (cur_events.size() < max_num_events_) {
        cur_events.emplace_back(std::move(event));
    }
}

std::string SpineProfile::EndProfiling() {
    if (!enabled_ || thread_events_.empty()) {
        return std::string();
    }

#if !defined(__wasm__)
    profile_stream_.open(profile_stream_file_, std::ios::out | std::ios::trunc);
#endif

    std::lock_guard<std::mutex> lock(mutex_);
    profile_stream_ << "[\n";

    bool first_event = true;
    for (size_t tid = 0; tid < thread_events_.size(); ++tid) {
        auto & cur_events = thread_events_[tid];
        for (size_t i = 0; i < cur_events.size(); ++i) {
            if (!first_event) {
                profile_stream_ << ",\n";
            }
            first_event = false;
            auto & rec  = cur_events[i];
            profile_stream_ << R"({"cat" : ")" << event_category_names_[rec.cat] << "\",";
            profile_stream_ << "\"pid\" :" << rec.pid << ",";
            profile_stream_ << "\"tid\" :" << rec.tid << ",";
            profile_stream_ << "\"dur\" :" << rec.dur << ",";
            profile_stream_ << "\"ts\" :" << rec.ts << ",";
            profile_stream_ << R"("ph" : "X",)";
            profile_stream_ << R"("name" :")" << rec.name << "\",";
            profile_stream_ << "\"args\" : {";
            bool is_first_arg = true;
            for (std::pair<std::string, std::string> event_arg : rec.args) {
                if (!is_first_arg) {
                    profile_stream_ << ",";
                }
                if (!event_arg.second.empty() && (event_arg.second[0] == '{' || event_arg.second[0] == '[')) {
                    profile_stream_ << "\"" << event_arg.first << "\" : " << event_arg.second << "";
                } else {
                    profile_stream_ << "\"" << event_arg.first << "\" : \"" << event_arg.second << "\"";
                }
                is_first_arg = false;
            }
            profile_stream_ << "}}";
        }
    }

    profile_stream_ << "\n]\n";

#if !defined(__wasm__)
    profile_stream_.close();
#endif

    enabled_ = false;

    return profile_stream_file_;
}

}  // namespace spacemit::core
