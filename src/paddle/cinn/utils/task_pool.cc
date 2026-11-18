// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/utils/task_pool.h"

#include <glog/logging.h>
#include <pthread.h>

#include <algorithm>
#include <exception>
#include <string>
#include <utility>

#include "paddle/common/enforce.h"

namespace cinn::utils {

namespace {

// Set while a worker runs a task, so a nested `For` issued by that task can see
// that blocking on the pool would deadlock.
thread_local bool t_in_parallel_region = false;

class ParallelRegionGuard {
  public:
    ParallelRegionGuard() : previous_(t_in_parallel_region) { t_in_parallel_region = true; }
    ~ParallelRegionGuard() { t_in_parallel_region = previous_; }
    ParallelRegionGuard(const ParallelRegionGuard &) = delete;
    ParallelRegionGuard & operator=(const ParallelRegionGuard &) = delete;

  private:
    bool previous_;
};

bool InParallelRegion() { return t_in_parallel_region; }

}  // namespace

int ResolveParallelThreads(uint32_t requested_threads) {
    const uint32_t hardware = std::max(1U, std::thread::hardware_concurrency());
    // Compiling is one burst on the critical path of the first inference; it
    // must not take the whole machine — least of all the cores the runtime
    // thread pool is about to use. `hardware / 4` is the conservative default;
    // pass `n` explicitly to go wider and `1` to stay serial.
    uint32_t resolved = requested_threads == 0 ? std::max(1U, hardware / 4) : requested_threads;
    if (resolved > hardware) {
        LOG(WARNING) << "requested compile fan-out " << resolved << " exceeds hardware_concurrency " << hardware
                     << "; clamping";
        resolved = hardware;
    }
    VLOG(3) << "compile fan-out requested=" << requested_threads << " resolved=" << resolved
            << " hardware_concurrency=" << hardware;
    return static_cast<int>(resolved);
}

TaskPool::TaskPool(uint32_t requested_threads) : resolved_threads_(ResolveParallelThreads(requested_threads)) {}

TaskPool::~TaskPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // `For` joins before it returns, so a non-idle pool here means another
        // thread is still inside `For` — never silently join, that would let the
        // caller destroy state the tasks are reading.
        PADDLE_ENFORCE_EQ(in_for_, false,
                          ::common::errors::InvalidArgument("TaskPool destroyed while a parallel region is running"));
        PADDLE_ENFORCE_EQ(pending_, 0UL,
                          ::common::errors::InvalidArgument("TaskPool destroyed with pending tasks"));
        shutdown_ = true;
    }
    work_cv_.notify_all();
    for (auto & worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void TaskPool::EnsureWorkers() {
    // Under the lock: a concurrent second `For` must not race the spawn. The new
    // workers block on the same mutex until this returns, which is exactly what
    // we want — they must not run a task before `pending_` is armed.
    std::lock_guard<std::mutex> lock(mutex_);
    if (started_) {
        return;
    }
    started_ = true;
    if (resolved_threads_ <= 1) {
        return;  // resolved to serial: no worker thread is ever created
    }
    workers_.reserve(static_cast<std::size_t>(resolved_threads_));
    for (int index = 0; index < resolved_threads_; ++index) {
        workers_.emplace_back([this, index] { WorkerLoop(index); });
    }
    VLOG(3) << "TaskPool started " << workers_.size() << " compile workers";
}

void TaskPool::WorkerLoop(int worker_index) {
    const std::string name = "tilec-" + std::to_string(worker_index);
    ::pthread_setname_np(::pthread_self(), name.c_str());
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [this] { return shutdown_ || !tasks_.empty(); });
            if (tasks_.empty()) {
                return;  // only reachable once shutdown_ is set
            }
            task = std::move(tasks_.front());
            tasks_.pop();
        }
        task();
    }
}

void TaskPool::For(std::size_t count, const std::function<void(std::size_t)> & fn) {
    if (count == 0) {
        return;
    }
    if (count == 1) {
        fn(0);
        return;
    }
    if (InParallelRegion()) {
        // A worker must never block on the pool it is draining: run inline. A
        // debug build treats the nesting as the bug it is; a release build keeps
        // the result correct (the very same loop) instead of deadlocking.
#if !defined(NDEBUG)
        PADDLE_THROW(::common::errors::InvalidArgument(
            "nested TaskPool::For(%zu) issued from a pool worker would deadlock", count));
#endif
        for (std::size_t index = 0; index < count; ++index) {
            fn(index);
        }
        return;
    }
    EnsureWorkers();
    if (workers_.empty()) {
        for (std::size_t index = 0; index < count; ++index) {
            fn(index);
        }
        return;
    }

    // One error slot per index, each with exactly one writer: the slots need no
    // synchronisation and the rethrow can pick the lowest failing index, so a
    // failing compile reports the same error on every run.
    std::vector<std::exception_ptr> errors(count);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        PADDLE_ENFORCE_EQ(in_for_, false,
                          ::common::errors::InvalidArgument("TaskPool::For is not reentrant across threads"));
        in_for_  = true;
        pending_ = count;
        for (std::size_t index = 0; index < count; ++index) {
            tasks_.emplace([this, &fn, &errors, index] {
                ParallelRegionGuard guard;
                try {
                    fn(index);
                } catch (...) {
                    errors[index] = std::current_exception();
                }
                std::lock_guard<std::mutex> done_lock(mutex_);
                if (--pending_ == 0) {
                    done_cv_.notify_all();
                }
            });
        }
    }
    work_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [this] { return pending_ == 0; });
        in_for_ = false;
    }
    for (std::size_t index = 0; index < count; ++index) {
        if (errors[index]) {
            std::rethrow_exception(errors[index]);
        }
    }
}

void ParallelFor(TaskPool * pool, std::size_t count, const std::function<void(std::size_t)> & fn) {
    if (pool != nullptr) {
        pool->For(count, fn);
        return;
    }
    for (std::size_t index = 0; index < count; ++index) {
        fn(index);
    }
}

}  // namespace cinn::utils
