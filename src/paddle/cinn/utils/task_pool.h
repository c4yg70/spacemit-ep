// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// A TEMPORARY worker pool for the tile compiler's own compile-time stages.
//
// This is deliberately not `parallel_run` (paddle/cinn/utils/multi_threading.h):
// that helper spawns `threads - 1` threads per call and joins them, throws away
// the per-index error identity, and would pay the CINN `thread_local`
// construction cost (isl context, info registry, debug manager) once per stage.
// A compile keeps ONE pool across its stages and destroys it before returning.

#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace cinn::utils {

/// Clamp a requested compile fan-out to what this machine can serve:
///   0     -> auto = max(1, hardware_concurrency() / 4)
///   n > 0 -> min(n, hardware_concurrency())
/// Never fails: an out-of-range request is clamped, not rejected (a user-visible
/// option should not turn into a compile error on a small machine).
int ResolveParallelThreads(uint32_t requested_threads);

/// A temporary worker pool serving every parallel stage of ONE tile-compiler
/// region compile. Created by TileCompilerLowerWithMetadata, destroyed before it
/// returns: no static or global pool, no reuse across regions, graphs or
/// executors. A null pool pointer means "run everything inline".
///
/// Contract:
///   * `For()` never returns before every index completed, so the region between
///     two `For()` calls is quiescent and no separate barrier object is needed.
///   * One `For()` at a time; a concurrent second caller is a bug and fails loud.
///   * `For()` called FROM a worker runs inline instead of blocking on the pool
///     it is draining, so nesting cannot deadlock (debug builds assert on it).
///   * Worker threads are created lazily, on the first `For(count > 1)`; a pool
///     resolved to one thread never creates any.
///   * Which worker runs which index must never affect the result — each index
///     writes its own slot (the caller's, not the pool's, responsibility).
class TaskPool {
  public:
    explicit TaskPool(uint32_t requested_threads);
    ~TaskPool();
    TaskPool(const TaskPool &) = delete;
    TaskPool & operator=(const TaskPool &) = delete;

    /// Run `fn(0 .. count-1)`, each index exactly once. Exceptions are captured
    /// per index; after every worker joined, the LOWEST index that threw is
    /// rethrown, so a failing compile reports the same error on every run.
    void For(std::size_t count, const std::function<void(std::size_t)> & fn);

    /// Resolved fan-out recorded at construction (1 = serial).
    int threads() const { return resolved_threads_; }

    /// Worker threads actually created so far (0 until the first `For(count > 1)`).
    int size() const { return static_cast<int>(workers_.size()); }

  private:
    void EnsureWorkers();
    void WorkerLoop(int worker_index);

    int                               resolved_threads_{ 1 };
    bool                              started_{ false };
    bool                              shutdown_{ false };
    bool                              in_for_{ false };
    std::size_t                       pending_{ 0 };
    std::mutex                        mutex_;
    std::condition_variable           work_cv_;
    std::condition_variable           done_cv_;
    std::queue<std::function<void()>> tasks_;
    std::vector<std::thread>          workers_;
};

/// The single dispatch helper: a null pool (or one resolved to one thread, or
/// `count <= 1`) runs the very same loop inline, so no call site repeats the
/// fallback and "forgot to handle the serial case" cannot happen.
void ParallelFor(TaskPool * pool, std::size_t count, const std::function<void(std::size_t)> & fn);

}  // namespace cinn::utils
