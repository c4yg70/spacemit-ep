// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "frontend/onnxruntime/ort_executor_pool.h"

namespace spacemit::frontend {
OrtExecutorPool::OrtExecutorPool(size_t executor_num) {
    busy_.assign(executor_num, false);
}

size_t OrtExecutorPool::AcquireExecutor() {
    size_t executor_index = 0;
    {
        std::unique_lock<std::mutex> state_lock(mutex_);
        cv_.wait(state_lock, [&]() {
            for (bool is_busy : busy_) {
                if (!is_busy) {
                    return true;
                }
            }
            return false;
        });

        const size_t executor_count = busy_.size();
        for (size_t offset = 0; offset < executor_count; ++offset) {
            const size_t candidate = (next_executor_ + offset) % executor_count;
            if (!busy_[candidate]) {
                executor_index = candidate;
                break;
            }
        }

        busy_[executor_index] = true;
        next_executor_        = (executor_index + 1) % busy_.size();
    }

    active_runs_.fetch_add(1);
    return executor_index;
}

void OrtExecutorPool::ReleaseExecutor(size_t executor_index) {
    std::lock_guard<std::mutex> state_lock(mutex_);
    busy_[executor_index] = false;
    active_runs_.fetch_sub(1);
    cv_.notify_one();
}

}  // namespace spacemit::frontend
