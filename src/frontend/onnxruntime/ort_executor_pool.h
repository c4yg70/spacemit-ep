// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

namespace spacemit::frontend {
class OrtExecutorPool {
  public:
    explicit OrtExecutorPool(size_t executor_num);

    size_t AcquireExecutor();
    void   ReleaseExecutor(size_t executor_index);

    size_t GetExecutorNum() const { return busy_.size(); }

  private:
    std::mutex              mutex_;
    std::condition_variable cv_;
    std::vector<bool>       busy_;
    size_t                  next_executor_{ 0 };
    std::atomic<int>        active_runs_{ 0 };
};

}  // namespace spacemit::frontend
