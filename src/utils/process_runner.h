// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <vector>

namespace spacemit::utils {

// Result of a finished child process.
struct ProcessResult {
    // True when the process exited normally (WIFEXITED); false when it was
    // terminated by a signal or could not be started.
    bool        exited{ false };
    int         exit_code{ -1 };
    int         signal{ 0 };
    // The child's captured standard output. Standard error is not captured;
    // it passes through to the parent's stderr.
    std::string stdout_text;
};

// Runs argv[0] with the given arguments through fork + execvp (no shell, so
// arguments are passed verbatim and PATH lookup applies as usual). Throws
// std::runtime_error (via SPINE_THROW_EX) only for local failures - creating
// the pipe, forking or waiting; a failing child is reported through the
// returned status instead.
ProcessResult RunProcess(const std::vector<std::string> & argv);

}  // namespace spacemit::utils
