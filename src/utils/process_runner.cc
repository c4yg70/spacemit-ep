// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "utils/process_runner.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>

#include "core/spine_exception.h"

namespace spacemit::utils {

ProcessResult RunProcess(const std::vector<std::string> & argv) {
    SPINE_EXPECT(!argv.empty(), "RunProcess requires a non-empty argv");
    std::vector<char *> raw_argv;
    raw_argv.reserve(argv.size() + 1);
    for (const auto & arg : argv) {
        SPINE_EXPECT(!arg.empty(), "RunProcess arguments must be non-empty");
        raw_argv.push_back(const_cast<char *>(arg.c_str()));
    }
    raw_argv.push_back(nullptr);

    int output[2];
    if (::pipe(output) != 0) {
        SPINE_THROW_EX("cannot create process output pipe ({}): {}", std::strerror(errno), argv.front());
    }
    const pid_t child = ::fork();
    if (child < 0) {
        ::close(output[0]);
        ::close(output[1]);
        SPINE_THROW_EX("cannot start process ({}): {}", std::strerror(errno), argv.front());
    }
    if (child == 0) {
        ::close(output[0]);
        if (::dup2(output[1], STDOUT_FILENO) < 0) {
            _exit(127);
        }
        ::close(output[1]);
        ::execvp(raw_argv[0], raw_argv.data());
        _exit(127);
    }
    ::close(output[1]);

    ProcessResult result;
    char          buffer[4096];
    for (;;) {
        const auto count = ::read(output[0], buffer, sizeof(buffer));
        if (count > 0) {
            result.stdout_text.append(buffer, static_cast<size_t>(count));
        } else if (count < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    ::close(output[0]);

    int   status = 0;
    pid_t waited = 0;
    do {
        waited = ::waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0) {
        SPINE_THROW_EX("cannot wait for process ({}): {}", std::strerror(errno), argv.front());
    }
    if (WIFEXITED(status)) {
        result.exited    = true;
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.signal = WTERMSIG(status);
    }
    return result;
}

}  // namespace spacemit::utils
