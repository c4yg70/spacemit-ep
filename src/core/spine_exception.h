// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// fmt 11.2.0's header-only format.h defines _LIBCPP_REMOVE_TRANSITIVE_INCLUDES
// and calls unqualified malloc/free without including <stdlib.h>.
#include <stdlib.h>

// The single definition of the project's exception macros. They live in
// spacemit::core rather than in utils/utils.h so that the core layer (and the
// standalone runtime built on it) can fail loud without pulling in absl: fmt is
// the only third-party dependency here. utils/utils.h includes this header, so
// existing call sites retain their formatting syntax and runtime_error category.
// Typed wrappers let support probes distinguish invalid inputs from failures
// without scattering raw throw expressions across implementation files.
#define FMT_HEADER_ONLY
#include <fmt/base.h>
#include <fmt/format.h>

#include <stdexcept>
#include <string>

namespace spacemit::core {

// Keep the exception category explicit: dispatch support probes catch typed
// validation failures, while lifecycle failures use the default runtime_error.
#define SPINE_THROW_TYPED(exception_type, ...) throw exception_type(fmt::format(__VA_ARGS__))
#define SPINE_THROW_EX(...)                    SPINE_THROW_TYPED(std::runtime_error, __VA_ARGS__)
#define SPINE_THROW_INVALID_ARGUMENT(...)      SPINE_THROW_TYPED(std::invalid_argument, __VA_ARGS__)
#define SPINE_THROW_OVERFLOW(...)              SPINE_THROW_TYPED(std::overflow_error, __VA_ARGS__)
#define SPINE_THROW_LOGIC_ERROR(...)           SPINE_THROW_TYPED(std::logic_error, __VA_ARGS__)

#define SPINE_EXPECT(cond, ...)          \
    {                                    \
        if (!(cond)) {                   \
            SPINE_THROW_EX(__VA_ARGS__); \
        }                                \
    }

#define SPINE_WARN_EX(...) fmt::print(stderr, "warning: " + fmt::format(__VA_ARGS__))

}  // namespace spacemit::core
