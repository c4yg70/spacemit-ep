// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#pragma once

#include <benchmark/benchmark.h>

#include <functional>
#include <random>
#include <thread>

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
#endif
