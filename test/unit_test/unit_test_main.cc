/*
 * File: spacemit-ep/test/unit_test/test_main.cc
 * Project:
 * Created Date: 2023/11/03/23 15:49:49
 * Author: huangjinghui
 * -----
 * Last Modified: 2023/11/03/23 15:49:49
 * Modified By: huangjinghui
 * -----
 * Copyright (c) 2023 SpacemiT. All rights reserved.
 */
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef USE_ONNXRUNTIME_DLL
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#else
#endif
#include <google/protobuf/message_lite.h>
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif
#endif

#include <iostream>

#include "core/env.h"
#include "gtest/gtest.h"
#include <onnxruntime_cxx_api.h>

namespace onnxruntime {}  // namespace onnxruntime

#define TEST_MAIN main

int TEST_MAIN(int argc, char ** argv) {
    int status = 0;

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "unit_test");
        ::testing::InitGoogleTest(&argc, argv);
        status = RUN_ALL_TESTS();
    } catch (const std::exception & ex) {
        std::cerr << ex.what();
        status = -1;
    }

#ifndef USE_ONNXRUNTIME_DLL
    // make memory leak checker happy
    ::google::protobuf::ShutdownProtobufLibrary();
#endif
    return status;
}
