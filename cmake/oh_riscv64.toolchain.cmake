include_guard(GLOBAL)

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(CMAKE_SYSTEM_VERSION 1)

if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(riscv)")
  message(STATUS "HOST SYSTEM ${CMAKE_HOST_SYSTEM_PROCESSOR}")
  set(CMAKE_C_COMPILER clang)
  set(CMAKE_ASM_COMPILER clang)
  set(CMAKE_CXX_COMPILER clang++)
else()
  if(NOT RISCV_OHOS_ROOT_PATH AND DEFINED ENV{RISCV_OHOS_ROOT_PATH})
    file(TO_CMAKE_PATH "$ENV{RISCV_OHOS_ROOT_PATH}" RISCV_OHOS_ROOT_PATH)
  endif()
  if(NOT RISCV_OHOS_ROOT_PATH)
    message(
      FATAL_ERROR
        "Set RISCV_OHOS_ROOT_PATH to the target OHOS RISC-V toolchain root")
  endif()

  set(RISCV_OHOS_ROOT_PATH
      "${RISCV_OHOS_ROOT_PATH}"
      CACHE PATH "root path to riscv ohos toolchain")
  set(CMAKE_C_COMPILER "${RISCV_OHOS_ROOT_PATH}/bin/clang")
  set(CMAKE_ASM_COMPILER "${RISCV_OHOS_ROOT_PATH}/bin/clang")
  set(CMAKE_CXX_COMPILER "${RISCV_OHOS_ROOT_PATH}/bin/clang++")
  set(CMAKE_STRIP "${RISCV_OHOS_ROOT_PATH}/bin/llvm-strip")
  set(CMAKE_FIND_ROOT_PATH "${RISCV_OHOS_ROOT_PATH}/sysroot")
  set(CMAKE_SYSROOT "${RISCV_OHOS_ROOT_PATH}/sysroot")
  list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES RISCV_OHOS_ROOT_PATH
       GNU_MACHINE)
endif()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

set(STACK_SIZE_BYTES 16777216)

set(RISCV_MARCH_FLAGS
    "-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii")

string(
  APPEND
  CMAKE_C_FLAGS_INIT
  " -D__OHOS__ ${RISCV_MARCH_FLAGS} -mabi=lp64d -Wno-unused-command-line-argument -fuse-ld=lld -Wl,-z,stack-size=${STACK_SIZE_BYTES}"
)
string(
  APPEND
  CMAKE_CXX_FLAGS_INIT
  " -D__OHOS__ ${RISCV_MARCH_FLAGS} -mabi=lp64d -Wno-unused-command-line-argument -fuse-ld=lld -stdlib=libc++ -static-libstdc++ -Wl,--push-state,-Bstatic -lc++ -lc++abi -Wl,--pop-state -Wl,-z,stack-size=${STACK_SIZE_BYTES}"
)

string(
  APPEND
  CMAKE_SHARED_LINKER_FLAGS_INIT
  " -stdlib=libc++ -static-libgcc -static-libstdc++ -Wl,--push-state,-Bstatic -lgcc -lc++ -lc++abi -Wl,--pop-state -lm -Wl,-z,stack-size=${STACK_SIZE_BYTES}"
)

string(APPEND CMAKE_EXE_LINKER_FLAGS_INIT
       " -latomic -lm -mabi=lp64d -Wl,-z,stack-size=${STACK_SIZE_BYTES}")
string(APPEND CMAKE_MODULE_LINKER_FLAGS_INIT
       " -Wl,-z,stack-size=${STACK_SIZE_BYTES}")
