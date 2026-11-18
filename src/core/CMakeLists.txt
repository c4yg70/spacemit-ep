# The common core layer: the process-wide memory pool, exception macros and
# utility modules every other component shares. It is a static PIC archive that
# gets whole-archived into libspacemit_core.so, so the EP, the JIT-compiled
# region and the standalone model runtime all resolve one implementation.
set(TARGET_NAME spacemit_core_common)

# Keep runtime sources explicit. The engine-only spine_memory_planner is
# compiled by spine_utils and must not enter the standalone core DSO.
add_library(${TARGET_NAME} STATIC profiling.cc memory.cc ohos_float16_rtti.cc
                                  sha256.cc)
spine_configure_core_target(${TARGET_NAME})
set_target_properties(${TARGET_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Spelling stays "core/xxx.h" for the whole tree; the directory itself is the
# include root. `src` because the tree spells core headers as "core/xxx.h". The
# Allocator declarations live in the std-only public spacemit_ep_core.h.
target_include_directories(${TARGET_NAME} PUBLIC ${SPACEMIT_EP_ROOT_DIR}/src)
target_include_directories(${TARGET_NAME} PRIVATE ${SPINE_KERNEL_SRC_DIR}/inc)

# cpu_utils.h uses spine_arch_info; the memory pools use threading primitives.
target_link_libraries(
  ${TARGET_NAME}
  PUBLIC ${SPINE_ARCH_LIB}
  PRIVATE Threads::Threads)
