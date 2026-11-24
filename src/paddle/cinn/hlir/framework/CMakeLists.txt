add_subdirectory(pir)
core_gather_headers()

gather_srcs(
  cinnapi_src
  SRCS
  graph_compiler_util.cc
  op_strategy.cc
  operator_call.cc
  compile_error.cc
  spine_group_lowering.cc
  spine_bufferization.cc
  spine_zero_copy_analysis.cc
  spine_copy_composition.cc
  region_lowered_func_composer.cc
  spine_fusion_search.cc
  spine_group_cost_model.cc
  spine_group_window_plan.cc
  spine_loop_schedule_analysis.cc
  spine_operation_tile_plan.cc
  spine_tile_geometry.cc
  spine_tile_strategy.cc
  spine_value_names.cc
  target_capabilities.cc)

cinn_cc_library(pir_compiler SRCS pir_compiler.cc DEPS cinnapi op_dialect_vjp)
