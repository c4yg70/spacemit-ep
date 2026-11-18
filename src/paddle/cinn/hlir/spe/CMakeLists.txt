core_gather_headers()

gather_srcs(
  cinnapi_src
  SRCS
  tile_op_strategy.cc
  tile_invocation_binding.cc
  tile_tensor_view.cc
  tile_access_lowering.cc
  tile_scalar_sharing.cc
  nn.cc
  eltwise.cc
  pointwise_call.cc
  pointwise_execution_policy.cc
  pointwise_execution_plan.cc
  transform.cc
  loop_schedule.cc
  loop_schedule_declare.cc)
