core_gather_headers()
gather_srcs(cinnapi_src SRCS schedule_base.cc ir_schedule.cc
            ir_schedule_util.cc schedule_desc.cc)

add_subdirectory(impl)
