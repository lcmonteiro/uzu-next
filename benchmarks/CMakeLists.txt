add_executable(uzu_cost_bench cost_bench.cpp)
target_link_libraries(uzu_cost_bench PRIVATE uzu::uzu)
target_include_directories(uzu_cost_bench PRIVATE ${PROJECT_SOURCE_DIR})
uzu_warnings(uzu_cost_bench)
