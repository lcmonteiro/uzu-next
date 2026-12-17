add_executable(uzu_lane_tuning lane_tuning.cpp)
target_link_libraries(uzu_lane_tuning PRIVATE uzu::uzu)
uzu_warnings(uzu_lane_tuning)
