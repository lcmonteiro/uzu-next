# Most tests are translation units of static_asserts, so the build *is* the test run: a failed
# property is a compile error at the line that states it. Each still gets an executable, so ctest
# reports the suite by name. learning_test is the one that runs rather than compiles.

set(UZU_COMPILE_TIME_TESTS
  dual_test.cpp
  graph_test.cpp
  tuner_test.cpp)

set(UZU_RUNTIME_TESTS
  learning_test.cpp)

foreach(source IN LISTS UZU_COMPILE_TIME_TESTS UZU_RUNTIME_TESTS)
  get_filename_component(name ${source} NAME_WE)
  set(target uzu_${name})

  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE uzu::uzu)
  # Rooted at the repository, so a test says `#include "tests/fixtures/lane_problem.hpp"`.
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR})
  uzu_warnings(${target})

  if(${source} IN_LIST UZU_COMPILE_TIME_TESTS)
    uzu_constexpr_budget(${target})
  endif()

  add_test(NAME ${name} COMMAND ${target})
endforeach()
