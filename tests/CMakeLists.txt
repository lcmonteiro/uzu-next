# Two kinds of test, one list each; a new test goes in the list that says how it checks.
#
# A compile-time test asserts with static_assert, so the build *is* the test run: a failed property
# is a compile error naming itself, at the line that states it. It gets an executable all the same,
# so that ctest reports the suite by name and a build that was not run cannot be mistaken for a
# suite that passed. It also gets the raised constant-evaluation budget (see uzu_constexpr_budget
# in the top level CMakeLists.txt).
#
# A run-time test needs what a constant expression cannot have, <cmath> above all, and checks when
# ctest runs it. A test with some of each is listed as run-time.

set(UZU_COMPILE_TIME_TESTS
  graph_derivatives_test.cpp
  graph_layout_test.cpp
  graph_descent_test.cpp
  graph_algorithm_test.cpp
  graph_contracts_test.cpp
  graph_concepts_test.cpp
  graph_enable_test.cpp
  graph_nested_test.cpp
  graph_many_edges_test.cpp
  tuple_test.cpp
  ranges_test.cpp
  keyed_layout_test.cpp
  dual_derivatives_test.cpp
  dual_functional_test.cpp
  dual_operators_test.cpp
  keywords_test.cpp
  tuner_test.cpp
  trajectory_compile_time_test.cpp)

set(UZU_RUNTIME_TESTS
  dual_test.cpp
  dual_array_test.cpp
  dual_pow_test.cpp
  dual_nested_test.cpp
  bezier_curve_test.cpp
  bounded_test.cpp
  optimization_trajectory_test.cpp)

# A thousand passes over a four-pose chain runs past the budget the others need, so this one asks
# for ten times it. The limit is a diagnostic rather than a reservation, so raising it for one
# translation unit costs nothing anywhere else -- which is why it is raised here and not for all.
set(UZU_LARGE_BUDGET_TESTS trajectory_compile_time_test.cpp)
set(UZU_LARGE_BUDGET 1000000000)

foreach(source IN LISTS UZU_COMPILE_TIME_TESTS UZU_RUNTIME_TESTS)
  get_filename_component(name ${source} NAME_WE)
  set(target uzu_${name})

  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE uzu::uzu)
  # Rooted at the repository so that a test says `#include "tests/fixtures/simple_graph.hpp"`,
  # the same spelling the README uses.
  target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR})
  uzu_warnings(${target})
  uzu_sanitize(${target})

  if(${source} IN_LIST UZU_LARGE_BUDGET_TESTS)
    uzu_constexpr_budget(${target} ${UZU_LARGE_BUDGET})
  elseif(${source} IN_LIST UZU_COMPILE_TIME_TESTS)
    uzu_constexpr_budget(${target})
  endif()

  add_test(NAME ${name} COMMAND ${target})
endforeach()
