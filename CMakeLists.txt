cmake_minimum_required(VERSION 3.24)
project(uzu-next LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(UZU_BUILD_TESTS "Build uzu-next tests" ON)
option(UZU_BUILD_EXAMPLES "Build uzu-next examples" ON)
option(UZU_BUILD_BENCHMARKS "Build uzu-next benchmarks" OFF)

# ---------------------------------------------------------------------------
# uzu (header-only, no dependencies)
# ---------------------------------------------------------------------------
add_library(uzu INTERFACE)
target_compile_features(uzu INTERFACE cxx_std_20)
target_include_directories(uzu INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_library(uzu::uzu ALIAS uzu)

# ---------------------------------------------------------------------------
# The constant-evaluation budget, for fits (and tunings) run by the compiler.
# Not put on uzu::uzu: a consumer that only fits at run time does not need it.
# ---------------------------------------------------------------------------
function(uzu_constexpr_budget target)
  set(budget 100000000)
  if(ARGC GREATER 1)
    set(budget ${ARGV1})
  endif()

  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${target} PRIVATE -fconstexpr-steps=${budget})
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target} PRIVATE -fconstexpr-ops-limit=${budget})
  elseif(MSVC)
    target_compile_options(${target} PRIVATE /constexpr:steps${budget})
  endif()
endfunction()

function(uzu_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

if(UZU_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(UZU_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(UZU_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
