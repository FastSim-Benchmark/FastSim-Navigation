cmake_minimum_required(VERSION 3.20)
project(fastsim_se2_consumer LANGUAGES CXX)

find_package(fastsim_se2_planner CONFIG REQUIRED)
add_executable(fastsim_se2_consumer main.cpp)
target_link_libraries(fastsim_se2_consumer PRIVATE fastsim::fastsim_se2_planner)

option(FASTSIM_CONSUMER_CUDA "Also exercise the installed CUDA target" OFF)
if(FASTSIM_CONSUMER_CUDA)
  target_compile_definitions(fastsim_se2_consumer PRIVATE FASTSIM_CONSUMER_CUDA)
  target_link_libraries(fastsim_se2_consumer PRIVATE fastsim::fastsim_se2_cuda)
endif()
