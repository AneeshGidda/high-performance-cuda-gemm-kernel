cmake_minimum_required(VERSION 3.18)
project(matrix_multiplication_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)

# All executables go to the build directory root for easy scripting
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# CUDA .cu executables (one per kernel stage)
add_executable(naive_matmul src/naive_matmul.cu)
add_executable(coalesced_matmul src/coalesced_matmul.cu)
add_executable(tiled_matmul src/tiled_matmul.cu)
add_executable(shared_memory_matmul src/shared_memory_matmul.cu)
add_executable(register_blocking_matmul src/register_blocking_matmul.cu)

add_executable(cublas_matmul src/cublas_matmul.cu)
target_link_libraries(cublas_matmul PRIVATE cublas)

# CPU reference
add_executable(cpu_matmul src/cpu_matmul.cpp)
