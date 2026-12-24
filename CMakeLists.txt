cmake_minimum_required(VERSION 3.18)
project(glimmer_gfx906 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_COMPILER /opt/rocm/bin/hipcc)

add_compile_options(-O3 --offload-arch=gfx906 -Wall -Wextra)
set_source_files_properties(src/kernels_wave64.hip src/kernels_dflash.hip PROPERTIES LANGUAGE CXX)

add_executable(test_layer0 tests/test_layer0.cpp src/kernels_wave64.hip src/kernels_dflash.hip)
target_include_directories(test_layer0 PRIVATE src)

add_executable(test_dflash tests/test_dflash.cpp src/kernels_wave64.hip src/kernels_dflash.hip)
target_include_directories(test_dflash PRIVATE src)

add_executable(glimmer-cli src/main.cpp src/kernels_wave64.hip src/kernels_dflash.hip)
target_include_directories(glimmer-cli PRIVATE src)
