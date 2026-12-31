cmake_minimum_required(VERSION 3.18)
project(vegapulse LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_COMPILER /opt/rocm/bin/hipcc)

add_compile_options(-O3 --offload-arch=gfx906 -Wall -Wextra -fno-math-errno)
set_source_files_properties(src/kernels_wave64.hip src/kernels_dflash.hip PROPERTIES LANGUAGE CXX)

add_executable(test_layer0 tests/test_layer0.cpp src/kernels_wave64.hip src/kernels_dflash.hip)
target_include_directories(test_layer0 PRIVATE src)

add_executable(test_dflash tests/test_dflash.cpp src/kernels_wave64.hip src/kernels_dflash.hip)
target_include_directories(test_dflash PRIVATE src)

add_executable(test_prefill_bitidentity tests/test_prefill_bitidentity.cpp src/kernels_wave64.hip)
target_include_directories(test_prefill_bitidentity PRIVATE src)

add_executable(vegapulse-cli src/main.cpp src/kernels_wave64.hip src/kernels_dflash.hip)
target_include_directories(vegapulse-cli PRIVATE src)

target_include_directories(vegapulse-cli PRIVATE /opt/rocm/include)
target_link_directories(vegapulse-cli PRIVATE /opt/rocm/lib)
target_link_libraries(vegapulse-cli PRIVATE rocblas)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_include_directories(test_tokenizer PRIVATE src)

# gguf2glim — native C++20 GGUF → .glim converter (no GPU, no external deps)
add_executable(gguf2glim tools/gguf2glim.cpp)
target_include_directories(gguf2glim PRIVATE src)
target_compile_options(gguf2glim PRIVATE -O3 -std=c++20 -pthread)
target_link_libraries(gguf2glim pthread)
set_target_properties(gguf2glim PROPERTIES
    CMAKE_SKIP_BUILD_RPATH TRUE
    CMAKE_SKIP_INSTALL_RPATH TRUE
)
