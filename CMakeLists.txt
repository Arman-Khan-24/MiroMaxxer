cmake_minimum_required(VERSION 3.20)
project(micromaxxer_streambench VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(mmx-streambench src/main.cpp)
target_compile_options(mmx-streambench PRIVATE -O3 -Wall -Wextra -Wpedantic -pthread)
target_link_libraries(mmx-streambench PRIVATE pthread)

# Broadwell (i5-5200U) supports AVX2, but this first prototype is intentionally
# portable scalar C++ so the scheduler can be validated independently.

add_library(mmx-tensor SHARED src/tensor.cpp)
target_compile_options(mmx-tensor PRIVATE -Wall -Wextra -Wpedantic)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
configure_file(python/mmx_gguf.py ${CMAKE_BINARY_DIR}/mmx-gguf-inspect COPYONLY)
file(CHMOD ${CMAKE_BINARY_DIR}/mmx-gguf-inspect PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
enable_testing()
add_test(NAME v02-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_v02.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so)
