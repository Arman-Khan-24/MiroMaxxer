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

add_library(mmx-tensor SHARED
    src/tensor.cpp
    src/budget.cpp
    src/kernels.cpp
    src/kernels_avx2.cpp
    src/stream.cpp
    src/matvec.cpp
    src/block.cpp
    src/recurrent_v05.cpp
    src/attention_v05.cpp
    src/pipeline_v05.cpp
    src/c_api_v03.cpp
    src/c_api_v04.cpp
    src/kernels_q6k_v06.cpp
    src/q6k_tensor_v06.cpp
    src/layer_recurrent_v06.cpp
    src/layer_attention_v06.cpp
    src/model_v06.cpp
    src/session_v06.cpp
    src/kv_cache.cpp
    src/kv_codec_runtime.cpp
    src/kv_codec_train.cpp
    src/kv_cold_store.cpp
    src/kv_cold_attention.cpp
    src/kv_hot_cold.cpp
    src/uaim_resource.cpp
    src/uaim_resource_v10.cpp
    src/layer_attention_v08.cpp
    src/tokenizer_v07.cpp
    src/generate_v07.cpp
)
target_include_directories(mmx-tensor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mmx-tensor PRIVATE -Wall -Wextra -Wpedantic)
find_package(Threads REQUIRED)
target_link_libraries(mmx-tensor PRIVATE Threads::Threads)
# Independent test-only double-precision oracles; no engine code or ggml.
add_library(mmx-oracle-v04 SHARED tests/oracle_v04.cpp)
target_compile_options(mmx-oracle-v04 PRIVATE -O2 -Wall -Wextra -Wpedantic)
add_library(mmx-oracle-recurrent-v05 SHARED tests/oracle_v04.cpp tests/oracle_recurrent_v05.cpp)
target_compile_options(mmx-oracle-recurrent-v05 PRIVATE -O2 -Wall -Wextra -Wpedantic)
add_library(mmx-oracle-attention-v05 SHARED tests/oracle_attention_v05.cpp)
target_compile_options(mmx-oracle-attention-v05 PRIVATE -O2 -Wall -Wextra -Wpedantic)
add_library(mmx-oracle-q6k-v06 SHARED tests/oracle_q6k_v06.cpp)
target_compile_options(mmx-oracle-q6k-v06 PRIVATE -O2 -Wall -Wextra -Wpedantic)
add_library(mmx-oracle-v06 SHARED tests/oracle_v06.cpp)
target_compile_options(mmx-oracle-v06 PRIVATE -O2 -Wall -Wextra -Wpedantic)
add_library(mmx-q6k-bench-v06 SHARED tests/bench_q6k_v06.cpp)
target_link_libraries(mmx-q6k-bench-v06 PRIVATE mmx-tensor)
target_compile_options(mmx-q6k-bench-v06 PRIVATE -O2 -Wall -Wextra -Wpedantic)
add_library(mmx-int8-dump-v09 SHARED tests/helper_int8_v09.cpp)
target_include_directories(mmx-int8-dump-v09 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(mmx-int8-dump-v09 PRIVATE -O2 -Wall -Wextra -Wpedantic)
add_library(mmx-test-v09 SHARED tests/helper_v09.cpp)
target_include_directories(mmx-test-v09 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mmx-test-v09 PRIVATE mmx-tensor)
target_compile_options(mmx-test-v09 PRIVATE -O2 -Wall -Wextra -Wpedantic)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
configure_file(python/mmx_gguf.py ${CMAKE_BINARY_DIR}/mmx-gguf-inspect COPYONLY)
file(CHMOD ${CMAKE_BINARY_DIR}/mmx-gguf-inspect PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
enable_testing()
add_test(NAME v02-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_v02.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so)
add_test(NAME v03-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_v03.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so)
add_test(NAME v04-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_v04.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v04.so)
add_test(NAME v05-kernels-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_kernels_v05.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so)
add_test(NAME v05-recurrent-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_recurrent_v05.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so)
add_test(NAME v05-attention-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_attention_v05.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so)
add_test(NAME v05-pipeline-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_pipeline_v05.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so)
add_test(NAME v06-q6k-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_q6k_v06.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-q6k-v06.so)
add_test(NAME v06-model-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_model_v06.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
add_test(NAME v06-recurrent-full-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_recurrent_full_v06.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
add_test(NAME v06-attention-full-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_attention_full_v06.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
add_test(NAME v06-session-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_session_v06.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
add_test(NAME v07-tokenizer-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_tokenizer_v07.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so)
add_test(NAME v07-generate-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_generate_v07.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so)
add_test(NAME v07-fullgraph-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_fullgraph_v07.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
add_test(NAME v08-kv-backend-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_kv_cache_v08.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so)
add_test(NAME v08-session-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_session_v08.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
add_test(NAME v08-shared-codec-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_shared_codec_v08.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
add_test(NAME v09-cold-store-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_cold_store_v09.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-int8-dump-v09.so)
add_test(NAME v09-cold-attention-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_cold_attention_v09.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-int8-dump-v09.so)
add_test(NAME v09-hot-cold-session-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_hot_cold_v09.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so ${CMAKE_BINARY_DIR}/libmmx-test-v09.so)
add_test(NAME v10-uaim-resource-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_resource_v09.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so ${CMAKE_BINARY_DIR}/libmmx-test-v09.so)
add_test(NAME v10-uaim-stage2-correctness COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_resource_v10.py ${CMAKE_BINARY_DIR}/libmmx-tensor.so ${CMAKE_BINARY_DIR}/libmmx-oracle-recurrent-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-attention-v05.so ${CMAKE_BINARY_DIR}/libmmx-oracle-v06.so)
