// Internal Q6_K helpers shared by v0.6 kernels and tensor executors.
#ifndef MMX_Q6K_INTERNAL_V06_HPP
#define MMX_Q6K_INTERNAL_V06_HPP
#include "mmx_engine.hpp"

namespace mmx {

bool q6k_avx2_available_v06();
bool q6k_avx2_selected_v06();

// Creates a streaming batch row kernel for rows [row_offset, row_offset +
// row_count) of a matrix with cols elements and total_rows output plane rows.
// y layout is [n_positions, total_rows]; kernel writes selected rows into each
// position plane. Throws only allocation exceptions.
std::unique_ptr<RowKernel> make_q6k_batch_kernel_v06(
    uint64_t cols, uint64_t total_rows, uint64_t row_offset, uint64_t row_count,
    uint32_t n_positions, const float* x, float* y);

} // namespace mmx
#endif
