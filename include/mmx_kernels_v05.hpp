#ifndef MMX_KERNELS_V05_HPP
#define MMX_KERNELS_V05_HPP
#include "mmx_engine.hpp"
// Set MMX_FORCE_SCALAR=1 before starting workers to select original kernels.
extern "C" int mmx_kernel_avx2_available_v05();
extern "C" int mmx_kernel_avx2_selected_v05();
namespace mmx {
// Internal: caller validates dimensions, reserves kKernelWorkspaceReserve,
// and checks selected_v05() before calling. Allocation exceptions propagate.
std::unique_ptr<RowKernel> make_avx2_row_kernel_v05(
    int type, uint64_t cols, uint64_t total_rows, uint64_t offset,
    uint64_t count, uint32_t positions, const float* x, float* y);
}
#endif
