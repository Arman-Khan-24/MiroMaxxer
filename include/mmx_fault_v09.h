/* MicroMaxxer v0.9 Stage 2A deterministic test-only fault injection.
 *
 * These hooks exist so tests can exercise real failure returns (codec encoder
 * errors, short I/O, EINTR, I/O errors, mid-write cancellation) without
 * timing dependence. They are not part of the production attention path and
 * must not be enabled by default. */
#ifndef MMX_FAULT_V09_H
#define MMX_FAULT_V09_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Shared codec encoder fault: fail the (countdown + 1)-th encode_token call
 * with MMX_E_IO, distinct from MMX_E_CANCELLED. countdown < 0 disables the
 * hook; a fired hook disables itself (one-shot). */
int mmx_kv_codec_inject_encode_error(int32_t countdown);

/* Cold-store synchronous I/O fault hook. */
#define MMX_IO_FAULT_OP_PREAD 1u
#define MMX_IO_FAULT_OP_PWRITE 2u
#define MMX_IO_FAULT_OP_FTRUNCATE 3u /* test-only reset/savepoint abort failure */

#define MMX_IO_FAULT_MODE_ERROR 1u            /* -1 / err_no */
#define MMX_IO_FAULT_MODE_SHORT 2u            /* real partial transfer */
#define MMX_IO_FAULT_MODE_EINTR 3u            /* -1 / EINTR */
#define MMX_IO_FAULT_MODE_SHORT_THEN_ERROR 4u /* partial, then -1 / err_no */
#define MMX_IO_FAULT_MODE_SHORT_SET_CANCEL 5u /* partial + *cancel_flag = 1 */

typedef struct {
    uint32_t op;         /* MMX_IO_FAULT_OP_* */
    uint32_t mode;       /* MMX_IO_FAULT_MODE_* */
    int32_t err_no;      /* positive errno for ERROR modes; 0 => EIO */
    uint32_t skip;       /* matching syscalls allowed before arming */
    uint32_t repeat;     /* affected calls; 0 => until cleared/replaced */
    uint32_t short_bytes;/* bytes per short transfer; 0 => max(1, len/3) */
    int32_t* cancel_flag;/* optional, used by SHORT_SET_CANCEL */
} mmx_io_fault;

/* Install or clear (cfg == NULL) the process-wide I/O fault hook. */
int mmx_cold_store_fault_set(const mmx_io_fault* cfg);

/* Independent test-only reset/ftruncate failure countdown for exercising
 * reset/rollback cleanup failure paths alongside pread/pwrite faults.
 * countdown < 0 disables; countdown == 0 fires on the next ftruncate call
 * (returns EIO once and disables); countdown > 0 allows that many ftruncate
 * calls before firing. Independent of mmx_cold_store_fault_set. */
int mmx_cold_store_reset_fault_set(int32_t countdown);

#ifdef __cplusplus
}
#endif
#endif
