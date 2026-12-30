#ifndef MMX_TENSOR_H
#define MMX_TENSOR_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Opaque reader. One operation at a time; cancel may run concurrently.
 * Close only after operations finish. Buffers owned by caller except stream callback.
 * Budget: 1..16 MiB; read/stream workspace bounded. Callbacks must not retain pointers.
 * Controllers own global memory accounting, scheduling and output allocation.
 * Return 0 success, negative failure; no exceptions cross ABI. */
void* mmx_reader_open(const char*, size_t);
void mmx_reader_close(void*);
void mmx_reader_cancel(void*);
int mmx_reader_read(void*, uint64_t, void*, size_t);
int mmx_reader_stream(void*, uint64_t, uint64_t, int (*)(const void*,size_t,void*), void*);
int mmx_decode(int,const void*,float*,size_t);
int mmx_matvec(void*,uint64_t,int,size_t,size_t,const float*,float*);
#ifdef __cplusplus
}
#endif
#endif
