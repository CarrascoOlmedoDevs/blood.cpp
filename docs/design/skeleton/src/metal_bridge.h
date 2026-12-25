#pragma once
#include <stddef.h>
#include <stdint.h>
// Every int32_t function returns 0 on success, negative on failure; text via bc_last_error.
// Handles are retained Objective-C pointers stored in uint64_t. Free with bc_release.
uint64_t bc_last_error(uint8_t *buf, size_t len);
int32_t  bc_device_open(uint64_t *out_dev, uint64_t *out_queue);
uint64_t bc_device_info(uint64_t dev, uint32_t what); // 0 max buffer, 1 recommended working set, 2 allocated, 3 Apple9, 5 page size
int32_t  bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len);
int32_t  bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf);
int32_t  bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len);
int32_t  bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len);
int32_t  bc_library_new(uint64_t dev, uint64_t *out_lib);
int32_t  bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                         const uint32_t *consts, size_t n_consts, uint64_t *out_pipe);
uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what); // 0 max threads per group, 1 simd width, 2 static threadgroup bytes
int32_t  bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set);
int32_t  bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc); // concurrent compute encoder
int32_t  bc_enc_pipeline(uint64_t enc, uint64_t pipe);
int32_t  bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off);
int32_t  bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n);
int32_t  bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes);
int32_t  bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz);
int32_t  bc_enc_barrier(uint64_t enc);
int32_t  bc_cb_commit(uint64_t cb, uint64_t enc);
int32_t  bc_cb_wait(uint64_t cb, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns);
void     bc_release(uint64_t handle);
