#include "arena.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    const size_t steps = 200000;
    const size_t tensors_per_step = 8;
    const size_t bytes = 256 * sizeof(float); /* 1 KB per tensor */

    TensorArena arena;
    if (!arena_init(&arena, 64 * 1024)) {
        fprintf(stderr, "failed to initialize arena\n");
        return 1;
    }

    volatile uintptr_t addr_sink = 0;

    /* Benchmark 1: 64-byte aligned bump arena + O(1) reset */
    double t0 = now_sec();
    for (size_t s = 0; s < steps; s++) {
        for (size_t i = 0; i < tensors_per_step; i++) {
            float *buf = (float *)arena_alloc_aligned(&arena, bytes, ARENA_CACHE_LINE);
            buf[0] = (float)i;
            addr_sink ^= (uintptr_t)buf;
        }
        arena_reset(&arena);
    }
    double t1 = now_sec();

    /* Benchmark 2: Standard heap malloc + free per tensor */
    float *ptrs[8];
    double t2 = now_sec();
    for (size_t s = 0; s < steps; s++) {
        for (size_t i = 0; i < tensors_per_step; i++) {
            ptrs[i] = (float *)malloc(bytes);
            ptrs[i][0] = (float)i;
            addr_sink ^= (uintptr_t)ptrs[i];
        }
        for (size_t i = 0; i < tensors_per_step; i++) {
            free(ptrs[i]);
        }
    }
    double t3 = now_sec();

    (void)addr_sink;
    double arena_ms = (t1 - t0) * 1000.0;
    double malloc_ms = (t3 - t2) * 1000.0;

    printf("TensorArena (64B aligned): %.2f ms (%zu allocs)\n", arena_ms, steps * tensors_per_step);
    printf("Standard malloc/free:      %.2f ms (%zu allocs)\n", malloc_ms, steps * tensors_per_step);
    if (arena_ms > 0.0) {
        printf("Speedup:                   %.2fx\n", malloc_ms / arena_ms);
    }

    arena_destroy(&arena);
    return 0;
}