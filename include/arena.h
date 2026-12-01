#ifndef ARENA_TENSOR_H
#define ARENA_TENSOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ARENA_CACHE_LINE 64

typedef struct {
    uint8_t *base;
    size_t capacity;
    size_t offset;
    size_t peak_offset;
    size_t alloc_count;
    bool owns_buffer;
} TensorArena;

/* Initializes an arena backed by a heap-allocated, 64-byte aligned buffer. */
bool arena_init(TensorArena *arena, size_t capacity);

/* Initializes an arena over a caller-provided static or stack buffer. */
void arena_init_static(TensorArena *arena, void *buffer, size_t capacity);

/* Allocates `size` bytes aligned to `alignment` (must be a power of two). */
void *arena_alloc_aligned(TensorArena *arena, size_t size, size_t alignment);

/* Convenience helper: allocates `count * sizeof(float)` aligned to 64 bytes. */
float *arena_alloc_f32(TensorArena *arena, size_t count);

/* Resets offset to zero in O(1) without releasing the backing buffer. */
void arena_reset(TensorArena *arena);

/* Releases backing memory if owned by the arena. */
void arena_destroy(TensorArena *arena);

#endif