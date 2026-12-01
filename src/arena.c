#include "arena.h"

#include <stdlib.h>
#include <string.h>

static bool is_power_of_two(size_t x) {
    return x != 0 && (x & (x - 1)) == 0;
}

static uintptr_t align_forward(uintptr_t ptr, size_t align) {
    uintptr_t mask = (uintptr_t)(align - 1);
    return (ptr + mask) & ~mask;
}

bool arena_init(TensorArena *arena, size_t capacity) {
    if (!arena || capacity == 0) {
        return false;
    }

    /* Over-allocate by ARENA_CACHE_LINE so we can align base cleanly on all platforms. */
    size_t total = capacity + ARENA_CACHE_LINE;
    uint8_t *raw = (uint8_t *)malloc(total);
    if (!raw) {
        return false;
    }

    uintptr_t aligned = align_forward((uintptr_t)raw, ARENA_CACHE_LINE);
    size_t padding = (size_t)(aligned - (uintptr_t)raw);

    arena->base = (uint8_t *)aligned;
    arena->capacity = total - padding;
    arena->offset = 0;
    arena->peak_offset = 0;
    arena->alloc_count = 0;
    arena->owns_buffer = true;

    /* Store padding byte right before aligned base so arena_destroy recovers raw ptr. */
    if (padding == 0) {
        /* Shift forward one full cache line so base[-1] is always valid. */
        arena->base += ARENA_CACHE_LINE;
        arena->capacity -= ARENA_CACHE_LINE;
        padding = ARENA_CACHE_LINE;
    }
    arena->base[-1] = (uint8_t)padding;
    return true;
}

void arena_init_static(TensorArena *arena, void *buffer, size_t capacity) {
    if (!arena) {
        return;
    }
    arena->base = (uint8_t *)buffer;
    arena->capacity = buffer ? capacity : 0;
    arena->offset = 0;
    arena->peak_offset = 0;
    arena->alloc_count = 0;
    arena->owns_buffer = false;
}

void *arena_alloc_aligned(TensorArena *arena, size_t size, size_t alignment) {
    if (!arena || !arena->base || size == 0 || !is_power_of_two(alignment)) {
        return NULL;
    }

    uintptr_t current = (uintptr_t)(arena->base + arena->offset);
    uintptr_t aligned = align_forward(current, alignment);
    size_t padding = (size_t)(aligned - current);

    if (padding > arena->capacity - arena->offset) {
        return NULL;
    }
    if (size > arena->capacity - arena->offset - padding) {
        return NULL;
    }

    arena->offset += padding + size;
    if (arena->offset > arena->peak_offset) {
        arena->peak_offset = arena->offset;
    }
    arena->alloc_count += 1;

    return (void *)aligned;
}

float *arena_alloc_f32(TensorArena *arena, size_t count) {
    if (count > SIZE_MAX / sizeof(float)) {
        return NULL;
    }
    float *ptr = (float *)arena_alloc_aligned(arena, count * sizeof(float), ARENA_CACHE_LINE);
    if (ptr) {
        memset(ptr, 0, count * sizeof(float));
    }
    return ptr;
}

void arena_reset(TensorArena *arena) {
    if (!arena) {
        return;
    }
    arena->offset = 0;
    arena->alloc_count = 0;
}

void arena_destroy(TensorArena *arena) {
    if (!arena) {
        return;
    }
    if (arena->owns_buffer && arena->base) {
        uint8_t padding = arena->base[-1];
        free(arena->base - padding);
    }
    arena->base = NULL;
    arena->capacity = 0;
    arena->offset = 0;
    arena->peak_offset = 0;
    arena->alloc_count = 0;
    arena->owns_buffer = false;
}