#include "arena.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__);   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static void test_alignment_and_zero_init(void) {
    TensorArena arena;
    CHECK(arena_init(&arena, 4096));

    /* Allocate an odd-sized slice first to force misalignment on the next call. */
    uint8_t *tag = (uint8_t *)arena_alloc_aligned(&arena, 3, 1);
    CHECK(tag != NULL);
    tag[0] = 0xAB;

    float *vec = arena_alloc_f32(&arena, 16);
    CHECK(vec != NULL);
    CHECK(((uintptr_t)vec % ARENA_CACHE_LINE) == 0);

    for (size_t i = 0; i < 16; i++) {
        CHECK(vec[i] == 0.0f);
    }

    arena_destroy(&arena);
}

static void test_oom_and_reset(void) {
    uint8_t backing[256];
    TensorArena arena;
    arena_init_static(&arena, backing, sizeof(backing));

    void *a = arena_alloc_aligned(&arena, 128, 16);
    CHECK(a != NULL);

    /* Exceeds remaining capacity; must return NULL cleanly. */
    void *too_big = arena_alloc_aligned(&arena, 200, 16);
    CHECK(too_big == NULL);

    arena_reset(&arena);
    CHECK(arena.offset == 0);
    CHECK(arena.peak_offset >= 128);

    void *b = arena_alloc_aligned(&arena, 128, 16);
    CHECK(b != NULL);
}

static void test_invalid_inputs(void) {
    TensorArena arena;
    CHECK(!arena_init(&arena, 0));

    uint8_t backing[64];
    arena_init_static(&arena, backing, sizeof(backing));

    /* Alignment 3 is not a power of two. */
    CHECK(arena_alloc_aligned(&arena, 8, 3) == NULL);
    CHECK(arena_alloc_aligned(&arena, 0, 8) == NULL);
}

int main(void) {
    test_alignment_and_zero_init();
    test_oom_and_reset();
    test_invalid_inputs();
    printf("all arena tests passed\n");
    return 0;
}