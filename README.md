# arena-tensor-c

cache-line-aligned bump allocator in C11 for short-lived tensor and scratch buffers.

edge inference loops allocate and discard dozens of temporary activation buffers per forward pass. calling `malloc` and `free` on every step adds allocator lock overhead and fragments heap memory. `arena-tensor-c` reserves one contiguous block up front, aligns every tensor pointer to a 64-byte cache line for SIMD loads, and reclaims the entire scratch space in a single pointer reset.

## build and Test

works with `gcc`, `clang`, or `zig cc`:

```sh
# compile and run unit tests
cc -std=c11 -O2 -Wall -Wextra -Wpedantic -Iinclude tests/test_arena.c src/arena.c -o test_arena
./test_arena

# compile and run the malloc vs arena benchmark
cc -std=c11 -O3 -Wall -Wextra -Wpedantic -Iinclude src/bench.c src/arena.c -o bench_arena
./bench_arena