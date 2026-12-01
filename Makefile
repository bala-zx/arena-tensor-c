CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wpedantic -Iinclude

all: test bench

test: tests/test_arena.c src/arena.c include/arena.h
	$(CC) $(CFLAGS) -g tests/test_arena.c src/arena.c -o test_arena
	./test_arena

bench: src/bench.c src/arena.c include/arena.h
	$(CC) $(CFLAGS) -O3 src/bench.c src/arena.c -o bench_arena
	./bench_arena

clean:
	rm -f test_arena test_arena.exe bench_arena bench_arena.exe