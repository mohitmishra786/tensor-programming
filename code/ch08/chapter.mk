# Chapter 8, threads
CH08 = $(B)/ch08

$(CH08)/tests/test_threads: EXTRA = code/ch08/splits.c code/ch08/totals.c
$(CH08)/bench/splits: EXTRA = code/ch08/splits.c code/ch03/peak.c
$(CH08)/bench/totals: EXTRA = code/ch08/totals.c
$(CH08)/bench/regions: LDLIBS += -lpthread

.PHONY: ch08 test-ch08
ch08: $(addprefix $(CH08)/,bench/regions bench/totals bench/memory \
                          bench/balance bench/splits bench/small \
                          bench/where bench/buffers breaks/two_loops breaks/lost \
                          breaks/order breaks/product \
                          tests/test_threads)

# The changed line gives all threads the same buffer for A.
test-ch08: $(CH08)/tests/test_threads
	$(CH08)/tests/test_threads
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/matmul_threads.c \
	  's/self \* each/0 * self/' \
	  code/ch08/tests/test_threads.c code/ch08/splits.c \
	  code/ch08/totals.c
