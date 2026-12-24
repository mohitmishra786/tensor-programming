# Chapter 7, the micro-kernel
CH07 = $(B)/ch07

$(CH07)/bench/kernels: EXTRA = code/ch03/peak.c code/ch07/auto.c \
                       code/ch07/arrays.c
$(CH07)/bench/length $(CH07)/bench/products: EXTRA = code/ch03/peak.c
$(CH07)/bench/rows: EXTRA = code/ch07/solutions/ex2_rows.c

.PHONY: ch07 test-ch07
ch07: $(addprefix $(CH07)/,bench/kernels bench/length bench/products \
                          bench/rows breaks/row_step breaks/bits \
                          tests/test_kernel)

KERNEL_FILE = code/common/kernel_$(if $(filter x86_64,$(shell uname -m)),avx2,neon).c
test-ch07: $(CH07)/tests/test_kernel
	$(CH07)/tests/test_kernel
	@# Without AVX2 the changed file would never run.
	if $(CH07)/tests/test_kernel | grep -c '^plain C' | grep -q 2; \
	then exit 0; fi; \
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) $(KERNEL_FILE) \
	  's/c += rs$$/c += 16/' code/ch07/tests/test_kernel.c && \
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) $(KERNEL_FILE) \
	  's/p++, a += /p++, a += 1 + /' code/ch07/tests/test_kernel.c
