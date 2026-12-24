# Chapter 6, SIMD, one instruction at a time
CH06 = $(B)/ch06

$(CH06)/bench/accumulators: EXTRA = code/ch03/peak.c
$(CH06)/bench/versions: CFLAGS += -fopenmp-simd
$(CH06)/breaks/fast_math: CFLAGS += -ffast-math

.PHONY: ch06 test-ch06
ch06: $(addprefix $(CH06)/,bench/accumulators bench/versions bench/sizes \
                          bench/align bench/tail fused breaks/aligned \
                          breaks/over_read breaks/fast_math tests/test_vec)

VEC_FILE = code/common/vec_$(if $(filter x86_64,$(shell uname -m)),avx2,neon).c
test-ch06: $(CH06)/tests/test_vec
	$(CH06)/tests/test_vec
	@# Without AVX2 the changed file would never run.
	if $(CH06)/tests/test_vec | grep -q 'and plain C'; then exit 0; fi; \
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) $(VEC_FILE) \
	  's/for (; i < n; i++)/for (; i + 1 < n; i++)/' \
	  code/ch06/tests/test_vec.c && \
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) $(VEC_FILE) \
	  's/i + LANES <= n/i < n/' code/ch06/tests/test_vec.c
