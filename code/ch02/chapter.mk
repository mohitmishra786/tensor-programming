# Chapter 2, tests you can trust
CH02 = $(B)/ch02

.PHONY: ch02 test-ch02
ch02: $(addprefix $(CH02)/,two_answers spacing growth tolerance \
                          breaks/planted tests/test_ref)

test-ch02: $(CH02)/tests/test_ref
	$(CH02)/tests/test_ref
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/matmul_loops.c \
	  's/p < a->shape.1.; p++/p + 1 < a->shape[1]; p++/' \
	  code/ch02/tests/test_ref.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/matmul_loops.c \
	  's/\*tn_at(b, p, j);/tn_at(b, p, 0)[j];/' \
	  code/ch02/tests/test_ref.c
