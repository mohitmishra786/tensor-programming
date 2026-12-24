# Chapter 1, a tensor is a pointer and some integers
CH01 = $(B)/ch01

.PHONY: ch01 test-ch01
ch01: $(addprefix $(CH01)/,first_try views padding reshape breaks/overflow \
                          breaks/dangling tests/test_tensor)

test-ch01: $(CH01)/tests/test_tensor
	$(CH01)/tests/test_tensor
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/tensor.c 's/a > SIZE_MAX . b/0/' \
	  code/ch01/tests/test_tensor.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/view.c 's/step\[n - 1\] == whole/1/' \
	  code/ch01/tests/test_tensor.c
