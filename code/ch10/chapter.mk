# Chapter 10, the other operations
CH10 = $(B)/ch10

.PHONY: ch10 test-ch10
ch10: $(addprefix $(CH10)/,shapes bench/exp_error bench/speed bench/fuse \
                          breaks/softmax breaks/variance breaks/repeated \
                          breaks/square \
                          tests/test_ops tests/test_nn)

# The first change reads a column of size 1 as if it had its full length.
# The second gives silu the wrong sign.
test-ch10: $(CH10)/tests/test_ops $(CH10)/tests/test_nn
	$(CH10)/tests/test_ops
	$(CH10)/tests/test_nn
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) code/common/ops.c \
	  's/from >= 0 \&\& size > 1/from >= 0/' code/ch10/tests/test_ops.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS) -Icode/common" $(B) \
	  code/common/nn.c 's/t\[i\] = -x\[i\]/t[i] = x[i]/' \
	  code/ch10/tests/test_nn.c
