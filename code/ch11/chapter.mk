# Chapter 11, fewer bits
CH11 = $(B)/ch11

.PHONY: ch11 test-ch11
ch11: $(addprefix $(CH11)/,numbers formats asymmetric breaks/saturate \
                          breaks/minus128 breaks/outlier bench/dots \
                          bench/matrix bench/pairs tests/test_quant \
                          tests/test_half)

# The first change uses -128 as well, and the second forgets the scale of
# x in the product.
test-ch11: $(CH11)/tests/test_quant $(CH11)/tests/test_half
	$(CH11)/tests/test_quant
	$(CH11)/tests/test_half
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) code/common/quant.c \
	  's/127.0f \/ largest/129.0f \/ largest/' \
	  code/ch11/tests/test_quant.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) code/common/quant.c \
	  's/(float)sum \* tn_f32(&qx.scale)\[i\]/(float)sum/' \
	  code/ch11/tests/test_quant.c
