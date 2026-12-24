# Appendix C, training a small network
CHC = $(B)/chC
$(CHC)/%: EXTRA = code/chC/net.c

.PHONY: chC test-chC
chC: $(addprefix $(CHC)/,check_gradient train breaks/order \
                         breaks/start tests/test_gradient)

# The first change forgets the slope of silu, and the second the mean
# over the points.
test-chC: $(CHC)/tests/test_gradient
	$(CHC)/tests/test_gradient
	sh tools/check_mutant.sh "$(CC) $(CFLAGS) -Icode/chC" $(B) \
	  code/chC/net.c \
	  's/^    MUST(tn_apply(&t->e1, TN_MUL.*//' \
	  code/chC/tests/test_gradient.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS) -Icode/chC" $(B) \
	  code/chC/net.c \
	  's/scale(&t->e2, 1.0f/scale(\&t->e2, 2.0f/' \
	  code/chC/tests/test_gradient.c
