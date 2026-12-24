# Chapter 12, attention
CH12 = $(B)/ch12

.PHONY: ch12 test-ch12
ch12: $(addprefix $(CH12)/,shapes distance spread breaks/mask \
                          bench/cache tests/test_layer)

# The first change lets a token see the next one. The second turns every
# group of tokens as if it started at position 0.
test-ch12: $(CH12)/tests/test_layer
	$(CH12)/tests/test_layer
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/transformer.c 's/step, pos + t + 1, size/step, pos + rows, size/' \
	  code/ch12/tests/test_layer.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/transformer.c 's/tn_at(&s->turns, pos + t, 0)/tn_at(\&s->turns, t, 0)/' \
	  code/ch12/tests/test_layer.c
