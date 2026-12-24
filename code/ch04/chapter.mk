# Chapter 4, loop order
CH04 = $(B)/ch04

$(addprefix $(CH04)/,bench/swap bench/orders bench/sizes bench/misses \
                     tests/test_orders): EXTRA = code/ch04/orders.c
$(B)/cachegrind/ch04/bench/misses: EXTRA = code/ch04/orders.c

.PHONY: ch04 test-ch04
ch04: $(addprefix $(CH04)/,bench/swap bench/orders bench/sizes bench/copy \
                          bench/fixed bench/misses bench/column breaks/in_place \
                          breaks/no_swap tests/test_orders)

test-ch04: $(CH04)/tests/test_orders
	$(CH04)/tests/test_orders
	sh tools/check_mutant.sh "$(CC) $(CFLAGS) -Icode/ch04" $(B) \
	  code/ch04/orders.c 's/b\[p \* bs + j\]/b[j * bs + p]/' \
	  code/ch04/tests/test_orders.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS) -Icode/ch04" $(B) \
	  code/ch04/orders.c 's/ORDER(kji, FOR(p, k)/ORDER(kji, FOR(p, n)/' \
	  code/ch04/tests/test_orders.c
