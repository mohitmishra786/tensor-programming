# Chapter 5, blocking and packing
CH05 = $(B)/ch05

$(CH05)/bench/% $(CH05)/tests/%: EXTRA = code/ch05/unpacked.c

.PHONY: ch05 test-ch05
ch05: $(CH05)/show_pack $(CH05)/breaks/lost_block \
      $(CH05)/breaks/edge_write \
      $(addprefix $(CH05)/bench/,sweep_n sweep_kc sweep_b sweep_shape \
                                 kernel_l1 misses)

test-ch05: $(CH05)/tests/test_matmul
	$(CH05)/tests/test_matmul
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/matmul_packed.c 's/if (h == mr.*/if (1)/' \
	  code/ch05/tests/test_matmul.c code/ch05/unpacked.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/matmul_packed.c '/ptrdiff_t)x\] += sum/s/+=/=/' \
	  code/ch05/tests/test_matmul.c code/ch05/unpacked.c
