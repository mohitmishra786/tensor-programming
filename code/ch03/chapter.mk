# Chapter 3, a timer you can trust
CH03 = $(B)/ch03

$(CH03)/bench/peak $(CH03)/tests/test_bench: EXTRA = code/ch03/peak.c

.PHONY: ch03 test-ch03
ch03: $(addprefix $(CH03)/bench/,clock three runs peak walk) \
      $(CH03)/tests/test_bench

test-ch03: $(CH03)/tests/test_bench
	$(CH03)/tests/test_bench
