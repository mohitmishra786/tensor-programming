# Chapter 9, comparing with OpenBLAS
CH09 = $(B)/ch09
BLAS_LIBS := $(shell sh tools/blas.sh "$(CC)")

# Every program of this chapter calls the BLAS library.
$(CH09)/%: EXTRA = code/ch09/blas.c
$(CH09)/%: LDLIBS += $(BLAS_LIBS)
$(CH09)/bench/compare: EXTRA = code/ch09/blas.c code/ch03/peak.c
EX_EXTRA_09 = code/ch09/blas.c
EX_LIBS_09  = $(BLAS_LIBS)

.PHONY: ch09 test-ch09 blas-found
blas-found:
	@test -n "$(BLAS_LIBS)" || \
	  { echo "chapter 9 needs OpenBLAS: install libopenblas-dev"; exit 1; }

ch09: blas-found $(addprefix $(CH09)/,bench/agree bench/compare bench/nested \
                               breaks/leading breaks/order tests/test_blas)

# The changed line passes the length of a row as the distance of rows.
test-ch09: blas-found $(CH09)/tests/test_blas
	$(CH09)/tests/test_blas
	OMP_LIBS="$(BLAS_LIBS) $(OMP_LIBS)" sh tools/check_mutant.sh \
	  "$(CC) $(CFLAGS) -Icode/ch09" $(B) code/ch09/blas.c \
	  's/: t->stride\[0\]/: (ptrdiff_t)row/' \
	  code/ch09/tests/test_blas.c
