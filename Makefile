# Build and test the programs of the book.
#
#   make ch05                   build the programs of chapter 5
#   make test-ch05              build and run its tests
#   make exercise CH=05 N=2     test your attempt at exercise 2
#   make solution CH=05 N=2     run the same test on the solution
#   make bench-ch05             measure on this machine (minutes)
#   make matrix                 all tests, both compilers, all modes
#   make matrix CHAPTERS=05     the same for one chapter
#   make clean

CC      = cc
OPT     = -O3
SAN     =
DEFS    =
B       = build
WARN    = -Wall -Wextra -Werror
# OpenMP, if the compiler has it. The script prints "COMPILE | LINK".
OPENMP   := $(shell sh tools/openmp.sh "$(CC)")
OMP_FLAGS := $(shell echo "$(OPENMP)" | sed 's/|.*//')
OMP_LIBS  := $(shell echo "$(OPENMP)" | sed 's/.*|//')
CFLAGS  = -std=c17 $(OPT) $(SAN) -ffp-contract=off $(WARN) \
          -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE \
          -D_DARWIN_C_SOURCE $(DEFS) $(OMP_FLAGS) \
          -Icode/common
LDLIBS  = $(OMP_LIBS) -lm
export OMP_LIBS
ifeq ($(strip $(OMP_FLAGS)),)
WARN   += -Wno-unknown-pragmas
endif

COMMON  = $(wildcard code/common/*.c)
HEADERS = $(wildcard code/common/*.h code/ch*/*.h code/ch*/*/*.h)
LIB     = $(B)/libtensor.a
OBJECTS = $(COMMON:code/common/%.c=$(B)/common/%.o)

CHAPTERS = $(patsubst code/ch%/chapter.mk,%,$(wildcard code/ch*/chapter.mk))

.PHONY: all test clean exercise solution matrix exercises-check FORCE
.SECONDARY:
all: $(CHAPTERS:%=ch%)
test: $(CHAPTERS:%=test-ch%)

# This file changes when the compiler or the flags change, and then make
# builds everything again.
$(B)/config: FORCE
	@mkdir -p $(@D)
	@echo '$(CC) $(CFLAGS)' | cmp -s - $@ || echo '$(CC) $(CFLAGS)' > $@
FORCE:

$(B)/common/%.o: code/common/%.c $(HEADERS) $(B)/config
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJECTS)
	@rm -f $@
	ar rcs $@ $^

# Any code/chNN/dir/name.c becomes build/chNN/dir/name. A chapter can
# set EXTRA to more source files for some of its programs.
SHARED = $(wildcard code/ch*/*.c code/ch*/solutions/*.c)
$(B)/%: code/%.c $(LIB) $(HEADERS) $(SHARED) $(B)/config
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $< $(EXTRA) $(LIB) $(LDLIBS) -o $@

include $(wildcard code/ch*/chapter.mk)

# Write the program output that the text shows.
outputs-ch%: ch%
	+sh code/ch$*/outputs.sh "$(B)" "$(CC)" \
	  "$(or $(OUT),results/ch$*/output)"

# Measure on this machine and write results/chNN/<cpu>.
bench-ch%: ch%
	+sh code/ch$*/bench/run.sh "$(B)" "$(CC)" \
	  "$(OPT) -std=c17 -ffp-contract=off"

# --- exercises ---------------------------------------------------------
# tests/exN.c calls the functions that the starter or the solution defines.
# A chapter can set EX_EXTRA_NN and EX_LIBS_NN for all its exercises.
EX_TEST = code/ch$(CH)/tests/ex$(N).c
exercise: DIR = exercises
solution: DIR = solutions
exercise solution: $(LIB)
	@test -n "$(CH)" && test -n "$(N)" || \
	  { echo "usage: make exercise CH=05 N=2"; exit 2; }
	@mkdir -p $(B)/ch$(CH)/$(DIR)
	$(CC) $(CFLAGS) $(EX_TEST) code/ch$(CH)/$(DIR)/ex$(N)_*.c \
	  $(EX_EXTRA_$(CH)) $(LIB) $(EX_LIBS_$(CH)) $(LDLIBS) \
	  -o $(B)/ch$(CH)/$(DIR)/ex$(N)
	$(B)/ch$(CH)/$(DIR)/ex$(N)

# Every solution must pass its test, and every starter must fail it.
exercises-check: $(LIB)
	+sh tools/check_exercises.sh "$(MAKE)" "$(B)" $(CHAPTERS)

# --- the build matrix --------------------------------------------------
MATRIX_CC   = gcc clang
MATRIX_JOBS = $(foreach c,$(MATRIX_CC),$(c)/O0 $(c)/O3 $(c)/san)
MODE_O0  = OPT=-O0
MODE_O3  = OPT=-O3
MODE_san = OPT="-O1 -g" \
           SAN="-fsanitize=address,undefined -fno-sanitize-recover=all"

.PHONY: check
check: test exercises-check
matrix: $(MATRIX_JOBS:%=matrix/%)
matrix/%:
	+$(MAKE) --no-print-directory B=build/$* CC=$(patsubst %/,%,$(dir $*)) \
	  $(MODE_$(notdir $*)) CHAPTERS="$(CHAPTERS)" check

clean:
	rm -rf build
