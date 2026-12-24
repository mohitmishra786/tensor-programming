# Appendix A, wider vectors
CHA = $(B)/chA
CHA_FILES = code/chA/wide.c code/chA/avx512.c code/chA/sve.c \
            code/chA/amx.c
$(CHA)/%: EXTRA = $(CHA_FILES)
$(CHA)/bench/wide: EXTRA = $(CHA_FILES) code/ch03/peak.c

.PHONY: chA test-chA
chA: $(addprefix $(CHA)/,known bench/wide bench/tails tests/test_wide)

test-chA: $(CHA)/tests/test_wide $(CHA)/known
	$(CHA)/tests/test_wide
# The sanitizers do not work together with the emulators.
ifeq ($(SAN),)
	sh code/chA/emulated.sh $(CHA)/known
	sh code/chA/emulated.sh $(CHA)/tests/test_wide
endif
