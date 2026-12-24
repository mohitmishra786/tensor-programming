# Appendix B, small machines
CHB = $(B)/chB
$(CHB)/%: EXTRA = code/chB/small.c code/chB/trained.c code/chC/net.c

.PHONY: chB chB-board test-chB test-chB-board
chB: $(addprefix $(CHB)/,bias compare export breaks/wrap \
                         tests/test_fixed) chB-board

# The first change forgets a bias, and the second the line between
# two values of the table.
test-chB: $(CHB)/tests/test_fixed test-chB-board
	$(CHB)/tests/test_fixed
	sh tools/check_mutant.sh "$(CC) $(CFLAGS) -Icode/chB" $(B) \
	  code/chB/small.c 's/n->b2\[c\] + //' \
	  code/chB/tests/test_fixed.c code/chB/trained.c code/chC/net.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS) -Icode/chB" $(B) \
	  code/chB/small.c 's/table\[cell + 1\]/table[cell]/' \
	  code/chB/tests/test_fixed.c code/chB/trained.c code/chC/net.c

# The programs for the board need the cross compiler and QEMU. CI has
# both on Linux.
ifeq ($(shell command -v arm-none-eabi-gcc),)
chB-board test-chB-board:
	@echo "no arm-none-eabi-gcc: the programs for the board are not built"
else
chB-board: $(addprefix $(CHB)/board/,main.elf float_main.elf big.txt)
test-chB-board: chB-board
	sh code/chB/board/run.sh $(CHB)/board/main.elf
	sh code/chB/board/run.sh $(CHB)/board/float_main.elf
endif

M_CC    = arm-none-eabi-gcc
# ANCHOR: flags
M_FLAGS = -mcpu=cortex-m3 -mthumb -std=c17 -Os -ffreestanding \
          -fno-tree-loop-distribute-patterns -ffunction-sections \
          -Wall -Wextra -Werror
M_LINK  = -nostartfiles -T code/chB/board/board.ld -Wl,--gc-sections
# ANCHOR_END: flags
M_FILES = $(wildcard code/chB/*.h code/chB/board/*) code/chB/small.c

$(CHB)/board/weights.h: $(CHB)/export
	@mkdir -p $(@D)
	$< > $@.new
	mv $@.new $@

$(CHB)/board/%.elf: code/chB/board/%.c $(CHB)/board/weights.h $(M_FILES)
	$(M_CC) $(M_FLAGS) -I$(CHB)/board $(M_LINK) $< \
	  code/chB/board/start.c code/chB/small.c -lm -o $@

# The message of the linker for a program that is too large
$(CHB)/board/big.txt: code/chB/board/big_main.c $(M_FILES)
	@mkdir -p $(@D)
	! LC_ALL=C $(M_CC) $(M_FLAGS) $(M_LINK) $< \
	  code/chB/board/start.c -o $(@:.txt=.elf) 2> $@.new
	grep -q "region .RAM. overflowed" $@.new
	mv $@.new $@
