# Chapter 13, a model that writes
CH13 = $(B)/ch13
# compare.c includes run.c of llama2.c. Files in a system directory give
# no warnings.
$(CH13)/compare: EXTRA = -isystem models

.PHONY: ch13 test-ch13 model story
model:
	sh tools/fetch-model.sh

ch13: model $(addprefix $(CH13)/,write tokens compare breaks/swapped \
                                 bench/speed tests/test_model tests/test_tokenizer)
$(CH13)/compare: | model

# The first change forgets the old numbers that the file still has. The
# second joins the pair with the smallest score.
test-ch13: model $(CH13)/tests/test_model $(CH13)/tests/test_tokenizer \
           $(CH13)/compare
	$(CH13)/tests/test_model
	$(CH13)/tests/test_tokenizer
	$(CH13)/compare 20
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) code/common/model.c \
	  's/^    take(&next, c->context, size);.*//' \
	  code/ch13/tests/test_model.c
	sh tools/check_mutant.sh "$(CC) $(CFLAGS)" $(B) \
	  code/common/tokenizer.c \
	  's/score\[found\] > t->score/score[found] < t->score/' \
	  code/ch13/tests/test_tokenizer.c

# make story PROMPT="The old dog" TOKENS=100
PROMPT = Once upon a time
TOKENS = 200
# through the environment, so that a prompt may contain quotes
export PROMPT
story: model $(CH13)/write
	@$(CH13)/write "$$PROMPT" $(TOKENS)
