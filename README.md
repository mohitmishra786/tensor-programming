# Tensor Programming in C: the code

The programs of the book *Tensor Programming in C: From a struct to a
language model on the CPU*. They build a small tensor library in C, step by
step, until it runs a language model on an ordinary processor.

This repository has the code only. The text of the book is not in it.

## Run the model

On Linux or macOS, with GNU Make, curl, and GCC or Clang:

```sh
git clone https://github.com/mohitmishra786/tensor-programming.git
cd tensor-programming
make story
```

This downloads a model of 61 MB, builds the library and writes a story.
[`code/README.md`](code/README.md) has the commands for the chapters, the
tests, the exercises and the measurements.

## What is where

| Directory | Content |
|---|---|
| `code/common/` | the library |
| `code/ch01/` to `code/ch13/` | the programs, tests and exercises of each chapter |
| `code/chA/` to `code/chC/` | the same for the appendices: wider vectors, small machines, training a small network |
| `results/` | what the programs print, and the measurements with their machines |
| `tools/` | scripts that the build and the measurements use |

## Mistakes

Please open an issue for a mistake in the code or in the book. Before a
pull request, run `make test`.

## Licence

MIT, for everything in this repository. See [LICENSE](LICENSE).
