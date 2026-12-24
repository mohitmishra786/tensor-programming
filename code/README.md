# The code of the book

You need Linux or macOS, GNU Make, and GCC or Clang. Only `make matrix`
needs both compilers. With one, name it: `make matrix MATRIX_CC=gcc`. Some
chapters need more:

| For | Ubuntu 24.04 | macOS 15 |
|---|---|---|
| chapters 3 to 5 and 10, counting cache misses | `valgrind` | Linux only |
| chapter 8, OpenMP with Clang | `libomp-dev` | `brew install libomp` |
| chapter 9, a BLAS library | `libopenblas-dev` | nothing |
| chapter 13, the model | `curl` | nothing |
| appendix A, emulators | `sh tools/fetch-emulators.sh` | Linux only |
| appendix B, the board | `gcc-arm-none-eabi`, `libnewlib-arm-none-eabi`, `qemu-system-arm` | Linux only |

On Ubuntu, install a package with `sudo apt install`. Without a tool, `make`
leaves out what needs it, or says what is missing.

Run every command in the root of the repository.

| Command | What it does |
|---|---|
| `make ch05` | builds the programs of chapter 5 into `build/ch05` |
| `make test-ch05` | builds and runs its tests |
| `make exercise CH=05 N=2` | runs the test of exercise 2 on your version |
| `make solution CH=05 N=2` | runs the same test on the solution |
| `make bench-ch05` | measures, and writes `results/ch05/<your CPU>` |
| `make story PROMPT="The old dog"` | downloads the model once and continues the text |
| `make matrix` | runs all tests with GCC and Clang, at `-O0`, at `-O3` and under the sanitizers |

For an appendix, use its letter: `make chC`, `make test-chC`,
`make exercise CH=C N=1`.

Set the compiler with `CC=clang`, and the optimisation level with
`OPT=-O2`.

- `common/` is the library, `libtensor`. All chapters use the same copy.
- `chNN/` holds the programs that chapter NN shows.
- `chNN/exercises/` holds the starting points. Each compiles and fails its
  test. Edit it until the test passes.
- `chNN/solutions/` holds the answers. Each begins with the reason why it
  works and the usual wrong answer.
- `chNN/tests/` holds the tests, `exN.c` for exercise N.
