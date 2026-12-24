# Machines

The CPUs behind the GitHub Actions runners, as recorded by
`.github/workflows/probe.yml` on 2026-12-23.
The job sampled `ubuntu-24.04` eight times and the other labels four times
each.

## What each label gives

| Label | CPU | Cores seen | L1d | L2 | L3 | Page |
|---|---|---|---|---|---|---|
| `ubuntu-24.04` | six models, see below | 2 cores, 4 threads | 32 or 48 KiB | 0.5 to 2 MiB | 32 to 480 MiB | 4 KiB |
| `ubuntu-24.04-arm` | Arm Neoverse N2 | 4 | 64 KiB, 4-way | 1 MiB, 8-way | 128 MiB, 16-way | 4 KiB |
| `macos-15` | Apple M1 (virtual) | 3 | 128 KiB | 12 MiB | not reported | 16 KiB |
| `macos-15-intel` | Intel Core i7-8700B, 3.20 GHz | 4 | 32 KiB | 256 KiB | 12 MiB | 4 KiB |

The L3 size is that of one L3 cache as the system reports it. A processor
can have several, so this is not the total of the chip. Other virtual
machines share the cache, and a job cannot count on all of it.

The Apple M1 row shows the performance cores, from `hw.perflevel0`. The
cache line is 128 bytes there and 64 bytes on every other machine.

## The x86-64 Linux pool

| CPU | Samples | L1d | L2 | L3 | AVX-512 | VNNI | AMX |
|---|---|---|---|---|---|---|---|
| AMD EPYC 7763 | 1 | 32 KiB, 8-way | 512 KiB, 8-way | 32 MiB | no | no | no |
| AMD EPYC 9V74 | 2 | 32 KiB, 8-way | 1 MiB, 8-way | 32 MiB | one yes, one no | one yes, one no | no |
| AMD EPYC 9V45 | 1 | 48 KiB, 12-way | 1 MiB, 16-way | 32 MiB | yes | yes | no |
| Intel Xeon Platinum 8370C | 1 | 48 KiB, 12-way | 1.25 MiB, 20-way | 48 MiB | yes | yes | no |
| Intel Xeon Platinum 8573C | 1 | 48 KiB, 12-way | 2 MiB, 16-way | 260 MiB | yes | yes | yes |
| Intel Xeon 6975P-C | 2 | 48 KiB, 12-way | 2 MiB, 16-way | 480 MiB | yes | yes | yes |

All eight report AVX2 and FMA. Two runners with the same EPYC 9V74 name
differ in AVX-512, so the name of the CPU does not tell which
instructions a program may use. Only the feature flags do.

Eight samples do not show how often each model appears, and other models
may exist.

## The Arm Linux pool

The probe saw only the Neoverse N2. On 2026-12-23 a later job on the same
label ran on a Neoverse V3 with 4 cores, 64 KiB of L1d, 3 MiB of L2 and
96 MiB of L3. This pool is mixed as well, so every result names its core.

## Arm features

| Machine | `sdot` (DotProd) | `smmla` (I8MM) | BF16 | SVE2 | SME |
|---|---|---|---|---|---|
| Neoverse N2 | yes | yes | yes | yes | not listed |
| Apple M1 | yes | no | no | not listed | no |

The M1 has `sdot` and lacks `smmla`.

## Hardware counters

`perf stat` in user mode, after setting `perf_event_paranoid` to -1:

| Machine | cycles, instructions | L1d load misses | `cache-misses` | dTLB load misses |
|---|---|---|---|---|
| Neoverse N2 | yes | yes | yes | not supported |
| x86-64 on Azure (6 of 8) | not supported | not tested | not supported | not tested |
| x86-64 on AWS (2 of 8, Xeon 6975P-C) | yes | not tested | reads 0 | not tested |

The `l2d_cache_refill` event reads 0 on the Neoverse N2 runner, so it is
not usable. The x86-64 cells say "not tested" because the probe asked for
that Arm event in the same command, and `perf` rejected the whole list.

For cache behaviour on x86-64 the book uses Cachegrind.

## Memory pages

Transparent huge pages are set to `madvise` on every Linux runner. A
program gets 4 KiB pages unless it asks for larger ones.

## Compilers

GCC 13.3.0 and Clang 18.1.3 on Ubuntu 24.04. Apple Clang 17.0.0 on
macOS 15.

## Commits

The commit in the header of a results file belongs to the repository in
which the book was written. It is not in the history of this one.
