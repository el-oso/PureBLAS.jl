# Benchmark provenance

The caches behind `bench/gen_table*.md`, `docs/src/assets/perf_*.svg` and the generated tables in `docs/src/coverage.md`. The reference views (OpenBLAS, AOCL) are rendered from this one cache set. Methodology: `docs/src/methodology.md`.

| µarch | CPU | commit | measured |
|---|---|---|---|
| Zen3 · AVX2 | AMD Ryzen 9 5900X 12-Core Processor | `f1bcb8cf8` | 2026-12-03T04:56 |
| Zen4 · AVX-512 | AMD Ryzen 5 7640U w/ Radeon 760M Graphics | `f1bcb8cf8` | 2026-12-03T04:57 |
| Zen5 · AVX-512 | AMD Ryzen AI 7 350 w/ Radeon 860M | `2b48fb85c` | 2026-12-01T09:09 |
