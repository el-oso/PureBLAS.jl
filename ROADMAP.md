# PureBLAS.jl — Roadmap & Status

Canonical status + next steps for this multi-session project. Update this file as milestones land.

## STATUS — feature-complete, preparing the 0.1.0 release, closing the single-thread performance gate

**Functionally complete: BLAS Levels 1–3 (real + complex, s/d/c/z) + core LAPACK (potrf/getrf/geqrf/gesvd,
real + complex).** Two integration modes (native AD-traceable API; `libpureblas.so` via `juliac --trim` for
non-Julia hosts). See `README.md` / `CHANGELOG.md`.

**Where the work is now, in one line each:**
- **Coverage: DONE.** OpenBLAS fallthrough is **zero** and ratchet-enforced (`test/lbt_forward_tests.jl`);
  the north-star worklist below is complete. What remains there is performance, not routing.
- **Performance: the open front.** **330 of 2790** fleet cells sit below the gate — Zen3 113 / Zen4 108
  / Zen5 112 — recounted from the caches on disk on 2026-09-17 with `bench/gate_gaps.jl` (no
  re-measurement; the arms are the cached ones and `gate_gaps` stamps each row with the commit that
  measured it). The previous figure here, 376 at `ef76dac2`, was stale. Read the number with care:
  **98 of the 330 are within their own round spread**, a large share sit within a few percent of
  parity, and per-cell noise reaches ~4% at n=2048, so the count swings between refreshes. Judge a
  change by its targeted cells and its controls, never by a count delta.
- **ForwardDiff duals are a gated element type**, not just a thing that compiles — four groups
  (DL1/DL2/DL3/DLP) divide by LinearAlgebra's generic fallback. See the dual section below.
- **Every `!` entry is allocation-free at steady state** (req#10), and `gemm!` now carries a *static*
  `@test_noalloc` on both Float64 and Dual.
- **M4 multithreading STARTED 2026-09-16** at user request; the old "do not start unless asked"
  deferral is lifted. Step 1 (per-thread scratch) is on master; step 2 (threaded gemm) is on branch
  `m4-threaded-gemm` pending ONE user decision — see the M4 section. Registration is still deferred.
- **Zen5 is stale.** Zen5's cache predates `ff5677ba` and its frequency lock has been dropping
  (4841 MHz against a 2000 MHz pin). A setuid `pureblas-cpufreq` helper is built and staged there so the
  lock can be restored without the user present; it needs one `sudo install` and `fleet_freqlock.sh` is
  not yet wired to call it.

### Scratch arena — replacing the per-role workspace fields (2026-09-04, stages 0–3 landed)

`L3Workspace` had grown to **180 fields, one per role**, most of them dedicated to a single LAPACK
routine. The replacement is a byte-addressed bump allocator (`src/arena.jl`): a routine opens a lexical
`@scope` and takes `borrow!(tok, T, m, n[, ld])` handles that are valid until the block exits, at which
point the bump pointer rewinds.

**Where it stands: 180 → 7 fields.** What remains is exactly the GEMM/syr2k pack buffers.

**Stage-4 re-gate: covered as of 2026-09-14.** It shipped on `Pkg.test()` alone and sat un-gated for
ten days. It is now inside the all-groups `arms=pb` refresh at `ff5677ba` on Zen3 and Zen4; Zen5 follows
once its lock is restored, and until then any conclusion is two-box and should be labelled so.

**The one open defect, left open on purpose.** The stage-4 perf review objects that eight gated LEAF
kernels now open their own `@scope`, i.e. a `try`/`finally` on a ~50 ns operation — and `arena.jl` itself
records +7.5 ns being REJECTED as 7.4% of a tiny `trmm!`. The objection is fair but was made without
running anything (the reviewer was forbidden to), and the fix is a large signature change threading five
differently-shaped buffers through two recursive drivers on the gated path. **The re-gate adjudicates
it**: if trsm/trmm small-n cells move, hoist the borrows to the `trsm!`/`trmm!` entries and thread the
handles down; if they do not, the rewrite was never owed.

| stage | scope | status |
|---|---|---|
| 0 | the arena itself + `PtrMatrix`/`PtrVector` handles + the `@scope` macro | ✅ `741af93` |
| 1 | the first 37 roles (tgex/laexc/syl/trsen fixed-size scratch) | ✅ `741af93` |
| 2 | 15 LAPACK files' call sites | ✅ `5378866` |
| 3 | the remaining 15 LAPACK files (52 roles) + the deletion pass | ✅ `5378866` |
| 4 | the 13 trsm/trtri/potrf roles | ✅ `0e40af5`; re-gated Zen3+Zen4 at `ff5677ba`, Zen5 pending a lock |
| — | the 7 GEMM/syr2k pack buffers | **deliberately NOT converted** — see below |

**Why the pack buffers stay fields.** `gpackA`/`gpackB`/`cg`/`s2`/`m3`/`str`/`strbt` are touched on every
single `gemm!` call, which is the one frequency at which a bump-allocate could plausibly cost more than a
const-dispatched field load; and `str` is a POOL whose disjointness is slot-index arithmetic in
`_str_fit!`, not a field split. Converting them to the arena is a separate decision, not yet taken.

**They are all grow-only now, though (2026-09-14, `5f4a2eae`).** `str` and `strbt` were the last two
that re-allocated on a shape change; they are flat `Vector{T}` slots viewed as `PtrMatrix` at exact `ld`,
the shape `_gemm_3m_scratch` already used. Every pool grows through one `@noinline` `_ws_grow!`/
`_ws_slot!`, which is what makes "this is a high-water barrier" a true statement rather than a convenient
one — and that is what lets `gemm!` pass a static `@test_noalloc` with the barrier registered.
`syrk!`/`trmm!` still reach other allocation sites and keep a warmed runtime assertion instead.

**Three properties the design rests on**, in decreasing strength:
1. **The token cannot escape** — `@scope` rejects at EXPANSION TIME any use of the token other than as
   `borrow!`'s first argument, any `borrow!` inside a loop/comprehension/closure in the block, and any
   borrowed HANDLE returned from the block or left as its tail value.
2. **Self-aliasing is impossible by construction** — two borrows are two disjoint bump ranges, so the
   whole class of bug `test/workspace_lint.jl` exists to catch (`trsm_tmp`, `rpack`: a role re-claimed
   from inside a live claim of itself, history-dependent, right on call 1 and wrong on call 2) cannot be
   written.
3. **An exact borrow removes a real hazard the fields have.** Today `_trsm_tmp`/`rpack`/`rrefl`/`padf`
   hand back the whole GROWN field, so their `ld` depends on what an EARLIER call asked for —
   `_gemm_3m_scratch` records a measured 1.16 → 0.57 regression from exactly that. The ascending gate
   sweep hides it; a caller going large-then-small gets a different library.

What is NOT covered, and is audited by reading plus `@fenced_scope` (a per-borrow `mmap` + `PROT_NONE`
guard page, opt-in per scope): a handle stored into a field or global, or captured by a closure that
outlives the block.

**Cost, stated honestly:** a converted routine is no longer 0-allocation on its very first call at a new
arena high-water — it is 0-allocation from the second (measured 1456 B on the first `trexc!` n=16, 0 B
after). `L3Workspace` paid that at module load instead.

**Standing caveat:** the arena is a process-global bump allocator, exactly as `_l3ws` is a process-global
struct. That is not a regression in kind but it is one in degree — interleave two tasks and the failure
is arbitrary cross-role aliasing where the struct's was bounded to one role. This paragraph used to
conclude "a per-task owner is a precondition of enabling threads (M4)". **It was not** (2026-09-19):
threads shipped with the arena still per-thread, first behind an admission guard and then behind a
pinned driver — see M4 "Arena threading repair" below. The per-task owner was PRICED rather than
assumed: trmm! n=8 **+3.5%** (8 SE), null elsewhere; the pin costs that cell nothing.

**THE ARENA IS A PREREQUISITE FOR M4, AND REVERTING IT IS NOT AN OPTION (user, 2026-09-05.)** This
governs how a stage-4 regression may be resolved: it must be FIXED, never reverted to fields, however
convenient a smaller diff looks. The reason is the caveat above read forwards — going per-task costs the
arena ONE line (`_arena() = _ARENA_TASK()` over a `Base.OncePerTask`), whereas per-task ownership of a
180-field `L3Workspace` means duplicating 180 grown buffers per task. The conversion is what makes
threading affordable, so "revert and keep the 20-field result" trades a milestone for a week.

**The performance gate is now `PB ≥ max(OpenBLAS, AOCL-BLIS)`** (upgraded 2026-07-15 from ≥ OpenBLAS) — a
sub-1.0 ratio vs *either* AMD-tuned baseline is a miss, never a "ceiling." Certified boost-locked on the AMD
fleet (Zen3/AVX2 `Zen3`, Zen4/AVX-512 `Zen4`, Zen5/native-AVX-512 `Zen5`) via
`bench/fleet_freqlock.sh lock`; audit in `bench/gate_audit_2026-07-18.txt`, plots published to the docs.

Landed since the 2026-07-11 potrf-campaign kickoff (all merged + fleet-validated):
- **potrf** near-BLASFEO parity + **F32 fully gated** by generalizing the faer Cholesky stack to
  `T<:BlasReal`; F64/complex upper via transpose-to-gating-lower.
- **getrf** (1.40× geomean, rank-2 `getf2` + register-tiled trsm) and **geqrf** (blocked-QR trailing-update
  overhead fix) campaigns; **complex LAPACK** (zpotrf/zgetrf/zgeqrf/zgesvd) correct + committed.
- **gate-gap campaign vs AOCL**: `trmm` Strassen-split (large-n) and `syrk`/`syr2k` AVX-512 pack-cut fix
  (small-n) shipped; `gemvT` NC-widen and the `gemmtrsm` macrokernel measured-and-**falsified** (documented).
- **Tooling**: `req#8` lint (CI gate vs hardcoded tuning literals), Aqua, StrictMode
  (`@assert_no_spill`/`@assert_memsafe` dogfood), `f32_aocl`/gate-miss bench harnesses.

### ForwardDiff duals — a gated element type (2026-09-11 → 09-14)

`Dual{Tag,Float64,1}` is 16 bytes interleaved, byte-identical to `ComplexF64`, so it rides the complex
machinery's *layout* — but never its arithmetic: reinterpreting to complex is wrong wherever two elements
multiply, because `(a+εb)(c+εd)` drops the `εε` term that `i·i` does not. L3 is therefore **planar**:
three real products on the value and partial planes, no Karatsuba cancellation window.

Four groups gate it: **DL1/DL2/DL3/DLP**, dividing by LinearAlgebra's generic fallback rather than a
vendor BLAS (there is no dual OpenBLAS to beat). Those cells record both arms in the same run, which the
real and complex groups do not need.

Published at `ef76dac2`, geomean (worst cell):

| | Zen3 | Zen4 | Zen5 |
|---|---|---|---|
| `dgemm1` | 8.29 (1.87) | 8.33 (2.31) | 7.70 (2.49) |
| `dgeqrf1` | 3.11 (2.09) | 2.69 (1.82) | 2.78 (1.77) |
| `dsyev1` | 1.85 (1.69) | 1.92 (1.75) | 1.97 (1.72) |

No dual cell is below gate on any box. How `dsyev1` got there is worth keeping: it fell monotonically to
**0.66–0.69** — slower than the generic fallback it replaced — because making `_syev!` merely *dispatch*
on a Dual was reported as a closed gap without ever being timed. That is what req#9
("it works" is not a result) was written for. The fix was a planar `_syev_pair!`; the curve is now flat
1.69–2.03 across n=32–256.

**Still open:** `geqp3` (a genuine `where {T<:BlasFloat}` type gate) and `gesvd` singular **vectors**
(needs a generic `orgbr` plus a vector-carrying `bdsqr`; singular *values* already work). Details,
including the seed-independence audit that ordinary correctness tests cannot catch, are in
`docs/src/dual_lp.md`.

### Open residuals (characterized; not release-blocking)
- **Large-n `trmm`/`syrk`/`trsm` vs AOCL** ~0.93–0.98 at n≥2048 — the LLVM-vs-hand-asm classical-microkernel
  floor (recursion/Strassen/wide-NR/KC levers falsified for syrk; trmm Lever-2 direct-B for n256–1024 is the
  one un-built portable lever). Closing it fully would need x86 inline-asm (crosses the portability line).
- **`ger`/`gemvN`/`gemvT` per-µarch** small residuals (some memory-bandwidth-bound; NC-widen falsified for
  gemvT Zen5). `req#8` literal debt: mostly derived/classified; the remaining 72 are baselined in
  `test/req8_lint_baseline.txt` (documented invariants + algorithmic tiers) to whittle down.
- **`hpmv`** per-column only (no packed panel). (Complex-dot ABI: **resolved and forwarded**, see below.)

### ⚠ TODO — REVIEW THE SAMPLING METHODOLOGY in `sweep_heavy` (raised 2026-09-07)
`bench/plots.jl:466` takes FOUR interacting knobs per cell and it is not established that they compose
sensibly at the large end: `samples` (Chairmarks), `seconds` (Chairmarks, 4.0 but **2.0 when s ≥ 1024**),
`rounds = _rounds_heavy(s)` (plots.jl's own rotated-ABBA loop), and `reps = repsof(s)`
(`_reps_cubic = clamp(20e6 ÷ s³, 1, 512)`).

The specific worry: at n ≥ 1024 a Chairmarks window is capped at **2 seconds**, and one `geev` call there
is ~0.9 s — so the window closes after roughly **two calls**, not the nominal 40 samples. The median that
decides a gate cell is then taken over a handful of samples at exactly the sizes where a routine is
slowest and the cell is most often marginal. Meanwhile at tiny n the same call is `reps`-multiplied up to
512×, so the effective statistical weight across the ladder is wildly uneven — and nothing reports the
achieved sample count per cell, so a thin cell is indistinguishable from a well-sampled one.

Concrete things to establish:
- achieved samples per (op, size, arm) — instrument and report it, so thin cells are visible;
- whether the 2.0 s large-n cap (added to halve cost) is buying speed at the price of adjudicability;
- whether `rounds` should scale with the observed spread rather than with size alone;
- the interaction with `_reps_cubic` at the small end, where 512 reps per sample may be over-weighting
  cells that are pure call overhead.

Prompted by a concrete miscount: I described the cost as "40 samples × 8 rounds = 320 calls per size",
which is wrong — the time cap binds long before 40 samples at the top of the ladder. If the cost model is
that easy to get wrong from the outside, the achieved counts belong in the output.
This is METHODOLOGY, so it gates the credibility of every ratio in the coverage tables; treat it as
higher priority than any single red cell.

#### Update 2026-09-13 — the first hard numbers, and a worked example of the win

Measured wall-clock for a real refresh (`arms=pb`, one group per pass), which nobody had recorded:

| box | LP | DLP | note |
|---|---|---|---|
| Zen4 · 2799 MHz · W=8 | **34m58s** | **3m19s** | |
| Zen3 · 3701 MHz · W=4 | **47m48s** | **2m37s** | 32% HIGHER clock, 37% LONGER |

Two things fall out, and both belong in the knob review:

**1. Sweep time ≈ arm-measurements × window budget, nearly INDEPENDENT of n.** LP is 342 cells × 1 arm
(36 ops × 20 sizes, references cached); DLP is 30 cells × 2 arms — 5.7× the arm-measurements — and LP's
window is 2.7× bigger (40/4.0s vs 10/1.5s). 5.7 × 2.7 ≈ 15×, against ~10.5× observed (the gap is the
2.0 s cap at n≥1024). A cell at n=4096 and one at n=32 cost about the SAME wall-clock, because the
window is a time budget and `reps` shrinks to fill it. So cost is driven by the SHAPE of the ladder, not
by the arithmetic — which is exactly why the per-(op,size) tuning this section asks for is worth doing.

**2. DLP is the worked example that the knobs are mis-set, not merely unproven.** As first written
(24 samples / 4.0 s, sizes to 512) a SINGLE size took **14m35s** and the full group extrapolated to
hours per box. Cutting to 10 samples / 1.5 s and capping at 256 took the whole group to **3m19s**. The
cut was free: `dsyev1` at n=128 already read a **0.6% spread across 8 rounds**, so Chairmarks was
window-bound, not precision-bound, and `gate_pass` rounds to two significant digits anyway. Both arms
shifted +0.9%, which cancels in the ratio the gate actually reads. That is a ~4.8× saving on one group
from one afternoon's inspection; the same question has never been asked of the other eleven.

**3. Why this keeps costing time.** Every ETA I gave this session was wrong, in both directions, because
there was no recorded per-group duration to estimate from and the obvious proxy (clock) is the wrong
one — see Zen3 above, where LP duration tracks VECTOR WIDTH, not MHz. Zen5-mobile is W=8 but reads
FP256 double-pumped, so it behaves like Zen3 at half the clock. Durations now recorded in
`kb/findings/sweep-wall-clock-reference.md` so the next session estimates from data.

#### Update 2026-09-14 — the instrument matters more than the knobs

A separate finding, and it bears on every ratio this section worries about. For a **PB-vs-PB** comparison
(one flag, two arms) the sampling knobs above are second-order next to *where the arms sit relative to
each other*:

| instrument | A/A floor at n=2048 |
|---|---|
| cross-process, one forced value per process | **1–4%** |
| in-process ABBA, median of per-round ratios (`bench/abkit.jl`) | **0.05–0.2%** |

Roughly a thousandfold, because common-mode drift cancels inside each pair instead of being averaged
over. The cross-process form read one gemm cell as +2.4%, +2.6% and −3.07% in three sessions and sent a
day's conclusions the wrong way. Two consequences worth carrying:

- **Use `ABKit.ab` for any flag A/B.** Its A/A floor is the admission test, and its arm-liveness check
  catches the dead-flag null that looks exactly like a real null.
- **Pairing cancels drift, not the operating point.** On an unlocked box a paired A/B is still valid for
  a clock-independent question — but Strassen depth trades flops against memory traffic, so a box running
  2.4× its pinned clock has a genuinely different optimum. That is why the Zen5 depth readings were set
  aside rather than used.

This does not retire the review above: it is about comparing two PB arms, while the coverage tables
divide PB by a cached reference and cannot be paired that way.

### ⚠ METHODOLOGY FINDING (2026-09-22) — `_L1REP`'s reps-loop can measure a warm buffer, not DRAM streaming

Diagnosed on the first Apple Silicon pass ([Apple Silicon](docs/src/performance_apple.md)), and it
bears on **every** L1 cell on **every** box, not just that one — flagging it here rather than only in the
Apple-specific page.

**The mechanism.** `_L1REP(s) = clamp(8_000_000 ÷ s, 30, 20000)` amortizes per-call timer overhead by
running `reps` calls back-to-back **on the same `setup()`-allocated operand buffer** inside one timed
window (`for _ in 1:reps; f(c); end`, same `c` every iteration). That is fine while the buffer is much
bigger than any cache — genuinely fresh DRAM traffic every call regardless of reuse. It stops being fine
once the buffer is *small enough to stay resident* across the whole reps loop: from the second call on,
you are measuring repeated-access-to-a-warm-buffer throughput, not cold/streaming throughput — and a
library whose inner loop pipelines especially well against a HOT buffer (more so than it does against
cold DRAM) reads disproportionately faster than it actually is on real, once-through data.

**How big a difference this made.** On the Apple M6, `_L1REP`-amortized `axpy` at n=1e6 (16MB working
set, `reps=30`) read `PB/openblas≈1.00`, `PB/accelerate≈0.18` — implying Accelerate is ~5.5× OpenBLAS.
Genuinely cold, single-shot, freshly-allocated arrays at sizes far too large for any cache (10M-50M
elements, 240MB-1.2GB, one call each, no reuse) read Accelerate at only **1.06-1.36×** OpenBLAS — the
physically plausible number for a per-core DRAM-bandwidth edge. Forcing `reps=1` on the existing L1 sweep
(`_l1_repfn`/`cold` flag, `bench/plots.jl`) reproduced that correction in-harness: `dot`/`axpy` flipped
from PB *losing* to Accelerate by 3-5× to PB *beating* it on the median (1.12×/1.19×), and `asum`/`scal`
moved to near parity. `nrm2`/`iamax` were unaffected (not bandwidth-bound the same way; `iamax`'s
reduction has a data-dependent branch that already limits reuse benefit).

**What this does NOT touch.** Anything whose operand is already far larger than any cache regardless of
`reps` — BLAS-3/LAPACK (n²/n³-sized matrices, typically hundreds of MB at the sizes that matter) — is
unaffected. The Apple-Silicon gemm/potrf/etc. numbers, and the fleet's own L2/L3/LAPACK numbers, do not
have this failure mode.

**What's still open — THIS IS THE PART THAT NEEDS THE FLEET, NOT ONE BOX.** Whether this inflates the
AMD fleet's own published large-n L1 cells is UNCONFIRMED. Zen3 ships a 32 MiB L3; n=1e6's 16MB working
set fits inside it by the same argument that applies on the Apple box. Zen4/Zen5 have smaller L3s
(16 MiB) but the argument is the same in kind. Concretely un-checked:
- whether OpenBLAS/AOCL benefit from L1REP's buffer-reuse as asymmetrically as Accelerate apparently does
  (if all arms benefit equally, the RATIO is still fair even though the absolute GB/s is not "DRAM
  bandwidth" — asymmetric benefit is what actually breaks a ratio, and that has not been checked on x86);
- whether any currently-published L1 gate cells (PASS or FAIL) would move under `cold` re-measurement;
- whether the fix belongs in `_L1REP` itself (e.g. cap `reps` once the buffer exceeds some fraction of
  `_L1_BYTES`/`_L2_BYTES`, rather than a separate opt-in flag) — that is a shared-methodology change and
  needs the same care the `sweep_heavy` review above asks for, not a unilateral edit.

**The fix shipped so far is deliberately narrow and non-default.** `bench/plots.jl` gained `cold` (opt-in,
off unless passed) forcing `reps=1` on the L1 sweep only; `evals=1` already re-runs `setup()` fresh per
Chairmarks sample, so `reps=1` removes the one remaining reuse path. Nothing about the AMD fleet's
existing methodology, caches, or published numbers changed. Re-measuring the fleet with `cold` (or
deciding whether/how to fold a residency cap into `_L1REP`'s default) is the next step, and it is a
methodology decision, not something to make unilaterally from one box's data.

### ⚠ METHODOLOGY FINDING (2026-09-22) — `BLAS.set_num_threads(1)` does NOT constrain Accelerate

More serious than the one above: this one silently gave every `vs Accelerate` cell an uncontrolled
thread-count advantage, on every op, for the whole time the Accelerate backend existed (from its first
landing earlier the same day) until fixed. Root-caused after the user refused to believe a ~550 GFLOP/s
single-core `dgemm` figure — correctly; it was not single-core.

**The mechanism.** `_use_ref!` calls `LinearAlgebra.BLAS.set_num_threads(1)` after every backend forward
(the one call `bench/plots.jl` relies on for every reference — OpenBLAS, AOCL, MKL, and now Accelerate —
to be single-threaded). It works for OpenBLAS/AOCL/MKL. It does **not** work for Accelerate: vecLib reads
its own thread-pool size from `VECLIB_MAXIMUM_THREADS` at its OWN first-use initialization, independent
of whatever LBT's generic thread-count knob does, and that env var is never set anywhere in
`bench/plots.jl`. The result: Accelerate silently ran on however many threads its own heuristic picked
(confirmed 2, at n=4000 `dgemm` — process CPU% pinned at a sustained ~190-200%, sampled continuously
across a full 14 s / 60-call window, `ps -o %cpu=` every 0.6 s), while PureBLAS and every other reference
correctly ran on one.

**Verified, not asserted.** Setting `VECLIB_MAXIMUM_THREADS=1` in the process environment BEFORE the
first Accelerate forward (at the shell level, or in-process as long as it precedes first use — setting it
AFTER first use has no effect, confirmed by testing both) pins CPU% at a clean, sustained ~99-100%
throughout the same workload, both via a raw timing loop and via Chairmarks `@be` (`bench/plots.jl`'s
actual measurement path) — so the fix is confirmed effective under the real harness, not just a toy
script.

**How much this actually moved the numbers — smaller than the discovery made it sound.** The corrected
(genuinely single-thread) `dgemm` at n=4000 is ~469 GFLOP/s, not ~550 — the "second thread" was buying
Accelerate only ~16% (272.7 ms/call single-thread vs 234.6 ms/call with the leak), not the ~2x true
parallelism would predict. Consistent with AMX being a per-core matrix unit a second software thread
can't usefully double up on, not with real general-purpose 2x parallelism. Re-measuring `gemm`'s full
`bench/plots.jl` cell (all sizes, real methodology) with the fix moved PureBLAS's ratio against Accelerate
by **+2% to +15%, growing with n** (largest at n≥1000) — a real, consistent, correctly-signed correction,
but not the dramatic reversal a "PB was being compared against 2 cores" headline would suggest. The
dominant ~7x single-core gap on `gemm` (AMX access neither OpenBLAS nor PureBLAS has) is real and stands;
it is now on verified single-thread footing rather than an assumed one.

**Fix shipped:** `ENV["VECLIB_MAXIMUM_THREADS"] = "1"` set at `bench/plots.jl` load time, before
`_use_ref!` can ever reach Accelerate for the first time — mirrors the existing
`ENV["BLIS_NUM_THREADS"]`/`ENV["OMP_NUM_THREADS"]` pattern already there for AOCL/BLIS. Harmless on any
other platform (the var is simply unused where vecLib doesn't exist).

**LAPACK checked separately and confirmed clean.** `potrf` at n=2048 (400 calls, `ps -o %cpu=` sampled
continuously) stayed at a sustained ~99-100% CPU *both* before and after the fix — Accelerate's LAPACK
factorizations were never affected, unlike its BLAS-3 routines. That is why the full re-measurement left
`potrf`/`getrf`/`geqrf`/`gesvd` numerically unchanged from the pre-fix run: there was nothing to fix
there, not a remaining leak. Whether that holds at every LAPACK size, or is specific to n=2048, is
untested.

**What's still open.** Whether Accelerate's BLAS-3 thread count is size-dependent (the correction grows
with n — 32-512 moved 2-7%, 1000-2048 moved 11-15%) was observed, not characterized; the exact threshold
and shape of that heuristic is unknown. Every Accelerate cell measured before this fix landed was
re-measured from scratch rather than patched, since there was no way to know in advance which cells the
leak touched materially.

### ⚠ OPEN — `scal`'s ZA floor is calibrated on the BENCHMARK'S DATA GENERATOR (2026-09-30)

Our ZA `scal` **matches Accelerate to 1.00x across n=10000..65536**, where the kernel shipped in that
band runs at 0.31-0.57 of it. One call per sample, quiet setup, GB/s over 2n bytes:

    n          10000  20000  30000  50000  65536
    ZA           479    512    523    519    514
    NEON         274    167    165    164    166
    Accelerate   480    512    523    519    524

`_SME_SCAL_MIN` is 65536 anyway, because under the L1 sweep's setup — a fresh `randn(n)` before every
timed call — ZA ranks BELOW NEON there. **`randn` is the sole trigger**: the same array filled by
`fill!` or by `copyto!` of random values leaves ZA 2.0-2.1x AHEAD (1375 ns against 2917), while
`randn!` puts it at 0.82x (3542 ns). Falsified as causes: fresh allocation, dirty cache lines,
elapsed time (200 us after `randn` does not clear it; 200 us after `fill!` makes ZA *faster*, 3.04x),
FP arithmetic in the gap, the `@cfunction` trampoline, `za.enable`/`za.disable`, the GC, and the data
itself. Accelerate pays a version of it too — 480 GB/s quiet against 116 under the sweep's setup, so
it is a property of the coprocessor path rather than of our kernel. Mechanism UNKNOWN.

Three ways to tackle it, none taken:

1. **Lower the floor to ~10000.** Real callers go 0.31-0.57 → 1.00 in the band; the published cells
   at n=10000/30000 fall from 0.834/0.903 to roughly 0.72/0.82. Faster library, worse gate.
2. **Change the L1 sweep's setup** to fill operands from a pre-made pool rather than calling `randn`
   per sample, so measurement and reality agree. Re-bases published numbers across many BLAS-1 ops —
   a methodology decision, not a kernel one.
3. **Find the mechanism.** It would also explain the ~50 ns cost of mixing ordinary work with a
   streaming call and the ~50 ns `@cfunction` boundary, which look like one effect seen three ways.

Evidence: `bench/probes/l1_rmw_cold_floor.jl`, and the kb finding `sme-za-as-arithmetic-unit`.

### ⚠ APPLE SILICON: the Accelerate gap is SME2, and **Julia can reach it** (2026-09-22)

Two findings from the first Apple Silicon pass, one closed and one opened.

**1. `_L2_BYTES` was under-detected 6.7x on Apple Silicon — FIXED.** `CPUSummary.cache_size(Val(2))`
reported **3 MiB** on an M6 whose fast-tier L2 is **20 MiB**. That value feeds `_at_gemm_mc` and every
other residency formula, so the entire L3 blocking stack was sized for a cache a seventh of the real
one (MC=112 where the corrected value is 768; NC 248 -> 640). `cpuinfo.jl` now reads
`hw.perflevel0.l{1d,2}cachesize` via a precompile-time `sysctl` `ccall` (folds to a const, trim-safe,
same pattern as the `CpuId` calls). **THE TRAP, and it is why the unprefixed keys must not be used:**
this part has **THREE** perf tiers (`hw.nperflevels` = 3 — Super 2 cores / Performance 4 / Efficiency 6),
and the unprefixed `hw.l2cachesize` reports the **Efficiency** tier (8 MiB), not the cores anything is
benchmarked on. Measured payoff: gemm vs OpenBLAS **+2-3% at n>=512** (0.663 -> 0.684 at n=2048). Real,
but it is NOT the bulk of the PB-vs-OpenBLAS gap — that remains open and is microkernel-side.

**2. The 7x vs Accelerate is SME2, not a software-quality gap — and it is REACHABLE FROM JULIA.**

The gap was measured at ~469 GFLOP/s (Accelerate) vs ~66 (OpenBLAS) FP64 `dgemm`, single-threaded.
That looked impossible, and for a same-ISA comparison it is. It is not a same-ISA comparison:

- **Empirical NEON FP64 roofline on this machine: 60.4 GFLOP/s** (16 independent register-resident FMA
  chains, no memory traffic; ~3.8 FMA/cycle x 2 lanes x 2 flops). **OpenBLAS at 66 GFLOP/s is AT the
  roofline.** Nothing using NEON goes faster here, PureBLAS included.
- Accelerate's 469 GFLOP/s is **7.8x the entire NEON ceiling** — arithmetically impossible with 128-bit
  FMAs. The chip says why: `FEAT_SME2p1 = 1`, **`FEAT_SME_F64F64 = 1`**, `sme_max_svl_b = 64`. An FP64
  ZA outer product at SVL=512b is 8x8 = 64 FMA = **128 flops/instruction** vs NEON's 16 flops/cycle —
  exactly the observed ratio.

So the gate as currently defined on this box compares **NEON code against SME hardware**. That is not
the AOCL-vs-OpenBLAS situation (both contend for the same vector units); it is a different execution
unit, and no amount of NEON tuning closes it.

**But it is reachable, and that is verified, not asserted:**

| probe | result |
|---|---|
| `Vec{8,Float64}` codegen, default AND `-C apple-m1,+sme,+sme2` | 4x 128-bit NEON `fmla`, **zero `z` regs** — LLVM never auto-generates SME |
| `smstart za` / `smstop za` via `llvmcall` inline asm | **assembles and executes** |
| `fmopa za0.d` (FP64 outer product) via `llvmcall` | **executes and computes numerically exact results** |
| `rdsvl` inside streaming mode | **SVL = 64 bytes = 512 bits = 8 FP64 lanes** — full width available |

The route is `Base.llvmcall` with `attributes #0 = { "target-features"="+sme,+sme2,+sme-f64f64" }`, and
`smstart`/`smstop` bracketing ZA tile ops. Note `smstart za` alone is **not** enough — it enables ZA but
leaves PSTATE.SM=0, and `fmopa` on `z` registers then traps SIGILL; plain `smstart` enables both.
(`Sys.CPU_NAME` reports `apple-m1` regardless of `-C` — LLVM 20.1.8 has no M6 model — so the features
must be forced per-function in the llvmcall IR, which works.)

**THE BLOCKER IS JULIA'S JIT, NOT LLVM AND NOT THE TARGET NAME. Proven, not inferred (2026-09-22).**
Two earlier claims in this investigation were WRONG and are corrected here, both caught by the user
refusing them:

* ~~"LLVM cannot generate SME"~~ — **false.** LLVM generates it cleanly from ACLE intrinsics; clang
  emits a textbook `fmopa` loop (`ldr z0 / ldr z1 / fmopa za0.d, p0/m, p0/m, z0.d, z1.d`). What LLVM
  does NOT do is *auto-vectorize* into SME: a plain loop inside `__arm_locally_streaming` falls back to
  **scalar `fmadd`**, which is WORSE than NEON (NEON is illegal in streaming mode). Auto-vectorization
  and intrinsic lowering are different claims; conflating them is what produced the wrong conclusion.
* ~~"`Sys.CPU_NAME = apple-m1` blocks SME"~~ — **false.** `llc -mcpu=apple-m1` emits SME fine; the
  function-level `"target-features"` carry it. The M1 target name costs a scheduling model, not SME.

**The decisive experiment.** Hand `llc` the EXACT IR Julia is handed:

    define void @svcopy(ptr %src, ptr %dst) #0 {
      %v = load <vscale x 2 x double>, ptr %src, align 16
      store <vscale x 2 x double> %v, ptr %dst, align 16
      ret void }
    attributes #0 = { noinline "aarch64_pstate_sm_body" "target-features"="+sme,+sme2,+sve,+neon" }

`llc -mcpu=apple-m1` produces exactly what is wanted — `smstart sm` / `ldr z0` / `str z0` / `smstop sm`.
The same IR through `Base.llvmcall` **SIGILLs**. Julia's module dump confirms it *preserves* the
attribute verbatim on the outlined function, so the IR reaches LLVM intact — but Julia's JIT never runs
the **AArch64 SME ABI pass** that lowers `aarch64_pstate_sm_body` into streaming-mode transitions, so
the z-register code executes with PSTATE.SM=0 and traps. Adding the features via `-C` does not help
(that sets the TargetMachine, not the missing pass).

**Hardware facts learned, both of which bite immediately:**
* This part has **NO non-streaming SVE** (`FEAT_SVE` is not even a valid sysctl oid while `FEAT_SME`=1).
  `z` registers are legal ONLY inside streaming mode — that is what makes the missing pass fatal rather
  than merely suboptimal.
* For `.d` elements the ZA slice-offset immediate is limited to **[0,1]**; the slice index must come
  from the `Ws` register (`mov w12, #r` + `st1d { za0h.d[w12, 0] }`), not a large immediate.

**Corroboration that the ~7x is real and not an artifact of this harness:** `AppleAccelerate.jl`'s own
published figure is **6-14x faster GEMM than OpenBLAS on Apple Silicon**. The 7.1x measured here sits
inside that range. Julia's gap on this hardware is a known, open ecosystem issue — JuliaLang/julia#40308
(scalable-vector/SVE support; it records exactly our failure mode, that fixed `<8 x double>` lowers to
NEON and `<vscale x 2 x double>` is what is actually needed) and #42312 (access to the matrix hardware).
The ecosystem's current answer is "call AppleAccelerate.jl" — i.e. shell out to Apple's library
*precisely because* Julia cannot generate this code today.

**Routes, in the order they should be tried — none of which ships inline asm:**
1. **Fix/filethe Julia JIT gap.** The snippet above is a complete, minimal reproducer: llc-correct,
   JIT-SIGILL. That is the real fix and it is upstream work, not a PureBLAS knob.
2. **✅ THE AOT PATH WORKS — SME IS REACHABLE TODAY, WITH NO ASM (verified end-to-end 2026-09-22).**
   A `juliac --trim=safe --compile-ccallable` build of a module whose kernel is pure `llvmcall` IR
   (`<vscale x 2 x double>` + `"aarch64_pstate_sm_body"`, **no inline asm**) emits exactly the right
   thing into the shipped library:

       smstart sm
       ld1d    { z0.d }, p0/z, [x0]
       st1d    { z0.d }, p0, [x1]
       smstop  sm

   and it RUNS: called from a C host (the `juliac/ctest.c` pattern — a juliac `.so` cannot be called
   from inside live Julia, that is the documented double-init abort), it moved **8/8 FP64 lanes**, i.e.
   the full 512-bit SVL.

   **THE MISSING INGREDIENT IS `JULIA_CPU_TARGET`, AND IT IS NOT OPTIONAL.** Without it the AOT build
   does not merely produce slow code, it FAILS HARD with `LLVM ERROR: Scalarization of scalable vectors
   is not supported` — Julia's TargetMachine has no SVE/SME, so `<vscale x 2 x double>` is an illegal
   type and the legalizer tries to scalarize it. With
   `JULIA_CPU_TARGET='apple-m1,+sme,+sme2,+sme-f64f64,+sve,+sve2'` it compiles clean. That error is also
   the best diagnostic in this whole investigation: the JIT's silent SIGILL and the AOT's hard error are
   the SAME root cause (function-level `target-features` do not select the subtarget), but only the AOT
   path says so out loud.

   **This maps exactly onto the project's two modes, and splits them:**
   * **Mode 1 (`libpureblas.so`, juliac AOT, the LBT drop-in + non-Julia hosts): SME is available NOW.**
   * **Mode 2 (native AD-traceable Julia API, JIT): still blocked.** The JIT SIGILLs even with
     `JULIA_CPU_TARGET` set — so it is genuinely the missing SME ABI pass, not just the TargetMachine.

   **✅ MEASURED — the microkernel runs at SME PEAK (2026-09-22).** A 16x16 FP64 block held in four
   8x8 ZA tiles (`za0..za3`), accumulating over k, written as pure `llvmcall` IR and built through
   juliac. The emitted inner loop is textbook:

       ld1d  { z0.d }, p0/z, [x0]              ; A vec 0
       ld1d  { z1.d }, p0/z, [x0, x8, lsl #3]  ; A vec 1
       ld1d  { z2.d }, p0/z, [x1]              ; B vec 0
       ld1d  { z3.d }, p0/z, [x1, x8, lsl #3]  ; B vec 1
       fmopa za0.d / za1.d / za2.d / za3.d     ; 4 x (8x8 outer product)
       add x0,#0x80 / add x1,#0x80 / subs / b.ne

   Correctness exact (`max_err = 0` vs a scalar reference). Throughput, three runs, C host:

       SME microkernel        533 / 549 / 549 GFLOP/s
       Accelerate dgemm n=4000 (1 thread)  469 GFLOP/s
       OpenBLAS  dgemm n=4000 (1 thread)    66 GFLOP/s
       NEON FP64 roofline (measured)        60.4 GFLOP/s

   ~4 cycles per iteration for 4 `fmopa` = **1 fmopa/cycle, the architectural peak** (128 flops/fmopa
   at ~4.3 GHz = ~550 GFLOP/s). So **9.1x the NEON roofline** and **8.3x OpenBLAS**.

   **READ THE 1.17x-vs-Accelerate NUMBER HONESTLY: it is not a win over Accelerate.** 549 is a
   MICROKERNEL upper bound — L2-resident panels, no packing, no edge cases, one 16x16 block. 469 is
   Accelerate's *full dgemm* at n=4000 with all real-world overhead included. That Accelerate sustains
   85% of microkernel peak in a complete dgemm is a sane ratio, and it cross-validates both figures.
   The honest reading is: **the compute engine is fully reachable from Julia; whether a PureBLAS SME
   dgemm lands near 469 now depends entirely on the blocking/packing around it** — which is ordinary
   BLAS engineering, not a hardware or toolchain question.

   Remaining before any of this ships: `JULIA_CPU_TARGET` must be pinned in `juliac/build.jl` (a BUILD
   decision, the Pin tier's legitimate home); the SVL=512b assumption in the IR offsets should be
   derived from `llvm.vscale` rather than hardcoded; and streaming mode changes vector register state,
   so a ZA region must not allocate, yield, or hit a GC safepoint. Note the shipped `.so` would then need `JULIA_CPU_TARGET` pinned
   in `juliac/build.jl` — which is a BUILD decision (the Pin tier's legitimate home), not a user pin.
3. Inline asm — **ruled out by the user**: it is the same portability line the x86 residuals were not
   allowed to cross. A working asm proof-of-concept exists in the session history (exact 8x8 FP64 ZA
   outer product, `max|SME-Julia| = 0.0`) and is kept ONLY as evidence that the hardware path is real.

Also still unresolved whenever a kernel does land: streaming mode changes vector register state, so a ZA
region must not allocate, yield, or hit a GC safepoint.

## Future work

- Ready-made libraries for several processor types plus a small C starter that picks one; only when
  there is demand.

## Unfinished branches

Every branch on GitHub that holds work not on master. Each one ends in one of two ways: its work is
merged into master, or it is dropped with the reason written here. Then the branch and its row are
deleted. A new unfinished branch gets a row in the same change that creates it.

| Branch | What it holds | What is left | Release |
|---|---|---|---|
| `release-0.1.0` | review repairs, faster eigenvalue, SVD, QR and triangular routines, loss index | timing on Zen3 and Zen5, also of the eigenvector back-transforms (`trevc!`, `tgevc!`), `trsyl!`, `stein!` and the condition estimates, which run on the BLAS kernels; a gate row for `geev!` with vectors; then pull requests | 0.1.0 |
| `wip/tune-levels` | `tune!()` levels quick, common and full | measure each level, rebase | 0.1.0 |
| `wip/faer-comparison` | benchmark arm and documentation page for faer 0.24.4 | generate the page, rebase | 0.1.0 |
| `wip/user-reports` | performance reports from users: clock check per cell, one readable file, a reader that sums up reports per CPU | run it on real machines, then merge | 0.1.0 |
| `wip/overlap-memory-api` | error when an output overlaps an input; `scratch_bytes`, `reserve!`, `release!` | rebase, tests, speed | open |
| `wip/strict-coverage` | proof of every registered StrictMode signature, more memory-safety checks | split the tests, x86-only names; check the complex kernels at the tile shape they run with (the kernel table reads them at the real `_NR` and lists spills that belong to that shape) | open |
| `wip/build-memory` | the LAPACK C entries compiled as two extensions of this package, for about half the build memory (one package, one `activate()`); wrapper for pool wait points | build and test the extensions, measure the wrapper's cost, rebase | open |
| `dot-neon-rb` | chain count of `dot` and the sum of squares derived from the FMA latency: 8 on Zen3, Zen5 desktop and arm64, 4 on Zen4 (#131); `dot-neon` and `dot-neon-apple` hold the same change with old figures and can go | resolve one conflict in `src/simd_kernels.jl`; time `dot`, `nrm2`, gemv-T, trsv, `geqp3!` and `gesvd!` on Zen3, Zen5 and Apple; new Apple figures | open |
| `gemvt-half-width-misaligned` | Float64 upper `pbtrf!`: native kernel from kd = 128 (1.26 times faster there on Zen3 and Zen4; the default is 192 and 256); its gemv part is in `release-0.1.0` (#172) | the maintainer decides: new default, or left to the `pbtrf_u_native_kd` step of `tune!()`; then close #172 | open |
| `gemvn-rb-tuner` | on-host choice of the aligned-stride cap for gemv-N (Zen4 wants 448, Zen5 mobile 0, and no detected constant tells them apart) | the maintainer decides: a measurement at first use, which needs a pin in the trimmed build, or a `gemvn_rb` step in `tune!()`, which needs none | open |
| `mt-pin-restricted` | pin workers to cores on a restricted CPU set (#102, closed): `getrf!` n = 1024 took 363 ms on Zen3 with six CPUs over two L3 groups, 5 ms pinned | time that case on the present scheduler; if it is slow, write a remedy that does not read `/proc` and `/sys`, else drop | open |
| `arena-malloc-slabs` | arena memory from `malloc` instead of the GC heap, so that a static check finds no allocation in arena growth | drop: it changes no verdict of the checks, and arena growth is a declared exemption with a test that a warmed call allocates 0 bytes | open |
| `strict-cov-alloc`, `strict-cov-package`, `strict-cov-safety`, `strict-cov-types` | StrictMode tests by topic | take into `wip/strict-coverage`: the 0-byte table of every entry and element type and the arena escape check (alloc), the unsafe-construct allow list and the Float32 conversion check (package), the read-only-operand check (safety), the effects and inlining checks (types); drop the rest | open |

## Release — 0.1.0, not yet tagged or registered

The first registered release is `0.1.0`. Release criteria: every gate cell below 0.90 is fixed, and
cells below 0.95 should be; cells at 0.95–0.99 are the work after release. A diagnostics report that
users can run and send back ships with it.

**Done:** Aqua quality gate (incl. stale-deps, which caught a ~680 MiB `LLVM_full_jll` that had been a
hard dependency for a dev-only tool), CHANGELOG, clean Project.toml ([deps]/[compat] only — prefs pinned
via the Preferences API in `juliac/build.jl`, not shipped), `libpureblas.so` builds under
`juliac --trim` and is verified through the C-ABI on every push (`ctest.c`, incl. dgesvd — the job
dlopens the artifact the `trim-so` job already built, so a library that compiles but is unusable cannot
ship green). CI pinned to Julia 1.13, the single supported release.

**Suite:** 25433 pass / 0 fail / 1 error / 1 broken. The one error is a known `gelsy` trim-compatibility
site (`Base._str_sizehint` + `Base.print` at `gelsy.jl:255`, string formatting the juliac verifier
rejects); it is the documented baseline, not a regression.

**Remaining (user-triggered):**
- [ ] **Registry decision** — General vs the private "Pure" registry. All deps (incl. el-oso's own
      StrictMode / TypeContracts) resolve from **General**, so General registration is *not* dep-blocked
      — it's a free policy call. General makes it public + pulls the dev-tooling runtime deps into every
      installer; the Pure registry keeps it self-contained alongside PureFFT.
- [ ] **Register** — Registrator/JuliaHub PR (General) or the Pure-registry flow.
- [ ] **Tag `v0.1.0`** and write GitHub release notes from CHANGELOG.

**CI gap — CLOSED 2026-08-29 (`8607a04`), and the original description of it was wrong.** This entry said
"CI never sets `PUREBLAS_JULIAC_BUILD=1` → the `.so` build is not exercised in CI". Stale: the `trim-so`
job has been running `juliac/build.jl` on every push and PR, so the BUILD was covered and a trim-verifier
or link failure would have been caught.

The real gap was narrower: **building the `.so` is not the same as the `.so` working.** Nothing in CI
dlopened the artifact and called through the Fortran C-ABI, so a library that builds cleanly but is
unusable — wrong symbol decoration, broken ABI, or the embedded runtime failing to self-init — would have
shipped green. `juliac/ctest.c` is the only check for that, and it lived solely in the
`PUREBLAS_JULIAC_BUILD=1`-gated `test/juliac_build_test.jl`, which re-runs the ~13-minute build itself and
so never ran in CI.

Fixed by reusing the `.so` the `trim-so` job already built and running `ctest.c` against it (seconds, not
a second build), asserting daxpy through the C-ABI, `dgesvd info=0` at both sizes, and both n=160
reconstructions under 1e-9. It runs on every push rather than only at a tag.

## Tuning methodology — analytical vs empirical (project vocabulary)

Every machine-dependent parameter (block size, cutoff, panel width, stream count, prefetch distance) is
tuned to the host by one of **two distinct mechanisms**. Use these terms precisely — "auto-tune" alone is
ambiguous:

- **Analytical tuning** (a.k.a. *model-based*). **Compute** the parameter from a hardware *model* via a
  formula — cache sizes, vector width, register count, cache-line size, `_double_pumped`. Deterministic, no
  measurement. This is CLAUDE.md req-8 ("derive from detected hardware"); canonical prior art = **BLIS**
  (analytic gemm block sizes). PureBLAS: nearly all block sizes / cutoffs, derived from
  `_L1/_L2/_L3_BYTES` + `_vwidth`. Const-folded at build → **trim-safe**.
- **Empirical tuning** (a.k.a. *calibration*; "auto-tuning" in the strict historical sense). **Measure**
  actual runtime behavior with micro-benchmarks and pick the best — needed when no datasheet number
  captures the effect (memory-access scheduling, store-port concurrency, prefetcher depth). Canonical prior
  art = **ATLAS** (measures at install) and **FFTW** ("wisdom": measure a plan, cache it). PureBLAS:
  **ger's `_GER_PANEL_NP`** (concurrent wide-store streams, opposite-signed per µarch, no formula) via
  `bench/calibrate.jl` (offline → Preference → frozen per-µarch `.so`) or `OncePerProcess` (lazy first-use
  auto-measure for end users, cached per process).

**The discriminator:** *does a datasheet number suffice?* Cache size is on the datasheet → analytical.
"How many concurrent 512-bit store streams this core sustains" is not → empirical. Prefer analytical when a
real formula exists (reproduce the measured-optimal on the fleet, then it extrapolates); fall to empirical
only when the effect is a *behavior*, not a *parameter*.

**Orthogonal axis — *when* / *where-stored*:** build-time→`const` (analytical, trim-safe) · offline→
Preference→frozen `.so` · first-use→`OncePerProcess` (Mode-2 end users) · install-time (ATLAS-style, N/A here).

**Anti-pattern — the *analytical heuristic*:** a binary decision from ONE detected parameter (e.g. gemvN's
`_vwidth==4 ? minner : old`). It generalizes by mechanism but is coarse — neither a real formula nor a
measurement. Acceptable only as a stopgap with a stated physical mechanism; the clean fix is a genuine
analytical formula, an empirical calibration, or a kernel that needs neither.

### ⚠ OPEN — ORPHANED KNOBS: 8 of the 23 Measured knobs have no calibrator (2026-10-16)

**A Measured knob with no calibrator is ORPHANED.** The tier says the optimum is not derivable and
"Wants a `tune!()` pin" (`docs/src/knobs.md:13`), but `tune!()` can only set a knob that
`bench/calibrate.jl`'s `KNOBS` writes. Eight do not appear there, so no `tune!()` run can ever
set them, and a second box has no automated path to its own value:

    sme_min          sme_min_exact  sme_panel_bytes sme_ger_groups
    sme_l1_groups    sme_rmw_groups symv_sme_min    strassen_base

Nearly all are SME, which is why this went unnoticed: the coprocessor exists on one family of parts,
so no second machine has yet disagreed. That is the reason the gap survived, not a reason it is sound.

**ORPHANED IS NOT PROVISIONAL — the two words name different faults and need different fixes.**
*Provisional* is already in use for a value whose SWEEP HAS A HOLE (`src/lapack/packed_chol.jl:42`:
"has NOT been measured between 8 and 32, and this value is provisional"). *Orphaned* is a value that
was measured completely and has no tooling to reproduce it elsewhere. `sme_inplace_njp` is BOTH, and
independently so: orphaned for lack of a calibrator, and provisional because square gemm at n = 384,
which sits at njp 24, is untested — fixing either does nothing for the other.

**THE REGISTRY CURRENTLY MISREPORTS THIS.** `test/knob_registry.jl:12` specifies the marker's `tune:`
field as the COST IN `tune!()`, so `ger_panel_np` reads `22 s`. The orphans put something else there —
`sme_inplace_njp` reads `_EXPINT[10]`, a probe sweep handle — and a reader sees a populated column and
concludes a tuning path exists. `test/tuner_tests.jl:160` asserts only `KNOBS ⊆ _TUNABLE_KEYS`; the
reverse direction is unchecked, which is how the orphans accumulated silently.

**Step 1 — make the registry honest (small, no measurement risk, fixes every orphan at once).** Require
`tune:` to hold either a calibrator cost or the literal `none`, with any sweep handle after it
(`tune: none — sweep via _EXPINT[10]`); report coverage in the tally line
(`23 Measured (15 calibrated · 8 orphaned)`); and assert the reverse direction, so every Measured knob
either appears in `KNOBS` or declares `tune: none`.

**Step 2 — adopt the orphans.** ✅ `sme_inplace_njp` is adopted as `calibrate_sme_inplace_njp`
(`bench/calibrate.jl`), declared in `_TUNABLE_KEYS`, and its marker now carries a real cost. It
measures the crossover by an independent route and pins nothing here: `njp*` spans 13.2 to 23.0 over
seventeen cold processes, and the grid is capped at the shipped value so every draw in that
range rounds back onto 16. The design is the template for the remaining eight:

- **Decomposition, not a search.** Time `P` (`_sme_pack_A!` alone), and the marginal cost of one column
  panel with packed strides `C` and with in-place strides `S`, each differenced between two `njp` values
  so the kernel's fixed streaming-entry cost cancels; then `njp* = P / (S - C)`. Five timings, ~2 s per
  process against `ger_panel_np`'s 22 s. `bench/probes/sme_inplace_njp_decompose.jl` already computes it.
  An end-to-end search over cuts does not fit `ab`/`decide`, because the answer is the largest cut that
  loses no gate shape — a constrained maximum, not an arm-versus-arm duel.
- **Do not decide inside one process.** The in-place arm's cost is DRAWN PER PROCESS and held for that
  process's life, so one process measures precisely but conditionally, and two disagree in sign.
  `tune!()` already runs `repeats = 3` fresh processes and pins only unanimous agreement, which is the
  guard; the calibrator returns its own process's verdict and nothing more.
- **Round to a coarse grid** — {8, 16, 24, 32} — or three continuous estimates never match and the knob
  can never pin.
- **Cap the grid at the shipped value when the knob carries a bound the calibrator does not measure.**
  A decomposition yields the crossover; this knob's value is the largest cut that loses no gate
  shape, and the two coincide only while the crossover happens to land below that bound. Uncapped, a
  draw above the midpoint between two cells pins a cut the sweep never measured — 5 of the 17
  draws exceed it and propose 24, and `gemm 384` at `njp 24` was then the untested cell. Capped,
  the calibrator can only lower the cut, which is the direction its evidence supports. The cell has
  since been measured (below) and does not lose; the cap stands anyway, because what it enforces is
  that the calibrator cannot pin ahead of the sweep.

### ✅ MEASURED — A CUT OF 24 COSTS `gemm 384` NOTHING (2026-10-17)

`gemm 384` sits at `njp = 24` exactly, so it was the only gate shape between the shipped cut of 16 and
the first cut measured to lose (32, where `gemm 512` reads 1.078). Ratios against a residency-only
base, lower is faster:

| shape | cut 16 | cut 24 | cut 32 |
|---|---|---|---|
| gemm 384 (njp 24) | 0.9960 ± 0.0051 | 1.0023 ± 0.0070 | 0.9957 ± 0.0063 |
| gemm 256 (njp 16) | 1.0063 ± 0.0215 | 0.9968 ± 0.0218 | 0.9934 ± 0.0216 |
| syrk 384 | 0.9112 ± 0.0010 | 0.9097 ± 0.0011 | 0.9112 ± 0.0012 |

The null is ROUTED, not a dead knob: `_sme_inplace_a`'s own witness `_EXPINT[11]` reads 0 for
`gemm 384` at cut 16 and 24 at cut 24, so the branch genuinely changes which way A is read. The block
is 384x384 against a residency cap of 32768 elements, so residency does not admit it either — the njp
test is what decides. The geometry explains the result: `lda = 384` spreads the columns over 16 L1
sets against 4 at n = 512 and 2 at n = 1024, and in-place cost is a step function of that count, so
the most benign geometry is where admitting a panel costs least.

Raising the shipped cut to 24 is therefore SAFE and buys nothing measurable, so 16 stands. The same
witness shows `gemm 512` still declines at cut 24, so 24 would admit 384 and no worse shape.
- **Measure at a stride spanning FOUR L1 sets** (`lda = n = 512`), the geometry the square gate shapes
  have, and take the block from `_sme_blocks` rather than a held 64x2048. A one-set stride must not be
  measured: that case is derived as `>> 1` off the detected `_L1_WAY_BYTES`.
- **Clamp the ceiling by derivation, not measurement.** The cut must stay strictly below the smallest
  `njp` among the gate shapes that lose when it reaches their own panel count, and `_sme_blocks` gives
  those counts.
- **Decline** when there is no live SME build (`!_SME_F64` or `_SME_ENTRY[] == C_NULL`), when `S <= C`
  (no crossover exists), or when the chosen stride is one-set — the shape `calibrate_gemm_mt_work` uses
  for a knob it cannot measure.

**The cost that lands on everything else:** `_TUNE_NKNOBS` (`src/cpuinfo.jl:914`) is the Bonferroni
denominator splitting `_TUNE_ALPHA`, so every knob that gains a calibrator raises `_TUNE_ROUNDS` for
every duel in the tuner. Adopting orphans makes calibration slower by design.

**Accepted risk:** at `lda = 2048, n = 256` the effect was close to a coin flip (8 of 15 rounds), so a
calibrator may straddle a grid boundary and decline forever. Declining is the correct outcome, but then
the work buys reporting rather than a pin.

### ✅ FIXED — TWO CALIBRATORS NAMED A DIFFERENT WINNER EACH PROCESS (2026-10-17)

Both are reproducible over six cold draws now. The fixes are in `decide` and in the window fit's
per-size classifier, and both amount to applying a bar that already existed somewhere else.

`decide` gained `:unresolved`. Clearing both bars against the incumbent was never enough: several
candidates can clear them while being indistinguishable FROM EACH OTHER, and the largest median then
names whichever drew high. An intermediate attempt ranked the tied set by LOWER bound instead and is
recorded here because it looked principled and failed: `potrf_upper_direct_max` read 12, 12, 8, 8, 8,
8 across six draws, the two lower bounds sitting 0.001 apart, and the tied set's own boundary moved
too (in one draw candidate 16's `hi` fell 0.0003 below the leader's `lo`). No statistic from the
measurement can order that band. So the verdict is now `:unresolved` when the leader is not separated
from every rival, which is a DIFFERENT result from `:tie` — the incumbent lost, and that is a finding
about the in-code default rather than something to pin. Six draws, same verdict.

**The finding it reports is that `_NVREG` cannot separate two ISA classes that want opposite values.**
`_at_potrf_udirect(hw) = hw.nvreg >= 32 ? 20 : 12` (`src/cpuinfo.jl:567`) is a register-capacity
criterion, and the fleet table above it resolves 20 on both 32-register x86 boxes with a CI excluding
1.0 — Zen4 +6.8%, Zen5 +8.2% — while the 16-register box would lose 5.4% at 20. This part reports
`_NVREG = 32`, so the predicate selects 20, and 8, 12 and 16 all BEAT it here in 6 of 6 draws by 3 to
9 percent. The predicate is not wrong about the fleet it was validated on: AVX-512 and NEON/SME both
answer 32 and want the opposite cutoff, so no VALUE fixes this. It wants a third arm or a different
physical criterion — req#8(b) working as written and then meeting a µarch class the fleet does not
contain.

**The x86 control rules out a general regression.** A fault in the upper-direct path would read the
same from one box, so the candidate set was re-run on a frequency-locked Zen4 (AVX-512, `nvreg = 32`,
verified 3501 MHz), six cold processes, incumbent 20 normalised to 1.0000 and higher better:

| draw | 8 | 12 | 16 | 24 |
|---|---|---|---|---|
| 1 | 0.9328 | 0.9647 | 0.9798 | 0.9728 |
| 2 | 0.9512 | 0.9798 | 0.9951 | 0.9863 |
| 3 | 0.9473 | 0.9769 | 0.9931 | 0.9769 |
| 4 | 0.9644 | 0.9807 | 0.9908 | 1.0026 |
| 5 | 0.9381 | 0.9479 | 0.9747 | 0.9960 |
| 6 | 0.9535 | 0.9809 | 0.9958 | 0.9867 |

No candidate beats 20 in any draw; the one figure above unity carries [0.9556, 1.0456] and is a tie.
Both boxes report `nvreg = 32` and resolve opposite cutoffs, so the criterion — not the value — is
what needs replacing. That also reproduces the fleet table's Zen4 row from the other side, at a
smaller magnitude (12 reads 1.9-5.2% worse than 20 here against the table's 20 at +6.8% over 12),
which the differing normalisation and this tree's in-place-A read both bear on.

**The trim build pins 12, and the reasoning behind that pin predicts this result.**
`juliac/build.jl:120-126` justifies it: `potrf_64_` is `@ccallable`, so an unpinned `.so` ships an
on-host benchmark whose first call times two Cholesky variants and picks from momentary machine state.
The value sits BELOW the smallest measured crossover — ≈14-16 real and ≈22 complex
(`bench/probes/potrf_upper_cross.jl`) — because one binary must be safe on every host, and because a
box whose vector kernel is relatively faster moves the crossover DOWN, where being early costs only
the tiny-n win while being late regresses n=16+. This part is that box, and 8, 12 and 16 all beating
20 here IS the crossover sitting below 20, which that reasoning anticipates.

So the two modes resolving differently on one machine is INTENDED, not a defect to remove: the `.so`
is a portable single binary that accepts losing the tiny-n win, and the in-Julia path derives per
host. A replacement for the `nvreg` criterion does not make the pin unnecessary either — a
`@ccallable` entry cannot run an on-host benchmark however good the criterion becomes.

The window fit's per-size classifier gained the `DELTA` margin. It tested only `r.lo > 1.0` or
`r.hi < 1.0`, so a 0.14 percent effect with a tight interval counted as a win and the fitted window
flipped with it (mode 1 with `amin = 40960 KiB` one run, mode 0 the next). `decide` has always
required BOTH a CI excluding 1.0 and a margin over `DELTA`; this classifier simply omitted the second.
Six draws now agree on mode 0.

### ⚠ OPEN — THE ORPHANED KNOBS NEED A RUNTIME HOOK BEFORE THEY NEED A CALIBRATOR (2026-10-17)

A calibrator reaches a knob by one of exactly two routes, and knowing which applies is what decides
whether adopting an orphan is `bench/` work or `src/` work.

- **A runtime override hook**, so the arms can be switched inside one process: `_FKR_<key>` for
  `potrf_upper_direct_max`, `sytrf_cmult`, `gbtrf_cmult`, `ger_panel_np` and `strassen_base`, a
  `_<KEY>_REF[]` cell for `gemvt_pf`, `trmv_fused_min` and `gemvt_perscan`, `_EXPINT[10]` for
  `sme_inplace_njp`. Eight of the ten calibrated knobs take this route.
- **A decomposition** that measures the physical quantity the knob trades off, needing no hook at all:
  `gemm_mt_work` times the fork-join round trip and applies the shipped formula to it, and
  `sme_inplace_njp` times the pack against one column panel either way.

**Seven of the eight orphans have NEITHER.** Only `strassen_base` carries a hook, and it is blocked
for an unrelated reason its own marker states (the split-efficiency curve has no knee). So "adopt the
orphans" is mostly a request to add override hooks to shipped code, one knob at a time, and writing
calibrators first would be building on nothing.

Worse for three of them: `sme_l1_groups`, `sme_rmw_groups` and `sme_ger_groups` are consumed at
PRECOMPILE time, not merely read at runtime — `_SME_DOT_IR = _sme_l1_ir(_SME_L1_G, :dot)` builds LLVM
IR spliced into a `Base.llvmcall`, which needs a compile-time constant. `bench/probes/l1_za_groups.jl`
sweeps them by `@eval`-ing one kernel per group count, which measures the MICROKERNEL and not the
knob's effect through the public path. A hook for these is a function-pointer table over pre-built
group kernels, not a mutable cell.

**The four that are adoptable without touching `src/`:** `sme_dot_min`, `sme_asum_min`, `sme_axpy_min`
and `sme_scal_min` are crossovers between two code paths that are each separately callable, so the
decomposition route applies — time both paths across candidate `n` and report where they cross, as
the `sme_inplace_njp` calibrator does for the pack. ✅ **ADOPTED** — the decomposition is written, run
(see below) and wired into `bench/calibrate.jl` as `calibrate_sme_dot_min` and its three siblings, each
declared in `_TUNABLE_KEYS`. They add no member to the Bonferroni family: a decomposition measures the
physical crossing rather than dueling candidates, so `_TUNE_NKNOBS` stays 12.

### ✅ MEASURED — THE FOUR SME LEVEL-1 FLOORS ARE FOUR DIFFERENT CROSSINGS (2026-10-17)

All four shipped 65536 on the claim that the crossing "is a property of the ZA route rather than of
any one operation". Measured with both kernels called directly — so no row depends on where a floor
sits — that claim is false and three floors admitted a kernel that LOSES. Cold, `evals=1`, median,
three draws agreeing to 0.06; gain = displaced kernel / ZA, so above 1 the ZA route is right:

```
n         8192  16384  32768  65536  131072  262144  524288  976000
dot       0.54   0.72   0.83   1.63    3.08    3.90    1.64    1.44
asum      0.30   0.46   0.61   0.70    1.12    1.32    1.51    1.42
scal      0.30   0.51   0.68   0.85    0.87    1.18    2.19    2.02
axpy      0.43   0.60   0.75   0.93    1.67    2.50    1.90    1.58
```

Defaults corrected to the measured crossings: `dot` 65536 (unchanged), `asum` **131072**, `axpy`
**131072**, `scal` **262144**. At the old floor `asum` was taking a route **41% slower** than the one
it displaced. ⛔ **THE ORDERING HAS NO KNOWN PREDICTOR, and stream count is NOT it** — `dot` and `scal`
each move two streams and their floors sit four times apart, while `asum` at one stream and `axpy` at
three land on the same 131072. Four constants rather than one shared cut is the measured fact; no
model stands behind it. Routing re-verified per operation against its own call counter.

⚠ **A FLOOR-GATED MEASUREMENT COULD NOT HAVE FOUND THIS.** The previous probe timed the PUBLIC entry
against the displaced kernel, and the entry takes ZA only at or above its floor, so every sub-floor
row compared the same kernel against itself — and nothing in the output said so. A knob cannot be
calibrated by an instrument the knob steers.

⛔ **GATE RATIO UNMEASURED** (req#9): these are kernel-against-kernel ratios, not PB against a
reference. Raising a floor is conservative — it restores the kernel SME displaced, so it cannot fall
below the pre-SME baseline — but that is an argument, not a number.

### ✅ FIXED — THE SIDE-R SOLVE HAD TWO ROUTE DEFECTS (2026-10-17)

`_trsm_right!` carried a fused substitution leaf (`_trsm_rl_split_f64!`, the kernel `potrf`'s panel
solve uses) that **only the lower triangle could reach**, and it took that leaf even at the widths
where the recursion's trailing products are stronger.

**Defect 1 — an upper triangle is the same leaf with the coefficients transposed.** `Λ = Aᵀ` is lower
whenever A is upper, so `X·A = B` is `X·Λᵀ = B` and `X·Aᵀ = B` is `X·Λ = B`: each upper case is the
lower case carrying the opposite transpose flag, for one O(k²) triangle copy the lower non-transpose
arm already paid under the same amortization test. The alternative is the recursion, whose trailing
products only reach the SME route above `2·_SME_MR` — at m=5000, k=50 it issues ZERO SME products
while a standalone product on the same operand shape sustains 250 GF/s.

**Defect 2 — the leaf must decline where the recursion's products are EXACT SME tiles.** Leaf time /
recursion time, both triangles, m from k to 40·k:

```
k              50      100      128      200      400      512
leaf/recursion  0.60-0.94  0.63-0.81  1.12-1.56  0.68-0.78  0.75-0.84  1.07-1.37
```

`_sme_tile_ok`'s exact arm admits a tile from `2·_SME_MR` when both extents are whole `_SME_MR`
blocks, while a ragged tile of the same size is slower than the NEON path and waits for
`_SME_MIN_EXACT`. The split is `k ÷ 2`, so the modulus is `2·_SME_MR` — which is why k=400 is
divisible by `_SME_MR` and still ragged at its split.

Result, one thread, median: tall-narrow upper **1.26-1.66x**, 512 square **1.45x** upper and **1.56x**
lower, k=128 m=5120 **2.71x**, `potrf` lower **1.09-1.22x** at n=256..2048. No cell of a 60-cell map
regresses. Worst residual 2.9e-15 over 8 triangle/transpose/diagonal combinations × 12 widths × 7
heights, plus views.

⛔ **An m/k aspect-ratio rule was the first hypothesis and the map falsified it** — m/k over 1..40
changes nothing, only `k` does. ⛔ **Widening `_trsm_base` so a narrow triangle is inverted whole is
also falsified**: +24% at 64 and +89% at 128, with residuals identical at all five swept widths.

⚠ `potrf` UPPER is on side **L** and a side-L control at six panel shapes measures identical with and
without the change (0.1-0.8%), so an 11% cross-session potrf-upper difference is NOT attributable
here. ⚠⚠ **A `git stash` in a live Revise session KILLED THE SME ENTRY** — zero SME calls everywhere,
still zero after `git stash pop`, and a potrf A/B that read as a 4x win which was really SME-on
against SME-off. An A/B across a stash needs a session restart per arm and a re-asserted witness.

### ✅ SUPERSEDED — the pre-`:unresolved` reading of the two unstable calibrators (2026-10-17)

`✅ FIXED — TWO CALIBRATORS NAMED A DIFFERENT WINNER EACH PROCESS` is the current section; it is not
the one directly above this line. This is kept for its two run tables; its conclusion that a tie-break
among the survivors would settle `potrf_upper_direct_max` is the reading `:unresolved` replaced, and no
statistic from that measurement can order the band.

Two of the nine existing calibrators return a different verdict on consecutive runs of
`tune!(dryrun = true)` on an idle box. Neither is a noise problem: both adjudicate a margin their own
evidence does not separate, so `tune!()`'s unanimity discards a real win rather than a false one.

**`potrf_upper_direct_max` — no tie-break among candidates that all beat the incumbent.** Higher is
better; the incumbent is 20.

```
run 1:   8  1.0741 [1.0598, 1.0909]    12  1.0776 [1.0517, 1.0909]   ⇒ WINNER 12
run 2:   8  1.0756 [1.0444, 1.0756]    12  1.0677 [1.0364, 1.0923]   ⇒ WINNER 8
```

Both candidates clear 1.0 decisively, so a pin IS justified — about 7%, the largest unclaimed win in
the tuner. But their intervals overlap almost entirely, and the winner is the larger point estimate
with no test that the top two differ from EACH OTHER. Three processes therefore split 8-vs-12 and pin
nothing. `decide` compares each candidate against the incumbent; what is missing is a second round
among the survivors, or a rule that collapses a tied set to its most conservative member.

**`gemvt_percol_window` — fits a window from margins below the adjudicable floor.** Its per-size A/B
flips which size wins, so the fitted window flips with it: run 1 took `n = 4096` at `1.0014
[1.0002, 1.0028]` and emitted `amin = 40960 KiB, xmax = 64 KiB, mode = 1`; run 2 took `n = 512` the
other way at `0.9996 [0.9992, 0.9999]` and concluded mode 0. Those are 0.14% and 0.04% effects.
Req#1 fixes the gate at two significant digits because per-cell drift on this fleet runs 1-6%, so
`1.0014` rounds to `1.0` and is a TIE by the project's own criterion. The window fit needs the same
rounding applied to its per-size verdicts before a size is allowed to be a "win".

**Stable across both runs**, for contrast: `sytrf_cmult` named 2 twice, and `gemv_mr`,
`ger_panel_np`, `gemvt_pf`, `trmv_fused_min` and `gbtrf_cmult` each returned no pin twice.

### THE CONTENTION GUARDS ARE INERT ON APPLE SILICON, AND THAT IS THE RIGHT STATE (2026-10-17)

`contention()` (`bench/tune_harness.jl:105`) and `_wait_idle()` (`src/tune.jl:128`) both read
`/proc/loadavg`, which does not exist on macOS: the first catches to `0.0` and never refuses, the
second returns at once and never waits. `Sys.loadavg()` would restore the reading, and must NOT be
substituted, because the load average does not measure CPU contention on this platform — this box
reads 1.37 against a `MAXLOAD` of 1.5 while `top` reports 97.1% idle, the figure coming from the
desktop compositor rather than from work. A naive swap converts a guard that never fires into one
that refuses to tune an idle machine.

The instability above is the evidence that matters: it was measured at 97% idle, so a contention guard
would have passed it either way. What protects a pin is structural and platform-independent —
`with_anchor`'s drift refusal, `decide`'s interval, and unanimity across fresh processes. Note also
that `_wait_idle` exists only to stop `contention()` refusing run 2, so with the first inert the
second has nothing to prevent.

The real unguarded variable here is frequency: `tune!()` prints `freq: no cpufreq — unchecked` on this
part, there is no Apple-silicon equivalent of `bench/fleet_freqlock.sh lock`, and `stabilise!` burning
the boost window is the whole of the mitigation.

## M1 — BLAS Level 1 vertical slice (✅ COMPLETE — history below)

Goal: prove the whole pipeline cheaply on bandwidth-bound BLAS-1 (no GEMM perf risk, no Fortran
char/string ABI). All four element types via generic `T<:Number` kernels.

Done & verified (426/426 tests passing as of 2026-06-28):
- [x] Package scaffold mirroring PureFFT (Project.toml, MIT, .gitignore).
- [x] Low-level kernels `(n,…,inc)`: copy, swap, scal, axpy, dot/dotu/dotc, nrm2 (lassq scaled),
      asum, iamax — generic scalar + SIMD.jl fast path (real, unit-stride, dense).
- [x] SIMD width auto-detected (CpuId `simdbytes`), const-folded/trim-safe, Preferences override.
- [x] Mode 2 native API (`SIMDBackend` + bare API) — AD-traceable (ForwardDiff verified).
- [x] TypeContracts `AbstractBLAS1` interface.
- [x] `@ccallable` ILP64 ABI symbols (cabi.jl) for all safe-return ops (void/real/int, s/d/c/z).
- [x] `lbt.jl` activate/deactivate.
- [x] ReTestItems suite: correctness vs OpenBLAS (s/d/c/z, contiguous + strided + empty), native
      API, AD smoke, StrictMode dogfood (typestable/noalloc/trim-safe).

- [x] `juliac/build.jl` → `libpureblas.so` (juliac --trim=safe --compile-ccallable, ~2.1 MB);
      all 30 BLAS-1 ILP64 symbols exported (verified `nm -D`).
- [x] Mode-1 validation from a **non-Julia (C) host** (`juliac/ctest.c`): dlopen + call
      daxpy_64_/dnrm2_64_ → correct results. The .so self-inits its embedded Julia runtime.

- [x] TrimCheck `@validate` on the 9 `@ccallable` entry points (test/trim_tests.jl) — all trim-safe.
- [x] README, DocumenterVitepress docs (Home/Guide/Design), CI.yml + docs.yml.
- [x] **Performance gate MET** (`bench/bench_level1.jl`, Float64, single-thread, interleaved/
      drift-robust, Zen4/Zen4, core-pinned): **0/24 op×size below 0.96×, min 0.977×, geomean
      1.41×** over n ∈ {1e3,1e4,1e5,1e6}. nrm2 4–8× (OpenBLAS dnrm2 is the slow scaled algo);
      scal/copy/asum ≥ parity; axpy/dot at parity. Implementation: reductions use 4 accumulators
      (latency-bound otherwise); elementwise kernels 4-way unrolled; nrm2 = SIMD sum-of-squares with
      scaled-lassq fallback on overflow/underflow.
- [x] Re-run the gate per-machine on the fleet — **DONE for all 3 AMD boxes** (Zen3/AVX2 Zen3, Zen4/
      AVX-512 Zen4, Zen5/native-AVX-512 Zen5); boost-locked certification in "Fleet-gate
      certification" below. (Future M5 ARM box not yet acquired.)
  - **Zen3 (Ryzen 9 5900X, native AVX2, W=4) — measured 2026-07-02:** CORRECTNESS ✅ full
    suite **7213/7213** (native AVX2 — the real-hardware confirmation of the fallback path, incl. the
    symv NB≤W kernel). PERFORMANCE ❌ below gate on L3/LAPACK: L1 mostly PASS (iamax 0.81 FAIL), L2
    PASS except gemvN 0.80 / gbmvN 0.62, **all L3 FAIL (gemm 0.63, symm 0.58, syrk 0.59, syr2k 0.65,
    trmm 0.64, trsm 0.64)**, all LAPACK FAIL (potrf 0.61, geqrf 0.82, getrf 0.68, gesvd 0.86).
    **ROOT CAUSE (grounded, not guessed):** the gemm microkernel tile is `_MR=2 × _NR=8 = 16 vector
    accumulators` — sized for AVX-512's 32 registers; on AVX2's **16 ymm** it spills accumulators to
    stack every FMA. All L3/LAPACK build on gemm ⇒ the whole stack inherits it. **Fix = an
    architecture-adaptive tile, then per-op threshold retune** — a Zen3 tuning campaign analogous to
    the Zen4 small-n one. Baseline cache: `bench/plots_data_Zen3.txt` on Zen3. Per-machine gate
    (unpinned; cpufreq pin needs sudo on Zen3).
    - **PROGRESS (2026-07-02, commit 8706372) — gemm GATES on Zen3.** Made the gemm tile (`_MR/_NR`)
      and unpacked-crossover (`_GEMM_UNPACK_MAX`) width-adaptive + Preferences-overridable
      (`gemm_mr/gemm_nr/gemm_unpack_max` — the fleet calibration knob). Swept on Zen3:
      **W=4 -> MR=3,NR=4 (12 accs, fits 16 ymm), unpack<=128**; W=8 unchanged (MR=2,NR=8,unpack<=448,
      Zen4 suite bit-identical). gemm worst **0.63->0.99**, geomean 1.18, gates every n=8..2048.
      Lifted **geqrf/gesvd/iamax -> PASS**, symm 0.58->0.90, getrf 0.68->0.87. Full suite 7213/7213 on
      BOTH Zen3 (AVX2) and Zen4 (AVX-512). Microkernels were already `Val{MR,NR}`-parameterized;
      only driver consts changed.
    - **PROGRESS (2026-07-02, commit d1a748a) — syrk/syr2k/trmm structural fix (large-n gates).**
      Root found: the unified single-pack (syrk/syr2k/trmm) needs mr=nr=W (MR=1) → exactly W
      accumulators; on AVX2 that's 4 = latency-STARVED (opposite of gemm's spilling). Fixed:
      `_unified_ok` now requires W>=8, so W=4 routes to the multi-pack `_trgemm_packed!` with the wider
      `_MR×_NR`=12-acc tile. **syrk 0.57→geomean 0.98, syr2k 0.55→0.82, trmm 0.59→1.10** — all large-n
      (n≥256) gate. W=8 unchanged (unified still on; Zen4 7213/7213). `_SYRK_DBASE` made
      Preferences-overridable.
    - **REMAINING Zen3 gaps:** **small-n (n≤128) syrk/syr2k** — recursion path: n=32 ~0.79, n=128 ~0.82
      (the gemm-into-temp diagonal base wastes 2× flops; `syrk_dbase` swept 8..48, does NOT gate → needs
      a dedicated small-n triangular kernel, like the Zen4 small-n campaign built per op). trsm
      0.68 (small-n n≤256; large-n gates), symm 0.90, potrf 0.67, getrf 0.88 (potrf/getrf follow once syrk
      small-n + trsm small-n gate). L2 gemvN / gbmvN **now done** (phase 1, see below). This is the Zen3
      analogue of the Zen4 small-n grind — a multi-op campaign.
    - **UPDATE 2026-07-04 (autonomous) — re-measured Zen3 (AVX2, boost OFF) + syrk/syr2k FIXED.** The
      2026-07-02 numbers above were partly stale (many lifted by the width-adaptive gemm/L3 landings +
      the const-dispatch workspace). CURRENT measured small-n gate state (bench/smalln_probe.jl, taskset
      -c 8): trmm ALL gate (1.06–1.25); getrf ALL gate; syr2k n≤128 gate. **syrk n=64/128/256 (0.83/0.94/
      0.94) + syr2k n=256 (0.92) were still LOW → NOW FIXED** (commit 947336d): the single-product tri
      multi-pack `_trgemm_packed!` used the gemm row-tile MR=3 (mr=12); at n not divisible by 12 the last
      row-panel is zero-padded → wasted flops. Width-adaptive `_tri_mr(T)=W==4 ? 2 : _MR` (mr=8 divides
      64/96/128/192/256, 8 accs ample ILP) → syrk/syr2k gate the WHOLE AVX2 range (MR2 ≥ MR3 at every
      n=64..2048, exact correctness, no large-n regression; AVX-512 bit-identical). Knob "syrk_mr".
      **DISPROVEN this round (don't re-try): power-of-2 leading-dim padding of A/C for small-n syrk — made
      it WORSE** (the gap was mr-divisibility, not ld-thrash; verified by the n%12==0 sizes 48/96/192
      already gating). **STILL OPEN on AVX2 (the real remaining grind):** trsm n=32/64 (**0.787** — the
      `_trsm_dense_L!` per-column rank-1 base: serial dependency + shrinking vector length, hard to beat
      OB small-n); potrf n=128/256 (**~0.87** — its faer base kernel's fused syrk is a 3×4=12-acc tile
      sized for AVX-512; the Zen3 analogue of the syrk fix likely applies but the kernel is in lapack.jl
      and more involved). trsm large-n + potrf n≥512 gate. NEXT: trsm dense-base and/or faer-potrf base
      register-blocking for W=4. **DISPROVEN-by-measurement this session (don't re-try):** (a) routing
      small-n narrow-B trsm through the invL+gemm base instead of `_trsm_dense_L!` — invL is FAR worse on
      AVX2 (k=32 nrhs=32: dense 0.855 vs invL 0.495; dense is already the better base — the rank-1 dense
      solve IS the ceiling, the gap is the serial-dependency/shrinking-vector nature). (b) guarding the
      faer `_syrk_lower_f64!` MR=3 (12-acc) block to W≥8 so AVX2 starts at MR=2 — did NOT help potrf
      (n=128 0.873→0.853, n=256 ~same), so MR=3 register pressure is NOT the potrf limiter; the bottleneck
      is elsewhere in the faer base (`_chol_base_f64!` left-looking panel or `_trsm_right_lower_f64!`, both
      also 3·W-unrolled) — needs per-kernel decomposition, not a blanket tile change.
    - **UPDATE 2026-07-04 (session 2) — gemvN mid-band FIXED + residual triage (commit 676582e).**
      Decomposed every remaining AVX2 gate FAIL to per-size on Zen3 (boost off):
      - **gemvN — FIXED** the mid-band (n=128..768 sat ~0.90-0.94). Root cause: `_GEMV_MR=4`
        accumulators half-fed Zen3's two FMA units (~5-cyc latency wants ~10 independent chains) while
        A is still cache/L3-resident → FMA-latency-bound, not bandwidth. Two width-conditional consts
        (AVX2 only; AVX-512 verified bit-identical, W=8→MR=4/RB=448): `_GEMV_MR 4→8` (8 accs feed both
        FMA ports, 10/16 ymm, no spill; MR=10/12 spill+regress), `_GEMVN_RB 192→64` (with MR=8 the
        sequential-streaming panel path beats strided row-block for all n≥96, so route mid-n to it;
        row-block only wins n≤64 where panel's m<mr all-masked tail dominates). Zen3 real public gemvN
        median: n=64 1.09→1.44, **128 0.91→0.98, 256 0.91→1.04**, 512 0.92→0.94, 1024 0.98→1.03,
        2048 1.03→1.07. Correctness nfail=0 over m,n∈{1..513}×{1..512}, s/d, α≠1, β≠0. **ONLY n=512
        remains** (0.93 median, min 0.91/max 0.97 — L3-bandwidth ceiling, A=2MB; a single-size ceiling
        like zgemm's registers / potrf's serial dep).
      - **iamax — NOT a real fail (measurement noise).** Cached plots showed n=3000 0.912; re-measured
        median 0.994 with ±40% per-round variance (min 0.55/max 1.3) — alignment-sensitive reduction,
        at parity in expectation. Kernel is fine; the plots.jl median-of-20 fabricates the red.
      - **DISPROVEN this session (don't re-try):** (a) **symm n=256 (0.944) via smaller kc** — the
        n=256 all-straddle-pack (kc=256=n → every M-block crosses the diagonal → 100% `_pack_A_sym!`)
        is NOT the bottleneck; kc-parameterized reimpl showed KC 256/192/128 all ~0.93 at n=256, KC≤96
        WORSE. Gap is inherent packed-gemm efficiency at that shape, no clean lever. (b) **gemvN n=512
        via α==1 fast path** (`Val{A1}` skipping the per-column `av*` broadcast-multiply) — built +
        verified correct, but n=512 unmoved (0.936→0.93; the "0.975" leaner-probe reading was a lucky
        median). Only helped already-passing n=64. Reverted (dead-purpose complexity). (c) **gemvN n=512
        via software prefetch** (llvmcall `@llvm.prefetch`) — naive per-inner-iteration placement tanked
        it to ~0.58; prefetch is non-portable + fiddle-tuned, not worth it for one borderline size.
      - **trmm n=8 (0.842) — public-wrapper dispatch overhead, not the kernel.** `_trmm_small!` called
        directly at k=8 = 0.999; the `trmm!`→`_trmm!`→`_trmm_left!` chain adds ~16% on a ~50ns 8×8 op.
        Tiny corner; not chased (would need a tiny-k fast-path in the public entry).
    - **potrf AVX2 decomposition (2026-07-04, session 2) — already well-tuned; no fruit found; TARGET IS
      HASWELL not Zen3.** Full sub-kernel decomposition on Zen3: the trailing update `syrk!`
      **beats** OpenBLAS (128=1.03, 256=1.04), panel `trsm!` fine (0.95), faer base-64 excellent (1.30).
      The gap is the **faer path at n=128 = 0.87** (potrf n=128 IS that path), which degrades from base-64's
      1.30 because `_chol_rl(128)` splits into bs=64 blocks adding the fused trsm/syrk. **DISPROVEN levers
      (don't re-try):** (a) `_CHOL_FAER_BASE` crossover sweep — 128 (current) is optimal; 64/96 make n=256
      WORSE (0.79). (b) raising `_CHOL_THRESHOLD` so n=128 uses the monolithic `_chol_base_f64!` directly —
      the base kernel is **L1-bound** (base@64=1.30 fits 32KB L1 exactly; base@128=0.53 thrashes L1), so
      thresh=64 is already optimal, not arbitrary. Residual ~0.83–0.91 is the intrinsic serial small-n
      Cholesky vs a strong OpenBLAS-on-Zen3 — no single sub-kernel to fix. **Key caveat:** this is all vs
      *OpenBLAS-on-Zen3*. The user's deployment target is **Haswell** (also AVX2), where OpenBLAS/MKL kernel
      quality differs; the faer approach hit ~1.8× on **Zen5-AVX2** (likely OpenBLAS under-tuned there), so
      the Haswell outcome is genuinely **unmeasurable without a Haswell box** and hinges on OpenBLAS/MKL-
      Haswell. Side experiment: BlazingPorts `cholesky_llt!` as-is is NOT faster (equal on AVX-512, slower
      on AVX2 — PureBLAS is its tuned descendant). Bench infra: `plots.jl bench mkl` added for the eventual
      real-Haswell vs-MKL run; docs `performance.md` has a footnoted **Haswell\*** column (AVX2 proxy).
    - **Haswell static tuning via `llvm-mca` (2026-07-04, session 2) — one lever landed, auto-detected.**
      Workflow (reusable): `julia -C haswell` → `code_native` the kernel → `llvm-mca -mcpu=haswell` (already
      on Zen3 at `/usr/lib/llvm-20/bin`). Findings on the potrf kernels: **syrk 12-acc tile is throughput-
      optimal** on Haswell (6 cyc/iter = 12 FMA/2 units); **trsm diagonal** is inherently serial (unfixable);
      **chol_base k-reduction was latency-bound** (10 vs 4 cyc/iter — only 3 accumulators, each 2 serial FMAs
      after LLVM's ×2 unroll; Haswell's narrow OOO can't hide the 5-cyc FMA chain). **LANDED:** split each
      row-block's k-reduction into even/odd partials → 6 independent chains → llvm-mca 10→5 cyc/iter. It only
      helps Haswell: Zen3/Zen4's wider OOO already hid the chain (measured slight regression), so it's keyed
      on `_INTEL_AVX2` (cpuinfo.jl: Intel && AVX2 && !AVX512F, const-folded) via `_CHOL_BASE_SPLIT`
      (@load_preference override `chol_base_split`). Auto-on when built on Haswell, auto-off on Zen/AVX-512
      (bit-exact faer path preserved there). Reassociates the reduction (loses faer bit-exactness on the split
      path, stays OpenBLAS-correct ~1e-14). Payoff marginal (base runs only at n≤64) and **static-only —
      unvalidated on real Haswell**; flip `chol_base_split` off if a real run shows it doesn't help.
    - **potrf AVX2 po2-stride GATE CLOSED (2026-07-05) — fused `@inline` panel driver, BEATS OpenBLAS.**
      `_chol_panel_f64!` (lapack.jl) replaces the whole-pad on AVX2 for po2 strides n>128: per NB=128
      block, factor the diag in a conflict-free D scratch, solve the panel INTO a conflict-free T via a
      split-ld faer trsm whose FIRST TOUCH reads po2 A21 (copy-in fused away), trailing update reads T
      (@inline split syrk when T ≤ L2/2, packed syrk! reading T above), single streaming writeback T→A21.
      **Zen3 (BenchmarkTools, boost off, taskset): PB/OB = 256 1.08 · 512 1.06–1.07 · 1024 1.04–1.05 ·
      2048 1.03–1.04** (was 0.92/0.95/0.96/0.97 whole-pad; nopad ceiling 0.99–1.01 — the driver beats it
      because the composition is better, not just the stride fix). Decisive lever (per-stage decomposition):
      the MR=1×4 trsm gemm-pass was load-port-bound (25% slower than packed trsm!); upgrading it to the
      **MR=3×NC=4 12-accumulator tile** (7 loads/12 FMAs) made the split trsm FASTER than packed trsm!
      (318 vs 411 µs @512). AVX-512 + non-po2 + n≤128 untouched. Bit-reproducible, relerr ≤4e-16 at
      n∈{129,200,256,384,512,1000,1024,2048} po2 parent strides, 0-alloc steady state, suite green both
      boxes. Fusion verified: `@code_llvm` shows the split kernels fully inlined (387 fmuladd.v4f64 in the
      driver body; native 558 vfnmadd). kb `pureblas-cholesky.md` has the full stage decomposition.
    - **DISPROVEN (2026-07-02, do NOT re-try): unpacked triangular small-n syrk.** Built
      `_microkernel_unpacked_u!` + `_syrk_unpacked!` (compute the triangle directly from column-major A,
      no packing, no 2× waste) and routed small-n W<8 real trans='N' to it. **Measured WORSE:** n=8
      1.26→0.58, n=32 0.79→0.59, n=128 0.82→0.65. Reason: at small n most tiles straddle the diagonal →
      *masked* triangular stores, which cost far more than the clean full-tile stores that make unpacked
      *gemm* fast. Correct (validated vs A·Aᵀ, all n/uplo/α) but slower than recursion → reverted. The
      recursion (which leans on our fast tiny gemm for the base) remains the best small-n path (~0.82).
    - **NEXT PHASES (planned 2026-07-02, in priority order):**
      1. **Independent Zen3 ops — DONE for gemvN + gbmvN (2026-07-02); trsm already optimal.** Reused the
         width-adaptive-default playbook (W=8 default = old value → bit-identical; W=4 default = measured).
         - **gbmvN GATES (0.62 → geomean ~1.08, every gate size ≥1.00).** Root cause (measured, not guessed):
           the masked convolution kernel wins big on W=8 (band 33 → 1.32) but LOSES to per-column axpy on
           AVX2 above band ~17 (band 33 conv 0.62–0.74 vs axpy 1.07–1.10). The conv↔axpy crossover is
           band-based and stable across n=256…4096 (NOT an AB-cache effect — axpy wins at n=64 too; and NOT
           latency — adding partial accumulators made it *worse*, both hypotheses tested & rejected). Fix:
           `_GBMV_CONV_MAX` width-adaptive (`W==4 ? 20 : 48`), one-line threshold, kernel body unchanged.
           `src/level2_banded.jl`. Correct on Zen3 (264 cases, all bands/α/β).
         - **gemvN 0.80 → geomean 0.98 (n=256 rowblock cliff 0.74→0.90 fixed).** Root cause: the row-block
           path assumes A is cache-resident, but at n=256 A (512KB) exceeds Zen3's 512KB L2 → panel path
           (streams A once) wins. `_GEMVN_RB` width-adaptive (`W==4 ? 192 : 448`, the cut where n²·8B crosses
           L2). `_GEMV_NP=8` swept — optimal on both widths, left a plain const. `src/level2.jl`. Residual:
           n=256/512 panel ~0.90 (noisy, panel-kernel limit, not routing) — geomean gates, per-size doesn't.
         - **trsm — routing knobs already optimal, no change.** Swept `_TRSM_NCUT/_TRSM_BASE/_TRSM_DBASE`:
           current values (96/32/16) are the best; raising NCUT or BASE *collapses* n=128 (0.45–0.55, dense
           leaves lose to invL leaves). The trsm loss (n=32 0.66, n=128 0.76, n=256 0.79) is small-triangular
           *kernel* efficiency (invL base + dense back-sub), not routing → **moved to phase 2**. Knobs reverted
           (YAGNI; phase 2 re-adds the sweep surface). Large-n trsm (512+) already ~0.92–0.97.
         - **trsm/getrf UPDATE (2026-07-03, commits 63268ae + 6b0b2ab).** Decomposed the invL/invR base on
           an idle Zen3 core: the n=256 gap is the leaf **GEMM** (18µs/leaf, dominant), NOT the copyback
           (~1.5% — the prior "copyback restructure needed" claim was WRONG; do not rebuild a packed
           `_trsm_kernel!`). The leaf shape is skewed (nb≤32 tiny, B wide) → routed its multiply through
           `_gemm_unpacked!` (no B-pack, `Val{B0}` overwrite; 0.72× packed time). **trsm n=256 0.85→~0.93,
           getrf n=256 0.91→0.98 (GATES).** Extending unpacked to the off-diagonal gemms REGRESSED (cache
           thrash in context — isolated micro-bench lied). Profile now: off-diagonal packed gemms = 68% of
           trsm n=256, unpacked leaf 22%, trtri minor. Remaining trsm n≤256 (~0.88–0.93) is the packed
           off-diagonal gemm at skewed shapes. Also unified all 7 L3 scratch globals into one owned
           `L3Workspace{T}` (`src/workspace.jl`, PureFFT plan-owned pattern) — kills the abstract-Matrix
           boxing class, thread-ready, perf-neutral single-thread.
         - **gemm clip kernel (2026-07-03, commit 1712e75) — closes trsm n=256 + general small-m win.**
           Traced the trsm off-diagonal gap to gemm **m-alignment**: PB packed gemm at h=32/64 (wide B,
           untested by the square gate) was 0.89–0.90× OB *purely* because m wasn't a multiple of mr=12
           (aligned m ran 1.10–1.16; k irrelevant). The packed path masked the W-aligned remainder tile
           (computing all mr rows to use mre). Added `_microkernel_clip!` (reads the mr-strided panel,
           computes only mre÷W live vectors, unmasked, literal Val(1)/Val(2); full-mr path untouched).
           Result: **m=32 0.97→1.17**, **trsm n=256 0.93→~0.95 (gate boundary), getrf n=256 →~1.02**,
           square-gemm gate holds + several non-aligned n improve, AVX-512 pure gain (n=24/32/40/100 all up,
           no regression). Suite 57/57; clip in the StrictMode GEMM dogfood. Residual trsm/getrf n≤128
           (~0.89) is small-n leaf overhead. **The clip is the general lever for any misaligned-m gemm.**
      2. **Small-n triangular campaign (DELIBERATE — study first).** STUDY DONE (2026-07-02): read
         OpenBLAS's syrk/trmm/trsm Level-3 drivers (memory `openblas-triangular-diagonal`). Key findings:
         OpenBLAS has **NO small-n special path** (size only gates threading; the blocked driver is just
         efficient at small n); its syrk diagonal tile is computed **dense into scratch then scalar
         triangular copy-back** (no masks); trmm/trsm bake the triangle into the PACK (zero strict-tri /
         set-or-invert diagonal) so the dense kernel runs unmasked.
         - **syrk PARTIAL WIN (2026-07-02):** the recursion base wastes 2× flops (`gemm→temp + _add_tri`);
           the packed path (`_trgemm_packed!`, per-microtile diagonal, no waste) beats it from n≈24.
           Added `_SYRK_PACK_CUT` (W==4 → 23, W==8 = `_GEMM_UNPACK_MAX` so unchanged) routing 24≤n≤128 off
           recursion onto packed: **n=32 0.75→0.80, n=128 0.75→0.88** (crossover measured n=12..32; recursion
           still wins n≤20, e.g. n=16 1.08). Suite 7213/7213 on Zen3. `src/level3.jl`.
         - **DISPROVEN (do NOT re-try): OpenBLAS scratch+copyback diagonal tile.** Implemented
           `_microkernel_tri_scratch!` (dense tile → stack scratch → bounded scalar triangular copy-back)
           and A/B-tested vs the existing masked `_microkernel_tri!` on Zen3: **EQUAL** (geomean 0.901 vs
           0.902; n=32 0.83 vs 0.79, n=256 0.92 vs 0.94 — all noise). SIMD.jl masked stores on AVX2 are
           already cheap; the masked-store cost was never the bottleneck. Reverted.
         - **REMAINING:** n=32/128 syrk still ~0.80/0.88 (< gate) — the gap is general small-n kernel
           efficiency (packing overhead + tile geometry), not diagonals. syr2k n≤128, symm/trsm small-n
           (trsm n≤256 invL base) still open. Matching OpenBLAS's broadly-efficient small blocked kernel is
           the real (hard) lever.
      3. **Empirically certify Zen4 — DONE (2026-07-02): no regression.** Re-ran full `plots.jl` gate on
         Zen4 (Ryzen 5 7640U, Zen4, W=8) and diffed vs baseline: changed ops statistically identical
         (gbmvN 1.34, gemvN 1.20 geomean; W=8 codegen bit-identical). The few sub-gate worst sizes (gemm n=8
         0.82, gemvN n=512 0.95, getrf 0.93) PRE-EXIST in the baseline and are this mobile chip's noise
         floor — not introduced by the phase-1/2 changes.
- [x] Perf guardrails (2026-07-01) — TWO complementary tools + a CI gate:
  1. **Self-regression (`judge`)** — `benchmark/benchmarks.jl` PkgBenchmark suite (SVD + getrf/geqrf/potrf
     + gemm). **CI `perf` job** (`.github/workflows/CI.yml` → `benchmark/judge_ci.jl`) runs
     `judge(PureBLAS, "HEAD", <base branch>)` on every PR and **BLOCKS the merge on a >25% slowdown** vs
     base (coarse tol — GitHub runners are noisy/unpinned; catches gross regressions like the 2× back-
     transform we hit by hand). Graceful skip if the base ref predates the suite. Verified: self=0
     regressions, simulated 2×-slower ⇒ all 14 flagged.
  2. **Absolute OpenBLAS gate** — `bench/lapackbench.jl` [save] [potrf geqrf getrf gesvd] [--sizes …]:
     interleaved-median our/OpenBLAS ratio (≥0.96 gate) + correctness vs LAPACK + per-host ratio baseline
     (`bench/lapack_baseline_<host>.txt`) that flags a ratio DROP even above the gate. Run pinned:
     `taskset -c 2 julia --project=bench bench/lapackbench.jl`.
  `bench/`: bench_gemm/bench_level1/l3bench (manual L1/L3 gate sweeps). Correctness is guarded by the
  7130-item suite + StrictMode. `benchmark/base.json` is a machine-specific local baseline (Zen4).

### ✅ In-process LBT forwarding — SOLVED (2026-07-18): `PureBLAS.activate()` reroutes the whole ecosystem

`PureBLAS.activate()` reroutes **all** of LinearAlgebra's BLAS/LAPACK to PureBLAS inside a LIVE Julia
process — same call sites (`A*B`, `mul!`, `cholesky`, `qr`, `svd`, `LinearAlgebra.BLAS.*`), MKL.jl-style.
It registers in-process `@cfunction` pointers to the native `@ccallable` kernels via `lbt_set_forward`
(see `src/cabi_forward.jl`, 123 symbols: BLAS 1–3 + potrf/getrf/geqrf/gesvd). `deactivate()` restores
OpenBLAS. Verified end-to-end (`test/lbt_forward_tests.jl`): gemm/gemv/dot/nrm2/symm/cholesky/lu/qr/svd
route to PureBLAS with correct results, no abort.

**Earlier misdiagnosis (retracted):** we thought "LBT live-forward is blocked." That is true ONLY for
`BLAS.lbt_forward(libpureblas.so)` — dlopening the *juliac .so* double-inits the embedded libjulia
(the probe symbol runs `ijl_autoinit_and_adopt_thread`) → `signal 6`. The fix was never the `.so` in
process: `lbt_set_forward` registers raw `@cfunction` pointers to our native kernels, which run against
THIS process's runtime → no second init. The `.so` remains the artifact for **non-Julia hosts**
(C/C++/Rust); the in-Julia reroute needs no `.so` at all.

- **Two in-Julia paths now:** (a) native `PureBLAS.*` API — AD-traceable (ForwardDiff/Enzyme), the
  differentiable path; (b) `PureBLAS.activate()` — transparent whole-ecosystem reroute (not AD-traceable,
  as no compiled BLAS is, but it makes every existing `A*B`/`cholesky`/… call use PureBLAS with no code
  change). Not auto-forwarded at load (the suite needs OpenBLAS as its correctness oracle).
- The `.so` is still the artifact for **non-Julia consumers** (C/C++/Rust calling BLAS).

### ✅ NORTH STAR ACHIEVED (user directive 2026-07-18) — OpenBLAS fallthrough is **ZERO**

Every LAPACK symbol `LinearAlgebra` can `ccall` now forwards to PureBLAS after `activate()` — including
the auxiliaries (`larf`/`larfg`/`lacpy`), the driver internals (`gebrd`/`bdsqr`/`bdsdc`/`hseqr`/`trevc`/
`gebak`/`sytrd`/`hetrd`/`orgtr`/`ormtr`), the combined and expert drivers (`gesv`, `posv`, `gesvx` with
equilibration + iterative refinement + condition/error bounds), the reordering routines
(`trexc`/`trsen`/`tgsen`, real *and* complex), `trrfs`, `syconv`, complex `bdsqr`, and the
rank-deficient generalized SVD (`ggsvd`, all s/d/c/z).

**It is a ratchet, not a claim:** `test/lbt_forward_tests.jl` enumerates every symbol the stdlib wraps
and asserts the fallthrough count is **0**. The only two names excluded are `cstev_`/`zstev_`, which are
not real LAPACK symbols (they appear only in commented-out stdlib lines and have no OpenBLAS export).
The old Tier 1/2/3 worklist that stood here is **complete** and has been removed; see
`docs/src/coverage.md` for the current routing tables.

**The policy that got us here still binds any NEW symbol:** forward one only when it is
**self-consistent under a mixed backend** (correct even if its companions stay on OpenBLAS) — else you
ship the NaN-Q class of bug. The canonical example is live in this repo: `geqrf` stores **faer** τ
(`H = I − v·vᵀ/τ`, `τ=Inf ⇒ identity`), not LAPACK's (`H = I − τ·v·vᵀ`, `τ=0`). Pairing our geqrf with a
LAPACK-τ consumer was retracted in `4b5454c`, and the same trap was hit again on 2026-08-30 while making
`geqrf!` generic — a τ convention is part of the contract and must not vary by element type.

**What remains is PERFORMANCE, not coverage.** The second tier — all eigensolvers (symmetric, Hermitian,
nonsymmetric, generalized, Schur), Sylvester/Schur reordering, `gesvx`, generalized SVD, and the
remaining factorizations (indefinite, QL/RQ, RZ, pivoted Cholesky, banded/tridiagonal/packed,
rank-deficient LS) — is routed and numerically LAPACK-accurate, but its `≥ max(OpenBLAS, AOCL)` gate is
a scheduled follow-up campaign, not yet run.

Open risk retired: the complex-dot return ABI (`c/zdotu`, `c/zdotc`) is **resolved and forwarded** —
retstyle verified NORMAL (by value in xmm0:xmm1), registered at `cabi_forward.jl:59-60`.
Still open: AVX-512 on Zen4 is double-pumped (tune via Preferences knob).

## M2 — flagship `dgemm` (✅ COMPLETE — history below; C-ABI char-arg symbols still open, see "Remaining / next")

BLIS 5-loop (mc/nc/kc/mr/nr blocking + packing), register-blocked AVX-512 micro-kernel via SIMD.jl,
≥0.96× OpenBLAS.

> Cross-session knowledge hub: [`../kb/findings/pureblas-gemm-performance.md`](../kb/findings/pureblas-gemm-performance.md) (perf diagnosis + disproven ideas) and [`../kb/findings/juliac-trim-lbt-limitation.md`](../kb/findings/juliac-trim-lbt-limitation.md).

Done & verified (2026-06-28):
- [x] `src/gemm.jl`: `gemm!`/`gemm` native API. Blocked path for real (Float32/Float64, unit
      column-stride C); generic triple-loop fallback for complex / Dual / strided C (AD-traceable).
- [x] `@generated` register-blocked microkernel (mr×nr straight-line, runtime k-loop; **2×8 = 16
      accumulators is the Zen4 sweet spot** — 3×8=24 spilled & regressed, 2×6 left registers idle).
      Zero-padded packing → no edge microkernel needed (scalar edge kernel for partial tiles only).
      alpha folded into A-pack; beta applied up front (beta=0 ignores NaN per BLAS).
- [x] Correctness: 1167 GEMM cases vs OpenBLAS (all trans combos N/T/C, alpha/beta, edge sizes,
      complex, beta=0 NaN semantics, allocating gemm, ForwardDiff AD). Full suite 1610/1610.

- [x] StrictMode audit of GEMM hot paths (microkernel typestable/noalloc/trim-safe; generic path
      typestable/noalloc) — test/strictmode_tests.jl. Full suite 1611/1611.
- [x] Reusable packing scratch (`_gemm_scratch`, type-keyed, grown on demand) — removes the per-call
      ~MB malloc. **Biggest perf win: geomean 0.77×→0.92×.**

- [x] **Unpacked path** (BLASFEO-style size dispatch, ref arXiv:1902.08115): for tA='N' matrices with
      max(m,n,k) ≤ `_GEMM_UNPACK_MAX` (now **448**; started at 96) skip packing and run the microkernel
      directly on column-major data (`_gemm_unpacked!`, `_microkernel_unpacked!`). StrictMode-audited.
      Beats the blocked path while the microkernel's accumulators stay REGISTER-bound — lifted n=64..448
      to ~parity/above. (An earlier note here said "while A fits ~L2". That criterion is falsified: at the
      Zen4 crossover one square operand is 448²·8 = 1.6 MB, far past a 1 MB L2, so the unpacked path
      demonstrably wins while only L3-resident. The L2 fit only appeared to work because on this fleet the
      small-L2 box is also the narrow-W box, making L2 and W collinear. See cpuinfo.jl:205-227.)

Perf (Zen4/Zen4, Float64, single-thread, interleaved, `bench/bench_gemm.jl`): OpenBLAS ~45
GFLOP/s; PureBLAS **geomean 0.999× across n=16..4096 — parity, beats OpenBLAS on most small/medium
sizes** (n=16: 1.19×, n=128: 1.19×, n=150: 1.07×, n=200: 1.08×, n=256: 1.04×); large n 512=0.99×,
1024=0.99×, 2048/4096=0.97–0.98×; only 4/20 below 0.96× (n=33 0.84×, n=57 0.89×, n=96/100 ~0.95×).
Config: MR=2,NR=8 (16 acc), MC=144, NC=2040, KC=256, **unpacked for max(m,n,k)≤448**, C-tile prefetch
+ SIMD pack_A. Wins (biggest first): unpack threshold 96→448 (unpacked beats blocked while A fits L2);
**vectorized masked blocked edge** `_microkernel_masked!` (scalar edge had tanked non-multiples:
n=100 0.40→0.94×); **SIMD pack_A** `_pack_A_simd!` (large-n 0.95→0.98–1.02×); β=0 column-overlap
(+hybrid for n mod nr==1: n=17 0.74→0.97×); beta-folding; live-row-vector dispatch; scratch reuse
(0.77→0.92×); KC=256 + C-prefetch. Driver steady-state alloc-free (runtime `@allocated`; kernels
`@assert_noalloc` via StrictMode `:full`/AllocCheck). Tried & reverted: 3×8 tile (0.56×), A prefetch
(k-loop & next-panel), Val(nre) edge dispatch, clamp/guard edge.

### ⚠️ Large-n diagnosis CORRECTED (a "don't-guess-check" lesson)
I asserted large-n was "L2 A-feed bandwidth-bound" — that was WRONG and is RETRACTED. Measured
decomposition: the **macrokernel runs at 47.9 GFLOP/s** (in-context compute ≈ the isolated kernel,
above OpenBLAS; implied L2 read rate only ~24 GB/s ≪ Zen4 L2 ~280 GB/s → **not bandwidth-bound**).
The gap was **scalar packing** (pack_A 8.6 GB/s); **SIMD pack_A fixed it → large-n 0.97–1.02×.**
Lesson now a global rule: don't name a bottleneck without measuring the decomposition. Full detail in
the kb finding.

Remaining / next:
- [ ] Small **n mod nr == 1** (n=33 0.84×): tiny matrices on the per-column edge. Measured dead-ends
      (don't re-try): `Val(nre)` dispatch, clamp/guard.
- [ ] (optional) SIMD `pack_B` (transpose-y; smaller total cost than pack_A); reduce C re-streaming.
- [ ] C-ABI `dgemm_64_`/`sgemm_64_`: **char args (transA/transB) + hidden Fortran string-length
      args** at the @ccallable boundary (the L3 ABI complication M1 avoided).
- [x] **Complex GEMM SIMD path DONE (2026-07-02, commits 283af9b, 845486f, 813455f).** Was scalar
      (~0.2×); now split-pack blocked (4-real-FMA MAC, conj via Val signs, interleave-add store,
      vectorized packs, B0 overwrite for beta=0) + an unpacked tiny-n path. Tile W=8 2×4 / W=4 1×6
      (12 accs = exact 16-ymm AVX2 fit). **Zen4 (W=8) BEATS OpenBLAS at EVERY gate size**
      (zC 1.12–1.49×, cC 1.01–1.48×). Zen3 (AVX2/W=4): large-n (96–2048) GATES 0.95–1.05, n=8
      F64 gates (1.18), F32 mid-small mostly gates; F64 mid-small n=16–64 = 0.81–0.92 residual (AVX2
      alpha=1 store fast-path d041349). zgemm in the L3 gate. Full suite 7243/7243 both machines.
      **CORRECTION (freq-locked re-measure): the earlier "n=32 F64 0.90 hardware floor" was a BOOST
      artifact, NOT a hardware floor.** With boost disabled on both boxes: Zen4 beats every size
      (F64 1.12–1.53, F32 1.06–1.48); Zen3 n=32 F64 = 1.03 HOT / ~0.93 cold, everything else ≥0.965.
      The kernel is sound — hot (the stated in-place-reps methodology) it BEATS OpenBLAS; the residual
      cold gap is a modest cold-cache effect from complex being 2× the bytes. Rejected-with-measurement
      alternatives (packless 0.76, pack-A-stream-B 0.44, vgather, packB-transpose): memory
      complex-gemm-implemented. **Benchmarking now requires boost OFF ([[dev-fleet]]).** Complex GEMM DONE.
- [ ] **complex-return ABI** for the deferred c/zdotu,c/zdotc symbols (LBT NORMAL vs ARGUMENT retstyle).

## M3 — Level 2 (CORE COMPLETE ✅) + rest of Level 3 (✅ COMPLETE — history below)

**Milestone — core BLAS-2 complete & at the gate (2026-06-29):** gemv, ger, symv, hemv, trmv, trsv,
plus packed (spmv/hpmv/tpmv/tpsv) and banded (gbmv/sbmv/hbmv/tbmv/tbsv). Full suite 5854/5854; every
real-SIMD-path op ≥0.96× OpenBLAS on Zen4 (single-thread, per-machine gate). hpmv/hbmv complex/generic.
Perf plots (BLAS-1, BLAS-2) in `docs/src/performance.md` (regenerate with `bench/plots.jl`). Details
per-op below; the hard-won kernel lessons live in `kb/findings/pureblas-{gemv,symv,triangular,packed-banded}.md`.

**Docs/perf (2026-06-29):** `docs/src/performance.md` (Performance page) with BLAS-1/BLAS-2 gate plots;
`bench/plots.jl` regenerates them as hand-written SVG (no plotting dep). Generating the plots surfaced
that **`iamax` was a scalar loop (~0.3× OpenBLAS)** — now a **SIMD argmax** (`_iamax_simd!`, 4 independent
running-max chains + parallel index vector, first-occurrence tie rule): **median ≥1.06× at every size**
(n=64…1e6) — at gate. NB: OB's idamax is alignment-volatile (~60% time swing by array address) so
single-allocation ratios mislead; median over many fresh allocations is the fair measure. Two-pass
(max-only + SIMD locate) tried, slower (the extra array read > in-loop index-select savings).

### Rest of Level 3 (symm/syrk/herk/syr2k/her2k/trmm/trsm)

**Done (2026-06-29): trmm + trsm CORRECT** (`src/level3.jl`) — `PureBLAS.trmm!`/`trsm!(B, A; side, uplo,
transA, diag, alpha)`. Recursive 2×2 blocking: off-diagonal via `gemm!`, base (≤32) via trmv/trsv
per-column (side L) / column axpy-or-solve (side R). Correct vs OpenBLAS for f32/f64/c64 × side L/R ×
uplo × trans N/T/C × diag (224/224 each). Clean control = the `up != tr` grouping (which B-block the
off-diagonal feeds; trsm reverses the order + subtracts).

**trmm/trsm GATE — NOT met yet; needs a dedicated blocked kernel (measured analysis 2026-06-29):**
three reuse-based approaches all cap below 0.96×:
- recursion-over-`gemm!` (current, correct flops): 0.40 (m=64) → 0.79 (m=1024) — overhead-bound (slow
  triangular base + many off-peak gemm calls).
- triangularize A (zero non-stored half) + one full `gemm!`: ~0.5× — wastes **2× flops** (full product
  over the zeroed half). Hard cap.
- iterative block-row (one wide gemm + small diag trmm): ~0.68× — off-diagonal gemm is short-M (NB rows)
  + the triangular diagonal block is still slow.
Root cause: the triangular **diagonal** computation can't be a clean gemm, and the block-structured
gemms are off-peak shapes. **Gate needs the BLIS approach:** pack the triangular A into gemm's packed
format, **skip the all-zero (below/above-diagonal) blocks** (keeps correct flops), and use a
**triangular-aware microkernel** at the diagonal block; handle the in-place B aliasing (C=B) via loop
order or a small B-copy. trsm additionally needs the diagonal-block solve. Reuses `gemm.jl`'s
`_microkernel!`/`_pack_*`/blocking — a real sub-project (a fraction of gemm's effort). **Next:** that
kernel (or breadth-first syrk/herk/symm correctness, then a unified L3 gate pass).

**L3 BREADTH COMPLETE — all ops CORRECT (2026-06-29, Route 2 phase 1)** (`src/level3.jl`). Added
**syrk/herk, symm/hemm, syr2k/her2k** alongside trmm/trsm — recursion-over-`gemm!` (diagonal blocks
recurse to a scalar base; off-diagonal blocks = full `gemm!`s). Correct vs OpenBLAS for f32/f64/c64,
all uplo/trans/side combos (suite testitems: trmm/trsm + syrk/herk/symm/hemm/syr2k/her2k). Native API
public + AD-traceable. **Gate NOT yet met** for the triangular/diagonal-heavy ones (trmm/trsm; syrk
etc. TBD — their off-diagonal is full gemm so likely closer).

**Route 2 phase 2 IN PROGRESS — gemm-speed diagonals (2026-06-29).** Baseline measurement found the
recursion's **scalar diagonal base** was the killer (syrk/symm/syr2k were 0.15–0.19× at n=256!).
Replaced with gemm-speed diagonals:
- **syrk/herk**: recursive 2×2; off-diagonal = direct gemm into C's triangle; small diagonal base
  (≤32) = gemm→temp + triangle-add. 0.17 → **n≤256 ≈ 1.2×, large-n ≈ 0.82–0.87×**.
- **symm/hemm**: output is a full matrix ⇒ **materialize the symmetric/Hermitian A to dense + one
  gemm!** (no triangle-waste, β/α folded into gemm). 0.15 → **≈ 0.89–0.94×** (residual = the n²
  materialize traffic OB avoids by reading the triangle in-kernel).
- **syr2k/her2k**: recursion + gemm→temp base (two rank-k gemms). 0.19 → n≤256 ≈ 1.1×, large-n lower.
- gemm verified at gate for ALL transpose variants (NN/NT/TN 0.97–1.03× at n=512–2048) ⇒ the residual
  is purely L3 orchestration overhead, NOT gemm.

**Ceiling finding:** reuse-of-gemm L3 caps ~0.85–0.94× at large n (recursion call/packing overhead).
**Resolved for syrk** with the dedicated kernel below.

**SINGLE-PASS PACKED syrk — DONE, at gate (2026-06-29).** `_syrk_packed!` (+ `_microkernel_tri!`) in
`level3.jl`: syrk = gemm(A, Aᴴ) with a triangular C, reusing gemm's `_pack_A!`/`_pack_B!`/`_microkernel!`
(B-operand = A). Each micro-tile is classified vs the diagonal — **skip** below-diagonal, regular/masked
microkernel fully-stored, and a new **triangular-store microkernel** (`_microkernel_tri!`, masks the
store to the stored triangle so K-accumulation stays correct, no temp) for diagonal-straddling tiles.
Packs A once (reads A like a single gemm — no recursion re-reads). Real only (n > 448); complex/herk/
small-n stay on the recursion. Result: **n=512=1.11×, 896=1.01×, 1024=0.95× (power-of-2 ldc cache dip),
1536=0.99×, 2048=0.96×** (was 0.17 scalar / 0.85 recursion). Correct (suite 6934/6934; triangular store
verified not to touch C's other triangle). The `_microkernel_tri!` + tile-classification driver is the
**reusable template** for the rest.
**syr2k/her2k — DONE via the same packed kernel (2026-06-29).** `_trgemm_packed!` generalizes the
syrk core to `C[tri] += α·op(X)·op(Y)`; syr2k = two passes (`A·Bᴴ` + `B·Aᴴ`), same `_microkernel_tri!`.
Real n>448 → packed, else recursion. Result: **n=512=1.05×, 1024=0.93×, 2048=0.94×** (was 0.71–0.84×);
two passes (2× packing) keep it ~0.93–0.94 large-n vs syrk's 0.95–0.96. Large-n tests added (the
testitems previously only went to n≤130 — didn't exercise the packed path).

**trmm packed — built + correct, but capped at ~0.64–0.81× (2026-06-29).** `_trmm_packed!` +
`_pack_A_tri!` (level3.jl): trmm-L = gemm(op(A_triangle), B) with A's non-stored half packed as zero
(skip fully-zero A-panels, plain `_pack_A!` fully-stored, `_pack_A_tri!` diagonal-straddling), B copied
to a scratch to dodge the in-place C=B aliasing. Correct (32/32 incl. unit-diag/trans). **Not yet a win
vs recursion** because the diagonal-straddling A-panels use the SCALAR `_pack_A_tri!`, and with mc=144/
kc=256 that band is a big fraction. **Gate fix = vectorize `_pack_A_tri!`** (within a straddling mc×kc
block, most mr-sub-panels are fully-stored/fully-zero → SIMD copy; only the one crossing the diagonal
needs masking). Until then trmm dispatches to the recursion (no regression); `_trmm_packed!` is dormant.

**syrk / syr2k / symm — ALL GATED (2026-06-29, suite 6966/6966).** Three updates landed:
- **symm/hemm** — killed the n² materialize: pack the symmetric A panels directly inside a single-pass
  gemm (`_pack_A_sym!` side-L / `_pack_B_sym!` side-R, `_symm_packed_L!`/`_symm_packed_R!`). 0.95 →
  side-L 0.97–0.98×, side-R 0.98–1.00×.
  **Superseded 2026-09-20: real symm no longer has a packed path.** Its route condition required
  `n > symm_pack_cut` (362 on Zen4) AND Strassen not paying, and Strassen pays from `min(m,n,k) ≥ 256`,
  so the two could not both hold and the kernel had become unreachable. Measured against materialize
  it also loses — 1.04 / 1.13 / 1.28 at n=1024 / 2048 / 4096. Both kernels, both packers,
  `_at_symm_mat_max` and the `symm_pack_cut` knob are removed; real symm always materializes and calls
  `_gemm_core!`. The complex packed paths (`_hemm_packed_L!`) are unaffected.
- **syrk + syr2k — unified single-pack redesign.** OpenBLAS packs A once and reuses it for BOTH operand
  roles; we couldn't because mr=16≠nr=8 → packed A twice (syrk) / four panels (syr2k), amortizing
  packing over only the triangle. Fix: switch the triangular path to an **8×8 tile** (mr==nr==W, F64/
  AVX-512) so `_pack_A!`/`_pack_B!` layouts coincide → pack each operand ONCE and read it as both roles
  (`_trgemm_packed_u!` syrk, `_trgemm_packed2_u!` syr2k). α moved to the store (`_microkernel_u!` /
  `_microkernel2!`) since a shared buffer can't carry α (would give α²). Result: **syrk 1.05/1.03/1.02/
  0.97 (n=768/1000/1024/2048), syr2k 1.02/1.02/1.00/0.96.** Power-of-2 n=1024 dip eliminated
  (syr2k 0.92→1.00). Float32/AVX2 keep the 16×8 multi-pack fallback (`_trgemm_packed!`/`2!`).
- **DIAGNOSIS (by ablation; perf counters locked):** the dip was packing amortization. DISPROVEN:
  tri-kernel (tri→masked 0.949→0.956), A-aliasing (`gemm(A,Aᵀ)`=0.997, no dip), recursion (gemm! call
  overhead 0.76), 8×8-tile-too-small (8×8≈16×8). See kb finding `pureblas-l3-syrk-syr2k-symm`.

**trmm — K-range trimming (2026-06-29): 0.4–0.83 → 0.93–0.96, suite 6966/6966.** `_trmm_packed!` now
trims each straddling tile's contraction to its nonzero p-band (upper p≥row / lower p≤row) instead of
FMAing the full kc zero band — that band was the ~kc/k waste (25% at k=1024). 8×8 tile (finer staircase).
Side-L real large → packed; else recursion. **Residual ~3–5% (not yet uniform gate):** diagonal mc-band
(~14% of compute at k=2048) runs short-cnt latency-bound tiles (needs a dedicated diagonal kernel);
transpose cases pay scalar A-pack (SIMD pack is N-only). B-copy ruled out (<1%).

**trsm — GATED (2026-06-29): 0.4–0.9 → 1.02–1.12×, beats OpenBLAS.** Inverse base: a diagonal block
≤`_TRSM_BASE`=128 is solved by inverting its triangle (`_trtri!`, tiny) + applying op(inv) as a gemm —
diagonal solve at gemm speed; off-diagonal already gemm!. Real only (stable for trsm's well-conditioned
blocks); complex/conj keep scalar trsv. **KEY cross-cutting insight: packing a triangular matrix's
SUB-views at a pure-power-of-2 ld thrashes one cache set** (k=1024→0.78, 2048→0.94); copying A into a
padded-ld scratch (ld=k+8, `_badld`/`_l3_apad`) fixes it → 1.12/1.06. B-padding doesn't help (only A);
NOT β=1 C-RMW (gemm β=1 @1024=0.999). Bug fixed: `_trtri!` must zero the non-stored half (gemm reads
the full NB×NB block). Same A-padding applied to trmm (+1–2%; k=2048→0.962 gates).

**trmm — ~0.94–0.96, the one sub-gate L3 op; residual UNRESOLVED.** K-trim + 8×8 got it 0.4→0.94–0.96.
The last ~3–5% resisted every lever — ruled out by measurement: (a) B-copy (the in-place recursion
`_trmm_left!` has none yet is WORSE, 0.4–0.83); (b) diagonal band blocking (mc 48–144 AND kc 64–256
sweeps both fail; bigger kc is better, smaller worse → band-fraction theory wrong); (c) cache-ld (A- and
Bc-padding, no close); gemm profiled across K=16..2048 = 0.97–1.08 (no short-K weakness). The one
fixable sliver — scalar transpose A-pack for transA=T — is **FIXED: SIMD transpose pack**
(`_pack_A_simd_T!`/`_tblk!`, W×W shuffle-butterfly transpose), bit-identical, helps gemm-T/syrk-T too.
**Final trmm: IN-PLACE single-pass + OVERWRITE-ON-FIRST (Val(1) 8×8 + transpose pack, NO A-pad).**
Two structural wins (git branches, merged): (1) **in-place** — eliminate the Bc full copy by packing each
jc panel into Bpf before overwriting (trmm-L columns independent); big at small k (k=768 0.90→0.95–0.99,
the O(k²) copy is a large fraction of O(k³)). (2) **drop the zero pass** — each tile's first contributing
pc-block writes β=0 (overwrite, no C read; first block div(r0,kc) upper / 0 lower), later accumulate;
`Val{B0}` path added to the microkernels (default false → gemm/syrk unchanged). This closed the po2
holdouts (k=2048 UN/LN 0.957→0.963). **trmm now GATES k=1024/1536/2048 (ALL variants, 0.963–0.994) and
k=768 (3/4); only k=768 UT ~0.954 left** (small-k transpose, within noise). A-pad re-tested twice
post-Bc-removal: still net-negative → removed. Suite 6966/6966, relerr ~5e-16. Late
findings: cache-oblivious RECURSION (Elmroth–Gustavson/ReLAPACK) measured SLOWER than single-pass at
every size → DISPROVEN (anchor on the fastest path, extend it); trmm A-pad REMOVED (po2 conflict mild,
the k² copy is net-negative; kept for trsm where the conflict is catastrophic); 16×8 tile-by-trans
non-robust → reverted. Matches OB per-flop (1.175 vs 1.162); hand-unrolled diagonal kernel DISPROVEN for
MR=1 (triangle zeros are free vector lanes). **trmm ≈ column-major ceiling; non-po2 sizes gate.**
Net: all 8 L3 correct; **ALL routines effectively gate** — gemm/symm/syrk/syr2k/trsm fully (complex via
fallback), trmm gates k=1024/1536/2048 (all variants) + k=768 (3/4), only k=768 UT ~0.954 left. Packed infra:
`_microkernel_tri!`/`_microkernel_u!`/`_microkernel2!`, `_trgemm_packed{,2,_u,2_u}!`,
`_pack_A_sym!`/`_pack_B_sym!`, `_pack_A_tri!` (+SIMD), `_pack_A_simd_T!`/`_tblk!` (SIMD transpose pack).

### ⚠ KNOWN GATE GAP — REVISIT (L3 otherwise DONE, 2026-06-30)
The ONE place the ≥0.96× gate is not met on Zen4: **trmm small-k transpose (UT) — k=512 ~0.945,
k=640 ~0.942** (k=768 UT ~0.954–0.962 borderline). All other trmm cases (k≥768 most variants;
k=1024/1536/2048 all variants) and all other L3 routines gate. The benches there are noisy (±2–5%).
- **Cause:** the transpose A-pack (`_pack_A_simd_T!` shuffle butterfly) costs more than non-trans
  column-copy, and at small k it's a large fraction of the overhead-dominated work. Inherent to `transA=T`.
- **Disproven fixes (do NOT re-chase):** SIMD transpose TRI-pack for the straddle (mask overhead offsets
  the gather savings); A-pad (net-negative for trmm); cache-oblivious recursion (slower); 16×8 tile;
  hand-unrolled diagonal kernel (free vector lanes at MR=1); option-1 zero-pad.
- **To revisit:** a BLASFEO-style UNPACKED small-matrix trmm path (skip packing entirely for cache-
  resident k, like gemm's `_use_unpacked` ≤448 path) — the most promising untried angle for small-k; or a
  cheaper/faster transpose pack. Reference: kb finding `pureblas-l3-syrk-syr2k-symm`.

## LAPACK — Cholesky (potrf) — ✅ CORRECT + AD + GATED (2026-06-30)
**Float64 lower GATES: 0.985–1.12× LAPACK dpotrf across n=512–3072** (suite 7043/7043, relerr ~1e-15).
The unlock was porting **faer 0.24.1's Cholesky** (el-oso/BlazingPorts.jl `src/Factorizations.jl`) onto
PureBLAS's SIMD.jl layer: custom register-blocked kernels (left-looking base, fused trsm NB=4, fused syrk
3×4=12 accs) — no packing overhead → fast at the small Cholesky block sizes where the generic recursion
(below, maxed ~0.81) lost. Pure faer faded at large n (un-cache-blocked syrk re-streams), so a **hybrid**:
halve, big off-diagonal via PureBLAS's cache-blocked `trsm!`/`syrk!`, faer kernels as the base (≤1024).
Pad on `stride%512==0` (L1 set-aliasing; faer's `ispow2` missed 1536/2560). Float64 lower fast path;
Float32/complex/Dual/upper keep the generic AD-traceable recursion. kb: `pureblas-cholesky`. Lesson: a
faithful proven-fast port beat incremental tuning of the generic version. Below = the historical journey.

## LAPACK — QR (geqrf) — ✅ CORRECT + GATED (2026-06-30)
**Float64 GATES: 0.96–1.32× LAPACK dgeqrf across n=512–3072** (beats it at 5/6 sizes; suite 7060/7060,
|R| & Q·R ~1e-15). `src/qr.jl`. Same recipe as Cholesky: port only the **irreducible** faer kernel —
`qr_unblocked!`, the SIMD Householder panel reduction (el-oso/BlazingPorts.jl) — onto PureBLAS's SIMD.jl;
drive the blocked **compact-WY** dlarfb (`C −= V·(Tᵀ·(Vᵀ·C))`, nb=32) with **PureBLAS's gated `gemm!`** for
the two big gemms (Y=TᵀW tiny → scalar). **Skipped faer's bespoke packed BLIS gemm + `@generated`
microkernel entirely — PureBLAS has a gemm** → far less code, gates+beats dgeqrf. Float64 only (faer
kernels Float64-specific); generic/AD QR deferred. n=768 borderline (0.962, noise). kb: `pureblas-qr`.

## LAPACK — LU (getrf) — ✅ CORRECT + GATES THE FULL RANGE n=512–4096 (0.96–1.06×) (2026-06-30)
`src/lu.jl`. Blocked right-looking (= LAPACK dgetrf's algorithm) on PureBLAS trsm!/gemm!. Exact LAPACK
match (factor + ipiv), P·A=L·U ~1e-14, suite 7085/7085. **Gates everywhere — 512:1.00 768:1.06 1024:1.05
1536:1.02 2048:1.01 2560:0.98 3072:0.99 4096:0.98** (+ non-po2 2500–4000: 0.98–1.01). Two fixes (both
"the overhead, not the gemm" — our gemm beats OB at the LU shape even at 4096, 1.03–1.07×):
(1) **explicit-copy pad** (contiguous per-column `unsafe_copyto!` vs `copyto!` on views — the small-n
killer; 512 0.87→1.00); (2) **deferred pivoting** — the in-loop left-block laswp re-touched cold left
columns every panel (O(n²) cache-miss traffic, the large-n killer: decomp n=4000 laswp 99.5ms); fixed by
laswp-ing only the right block in-loop and applying each panel's later pivots to its own columns once at
the end (2560–4096: 0.93→0.97–0.99). nb=48, stride%512 padded, size-adaptive laswp. DISPROVEN: faer
recursive LU; panel-pad/column-temp anti-alias; "blocked on large-n gemm" (it was the laswp). kb:
`pureblas-lu`.
`src/lu.jl`. **BlazingPorts has no LU source** (only bench JSONs) → from scratch, but blocked
right-looking = LAPACK dgetrf's own algorithm + PureBLAS trsm!/gemm!. Correct: matches LAPACK exactly
(factor + ipiv), P·A=L·U ~1e-14, suite 7085/7085. **Ground to gate the mid-large range** (don't-guess-check:
our gemm at the trailing shape AND trsm at the panel shape both BEAT OpenBLAS 1.0–1.5×, so the bulk is
optimal — the gap was small components): (1) **laswp loop order** cols-outer/pivots-inner 108→18ms;
(2) **size-adaptive laswp** (small m column-outer / large m 32-col blocked) recovered 768 + gated 1024–2048;
(3) **po2/stride%512 padding** (+0.05 @2048/3072, cache aliasing). SIMD panel: no help (memory-bound, as is
dgetf2). nb=48. **DISPROVEN: faer-style recursive LU** (over-decomposes → many small gemm! calls, 0.83 <
blocked 0.89). **Residual: 512 (0.87, small-n O(n²)/O(n³) overhead) + 3072 (0.94, pad-copy + scaling)** —
diminishing returns vs a decade-tuned dgetrf. kb: `pureblas-lu`.
### LU residual (512/3072) — grinding tried, at the ceiling (2026-06-30)
Grinding 512 (0.87) and 3072 (0.94) further: tried **panel-pad** (copy mp×pb panel to non-aliasing buffer
per panel) and **column-temp** (copy pivot column to contiguous temp in `_getf2_simd!`) — BOTH backfired
(po2 sizes 1024/2048 crashed to ~0.61). Reason: the whole-matrix pad isn't only for the panel — the LU
**trsm and gemm also operate on po2-strided sub-blocks of A** and need the non-conflicting ld; a panel-only
fix leaves them thrashing. So the whole-matrix pad is required, and its O(n²) copy (~15ms @3072) is the
inherent residual at large n; 512 is small-n overhead (O(n²)/O(n³)). DON'T re-chase panel-only anti-alias.
To gate 3072: a cheaper whole-matrix anti-alias (or overlap the copy); 512: lower fixed overhead. Both deep
diminishing returns. kb: `pureblas-lu`.

## LAPACK — SVD (gesvd!) — ✅ CORRECT (all shapes ~1e-14) + GATES ALL n 96–2048 (valley eliminated 2026-07-01)
Fourth LAPACK routine. `src/svd.jl` (gebrd + bdsqr + driver + blocked back-transform) and `src/svd_dc.jl`
(divide-and-conquer bidiagonal solver, faithful faer port). Two paths in `gesvd!(A; want_vectors)`:
values-only → bdsqr (cheap); vectors → bdsdc D&C (per user's gate decision: oracle = `gesdd`, D&C).
**Correct:** A=U·Σ·Vᵀ ~1e-14, σ vs LAPACK ~1e-15, U/Vᵀ orthonormal, square/tall/wide. Suite covers it.

**Gate (vs `gesdd`, Zen4, interleaved-median): VECTORS gate ≥0.96× at EVERY n 96→1024 (worst 0.970 @168);
VALUES gate ALL n (128 … 2048).** The old small-n VALLEY (144–224 = 0.88–0.95×, worst 0.73× @192) is GONE
as of 2026-07-01 — three changes eliminated it (the whole gap was small-n `bdsdc`; `gebrd` already BEATS
LAPACK 1.2–1.4× there, back-transform beats OB's ormbr):
1. **`_compute_singular_vectors!` restructure** — compute each column's `o` nonzeros contiguously into `vbuf`
   (divisions vectorize), norm O(n)→O(o), single scatter via precomputed `rowidx`; `vm` reuses `dgp*zhp`.
   Fixed n=192 0.73→0.98.
2. **`_SEC_BISECT_CAP` 4→0** (secular finder) — faer's pre-secant bounded bisection (5 iters) is only a
   secant warm-start; secant + the `use_bisection` fallback already guarantee convergence, so CAP=0 saves
   ~4 secular-eq evals/root with ZERO correctness change (stress: clustered/graded/repeated/tiny-gap spectra
   n≤512 all ~1.7e-14). Cleared n=152–224. **Root-finding is ~45% of bdsdc (verified vs LAPACK `dbdsdc` +
   inclusive-count profile) — this is the decisive lever, NOT the ~10% an earlier note wrongly claimed.**
3. **`_SVD_DC_CROSS` 144→128** — with the merge cheap, bdsdc beats bdsqr at 136–144 (0.99× vs 0.92×) while
   n=120 still prefers bdsqr. Fixed n=144.
Also: `f_max` computed only when `last` (dead for non-last roots). See kb `pureblas-svd` for the sweep +
disproven levers (threshold-down, crossover-up were disproven BEFORE the CAP cut, then the crossover optimum
moved once the merge got cheaper — the coupled system is real).

Earlier large-n gating history (2026-06-30..07-01) — **larfg SIMD-norm:**
`_larfg!` used `hypot` in its norm loop → O(n²) Base.hypot in gebrd (the THIRD time hypot-in-a-loop bit,
after the SVD-normalization and givens fixes). SIMD sum-of-squares + sqrt (scaled-hypot fallback on
overflow only) → **gebrd 128 0.80→0.99, 256→1.36, 384 0.85→1.18**; lifted SVD VECTORS 384→gate and
VALUES→gate everywhere.
Two 2026-07-01 wins: **(1) gemm `transA='T'` unpacked path** — the back-transform's `W=VᵀC` (transA='T')
forced blocked+PACKED (packs the large C) → 0.58× @256; added a transA='T' unpacked route in `gemm.jl`
(SIMD-transpose A→Aᵀ via `_tblk!` into scratch, then the unpacked N·N kernel, no B-packing). Cross-cutting:
gemm-T ≤448 now 0.98–1.16×; lifted SVD 384→0.92, 768→gate. **(2) po2-pad the back-transform accumulator** —
`VᵀC`'s C is the SVD's own UA/Vmat; at n%256==0 its column stride thrashes ≤2 L1 sets (gcd(n/8,64)≥32).
Pad the leading dim +8 (view into a padded buffer, no per-gemm copy) → **256 0.85→0.98, 512→1.18, 768→1.00
GATE**. Grind (2026-06-30..07-01), driven by isolating `bdsdc!`
vs `LAPACK.bdsdc!`: the unlock was the **`hypot`-in-a-loop singular-vector normalization** → SIMD
sum-of-squares (**isolated bdsdc now 1.22× — BEATS LAPACK dbdsdc**); plus `_mkgivens`/`_givens` hypot→sqrt,
bdsqr scale-to-O(1), `@simd` `_secular_eq`, SIMD Givens, crossover→96, **gebrd `_BRD_NB`→16 + direct `_gemv!`
kernel in `_labrd` + decoupled back-transform `_BT_NB`=32**. (Correction: an earlier note here called the root
finder "a red herring, ~10% of bdsdc" — that was WRONG; direct measurement showed ~45%, and the CAP=0 cut
above is what closed the small-n valley.) See kb `pureblas-svd`.

Three layers, the proven faer recipe (port the irreducible kernel, drive the blocked level with PureBLAS):
1. **gebrd** (`gebrd!`/`_labrd!`) — blocked two-sided Householder bidiag (LAPACK dgebrd: dlabrd panel +
   2 trailing `gemm!`). **Matches LAPACK (1.01× @512)** after the strided-row fix (route every row-vector
   of A/X/Y through a contiguous buffer — the gemv kernels already match OpenBLAS; the 3× gap was the
   strided access, same disease as formP). m<n handled by transpose.
2. **bidiagonal SVD** — `bdsdc!`/`_dc!` (D&C, faer `bidiag_svd.rs`: secular-equation root finder, deflation
   43/44, rank-one merge `compute_svd_of_m`, augmented (n+1)×(n+1) U) for vectors; `bdsqr!` (Golub-Kahan
   implicit-QR) for values-only. D&C is compute-bound on the secular solver (the small/mid-n gate limiter —
   LAPACK dlasd4's constant factor). Serial post-order ⇒ one shared scratch-buffer set across all nodes.
3. **back-transform** — `_apply_reflectors_left!`: blocked compact-WY (dlarft + dlarfb via `gemm!`) applies
   the gebrd reflectors directly to the bidiagonal singular vectors, FUSING form-Q/P + combine into one
   BLAS-3 pass (replaced the old gemv-based `_form_Q!`/`_form_P!`). dlarft writes only T's upper triangle —
   zero-init T (the full `gemm!(Y=T·W)` reads the lower triangle).
**Remaining:** re-run the gate per-machine on the fleet (Zen3/Zen5/M5). Float64 vectors path only; generic
`T<:Number`/AD SVD deferred. kb: `pureblas-svd`.

### (historical, Cholesky) generic recursion tuning — CORRECT + AD, maxed ~0.81 before the faer port
First LAPACK routine, `src/lapack.jl`. Recursive (cache-oblivious) Cholesky on the gated L3: split 2×2 →
factor A11, trsm the off-diagonal panel, syrk-downdate the trailing, recurse; unblocked `potf2` base
(≤`_POTRF_BASE`=512, vectorized inner loop). Lower (L·Lᵀ) + upper (Uᵀ·U). **Generic over real T →
ForwardDiff-traceable** (the headline Mode-2 win: differentiable Cholesky, e.g. ∇logdet); BlasReal hits
the SIMD trsm/syrk. PosDefException on non-PD. Correctness vs LAPACK `cholesky` ~1e-16, suite 7031/7031.
**⚠ GATE NOT MET (revisit): n=1024 0.57, n=2048 0.81, n=4096 0.90 vs LAPACK dpotrf** (after the
contiguous-buffer panel below; efficiency grows with n as overhead amortizes). Decomposed (n=2048): trsm
42ms / syrk 33ms (we MATCH LAPACK) / panel 26ms; the ~20ms gap = memory-bound panel (~11) + k=512 trsm
(~9), not syrk. **Tuning done:** base=512 sweet spot (smaller→small-k trsm cost, larger→bigger panel);
**contiguous-buffer panel** (copy strided base block→contiguous, factor, copy back) lifted n=2048
0.70→0.81. **Remaining to gate:** (1) BLOCK the panel within the buffer (cache-REUSE, compute-bound — the
buffered potf2 is still unblocked/memory-bound by volume); (2) the k=512 side-R trsm. Both real multi-step
work; n≥4096 likely gates with just the panel fix. Like dgemm: correct first, dedicated tuning pass next.

**Bench harness `bench/l3bench.jl` (2026-06-30): staged screen→full, faster + more correct.** SCREEN =
one non-po2 size (k=1536) × all variants; full size sweep only on routines that fail the screen. Adaptive
rounds (grow until IQR/median<2%, cap 45 — keeps interleaved-median, no under-sampling). reps right-sized
so one timed call ≳80ms (L3 large-k ⇒ few reps). Line-buffered file output (no grep-in-a-pipe). **Fixed a
real methodology bug:** in-place ops (trmm/trsm) were benched as reps× in-place on ONE buffer → OVERFLOW
to Inf (trmm) / denormal underflow (trsm) corrupting old numbers, and per-call `copy` gave 14–25% IQR.
Fix: reps=1 for in-place with an UNTIMED `reset` (copyto!) per round → pure-kernel timing, IQR 1–2%.
Screen of all 6 L3 routines ≈ 2:10 wall. Usage: `taskset -c 2 julia --project=bench bench/l3bench.jl
[screen|full] [routines...]`. Numerics/StrictMode/suite gates unchanged.



Done (2026-06-29): **gemv + ger, performance gate MET** (`src/level2.jl`) — native API +
`AbstractBLAS2` contract + SIMDBackend; generic `T<:Number` path (AD-traceable) + SIMD fast paths;
StrictMode-audited; correct vs OpenBLAS (all trans N/T/C, alpha/beta, edges, complex geru/gerc).
Full suite 2519/2519. Perf (Zen4, F64, single-thread): **0/39 below 0.96×, min 1.007×, geomean
1.22× — beats OpenBLAS at every size** (16..4096, gemv-N/gemv-T/ger). Kernels (see kb finding
pureblas-gemv): gemv-N = 2 regimes — n ≤ 448 row-block (y in registers), else column-panel
(`_GEMV_NP=8` cols/pass → y re-streamed n/8 times, A in 8 sequential streams; **unmasked full-block**
kernel + masked remainder). gemv-T = column-block (4 dots share each x-chunk) for all n. ger =
per-column axpy. β folded into the SIMD kernels. Public API is `@inline` with explicit kwarg
forwarding (the `; kw...` splat otherwise cost ~200 ns/call — dominated tiny-matrix gemv).

Done (2026-06-29): **symv + hemv, performance gate MET** — symv ≥0.96× for f32/f64 ×
{U,L} across n=16..4096 (geomean 1.20–1.32×); hemv complex/generic (correct vs `Hermitian·x`). symv
reads only n²/2 of A, so the vector re-stream costs more than gemv (naive column kernel hit 0.63× at
n=4096). Kernel (see kb finding pureblas-symv): a **unified fused panel** — gemv-N (yL kept in MR=4
registers across NB=8 cols) + gemv-T (NB dot accumulators), A read ONCE, with the **triangular
diagonal block folded into the same `d_c` accumulators** (one reduction per column + vectorized
diagonal) and an nv-adaptive masked remainder; lower/upper are mirror kernels. Full suite 2734/2734.

Done (2026-06-29): **trmv + trsv, performance gate MET** — all 8 combos (trmv/trsv × N/T × U/L),
f32/f64, n=16..4096: **0/104 below 0.96×, geomean 1.118×**; complex/AD via the generic path. Full
suite 3603/3603. Kernels (see kb finding pureblas-triangular): per-column SIMD (N=axpy via
`_axpy_simd!`, T=dot via `_dot_simd`) + scalar diagonal; large-n **blocked** — diagonal block
(per-column) + off-diagonal **gemv** (reads A once). Lessons: the off-diagonal block must be **TALL**
(N forms organized by column-block) for locality; the tall scatter calls the gemv-N column-panel
directly (n=NB cols would hit the row-block = NB strided streams that thrash on sub-block column
spacing), the T off-diagonal calls the gemv-T kernel directly (skip the ~200 ns kwarg layer);
**per-OP unblock threshold** (measured): trmv-T blocks at NB=64, trsv-T unblocks ≤1024. `_l2_simd_ok`
relaxed to unit-stride `StridedVector` so contiguous sub-views take the SIMD gemv path (general win).

Done (2026-06-29): **packed + banded L2, GATE MET for all 9** (`src/level2_packed.jl`,
`src/level2_banded.jl`) — spmv, hpmv, tpmv, tpsv (packed); gbmv, sbmv, hbmv, tbmv, tbsv (banded).
Full suite 5854/5854. spmv/sbmv/tpmv/tpsv/tbmv/tbsv geomean 1.24–1.51×; **gbmv 0/36 below 0.96×,
min 0.989×** (band 1..256 × n 300..4096). hpmv/hbmv complex/generic. Reuse: packed & band columns are
contiguous ⇒ same per-column kernels with packed/band offsets. gbmv needed 3 kernels (kb finding
pureblas-packed-banded): gbmv-N conv-by-output-block (band≤48); gbmv-T scalar dot (band<W) +
BLASFEO-style x-register-reuse conv (band≥W, `shufflevector` register shift, no gather) + β fused.
Dead ends: dense-routing (0.11–0.28×), per-diagonal/transpose (gather). tpmv/tpsv/tbmv/tbsv have no
LinearAlgebra wrapper → ccall OpenBLAS `_64_` symbols for the gate.

**Core L2 is complete:** gemv, ger, symv, hemv, trmv, trsv + the 9 packed/banded routines.
**L2 rank updates DONE + GATED (2026-07-01):** spr/spr2 (symmetric packed rank-1/2, real) + hpr/hpr2
(Hermitian packed, complex). `src/level2_packed.jl` — per-column contiguous packed-column axpy reusing
`_axpy_simd!` (real SIMD path) + generic scalar (complex / AD). Correct vs OpenBLAS `spr` and a dense
oracle ~1e-16 (upper/lower, s/d/c/z), ForwardDiff-traceable. **spr GATES 1.02–1.09×, spr2 1.01–1.12×
(n=256–4096)**; hpr/hpr2 correct-but-generic (complex SIMD deferred to M5, like the other complex ops).
Native API mirrors `ger!`: `spr!(α,x,AP;uplo)`, `spr2!(α,x,y,AP;uplo)`, `hpr!`/`hpr2!`. **BLAS L1/L2/L3
now complete.** Next: LAPACK breadth (eigensolvers), or M4/M5/M6.

## Small-n gate campaign — ALL L3+LAPACK ops gate 0.96× at n=2–2048 (2026-07-02) ✅ CONTRACT FULFILLED

New standing requirement (user, 2026-07-01): every BLAS-3 and LAPACK routine must gate ≥0.96× OpenBLAS at
EVERY size n=2…2048 — "smaller sizes usually indicate hidden unresolved overheads." Executed overnight
(commits b75b3ff, e5375ff, 86b1db8, c6a5b28, 27e7ba6; suite 7213/7213 throughout).

Final grid (typed harness, interleaved reps+reset medians, Zen4 unpinned — ±0.02 wobble):
gemm/symm/syrk/syr2k/trsm(L,R)/trmm-L: gate at every size, most cells 1.1–3×.
trmm-R: NOW GATES EVERYWHERE — the final cell (1024, was 0.94) closed by PRE-PACKING all of B in
`_trmm_packedR!` (packing doubles as the in-place capture: the separate copy+repack was ~2–3% of runtime).
Final trmm-R row: 2.70 1.45 1.02 1.08 0.96 1.13 1.08 1.06 0.98 0.97 0.97. potrf/geqrf/getrf/gesvd: gate at every size (geqrf tiny-n
2–4×, gesvd n=4 0.40→1.35). **Certify the at-gate cells (trmm-R 512/1024/2048, getrf/gemm 2048, symm 512)
with `sudo bench/cpufreq_lock.sh pin 4500` — the overnight box was thermally wobbling.**

What fixed it (catalog in kb `pureblas-l3-syrk-syr2k-symm`): const-dispatch scratch lookups (IdDict get =
130 ns), cached per-call workspaces (geqrf 5-matrix, gesvd back-transform 32 KB), `_gemm_core!` (kwarg-free
dispatch core) for all internal gemm calls, `_trmm_small!` (materialized-M + K-trimmed unpacked microkernels,
in-place dependency-ordered), syr2k's transpose identity (one gemm instead of two), potrf pad guard %512→%256
+ per-column pad copies, `@simd ivdep` pack_B (a wide-vload transpose pack DISPROVEN: −25% geqrf via
store-forwarding stalls), packed single-pass trmm-R (`_trmm_packedR!`).

## Fleet-gate certification — 3 boxes, per-µarch (2026-07-04) ✅

The per-machine gate (Zen4 dev + Zen3 AVX2 + **Zen5 native AVX-512, added 2026-07-04**) is now certified at
locked freq (boost off). **Finding: the residual profiles are DISJOINT across µarch — tuning does not
transfer, which is exactly why the gate is per-machine.** Full `plots.jl bench` on each; caches
`bench/plots_data_<host>.txt`, per-ISA SVGs.

- **Zen4 (mobile, AVX-512 double-pumped 256-bit):** all-green bar small-n 7640U-noise dips.
- **Zen3 (AVX2):** all-green except documented ceilings — potrf po2-conflict (0.88–0.95; the copy is
  the gap, `d61b332` lower-triangle pad-copy cleared n=2048 & lifted the rest), trmm n=8 (materialize
  tiny-kernel wall), zgemm 0.95–0.958 (16-reg tile), gemvN-512 0.94 (L3 bandwidth), iamax addr-noise.
- **Zen5 (native AVX-512):** clears EVERY AVX2 ceiling (potrf 1.40, zgemm 1.14, trmm 1.09,
  trsm 1.65) but surfaces NEW L2 gaps: **ger n=2048/4096 = 0.71/0.82** (write-bandwidth-bound — likely OB
  non-temporal stores vs our cached writes; reproduced tight on a quiet box, REAL), gemvN-256 0.87, gemm-32
  0.91, symm-256 0.94. Correctness bit-exact (gemm 0, potrf 2.8e-14, zgemm 7.6e-16). Detection auto-adapts
  (W=8, `_INTEL_AVX2=false`). **Next AVX-512-AMD residual pass = ger-first** (its own campaign; the AVX2
  campaign does not carry over). See memory `fleet-gate-snapshot-locked`.

This satisfies M7's stated prerequisite ("start after the Zen3/Zen5 fleet gate runs").

## LAPACK — tridiagonal (gtsv/gttrf/gttrs/pttrf/pttrs/ptsv) — ✅ GATED WHOLE FLEET (2026-07-27)

All six real tridiagonal ops now gate across Zen4 + Zen3 + Zen5, bit-exact everywhere. Authoritative
numbers (`plots.jl group=LP`, geomean/worst over the new `TDSZ` sweep, n = 256…262144 — these ops are
O(n), so `LPSZ` sizes are timer noise for them):

**vs AOCL** (the binding reference for pttrf/gttrf/gtsv):

| | gtsv | gttrf | gttrs | pttrf | pttrs | ptsv |
|---|---|---|---|---|---|---|
| **Zen4** | 1.26/1.21 | 1.59/1.51 | 1.03/1.03 | 1.13/1.12 | 1.00/**0.99** | 1.07/1.05 |
| **Zen3** | 1.27/1.20 | 1.62/1.52 | 1.05/1.05 | 1.11/1.11 | 1.00/**0.99** | 1.06/1.05 |
| **Zen5** | 1.28/1.22 | 1.62/1.54 | 1.06/1.05 | 1.12/1.12 | 1.00/**0.99** | 1.06/1.04 |

**vs OpenBLAS** (the binding reference for gttrs), same column order:

| | gtsv | gttrf | gttrs | pttrf | pttrs | ptsv |
|---|---|---|---|---|---|---|
| **Zen4** | 1.50/1.43 | 1.62/1.54 | 1.00/1.00 | 1.13/1.13 | 1.73/1.68 | 1.36/1.33 |
| **Zen3** | 1.49/1.41 | 1.64/1.53 | 1.00/1.00 | 1.11/1.11 | 1.72/1.68 | 1.34/1.31 |
| **Zen5** | 1.51/1.43 | 1.64/1.57 | 1.00/1.00 | 1.12/1.12 | 1.72/1.67 | 1.35/1.32 |

`pttrs` is 1.67–1.73 vs OB, so **AOCL is its only binding reference**; `gttrs` is 1.03–1.06 vs AOCL and
sits at parity with OB (medians 0.9999–1.004, per-sample spread at n=4096 of 0.897–1.107 — where the
harness flags it, that is a 1e-4 rounding, not a gap).

**Notable: these fixes TRANSFER across all three µarchs** — 1.20–1.22 / 1.51–1.54 / 1.11–1.13 are
near-identical on Zen3, Zen4 and Zen5. That is the opposite of the usual finding recorded above
("residual profiles are DISJOINT across µarch — tuning does not transfer"), and the reason is that these
are dependency-chain and store-stream properties of the generated code, not cache/ISA tuning.

Before: pttrf 0.64–0.69, gttrf 0.95–0.99, gtsv 0.99 vs AOCL. **The bound here is a divide→multiply→subtract
latency chain (~19.5 cyc/elem on Zen4), not flops** — so every lever was about how data moves AROUND the
chain, and none changed the arithmetic. See memory `generic-kernel-codegen-hazards`; the three hazards each
cost ~10 cyc/elem and are generic to the "one scalar loop covers s/d/c/z" style:
a live `fadd x, 0.0` on the real path of a complex-shaped expression (LLVM will not fold it without `nsz`);
a per-element inner loop with a RUNTIME trip count; and re-reading a recurrence variable the previous
iteration just stored. Plus an extra store stream (10.1 cyc/elem — hoisted to a bulk pass at 0.3).

**`pttrs` 0.99 is NOT a gap** and must not be re-chased: PB 12.17–12.29 cyc/elem vs AOCL 12.18–12.33, at
the analytic 2×(mul+sub) = 12 bound (the backward sweep's divide is off the chain). Register-carry and
`upper`-unswitch were both measured and are neutral — LLVM already does them. Memory `pttrs-is-at-chain-bound`.

Correctness: the pre-existing pivot test used `abs` where LAPACK uses **CABS1** (|Re|+|Im|), so for complex
input near-ties chose a different (valid) pivot and the factors/`ipiv` disagreed with `z/cgttrf`. Fixed to
`_l1`; also cheaper (no hypot). Complex path now 1.79–2.06× vs AOCL with `ipiv` matching. This was invisible
until interchange coverage was added — the old test was diagonally dominant only (+272 assertions).

⚠ Gate numbers for these ops MUST come from `bench/plots.jl`; the scratchpad sweep-all-ops-per-process
harness inflates SMALL-n cells — it measured the reference at 3.71 µs for pttrf n=256 where a clean
process measures 2.00 µs, because it times six ops sequentially per size (memory
`adhoc-tridiag-harness-inflates-small-n`). Its large-n cells agree with plots.jl to ~0.5%.

## M4 — multithreading (STARTED 2026-09-16 at user request; the old defer instruction is lifted)

Parallelize the gemm jj-loop, threshold-gated (small sizes stay serial). Per-host tuning. This is
for **absolute throughput / scaling across cores** — NOT for closing an OpenBLAS gap: single-thread
`dgemm` is already at parity (geomean 0.999×). (Earlier note claimed large-n was "single-thread
L2-bandwidth-bound, needs threading" — that was wrong; it was scalar packing, fixed by SIMD pack_A.)

**Requirement (user, 2026-09-16): threading must also be available OUTSIDE Julia**, i.e. through the
trimmed `libpureblas.so`, not only in-process.

### Step 1 DONE — scratch is owned per thread (`5c960578`)

11 process-global scratch owners became `Base.OncePerThread`. Measured lookup 1.51 ns, against
14.71 ns per-task and 0.01 ns for the old global const. Full suite green at `JULIA_NUM_THREADS=4`.

### The `.so` half is BLOCKED UPSTREAM — do not attempt a local fix (user, 2026-09-17)

A juliac shared library is built `handle-signals=no` + `threads=1` **by default**, and Julia stops
threads for garbage collection by protecting a page and catching the resulting fault. With no handler
installed, the second thread that reaches a collection point dies. Step 1 exposed this because
`OncePerThread` can allocate, so kernels gained a collection point the old `const` owners never had.
Measured: old library 8/8 pass, `5c960578` 3/3 segfault, `5c960578` built with
`--jl-option handle-signals=yes` 11/11 pass. Full write-up and the three falsified hypotheses:
`kb/findings/juliac-so-handle-signals-off-breaks-threads.md`.

**We are NOT shipping the flag and NOT patching around it.** The real fix is upstream and in progress:

- [JuliaLang/julia#50278](https://github.com/JuliaLang/julia/issues/50278) — this exact fault; open,
  and it notes that refusing multiple threads is only a partial fix "since foreign threads may become
  adopted nonetheless", which is our case.
- [JuliaLang/julia#61319](https://github.com/JuliaLang/julia/issues/61319) — the umbrella "Julia as a
  library, multi-threading readiness". Lists our blockers by name, including that **ephemeral threads
  do not reuse thread storage or heaps** (we measured this: 31 adopted threads, never a reused id).
  The planned answer is a third mode, **`--handle-signals=minimal`**, which installs Julia's handler
  and forwards everything else to the host's. Unix and Windows in progress, macOS not started.
  **Verified absent in Julia 1.13.0** — `--handle-signals=minimal` is rejected.
- [JuliaLang/JuliaC.jl#152](https://github.com/JuliaLang/JuliaC.jl/issues/152) — runtime thread count
  for a compiled library; open, no solution.

**When `minimal` lands**, this becomes one word in `juliac/build.jl` plus a rebuild, plus a
`pureblas_set_num_threads` `@ccallable` wrapping `set_num_threads` so a C host can drive it the way it
drives `openblas_set_num_threads`. Until then the `.so` stays single-threaded, which is correct and
unbroken: `Threads.nthreads()` is 1 there, so `set_num_threads` clamps to 1 and never creates a pool.
Verified after the refactor — the trimmed library builds and runs from a C host.

**Design consequence to keep:** the worker pool must be **parked and long-lived**, never created and
joined per call — upstream states ephemeral adopted threads leak their storage and heap.

### Step 2 DONE — threaded gemm on a parked pool (Julia side)

**Mechanism chosen by measurement, not by preference.** `bench/probes/threading_forkjoin_cost.jl`, Zen4,
4 workers, pure fork-join cost: `@spawn`+`fetch` 3049 ns · spin pool 570 ns · blocking pool ~4000 ns ·
**hybrid spin-then-sleep 1336 ns**. The deciding number is not the wake but the idle tax — a spin pool
makes an unrelated workload in the same process **3.1-3.4× slower while doing nothing**, hybrid and
blocking cost it nothing. `@spawn` is separately disqualified: it allocates per call, which fails
`gemm!`'s static no-allocation proof (req#10). Full table + the falsified options (Polyester, Octavian,
OhMyThreads — all fail trim or are unmaintained) in `kb/findings/pureblas-m4-fork-join-wake-mechanism.md`.

**Shape.** One split, in one place: the COLUMNS of C, above `_gemm_core!`, so every route below it
(tiny, Strassen, unpacked, blocked) runs unchanged and no borrow is live across the join. Workers
spin-then-sleep; the driver spins with a yield escape (it is inside a blocking call, and `wait`
allocates). One process-wide pool per element type with a single atomic claim: a second concurrent
caller runs serially rather than sharing the pool, which is what keeps it composable.

**`PureBLAS.set_num_threads(n)` / `get_num_threads()`, and threading is OFF until asked.** This is the
`openblas_set_num_threads` shape the user asked for, and it is also load-bearing for the design: the
pool is created by `set_num_threads`, never on the gemm path, so `gemm!` reads exactly one atomic
integer to decide. A `Base.OncePerProcess` on the gemm path would take a lock on first call — see the
JET item below for why that is not survivable.

### ⚠ OPEN DECISION — this is why the work is on branch `m4-threaded-gemm` and NOT on master

`test/dual_tests.jl`'s `@assert_typestable` dogfood on `trmm!`/`trsm!` **fails** with a threaded gemm
reachable from them. It is a JET artifact, not a real instability, and this repo had already diagnosed
the identical thing: `test/Project.toml` records that a lock reachable from a kernel "descends through
`yield()`/`wait()` into Base's `OncePerThread{Task}` scheduler — which JET reports as 'failed to
optimize due to recursion'. **Nothing in PureBLAS is unstable there.**"

Measured, not assumed — three bisects, each one full dogfood run:

| variant | dual dogfood |
|---|---|
| master (no threading) | passes |
| definitions present, call site removed from `gemm!` | **passes** |
| full threading | fails (2 JET reports) |
| full threading with `notify` and `yield` deleted | **passes** |

So the cause is exactly those two scheduler calls, and every threading design has them. The repo's
established remedy is to make the scheduler unreachable, which here would mean not threading at all.

**The blast radius is wider than one item.** The full suite on this branch fails in exactly two places,
both the same artifact with the same "2 JET report(s)" signature, and nothing else:

- `test/dual_tests.jl:487` — `trmm!`/`trsm!` on `ForwardDiff.Dual`;
- `test/strictmode_tests.jl:379` — the eigen family's `test_signatures`, 4 findings: `gehrd!`,
  `ormhr!` and two more, all of which reach `gemm!` for their block updates.

Everything else in the suite passes, including the new threaded-gemm items and the `:checks` dogfood.
So the decision below is not about one awkward test; it is about whether a threaded `gemm!` may be
reachable from routines that carry JET-backed type-stability guarantees.

Three ways forward, and **the choice is the user's** because each one changes either a shipped
guarantee or the milestone's shape:

1. **Thread only at the public `gemm!` boundary** — route the 29 internal `gemm!` call sites in
   `level3.jl` and `lapack/*` to `_gemm_core!`, which several already do deliberately. The dogfood
   stays intact and threading becomes a decision each routine makes explicitly.
   **Now priced, and it is expensive** (`bench/probes/lapack_thread_effect.jl`, frequency-locked, one
   binary with `set_num_threads` as the only difference between arms, so the A/B is paired):

   | op | n=256 | n=512 | n=1024 | n=2048 |
   |---|---|---|---|---|
   | potrf | 1.00 | 1.02 | 1.00 | 1.00 |
   | getrf | 1.07 | 1.28 | 1.38 | **2.22** |
   | geqrf | 1.00 | 1.40 | 1.24 | **1.45** |

   Nothing regresses (worst cell 1.00), so this option would GIVE UP getrf 2.22× and geqrf 1.45× at
   n=2048 to keep a lint clean about an artifact the repo already calls harmless. Note also that
   **potrf gains nothing at any size** — it does not route its trailing update through `gemm!`, so it
   needs its own splitter (syrk/trsm) regardless of which option is chosen.
2. **Narrow the dogfood** for `trmm!`/`trsm!`, citing the recorded artifact. Cheapest, and it weakens
   a real guarantee on a real routine — not something to do unilaterally.
3. **Compile threading out unless a preference is pinned.** Matches the repo's existing pattern for
   this artifact exactly, but the pin tier is the user's, and a default of "off at compile time" makes
   the feature unreachable for anyone who does not pin.

**Measured** (`bench/probes/gemm_thread_check.jl`, 5 threads on 5 physical cores, serial arm is
`_gemm_core!` called directly in the same process — paired, not cross-run):

| n | workers | speedup | | n | workers | speedup |
|---|---|---|---|---|---|---|
| 48 | 1 | 1.00 | | 384 | 5 | 2.67 |
| 64 | 1 | 1.00 | | 512 | 5 | 3.36 |
| 96 | 2 | 1.95 | | 768 | 5 | 3.67 |
| 128 | 4 | 2.85 | | 1024 | 5 | **3.79** |
| 192 | 5 | 2.60 | | 1536 | 5 | 3.13 |
| 256 | 5 | 2.94 | | | | |

Correctness 20/20 shapes (both transpose flags), and **0 B allocated** warm, threaded or not.

**The mid sizes are NOT adjudicable from a single run.** Five runs of identical code, frequency-locked:
n=128 spans 2.71–2.94, n=192 spans 2.50–2.97, n=256 spans 2.73–2.97, n=384 spans 2.67–3.04 — a **±10%
band**, wide enough to bracket any plausible change. n≥512 is tight (512: 3.41–3.42, 768: 3.67–3.74,
1024: 3.61–3.86). So judge a threading change on n≥512 and on the serial control, never on one
mid-size reading; a "regression" at n=256 from a single pair of runs means nothing.

**Three bugs found and fixed while building it**, all recorded because each is a trap anyone would hit:
a bare spin barrier **deadlocked at 399% CPU** (`@spawn` gives no placement guarantee, two workers
shared a thread); a stale event could make a worker **re-run the previous chunk over live output**
(fixed by waiting in a loop around the generation, never on the wake); and a `sleeping`-flag
optimisation that woke only announced workers **hung at `gen=524 done=0`** — deleted in favour of an
unconditional notify, which cannot lose a wake.

### Arena threading repair DONE (2026-09-19) — pin the driver, drop the depth guard

`gemm!`/`_symm!` used to refuse to thread while any arena scope was live (`iszero(_arena().depth)`),
which silently serialised the 16 routines whose L3 call sits inside their own `@scope` (gels!, getri!,
trtri!, potri!, lauum, gehrd, pbtrf, gbtrf, …). Now `_gemm_threaded!` sets `Task.sticky` for the join
and restores it; the arena stays per-thread. Decided by measurement, all on Zen4, `-t 6`:
- `Task.sticky` across the join's shape: **0 of 200 000** yields migrated (unpinned control 151 919).
- The alternative, `_ARENA` as `OncePerTask`: trmm! n=8 **+3.5%** (B/A 1.0346, SE 0.0041), null on
  trmm 32/64, trsm 8/32/64, gemm 8/32/64 — so the pin wins on cost too.
- The arena hazard had never been observed before; `bench/probes/arena_pin_control.jl` **forces** it:
  pin OFF → the driver's scope exit ran on another thread and the next borrow on its old thread
  overlapped a live one (131 064 elements); pin ON → 0, and the driver could not exit under the
  occupying task (the LIFO property, observed).
- Concurrency check under the pin, 24 tasks × 4 rounds vs serial: symm/gemm/getrf/geqrf/potrf and the
  unblocked getri/trtri/potri/gels/dual trmm/dual trsm all **0/96**, with a forced positive control.
- `m3` left `L3Workspace` for the per-task `_m3ws` (held across a public threaded `trmm!` by the dual
  path — a role hazard the guard could never see); `_m3ws` is `@noinline` and a registered alloc
  barrier so the static `gemm!` proof still holds.
Side effect to know: a pinned task's yield hands its thread only to STICKY tasks queued there, so a
`@spawn`ed task can no longer take the driver's thread mid-join (the old probabilistic race control
went blind for exactly this reason and was replaced by a forced one). Per-thread ROLE owners stay
per-task. Full write-up: `kb/findings/pureblas-arena-threading-driver-pin.md`.
**Threaded ratios of the unblocked routines: see the targeted `pb_mt` cells recorded with this change.**

### Still to do on the Julia side

- The threshold `_MT_JOIN_CYCLES` is measured on Zen4 ONLY — req#8(b) needs Zen3 and Zen5
  before it is trusted to extrapolate.
- **Scaling is 55% efficient at n=192 and 73% at n=1024, and chunk imbalance is NOT the reason.**
  Measured the actual split (`_NR = 8`, 5 workers): n=192 → 32/40/40/40/40 columns, 4% above ideal;
  n=256 → 48/48/56/48/56, 9%; n=1024 and n=1536 → 1.6%. Nowhere near the 45% shortfall, so imbalance
  is excluded. Fork-join is excluded too by arithmetic: 1.3 µs against 65 µs of per-worker work at
  n=192 is 2%. The remaining candidate, NOT yet measured, is that a column split has **every worker
  read and pack the whole of A** — at n=192 that is five copies of a 295 KB panel. A two-dimensional
  split (m as well as n) is what would reduce it, and that is a build, not a tweak.
- **Every blocked LAPACK driver now threads for free, and NONE of that is measured.** `potrf!`,
  `getrf!`, `geqrf!` and the rest call `gemm!` for their trailing updates, so on a threaded process
  those updates now split. That may be a large win or a loss to fork-join churn on small trailing
  blocks; the pool claim makes it SAFE either way, but safe is not the same as good. Measure before
  claiming anything about threaded LAPACK.
- trsm/potrf: same splitter, different loop. Not started.
- The gate (`bench/plots.jl`) is single-threaded by construction; threaded numbers need their own view.

## M5 — complex SIMD + multi-ISA dispatch (IN PROGRESS)

Complex-SIMD for complex kernels (was correct-but-scalar → the biggest beat-OpenBLAS opportunity).
Runtime AVX-512/AVX2/NEON dispatch in one build (so a single artifact runs optimally across the fleet).

### Progress (2026-07-04/05)

Complex GEMM family was done earlier (gemm/hemm/herk/syr2k/her2k gate). This session extended the SIMD
complex path across L1 + much of L2. Two portable interleaved-`Vec{2W}` idioms (NO x86 intrinsics — SIMD.jl
`fma`/`muladd` suffice): **swap-pairs** for scalar×vector (scal/axpy) and **interleaved-product** (`x·y`,
`x·swap(y)`, deinterleave only the accumulators) for dot. AVX2 lesson (twice): avoid per-iteration
deinterleave — it starves Zen3's shuffle ports.

- **L1 DONE — all gate both boxes** (commits 5c4e217, c148aa8, 586ced4): nrm2/asum (real-reinterpret,
  nrm2 4–6×), scal/axpy (swap-pairs), dotu/dotc (interleaved-product). Each in @verify_strict + dogfood.
- **L2 gemv N/T/C** (b345b5f): T/C = per-column complex dot (reuses L1 dot) → gate AVX-512 (1.11). N =
  column-panel driver → gates AVX-512 small-mid (0.99–1.02), large-n memory-ceiling (~0.93, mirrors real
  gemvN). **AVX2 gemvN 0.5–0.7 (below gate): shuffle/throughput-bound TUNING residual** — a split-`Vec{W}`
  variant measured WORSE; fma primitives suffice (not intrinsic-blocked). TODO: AVX2 gemvN tuning.
- **L2 geru/gerc DONE — gate both** (3b62394): per-column complex axpy — Zen3 0.97–1.31, Zen4 1.03–1.32.
- **L2 hemv DONE — BEATS OB both** (77d8873): fused axpy+conj-dot column kernel (one A-column read). Zen3
  1.28–1.87×, Zen4 1.21–2.01×.
- **L2 trmv/trsv DONE** (e676b3f): per-column axpy(N)/dot(T/C) reuse, all 48 combos correct. trmv gates
  both (Zen3 0.86–1.68), trsv gates AVX-512 (0.96–1.03), AVX2 0.84–0.94 (sequential solve + complex divide
  — AVX2 residual, but improves scalar 0.57). **⇒ complex L2 essentially complete** (symv skipped — no
  standard LinearAlgebra complex-symv oracle).
- **L3 ctrmm/ctrsm side-L DONE — materialized-gemm bases** (9a5d3b1, b5ad32c): the complex bases re-read A
  n times (trmv/trsv-per-column); replaced with the real bases' strategy — ctrmm: materialize op(A) triangle
  once (`_mat_tri!`+conj) then B:=M·B; ctrsm: invert once via the now-generic `_trtri!` then B:=op(M⁻¹)·B —
  both via the gating SIMD complex gemm (reads A once). Correct nfail=0 all combos both boxes, 0-alloc warm.
  ctrmm Zen4 n=64 0.26→0.79 … 1024 0.97; ctrsm n=512 0.75→**0.97**, 1024→**1.00** (gate). Zen3
  improved but below gate (complex-gemm AVX2 ceiling + trtri/materialize+copyback overhead on small-n).
  NOT in strict dogfood (complex L3 scratch = keyed workspace fallback, 0-alloc but not const-dispatched).
- **L3 ctrmm/ctrsm side-R DONE** (c7ce41a): materialized bases mirroring side-L (B:=B·M / B:=B·op(M⁻¹)),
  nfail=0 all combos. **⇒ triangular complex L3 complete, both sides.**
- **csymm/csyrk/csyr2k ALREADY GATE** (measured csymm 1.08, csyrk 1.05) — they're built on the complex
  gemm/packed kernels. ⇒ **the entire complex L1/L2/L3 surface is now SIMD.**
- **REMAINING (residuals only):** ctrmm/ctrsm **small-n** (64–256, trtri/materialize+copyback overhead) and
  **AVX2** (below gate — complex-gemm ceiling; ctrmm n=512 in-place microkernel would avoid the copyback,
  a deeper rewrite); gemvN/trsv **AVX2** tuning. These mirror the real ops' small-n/AVX2 hard spots.
- **NOT STARTED:** runtime multi-ISA dispatch (AVX-512/AVX2/NEON in one artifact) — detection is
  compile-time per-build today. That's the other half of M5's title; a separate feature.

**M5 core goal ACHIEVED:** the complex surface (was the biggest beat-OpenBLAS opportunity) is SIMD across
L1/L2/L3 — gates/beats OpenBLAS broadly (esp. AVX-512: hemv 2.0×, nrm2 4–6×, most ops ≥1.0×). Remaining is
residual tuning + the multi-ISA-dispatch feature.
- **AVX2 TUNING RESIDUALS:** gemvN (0.5–0.7), trsv (0.84–0.94), ctrmm/ctrsm — shuffle/latency-bound on Zen3;
  fma primitives suffice (not intrinsic-blocked).

Runtime multi-ISA dispatch (below) still not started — detection is compile-time per-build today.

### Original design

**Design ready (OpenBLAS study 2026-07-02, memory `openblas-complex-simd-design`):** pack SPLIT
(de-interleave `[Ar…][Ai…]` once at pack time, NOT interleaved+shuffle — the x86 `vmovsldup` trick
isn't portable); one complex MAC = **4 real FMAs** on `Vec{N,T}` Cr/Ci accumulators; the 4 conj
variants (N/C×N/C) are ONE kernel with the two imag-term signs passed as `Val` params (fma/fnma);
**2 accumulators/tile** → halve the real tile dims for register pressure. Skip 3M/Karatsuba for v1.
Keep the generic scalar path as oracle + AD path.

## ⓘ OpenBLAS-source-informed opportunity scan (2026-07-02)

Studied OpenBLAS `develop` for beat-OpenBLAS wins. Prioritized:
1. **Complex SIMD GEMM (M5) — the standout.** Complex is scalar today; design above is ready. High
   impact (whole complex L3/L2/L1 surface), high effort.
2. **Tall-skinny GEMM — NOT a gap (verified, dismissed).** Hypothesis: our `_use_unpacked` gates on
   `max(m,n,k)` while OpenBLAS gates on volume `M·N·K≤1e6`, so we'd pack tall-skinny that OB runs
   direct. MEASURED on Zen3: PureBLAS already **beats** OB 1.14–2.64× on 4096×8×8-type shapes *despite*
   packing → no action (a switch to volume-gating might help further but the gate is already met).
3. **Small SQUARE gemm n=8 (~0.82 Zen4).** We already skip packing there (`max=8≤128`), so it's
   dispatch/call overhead or mobile-chip noise, not packing — low ROI; revisit if it blocks a gate.
4. **Operation fusion via Mode 2 (structural beat OB).** The native API (no ccall boundary) can fuse
   `α·A·B+β·C` with a following op, gemm+activation, etc. — OpenBLAS can't fuse across its opaque
   C-ABI. Real advantage, but API-design work; schedule when there's a consuming use case.

## M6 — AD rules

`PureBLASChainRulesExt` (weakdep) + Enzyme rules so Mode 2 supports reverse-mode through the in-place
ops. **Not started.** `ext/` holds only `PureBLASForwardDiffExt`; there is no ChainRules extension.

**Forward mode is done and was the blocker.** Until 2026-08-30 only BLAS 1–3 and `potrf!` were generic;
`getrf!`, `geqrf!` and `gesvd!` were signed to `Float64`, so a `ForwardDiff.Dual` hit a `MethodError`
and **LU, QR and SVD were differentiable in neither direction**. All three now accept `T<:Real`
(SVD for singular values; vectors are Float64/complex only and throw rather than silently returning
values). CI-enforced by three testitems in `test/lapack_tests.jl` over
Float64/Float32/Float16/BigFloat — Float32 alone proves nothing, since it is a `BlasReal` and rides the
SIMD kernels.

**Reverse mode does NOT need generic-`T` kernels** and should not be built on them: an `rrule` calls the
fast Float64 primal and defines the adjoint separately, which beats pushing `Dual`s through a scalar
fallback. Sensible first increment: `[weakdeps] ChainRulesCore` + rrules for gemm/trsm/trmm, gemv/ger,
dot/nrm2 and potrf; LU/QR/SVD adjoints second, since that is where the subtlety lives.

**Backlog (requested 2026-11-20 by PureAtomistic.jl, pure-Julia DFT; not scheduled).** Reverse mode
for training interatomic potentials on DFT data. Needs, beyond the first increment: the symmetric
eigen adjoint `Ā = Q(diag(λ̄) + F∘(QᵀQ̄))Qᵀ`, reusing the cluster logic `_syev_pair!` already has
(`F = 1/(λⱼ − λᵢ)`, zero inside a cluster). It is correct for losses that do not depend on the basis
chosen inside a cluster when the cluster is fully occupied or fully empty. A cluster split by the
Fermi level needs smearing; document that limit, do not hide it. Also `sygvd!`, `potrf!`/`potrs!`.
ChainRulesCore ≥ 1.26.3 depends only on LinearAlgebra, so a weakdep extension adds no binary.
The open question is downstream: which binary-free reverse engine consumes the rules (Enzyme and
Mooncake both pull binaries). Measure first: syev adjoint time against the primal, n = 64 to 512.
Estimate (unmeasured): ~1 week BLAS-3 + potrf rules, ~1–2 weeks more for syev/sygvd with
degenerate-eigenvalue tests.

## Higher-order forward mode (backlog)

Requested 2026-11-20 by PureAtomistic.jl (Hessians, phonons, second-order exchange-correlation
kernels). Not scheduled. Today every dual fast path accepts only `Dual{T,V,1}` with `V<:BlasReal`
(`ext/PureBLASForwardDiffExt.jl`; `docs/src/dual.md`). `Dual{T,V,N>1}`, nested duals and hyperduals
take the generic scalar loop, which the published `dgemm1` geomean is ~8× slower than (`dsyev1` ~1.9×).

1. **Nested duals (cheapest; do first).** Widen `_pairT` to accept `V` that is itself a pair type, and
   route `_gemm_dual3!`'s plane products through the public `gemm!` instead of `_gemm_core_out!`
   (which has no pair route). `_syev_pair!` already calls `_syev!` on its value plane, so it may
   recurse with little change (unverified). Risks: `eps` and comparisons on a Dual in the cluster
   test, and the dual `gemm!` frame is already at the compiler's optimization budget
   (`src/blas3/gemm.jl`, comment near the dual entry). Check correctness against generic nested
   ForwardDiff before timing. Estimate (unmeasured): 1–2 weeks for gemm + syev.
2. **N > 1 partials.** L3 generalizes by stacking planes: still 3 real gemms, each N times larger in
   one dimension. `_split2!`/`_combine_dual!` (stride 2) and the 9-slot `_gemm_3m_scratch` pool must
   generalize; L1/L2 pair kernels use an even/odd lane shuffle and need new kernels. Results stay
   bit-identical across thread counts but do not match the N = 1 bits. Do it only if a stacked-gemm
   probe beats generic by a margin near N = 1's ~8×. Estimate (unmeasured): 3–5 weeks.
3. **Coefficient-plane types (downstream proposal).** PureAtomistic.jl is building an isbits truncated
   Taylor type (N inputs, order K, each coefficient stored once) in a small dependency-free package,
   which PureBLAS could support as a weakdep. gemm/gemv/syrk then become real gemms on the planes,
   `C_k = Σ_{i+j=k} A_i B_j`: 3 products for a Dual with N = 1, 6 at order 2, 10 at order 3. Symmetric
   eigen derivatives would come from perturbation-theory rules built from gemm, not from pushing the
   type through the iterations. This generalizes item 2. Layout (PureTaylor, PureAtomistic.jl main
   bdc7c99; the coefficient order is its documented contract): `Taylor{N,K,M,T,L} <: Real`, isbits,
   `c::NTuple{L,T}` of normalized coefficients `∂^α f / α!`, `c[1]` the value. `M` is an `Int`
   bitmask of the variables present (bit i-1 = variable i, N ≤ 63), `L = binomial(count_ones(M) + K, K)`,
   and only multi-indices inside `M` are stored. Order: graded by total degree, descending
   lexicographic within a degree. Product: `C_γ = Σ_{α+β=γ, |γ|≤K} A_α B_β`. Operands may carry
   different masks, so a plane gemm must align planes by multi-index across the union of masks. It also gives the dual paths a route that
   does not need ForwardDiff, whose dependencies include a binary (OpenSpecFun_jll).
4. **Measure first:** extend `bench/probes/dual_gemm_check.jl` and `dual_lp_ratios.jl` to N ∈ {2, 4, 8}
   and `Dual{Dual{V,1},1}`, `arms=pb,generic`.

## M7 — GPU backend (CUDA-first; gate vs cuBLAS, CUTLASS as structural reference)

Requested 2026-07-01 ("extend PureBLAS to run on GPU and match cuBLAS and CUTLASS"). Planned
2026-07-02; **start after the pinned certification + Zen3/Zen5 fleet gate runs** (user decision).

**Hardware:** GeForce RTX (consumer) — NOT Zen4 (verified: no NVIDIA device/driver, only the
AMD Phoenix iGPU), so GPU dev/benching happens on the box that hosts the card. Consumer FP64 runs at
1/64 rate — the FP64 gate is still fair (cuBLAS pays the same rate), but tensor-core paths are where
the CUTLASS fight is.

**Stack (no-Python-compatible, all pure Julia):** CUDA.jl — kernels are Julia source compiled via
GPUCompiler→LLVM→PTX; cuBLAS ships in CUDA.jl's artifacts and its `CUBLAS` wrapper module is the
correctness oracle + gate denominator (exact analogue of OpenBLAS-via-LinearAlgebra on CPU).
Tensor cores via CUDA.jl's WMMA API. Prior art to MINE, not depend on: **GemmKernels.jl** (JuliaGPU;
typically 50–80% of cuBLAS, sometimes parity — below our gate, but its layout/config abstractions are
proven) and **cuTile.jl** (NVIDIA's 2025/26 tile-programming model for Julia, a CUTLASS-analogue —
evaluate at G2 kickoff; if it reaches the gate it may replace hand-rolled WMMA scheduling).

**Delivery: package extension `PureBLASCUDAExt`** (weakdep on CUDA, like the planned ChainRules ext).
Core package stays CPU-only with zero new hard deps. Dispatch on `CuArray` methods of the SAME native
API (`gemm!`, `axpy!`, …) + a `CUDABackend` for the contract layer. **Gate: ≥0.96× cuBLAS, per-GPU**
(extends the per-machine rule; per-GPU baseline files like per-host now). Timing = CUDA events /
`CUDA.@elapsed` with explicit sync + warmup — never CPU timers around async launches.

**Gate scope (user decision): all four tiers** — FP64 SIMT, FP32 SIMT, TF32 tensor-core
(FP32-in/out), FP16/BF16 tensor-core (mixed-precision accumulate). SIMT first (proves the
structure), tensor cores second (the CUTLASS numbers).

Phases (same de-risk logic as M1/M2 — plumbing on easy kernels first, then the flagship):
- **G0 toolchain:** CUDA.jl on the RTX box, pick the cc target, repo CI story (GPU tests can't run
  on GitHub runners — local/self-hosted or tagged-skip).
- **G1 vertical slice:** extension + `CUDABackend` + BLAS-1 (axpy/dot/nrm2/scal…) as simple CUDA
  kernels + a naive gemm. Correctness vs `CUBLAS.*`; event-based bench harness; **gate BLAS-1**
  (bandwidth-bound → parity ≈ free, proves extension load, dispatch, harness, per-GPU baselines).
- **G2 flagship gemm:** CUTLASS's hierarchy is the structure to match — threadblock tile in shared
  memory (double-buffered async-copy pipeline) → warp tile → MMA/FMA fragment. FP32/FP64 SIMT first,
  then WMMA TF32/FP16/BF16. Tile shapes autotuned per-GPU (Preferences knob, like CPU widths).
- **G3 L3 breadth:** syrk/symm/trmm/trsm over the device gemm. ⚠ The CPU L3/LAPACK **drivers do NOT
  port as code** — they lean on host scratch consts, `unsafe_copyto!` pad tricks, per-column scalar
  loops (poison on GPU). The *structure* (recursion shapes, triangle-aware tiling, K-trim) ports;
  the drivers are rewritten device-side with on-device workspaces.
- **G4 LAPACK:** MAGMA-style hybrid (panel factorization on CPU, trailing update on GPU), gate vs
  cuSOLVER — its own sub-project, after G3.

**Portability note (fleet: future Mac M5 → Metal.jl, AMD → AMDGPU.jl):** kernels stay CUDA-native —
a portability layer (KernelAbstractions.jl) typically taxes exactly the few % the gate lives in.
Acceptable for bandwidth-bound L1/L2 if measured free; the tiling structure + test suite are what
Metal/AMDGPU reuse later, not kernel code. GPU parallelism does not touch the CPU
no-multithreading standing rule (that covers CPU threads).

## Next — comparisons and shape audits (queued 2026-11-12)

### Compare against faer (Rust)

faer is the source of the Cholesky and QR base kernels PureBLAS ported, so it is the natural
library-to-library reference for the LAPACK routines. Add it as a benchmark reference, alongside
OpenBLAS, AOCL and Accelerate. Open questions:
- How the bench reaches it. faer has no BLAS/LAPACK C ABI, so it needs a small shim library that
  exports the routines the gate times.
- Which routines it covers.
- Whether it enters the gate (`max` over references) or is reported beside it.

### Compare against Blaze (C++)

Blaze is a header-only C++ library built on expression templates. The claim to check is that it
avoids per-call overhead by compiling small kernels into the caller instead of calling a library
entry point. Two parts:
1. **Benchmark.** Add a Blaze arm through a C++ shim library, on the small and medium shapes where call
   overhead matters.
2. **Check our own call overhead.** Julia callers can inline PureBLAS entry points the same way. Measure
   whether they do:
   - per routine, the cost of the public entry against its kernel on small shapes;
   - which frames stay un-inlined (the BLAS-1 entry-frame finding is one known case);
   - the cost through `activate()`, where the C-ABI boundary rules inlining out.

### Tall and wide shapes — audit square-matrix assumptions

Some kernels and routing predicates appear to assume square operands. Examples:
- a block size or crossover keyed on one dimension;
- a ladder tested only at m = n = k.

A square ladder cannot catch these, because every dimension tracks the others. Downstream solvers make
exactly the shapes that expose them:
- PureDAQP's gemv on 553 rows by 1–553 columns;
- PureDAQP's gemm with 1–2 rows of C against a 988×553 operand;
- PR #107, which fixed one such shape (a single row or column of C).

The work:
- Audit every size-keyed predicate and blocking parameter for m ≫ n, m ≪ n and k ≪ m, n.
- Add tall, wide and thin-k shapes to the gate ladder.
- Treat a kernel that is correct but slow off the diagonal of shape space as a gate miss.

### User-submitted results (needed by the first public release)

Our fleet covers only a few CPUs. Users should be able to run one function on their own machine and
send the result back, so that we see CPUs we do not own. The function:
- runs a short, fixed benchmark subset against the BLAS their Julia already ships;
- records the CPU model and features, the core count, the OS, the Julia version and the PureBLAS
  version;
- writes one file the user can inspect before sending.

The file holds no personal data and nothing outside that list, and sending it is the user's choice.
Still to decide:
- the submission channel (for example a GitHub issue template the file is attached to);
- how submitted results feed the gate and the tuning.

**It must give usable numbers on an unlocked CPU,** because users cannot lock their clocks (no root,
laptops, boost, thermal limits). The repo already measures this way in `tune!(unlocked = true)`; the
user benchmark reuses that method rather than inventing one:
- **Report ratios, not absolute times.** PureBLAS and the reference BLAS are timed alternately in one
  process (ABBA order), so both see the same clock state, and the result is their ratio.
- **Count cycles where the platform allows it.** A cycle count does not change with boost, so the ratio
  holds when the clock moves.
- **Detect drift and drop the cell, never average it in.** Record the clock state before and after each
  cell; a cell whose arms ran at different clocks beyond a tolerance is marked unusable, not reported.
- **Tighter rules than the locked fleet:** more rounds, a smaller allowed drift, and a larger margin
  before a difference counts. Each result is stamped as unlocked.

The file then reports which cells were usable, so a noisy machine sends fewer cells rather than wrong
ones.

### Sweeps — measure less, in the right places

Today's sweeps spend the same effort everywhere. Two changes:
1. **Sampling time follows the cell.** A small matrix needs many short samples and a short window; a
   large one needs fewer, longer samples. The budget per cell should come from the call's own time
   and spread, not one fixed setting.
2. **Cells go where the behavior changes.** Most of a size ladder is smooth. The changes happen at
   seams:
   - routing crossovers;
   - cache capacities;
   - tile and vector-width multiples;
   - power-of-two leading dimensions.

   Sample densely on both sides of each seam and sparsely between them, so a sweep finds the kinks
   with fewer cells. This extends the existing backlog item on selective re-gating and adaptive
   rounds.

### Prefetch policy — one derived distance rule

Every kernel calls the one `_prefetch` helper, but each picks its own distance and its own on/off
switch:
- gemv-T chooses among measured candidates (`_GEMVT_PF`);
- ger uses `_GER_PF_BYTES`;
- complex gemv uses 3 × 2W elements, and zhemv uses `_ZHEMV_PF_TILES`;
- the trsm/trmm panels use a literal 64 bytes per row, not `_CACHELINE`;
- `_CGEMVT_PF`, `_CGEMVN_PF` and `_ZHEMV_PF` are `_vwidth(Float64) == 4`, which is a lookup on
  vector width and not a physical criterion.

Replace these with one function, e.g. `_pf_distance(bytes_per_iteration)`: far enough ahead to
cover memory latency at the rate the loop consumes data, rounded to whole cache lines, and zero
where the hardware prefetcher already keeps up. Memory latency is not a detected const today, so
first establish whether the rule can be a Derive over detected consts or needs one measured value.
Every kernel the change touches needs a gate check.

## Later

ARM/aarch64 trim build for the Mac M5 (cross-compiled .so/.dylib). SparseArrays interop; CHOLMOD /
sparse Cholesky.

**Unbuilt surface (not yet milestoned):**
- **Eigensolvers** — `syev`/`heev` (symmetric/Hermitian), `geev` (general), `gees` (Schur). The largest
  missing LAPACK chunk; no milestone yet.
- **C-ABI completions** — L3 `dgemm_64_`/`sgemm_64_` char args + hidden Fortran string-length args
  (the L3 ABI M1 deferred). The 4 complex-dot symbols are **DONE**: retstyle verified NORMAL (returned
  by value in xmm0:xmm1, not via an f2c hidden pointer), `@ccallable` in `cabi/cabi_cdot.jl` and
  registered at `cabi_forward.jl:59-60`.
- ~~**Generic/AD paths** for QR/SVD~~ — **DONE 2026-08-30** for `T<:Real`: `getrf!`, `geqrf!` and
  `gesvd!` (values) accept any real element type, CI-enforced over Float64/Float32/Float16/BigFloat.
  Singular VECTORS remain Float64/complex only and throw on the generic path; they need a generic
  `orgbr` plus vector-carrying `bdsqr` rotations. Complex generic-`T` is untouched.
- **`hpmv` packed panel** and **`hpr`/`hpr2` complex SIMD** — currently per-column / generic.

### Tooling backlog

- **The in-window clock sampler is bounded at ~1%, and that is below the gate's resolution (measured
  2026-10-11).** `Measure._khz` reads `/proc/self/stat` field 39 — the calling thread's core — and it
  samples BEFORE and AFTER each window, never during it. So the figure recorded for a threaded cell is
  the driver's core between windows, and a package limit that binds only while six cores are loaded
  would not appear in it. That is the gap; here is its size, pin against achieved-under-load:

        Zen4  pin 3501  loaded min 3468   0.94% under
        Zen3       pin 3701  loaded min 3659   1.13% under

  Under 1.2% on both locked boxes, against a gate adjudicated at two significant digits — so sampling
  around the window rather than during it cannot move a verdict, and `verify-mt` (run before every
  measurement, and before and after every sweep group) is what bounds it. **Not worth a format
  change**: adding a during-window field would alter what every cached arm's anchor means, or add a
  field the ledger and `plots.jl` must both parse, to correct an error smaller than the rounding.
  Revisit only if a box appears whose loaded clock sits further than ~2% below its pin while still
  passing `verify-mt`.

- **33.7 GB of orphaned precompile temp files to delete across the fleet (found 2026-10-11).**
  `fleet_freqlock.sh verify-mt` backgrounded a load and killed it mid-precompile, and a precompile
  worker writes a temp pkgimage that only its parent installs — so every call discarded ~300 MB and
  left the file behind. Fixed in `5f4bcb6e`/`b09d1637`; the accumulated files are still on disk:

        Zen4  77 files  14 G       Zen3  64 files  12 G       Zen5  40 files  7.7 G

  against 9-10 installed `.ji` each. They are `~/.julia/compiled/v1.13/PureBLAS/jl_*` and are inert
  garbage, but a delete must skip any file a live precompile is writing — filter on mtime, and not
  while a box is precompiling. Needs the user's go-ahead; it is a three-box delete outside the repo.

- **Re-evaluate the gating strategy — a full sweep is too slow to run casually (raised 2026-09-03).**
  MEASURED on the 2026-09-03 fleet refresh: Zen5, full rebuild (every arm interleaved). The rate
  DECAYS through the sweep as it reaches larger `n` and the LAPACK ops, so quote an interval rate, never
  cells-done ÷ elapsed-since-launch:
    343 cells @ 10:23, 496 @ 11:42  ⇒  **1.94 cells/min over that interval**, vs ~4.0 averaged from the
    start — the early average overstates throughput by ~2× and understates the total by hours.
  At the interval rate the 930 cells take **~6-8 h** on that box. With 3 arms × 8 rounds a cell is ~24
  timing windows, so ~1.3 s per window at the later sizes. The `arms=pb` merge path is ~3× cheaper
  (Zen3: 930 cells in ~86 min at a higher clock), but a *full* rebuild cannot use it — `plots.jl`
  refuses a partial arm set on a full run, correctly, because it would drop the reference arms.
  The cost is real enough to discourage re-gating, which is the wrong incentive when the gate is the
  project's core contract. Directions, roughly by value:
  1. **Selective re-gate driven by a source-dependency map.** The report already gestures at this — its
     STALE(c) legend says *"if nothing in that file list can reach this op, the number still stands."*
     Formalise op → source-files, then a commit range determines the ops that actually need re-measuring.
     Most commits touch a handful of files; this is the difference between 4 h and minutes.
  2. **Adaptive round count.** Rounds are fixed at 8 regardless of how decisive the cell is. A cell at
     1.40× is settled after two; one at 0.998 may not be settled after twenty. Stop when the median's
     interval clears (or fails to clear) `GATE_MIN`, with a floor and a cap. Must keep the estimator
     median and stay inside `test/estimator_lint.jl`'s rules — this is a stopping rule, not a new
     estimator, and it needs explicit approval before anyone writes timing code (CHAIRMARKS ONLY).
  3. **Cost-aware budgeting.** Cell cost scales with `n`, so a few large-`n` cells dominate the wall
     clock. A per-cell time budget would spend the sweep where the gate is actually in doubt.
  What NOT to do, both already established: do not parallelise within a box (a contended L3 skews the PB
  and reference windows unequally — the contention guard exists for this), and do not drop arms on a full
  rebuild (that is the refusal above, and cross-run references are what made Zen5's cache
  unusable in the first place).

- **The dual groups have no threaded reference, so DL* cannot be gated with threads on.**
  OpenBLAS and AOCL implement no dual-number arithmetic, so there is no vendor arm to compare
  against at any thread count. `DL1`'s reference is the arm `generic` — LinearAlgebra's own fallback
  over `Vector{Dual}`, a different Julia *implementation* rather than a different BLAS — and it is
  single-threaded. A `pb_mt` arm divided by `generic` is therefore threaded ÷ serial: the ratio rises
  with the thread count whatever PureBLAS does, which is the same flattering-the-numerator error that
  a throttled reference produces. `bench/fleet_refresh.sh` keeps the dual groups out of a threaded
  group list for this reason, and `_gemm_dual3!` calling `_gemm_core_out!` means the dual gemm plane
  products do not thread anyway.

  What a defensible dual threaded number needs, roughly by value:
  1. **A derived reference from the real threaded vendor arms.** A dual `gemm` over `Dual{T,N}` does
     the work of `1 + N` real `gemm`s on the value and partial planes, so `(1 + N) ×` the cached
     `max(openblas_mt, aocl_mt)` time for the same shape is a reference with no new measurement at
     all — it prices what a dual product *should* cost on that silicon. Needs the multiplier argued
     per op (`trmm`/`trsm`/`syrk` have their own plane counts), and it is a roofline, so it belongs in
     its own view rather than beside a measured arm.
  2. **Self-speedup as the reported figure for DL\*.** `pb_mt ÷ pb` within one run is honest and
     already measurable. It scores scaling, not competitiveness, so it cannot carry the gate — state
     that wherever it is published rather than letting a reader read it as one.
  3. **A threaded `generic` arm.** Thread LinearAlgebra's generic fallback in the harness so the
     reference matches the arm's thread count. This means authoring a reference implementation whose
     parallel efficiency then decides PureBLAS's score, which is a conflict the other two avoid.

### Wishlist

- **Pure-Julia reimplementation of BLASFEO kernel ideas.** BLASFEO (github.com/giaf/blasfeo, BSD-2)
  hand-tunes small/medium-n dense kernels in asm and reaches MKL-level GFlops — *but* its headline speed
  comes from **panel-major storage** (pre-packed, no runtime packing), which PureBLAS's column-major
  drop-in contract can't adopt. What transfers is the **kernel STRUCTURE** (register-block shapes, loop
  order, accumulator counts, prefetch placement, small-n no-pack microkernels, its strong `dtrsv`/`dgemv`
  level-2 kernels) reimplemented in SIMD.jl/LLVM — our small/mid-n overhead regime is exactly its domain.
  License is a non-issue: BSD-2 permits derivative work with attribution, and reimplementing the
  *algorithm* isn't even a copyright question (ideas aren't copyrightable) — **attribution to BLASFEO is
  the right thing to do regardless, and the user has OK'd giving it.** Pull relevant pieces into PureBLAS
  *now* wherever a Fable-mapped technique measurably closes a gate on locked HW; the broader systematic
  port (or a dedicated panel-major sibling package for the embedded-optimization use case) is a future
  project. Reference-only — never a C/asm dependency (pure-Julia). See the Fable BLASFEO technique-map.

## SME across the full surface (Apple Silicon)

**Target:** median ratio ≥ 0.9, per op. Medians, not worst cells — the worst cell is almost always a
size below `_SME_MIN`, where SME cannot apply at all and the deficit is per-call overhead, a
different project. Full gating is a second round.

**The reference is chosen PER CELL, by whether SME applies to that cell:**

| cell | reference |
|---|---|
| SME eligible | `max(OpenBLAS_mt, Accelerate)` |
| SME declines | `max(OpenBLAS_1t, Accelerate)` |

A cell SME cannot take runs single-threaded NEON, and holding that to a twelve-core reference
measures the absence of a kernel rather than the quality of one. A cell SME DOES take is a fair
fight against every core the box has, because one coprocessor is what it is spending. The ratio is
computed per cell against its own reference; the median is then taken over cells, so one op can span
both regimes — `gemm` is SME above n=96 and NEON below n=48, and each of its cells is judged
against what it actually competes with.

This is not the shipped gate (`bench/gatecrit.jl`), which is worst-cell against one reference set.
It is a campaign target, and the two must not be conflated in any published table.

**Three mechanisms, and which one a routine wants decides the work:**

| mechanism | rate (M6) | suits |
|---|---|---|
| `fmopa` outer product | 549 GFLOP/s | rank-k updates — Level 3 |
| `fmla` into ZA | 1013 GB/s | a small result held in ZA while a large operand streams — Level 2 |
| ZA transpose | 80 GB/s | packing (already used by the gemm packer) |

SME is Float64-only (`FEAT_SME_F64F64`). That is not a limit on the complex and dual phases: both
decompose into REAL products — `_gemm_3m!` into three, `_gemm_dual3!` into three planes — so they
inherit SME if and only if those products reach an SME-eligible call. Those phases are expected to be
routing, not kernels.

### Step 0 — make the target computable

Neither reference set is computable today: the Apple cache holds a single-threaded OpenBLAS arm and
no threaded one. Measure `openblas_mt` across every group before anything else — the per-cell rule
above needs BOTH arms present, since a single op draws on each depending on the size.

Measured for gemm already, and it sets expectations: OpenBLAS on 12 cores reaches 309-370 GFLOP/s
(a 4.7-5.7x self-speedup, not 12x), against 504 for one SME unit. Accelerate is the binding
reference for gemm at every size. Where SME does NOT apply, the threaded arm will bind instead, and
that is where this target is harder than the single-threaded one it replaces.

### Phase 1 — real: L1, L2, L3, LP

Current medians vs Accelerate (single thread; the bar moves once step 0 lands):

    L3   gemm 0.90   symm 0.77   trsmR 0.57   trsm 0.46   trmmR 0.27   trmm 0.23
         syrk 0.13   syr2k 0.14
    LP   getrf 1.41  gesvd 0.99  geqrf 0.99   potrf 0.55
    L2   symv 1.15   spmv 1.05   trsv 0.95    sbmv 0.78    trmv 0.67
         gbmvN 0.46  ger 0.37    gemvT 0.34   gemvN 0.17
    L1   nrm2 1.96   axpy 1.19   dot 1.09     asum 1.00    iamax 0.93   scal 0.83

Moved since that table was taken (re-measured with every arm in one run, so the cells are
adjudicable; the other rows are older and were not re-measured with it). Note the table above is
headed "medians" but its `syrk 0.13` is a WORST CELL — syrk's median was 0.52 at that point — so the
two sets of figures are not comparable row by row:

    L3   gemm  median 0.90 -> 0.92   worst cell 0.19 -> 0.248
         syrk  median 0.52 -> 0.56   worst cell 0.155 -> 0.149 (flat, inside a 0.066 spread)
         trsm  median 0.46 -> 0.52   worst cell 0.264 -> 0.270

1.0  **✅ READ A IN PLACE INSTEAD OF PACKING IT (2026-09-28).** For `op(A) = A` a packed A panel is a
     pure strided copy of the operand, so the macrokernel reads A itself once its four address
     strides are runtime arguments — which costs nothing (0.994-1.018 against the constant-stride
     IR, bit-identical). Packing A was 17% of the gemm at n=128 and its panel writes also evicted B
     and C, so removing it is worth far more than the copy: packed/in-place 2.08 at n=64, 1.42 at
     n=128, 1.20 at n=100. Capped at TWO L1-fuls of A block: four sat on the 1.05-1.06 edge of its
     own table and `symm` at n=256 measured 0.936 there against 1.006 one step in. A cut validated
     on SQUARE problems locks block area and stride together (`lda == n`) and never tests the narrow
     window into a wide matrix that a recursion actually hands the kernel — sweep a cut against its
     real callers, not only the routine it was written for.
     The kernel's depth COUNT and a panel's depth STRIDE are now separate, so a ragged k runs `kce`
     steps rather than `kpad` — that admits the route at any k and drops the padding `fmopa`s from
     the packed route too. See `kb/findings/sme-read-a-in-place-instead-of-packing.md`: the
     crossover is ADDRESS ALIASING rather than block size, and `_alias_ld` cannot express it here
     because `_L1D_ASSOC` reads a CPUID leaf aarch64 does not have.
1.0a **✅ AND THE SAME FOR B, ON THE N,T FORM (2026-09-28).** The transpose condition mirrors: the
     kernel wants NR contiguous values of B per depth step, a ROW of column-major B, which is
     strided when B is k x n and contiguous when B is n x k. So B needs `op(B) = B'` where A needed
     `op(A) = A`, and the N,T form gets both — that is what `_syrk_gemm!` issues at trans='N' and
     `_gemm_accR!` at transA='T'. B is the cheaper side to pack (once per (jc,pc) against once per
     (jc,pc,ic)), so the win is smaller but not small: gemm N,T 2.37/1.40/1.34 at n=64/128/160,
     syrk N 1.37/1.55/1.31 at n=128/160/256. Nothing regresses. It moves NO gate — syrk binds at
     n=50 where `50 % NR != 0` declines the route — but syrk@128 went 0.295 -> 0.402 and syrk@256
     0.447 -> 0.601.

1.0b **⛔ FALSIFIED: "cut the ~13% driver overhead at n=128" — there is no driver overhead.** Measured
     layer by layer (`bench/probes/sme_driver_overhead.jl`, each row calling one layer directly),
     `gemm!`'s kwarg entry, its argument checks and `_gemm_core!`'s routing together cost **-0.18 us
     at n=128** — nothing outside noise. The 13% was the B PACK attributed to "driver", and in the
     N,N form that pack cannot be removed the way A's was: `fmopa` needs NR values along B's n
     direction at one k, and those are strided in column-major B whatever ZA slice orientation is
     used. Against a 0.88 us gap to Accelerate at n=128 the budget is: B pack 1.60, tile grid above
     the 1-fmopa/cycle floor 1.69, workspace+ccall 0.32, entry ~0. Holding the grid at 8x8 tiles and
     moving only `kce` shows the grid's deficit is NOT a fixed prologue (per-tile overhead grows,
     15.7 ns at kce=8 to 53.8 at kce=512) — it is ~1.3 us of C stores at ~98 GB/s, which is
     irreducible, plus ~7% per depth step. Counting the C write, the grid sits 0.4 us off its true
     floor. **The remaining target at this cell is the B pack, not the driver and not the kernel.**

1.0c **✅ RAGGED EDGES ARE PREDICATES, AND THE SCALAR B PACK IS GONE (2026-10-08).** The small cells
     were not kernel-bound. Decomposed on the gate's own shape (`bench/probes/sme_small_decomp.jl`,
     per call): at n=50 the tile grid was 0.89 us of a 4.47 us driver — the padded-C scratch copies
     were 2.55 us, the scalar `_sme_pack_B_edge!` 0.87, and m=50 ran as 48+2 because MC rounded down
     to a tile, so there were two macrokernel calls and two pads. At n=100 copies plus scalar pack
     were 8.2 of 13.6 us; at n=1000 the scalar pack alone was 275 us. Three changes, all in
     `sme_kernel.jl`: the ZA transpose packer loads under `whilelt` predicates, so a ragged k or n is
     packed by the same kernel as a whole one and the scalar edge pack is deleted; the macrokernel
     takes `mrem`/`nrem` and predicates the C slices and A loads of its edge tiles, so an edge tile
     writes C directly and the scratch tile and both copies are deleted — which also frees the
     in-place A route from its whole-tile condition; and MC rounds only on a real split, as KC
     already did. Gate shape (`bench/probes/sme_gate_shape.jl`, fresh session, first probe, medians
     of 64, per call, no frequency lock on this box so every figure is directional):

         n        32     50     100    128    256    512    1000    1024
         before  0.547  5.275  14.41  10.78  93.9   575    4438    4520   us
         after   0.536  1.611   6.06  10.62  89.3   572    4093    4500

     Against the cached references that is roughly 0.22 -> 0.71 at n=50, 0.36 -> 0.84 at n=100 and
     0.86 -> 0.94 at n=1000; the cells want a `plots.jl` re-measure before any table is updated.
     Validated against an independent scalar reference over 256 ragged/transposed/alpha-beta cases
     (worst 1.5e-15), views with an untouched halo, bit-identical at 1/2/4/6 threads, 0 B at steady
     state (`bench/probes/sme_validate.jl`).

     ⚠ THE TRAP, so it is not re-walked: the kernel emits a whole-tile body and an edge body and
     picks one per tile. When both ended in the same unrolled store epilogue, LLVM tail-merged the
     two into one block of 32 `phi <vscale x 2 x i1>` — 32 predicates live across the k-loop
     against 16 predicate registers — and EVERY tile, whole ones included, ran 5x slower. A single
     body with one `select` per slice avoids the phis but keeps the 32 predicates live across the
     k-loop and costs whole tiles 2.6% at kce=128 and 11% at kce=50
     (`bench/probes/sme_macro_variants.jl`). The shipped edge body loads and stores its live columns
     in a loop with a register slice index, so only `prlo`/`prhi` are live and there is no common
     tail; whole tiles then measure identical to the pre-change kernel (8.79 vs 8.85 us on 8x8 at
     kce=128). What remains at n=50/100 is the kernel's own tile occupancy — a 2-row remainder still
     costs a full row of tiles — and the per-call floor; the B pack at tile-exact n is unchanged.

1.1  **~~Integrate the gemv prototype~~ — ALREADY DONE, and this item was stale.** The SME gemv is
     live: `level2.jl:1968` asks `_sme_gemv_eligible` and calls `_sme_gemv!`, landed 2026-09-25 in
     #2. The item said "it is not wired in", which was true when written and had not been revisited.
     **The gemvN/gemvT figures quoted anywhere above are older than the integration** — the L2 cells
     were measured 2026-09-22 at `76cac7b6`, three days before it landed, so `gemvN 0.17` and
     `gemvT 0.34` describe code that no longer runs. L2 needs re-measuring before any gemv gap is
     ranked or worked on. (`bench/cache_staleness.sh` reports this now that it runs on macOS at all;
     it was silently answering "no cache files found" on this box until #19.)
     **Re-measured: L2 median 0.930, 62 of 109 cells at or above 0.9, `gemvT`'s worst cell 0.335.** So
     L2 is close to this phase's 0.9 target, and any table above that still ranks it the worst group
     in the library is reading the pre-integration figures.

1.2  **~~Re-derive the Level-3 pack cutoffs~~ — BOTH HALVES LANDED, in opposite senses. What remains
     is a different item; see below.** The original read: `syrk`/`syr2k` did not move when gemm went
     from 44 to 500 GFLOP/s (0.13 and 0.14 before and after) because they take a private packed path
     above a size cutoff, and `_symm!` chose the packed path for the same reason.

     **symm — the packed route is GONE, not re-cut.** `level3.jl:7388` is now a header on the
     dispatch: *"REAL symm ALWAYS MATERIALIZES, and the packed symmetric kernel is not on its route at
     all."* symm has gemm's flop count (2·n²·m — symmetry saves A-traffic, not arithmetic) and the
     packed kernel measured 16.8% slower than gemm at n=2048 and 30.4% at 4096; re-measured on the
     gate 2026-09-20, packed against materialize read 1.041 / 1.133 / 1.278 at n=1024/2048/4096, all
     against packed. The replacement is the unconditional `_symm_materialize!` at `level3.jl:7420`,
     whose O(n²) cost against an O(n³) product is ~0.7 ms of 415 ms at n=2048, i.e. 0.16%. Complex
     keeps packed paths; the real ones are gone (`level3.jl:7400`). ⚠ `_symm_packed` does not appear
     anywhere in `src/` — not even as dead code — so this item as written sends a reader looking for a
     route that does not exist.

     **syrk — the cut was re-derived, and the remaining work is a KERNEL, not a cutoff.**
     `_SYRK_SME_MIN` is `2 * _SME_MIN_EXACT` = 96 (`level3.jl:6822`), derived rather than fitted:
     `_rksplit` halves n onto a whole SME tile, so the first off-diagonal block clears the tile-exact
     floor exactly when n ≥ 2·`_SME_MIN_EXACT` (`level3.jl:6795`). Measured against Accelerate: n=128
     went 0.13 → 0.26, n=256 0.15 → 0.41, nothing regressed. **What is left is raggedness, not
     sizing:** a ragged n hands its first block a non-tile-multiple width which the floor rejects
     again — n=100 splits 48+52 and misses where n=128 splits 64+64 and does not, and n=100 moved only
     0.13 → 0.14. Closing it needs a kernel that accepts a non-tile-multiple shape. That is a larger
     item than this one was.

1.3  **ROUTE `trmv`'s off-diagonal to the ZA-accumulate kernel — do not port a second one.**
     Amended 2026-09-26 after measuring; the original read "port the ZA-accumulate kernel to `symv`
     and `trmv`", and routing turns out to be the cheaper half again. Measured, pb/accelerate:

         n      128   256   512  1000  1024  2048  4096
         ratio 1.81  0.68  0.24  0.17  0.16  0.40  0.70     gate 0.158 at n=1024

     The hole is n = 512…2048 and it is CACHE-RESIDENT — A is 8 MB at n=1024, inside this chip's
     20 MB L2 — so it is not a DRAM roofline. Our `_trmv_fused8!` peaks at 110 GB/s where the SME
     kernel's own measured `fmla`-into-ZA figure is 1013 and Accelerate reaches 977.

     THE OFF-DIAGONAL SCATTER IS NOT REACHABLE FROM trmv-N, and the source says so already —
     `_trmv_blk!`'s own comment records that the "diagonal + tall-scatter structure no longer
     exists on the N path". Real trmv-N takes `_trmv_fused8!` at every n, and
     `PUREBLAS_FORCE_trmv_fused_min` selects `_trmv_simd!` versus fused8, never the blocked
     structure. `_tri_scat!`'s live caller is `_trsv_blk!`, not trmv. So a routing change to the
     scatter lands on trsv — which currently PASSES — and does nothing for the red routine.

     What IS established: SME gemv beats `_gemv_n_paneldrv!` by 5–9x at the shapes a scatter
     issues (512x64 → 0.19, 960x64 → 0.19, 1024x512 → 0.12). The kernel is worth reaching; the
     question is which caller can reach it.

     BEFORE ANY FURTHER A/B HERE, GIVE `_sme_gemv!` AN EXECUTION WITNESS. `_SME_CALLS` is bumped
     only inside `_gemm_sme!`, so the gemv kernel has none and a dead branch reads as a null
     result. This was caught by a control — a plain `gemv!` also reported zero SME calls, which is
     impossible if the counter covered gemv.

     A constraint that will apply whenever a caller is found: a scatter accumulates (β = 1), and
     `_sme_gemv_shape_ok` admits a non-multiple row count only when β = 0, because the trailing
     rows are covered by an overlapping block. So its `m` must be a whole multiple of
     `_SME_GEMV_BLK` = 32.

     `symv` is already 1.15 and is only to be HELD, not improved — and it is on the MT campaign's
     threading list, so coordinate before touching it.

1.4  **Measure before writing** for `ger` (0.37), the banded ops, and L1. `ger` reads AND writes A,
     so it is memory-bound both ways and ZA may not help; `dot`/`nrm2`/`asum` accumulate and are the
     only L1 candidates. `axpy`/`scal`/`copy`/`swap` hold nothing in ZA and are out of scope.

1.5  **LP routing.** `getrf` is already 1.41 and `geqrf`/`gesvd` 0.99, all inherited through gemm.
     ⚠ **The `potrf` half of this item rests on a false premise.** It read *"`potrf` at 0.55 has
     private leaf kernels — the same class of problem as syrk."* The cell the gate reads does not go
     through those kernels: `lapack.jl:13` states that *"the GATED F64-lower-strided path uses
     `_potrf_f64_lower!` (faer) and NEVER reads this"* of `_POTRF_BASE`. That path reaches `trsm!` and
     `syrk!` through `_chol_hyb_f64!`, and syrk has had an SME route from n ≥ 96 since 1.2 landed — so
     potrf's large trailing updates already inherit SME. The quoted 0.55 is also from `cc154a7d`
     (2026-10-04) and predates nothing relevant, but the diagnosis is wrong even where the number
     stands: it is not a measurement of a serial private-kernel path. Re-rank this against the current
     cache before working it.

**Exit:** L3 and LP medians ≥ 0.9; gemv/symv/trmv ≥ 0.9; L1 and ger reported with evidence either
way, including a negative result.

→ Fable adversarial review → fix

### Phase 2 — complex: CL1, CL2, CL3, CLP

Test the hypothesis before writing anything: does `_gemm_3m!` already reach an SME-eligible call?
Its three real products are ordinary gemms. If they do, complex inherits SME today and the phase is
verification; if they do not, the fix is a predicate.

→ Fable adversarial review → fix

### Phase 3 — dual: DL1, DL2, DL3, DLP

Same hypothesis for `_gemm_dual3!`'s three plane products. The constraint is Mode 2: `sme_tests.jl`
currently ASSERTS that Dual keeps taking the generic path, so admitting it means rewriting that
contract deliberately rather than discovering it broke.

→ Fable adversarial review

### Rules this campaign binds itself to

Each came from a defect shipped earlier in this work, not from principle.

1. **Sample every n before deriving a cut, not every other one.** `_SME_MIN = 3*MR` was derived from
   a 2-step sweep that read 48, 56, 64 and concluded every size above 48 wins. It regressed gemm@50
   by 38%. The dense sweep found 49 at 0.44, and that the old `4*MR` was unsafe too (n=65 at 0.67).

2. **Routing before kernels.** Every large miss found so far has been a predicate, not arithmetic:
   `syrk` bypassing gemm, thin shapes at 0.14x because `max(m,n,k)` admitted them, threaded `syr2k`
   returning a WRONG ANSWER because a chunk hardcoded a kernel instead of asking serial's route.

3. **When you fix a cost, re-test the workarounds built around it.** Every cutoff derived against a
   44 GFLOP/s gemm is suspect now, and `_symm!`'s comment says so in as many words.
