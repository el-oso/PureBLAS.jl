# THE GATE CRITERION — SINGLE SOURCE OF TRUTH. Every tool that prints PASS/FAIL, colours a coverage
# cell, or counts a miss must go through here. Do not re-spell the comparison inline: before this file
# existed the literal `1.0` appeared in plots.jl, gate_misses.jl, gate_gaps.jl, coverage_ops.jl,
# coverage_routing.jl and adjudicate.sh, and changing the rule meant finding all six.
#
# THE RULE (user decision, 2026-08-18): PB / max(OpenBLAS, AOCL) passes when the ratio **rounded to two
# significant digits** is >= 1.00. The gate itself is unchanged at >= 1.00; what changed is that the
# comparison is made on the ROUNDED figure, which is the figure the tables and plots actually publish.
#
# WHY THIS IS NOT A WEAKENING. Reporting a cell as a miss at a precision the measurement cannot support
# is a false negative. Per-cell machine-state drift on this fleet runs ~1-6% (each cached arm stores the
# anchor it was measured under), so the third digit of a ratio is not adjudicable — a cell reading 0.996
# and one reading 1.004 are the same measurement. Rounding to the published precision makes the verdict
# agree with what a reader can actually see in the table.
#
# Concretely: 0.995 -> 1.0 PASS · 0.9949 -> 0.99 FAIL · 1.004 -> 1.0 PASS · 0.98 -> 0.98 FAIL.
# The effective threshold is therefore 0.995, and `GATE_MIN` states it for tools that need a number
# (bands, sorts, shell one-liners) rather than a predicate.

"""
    gate_pass(r) -> Bool

True when ratio `r` meets the gate: `round(r; sigdigits=2) >= 1.0`. `NaN` (a missing cell) is never a
pass — an absent measurement is not a passing one.
"""
gate_pass(r) = !isnan(r) && round(r; sigdigits = 2) >= 1.0

"""
    GATE_MIN

The smallest ratio that passes, `0.995`. Exposed for band edges, sorting and shell tools; prefer
`gate_pass` wherever a predicate will do, so the rounding rule stays in one place.
"""
const GATE_MIN = 0.995

# ── WHICH ARMS THE RULE COMPARES ─────────────────────────────────────────────────────────────────
# The criterion above is arm-agnostic; these name the pair it applies to. They live here for the
# same reason the rounding does: the serial names were spelled inline in gate_gaps.jl,
# coverage_ops.jl, coverage_routing.jl, cellratios.jl, gate_cycles.jl, cellcycles.jl and failing.jl,
# so every one of those reported ZERO cells on a `mt_data_*` cache whose three threaded arms were
# all present.
#
# A threaded cell is judged against the THREADED references. `pb_mt` against a single-threaded
# vendor is flattery, not parity, and `mt_data_*` never carries the serial reference arms anyway.
#
# `accelerate_mt` is listed although no cache holds it yet: Accelerate ignores
# `BLAS.set_num_threads` and reads `VECLIB_MAXIMUM_THREADS` once at first use, so the arm needs a
# harness change on the Apple side (see APPLE.md). An arm absent from a cache is simply skipped.

const PB_ARM = "pb"
const PB_ARM_MT = "pb_mt"
const REF_ARMS = ("openblas", "aocl", "mkl", "accelerate")
const REF_ARMS_MT = ("openblas_mt", "aocl_mt", "accelerate_mt")

"""
    pb_arm(mt::Bool) -> String

The PureBLAS arm name for a serial (`false`) or threaded (`true`) cache.
"""
pb_arm(mt::Bool) = mt ? PB_ARM_MT : PB_ARM

"""
    ref_arms(mt::Bool) -> Tuple

The vendor reference arms the gate compares against. The gate takes the WORST of whichever of these
a cell actually carries — `max(OpenBLAS, AOCL, …)` by speed, i.e. the smallest PB/ref ratio.
"""
ref_arms(mt::Bool) = mt ? REF_ARMS_MT : REF_ARMS

"""
    is_ref_arm(a, mt::Bool) -> Bool

True for a vendor reference arm at that thread tier. `pb`, `pb_mt` and `generic` are never
references — `generic` is the LinearAlgebra fallback the dual groups measure against, and counting
it as a vendor would silently weaken every cell it appears in.
"""
is_ref_arm(a::AbstractString, mt::Bool) = a in ref_arms(mt)

"""
    arm_pair(d) -> (pb, refs)

The arm names to compare for one cell, read from the cell itself: a cell carrying `pb_mt` is
threaded. `refs` lists only the references that cell actually has, in `ref_arms` order.

Preferred over `is_mt_cache` inside a per-cell loop — it needs no flag threaded down from the
filename, and a tool that merges caches cannot mismatch a cell against the wrong tier.
"""
function arm_pair(d)
    mt = haskey(d, PB_ARM_MT)
    return pb_arm(mt), [r for r in ref_arms(mt) if haskey(d, r)]
end

"""
    is_mt_cache(path) -> Bool

Whether a cache file holds threaded arms. The name is the discriminator by design: `plots.jl`
derives it from `_ANY_MT` and never accepts it as a `cache=` argument, so asking for `pb_mt` cannot
overwrite the serial gate.
"""
is_mt_cache(path) = occursin("mt_data_", basename(String(path)))

# ── THE GATE AS NUMBERS ──────────────────────────────────────────────────────────────────────────
# `gate_pass` colours one cell. Whether a version is good enough, and what to work on next, is decided
# by four rules per machine, because a count of failing cells moves with the noise of the cells that
# lie at the limit and weighs a loss of 0.6 % like one of 20 %:
#   1. loss index: mean loss over the sizes of a function, then over the functions, below 0.2 %;
#   2. worst 1 %: mean loss of the worst 1 % of all cells, below 5 %;
#   3. floor: no cell below 0.95;
#   4. no step backwards: no cell more than 3 % slower than master, measured directly in turns.
# A gain never offsets a loss: a cell at or above parity has loss 0. bench/gate_index.jl prints them.
const LOSS_INDEX_GOAL = 0.002
const LOSS_WORST_GOAL = 0.05
const GATE_FLOOR = 0.95
const GATE_STEP_BACK = 0.03

"""
    cell_loss(r) -> Float64

Loss of a cell with speed ratio `r` = PB / best reference: `max(0, -log(r))`, about `1 - r` for small
losses and 0 at or above parity.
"""
cell_loss(r) = max(0.0, -log(r))

"""
    gate_index(ratio) -> (; index, worst, speed, functions)

The loss index, the mean loss of the worst 1 % of the cells, the geometric mean speed over the functions,
and per function `((group, function), loss, size of its worst cell, ratio there)` with the largest loss
first. `ratio` maps `(group, function, size)` to PB / best reference.
"""
function gate_index(ratio::AbstractDict)
    isempty(ratio) && error("gate_index: no cell")
    byf = Dict{Tuple{String, String}, Vector{Pair{Int, Float64}}}()
    for ((g, f, n), r) in ratio
        push!(get!(byf, (g, f), Pair{Int, Float64}[]), n => r)
    end
    avg(f, v) = sum(f, v) / length(v)
    functions = [
        begin
            w = argmin(last, v)
            (k, avg(p -> cell_loss(p.second), v), w.first, w.second)
        end for (k, v) in byf
    ]
    sort!(functions; by = x -> (-x[2], x[1]))
    losses = sort!([cell_loss(r) for r in values(ratio)]; rev = true)
    speed = exp(avg(v -> avg(p -> log(p.second), v), collect(values(byf))))
    k = max(1, round(Int, length(losses) / 100))
    return (; index = avg(x -> x[2], functions), worst = sum(losses[1:k]) / k, speed, functions)
end
