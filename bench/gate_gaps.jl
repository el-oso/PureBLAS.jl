# Rank the gate gaps, and separate REAL gaps from measurement noise.
#
# The gate is PB ≥ max(OpenBLAS, AOCL) at every cell. A bare "FAIL" does not say whether a cell misses
# by 35% or by 0.1%, and chasing the latter is optimising against measurement error. This ranks by the
# actual shortfall and prints, per cell, the round-to-round spread of the ratio so a miss can be read
# against the precision of the thing that measured it.
#
# WHY THE SPREAD IS RECOVERABLE AT ALL: v3 stores each arm's quantile vector with one round's 48
# quantiles appended per round, in round order. Splitting the stored vector back into 48-element chunks
# gives the per-round ratio, so `spread` below is a real measured quantity, not an assumption.
#
# CAVEAT, and it matters: this is WITHIN-RUN spread. On 2026-08-01 the same trmv@512 cell read 1.001 in
# an `op=` run and 0.959 in a `group=` sweep — 4%, while within-run round spread at that size was under
# 2%. Process-level variation (address/page mapping, allocator state) is LARGER than round-level and is
# NOT captured here. Treat `spread` as a lower bound on the uncertainty.
#
# Usage:  julia --project=bench bench/gate_gaps.jl bench/plots_data_<uarch>_<host>.txt [more...]

const QN = 48
include(joinpath(@__DIR__, "freqgate.jl"))     # _freq_ref / _freq_of / _freq_offlock — see that file
include(joinpath(@__DIR__, "gatecrit.jl"))   # gate_pass / GATE_MIN — THE gate criterion

# A cell is skipped when ANY of its arms was measured off-lock, not just `pb`: the gate is a RATIO, so a
# floated reference arm corrupts it exactly as much as a floated pb arm does.
const OFFLOCK = []                             # (cache, lvl, op, size, [arm => kHz]) — reported, never averaged
const FREQMETA = []                            # (cache, reference kHz, was-backfilled)

function cells(path)
    out = []                                   # (lvl, op, size, Dict(arm => times), Dict(arm => commit))
    ref, backfilled = 0, false
    for ln in eachline(path)
        startswith(ln, "#pbbench") && ((ref, backfilled) = _freq_ref(ln); continue)
        (isempty(strip(ln)) || startswith(ln, "#")) && continue
        p = split(ln, "\t"); length(p) >= 4 || continue
        d = Dict{String, Vector{Float64}}()
        c = Dict{String, String}()
        drift = []
        for f in p[4:end]
            _p = split(f, "|"); a, com, csv = _p[1], _p[3], _p[end]
            k = _freq_of(_p)
            _freq_offlock(k, ref) && push!(drift, String(a) => k)
            d[String(a)] = parse.(Float64, split(csv, ","))
            c[String(a)] = String(com)
        end
        if !isempty(drift)                     # NOT ADJUDICABLE — excluded from every verdict below
            push!(OFFLOCK, (basename(path), String(p[1]), String(p[2]), parse(Int, p[3]), drift))
            continue
        end
        push!(out, (String(p[1]), String(p[2]), parse(Int, p[3]), d, c))
    end
    push!(FREQMETA, (basename(path), ref, backfilled))
    return out
end

# PROVENANCE. Every arm carries the commit it was measured at, and a cell whose `pb` arm predates HEAD
# is evidence about code that no longer exists. Twice on 2026-08-06 a cell was read as a verdict on a
# change that the cached arm was measured BEFORE — once quoting pre-tiling numbers as post-tiling. The
# cache said so both times, in a field nothing displayed. `stale` marks it in the row itself; the check
# is per-ARM because `arms=pb` deliberately leaves the reference arms old, and that is not staleness.
#
# STALE MEANS "src/ MOVED", NOT "the hash differs". A hash test flags every row in the file the moment
# you commit anything — 133 of 133 on the first run of this — and a flag that is always on is a flag
# nobody reads. `git diff --name-only <c>..HEAD -- src/` asks the question that actually matters: is the
# measured code still the shipping code? A cell measured five doc commits ago is not stale.
#
# AND IT NAMES THE FILES, because a boolean is still too coarse to act on. Measured immediately after
# shipping the boolean version: every BLAS-1 row on both boxes came up stale against `fd56167`, while
# the only src commits since it were `937e906` (iamax), `457b2a7`/`5de2bde` (potrf upper) and a
# net-zero revert — nothing that can touch `scal`/`axpy`/`dot`/`asum`. "Something moved" would have had
# me re-sweep three boxes for ~8 hours to re-derive numbers that were already valid. The file list makes
# that judgement possible without a per-op→per-file mapping nobody would maintain: the reader decides
# relevance, which is the part a tool should not be guessing at.
const HEAD = try
    readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
catch
    "unknown"
end
const _SRCDIFF = Dict{String, Vector{String}}()
function srcdiff(c)
    (c in ("?", "unknown", HEAD)) && return String[]
    return get!(_SRCDIFF, c) do
        try
            fs = readchomp(`git -C $(@__DIR__) diff --name-only $c..HEAD -- ../src`)
            isempty(fs) ? String[] : [replace(x, "src/" => "") for x in split(fs, "\n")]
        catch
            String[]                           # commit not in this clone (fleet cache) — can't say, don't cry wolf
        end
    end
end
srcmoved(c) = !isempty(srcdiff(c))

med(v) = sort(v)[max(1, cld(length(v), 2))]
# per-round ratio medians: chunk both arms' stored vectors into rounds of QN and divide elementwise
function roundratios(qref, qpb)
    n = min(length(qref), length(qpb)) ÷ QN
    return [med([qref[(r - 1) * QN + i] / qpb[(r - 1) * QN + i] for i in 1:QN]) for r in 1:n]
end

# THE ARM PAIR COMES FROM gatecrit.jl, keyed on whether this cache is threaded. A `mt_data_*` file
# carries `pb_mt` against `openblas_mt`/`aocl_mt` and none of the serial arms, so the names cannot be
# spelled here — hardcoding them is exactly why this tool reported zero cells on a threaded cache
# whose three arms were all present.
rows = []
for path in ARGS
    mt = is_mt_cache(path)
    pba = pb_arm(mt)
    for (lvl, op, sz, d, com) in cells(path)
        haskey(d, pba) || continue
        refs = [r for r in ref_arms(mt) if haskey(d, r)]
        isempty(refs) && continue
        best = ""; worst = Inf; spread = 0.0
        per = Dict{String, Float64}()          # EVERY reference, not just the binding one — see below
        for r in refs                          # the gate is vs the FASTER reference at THIS cell
            rr = roundratios(d[r], d[pba]); isempty(rr) && continue
            m = med(rr); per[r] = m
            m < worst && (worst = m; best = r; spread = (maximum(rr) - minimum(rr)) / m)
        end
        pbc = get(com, pba, "?")
        isfinite(worst) && push!(rows, (worst, spread, lvl, op, sz, best, basename(path), per, pbc))
    end
end

sort!(rows; by = first)
fails = [r for r in rows if !gate_pass(r[1])]
println(
    "cells=", length(rows), "  below gate (round2sig < 1.00)=", length(fails),
    isempty(OFFLOCK) ? "" : "  EXCLUDED(off-lock)=$(length(OFFLOCK))"
)
# FREQUENCY PROVENANCE, printed unconditionally — a report that says nothing about the clock reads as
# "the clock was fine", which is precisely the claim a backfilled cache cannot support.
for (f, ref, bf) in FREQMETA
    # THIS FILE'S off-lock check cannot judge a threaded cache, and saying nothing would read as a
    # clean bill of health. `_freq_offlock` flags clocks ABOVE the header, and the pb_mt sample comes
    # from /proc/self/stat field 39 — the MAIN thread's CPU, which spins then yields while the
    # workers work, so it reads at or below the lock. Measured here: 0 of 937 pb_mt cells can ever be
    # flagged (min 2760348 kHz, max 2813000, header 2813000).
    #
    # That is NOT the same as "a threaded cache carries no clock evidence", and the cells below can be
    # badly wrong for a clock reason this tool will not show. The arms timed in one window SHARE a
    # clock sample, and the threaded reference window can fall far below the lock while the PB window
    # holds it — L1/axpy@1000000 on Zen4: aocl_mt/openblas_mt 2013 MHz against pb/pb_mt 2795,
    # a 28% gap, because PB does not thread axpy and ran one core. 204 of 937 cells on that box are
    # mismatched this way, worst 45.9%, and the error FLATTERS PureBLAS. `bench/check_arm_clocks.sh`
    # is the cross-arm check that finds them and `bench/audit_mt.sh` runs it; read that before
    # treating any number here as a verdict.
    println(
        "  freq ref ", rpad(replace(f, "plots_data_" => "", "mt_data_" => "", ".txt" => ""), 22),
        is_mt_cache(f) ? "THREADED — no in-window check (idle main thread); run bench/audit_mt.sh for " *
            "the cross-arm clock check, which DOES fire on these caches" :
            ref == 0 ? "(none in header — no cell can be judged off-lock)" :
            string(
                ref, "kHz", bf ? "  BACKFILLED from the run header: per-cell clocks are NOT measured " *
                "samples, so no cell in this cache can be flagged" : "  (header achieved clock; cells >1% above it are excluded)"
            )
    )
end

# BOTH REFERENCES ARE PRINTED, not just the binding one. The `ratio`/`vs` columns are the gate (worst
# against the faster reference) — but reporting only that HIDES WHICH LIBRARY BINDS, and that is the
# fact which tells you whether a caller inherits its callee's gap. Measured 2026-08-06, Zen3 n=32:
#     zgemm    OB 0.995  AOCL 0.807   <- AOCL binds
#     ztrmmR   OB 0.779  AOCL 1.377   <- OpenBLAS binds, and we beat AOCL by 38%
#     ztrmm    OB 0.824  AOCL 1.453   <- OpenBLAS binds
# If the triangular ops merely inherited zgemm's deficit they would lose to the SAME reference. They do
# not, so that is OB's better small-n triangular handling — a separate mechanism, not a gemm problem.
# Reading only the worst-of column, I twice assumed inheritance that was not there. A one-sided gap
# (we crush one reference, lose to the other) also usually means the loser implemented something the
# winner did not, which changes what "close this cell" even means.
println("HEAD=$HEAD   (STALE(c) = the pb arm was measured at c, and src/ has changed since. Check the \
legend below:\n             if nothing in that file list can reach this op, the number still stands.)")
println("\n  gap    ratio  spread  cell                          vs           vs_OB   vs_AOCL vs_ACC   cache")
for (ratio, spread, lvl, op, sz, ref, f, per, pbc) in fails
    # a miss smaller than the cell's own round-to-round spread is not distinguishable from noise
    tag = (1.0 - ratio) <= spread ? "  <- within spread" : ""
    srcmoved(pbc) && (tag *= "  <- STALE($pbc)")
    # One column per vendor, serial or threaded — a cell carries one tier or the other, never both.
    col(rs...) = (
        i = findfirst(r -> haskey(per, r), rs);
        isnothing(i) ? rpad("—", 8) : rpad(round(per[rs[i]]; digits = 3), 8)
    )
    println(
        rpad(string(round(100 * (1 - ratio); digits = 1), "%"), 7),
        rpad(round(ratio; digits = 3), 7), rpad(round(spread; digits = 3), 8),
        rpad("$lvl $op@$sz", 30), rpad(ref, 13),
        col("openblas", "openblas_mt"), col("aocl", "aocl_mt"), col("accelerate", "accelerate_mt"),
        replace(f, "plots_data_" => "", "mt_data_" => "", ".txt" => ""), tag
    )
end
nnoise = count(r -> (1.0 - r[1]) <= r[2], fails)
println(
    "\n$(length(fails) - nnoise) of $(length(fails)) misses exceed their own round spread; ",
    "$nnoise are within it (lower bound on noise — process-level variation is larger)."
)

if !isempty(OFFLOCK)
    println("\nOFF-LOCK — $(length(OFFLOCK)) cell(s) EXCLUDED from every number above. The clock stamped on \
    these arms is\nmore than 1% above the cache header's achieved clock, so they were measured while the \
    frequency lock\nwas floating and are NOT ADJUDICABLE. Re-measure them (`op=`/`group=`) and merge; the \
    rest of the\nsweep stands.")
    for (f, lvl, op, sz, drift) in OFFLOCK
        println(
            "  ", rpad("$lvl $op@$sz", 30), rpad(replace(f, "plots_data_" => "", "mt_data_" => "", ".txt" => ""), 22),
            join(("$a=$(k)kHz" for (a, k) in drift), " ")
        )
    end
end

stale = sort!(unique(r[9] for r in fails if srcmoved(r[9])))
if !isempty(stale)
    println("\nSTALE legend — src/ files changed between each measuring commit and HEAD=$HEAD.")
    for c in stale
        fs = srcdiff(c)
        println("  $c → ", length(fs) <= 6 ? join(fs, ", ") : "$(join(first(fs, 6), ", ")) … +$(length(fs) - 6) more")
    end
end
