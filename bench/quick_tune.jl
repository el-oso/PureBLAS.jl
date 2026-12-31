# The calibrators for the knobs that have no acceptable untuned value: the two pbtrf kernel switches,
# per element type, and geqp3's blocked-entry area.
#
# `PureBLAS.tune!()` runs this file in a child process at its :quick and :common levels, which is also
# what deps/build.jl does at install. bench/calibrate.jl includes it for the :full level, so every
# level measures these knobs with the same code.
#
#   julia bench/quick_tune.jl emit=FILE [knobs=pbtrf_cross_kd,geqp3_blk_area]
#
# It writes one `key=value` line per result to FILE; a per-type value is written as `key.Type=value`.
# A knob with no line was not decided, and the reason is printed. Exit code 3 means the machine was
# busy and nothing was measured.
#
# The load path must provide PureBLAS, Chairmarks, Statistics, Random, Printf and Profile.
#
# REPRODUCIBLE BY CONSTRUCTION: every operand is seeded and starts on a page boundary, so two
# processes time the same bytes at the same alignment. The ratio of two kernels moves by up to 10%
# with the operand's offset from a cache-line boundary, and a Julia array lands at a different offset
# in each process.
# REGIME: one factorization per sample, operand restored by `setup`, ONE thread.

using PureBLAS, LinearAlgebra, Printf
using Random: Xoshiro

const _QUICK_SCRIPT = abspath(PROGRAM_FILE) == @__FILE__
_QUICK_SCRIPT && include(joinpath(@__DIR__, "measure.jl"))        # Measure.ab
_QUICK_SCRIPT && include(joinpath(@__DIR__, "tune_harness.jl"))   # contention / stabilise! / with_anchor

# How often a measurement is taken before the knob is left undecided because the machine state moved.
# An undecided type falls back to its untuned kernels, and on Apple silicon, where the clock floats,
# one attempt in five is refused although its ratios agree with those of the accepted attempts.
const QUICK_TRIES = 3

# The drift tolerance, the margin a value must beat the untuned one by, and the rounds per A/B. A
# clock that is not frequency-locked, or that the OS does not report, gets the tighter set, because
# the anchor check then does the work the lock would have done.
tune_margins(locked::Bool) = locked ? (tol = ANCHOR_TOL, delta = 0.02, rounds = 8) :
    (tol = 0.03, delta = 0.05, rounds = 12)

const QUICK_ELTYPES = (Float32, Float64, ComplexF32, ComplexF64)

# An m×n matrix whose first element sits on a page boundary, with the buffer that owns it.
function _aligned_matrix(::Type{T}, m::Int, n::Int) where {T}
    buf = Vector{T}(undef, m * n + 4096 ÷ sizeof(T))
    k0 = (cld(Int(pointer(buf)), 4096) * 4096 - Int(pointer(buf))) ÷ sizeof(T) + 1
    return unsafe_wrap(Matrix{T}, pointer(buf, k0), (m, n)), buf
end

# ── pbtrf: which kernel runs at which bandwidth ─────────────────────────────────────────────────────
# Each switch separates a kernel that wins for narrow bands from one that wins for wide bands. Both
# are timed on a ladder of bandwidths, and the switch is the rung that minimises the summed cost, each
# rung normalised to the narrow-band kernel so that a small band weighs as much as a large one.
# `typemax(Int)` is a candidate too: the wide-band kernel then never runs.
const PBTRF_N = 4096
# PDM: Literal — measurement grids, not tuned values: each brackets its switch on every machine
# measured (lower 24 to 40, upper 128 to 256), and a switch outside the grid resolves to its end rung
# or to `typemax(Int)`.
const PBTRF_CROSS_LADDER = (4, 8, 12, 16, 24, 32, 40, 48, 64)
const PBTRF_U_NATIVE_LADDER = (32, 48, 64, 96, 128, 160, 192, 256, 384)
# Rounds per rung. Each rung is one A/B of 0.1 s windows; the pick sums nine of them.
const PBTRF_ROUNDS = 4

"""
    pick_crossover(ladder, ratios) -> Int

The rung of `ladder` from which the wide-band kernel should run, given `ratios[i]`, the narrow-band
kernel's time over the wide-band kernel's at `ladder[i]` (above 1: the wide-band kernel is faster).
Returns `typemax(Int)` when the wide-band kernel should never run.
"""
function pick_crossover(ladder, ratios)
    cost(c) = sum(i -> ladder[i] >= c ? 1 / ratios[i] : 1.0, eachindex(ladder))
    cands = [collect(Int, ladder); typemax(Int)]
    return cands[argmin(cost.(cands))]
end

# A diagonally dominant Hermitian band in lower (AB[1+i-j, j]) or upper (AB[kd+1+i-j, j]) storage.
function _pbtrf_band(::Type{T}, kd::Int, upper::Bool) where {T}
    rng = Xoshiro(kd * 31 + (upper ? 1 : 0))
    AB = zeros(T, kd + 1, PBTRF_N)
    for j in 1:PBTRF_N, d in 1:kd
        upper ? (j > d && (AB[kd + 1 - d, j] = T(0.01) * randn(rng, T))) :
            (j + d <= PBTRF_N && (AB[1 + d, j] = T(0.01) * randn(rng, T)))
    end
    AB[upper ? kd + 1 : 1, :] .= T(2kd + 10)
    return AB
end

# Narrow-band kernel `fa` against wide-band kernel `fb` at one bandwidth; above 1: `fb` is faster.
function _pbtrf_ratio(::Type{T}, kd::Int, upper::Bool, fa, fb) where {T}
    A0 = _pbtrf_band(T, kd, upper)
    W, wbuf = _aligned_matrix(T, kd + 1, PBTRF_N)
    arm(f) = c -> (copyto!(c[1], A0); f(c[1], PBTRF_N, kd); c[1][1])
    res = Measure.ab(
        ["narrow" => arm(fa), "wide" => arm(fb)];
        rounds = PBTRF_ROUNDS, setup = () -> (W, wbuf), seconds = 0.1
    )
    return res[2].ratio
end

# One switch for every element type: `Dict("Float32" => kd, …)`, without the types whose measurement
# the machine state moved under.
function _calibrate_pbtrf_switch(label, ladder, upper::Bool, fa, fb; tol::Float64)
    picks = Dict{String, Any}()
    for T in QUICK_ELTYPES
        ratios, ok, drift = with_anchor(; tol, tries = QUICK_TRIES) do
            [_pbtrf_ratio(T, kd, upper, fa, fb) for kd in ladder]
        end
        @printf("  %-17s %-10s", label, T)
        foreach((kd, r) -> @printf("  %d:%.3f", kd, r), ladder, ratios)
        if ok
            picks[string(T)] = pick_crossover(ladder, ratios)
            @printf("  ⇒ %d  (machine state moved %.1f%%)\n", picks[string(T)], 100 * drift)
        else
            @printf("  ⇒ not decided: machine state moved %.1f%% during the measurement\n", 100 * drift)
        end
        flush(stdout)
    end
    return picks
end

"""`pbtrf_cross_kd` per element type: the bandwidth from which the blocked kernel runs."""
function calibrate_pbtrf_cross(; tol::Float64)
    picks = _calibrate_pbtrf_switch(
        "pbtrf_cross_kd", PBTRF_CROSS_LADDER, false, PureBLAS._pbtf2_L!, PureBLAS._pbtrf_blocked!; tol
    )
    return isempty(picks) ? Pair{String, Any}[] : Pair{String, Any}["pbtrf_cross_kd" => picks]
end

"""`pbtrf_u_native_kd` per element type: the bandwidth from which upper storage is factored in place."""
function calibrate_pbtrf_u_native(; tol::Float64)
    picks = _calibrate_pbtrf_switch(
        "pbtrf_u_native_kd", PBTRF_U_NATIVE_LADDER, true,
        PureBLAS._pbtrf_repack_U!, PureBLAS._pbtrf_blocked_U!; tol
    )
    return isempty(picks) ? Pair{String, Any}[] : Pair{String, Any}["pbtrf_u_native_kd" => picks]
end

# ── geqp3 unblocked ↔ panels crossover area ─────────────────────────────────────────────────────────
# The area only decides, per shape, between two paths that `geqp3!` can be forced onto through the
# force Ref (0 takes the panels wherever the layout has one; `typemax` keeps the unblocked loop). So
# each shape is timed both ways, and the area is chosen from those per-shape ratios. A duel between
# candidate areas cannot settle it: the cost is flat near the crossover, so neighbouring candidates
# never separate.
# Shapes: both sides from 2·nbmin to 16·nbmin. Candidates: 0 and nbmin² times the powers of two up to
# the largest area the shapes produce. The pick minimises the summed per-shape cost, each shape
# normalised to its unblocked time so a small shape weighs as much as a large one. The untuned area 0
# is reported unless the shapes the pick routes differently gain more than `delta` on average.
"""
    pick_area(shapes, gains, area, nbmin) -> (best, gain)

The entry area that minimises the summed cost over `shapes`, given `gains[i]`, the unblocked time
over the panel time of `shapes[i]`, and `area(m, n)`, the term the entry rule compares. `gain` is how
much faster than area 0 the pick is on the shapes it routes differently.
"""
function pick_area(shapes, gains, area, nbmin::Int)
    blocks(s, a) = iszero(a) || area(s...) >= a
    cost(a) = sum(i -> blocks(shapes[i], a) ? 1 / gains[i] : 1.0, eachindex(shapes))
    amax = maximum(s -> area(s...), shapes)
    cands = vcat(0, [nbmin^2 << k for k in 0:62 if nbmin^2 << k <= amax])
    best = cands[argmin(cost.(cands))]
    moved = [i for i in eachindex(shapes) if !blocks(shapes[i], best)]
    gain = isempty(moved) ? 1.0 : sum(i -> 1 / gains[i], moved) / length(moved)
    return best, gain
end

function calibrate_geqp3_blk_area(::Type{T} = Float64; tol::Float64, delta::Float64, rounds::Int) where {T}
    nbmin = PureBLAS._geqp3_nbmin()
    sides = nbmin .* (2, 3, 4, 6, 8, 12, 16)
    area(m, n) = m * (n - 2nbmin)                      # the term `_geqp3_blocked` compares
    shapes = [(m, n) for m in sides for n in sides]
    @printf("  geqp3_blk_area: %d shapes (sides %s)\n", length(shapes), sides)
    gains, ok, drift = with_anchor(; tol, tries = QUICK_TRIES) do
        map(shapes) do (m, n)
            A0, A0buf = _aligned_matrix(T, m, n)
            copyto!(A0, randn(Xoshiro(m * 4099 + n), T, m, n))
            setup() = (A0, _aligned_matrix(T, m, n)..., zeros(Int, n), zeros(T, min(m, n)), A0buf)
            run(v) = (
                c -> (
                    PureBLAS._FKR_geqp3_blk_area[] = v; copyto!(c[2], c[1]);
                    PureBLAS.geqp3!(c[2], c[4], c[5]); c[2][1]
                )
            )
            res = Measure.ab(
                ["unblocked" => run(typemax(Int)), "panels" => run(0)];
                rounds, setup, seconds = 0.05
            )
            res[2].ratio                                  # > 1: the panels are faster on this shape
        end
    end
    PureBLAS._FKR_geqp3_blk_area[] = -1
    if !ok
        @printf("    ⇒ not decided: machine state moved %.1f%% during the measurement\n", 100 * drift)
        return Pair{String, Any}[]
    end
    for (s, g) in zip(shapes, gains)
        @printf("    %4d×%-4d area %6d  panels/unblocked %.3f\n", s..., area(s...), 1 / g)
    end
    best, gain = pick_area(shapes, gains, area, nbmin)
    @printf("    best area %d, %.3f× faster than area 0 on the shapes it routes differently\n", best, gain)
    if iszero(best) || gain <= 1 + delta
        println("    ⇒ 0: no other area is faster by more than the margin on this machine.")
        return Pair{String, Any}["geqp3_blk_area" => 0]
    end
    return Pair{String, Any}["geqp3_blk_area" => best]
end

# The knobs this file measures, in the order they run.
const QUICK_KNOBS = (
    (name = "pbtrf_cross_kd", fn = m -> calibrate_pbtrf_cross(; m.tol)),
    (name = "pbtrf_u_native_kd", fn = m -> calibrate_pbtrf_u_native(; m.tol)),
    (name = "geqp3_blk_area", fn = m -> calibrate_geqp3_blk_area(; m.tol, m.delta, m.rounds)),
)

# One `key=value` line per result; a per-type table becomes `key.Type=value` lines.
function emit_results(io::IO, prefs)
    for (k, v) in prefs
        if v isa AbstractDict
            foreach(t -> println(io, k, ".", t, "=", v[t]), sort!(collect(keys(v))))
        else
            println(io, k, "=", v)
        end
    end
    return nothing
end

function quick_main(args)
    arg(name) = (i = findfirst(startswith(name * "="), args); isnothing(i) ? nothing : args[i][(length(name) + 2):end])
    emit = arg("emit")
    only = (k = arg("knobs"); isnothing(k) ? nothing : split(k, ','))
    BLAS.set_num_threads(1)
    la, busy = contention()
    if busy
        println("machine is busy (1-min load $la): nothing measured.")
        exit(3)
    end
    anchor, khz, steady = stabilise!()
    @printf("anchor=%.3fus  clock=%.0fMHz  steady=%s\n", anchor * 1.0e6, khz / 1000, steady)
    locked, why = freq_locked()
    println("clock: ", why)
    m = tune_margins(locked && khz > 0)
    active = Base.get_preferences(Base.PkgId(PureBLAS).uuid)
    prefs = Pair{String, Any}[]
    for k in QUICK_KNOBS
        isnothing(only) || k.name in only || continue
        if get(active, k.name, nothing) isa Integer      # a table pins only the types it names
            println("── $(k.name) ── skipped: a preference pins it, and a pin outranks a measurement.")
            continue
        end
        println("── $(k.name) ──")
        append!(prefs, k.fn(m))
    end
    if isnothing(emit)
        emit_results(stdout, prefs)
    else
        open(io -> emit_results(io, prefs), emit, "w")
        println("wrote $(length(prefs)) result(s) to $emit")
    end
    return nothing
end

_QUICK_SCRIPT && quick_main(ARGS)
