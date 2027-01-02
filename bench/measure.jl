# THE approved measurement statistic, in ONE place. Every benchmark — plots.jl, gate_verdict.jl, and any
# throwaway probe — must reduce timings through here.
#
# WHY THIS FILE EXISTS. CLAUDE.md has said "**median** times (not min)" since the start, and plots.jl has
# always formed `median(ref_q ./ pb_q)`. On 2026-08-03/04 the probe harnesses nevertheless used
# `minimum(@elapsed …)` and an early gate_verdict.jl used `mean` of log-ratios. Nobody noticed, because
# the rule lived in prose and every probe re-implemented "the number" from scratch.
#
# THE COST WAS NOT HYPOTHETICAL. `min` is optimistic AND tail-blind. A warm A/B on minima ranked the iamax
# unroll NB=2 ABOVE NB=4 at n=1e6; the gate's median ranked NB=2 15% WORSE at that size (identical best
# case, far worse typical case). The contradiction was then "explained" with a tail hypothesis, an AOCL
# kernel port, and an entry-path investigation — hours of work and several wrong published conclusions,
# all downstream of a silently substituted estimator. Sample count was never the problem: with `min`, MORE
# samples makes the estimator drift further from the median.
#
# So: one implementation, one name, and the reported number carries its own provenance.

module Measure

using Statistics, Random
using Chairmarks: @be

export tstat, ESTIMATOR

"""Human-readable name of the approved estimator. Print this next to every number you report."""
const ESTIMATOR = "median"

"""
    tstat(ts) -> Float64

Reduce a vector of timings (or of per-round ratios) to the approved statistic. This is `median` and it is
NOT a free choice: the median is insensitive to the window tails that `min` ignores entirely and `mean`
over-weights, which is exactly the property the gate depends on.

If you think you need `minimum` or `mean` here, you are proposing a methodology change — raise it, do not
substitute it locally.
"""
tstat(ts::AbstractVector{<:Real}) = median(ts)

# ── CYCLES, so a calibration survives an unlocked clock ───────────────────────────────────────────
#
# WHY. `PureBLAS.tune!()` is a USER-FACING entry point — `_GER_NP`'s own comment tells users to run it
# — but `calibrate.jl` refused outright unless the machine was frequency-locked, which needs root.
# A normal user has no `sudo` and cannot be asked to pin their laptop's clock, so the tuner was
# effectively unreachable for the people it exists for.
#
# Wall time is the wrong unit on a boosting box: the SAME work takes less time at a higher clock, so a
# drifting clock injects a difference between arms that has nothing to do with the code. CYCLES are
# invariant to it — boost changes both the elapsed time and the frequency, and their product does not
# move. Measuring in cycles removes the drift at the source instead of relying on it to cancel.
#
# The conversion needs the clock the work ACTUALLY ran at, not a nominal figure, so sample it around
# each arm's window and use the midpoint. That is the same construction `bench/plots.jl` uses for its
# per-cell `flo|fhi` range, and it is exact under a pinned clock (lo == hi) while degrading honestly
# under a moving one: `khz_spread` is reported so a caller can see how much the clock moved DURING the
# measurement rather than assuming it did not.
#
# `_khz()` reads the core this process is on (`/proc/self/stat` field 39), not a max over all cores —
# a max would report an unrelated process's boost and condemn a good measurement. Returns 0 when
# cpufreq is unreadable (non-Linux, some VMs), and callers then fall back to time, which is correct:
# a platform that cannot report its clock is one where cycles cannot be computed either.
function _khz()
    return try
        cpu = parse(Int, split(read("/proc/self/stat", String))[39])
        f = "/sys/devices/system/cpu/cpu$(cpu)/cpufreq/scaling_cur_freq"
        isfile(f) ? something(tryparse(Int, strip(read(f, String))), 0) : 0
    catch
        0
    end
end

"""
    report(label, ts; unit="ms", scale=1e3) -> String

Format a measurement so the estimator and sample count travel WITH the number. A bare `169.9` hides which
statistic produced it; `169.9 (median of 5)` does not, and that is the difference between catching an
estimator swap in the first message and catching it in the fortieth.
"""
function report(label, ts::AbstractVector{<:Real}; unit = "ms", scale = 1.0e3)
    return string(
        label, " ", round(tstat(ts) * scale; digits = 4), " ", unit,
        " (", ESTIMATOR, " of ", length(ts), ")"
    )
end

"""
    ab(arms; rounds=8, reps, setup) -> Vector{(name, ratio, lo, hi)}

Run an A/B (or A/B/C/…) and return each arm's speed RELATIVE TO THE FIRST, with a bootstrap interval.

**This exists so that no probe ever writes a timing loop.** A hand-rolled loop is not one decision, it is
five — estimator, round count, warm-up, arm ordering, and whether inputs are fresh per sample — and on
2026-08-03/04 I got every one of them wrong at some point in bespoke probes, each failure costing hours.
Choosing badly is only possible if choosing is possible, so this makes those five decisions once:

  * ARMS BACK-TO-BACK WITHIN A ROUND — seconds apart, so drift is common-mode and cancels. Order
    alternation was MEASURED UNNECESSARY (see abba_nulltest.jl); the adjacency is what matters, not the
    flipping. Cross-RUN comparison, by contrast, was measured at up to 3% of pure methodology.
  * FRESH SETUP PER ROUND — `setup()` is re-run each round, matching plots.jl's `@be … evals=1`. A warm
    single buffer ranked an unroll the wrong way once already.
  * MEDIAN, per round and across rounds. Never min, never mean.
  * BOOTSTRAP CI over the per-round ratios, so the answer carries its own resolution and a difference
    smaller than the interval is reported as such instead of being acted on.

`arms` is a vector of `name => f` where `f(ctx)` does the work; `ctx` is whatever `setup()` returned.
"""
function ab(
        arms::AbstractVector; rounds::Int = 8, reps::Int = 1, setup = () -> nothing,
        samples::Int = 48, seconds::Float64 = 0.5, nboot::Int = 4000, seed::Int = 20260804,
        alternate::Bool = false,   # measured unnecessary — see the null test cited below
        check = nothing
    )           # ctx -> Bool, run once per arm BEFORE timing
    n = length(arms)
    # CORRECTNESS BEFORE SPEED. `check` receives the ctx AFTER an arm has run and must return true.
    # A fast arm computing the wrong thing is not a datapoint, and an arm whose ROUTING silently fell
    # back to a generic path is the classic version of that — it looks like a modest regression rather
    # than a bug. `ptrmm_gate.jl` called this "routed correctness"; keeping it here means a probe cannot
    # report a number for a kernel it never actually exercised.
    if check !== nothing
        for (nm, f) in arms
            c = setup()
            f(c)
            check(c) || error("Measure.ab: arm \"$nm\" failed its correctness check — refusing to time it")
        end
    end
    ts = [Float64[] for _ in 1:n]                          # per-round MEDIAN of that window's samples
    cyc = [Float64[] for _ in 1:n]                         # same, converted to CYCLES via the live clock
    klo = Int[]; khi = Int[]                               # every clock sample taken during this A/B
    for r in 1:rounds
        # NO ORDER ALTERNATION — measured unnecessary, not assumed. bench/probes/abba_nulltest.jl runs two
        # IDENTICAL arms; an unbiased harness must read 1.000. Fixed order does:
        #     n=1e3  1.0002 [0.9999, 1.0008]     n=1e5  0.9998 [0.9989, 1.0011]
        # and alternating does not improve it (at n=1e5 it is marginally worse: 1.0005 [0.9982, 1.0033]).
        # Arms run back-to-back within a round — seconds apart — so there is no drift for an order flip to
        # cancel. Alternation would only matter if arms were separated by minutes, which is the
        # CACHED-REFERENCE case, where the separation is days and no ordering fixes it.
        # `alternate=true` is kept solely so the null test can re-check this claim on new hardware.
        order = (alternate && iseven(r)) ? reverse(1:n) : (1:n)
        for i in order
            f = arms[i][2]
            # CHAIRMARKS, exactly as plots.jl uses it — `evals=1` re-runs `setup` per SAMPLE, so inputs
            # are fresh and the regime matches the gate. Hand-rolling this was a mistake twice over: it
            # is the documented "ad-hoc harness" trap (gate numbers must come from the approved path),
            # and a hand loop yields ONE timing per window where @be yields hundreds — which is why the
            # hand-rolled intervals were needlessly wide.
            # Bracket the window with a clock sample so this round's time can be converted to CYCLES.
            # Two /sys reads against a ≥0.5 s window is unmeasurable overhead, and it is what lets a
            # calibration run on an unlocked machine: cycles are invariant to boost, wall time is not.
            k0 = _khz()
            b = @be setup() (
                c -> begin
                    for _ in 1:reps
                        f(c)
                    end
                end
            ) evals = 1 samples = samples seconds = seconds
            k1 = _khz()
            t = tstat(Float64[s.time for s in b.samples])
            push!(ts[i], t)
            kk = (k0 > 0 && k1 > 0) ? (k0 + k1) / 2 : 0.0
            push!(cyc[i], kk > 0 ? t * kk * 1000.0 : NaN)   # NaN ⇒ no clock ⇒ caller falls back to time
            kk > 0 && (push!(klo, min(k0, k1)); push!(khi, max(k0, k1)))
        end
    end
    out = NamedTuple[]
    rng = Random.MersenneTwister(seed)
    # REDUCE IN CYCLES when the clock was readable, else in time. Cycles are what make this valid on an
    # unlocked box: a boosting clock scales the elapsed time of BOTH arms and the cycle counts do not
    # move, so the ratio is unaffected. Under a pinned clock the two units differ only by a constant
    # factor and the ratio is identical — so this changes nothing for locked runs and is not a
    # methodology fork. `usecycles` records which unit actually decided, so a caller never has to guess.
    havecyc = all(i -> !any(isnan, cyc[i]), 1:n)
    unit = havecyc ? cyc : ts
    # How much the clock moved across the WHOLE A/B. Under a lock this is ~0; on a boosting laptop it is
    # the number that says how much work the cycle conversion is doing. Reported, never silently hidden.
    kspread = isempty(klo) ? NaN : (maximum(khi) - minimum(klo)) / minimum(klo)
    for i in 1:n
        rel = [unit[1][r] / unit[i][r] for r in 1:rounds]  # per-round paired ratio vs arm 1
        m = tstat(rel)
        bs = [tstat(rel[rand(rng, 1:rounds, rounds)]) for _ in 1:nboot]
        sort!(bs)
        push!(
            out, (
                name = arms[i][1], ratio = m,
                lo = bs[max(1, round(Int, 0.025nboot))], hi = bs[min(nboot, round(Int, 0.975nboot))],
                secs = tstat(ts[i]), cycles = havecyc ? tstat(cyc[i]) : NaN,
                usecycles = havecyc, khz_spread = kspread, rounds = rounds,
            )
        )
    end
    return out
end

"""
    roofline(res; bytes=0, flops=0) -> Vector{NamedTuple}

Attach achieved bandwidth / throughput to an `ab` result. `bytes` and `flops` are per CALL of the arm
function (not per rep); pass whichever the kernel is bound by.

Preserves the capability that lived in `zen3_decomp.jl` and `zen3_gemvn_roofline.jl`: those asked
"is this loss the kernel or the bandwidth?", which a PB/reference RATIO cannot answer — a ratio tells you
who is faster, never whether either is near the machine's ceiling. Compare the reported GB/s against
`achievable_bandwidth()` below.
"""
function roofline(res; bytes::Real = 0, flops::Real = 0, reps::Int = 1)
    return [
        merge(
            r, (
                gbs = bytes > 0 ? bytes * reps / r.secs / 1.0e9 : NaN,
                gflops = flops > 0 ? flops * reps / r.secs / 1.0e9 : NaN,
            )
        ) for r in res
    ]
end

# NO `achievable_bandwidth` YET — DELIBERATELY. Two attempts were both wrong and would have produced
# confident nonsense:
#   1. A fixed 32 MB `sum` probe: gave 31 GB/s (DRAM) as the denominator for an axpy running 105 GB/s out
#      of L2/L3. Bandwidth is not one number; the ceiling must be measured at the kernel's OWN
#      working-set size.
#   2. Size-matched `sum`: still gave 59.3 GB/s against axpy's 105.7. `sum` is a REDUCTION with a
#      dependency chain, not a bandwidth-saturating stream, and it made one cold pass where the kernel
#      under test made ten warm reps. It underestimates the ceiling, so kernels "exceed" it.
# A trustworthy roofline denominator needs a saturating streaming kernel (STREAM-triad shaped), matched
# in working-set size AND rep structure to the arm being measured, and validated against a known figure
# before use. `roofline()` above reports ACHIEVED GB/s, which is correct and useful on its own; comparing
# it to a ceiling waits until that ceiling is built properly. See bench/zen3_gemvn_roofline.jl for the
# prior art this needs to absorb.

# Phase decomposition (which phase of a blocked factorization owns the time): absolute scale from @be
# (median, as everywhere), attribution from stdlib Profile IP sampling IN SITU. See decompose.jl's
# header for why phase RECONSTRUCTION (isolate each phase, @be it, sum) was rejected — this repo's own
# pstrf rowcache history is the measured counterexample.
include("decompose.jl")

"""Print an `ab` result so every number carries its estimator, sample count and interval."""
function abshow(res; label = "")
    isempty(label) || println(label)
    println("  ", rpad("arm", 12), rpad("rel", 8), rpad("95% CI", 18), "$(ESTIMATOR) of $(res[1].rounds) rounds")
    for r in res
        println(
            "  ", rpad(r.name, 12), rpad(round(r.ratio; digits = 3), 8),
            rpad(string("[", round(r.lo; digits = 3), ", ", round(r.hi; digits = 3), "]"), 18),
            round(r.secs * 1.0e3; digits = 3), " ms"
        )
    end
    return nothing
end


# ── THREAD PINNING ────────────────────────────────────────────────────────────────────────────────
# A THREADED RATIO IS ONLY COMPARABLE TO ONE MEASURED UNDER THE SAME PINNING. `bench/plots.jl` runs
# `_ANY_MT && _pin_threads!()` before it measures anything, which binds one Julia thread per PHYSICAL
# core; without it the runtime's threads float and two can share a core while another sits idle. The
# repo's own figure for that difference is 2.14x unpinned against 1.07x pinned at the same cell — so a
# harness that does not pin is not measuring the regime the published cells were measured in, whatever
# else it gets right. `taskset -c` is NOT a substitute: it restricts the CPU SET the process may use
# and says nothing about which thread lands where inside it.
#
# ⚠ DUPLICATED FROM `bench/plots.jl` ON PURPOSE, AND IT MUST STAY IDENTICAL. `plots.jl` generates every
# published number and does not include this module, so sharing the implementation would mean editing
# the gate generator; the copy is the cheaper risk. If the two ever disagree, the ratios they produce
# are not comparable and the drift will not announce itself — `ROADMAP.md`'s tooling backlog carries
# the de-duplication item.
const PINNED_AT = Ref("")

"""One CPU per physical core, from the set this process is actually allowed to run on."""
function core_cpus()
    allowed = Int[]
    m = try
        match(r"Cpus_allowed_list:\s*(\S+)", read("/proc/self/status", String))
    catch
        nothing
    end
    isnothing(m) && return allowed
    for part in split(m.captures[1], ',')
        if occursin('-', part)
            a, b = split(part, '-')
            append!(allowed, parse(Int, a):parse(Int, b))
        else
            push!(allowed, parse(Int, part))
        end
    end
    seen = Set{Int}()
    out = Int[]
    for c in allowed
        f = "/sys/devices/system/cpu/cpu$(c)/topology/core_id"
        id = isfile(f) ? something(tryparse(Int, strip(read(f, String))), c) : c
        id in seen && continue
        push!(seen, id)
        push!(out, c)
    end
    return out
end

"""Every CPU sharing `cpu`'s physical core, so a pinned thread may use either SMT sibling."""
function core_siblings(cpu::Int)
    f = "/sys/devices/system/cpu/cpu$(cpu)/topology/thread_siblings_list"
    isfile(f) || return (cpu,)
    out = Int[]
    for part in split(strip(read(f, String)), ',')
        ends = split(part, '-')
        for c in parse(Int, ends[1]):parse(Int, ends[end])
            push!(out, c)
        end
    end
    return isempty(out) ? (cpu,) : out
end

"""
    pin_threads!() -> String

Bind one Julia thread per physical core and return what was pinned (empty when pinning is not
possible: non-Linux, single-threaded, or no readable topology). Call it BEFORE any threaded timing.
"""
function pin_threads!()
    (Sys.islinux() && Threads.nthreads() > 1) || return ""
    cpus = core_cpus()
    isempty(cpus) && return ""
    Threads.@threads :static for i in 1:Threads.nthreads()
        if i <= length(cpus)
            mask = zeros(UInt64, 16)
            for c in core_siblings(cpus[i])
                mask[c ÷ 64 + 1] |= UInt64(1) << (c % 64)
            end
            ccall(:sched_setaffinity, Cint, (Cint, Csize_t, Ptr{UInt64}), 0, sizeof(mask), mask)
        end
    end
    PINNED_AT[] = join(cpus, ",")
    return PINNED_AT[]
end

end # module
