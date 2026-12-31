# Unit tests for the PDM "Measure" tier's DECISION RULE (`_tune_better`, `_tune_pick`).
#
# WHY THESE EXIST. The Derive tier has had an offline unit test since day one (autotune_tests.jl feeds
# fleet hardware descriptors to the formulas and asserts the measured optima). The Measure tier had
# NONE — its decision logic was open-coded inside each `_measure_*` closure, so it could only be
# exercised by running a benchmark, which is slow, machine-dependent and untestable in CI. On
# 2026-08-06 that logic was changed with nothing to catch a regression, and two latent defects were
# found by reading rather than by testing:
#   * the sweeps re-based the margin against a RUNNING BEST, so what a later candidate had to beat
#     depended on which earlier one happened to win;
#   * `_tune_better`'s docstring promises "ties go to the incumbent, which is the derived default",
#     which is FALSE at two of three sweep sites — they start from `typemax`, making the effective
#     incumbent whichever candidate is first in sweep order.
# Both are properties of a PURE function of times. They belong in a unit test, not in a benchmark.
#
# These tests use SYNTHETIC times. They deliberately do not measure anything: the point is to pin the
# decision rule's semantics so a future change to it is a visible, reviewable diff rather than a silent
# behavioural drift discovered a month later on one microarchitecture.
@testitem "tuner: margin semantics and candidate selection" begin
    using PureBLAS: _tune_better, _tune_pick

    # ── _tune_better: `t` displaces `best` only by winning MORE than 5%.
    @test _tune_better(UInt64(90), UInt64(100))          # 10% faster → yes
    @test !_tune_better(UInt64(96), UInt64(100))         # 4% faster  → no
    @test !_tune_better(UInt64(100), UInt64(100))        # tie        → no, incumbent keeps it
    @test !_tune_better(UInt64(110), UInt64(100))        # slower     → no
    # exact boundary: the rule is `t*100 < best*95`, i.e. STRICTLY more than 5%.
    @test !_tune_better(UInt64(95), UInt64(100))         # exactly 5% → NOT better (strict)
    @test _tune_better(UInt64(94), UInt64(100))          # just over  → better
    # no overflow surprise at realistic ns magnitudes (a 4096³ gemm is ~1e10 ns)
    @test _tune_better(UInt64(9) * 10^10, UInt64(10) * 10^10)
    @test !_tune_better(UInt64(96) * 10^9, UInt64(10) * 10^10)

    # ── _tune_pick: 0 keeps the incumbent; otherwise the index of the displacing candidate.
    inc = UInt64(1000)

    # REPLICATES OLD BEHAVIOUR: nothing clears the margin ⇒ incumbent survives. This is the property
    # that makes a Measure knob safe to add — a knob that cannot prove itself changes nothing.
    @test _tune_pick(inc, (UInt64(1000), UInt64(970), UInt64(1200))) == 0   # tie, 3% better, worse
    @test _tune_pick(inc, (UInt64(951),)) == 0                             # 4.9% — just under
    @test _tune_pick(inc, ()) == 0                                         # no candidates at all

    # PROGRESSION: a candidate that clears the margin is taken.
    @test _tune_pick(inc, (UInt64(900),)) == 1                             # 10% better
    @test _tune_pick(inc, (UInt64(1200), UInt64(900))) == 2                # only the second qualifies
    @test _tune_pick(inc, (UInt64(949),)) == 1                             # just over 5%

    # AMONG QUALIFIERS the margin applies again, ties to the EARLIER (cheaper) candidate.
    @test _tune_pick(inc, (UInt64(900), UInt64(880))) == 1   # both qualify; 2 beats 1 by 2.2% → keep 1
    @test _tune_pick(inc, (UInt64(900), UInt64(800))) == 2   # 2 beats 1 by 11% → take 2

    # THE LADDER that motivated the 2026-08-06 rewrite, in the measured proportions: candidate 1 is 9%
    # better than the incumbent, candidate 2 is 13.2% better than the incumbent but only 3.9% better
    # than candidate 1. The rule takes candidate 1, and this test exists to state that outcome
    # explicitly rather than leave it as folklore: the chained and unchained forms AGREE here, so the
    # rewrite bought a stated invariant and testability, not a different answer.
    @test _tune_pick(inc, (UInt64(917), UInt64(883))) == 1

    # QUALIFICATION IS AGAINST THE INCUMBENT, NOT A RUNNING BEST — the invariant the old open-coded
    # sweeps did not hold. Order must not change the verdict: same times, permuted, same winner.
    @test _tune_pick(inc, (UInt64(800), UInt64(900))) == 1   # 800 wins from position 1
    @test _tune_pick(inc, (UInt64(900), UInt64(800))) == 2   # ... and from position 2

    # A candidate slower than the incumbent can never win, whatever its neighbours do.
    @test _tune_pick(inc, (UInt64(2000), UInt64(1500))) == 0

    # ── REGRESSION: the `bt = typemax(UInt64)` seed, which three sweeps used until 2026-08-06.
    # `typemax(UInt64) * 95` WRAPS to 2^64-95 — still astronomically above any real elapsed time — so
    # `_tune_better(t, typemax)` is TRUE for every candidate and the first one swept always displaces.
    # The declared default (`best = 4` / `_UNROLL`) was therefore unreachable, and the effective
    # incumbent was whichever arm happened to be written first. This asserts the arithmetic so the
    # seed can never be "simplified" back.
    @test typemax(UInt64) * UInt64(95) == typemax(UInt64) - UInt64(94)   # it wraps, it does not saturate
    @test _tune_better(UInt64(10)^9, typemax(UInt64))                    # ⇒ anything beats a typemax seed
    # ...whereas seeding with the incumbent's own measured time makes ties keep the default:
    @test !_tune_better(UInt64(10)^9, UInt64(10)^9)
end

# The DUEL rule that replaced the margin for knobs the margin could not resolve. `_tune_wins_it` is the
# pure half (the counting); `_tune_duel` does the timing and is exercised by the acceptance test in
# bench/probes/tune_freshops_validate.jl plus the cross-process determinism check recorded below.
@testitem "tuner: supermajority rule and its tie probability" begin
    using PureBLAS: _tune_wins_it, _tune_rounds, _TUNE_ROUNDS, _TUNE_ALPHA, _TUNE_NKNOBS

    # Default 5 rounds: 4 or 5 wins displaces, 3 does not. One spoiled round is survivable, two is not.
    @test _tune_wins_it(5, 5)
    @test _tune_wins_it(4, 5)
    @test !_tune_wins_it(3, 5)
    @test !_tune_wins_it(0, 5)
    @test _tune_wins_it(_TUNE_ROUNDS - 1)      # the default is DERIVED, so assert it relationally
    @test !_tune_wins_it(_TUNE_ROUNDS - 2)

    # More rounds tightens it, which is how determinism is DIALLED rather than assumed.
    @test !_tune_wins_it(7, 9)
    @test _tune_wins_it(8, 9)

    # The tie false-positive rate is (rounds+1)/2^rounds — asserted so the docstring cannot drift from
    # the arithmetic. This is the number that replaces "5% is above the probes' resolution", which was
    # an unverified fleet-empirical claim; this one is exact and a property of the rule alone.
    tie_fp(r) = (r + 1) / 2.0^r
    @test tie_fp(5) ≈ 0.1875
    @test tie_fp(9) ≈ 0.01953125
    @test tie_fp(13) < 0.002
    # ...and it must be monotone decreasing in rounds, or "dial it with `rounds`" would be false.
    @test all(tie_fp(r + 1) < tie_fp(r) for r in 3:20)

    # ── THE ROUND COUNT IS DERIVED, and this pins the derivation so no literal can creep back.
    # The rule: with `ncand` duels per sweep, the family-wise tie rate must fit the per-knob share of
    # the one stated risk budget. Everything below follows from _TUNE_ALPHA alone.
    budget = _TUNE_ALPHA / _TUNE_NKNOBS
    for c in (2, 3, 4, 6, 8)
        r = _tune_rounds(c)
        @test c * tie_fp(r) <= budget                    # it MEETS the budget...
        @test r == 5 || c * tie_fp(r - 1) > budget       # ...and is the SMALLEST r that does
    end
    # More candidates can never need fewer rounds — the multiple-comparisons correction, asserted.
    @test all(_tune_rounds(c + 1) >= _tune_rounds(c) for c in 1:12)
    # The default serves the widest sweep in the tree (6 candidates: _measure_axpy_unroll).
    @test _TUNE_ROUNDS == _tune_rounds(6)
    # And it is comfortably stricter than the 5 rounds that measurably failed: at 5 rounds a 6-candidate
    # sweep flips ~70% of the time at a tie, which is what `axpy_band` was observed doing.
    @test 6 * tie_fp(5) > 0.5
    @test _TUNE_ROUNDS > 5
end

# The knob resolvers must return something USABLE on any host, including one where the measurement
# throws or is skipped (precompilation). `OncePerProcess` poisons the whole process if its initializer
# raises, so every `_measure_*` is written to be total — this asserts the contract at the resolver.
@testitem "tuner: Measure-tier resolvers are total and in-range" begin
    using PureBLAS: _cgemvn_nc_big, _ger_np, _vwidth, _CGEMVN_NC

    W = _vwidth(Float64)
    nc = _cgemvn_nc_big()
    @test nc isa Int
    @test nc in (_CGEMVN_NC, W, 3W ÷ 2)          # exactly the derived candidate set, nothing else
    @test nc >= 1
    @test _cgemvn_nc_big() === nc                # OncePerProcess: stable within a process

    np = _ger_np()
    @test np isa Int
    @test np in (1, 2, 4, 8)
    @test _ger_np() === np
end

# Every knob `bench/calibrate.jl` can WRITE must be a knob `src/tune.jl` declares it OWNS.
#
# These two lists drifted apart in both directions (found 2026-08-29). calibrate wrote four keys that
# `_TUNABLE_KEYS` did not list, which had two consequences: `tuning_status()` under-reported a tuned
# machine, and — once `bench/plots.jl` began accepting a legitimately tuned box as a valid gate subject
# (`_tuned_pins_ok`) — a properly tuned box would have had its cache REFUSED, because four of the pins
# `tune!()` itself had just written looked unowned.
#
# Only the KNOBS ⊆ _TUNABLE_KEYS direction is asserted. The reverse gap is deliberate and must NOT be
# "fixed": `gbtrf_cross`, `pbtrf_*` and `brd_nb` are declarable user pins with no calibrator, so
# `tune!()` can never set them — pretending otherwise is what mis-scoped pbtrfU/gbtrf/gesvd as user
# actions when they are code work.
#
# calibrate.jl is not loadable from the test env (it is a bench/ script with its own project), so the
# list is read as TEXT — the same approach `test/knob_registry.jl` takes to src/.
@testitem "tune registry: every calibrate.jl KNOB is declared in _TUNABLE_KEYS" tags = [:unit] begin
    using PureBLAS: _TUNABLE_KEYS
    calib = joinpath(@__DIR__, "..", "bench", "calibrate.jl")
    @test isfile(calib)
    src = read(calib, String)
    m = match(r"const\s+KNOBS\s*=\s*\((.*?)\n\s*\)"s, src)
    @test m !== nothing                       # if KNOBS is restructured, this lint must be updated, not deleted
    written = Set(String.([x.captures[1] for x in eachmatch(r"\"([a-z0-9_]+)\"\s*=>", m.captures[1])]))
    if isempty(written)                       # tolerate a different KNOBS shape: fall back to bare strings
        written = Set(String.([x.captures[1] for x in eachmatch(r"\"([a-z0-9_]+)\"", m.captures[1])]))
    end
    @test !isempty(written)
    undeclared = sort(collect(setdiff(written, Set(String.(_TUNABLE_KEYS)))))
    isempty(undeclared) || @error "bench/calibrate.jl writes preference key(s) that src/tune.jl does " *
        "not declare in _TUNABLE_KEYS. A tuned box would then look partly un-owned, and save_cache's " *
        "tuned-state carve-out would refuse it." undeclared
    @test isempty(undeclared)
end

@testitem "tune!: a dropped calibration run reports its reason" tags = [:unit] begin
    using PureBLAS
    fail(code) = try
        run(`$(Base.julia_cmd()) --startup-file=no -e "exit($code)"`)
        nothing
    catch e
        e
    end
    @test occursin("machine busy", PureBLAS._calib_failure(fail(3)))
    @test occursin("not frequency-locked", PureBLAS._calib_failure(fail(4)))
    @test occursin("above the requested cpufreq cap", PureBLAS._calib_failure(fail(5)))
    @test occursin("exited with code 7", PureBLAS._calib_failure(fail(7)))
end

# ── tune!(level; routines): levels, votes, the per-host store ───────────────────────────────────────
# Nothing below measures. The calibration processes are replaced by functions that return fixed
# results, and the store is a file in a temporary directory, so the items are fast, give the same
# answer on every machine, and touch neither the user's preferences nor their scratch space.

@testitem "tune!: levels and the routines filter choose the knobs" tags = [:unit] begin
    using PureBLAS: _tune_plan, _TUNE_STORE, _TUNE_ROUTINES
    stored = collect(String.(keys(_TUNE_STORE)))
    @test stored == ["pbtrf_cross_kd", "pbtrf_u_native_kd", "geqp3_blk_area"]

    q = _tune_plan(:quick, nothing)
    @test (q.runs, q.quorum, q.script) == (1, 1, "quick_tune.jl")
    @test q.knobs == stored
    c = _tune_plan(:common, nothing)
    @test (c.runs, c.quorum, c.script) == (3, 2, "quick_tune.jl")
    @test c.knobs == stored
    f = _tune_plan(:full, nothing)
    @test (f.runs, f.quorum, f.script) == (3, 3, "calibrate.jl")
    @test issubset(stored, f.knobs) && "ger_panel_np" in f.knobs
    @test allunique(f.knobs)
    # The design's budgets: :quick at most about 2 minutes, :common under 10.
    @test q.secs <= 120 && c.secs < 600 && c.secs == 3 * q.secs

    @test _tune_plan(:quick, [:pbtrf]).knobs == ["pbtrf_cross_kd", "pbtrf_u_native_kd"]
    @test _tune_plan(:common, ["geqp3"]).knobs == ["geqp3_blk_area"]
    @test _tune_plan(:full, [:ger, :pbtrf]).knobs == ["pbtrf_cross_kd", "pbtrf_u_native_kd", "ger_panel_np"]
    @test _tune_plan(:quick, [:pbtrf]).secs < q.secs
    @test_throws "level must be :quick, :common or :full" _tune_plan(:fast, nothing)
    @test_throws "no tuning for routine :getrf" _tune_plan(:quick, [:getrf])
    @test_throws "have no knob at this level; use :full" _tune_plan(:quick, [:ger])

    # Every calibrator of bench/calibrate.jl belongs to exactly one routine, and no routine names a
    # calibrator that does not exist.
    src = read(joinpath(@__DIR__, "..", "bench", "calibrate.jl"), String)
    m = match(r"const\s+KNOBS\s*=\s*\((.*?)\n\)"s, src)
    knobs = [String(x.captures[1]) for x in eachmatch(r"name = \"([a-z0-9_]+)\"", m.captures[1])]
    routed = collect(Iterators.flatten(values(_TUNE_ROUTINES)))
    @test allunique(routed)
    @test sort(routed) == sort(knobs)
end

@testitem "tune!: a value is kept when the quorum of processes reports it" tags = [:unit] begin
    using PureBLAS: _tune_vote
    r(ps...) = Dict{String, Int}(ps...)
    # One process: what it measured.
    @test _tune_vote([r("a" => 1)], 1) == (Dict("a" => 1), String[])
    runs = [r("a" => 32, "b" => 8, "c" => 5), r("a" => 32, "b" => 16, "c" => 5), r("a" => 24, "b" => 24)]
    # Majority: `a` and `c` have two agreeing processes, `b` has three different values.
    @test _tune_vote(runs, 2) == (Dict("a" => 32, "c" => 5), ["b"])
    # Unanimous: none of them agrees in all three, and a missing report is not agreement.
    @test _tune_vote(runs, 3) == (Dict{String, Any}(), ["a", "b", "c"])
    @test _tune_vote([r("a" => 7), r("a" => 7), r("a" => 7)], 3) == (Dict("a" => 7), String[])
    # A key only one of three processes decided is not kept by a majority.
    @test _tune_vote([r("a" => 7), r(), r()], 2) == (Dict{String, Any}(), ["a"])
end

@testitem "tune!: the per-host store, its fingerprint and per-type values" tags = [:unit] begin
    using PureBLAS
    using PureBLAS: _tune_store_read, _tune_store_write, _tune_store_apply!, _TUNE_STORE, _TUNE_ELTYPES
    live = Dict(k => [r[] for r in refs] for (k, refs) in pairs(_TUNE_STORE))
    mktempdir() do dir
        f = joinpath(dir, "sub", "knobs.txt")
        @test isempty(_tune_store_read(f, "fp"))                       # absent
        d = Dict("pbtrf_cross_kd" => 40, "pbtrf_cross_kd.ComplexF64" => 16, "geqp3_blk_area" => 4096)
        _tune_store_write(f, "fp", d)
        @test _tune_store_read(f, "fp") == d
        # Written on another machine, or under another Julia: reads as nothing measured.
        @test isempty(_tune_store_read(f, "other machine"))
        # A malformed file, an unknown knob and an unknown element type all read as nothing measured.
        for body in ("fp\npbtrf_cross_kd=forty\n", "fp\nno_such_knob=1\n", "fp\npbtrf_cross_kd.Float16=8\n", "")
            write(f, body)
            @test isempty(_tune_store_read(f, "fp"))
        end
        try
            _tune_store_apply!(d)
            # A plain value covers every element type; a per-type value overrides it for that type.
            @test [r[] for r in _TUNE_STORE.pbtrf_cross_kd] == [40, 40, 40, 16]
            @test _TUNE_ELTYPES[4] === ComplexF64
            @test all(r -> r[] == -1, _TUNE_STORE.pbtrf_u_native_kd)   # not in the store: unmeasured
            @test all(r -> r[] == 4096, _TUNE_STORE.geqp3_blk_area)
            # The stored value is what geqp3 uses, unless a Preference pins the knob.
            @test PureBLAS._geqp3_blk_area() == something(PureBLAS._GEQP3_BLK_AREA, 4096)
            _tune_store_apply!(Dict{String, Int}())
            @test PureBLAS._geqp3_blk_area() == something(PureBLAS._GEQP3_BLK_AREA, 0)   # untuned: area 0
        finally
            foreach(k -> foreach((r, v) -> r[] = v, _TUNE_STORE[k], live[k]), keys(_TUNE_STORE))
        end
    end
end

@testitem "tune!: force, then pin, then stored value, then fallback" tags = [:unit] begin
    using PureBLAS
    using PureBLAS: _tune_value, _tune_pin
    # (force, pin, stored, fallback); -1 is "unset" for force and stored, `nothing` for the pin.
    @test _tune_value(-1, nothing, -1, 2) == 2          # nothing known: the fallback
    @test _tune_value(-1, nothing, 24, 2) == 24         # measured on this host
    @test _tune_value(-1, 32, 24, 2) == 32              # a pin outranks the measurement
    @test _tune_value(-1, 32, -1, 2) == 32
    @test _tune_value(8, 32, 24, 2) == 8                # the force instrument outranks everything
    @test _tune_value(0, nothing, 24, 2) == 0           # and 0 is a value, not "unset"
    @test _tune_value(-1, nothing, typemax(Int), 2) == typemax(Int)

    # A pin is an integer for every type, or a table for the types it names.
    @test isnothing(_tune_pin(nothing, Float64, "k"))
    @test _tune_pin(32, Float32, "k") == 32 == _tune_pin(32, ComplexF64, "k")
    tbl = Dict{String, Any}("Float32" => 32, "ComplexF64" => 24)
    @test _tune_pin(tbl, Float32, "k") == 32
    @test _tune_pin(tbl, ComplexF64, "k") == 24
    @test isnothing(_tune_pin(tbl, Float64, "k"))       # not named: falls through to the store
    @test_throws "preference `k` must be an integer or a table" _tune_pin("32", Float64, "k")
    @test_throws "preference `k` must be an integer or a table" _tune_pin(Dict("Float16" => 8), Float64, "k")
    @test_throws "preference `k` must be an integer or a table" _tune_pin(Dict("Float32" => "8"), Float64, "k")

    # The pbtrf switches as this build resolves them: a pinned type reads its pin whatever the store
    # holds, and an unpinned type with nothing stored reads the built-in value for this hardware.
    # autotune_tests.jl holds those values for the machines they were measured on.
    using PureBLAS: _TUNE_STORE, _TUNE_ELTYPES, _HW
    for (key, pref, resolve, builtin) in (
                ("pbtrf_cross_kd", PureBLAS._PBTRF_CROSS_PREF, PureBLAS._pbtrf_cross, PureBLAS._at_pbtrf_cross),
                ("pbtrf_u_native_kd", PureBLAS._PBTRF_UCROSS_PREF, PureBLAS._pbtrf_ucross, PureBLAS._at_pbtrf_ucross),
            ), (i, T) in enumerate(_TUNE_ELTYPES)
        ref = _TUNE_STORE[Symbol(key)][i]
        old = ref[]
        try
            pin = _tune_pin(pref, T, key)
            ref[] = 48
            @test resolve(T) == something(pin, 48)
            ref[] = -1
            @test resolve(T) == something(pin, builtin(_HW, T))
        finally
            ref[] = old
        end
    end
end

@testitem "tune!: only values from other hardware are reported at load" tags = [:unit] begin
    using PureBLAS: _tune_store_foreign, _tune_store_file
    mktempdir() do depot
        dir = joinpath(depot, "tune")
        at(fp) = joinpath(dir, basename(_tune_store_file(fp)))
        zen4, zen4old, zen3 = at.(("AMD/25/simd64/jl1.13/llvm20.1", "AMD/25/simd64/jl1.12/llvm18.1", "AMD/25/simd32/jl1.13/llvm20.1"))
        @test !_tune_store_foreign(zen4)                 # no directory: never tuned
        mkpath(dir)
        @test !_tune_store_foreign(zen4)                 # never tuned
        write(zen3, "")
        @test _tune_store_foreign(zen4)                  # only another machine was measured
        write(zen4old, "")
        @test !_tune_store_foreign(zen4)                 # this machine was, under another Julia
        rm(zen4old)
        write(zen4, "")
        @test !_tune_store_foreign(zen4)
    end
end

@testitem "tune!: whole runs with fixed results write what the level allows" tags = [:unit] begin
    using PureBLAS
    using PureBLAS: _tune, _tune_store_read
    using Base.CoreLogging: with_logger, NullLogger
    # `results[k]` is what process k reports: a Dict, or a String for a process that refused.
    function fake(results)
        k = Ref(0)
        return plan -> (k[] += 1; r = results[k[]]; r isa String ? r : filter(p -> first(split(p.first, '.')) in plan.knobs, r))
    end
    quiet(f) = with_logger(f, NullLogger())
    A = Dict("pbtrf_cross_kd.Float32" => 32, "pbtrf_cross_kd.Float64" => 24, "pbtrf_u_native_kd.Float64" => 128, "geqp3_blk_area" => 2048)
    B = merge(A, Dict("pbtrf_cross_kd.Float32" => 40, "ger_panel_np" => 4))
    C = merge(A, Dict("ger_panel_np" => 4))
    mktempdir() do dir
        store = joinpath(dir, "knobs.txt")
        pins = Pair{String, Any}[]
        pin! = (ps...) -> append!(pins, ps)
        go(level, results; kw...) = quiet(() -> _tune(level; runner = fake(results), store, pin!, fingerprint = "fp", kw...))

        # A dry run measures and writes nothing.
        @test go(:quick, [A]; dryrun = true) == A
        @test !isfile(store) && isempty(pins)

        # :quick keeps what its one process measured, in the store, and writes no Preference.
        @test go(:quick, [A]) == A
        @test _tune_store_read(store, "fp") == A && isempty(pins)

        # A busy machine: the process refuses, nothing is written, the earlier values stay.
        @test isnothing(go(:common, [B, "refused: machine busy (1-min load average above 1.5)", B]))
        @test _tune_store_read(store, "fp") == A && isempty(pins)

        # :common keeps a majority. Float32 is 40 in two of three processes.
        @test go(:common, [B, A, B])["pbtrf_cross_kd.Float32"] == 40
        @test _tune_store_read(store, "fp") == merge(A, Dict("pbtrf_cross_kd.Float32" => 40))
        @test isempty(pins)                              # `ger_panel_np` is not a :common knob

        # :full needs all three. Float32 disagrees, so it keeps the value :common stored; the
        # Preference knob agrees in the two processes that report it, which is not all three.
        r = go(:full, [B, A, C])
        @test !haskey(r, "pbtrf_cross_kd.Float32") && !haskey(r, "ger_panel_np")
        @test _tune_store_read(store, "fp") == merge(A, Dict("pbtrf_cross_kd.Float32" => 40))
        @test pins == ["tuned_for" => "fp"]              # measured, nothing to pin: still marked tuned
        empty!(pins)
        @test go(:full, [B, B, C])["ger_panel_np"] == 4
        @test pins == ["ger_panel_np" => 4, "tuned_for" => "fp"]

        # `routines` replaces only that routine's values and leaves the rest of the store alone.
        empty!(pins)
        @test go(:quick, [Dict("geqp3_blk_area" => 512)]; routines = [:geqp3]) == Dict("geqp3_blk_area" => 512)
        kept = merge(A, Dict("pbtrf_cross_kd.Float32" => 40, "geqp3_blk_area" => 512))
        @test _tune_store_read(store, "fp") == kept
        @test go(:full, [C, C, C]; routines = [:ger]) == Dict("ger_panel_np" => 4)
        @test pins == ["ger_panel_np" => 4]              # a partial :full does not mark the machine tuned
        # A run that decides nothing (the machine state moved) leaves the store as it was.
        @test isempty(go(:quick, [Dict{String, Int}()]; routines = [:geqp3]))
        @test _tune_store_read(store, "fp") == kept
        # When the Preferences cannot be written, the store is not written either.
        broken = (ps...) -> error("read-only")
        @test_throws "read-only" quiet(() -> _tune(:full; runner = fake([C, C, C]), store, pin! = broken, fingerprint = "fp"))
        @test _tune_store_read(store, "fp") == kept

        # With no earlier value, a stored knob without the votes takes the middle of the reports: the
        # untuned kernels would be further off. A Preference knob still needs all three.
        x(v) = Dict("pbtrf_cross_kd.Float64" => v, "ger_panel_np" => v)
        fresh = joinpath(dir, "fresh.txt")
        empty!(pins)
        r = quiet(() -> _tune(:full; runner = fake([x(48), x(64), x(40)]), store = fresh, pin!, fingerprint = "fp"))
        @test r == Dict("pbtrf_cross_kd.Float64" => 48) == _tune_store_read(fresh, "fp")
        @test pins == ["tuned_for" => "fp"]

        # A store written under another fingerprint is not merged into.
        quiet(() -> _tune(:quick; runner = fake([Dict("geqp3_blk_area" => 64)]), store, pin!, fingerprint = "new", routines = [:geqp3]))
        @test _tune_store_read(store, "new") == Dict("geqp3_blk_area" => 64)
        @test isempty(_tune_store_read(store, "fp"))

        # As deps/build.jl runs it: no Preference is written, the store still is.
        empty!(pins)
        @test quiet(() -> _tune(:full; runner = fake([C, C, C]), store, pin! = nothing, fingerprint = "fp")) == C
        @test _tune_store_read(store, "fp") == A && isempty(pins)
    end
end

@testitem "tune!: refuses before measuring when the results could not be used" tags = [:unit] begin
    using PureBLAS
    using PureBLAS: _tune_check_stale, _tune_check_writable, _tune_store_file, _tune_maxload
    # Pins measured elsewhere: the calibrators would skip them, so tune! says how to remove them.
    st(stored, pins) = (; stored, current = "here", pins)
    @test isnothing(_tune_check_stale(st("here", Dict("gemv_mr" => 8))))
    @test isnothing(_tune_check_stale(st(nothing, Dict("gemv_mr" => 8))))      # the user's own pin
    @test isnothing(_tune_check_stale(st("elsewhere", Dict{String, Any}())))
    @test_throws "delete_preferences!(PureBLAS, \"tuned_for\", \"gemv_mr\"; force = true)" _tune_check_stale(
        st("elsewhere", Dict("gemv_mr" => 8))
    )
    mktempdir() do dir
        @test isnothing(_tune_check_writable(dir, "x")) && isempty(readdir(dir))
        @test_throws "cannot write Preferences" _tune_check_writable(joinpath(dir, "missing"), "Preferences")
    end
    # Two machines or Julia versions that share a depot have a store each, named with portable characters.
    a, b = _tune_store_file("GenuineIntel/6/jl1.12"), _tune_store_file("GenuineIntel/6/jl1.13")
    @test a != b && dirname(a) == dirname(b)
    @test basename(a) == "knobs-GenuineIntel-6-jl1.12.txt"
    @test PureBLAS.tuning_status().store_file == _tune_store_file()
    # The fingerprint names the core, every cache size, the register count and the toolchain.
    fp = PureBLAS._tuning_fingerprint()
    @test occursin(r"^\w[^/]*/\d+/simd\d+/l1:\d+/l2:\d+/l3:\d+/nvreg\d+/jl\d+\.\d+/llvm\d+\.\d+$", fp)
    @test occursin("/l2:$(PureBLAS._L2_BYTES)/", fp)
    # The load limit is one setting, read by tune! and by the scripts it starts.
    @test withenv(_tune_maxload, "PUREBLAS_TUNE_MAXLOAD" => nothing) == 1.5
    @test withenv(_tune_maxload, "PUREBLAS_TUNE_MAXLOAD" => "3") == 3.0
end

@testitem "tune!: the calibrators' picks from fixed timings" tags = [:unit] begin
    using PureBLAS
    include(joinpath(@__DIR__, "..", "bench", "quick_tune.jl"))     # not run as a script: defines only
    # Ratios recorded on Zen4 (n = 4096), narrow-band kernel time over wide-band kernel time.
    lo = PBTRF_CROSS_LADDER; up = PBTRF_U_NATIVE_LADDER
    @test pick_crossover(lo, [0.245, 0.413, 0.433, 0.598, 0.736, 1.008, 1.186, 1.181, 1.54]) == 32     # Float32
    @test pick_crossover(lo, [0.241, 0.492, 0.516, 0.79, 1.05, 1.338, 1.436, 1.527, 1.852]) == 24      # Float64
    @test pick_crossover(lo, [0.246, 0.437, 0.58, 0.857, 1.193, 0.915, 0.995, 1.174, 1.508]) == 24     # ComplexF64
    @test pick_crossover(up, [0.766, 0.776, 0.707, 0.894, 1.039, 0.942, 1.055, 1.215, 1.081]) == 192   # Float32
    @test pick_crossover(up, [0.755, 0.851, 0.911, 0.956, 1.235, 1.059, 1.144, 1.561, 1.242]) == 128   # Float64
    # The wide-band kernel wins everywhere, or nowhere.
    @test pick_crossover(lo, fill(1.5, length(lo))) == first(lo)
    @test pick_crossover(lo, fill(0.5, length(lo))) == typemax(Int)

    # geqp3: panels lose on the small shapes and win on the large ones.
    area(m, n) = m * (n - 16)
    shapes = [(16, 24), (32, 32), (64, 64), (128, 128)]              # areas 128, 512, 3072, 14336
    best, gain = pick_area(shapes, [0.5, 0.8, 1.2, 1.5], area, 8)
    @test best == 1024 && gain ≈ (1 / 0.5 + 1 / 0.8) / 2
    @test first(pick_area(shapes, [1.2, 1.2, 1.2, 1.2], area, 8)) == 0

    # What the script writes is what `tune!` parses, per-type tables included.
    io = IOBuffer()
    emit_results(io, Pair{String, Any}["pbtrf_cross_kd" => Dict("Float64" => 24, "ComplexF32" => typemax(Int)), "geqp3_blk_area" => 1024])
    @test PureBLAS._tune_parse(readlines(seekstart(io))) ==
        Dict("pbtrf_cross_kd.Float64" => 24, "pbtrf_cross_kd.ComplexF32" => typemax(Int), "geqp3_blk_area" => 1024)
    @test isnothing(PureBLAS._tune_parse(["not a result line"]))
end

@testitem "deps/build.jl: PUREBLAS_BUILD_TUNE selects the level" tags = [:unit] begin
    using PureBLAS
    build = joinpath(@__DIR__, "..", "deps", "build.jl")
    function go(mode; ci = nothing)
        out = IOBuffer()
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no $build`, "PUREBLAS_BUILD_TUNE" => mode, "CI" => ci)
        p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
        return p.exitcode, String(take!(out))
    end
    code, out = go("skip")                               # nothing runs
    @test iszero(code) && occursin("PUREBLAS_BUILD_TUNE=skip: keep-awake probe and tuning skipped", out)
    code, out = go(nothing; ci = "true")                 # nor on a CI machine that sets no level
    @test iszero(code) && occursin("CI=true: keep-awake probe and tuning skipped", out)
    code, out = go("fast"; ci = "true")                  # a level that is set is read there too
    @test !iszero(code) && occursin("PUREBLAS_BUILD_TUNE must be", out)
    code, out = go("fast")                               # not a level
    @test code != 0 && occursin("PUREBLAS_BUILD_TUNE must be quick, common, full or skip", out)
    # The levels the build accepts are the levels `tune!` has.
    src = read(build, String)
    @test all(l -> occursin("\"$l\"", src), ("quick", "common", "full"))
    @test keys(PureBLAS._TUNE_LEVELS) == (:quick, :common, :full)
end

# A measured or pinned switch can lie far below the built-in one. The force Refs send every band from
# kd = 2 up to the blocked kernels, the narrowest band they are defined for.
@testitem "pbtrf: the blocked kernels factor every band correctly" begin
    using PureBLAS, LinearAlgebra, Random
    using PureBLAS: _FKR_pbtrf_cross_kd, _FKR_pbtrf_u_native_kd
    old = (_FKR_pbtrf_cross_kd[], _FKR_pbtrf_u_native_kd[])
    try
        _FKR_pbtrf_cross_kd[] = 2
        _FKR_pbtrf_u_native_kd[] = 2
        @testset "$T uplo=$uplo kd=$kd n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
                uplo in ('L', 'U'), kd in (0, 1, 2, 3, 4, 7, 16), n in (1, 2, 5, 67)

            kd < n || continue
            @test PureBLAS._pbtrf_cross(T) == 2 == PureBLAS._pbtrf_ucross(T)
            Random.seed!("blocked pbtrf T=$T uplo=$uplo kd=$kd n=$n")
            A = zeros(T, n, n)
            for j in 1:n, i in j:min(n, j + kd)
                A[i, j] = i == j ? T(2kd + 4) : randn(T) * real(T)(0.3)
                A[j, i] = conj(A[i, j])
            end
            AB = zeros(T, kd + 1, n)
            for j in 1:n, i in (uplo == 'L' ? (j:min(n, j + kd)) : (max(1, j - kd):j))
                AB[(uplo == 'L' ? 1 : kd + 1) + i - j, j] = A[i, j]
            end
            PureBLAS.pbtrf!(AB; uplo, kd)
            F = zeros(T, n, n)
            for j in 1:n, i in (uplo == 'L' ? (j:min(n, j + kd)) : (max(1, j - kd):j))
                F[i, j] = AB[(uplo == 'L' ? 1 : kd + 1) + i - j, j]
            end
            rec = uplo == 'L' ? F * F' : F' * F
            @test rec ≈ A rtol = 100 * eps(real(T))
        end
    finally
        _FKR_pbtrf_cross_kd[], _FKR_pbtrf_u_native_kd[] = old
    end
end
