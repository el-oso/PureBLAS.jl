# docs/src/knobs.md must match what test/knob_registry.jl generates from src/.
#
# Same contract as bench/check_artifacts_current.sh: a published artifact is a pure function of its
# source, so the check is "regenerate and compare", not "look plausible". Without this the registry is
# a snapshot that silently ages — which is the failure it exists to prevent.
@testitem "knob registry: marker binding is one-to-one" begin
    include(joinpath(@__DIR__, "knob_registry.jl"))
    # GROUND TRUTH, not a sanity check. Every failure of this scanner class has been MIS-attribution,
    # which passes any `!isempty(result)` test — so the binder is pinned to a source whose correct
    # answer is known by construction, with the exact shapes that broke it:
    #   * two ADJACENT marked knobs (the case that gave 4 rows a neighbour's justification);
    #   * a marked knob followed by an UNMARKED one (must not inherit);
    #   * prose containing "PDM:" that is NOT a marker (src/ really does contain these).
    #   * a call SPLIT ACROSS LINES (the shape `gemm_mt_work` shipped in, which the physical-line
    #     matcher never saw — the knob was missing from knobs.md and its marker was silently dropped).
    fx = split(
        """
        # PDM: Derived — alpha reason. | tune: n/a
        const _A = @load_preference("alpha", _L1_BYTES ÷ 2)::Int
        # PDM: Literal — beta reason. | tune: candidate
        const _B = @load_preference("beta", 16)::Int
        const _C = @load_preference("gamma", 32)::Int
        # PDM: P = `@load_preference`; D = DERIVED — prose, not a marker
        const _D = @load_preference("delta", 8)::Int
        # PDM: Measured — epsilon reason. | tune: candidate
        const _E = @load_preference(
            "epsilon", _JOIN * _AMORT * _fpc(Float64)
        )::Int
        const _F = @load_preference("zeta", 4)::Int
        """, '\n'
    )
    r = bind_knobs(fx)
    @test [x.key for x in r] == ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    @test [x.tier for x in r] == ["Derived", "Literal", "Unaudited", "Unaudited", "Measured", "Unaudited"]
    @test r[1].pdm == "alpha reason. | tune: n/a"      # alpha keeps its own, not beta's
    @test r[3].pdm == ""                                # gamma does NOT inherit beta's marker
    @test r[4].tier == "Unaudited"                      # prose "PDM: P = …" must not bind
    @test r[5].const_name == "_E"                       # the split call binds under ITS const name…
    @test startswith(r[5].default, "_JOIN * _AMORT")    # …with the default read from the NEXT line
    @test r[6].pdm == ""                                # and zeta does not inherit epsilon's marker
end

@testitem "knob registry: every knob carries a PDM marker" begin
    include(joinpath(@__DIR__, "knob_registry.jl"))
    # All 120 were classified on 2026-08-21, so "Unaudited" is now a REGRESSION, not a backlog: it
    # means a knob arrived without a justification or lost the one it had. Enforced rather than
    # reported, because a category that is allowed to be non-empty quietly fills up again.
    missing_marker = [r.key for r in knob_rows() if r.tier == "Unaudited"]
    isempty(missing_marker) || @error "knob(s) with no `# PDM:` marker. Every tuning knob must declare \
        its tier and why: `# PDM: <Derived|Measured|Literal> — <one line> | tune: <cost>`. A \
        Literal additionally needs fleet evidence that one value suits every µarch (task #164)." knobs = missing_marker
    @test isempty(missing_marker)
end

@testitem "knob registry: no `PDM: Exempt` marker in src/" begin
    include(joinpath(@__DIR__, "exempt_lint.jl"))    # defines exempt_scan; the CLI guard skips execution
    hits = exempt_scan()
    isempty(hits) || @error "the PDM ladder has no Exempt tier — see test/exempt_lint.jl" hits
    @test isempty(hits)
end

@testitem "knob registry: docs/src/knobs.md is current" begin
    include(joinpath(@__DIR__, "knob_registry.jl"))
    want = knob_markdown()
    path = joinpath(@__DIR__, "..", "docs", "src", "knobs.md")
    if !isfile(path)
        @error "docs/src/knobs.md is missing — regenerate: julia --project=. test/knob_registry.jl"
        @test false
    else
        got = read(path, String)
        got == want || @error "docs/src/knobs.md is STALE w.r.t. src/. A knob was added, removed, or \
            its default/`# PDM:` marker changed. Regenerate: julia --project=. test/knob_registry.jl"
        @test got == want
    end
end

# EVERY PREFERENCE KEY `bench/calibrate.jl` CAN WRITE MUST BE IN `PureBLAS._TUNABLE_KEYS`.
#
# The two lists have now drifted apart twice, and the second time was expensive. `_tuned_pins_ok()`
# in bench/plots.jl treats any active pin that is NOT in `_TUNABLE_KEYS` as evidence the box is in an
# unrecognised hand-pinned state, and `save_cache` then refuses to write. On 2026-09-10 `tune!()`
# pinned `gemvt_percol_amin` and `gemvt_perscan` — both written by its own calibrators, neither
# listed — so a full 8-group Zen4 sweep measured for ~2 h and produced no cache at all.
#
# Static scan, deliberately: calibrate.jl lives in the `bench` env and must not be loaded here. The
# keys it can emit are `"name" => value` literals in `Pair{String, Any}[...]` returns, which is the
# same shape `test/knob_registry.jl` already relies on for `src/`.
@testitem "knob registry: every key calibrate.jl writes is in _TUNABLE_KEYS" begin
    using PureBLAS
    # quick_tune.jl holds the calibrators calibrate.jl includes.
    src = join(read(joinpath(@__DIR__, "..", "bench", f), String) for f in ("calibrate.jl", "quick_tune.jl"))
    # Only keys inside a `Pair{String, Any}[...]` literal are preference keys. A bare `"name" =>`
    # elsewhere is an A/B ARM label (`"percol" => (c -> ...)`) or a local status flag, not a pin.
    emitted = Set{String}()
    for blk in eachmatch(r"Pair\{String,\s*Any\}\[(.*?)\]"s, src),
            m in eachmatch(r"\"([a-z][a-z0-9_]*)\"\s*=>", blk.captures[1])

        push!(emitted, m.captures[1])
    end
    unlisted = sort(collect(setdiff(emitted, Set(PureBLAS._TUNABLE_KEYS))))
    isempty(unlisted) || @error "bench/calibrate.jl can write preference key(s) absent from \
        `PureBLAS._TUNABLE_KEYS` (src/tune.jl). A pin on an unlisted key makes bench/plots.jl refuse \
        to save the gate cache — silently, from the sweep's point of view. Add them to \
        `_TUNABLE_KEYS`." keys = unlisted
    @test isempty(unlisted)
end

# The `tune:` field is what a reader consults to find out whether `tune!()` can set a knob, and a
# Measured knob is the only tier that asks for a pin, so a wrong answer there sends someone to run a
# tuner that will never touch it. `none` declares that no calibrator exists — the ORPHANED case. This
# lint checks the declaration against `bench/calibrate.jl` IN BOTH DIRECTIONS; it does not require a
# calibrator to exist, which would contradict the deliberate gap documented in test/tuner_tests.jl.
@testitem "knob registry: every Measured knob's tune: field matches calibrate.jl" begin
    include(joinpath(@__DIR__, "knob_registry.jl"))
    # quick_tune.jl holds the calibrators calibrate.jl includes.
    src = join(read(joinpath(@__DIR__, "..", "bench", f), String) for f in ("calibrate.jl", "quick_tune.jl"))
    emitted = Set{String}()
    for blk in eachmatch(r"Pair\{String,\s*Any\}\[(.*?)\]"s, src),
            m in eachmatch(r"\"([a-z][a-z0-9_]*)\"\s*=>", blk.captures[1])

        push!(emitted, m.captures[1])
    end
    @test !isempty(emitted)               # if KNOBS is restructured, update this lint, do not delete it

    measured = [r for r in knob_rows() if r.tier == "Measured"]
    @test !isempty(measured)
    undeclared = [r.key for r in measured if _kr_undeclared(r.pdm)]
    isempty(undeclared) || @error "Measured knob(s) with no ` | tune: …` tail. State the cost in \
        `tune!()`, or the literal `none` when no calibrator can reach the knob." knobs = undeclared
    @test isempty(undeclared)

    # Declares `none` yet a calibrator writes it: the knob is reachable and the marker hides it.
    stale = [r.key for r in measured if _kr_orphaned(r.pdm) && r.key in emitted]
    isempty(stale) || @error "Measured knob(s) declaring `tune: none` that bench/calibrate.jl DOES \
        write. Replace `none` with the cost." knobs = stale
    @test isempty(stale)

    # Declares a cost yet no calibrator writes it: the pin it advertises is unreachable.
    claimed = [
        r.key for r in measured if !_kr_orphaned(r.pdm) && !_kr_undeclared(r.pdm) &&
            !(r.key in emitted)
    ]
    isempty(claimed) || @error "Measured knob(s) whose ` | tune: …` names a cost although \
        bench/calibrate.jl writes no such key. These are ORPHANED — declare `tune: none` and give \
        the hand-sweep handle after it." knobs = claimed
    @test isempty(claimed)
end
