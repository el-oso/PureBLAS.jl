# Per-machine tuning: the fingerprint, the per-host store of measured values, the status queries, and
# the `tune!()` entry point.
#
# THIS FILE CONTAINS NO BENCHMARK. `tune!()` starts the calibration scripts in bench/ as child
# processes, one after the other. That keeps src/ free of timing code (`juliac --trim` has none to
# compile out and the allocation proofs see none), and it is what lets a value be confirmed across
# independent processes: page placement and allocator state differ per process and can change which
# kernel wins, which more repetitions inside one process cannot detect.

using Preferences: @load_preference, load_preference, set_preferences!

"""Identity of the machine + library state that a tuning run is valid for."""
function _tuning_fingerprint()
    # Several short `string` calls, because `__init__` reaches this and `juliac --trim` cannot resolve
    # one with more than ten arguments.
    # Vendor and family come from CPUID, which only x86 has; elsewhere LLVM's name of the core.
    cpu = string(_CPU_VENDOR === :Unknown ? Sys.CPU_NAME : String(_CPU_VENDOR), "/", _CPU_FAMILY, "/simd", _SIMD_BYTES)
    caches = string("/l1:", _L1_BYTES, "/l2:", _L2_BYTES, "/l3:", _L3_BYTES, "/nvreg", _NVREG)
    toolchain = string(
        # THE TOOLCHAIN IS PART OF THE MACHINE, for tuning purposes. Every pinned value is a
        # MEASURED crossover, and a crossover is a property of the emitted code as much as of
        # the silicon — change the compiler and the value can move while the hardware has not.
        # Found 2026-09-12: the fleet went 1.13.0-rc4 -> 1.13.0 (LLVM 20.1.8), and Zen4's
        # five pins kept reporting `is_tuned() = true` because the fingerprint saw only cache
        # sizes. The pins were stale and nothing said so. Julia's minor version and the LLVM
        # version are the two that move codegen; the patch level is deliberately excluded so a
        # bugfix release does not force a fleet-wide re-tune.
        "/jl", VERSION.major, ".", VERSION.minor,
        "/llvm", Base.libllvm_version.major, ".", Base.libllvm_version.minor
    )
    return string(cpu, caches, toolchain)
end

# A FINGERPRINT, NOT A BOOLEAN. `tuned = true` would go stale silently: move the depot to another
# machine, change a BIOS cache setting, or run in a container with a different CPU exposed, and a boolean
# still says "tuned" while every pinned value now describes hardware that is not there. Comparing the
# stored string against the live detection makes staleness self-announcing. The cost is one string
# compare at load.
#
# RUNTIME read into a Ref, not `@load_preference` into a const. The macro reads at COMPILE time and
# registers the key via `Base.record_compiletime_preference`, so writing it would invalidate the
# pkgimage — and `tune!()` writes exactly this key. That is what made an install cost precompile + tune
# + RECOMPILE. Read at runtime, `load_preference` registers nothing, so tuning costs a restart.


"""
    is_tuned() -> Bool

`true` when a complete `tune!(:full)` has run on this machine and the Preference pins it wrote still
match the detected hardware and the Julia version. Cheap: compares a stored fingerprint string against
the detected one, which does not contain the PureBLAS version. The per-host store of the `:quick` knobs
carries its own fingerprint; see [`tuning_status`](@ref).
"""
is_tuned() = (f = load_preference(@__MODULE__, "tuned_for"); !isnothing(f) && f == _tuning_fingerprint())

"""
    tuning_status() -> NamedTuple

`(tuned, stored, current, pins, store, store_file)`: whether a complete `tune!(:full)` is valid for this
machine, the fingerprint its pins were written for, the fingerprint detected now, the tuned Preference
keys currently set, the values in the per-host store that match this machine (`knob` or `knob.Type`),
and the path of that store. An empty `store` means that this machine was not measured and the built-in
values apply; deleting the file returns to that state.
"""
function tuning_status()
    cur = _tuning_fingerprint()
    pins = Dict{String, Any}()
    for k in _TUNABLE_KEYS
        v = load_preference(@__MODULE__, k)
        isnothing(v) || (pins[k] = v)
    end
    return (
        tuned = is_tuned(), stored = load_preference(@__MODULE__, "tuned_for"), current = cur, pins = pins,
        store = _tune_store_read(_tune_store_file(cur), cur), store_file = _tune_store_file(cur),
    )
end

# The keys `bench/calibrate.jl` may write. Kept here so `tuning_status()` can report them without
# loading the tuner, and so a key rename fails loudly in one place.
#
# ⚠ THIS LIST AND `bench/calibrate.jl`'s `KNOBS` HAD DRIFTED APART IN BOTH DIRECTIONS (found 2026-08-29).
# calibrate WRITES `gemvt_percol_window`, `gemvt_pf`, `trmv_fused_min` and `gbtrf_cmult`, none of which
# were listed here — so `tuning_status()` under-reported a tuned machine, and (once `bench/plots.jl`
# began accepting a tuned box as a valid gate subject) a legitimately tuned box would have been REFUSED
# because four of its own pins looked unowned. The four are added below.
# The reverse gap is real too and is NOT a bug to fix by deletion: `gbtrf_cross`, `gbtrf_nb`,
# `pbtrf_nb`, `pbtrf_nb_small` and `brd_nb` are declared tunable
# but have NO calibrator, so `tune!()` can never set them. They are kept here (the key is still a valid
# user pin) but must not be counted as "covered by tune!()" — a plan that assumed they were mis-scoped
# pbtrfU, gbtrf and gesvd as user actions when they are code work.
# `test/tuner_tests.jl` now asserts `KNOBS ⊆ _TUNABLE_KEYS` so this cannot drift silently again.
const _TUNABLE_KEYS = (
    "ger_panel_np", "potrf_upper_direct_max", "gbtrf_cross", "gbtrf_nb",
    "pbtrf_cross_kd", "pbtrf_u_native_kd", "pbtrf_nb", "pbtrf_nb_small",
    "brd_nb", "sytrf_cmult",
    # written by bench/calibrate.jl's KNOBS but previously unlisted here:
    "gemvt_percol_window", "gemvt_pf", "trmv_fused_min", "gbtrf_cmult",
    # The SME in-place-A column-panel cut. Its calibrator decomposes the crossover instead of duelling
    # candidates, so it adds no member to the multiple-comparison family `_TUNE_NKNOBS` splits.
    "sme_inplace_njp",
    # The threading amortisation floor. Its calibrator is the only one that needs a THREADED process, so
    # it DECLINES on `julia` with one thread rather than pinning a number it could not measure — which is
    # why the knob shipped with no calibrator at all and one Zen4 recording behind it.
    "gemm_mt_work",
    # 2026-09-10: THE DRIFT WAS STILL THERE, and it cost a whole Zen4 sweep.
    # `gemvt_percol_window` above is the KNOB's name in `KNOBS`, not a preference
    # key — that calibrator writes `gemvt_percol_amin`/`gemvt_percol_xmax`, and the
    # perscan calibrator writes `gemvt_perscan`. None of those three were listed, so
    # `bench/plots.jl`'s `_tuned_pins_ok()` classified them as pins "not owned by
    # tune!()" and `save_cache` REFUSED — silently as far as the sweep log was
    # concerned. All 8 groups measured for ~2 h on 2026-09-10 and wrote nothing.
    # `test/knob_registry_tests.jl` now lints this list against the key literals in
    # calibrate.jl so a rename or a new knob fails the suite instead of a sweep.
    "gemvt_percol_amin", "gemvt_percol_xmax", "gemvt_perscan",
    # 2026-09-09: gemv-N row-block height. Measure tier by necessity — after the
    # datapath correction no detected const separates Zen4 (wants 4) from
    # Zen5-mobile (wants 8); see bench/calibrate.jl `calibrate_gemv_mr`.
    "gemv_mr",
    # geqp3's unblocked-to-panels crossover area; set by the fixed cost of a panel's short calls.
    "geqp3_blk_area",
    # The four ZA level-1 floors. Each calibrator decomposes its own crossover — it times the ZA
    # kernel against the one it displaces across a size grid, rather than duelling candidate values
    # through the public entry, which cannot work here because the entry takes the ZA route only at or
    # above the floor being calibrated. So they add no member to the multiple-comparison family
    # `_TUNE_NKNOBS` splits, for the same reason `sme_inplace_njp` does not.
    "sme_dot_min", "sme_asum_min", "sme_scal_min", "sme_axpy_min",
)

# The tunable keys whose calibrator decomposes its own crossover instead of duelling candidate values
# (see the notes in the list above), and so are not members of the multiple-comparison family.
const _TUNE_DECOMPOSED_KEYS = (
    "sme_inplace_njp", "sme_dot_min", "sme_asum_min", "sme_scal_min", "sme_axpy_min",
    "geqp3_blk_area",
)
all(in(_TUNABLE_KEYS), _TUNE_DECOMPOSED_KEYS) ||
    error("PureBLAS: every `_TUNE_DECOMPOSED_KEYS` entry must also be listed in `_TUNABLE_KEYS`")
# The Bonferroni denominator that splits `_TUNE_ALPHA` (cpuinfo.jl): the number of Measure-tier keys
# that are settled by a duel between candidates. Counted from the list, so it follows the list. It
# counts KEYS, so a calibrator that writes two keys counts twice; that errs high, which is the safe
# direction — a larger denominator buys MORE rounds, costing conservatism and never correctness.
const _TUNE_NKNOBS = count(!in(_TUNE_DECOMPOSED_KEYS), _TUNABLE_KEYS)
const _TUNE_ROUNDS = _tune_rounds(6)        # widest sweep in the tree; the default for callers

# ── The per-host store ──────────────────────────────────────────────────────────────────────────────
# The measured values of the `_TUNE_STORE` knobs (cpuinfo.jl) live in a text file in PureBLAS's
# scratch space, so they belong to the machine and the depot, not to a project. The file is named
# after the fingerprint, so that two Julia versions, or two machines that share a depot over a
# network, keep a file each. Line 1 is the fingerprint the values were measured under; every other
# line is `knob=value` (every element type) or `knob.Type=value`. `__init__` reads it into the
# `_TUNE_STORE` Refs. A file that is absent, malformed, or written under another fingerprint reads as
# "nothing measured".

function _tune_store_file(fingerprint::AbstractString = _tuning_fingerprint())
    name = map(c -> isascii(c) && (isletter(c) || isdigit(c) || c == '.') ? c : '-', fingerprint)
    return joinpath(scratch_path(_MT_KEEPAWAKE_UUID, "tune"), string("knobs-", name, ".txt"))
end

# `key=value` lines as a Dict; `nothing` when a line is not of that form.
function _tune_parse(lines)
    d = Dict{String, Int}()
    for ln in lines
        kv = split(ln, '='; limit = 2)
        length(kv) == 2 || return nothing
        v = tryparse(Int, strip(kv[2]))
        isnothing(v) && return nothing
        d[String(strip(kv[1]))] = v
    end
    return d
end

# The Refs a store key addresses: all four of `knob`, or one for `knob.Type`. `nothing` for a key
# that names no stored knob or no element type.
function _tune_store_slots(key::AbstractString)
    parts = split(key, '.')
    knob = Symbol(parts[1])
    haskey(_TUNE_STORE, knob) || return nothing
    refs = _TUNE_STORE[knob]
    length(parts) == 1 && return refs
    length(parts) == 2 || return nothing
    i = findfirst(T -> string(T) == parts[2], _TUNE_ELTYPES)
    return isnothing(i) ? nothing : (refs[i],)
end

"""
    _tune_store_read(path, fingerprint) -> Dict{String, Int}

The values stored at `path`, or an empty Dict when the file is absent, unreadable, malformed, or was
written under a fingerprint other than `fingerprint`.
"""
function _tune_store_read(path::AbstractString, fingerprint::AbstractString)
    none = Dict{String, Int}()
    isfile(path) || return none
    # Not `readlines`: `__init__` reaches this, and `juliac --trim` cannot resolve its `ondone` call.
    lines = try
        split(read(path, String), '\n'; keepempty = false)
    catch e
        e isa Union{SystemError, Base.IOError} || rethrow()
        return none
    end
    (!isempty(lines) && lines[1] == fingerprint) || return none
    d = _tune_parse(@view lines[2:end])
    (isnothing(d) || any(k -> isnothing(_tune_store_slots(k)), keys(d))) && return none
    return d
end

# Make `d` the values the knobs resolve to in this process.
function _tune_store_apply!(d::AbstractDict)
    foreach(refs -> foreach(r -> r[] = -1, refs), _TUNE_STORE)
    for k in sort!(collect(keys(d)))            # `knob` sorts before `knob.Type`, which then overrides it
        foreach(r -> r[] = d[k], _tune_store_slots(k))
    end
    return nothing
end

function _tune_store_write(path::AbstractString, fingerprint::AbstractString, d::AbstractDict)
    mkpath(dirname(path))
    tmp = tempname(dirname(path))
    open(tmp, "w") do io
        println(io, fingerprint)
        foreach(k -> println(io, k, "=", d[k]), sort!(collect(keys(d))))
    end
    mv(tmp, path; force = true)
    return nothing
end

# Whether the directory of `file` holds measured values and all of them are from other hardware: the
# part of a file name before `-jl` names the machine. False when another Julia version measured here.
function _tune_store_foreign(file::AbstractString)
    dir = dirname(file)
    isdir(dir) || return false
    others = filter(startswith("knobs-"), readdir(dir))
    here = first(split(basename(file), "-jl"))
    return !isempty(others) && !any(startswith(here * "-jl"), others)
end

# Called from `__init__`: load this host's measured values. A machine that was not measured uses the
# built-in values without a message; one whose depot holds only the values of other hardware says so.
function _tune_store_init!()
    isempty(Base.DEPOT_PATH) && return nothing      # no depot, so no scratch space to read
    fp = _tuning_fingerprint()
    file = _tune_store_file(fp)
    _tune_store_apply!(_tune_store_read(file, fp))
    # Not while precompiling a package that loads PureBLAS, where it would print on every build. A
    # trimmed library has no use for it and pins the switch.
    @static if isnothing(_PBTRF_CROSS_PREF)
        if iszero(ccall(:jl_generating_output, Cint, ())) && _tune_store_foreign(file)
            @warn "PureBLAS: the tuning values in $(dirname(file)) were measured on other hardware and \
                are ignored; the built-in values apply. `PureBLAS.tune!()` measures this machine (one to \
                two minutes); deleting the files there ends this message."
        end
    end
    return nothing
end

# ── Levels and routines ─────────────────────────────────────────────────────────────────────────────
# `runs` independent processes; a value is kept when at least `quorum` of them report it. `all`: every
# knob the calibrators cover, not only the `_TUNE_STORE` ones.
const _TUNE_LEVELS = (
    quick = (runs = 1, quorum = 1, all = false),
    common = (runs = 3, quorum = 2, all = false),
    full = (runs = 3, quorum = 3, all = true),
)

# The calibrators (bench/calibrate.jl `KNOBS` names) behind each routine. `test/tuner_tests.jl` checks
# that this covers exactly that list.
const _TUNE_ROUTINES = (
    pbtrf = ("pbtrf_cross_kd", "pbtrf_u_native_kd"),
    geqp3 = ("geqp3_blk_area",),
    gemm = ("gemm_mt_work", "sme_inplace_njp"),
    gemv = ("gemv_mr", "gemvt_percol_window", "gemvt_pf"),
    ger = ("ger_panel_np",),
    potrf = ("potrf_upper_direct_max",),
    sytrf = ("sytrf_cmult",),
    trmv = ("trmv_fused_min",),
    gbtrf = ("gbtrf_cmult",),
    dot = ("sme_dot_min",),
    asum = ("sme_asum_min",),
    scal = ("sme_scal_min",),
    axpy = ("sme_axpy_min",),
)

# Expected seconds per process, for the estimate `tune!()` prints before it starts. Rough figures:
# start-up is Julia, the package load and the idle check; the three stored knobs are estimates from
# their ladder sizes; every other knob gets an even share of a :full run (1069 s for three processes
# on Zen4).
const _TUNE_SECS = (start = 20, pbtrf_cross_kd = 15, pbtrf_u_native_kd = 40, geqp3_blk_area = 8, other = 24)

"""
    _tune_plan(level, routines) -> NamedTuple

What `tune!(level; routines)` will run: `(level, runs, quorum, knobs, script, secs)`. Throws an
`ArgumentError` for an unknown level or routine, or when no knob is left to measure.
"""
function _tune_plan(level::Symbol, routines)
    haskey(_TUNE_LEVELS, level) ||
        throw(ArgumentError("tune!: level must be :quick, :common or :full; got $(repr(level))"))
    lv = _TUNE_LEVELS[level]
    stored = collect(String.(keys(_TUNE_STORE)))
    knobs = lv.all ? unique!(vcat(stored, (collect(v) for v in _TUNE_ROUTINES)...)) : stored
    if !isnothing(routines)
        want = String[]
        for r in routines
            haskey(_TUNE_ROUTINES, Symbol(r)) || throw(
                ArgumentError("tune!: no tuning for routine $(repr(r)); choose from $(join(keys(_TUNE_ROUTINES), ", "))")
            )
            append!(want, _TUNE_ROUTINES[Symbol(r)])
        end
        knobs = filter(in(want), knobs)
        isempty(knobs) && throw(
            ArgumentError("tune!(:$level): the routines $(collect(routines)) have no knob at this level; use :full")
        )
    end
    per_run = _TUNE_SECS.start + sum(k -> get(_TUNE_SECS, Symbol(k), _TUNE_SECS.other), knobs)
    script = lv.all ? "calibrate.jl" : "quick_tune.jl"
    return (; level, lv.runs, lv.quorum, knobs, script, secs = lv.runs * per_run)
end

"""
    _tune_vote(results, quorum) -> (agreed, undecided)

`agreed`: for each key, the value that at least `quorum` of the `results` (one Dict per process)
report. `undecided`: the keys some process reported without reaching the quorum.
"""
function _tune_vote(results::AbstractVector, quorum::Int)
    agreed = Dict{String, Any}()
    undecided = String[]
    for k in sort!(collect(union(keys.(results)...)))
        vals = [r[k] for r in results if haskey(r, k)]
        i = findfirst(v -> count(==(v), vals) >= quorum, vals)
        isnothing(i) ? push!(undecided, k) : (agreed[k] = vals[i])
    end
    return agreed, undecided
end

"""
Block until the 1-minute load average falls below the calibration scripts' contention threshold, or
give up after `maxsecs`. A calibration run leaves its own load behind, so consecutive runs must be
spaced or the second one refuses to measure.

The 1-minute average lags by about a minute, so after a run that kept a core busy it needs several
minutes to fall back: on Zen3, with no Julia process left, it still read 2.69. `below` sits just under
the scripts' threshold so that passing here passes there.

The load comes from `Sys.loadavg()` (libuv), which works on every OS Julia runs on without reading an
OS file. Windows has no load average and libuv reports 0 there, so the wait returns at once.
"""
function _wait_idle(; below::Float64 = _tune_maxload() - 0.1, maxsecs::Int = 600)
    t0 = time()
    told = false
    while time() - t0 < maxsecs
        la = try
            first(Sys.loadavg())
        catch
            return nothing        # unavailable: the scripts' own guard still applies
        end
        la < below && return nothing
        told || @info "tune!: waiting up to $(cld(maxsecs, 60)) min for an idle machine (1-min load \
            $(round(la; digits = 2)), needs less than $(round(below; digits = 2)))."
        told = true
        sleep(5)
    end
    @warn "tune!: machine still busy after $(maxsecs)s; the next run may refuse to measure."
    return nothing
end

# The 1-minute load above which the calibration scripts refuse; `MAXLOAD` in bench/tune_harness.jl
# reads the same variable with the same default.
_tune_maxload() = something(tryparse(Float64, get(ENV, "PUREBLAS_TUNE_MAXLOAD", "")), 1.5)

# Why a calibration subprocess failed, from its exit code. The codes are the scripts' refusals.
function _calib_failure(e)
    e isa ProcessFailedException || return sprint(showerror, e)
    p = first(e.procs)
    iszero(p.termsignal) || return "ended by signal $(p.termsignal)"
    code = p.exitcode
    code == 3 && return "refused: machine busy (1-min load average above $(_tune_maxload())). Close other \
        programs, or raise the limit with the environment variable PUREBLAS_TUNE_MAXLOAD"
    code == 4 && return "refused: clock not frequency-locked; use `tune!(:full; unlocked = true)`"
    code == 5 && return "refused: achieved clock above the requested cpufreq cap"
    return "exited with code $code; its output above has the error"
end

# One calibration process for `plan`. Returns its results as a Dict, or a String saying why it has none.
function _tune_run(plan; project, unlocked::Bool, maxwait::Int)
    script = joinpath(pkgdir(@__MODULE__), "bench", plan.script)
    isfile(script) || error("tune!: $script not found; the installed package is incomplete.")
    # The machine must be idle before EVERY run: the scripts refuse above a load limit, and earlier
    # Julia work (a previous run, the caller's own session) is still in the 1-minute average.
    _wait_idle(; maxsecs = maxwait)
    jl = Base.julia_cmd()
    return mktempdir() do dir
        f = joinpath(dir, "result.txt")
        sel = join(plan.knobs, ',')
        args = plan.script == "calibrate.jl" ? ["emit=$f", "only=$sel", (unlocked ? ["unlocked"] : String[])...] :
            ["emit=$f", "knobs=$sel"]
        try
            run(`$jl --startup-file=no --project=$project $script $args`)
        catch e
            return _calib_failure(e)
        end
        isfile(f) || return "exited cleanly but wrote no result file"
        d = _tune_parse(readlines(f))
        return isnothing(d) ? "wrote a result file that is not `key=value` lines" : d
    end
end

# The whole of `tune!`, with its three effects as arguments so that tests can replace them:
# `runner(plan)` performs one calibration process; `store` is the per-host file; `pin!(key => value, …)`
# writes Preferences, and `nothing` means that preferences are not written.
function _tune(
        level::Symbol; routines = nothing, dryrun::Bool = false,
        runner, store::AbstractString = _tune_store_file(), pin! = nothing,
        fingerprint::AbstractString = _tuning_fingerprint()
    )
    plan = _tune_plan(level, routines)
    @info "PureBLAS.tune!(:$level): $(plan.runs) process(es), one after the other, measuring \
        $(join(plan.knobs, ", ")). Expect about $(max(1, round(Int, plan.secs / 60))) min, plus any \
        wait for the machine to be idle."
    results = Dict{String, Int}[]
    for k in 1:plan.runs
        r = runner(plan)
        if r isa AbstractString
            # A value kept on fewer processes than the level asks for would not be what the level
            # promises, so one failed run ends the tuning with nothing written.
            @warn "tune!: calibration run $k of $(plan.runs) gave no result ($r). Nothing is written; \
                the values in use stay as they are."
            return nothing
        end
        push!(results, r)
    end
    isstored(key) = !isnothing(_tune_store_slots(key))
    agreed, undecided = _tune_vote(results, plan.quorum)
    # A stored knob without the votes keeps its earlier value. Without one it takes the middle of the
    # reported values: they are neighbors around a tie, and closer than a built-in value from other
    # hardware.
    earlier = _tune_store_read(store, fingerprint)
    filter!(undecided) do k
        isstored(k) && !haskey(earlier, k) || return true
        vals = sort!([r[k] for r in results if haskey(r, k)])
        agreed[k] = vals[cld(length(vals), 2)]
        return false
    end
    isempty(undecided) || @info "tune!: no value reached $(plan.quorum) of $(plan.runs) processes for \
        $(join(undecided, ", ")); the value in use stays."
    # Printed before anything is written, so that a failed write does not lose the measurement.
    @info "PureBLAS.tune!(:$level): measured$(dryrun ? "; dry run, nothing written" : "")." agreed
    dryrun && return agreed
    pins = filter(!isstored ∘ first, agreed)
    if isnothing(pin!)
        isempty(pins) || @info "tune!: values for knobs that are set by Preferences, not written here:" pins
    else
        new = sort!(Pair{String, Any}[k => v for (k, v) in pins]; by = first)
        # The fingerprint the Preference pins are valid for. Refreshed after a complete :full run
        # even when no knob moved: the machine was measured and its defaults won.
        level === :full && isnothing(routines) && push!(new, "tuned_for" => fingerprint)
        # One call, so that the pins and their fingerprint reach the file together.
        isempty(new) || pin!(new...)
        isempty(pins) || @info "tune!: wrote $(length(pins)) Preference(s); restart Julia to use them." pins
    end
    # Stored knobs go to the per-host store and take effect in this process at once.
    measured = Dict(k => Int(v) for (k, v) in agreed if isstored(k))
    if !isempty(measured)
        d = merge(earlier, measured)
        _tune_store_write(store, fingerprint, d)
        store == _tune_store_file() && _tune_store_apply!(d)
    end
    return agreed
end

# Fail before measuring, not after, when the results could not be written.
function _tune_check_writable(dir::AbstractString, what::AbstractString)
    try
        path, io = mktemp(dir)
        close(io)
        rm(path)
    catch e
        e isa Union{SystemError, Base.IOError} || rethrow()
        error(
            "tune!: cannot write $what in $dir ($(sprint(showerror, e))). " *
                "`dryrun = true` measures and prints the values without writing them."
        )
    end
    return nothing
end

# The calibrators skip a pinned knob, so a :full run cannot replace pins that were measured on other
# hardware or under another Julia version. Refuse, rather than write new pins next to stale ones.
function _tune_check_stale(status)
    (isnothing(status.stored) || status.stored == status.current || isempty(status.pins)) && return nothing
    ks = sort!(collect(keys(status.pins)))
    return error(
        "tune!: the Preferences $(join(ks, ", ")) were measured for another machine or Julia version " *
            "($(status.stored); this is $(status.current)). Remove them and call tune!() again:\n" *
            "    using Preferences\n" *
            "    delete_preferences!(PureBLAS, $(join(repr.(["tuned_for"; ks]), ", ")); force = true)"
    )
end

# Writing the store through Scratch records which project uses the space; attributed to this copy
# of PureBLAS, `Pkg.gc` keeps it for as long as this version is installed.
function _tune_store_claim!()
    prev = Base.active_project()
    Base.set_active_project(joinpath(pkgdir(@__MODULE__), "Project.toml"))
    try
        get_scratch!(_MT_KEEPAWAKE_UUID, "tune", nothing)
    finally
        Base.set_active_project(prev)
    end
    return nothing
end

"""
    tune!(level = :quick; routines = nothing, dryrun = false, unlocked = false)

Measure, on this machine, the tuning values that no formula over the detected hardware predicts.
Prints the expected time before it starts.

| `level`   | measures                                    | processes | a value is kept when        | time                  |
|:----------|:--------------------------------------------|:----------|:----------------------------|:----------------------|
| `:quick`  | the switches of `pbtrf!` and `geqp3!`       | 1         | it was measured             | 1 to 2 min            |
| `:common` | the same knobs                              | 3         | 2 of the 3 processes agree  | 3 to 6 min            |
| `:full`   | every knob that has a calibrator            | 3         | all 3 processes agree       | 10 to 20 min          |

The switches are the two `pbtrf!` kernel switches, one value per element type, and `geqp3!`'s
blocked-entry area. Installing PureBLAS runs the `:quick` level once (`deps/build.jl`), so calling
`tune!()` by hand is for a machine where that was skipped or refused, or for a more careful level.

`routines` restricts the run to what those routines need, so a machine can be tuned one routine at a
time: `tune!(:common; routines = [:pbtrf])`. The names are $(join(("`:$k`" for k in keys(_TUNE_ROUTINES)), ", ")).

The processes run one after the other. Each one needs an idle machine and waits up to ten minutes for
it; one that finds the 1-minute load average above 1.5 measures nothing, and then nothing is written.
The environment variable `PUREBLAS_TUNE_MAXLOAD` raises that limit, for a machine whose background
services keep it above. A value on which the processes do not agree stays as it was; a `pbtrf!` or
`geqp3!` value that was never measured takes the middle of what they reported. Operands are seeded and
start on a page boundary, so two runs time the same bytes; `:quick` can still differ between runs where
two kernels tie, which is what the votes of `:common` and `:full` remove.

# Where the values go

The `pbtrf!` and `geqp3!` values go to a per-host store in PureBLAS's scratch space and take effect
at once. A value there is used only while the machine fingerprint (CPU, caches, Julia and LLVM
version) still matches. A Preference for the same key outranks it; without either, the built-in value
applies. `tuning_status().store` lists the measured values and is empty on a machine without any.

The other knobs of `:full` are written as Preferences of the active project, and need a restart. A
knob that a Preference pins is not measured. To undo a tuning, delete `tuning_status().store_file` and
the Preferences in `tuning_status().pins`.

# Requirements

Chairmarks must be loadable from the active or the default environment. `:full` wants a
frequency-locked clock and, where the OS reports the clock (Linux), refuses without one;
`unlocked = true` asks for clearer wins and more rounds instead. `:quick` and `:common` choose between
those two modes themselves.

`dryrun = true` measures and reports without writing anything. Returns the agreed values, or `nothing`
when a process produced no result.

# Examples

```julia
PureBLAS.tune!()                               # :quick, every stored knob
PureBLAS.tune!(:common; routines = [:pbtrf])   # only the pbtrf switches, voted over 3 processes
PureBLAS.tune!(:full; unlocked = true)         # everything, on a machine without a locked clock
PureBLAS.tuning_status()                       # what is in effect
```
"""
function tune!(level::Symbol = :quick; routines = nothing, dryrun::Bool = false, unlocked::Bool = false)
    return _tune_host(level; routines, dryrun, unlocked, pin! = (ps...) -> set_preferences!(@__MODULE__, ps...; force = true))
end

# `tune!` as deps/build.jl runs it: the active project is a temporary sandbox, so no Preference is
# written, and no root is assumed, so the clock is taken as it is. Each run waits at most three
# minutes for an idle machine: after the install's own precompilation the 1-minute load average needs
# about two minutes to fall from 16 to the threshold.
_tune_build(level::Symbol) =
    _tune_host(level; routines = nothing, dryrun = false, unlocked = true, pin! = nothing, maxwait = 180)

function _tune_host(level::Symbol; routines, dryrun::Bool, unlocked::Bool, pin!, maxwait::Int = 600)
    project = Base.active_project()
    isnothing(project) && error("tune!: no active project; activate an environment that contains PureBLAS.")
    runner = plan -> _tune_run(plan; project, unlocked, maxwait)
    plan = _tune_plan(level, routines)          # reject a bad request before starting a process
    isnothing(Base.find_package("Chairmarks")) && error(
        "tune!: the calibration scripts time with Chairmarks, which is not in the load path. " *
            "Add it to the active or the default environment (`pkg> add Chairmarks`) and call tune!() again."
    )
    if !dryrun
        _tune_store_claim!()
        _tune_check_writable(dirname(_tune_store_file()), "the measured values")
        if !isnothing(pin!) && !all(in(String.(keys(_TUNE_STORE))), plan.knobs)
            _tune_check_stale(tuning_status())
            _tune_check_writable(dirname(project), "Preferences")
        end
    end
    # Compile before the first idle wait, so that the compilation's load is not what a run then
    # finds the machine busy with.
    run(`$(Base.julia_cmd()) --startup-file=no --project=$project -e "using PureBLAS, Chairmarks"`)
    return _tune(level; routines, dryrun, runner, pin!)
end
