# Per-machine tuning: status, fingerprint, and the `tune!()` entry point.
#
# WHY THIS FILE CONTAINS NO BENCHMARK. The Measure tier (a `Base.OncePerProcess` duel per knob, resolved
# on first call) was removed from src/ entirely on 2026-08-19 — 47 objects, plus every `_measure_*` body.
# It had to go because a resolver that runs in EVERY process cannot afford enough samples: measured, one
# knob picked a 17%-SLOWER kernel arm in 7 of 9 processes, and another shipped a 27% regression in 1 of 6.
# Putting the sweep back here would undo that and three other things besides: `juliac --trim` would have
# benchmark code to compile out again, the all-paths AllocCheck proofs would go red (a one-time init
# allocates), and the pins that exist purely to gate those branches would come back.
#
# So `tune!()` SPAWNS `bench/calibrate.jl` in a fresh subprocess. That keeps src/ measurement-free, and it
# buys the property the in-process duels could never have: the winner is confirmed across INDEPENDENT
# PROCESSES. Per-process draws (page placement, allocator state) are exactly what made the old tier
# unreliable — the same knob genuinely resolved differently run to run — so replication across processes,
# not more reps inside one, is the thing that fixes it.

using Preferences: @load_preference, load_preference, set_preferences!

"""Identity of the machine + library state that a tuning run is valid for."""
function _tuning_fingerprint()
    return string(
        _CPU_VENDOR, "/", _CPU_FAMILY, "/simd", _SIMD_BYTES,
        "/l1:", _L1_BYTES, "/l2:", _L2_BYTES, "/l3:", _L3_BYTES, "/nvreg", _NVREG,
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

`true` when this machine has been tuned by [`tune!`](@ref) and the stored tuning still matches the
detected hardware. Cheap: compares a stored fingerprint string against the detected one.
"""
is_tuned() = (f = load_preference(@__MODULE__, "tuned_for"); !isnothing(f) && f == _tuning_fingerprint())

"""
    tuning_status() -> NamedTuple

`(tuned, stored, current, pins)` — whether this machine is tuned, the fingerprint the pins were written
for, the fingerprint detected now, and the tuned preference keys currently set.
"""
function tuning_status()
    cur = _tuning_fingerprint()
    pins = Dict{String, Any}()
    for k in _TUNABLE_KEYS
        v = load_preference(@__MODULE__, k)
        isnothing(v) || (pins[k] = v)
    end
    return (tuned = is_tuned(), stored = load_preference(@__MODULE__, "tuned_for"), current = cur, pins = pins)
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
# `pbtrf_cross_kd`, `pbtrf_u_native_kd`, `pbtrf_nb`, `pbtrf_nb_small` and `brd_nb` are declared tunable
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

"""
Block until the 1-minute load average falls below calibrate.jl's contention threshold, or give up.
A calibration run leaves its own load behind, so consecutive runs must be spaced or the second one
refuses to measure. Bounded so a genuinely busy machine still makes progress rather than hanging.

⚠ THE BOUNDS ARE SET BY HOW loadavg DECAYS, NOT BY TASTE. The 1-minute average is a LAGGING
indicator with roughly a 1-minute time constant, so after a multi-minute run that pinned a core it
needs several minutes to fall back under calibrate.jl's 1.5 threshold. Measured on Zen3 2026-08-21:
zero julia processes running and the 1-min average still read 2.69 (5-min 1.71, 15-min 0.70). A 180 s
cap therefore expired while the box was still "busy" by the very guard this exists to satisfy, and the
next run refused. `below` sits just under calibrate.jl's threshold so satisfying this satisfies that.

The load comes from `Sys.loadavg()` (libuv), which works on every OS Julia runs on without reading an
OS file. Windows has no load average and libuv reports 0 there, so the wait returns at once and
calibrate.jl's own guard is the only one — the same outcome as anywhere the value is unavailable.
"""
function _wait_idle(; below::Float64 = 1.4, maxsecs::Int = 600)
    t0 = time()
    while time() - t0 < maxsecs
        la = try
            first(Sys.loadavg())
        catch
            return nothing        # unavailable: calibrate.jl's own guard still applies
        end
        la < below && return nothing
        sleep(5)
    end
    @warn "tune!: machine still busy after $(maxsecs)s; the next run may refuse to measure."
    return nothing
end

# Why a calibration subprocess failed, from its exit code. The codes are `bench/calibrate.jl`'s refusals.
function _calib_failure(e)
    e isa ProcessFailedException || return sprint(showerror, e)
    code = first(e.procs).exitcode
    code == 3 && return "refused: machine busy (1-min load average above 1.5)"
    code == 4 && return "refused: clock not frequency-locked; use `tune!(unlocked = true)`"
    code == 5 && return "refused: achieved clock above the requested cpufreq cap"
    return "exited with code $code; its output above has the error"
end

"""
    tune!(; dryrun = false, repeats = 3, project = Base.active_project(), unlocked = false)

Measure this machine's optimal values for the tuning knobs that are NOT derivable from detected
hardware, and write them as Preferences pins. Reload PureBLAS afterwards for them to take effect.

Runs `bench/calibrate.jl` in `repeats` fresh subprocesses and pins only values that AGREE across all of
them; a knob whose winner differs between processes, or whose candidates are within measurement noise,
is left at its in-code default and reported. That is deliberate — an unwritten pin means "the default is
adequate here", keeps `LocalPreferences.toml` minimal, and lets a future code change re-adjudicate.

Takes about 18 minutes with the default 3 repeats (measured on Zen4, frequency-locked: 1069 s end to
end, the precompile and the idle waits included). A busy machine adds to the idle waits.

## Frequency

Best results come from a frequency-locked machine (`sudo bench/fleet_freqlock.sh lock`), because a
pinned clock removes a whole class of measurement error at the source.

**If you do not have root — the normal case — use `unlocked = true`.** It does not skip the safety
checks; it changes the unit of measurement. The A/B then reduces in CYCLES rather than wall time, and
cycles are invariant to boost: a faster clock shortens both arms' elapsed time and leaves the cycle
counts where they were, so the RATIO the decision rests on is unaffected. To compensate for the missing
lock it also tightens the machine-state drift tolerance (8% → 3%), raises the margin a candidate must
beat the incumbent by (2% → 5%), and takes more rounds (8 → 12). Pins written this way are stamped
`measured_unlocked = true` so their provenance is never ambiguous.

Either way, run it on an **idle** machine — contention is a separate problem from clock speed, and
calibration refuses outright on a busy box rather than pinning a knob decided against someone else's
workload. Close other applications first.

`dryrun = true` measures and prints without writing anything — worth doing first.
"""
function tune!(;
        dryrun::Bool = false, repeats::Int = 3, project = Base.active_project(),
        unlocked::Bool = false
    )
    # `project` steers the CALIBRATION SUBPROCESSES, but `set_preferences!` below writes to the
    # CALLER's active project — it has no project argument. If those differ, the knobs are measured
    # under one preference set and pinned into another, which is the exact per-project confusion the
    # write-site comment warns about (the same key reads 108 under `--project=.` and 4 under
    # `--project=bench` in this repo). Observed 2026-09-10: `tune!(project="bench")` from a
    # `--project=.` session measured against bench's pins and wrote `gemv_mr = 4` into the main env,
    # where the gate never reads it. Refuse instead of splitting them.
    if normpath(project) != normpath(Base.active_project())
        error(
            "tune!: `project` ($(project)) is not the active project ($(Base.active_project())). " *
                "Pins are written to the ACTIVE project, so a mismatch would measure one preference " *
                "set and pin another. Relaunch julia with `--project=$(project)` and call tune!() there."
        )
    end
    root = normpath(joinpath(@__DIR__, ".."))
    script = joinpath(root, "bench", "calibrate.jl")
    isfile(script) || error(
        "tune!: $script not found — tuning needs the full repository, not just an " *
            "installed package. Clone PureBLAS.jl and run tune!() from there."
    )
    jl = Base.julia_cmd()
    # `unlocked` must be reachable from HERE, not only from the script. `tune!()` is the documented
    # entry point — the one `_GER_NP`'s comment tells users to run — so a flag that exists only on
    # calibrate.jl leaves the refusal in place for everyone who follows the documentation. The kwarg
    # is forwarded to every subprocess; see the UNLOCKED MODE note in bench/calibrate.jl for what it
    # trades (decides in CYCLES, which boost cannot bias, and tightens drift/margin/rounds to
    # compensate for the missing lock).
    extra = unlocked ? ["unlocked"] : String[]
    if dryrun
        run(`$jl --startup-file=no --project=$(project) $script dryrun $extra`)
        return nothing
    end

    # INDEPENDENT PROCESSES, then agreement. A per-process draw (page placement, allocator state) can
    # change which arm wins — that is not a hypothesis, it is what made the retired OncePerProcess tier
    # ship wrong kernels (one knob picked a 17%-SLOWER arm in 7 of 9 processes). Repeating inside one
    # process cannot detect it; only separate processes can. A knob that does not agree across all of
    # them is left at its in-code default and reported.
    @info "PureBLAS.tune!: $(repeats) independent calibration runs (minutes each)." project
    # PRECOMPILE BEFORE THE FIRST IDLE WAIT. A run that has to compile the environment does so after
    # `_wait_idle` has returned, and the compile's own load then trips calibrate.jl's busy refusal:
    # measured on Zen5 right after a source update, 1-min load 6.24 with nothing else running.
    run(`$jl --startup-file=no --project=$(project) -e "import Pkg; Pkg.precompile()"`)
    results = Dict{String, Any}[]
    dropped = String[]
    mktempdir() do dir
        for k in 1:repeats
            f = joinpath(dir, "run$k.toml")
            # LET THE BOX SETTLE FIRST, before EVERY run. calibrate.jl refuses to measure on a busy
            # machine (1-min loadavg > 1.5), and any earlier julia work leaves its load in that
            # average: a previous run, a `tune!(dryrun = true)` just before this call, or the caller's
            # own session. A run that refuses produces no file, and "unanimous agreement" then rests on
            # fewer processes than asked for, which is the failure the multi-process design exists to
            # prevent.
            _wait_idle()
            try
                run(`$jl --startup-file=no --project=$(project) $script emit=$f $extra`)
            catch e
                why = _calib_failure(e)
                push!(dropped, "run $k: $why")
                @warn "tune!: calibration run $k failed ($why); skipping it."
                continue
            end
            # Plain `key=value` lines, parsed here — deliberately NOT TOML, because TOML is not a
            # PureBLAS dependency and adding one to read three integers would be the wrong trade.
            isfile(f) || (push!(dropped, "run $k: exited cleanly but wrote no result file"); continue)
            d = Dict{String, Any}()
            for ln in eachline(f)
                kv = split(strip(ln), '='; limit = 2)
                length(kv) == 2 && (d[strip(kv[1])] = something(tryparse(Int, strip(kv[2])), strip(kv[2])))
            end
            push!(results, d)
        end
    end
    # EVERY run must have produced a result. "Agreement across N independent processes" is the whole
    # safeguard — a per-process draw is exactly what the retired OncePerProcess tier got wrong — and
    # agreement among the SURVIVORS is not that. With runs silently dropped, one process could satisfy
    # "unanimous" on its own, which is a single sample wearing the costume of a quorum.
    if length(results) < repeats
        @warn "tune!: only $(length(results)) of $(repeats) calibration runs produced a result — a " *
            "dropped run makes 'unanimous' meaningless, so NOTHING is pinned.\n  " *
            join(dropped, "\n  ") got = length(results) want = repeats
        return nothing
    end
    isempty(results) && (@warn "tune!: no calibration run produced a result; defaults retained"; return nothing)

    agreed = Dict{String, Any}()
    keys_ = union(keys.(results)...)
    for k in keys_
        vals = [get(r, k, nothing) for r in results]
        if all(==(first(vals)), vals) && !isnothing(first(vals)) && length(vals) == length(results)
            agreed[k] = first(vals)
        else
            @info "tune!: `$k` did not agree across runs $(vals) — leaving the default in place."
        end
    end

    if isempty(agreed)
        # STILL REFRESH THE FINGERPRINT. "Nothing to pin" is a RESULT — this machine was measured and
        # its defaults won — so the box has been tuned even though no key changed. Returning without
        # writing `tuned_for` deadlocks it: any pin already present (from an earlier tune, or a user's)
        # plus a stale fingerprint makes `bench/plots.jl`'s `save_cache` refuse EVERY write, and
        # re-running tune!() can never clear it because it pins nothing again.
        #
        # That deadlock happened on Zen4 2026-09-12: five pins from an earlier tune, the
        # fingerprint extended with the toolchain (jl/LLVM), tune!() re-run, every knob tied, so
        # `tuned_for` kept its pre-toolchain value. A CL1 sweep then printed "merged 56 cells" and
        # `save_cache` silently refused with "CACHE NOT WRITTEN — tuned_for is STALE". The measurement
        # was real, the numbers were reported, and nothing reached disk.
        set_preferences!(@__MODULE__, "tuned_for" => _tuning_fingerprint(); force = true)
        @info "tune!: nothing to pin (every knob tied or disagreed). The in-code defaults are adequate \
            here; `tuned_for` refreshed so this machine still reads as tuned."
        return nothing
    end
    # Writing the pins is the ONE action that must land in the caller's project, because preferences are
    # per project — the same key has read 108 under `--project=.` and 4 under `--project=bench` in this
    # repo, which cost two full gate runs before it was understood.
    # Written through Preferences, not by hand-editing the TOML: it resolves the right file for the
    # ACTIVE project, and preferences are PER PROJECT — the same key has read 108 under `--project=.`
    # and 4 under `--project=bench` in this repo, which cost two full gate runs before it was understood.
    for (k, v) in agreed
        set_preferences!(@__MODULE__, k => v; force = true)
    end
    set_preferences!(@__MODULE__, "tuned_for" => _tuning_fingerprint(); force = true)
    @info "PureBLAS.tune!: pinned $(length(agreed)) knob(s)" agreed
    @info "Restart Julia to pick them up. They are read at RUNTIME, so this costs no recompile."
    return agreed
end
