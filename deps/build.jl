# Pkg runs this after installing, updating or building PureBLAS. It does two things.
#
# 1. THE KEEP-AWAKE PROBE measures how long a core stays idle before it enters the idle state that
# slows the next threaded call (see the record above `_MT_KEEPAWAKE_HOST` in src/blas3/gemm.jl), and
# stores that onset in PureBLAS's scratch space, where `set_num_threads` reads it when it creates the
# worker pool. The measurement runs in a child process, because this one is single-threaded, and takes
# a few seconds.
#
# When the probe's gaps show neither an onset nor a clear absence of one, the store is removed, so the
# host keeps PureBLAS's default window; on an error or a timeout nothing is written and an earlier
# store stays.
#
# 2. THE TUNING measures the pbtrf kernel switches and geqp3's blocked-entry area by running
# `PureBLAS.tune!` in a child process, which stores them in PureBLAS's scratch space. A machine that is
# busy, or a run that fails or times out, stores nothing: the values of an earlier build stay in use,
# and without any PureBLAS uses its built-in values.
#
# PUREBLAS_BUILD_TUNE chooses the tuning level: `quick` (the default, one to two minutes), `common`,
# `full`, or `skip`, which also skips the probe. See `PureBLAS.tune!` for the levels. Where it is not
# set and the variable CI is `true`, as on the common CI services, the default is `skip`: the machine is
# shared and discarded after the job.
# Neither step fails the build; a value of PUREBLAS_BUILD_TUNE outside that list does.

const ON_CI = !haskey(ENV, "PUREBLAS_BUILD_TUNE") && lowercase(get(ENV, "CI", "")) == "true"
const TUNE_MODE = get(ENV, "PUREBLAS_BUILD_TUNE", ON_CI ? "skip" : "quick")
TUNE_MODE in ("quick", "common", "full", "skip") ||
    error("PUREBLAS_BUILD_TUNE must be quick, common, full or skip; got $(repr(TUNE_MODE))")
if TUNE_MODE == "skip"
    println(ON_CI ? "CI=true" : "PUREBLAS_BUILD_TUNE=skip", ": keep-awake probe and tuning skipped")
    exit()
end

using Scratch: get_scratch!, scratch_path

include(joinpath(@__DIR__, "..", "src", "blas3", "keepawake.jl"))

# A limit on a one-off setup cost, not a tuning value: the probe takes seconds, plus the first
# precompile of its few dependencies.
const PROBE_TIMEOUT_S = 300

# How long the probe's idle Julia threads spin before they sleep, set explicitly so that the probe's
# reference gap (twice this, see deps/keepawake_probe.jl) does not depend on the default of whichever
# Julia runs it. PDM: Literal — the default's own position: on Zen3 the probe's job steps from the
# spinning to the sleeping level between gaps of 80 and 110 us.
const PROBE_SLEEP_NS = 100_000

function measure_keepawake_onset()
    # Half the logical CPUs, at least two: the job then has workers on cores other than the
    # driver's even where the OS places a worker on the driver's SMT sibling, which never idles.
    nt = max(2, Sys.EFFECTIVE_CPU_THREADS ÷ 2)
    probe = joinpath(@__DIR__, "keepawake_probe.jl")
    # Pkg starts this process with -O0, and `julia_cmd` carries that over; the probe times a kernel.
    cmd = addenv(
        `$(Base.julia_cmd()) -O2 --startup-file=no --threads=$nt,0 $probe`,
        "JULIA_THREAD_SLEEP_THRESHOLD" => string(PROBE_SLEEP_NS)
    )
    p = open(pipeline(cmd; stderr))
    if timedwait(() -> process_exited(p), PROBE_TIMEOUT_S) !== :ok
        kill(p)
        println("keep-awake probe: no result within $PROBE_TIMEOUT_S s; nothing stored")
        return nothing
    end
    out = read(p, String)
    if !success(p)
        println("keep-awake probe: exited with code $(p.exitcode); nothing stored")
        return nothing
    end
    # The last line is an onset in ns, `_MT_KEEPAWAKE_NONE` or `_MT_KEEPAWAKE_UNCLEAR`.
    lines = split(out, '\n'; keepempty = false)
    onset = isempty(lines) ? "" : String(strip(last(lines)))
    if onset ∉ (_MT_KEEPAWAKE_NONE, _MT_KEEPAWAKE_UNCLEAR) && isnothing(tryparse(Int, onset))
        println("keep-awake probe: no onset in its output; nothing stored")
        return nothing
    end
    return onset
end

function store_keepawake_onset(onset::String)
    # Attribute the space to this copy of PureBLAS, so `Pkg.gc` keeps it while this version is
    # installed: the active project of a build is a temporary sandbox that is deleted afterwards.
    prev = Base.active_project()
    Base.set_active_project(joinpath(dirname(@__DIR__), "Project.toml"))
    dir = try
        get_scratch!(_MT_KEEPAWAKE_UUID, "mt_keepawake", nothing)
    finally
        Base.set_active_project(prev)
    end
    file = _mt_keepawake_file()
    dirname(file) == dir || error("scratch path mismatch: $dir vs $(dirname(file))")
    if onset == _MT_KEEPAWAKE_UNCLEAR
        rm(file; force = true)
        println("keep-awake probe: no clear onset and no clear absence of one; store removed, default window kept")
        return nothing
    end
    tmp = tempname(dir)
    write(tmp, _mt_host_fingerprint(), "\n", onset, "\n")
    mv(tmp, file; force = true)
    w = _mt_keepawake_read(file, _mt_host_fingerprint())
    println("keep-awake onset $onset, window $w ns, stored in $file")
    return nothing
end

# A limit on a one-off set-up cost per level, not a tuning value. Each covers the first precompilation
# of PureBLAS, the waits for an idle machine and the measurement.
const TUNE_TIMEOUT_S = (quick = 1800, common = 3600, full = 7200)

function tune(level::Symbol)
    # `-O2` as for the probe; it is also the level PureBLAS is precompiled at for ordinary sessions,
    # so this compiles the package once for both.
    cmd = `$(Base.julia_cmd()) -O2 --startup-file=no --project=$(Base.active_project()) -e "using PureBLAS; PureBLAS._tune_build(Symbol(ARGS[1]))" $level`
    p = run(pipeline(cmd; stdout, stderr); wait = false)
    if timedwait(() -> process_exited(p), TUNE_TIMEOUT_S[level]) !== :ok
        kill(p)
        println("tuning: no result within $(TUNE_TIMEOUT_S[level]) s; nothing stored, the values in use stay")
    elseif !success(p)
        println("tuning: exited with code $(p.exitcode); nothing stored, the values in use stay")
    end
    return nothing
end

try
    onset = measure_keepawake_onset()
    isnothing(onset) || store_keepawake_onset(onset)
catch e
    println("keep-awake probe failed; nothing stored.")
    showerror(stdout, e, catch_backtrace())
    println()
end
try
    tune(Symbol(TUNE_MODE))
catch e
    println("tuning failed; nothing stored, the values in use stay.")
    showerror(stdout, e, catch_backtrace())
    println()
end
