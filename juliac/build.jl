#!/usr/bin/env julia
# Build libpureblas.<dlext> via juliac --trim (experimental). The resulting shared
# library exports the BLAS-1 ILP64 symbols (daxpy_64_, …) that libblastrampoline forwards to —
# see PureBLAS.activate(). Run: `julia juliac/build.jl`.

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUTDIR = joinpath(@__DIR__, "build")
mkpath(OUTDIR)

# ── juliac driver: the JuliaC.jl package ───────────────────────────────────────────────────────────
# The driver is the registered package JuliaC.jl (JuliaLang/JuliaC.jl), resolved in `juliac/toolenv`
# from `[compat] JuliaC = "0.3"`. That environment keeps no tracked Manifest, so the exact version
# floats with the registry: the driver stays free to track upstream trim fixes, and anything a build
# needs held steady is stated by the build rather than inherited. The AOT codegen target is one such
# parameter — JuliaC picks its own when nothing sets JULIA_CPU_TARGET — which is why the Apple branch
# below names a target, and why `.github/workflows/CI.yml` names one for the trim gate.
# Julia ships no driver of its own: `share/julia/test/trimming/juliac-{buildscript,trim-base,
# trim-stdlib}.jl` are test fixtures, not an entry point. The driver runs in its own environment, so
# the package being built is named explicitly with `--project=$ROOT`.
const TOOLENV = joinpath(@__DIR__, "toolenv")

const DLEXT = Sys.iswindows() ? "dll" : (Sys.isapple() ? "dylib" : "so")
const OUT = joinpath(OUTDIR, "libpureblas." * DLEXT)
const ENTRY = joinpath(@__DIR__, "entry.jl")

# THE .so IS A SHIPPED ARTIFACT, SO IT IS BUILT WITH StrictMode CHECKS OFF (`checks_enabled = false`,
# set below for the duration of the build). Every guarantee macro then expands to the bare call: the
# load-time dogfood in `src/verify.jl` runs its kernels without inspecting them, and `--trim=safe`
# sees no checker code (upstream measured ONE reachable `@strict` call site producing 248 verifier
# errors with checks on, and a clean build with them off). The guarantees are proven by the test
# suite, which sets `checks_enabled = true` in `test/Project.toml`.
const JCFLAGS = `--output-lib $OUT --experimental --trim=safe --compile-ccallable --verbose`
@info "juliac: JuliaC.jl from $TOOLENV"
run(`$(Base.julia_cmd()) --startup-file=no --project=$TOOLENV -e "using Pkg; Pkg.instantiate()"`)
# GIVE THE AOT TARGET `+sme` ON APPLE SILICON, or the SME kernels cannot be in the artifact at all.
# AOT codegen overrides a function's own `target-features` with the process `-C` target (the JIT does
# not), so without this the kernel's `+sme` is stripped, `rdsvl` has no pattern, and the build aborts
# — which is why the trampolines carry an inference barrier in a normal session. That barrier is in
# turn what `--trim=safe` rejects, since `verifytrim.jl` resolves a `:cfunction` from the INFERRED
# TYPE of its target. Naming the feature here lets `_SME_STATIC` take the constant form instead, and
# the two requirements stop being in conflict. JuliaC reads this when no `--cpu-target` is given, and
# passes only the FIRST comma group to its precompile step, so that step still sees the barrier form.
#
# Verified on an M6: the built dylib carries the `_jlcapi_` adapters, 20 `fmopa` and 36
# `smstart`/`smstop` pairs. Off Apple silicon this is not set and nothing changes.
if Sys.isapple() && Sys.ARCH === :aarch64 && !haskey(ENV, "JULIA_CPU_TARGET")
    ENV["JULIA_CPU_TARGET"] = "apple-m1,+sme,+sme2,+sme-f64f64"
    @info "PureBLAS: AOT target carries +sme so the coprocessor kernels reach the artifact" target =
        ENV["JULIA_CPU_TARGET"]
end
# THE LIBRARY CHECKS THE PROCESSOR WHEN IT IS LOADED. `driver.jl` runs JuliaC and links `cpucheck.c`
# into the library with one `-DPB_REQ_<FEATURE>` for each instruction-set feature of the AOT target;
# see the header of `cpucheck.c` for what happens on a processor that lacks one. JuliaC writes the
# object file beside the C source, so the source is copied into the build directory first.
const CPUCHECK = joinpath(OUTDIR, "cpucheck.c")
cp(joinpath(@__DIR__, "cpucheck.c"), CPUCHECK; force = true)
cmd = `$(Base.julia_cmd()) --startup-file=no --project=$TOOLENV
       $(joinpath(@__DIR__, "driver.jl")) $CPUCHECK --project=$ROOT $JCFLAGS $ENTRY`

# Pin `ger_panel_np` for the trim build ONLY. ger!'s OncePerProcess auto-calibration branch (a runtime
# benchmark) is not trim-safe; setting the preference makes the `@static if` compile that branch out. The
# shipped Project.toml deliberately omits this pref so Mode-2 (in-Julia) users auto-calibrate per µarch — so
# we set it here via Preferences (writing ROOT's gitignored LocalPreferences.toml), scoped to the build, then
# restore the prior state. Value is arbitrary among 1/2/4/8; the .so uses a fixed stream count regardless.
Base.set_active_project(joinpath(ROOT, "Project.toml"))   # so set_preferences! targets ROOT's LocalPreferences
using Preferences
# Removed again after the build when this run created it, so no LocalPreferences.toml is left behind.
const LOCALPREFS = joinpath(ROOT, "LocalPreferences.toml")
const _had_localprefs = isfile(LOCALPREFS)
const PUREBLAS_UUID = Base.UUID("cc9e14db-574f-4602-bf53-1167cc4b26d2")
const _prev_ger = load_preference(PUREBLAS_UUID, "ger_panel_np")
# Pin `brd_nb` too: gebrd's OncePerProcess panel-width auto-tune is a runtime benchmark (not trim-safe);
# the pref compiles the `@static if` measure branch out. The .so can't auto-tune per host, so it takes the
# measured Zen4 optimum; Mode-2 (in-Julia) users still measure per box because Project.toml omits it.
const _prev_brd = load_preference(PUREBLAS_UUID, "brd_nb")
const _prev_pbt = load_preference(PUREBLAS_UUID, "pbtrf_cross_kd")
# Pin `pbtrf_nb` for the same reason: the band factor's panel width is a Measure-tier OncePerProcess
# auto-tune, and a runtime benchmark is not trim-safe. 40 is the Zen4 F64 optimum (= 5·W, the derived
# bracket centre); Mode-2 users still measure per box because Project.toml omits the pref.
const _prev_pbnb = load_preference(PUREBLAS_UUID, "pbtrf_nb")
# And `pbtrf_u_native_kd`: uplo='U' has two blocked kernels (re-pack-onto-L vs native upper) whose
# winner inverts with the bandwidth, and the switch point is a Measure-tier OncePerProcess race —
# again not trim-safe. 256 is the Zen4 F64 measurement (repack 1.10 at kd=192, 0.845 at 256; native
# 1.055 there); Mode-2 users still measure per box because Project.toml omits the pref.
const _prev_pbu = load_preference(PUREBLAS_UUID, "pbtrf_u_native_kd")
# And `pbtrf_nb_small`: the band panel width has two measured regimes (wide-band `pbtrf_nb`, and this
# one for kd below it, where clamping to kd would collapse the in-band panel). Both are runtime
# benchmarks. 8 is the Zen4 F64 optimum (= W).
const _prev_pbns = load_preference(PUREBLAS_UUID, "pbtrf_nb_small")
# And `gbtrf_cross`: the blocked-vs-unblocked band crossover is a Measure-tier OncePerProcess race and
# a runtime benchmark is not trim-safe. 16 is the Zen4 value; Zen3 measures higher (blocking loses at
# kl=16 there), so a trim build for AVX2 should re-pin this.
const _prev_gbcr = load_preference(PUREBLAS_UUID, "gbtrf_cross")
# And `gbtrf_nb`: the banded-LU panel width is a Measure-tier OncePerProcess race, and a runtime
# benchmark is not trim-safe. 16 is the Zen4/Zen3 F64 optimum (both boxes agree in absolute terms).
const _prev_gbnb = load_preference(PUREBLAS_UUID, "gbtrf_nb")
# And `gemvt_perscan`: gemv-T routes its columns per-column instead of NC-blocked inside a derived
# cache window, but ONLY on boxes where that wins — the sign is µarch-dependent (Zen4 up to 1.35x,
# Zen3 never; the Derive-only version regressed Zen3 gemvT to 0.69 vs AOCL). The decision is a
# OncePerProcess runtime benchmark, so it is not trim-safe; pin it to compile the measure branch out.
# `false` = always blocked = the conservative arm that is correct on every box measured so far.
# (`zaxpy_narrow` was pinned here too, to `true`, with the note "a trim build for a true-512-bit
# datapath should re-pin it". Converted to a derivation on 2026-08-19 — `_datapath_bytes(hw) <= 32`,
# which IS that re-pin, computed instead of remembered — and the pin removed, because it would have
# forced `true` on exactly the native-512 build the note was warning about.)
# (The two REAL-axpy shape knobs, `axpy_unroll` and `axpy_dram`, USED to be pinned here. Both were
# converted to compile-time derivations on 2026-08-19 and their pins removed: a pin overrides the
# derivation, and the `axpy_dram` pin of 4 was overriding it with the arm measured 17% SLOWER on a
# double-pumped datapath. `axpy_unroll` is now the literal 4 — measured best on both boxes — and
# `axpy_dram` is `_double_pumped(_HW) ? 208 : 4`. Neither allocates or benchmarks any more, so neither
# needs pinning for trim. Codes, for reading the source: u = interleaved(u); 100+u = phase(u, full
# width); 200+u = phase(u, narrow/256-bit).)
# (`sytrf_cmult` was pinned here to 2, because the complex Bunch-Kaufman multiplier was a Measure-tier
# OncePerProcess allocating a 1024x1024 probe matrix, and `sytrf_64_` is @ccallable so the .so shipped
# that benchmark. Trim never caught it — the candidate loop is over plain integers with no `Val`, so it
# is type-stable and trim had no complaint; test/pin_lint.jl is what announced the gap.
# The duel was DELETED on 2026-08-19 and 2 became the in-code default, so the pin is gone with it. 2 was
# always the right value for a single binary: the measure's own failure path returned it with the note
# "the safer default: 1 MISSES on Zen3", and every flip the live duel produced picked 1 — i.e. the tuner
# occasionally shipped the arm the source calls a miss. The default still multiplies the DERIVED
# `_sytrf_nb_shape(n)`, so the size scaling the flat `sytrf_nb` pin would have discarded is preserved.)
# And `potrf_upper_direct_max`: the tiny-UPPER cutoff (factor in place vs transpose onto the
# vectorised lower kernel) is a Measure-tier OncePerProcess per eltype. `potrf_64_` is @ccallable, so
# unpinned it would ship an on-host benchmark into the .so — the first call would time two Cholesky
# variants and pick from momentary machine state. Value 12: measured crossover is ≈14-16 real and ≈22
# complex (bench/probes/potrf_upper_cross.jl), and a trimmed .so is ONE binary that must be safe on any
# host, so pin below the smallest measured crossover — a box whose vector kernel is relatively faster
# moves the crossover DOWN, and being early costs only the tiny-n win, while being late regresses n=16+.
# And `cgemvn_nc_big`: the complex gemv-N column-panel width for the A > L3/2 tier is a Measure-tier
# OncePerProcess. `zgemv_64_` is @ccallable, so unpinned the .so's first complex gemv would allocate an
# L3-sized matrix and time three panel widths before answering. Value 8 = _vwidth(F64), the width the
# on-host tuner selects on Zen4 and the value Zen3 keeps by incumbency; it is also the middle candidate,
# so a host whose optimum sits either side loses only the margin, never the ~15% the old NC=4 cost at
# A≈L3. A trimmed .so is ONE binary that must be reasonable on any host — same reasoning as
# `potrf_upper_direct_max` above.
const _prev_cgnb = load_preference(PUREBLAS_UUID, "cgemvn_nc_big")
const _prev_pud = load_preference(PUREBLAS_UUID, "potrf_upper_direct_max")
const _prev_gvtp = load_preference(PUREBLAS_UUID, "gemvt_perscan")
const _prev_gvtd = load_preference(PUREBLAS_UUID, "gemvt_deep")
const _prev_gvu = load_preference(PUREBLAS_UUID, "gemvt_u")
const _prev_gvpf = load_preference(PUREBLAS_UUID, "gemvt_pf")
const _prev_tfm = load_preference(PUREBLAS_UUID, "trmv_fused_min")
const _prev_gvnm = load_preference(PUREBLAS_UUID, "gemvn_minner")
set_preferences!(PUREBLAS_UUID, "ger_panel_np" => 4; force = true)
set_preferences!(PUREBLAS_UUID, "gemvt_perscan" => false; force = true)  # gemv-T column route (Measure tier)
set_preferences!(PUREBLAS_UUID, "gemvt_deep" => true; force = true)       # gemv-T deep-panel shape (Measure tier)
set_preferences!(PUREBLAS_UUID, "gemvt_u" => 1; force = true)           # gemv-T m-unroll (Measure tier)
set_preferences!(PUREBLAS_UUID, "gemvt_pf" => 0; force = true)          # gemv-T A-stream prefetch distance (Measure tier)
set_preferences!(PUREBLAS_UUID, "trmv_fused_min" => 1; force = true)    # trmv unblocked->fused8 crossover (Measure tier)
set_preferences!(PUREBLAS_UUID, "gemvn_minner" => false; force = true)  # gemv-N m-inner panel route (Measure tier)
set_preferences!(PUREBLAS_UUID, "potrf_upper_direct_max" => 12; force = true)  # tiny-upper potrf cutoff (Measure tier)
set_preferences!(PUREBLAS_UUID, "cgemvn_nc_big" => 8; force = true)      # complex gemvN large-A panel (Measure tier)
set_preferences!(PUREBLAS_UUID, "brd_nb" => 8; force = true)
set_preferences!(PUREBLAS_UUID, "pbtrf_cross_kd" => 32; force = true)   # blocked-vs-unblocked band crossover (Measure tier)
set_preferences!(PUREBLAS_UUID, "pbtrf_nb" => 40; force = true)         # band panel width (Measure tier)
set_preferences!(PUREBLAS_UUID, "pbtrf_u_native_kd" => 256; force = true)  # upper repack-vs-native (Measure tier)
set_preferences!(PUREBLAS_UUID, "pbtrf_nb_small" => 8; force = true)      # narrow-band panel width (Measure tier)
set_preferences!(PUREBLAS_UUID, "gbtrf_cross" => 16; force = true)         # banded-LU blocking floor (Measure tier)
# StrictMode checks off for the artifact (see the note above JCFLAGS). This is StrictMode's own
# preference, not a PureBLAS tuning knob.
const STRICTMODE_UUID = Base.UUID("0e98b4f4-d0e6-42ac-af0a-707c24852f32")
const _prev_checks = load_preference(STRICTMODE_UUID, "checks_enabled")
set_preferences!(STRICTMODE_UUID, "checks_enabled" => false; force = true)
# The package's Project.toml, active here, turns on the checks its developers run; the library is for users.
set_preferences!(PUREBLAS_UUID, "strict_checks" => false; force = true)

@info "PureBLAS: building trimmed library" OUT
try
    run(cmd)
finally
    delete_preferences!(PUREBLAS_UUID, "strict_checks"; force = true)     # back to the Project.toml value
    if _prev_ger === nothing
        delete_preferences!(PUREBLAS_UUID, "ger_panel_np"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "ger_panel_np" => _prev_ger; force = true)
    end
    if _prev_gvtp === nothing
        delete_preferences!(PUREBLAS_UUID, "gemvt_perscan"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "gemvt_perscan" => _prev_gvtp; force = true)
    end
    if _prev_gvtd === nothing
        delete_preferences!(PUREBLAS_UUID, "gemvt_deep"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "gemvt_deep" => _prev_gvtd; force = true)
    end
    if _prev_gvu === nothing
        delete_preferences!(PUREBLAS_UUID, "gemvt_u"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "gemvt_u" => _prev_gvu; force = true)
    end
    if _prev_gvpf === nothing
        delete_preferences!(PUREBLAS_UUID, "gemvt_pf"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "gemvt_pf" => _prev_gvpf; force = true)
    end
    if _prev_tfm === nothing
        delete_preferences!(PUREBLAS_UUID, "trmv_fused_min"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "trmv_fused_min" => _prev_tfm; force = true)
    end
    if _prev_gvnm === nothing
        delete_preferences!(PUREBLAS_UUID, "gemvn_minner"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "gemvn_minner" => _prev_gvnm; force = true)
    end
    if _prev_pud === nothing
        delete_preferences!(PUREBLAS_UUID, "potrf_upper_direct_max"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "potrf_upper_direct_max" => _prev_pud; force = true)
    end
    if _prev_cgnb === nothing
        delete_preferences!(PUREBLAS_UUID, "cgemvn_nc_big"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "cgemvn_nc_big" => _prev_cgnb; force = true)
    end
    if _prev_brd === nothing
        delete_preferences!(PUREBLAS_UUID, "brd_nb"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "brd_nb" => _prev_brd; force = true)
    end
    if _prev_pbt === nothing
        delete_preferences!(PUREBLAS_UUID, "pbtrf_cross_kd"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "pbtrf_cross_kd" => _prev_pbt; force = true)
    end
    if _prev_pbnb === nothing
        delete_preferences!(PUREBLAS_UUID, "pbtrf_nb"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "pbtrf_nb" => _prev_pbnb; force = true)
    end
    if _prev_pbu === nothing
        delete_preferences!(PUREBLAS_UUID, "pbtrf_u_native_kd"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "pbtrf_u_native_kd" => _prev_pbu; force = true)
    end
    if _prev_pbns === nothing
        delete_preferences!(PUREBLAS_UUID, "pbtrf_nb_small"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "pbtrf_nb_small" => _prev_pbns; force = true)
    end
    if _prev_gbcr === nothing
        delete_preferences!(PUREBLAS_UUID, "gbtrf_cross"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "gbtrf_cross" => _prev_gbcr; force = true)
    end
    if _prev_gbnb === nothing
        delete_preferences!(PUREBLAS_UUID, "gbtrf_nb"; force = true)
    else
        set_preferences!(PUREBLAS_UUID, "gbtrf_nb" => _prev_gbnb; force = true)
    end
    if _prev_checks === nothing
        delete_preferences!(STRICTMODE_UUID, "checks_enabled"; force = true)
    else
        set_preferences!(STRICTMODE_UUID, "checks_enabled" => _prev_checks; force = true)
    end
    _had_localprefs || rm(LOCALPREFS; force = true)
end
# Strip the DWARF debug info and the static symbol table: juliac emits both, and in a distributed drop-in
# they are dead weight. `--strip-unneeded` keeps the dynamic symbol table, so all 492 `_64_` exports stay
# and `juliac/ctest.c` runs unchanged against the stripped file. Best-effort: skip silently if `strip` is
# absent.
# The largest compiled functions, read from the static symbol table before the strip removes it: the
# library's size is set by a few functions compiled many times over, and this list names them.
if isfile(OUT) && Sys.islinux() && !isnothing(Sys.which("nm"))
    try
        bytes = Dict{String, Int}(); copies = Dict{String, Int}()
        for ln in eachline(`nm --print-size --defined-only $OUT`)
            f = split(ln)
            length(f) == 4 && f[3] in ("t", "T") || continue
            name = replace(f[4], r"^(j_|julia_|jfptr_)" => "", r"_\d+$" => "")   # one entry per function
            bytes[name] = get(bytes, name, 0) + parse(Int, f[2]; base = 16)
            copies[name] = get(copies, name, 0) + 1
        end
        println("PureBLAS: largest functions (KB, compiled copies)")
        for name in first(sort!(collect(keys(bytes)); by = n -> -bytes[n]), 15)
            println(lpad(round(Int, bytes[name] / 1024), 8), lpad(copies[name], 6), "  ", name)
        end
    catch e
        @warn "PureBLAS: nm failed" exception = e
    end
end
if isfile(OUT) && Sys.which("strip") !== nothing
    presz = filesize(OUT)
    try
        run(`strip --strip-unneeded $OUT`)
        @info "PureBLAS: stripped debug info and static symbols" before_MB = round(presz / 2^20; digits = 1) after_MB = round(filesize(OUT) / 2^20; digits = 1)
    catch e
        @warn "PureBLAS: strip failed (keeping debug info)" exception = e
    end
end
@info "PureBLAS: built" OUT filesize_bytes = (isfile(OUT) ? filesize(OUT) : 0)
