# CPU-generic SIMD parameters.
#
# The SIMD register width is detected once at precompile time and folded to a `const`, so the
# kernels stay branch-free and juliac-trimmable (no CpuId/cpuid ccall at runtime — mirrors how
# PureFFT bakes cache sizes from CPUSummary). The width can be pinned via a Preferences key for a
# reproducible cross-machine trim build (the fleet spans AVX-512 / AVX2 / NEON — see ROADMAP).
#
#   Zen4/Zen5 (AVX-512) -> 64 bytes -> Vec{8,Float64}, Vec{16,Float32}
#   Zen3     (AVX2)     -> 32 bytes -> Vec{4,Float64}, Vec{8,Float32}
#   Apple M*  (NEON)    -> 16 bytes -> Vec{2,Float64}, Vec{4,Float32}

using CpuId: simdbytes, cpuvendor, cpufeature, cachesize, cpumodel, cachelinesize, cpuid, hasleaf
using CPUSummary: cache_size, num_cores
using Preferences: @load_preference, load_preference

# Widest SIMD register in bytes. Preference override "simd_bytes" wins (cross-compile / pinning);
# otherwise detect on the build machine.
#
# ⚠ CpuId must NOT be consulted off x86, and a try/catch is not enough to arrange that. Its `cpuid` is
# an all-zeros stub on other architectures, so `simdbytes()` sees no feature bits and — per its own
# docstring — RETURNS `sizeof(Int)` (8) instead of throwing. 8 clears a `> 0` guard, so the old `catch`
# never fired and `_vwidth(Float64)` came out `8 ÷ 8 == 1`: every Float64 kernel compiled scalar on
# Apple Silicon. Measured on an M4 Pro (user report, 2026-09-01) by pinning the Preference — gemm
# n=200 0.890 → 0.429 ms and n=1000 110.0 → 55.3 ms, i.e. a flat 2×, which is exactly the W=1 → W=2
# lane count. Key on `Sys.ARCH` instead: the wrong VALUE, not an exception, is the failure mode.
#
# 16 is a floor rather than a guess — aarch64 mandates 128-bit NEON. SVE can be wider but its width is
# runtime-variable and so cannot fold to a const; a wider part is under-used, never mis-compiled. The
# same floor covers x86 hosts whose feature leaves a VM has masked.
# THE CODEGEN TARGET BOUNDS THE ISA, NOT THE BUILD MACHINE. Code is compiled for the `-C` target of
# the process evaluating this file (`native` unless one is given; juliac passes its `--cpu-target`
# / JULIA_CPU_TARGET down to both its precompile and its image step). A `.so` built for
# `x86-64-v3` on an AVX-512 machine runs 256-bit code, so a tile sized for 32 zmm registers spills on
# every k step. The named x86-64 levels fix the vector ISA: generic/x86-64/v2 = SSE (16 B),
# v3 = AVX2+FMA (32 B), v4 = AVX-512 (64 B). Only the first group of a multiversioned target
# (`a;b;…`) is read, the baseline every clone must satisfy, and feature modifiers (`,+x`/`,-x`) are
# ignored. Any other name — `native`, a µarch such as `znver4`, `apple-m1,…` — returns `nothing`
# and detection stands. Pure, so it is tested on targets this host is not compiling for.
function _target_simd_cap(target::AbstractString)
    name = first(split(first(split(target, ';')), ','))
    name in ("generic", "x86-64", "x86-64-v2") && return 16
    name == "x86-64-v3" && return 32
    name == "x86-64-v4" && return 64
    return nothing
end
const _CPU_TARGET = let p = Base.JLOptions().cpu_target
    p == C_NULL ? "native" : unsafe_string(p)
end
const _TARGET_SIMD_CAP = _target_simd_cap(_CPU_TARGET)
_target_simd_bytes(detected::Int, cap) = isnothing(cap) ? detected : min(detected, cap)

# PDM: Derived — the detected SIMD width itself (`simdbytes()` on x86, the 16 B NEON floor elsewhere), capped by the codegen target's vector ISA; the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _SIMD_BYTES = let p = @load_preference("simd_bytes", nothing)
    if !isnothing(p)
        Int(p)::Int
    elseif Sys.ARCH === :x86_64 || Sys.ARCH === :i686
        b = try
            Int(simdbytes())
        catch
            16  # detection unavailable (masked CPUID leaf) — SSE2 is the x86-64 baseline
        end
        _target_simd_bytes(max(b, 16), _TARGET_SIMD_CAP)
    else
        16  # NEON is architecturally 128-bit; CpuId cannot see it and reports sizeof(Int)
    end
end

# SIMD lane count for element type `T` on this build (>=1). `# ponytail: width auto-detected,
# override via Preferences "simd_bytes"`.
@inline _vwidth(::Type{T}) where {T} = max(1, _SIMD_BYTES ÷ sizeof(T))

# Intel AVX2-without-AVX-512 (Haswell/Broadwell class). These cores have a narrower out-of-order window
# than Zen, so a serial FMA-reduction chain that Zen's OOO hides across iterations becomes latency-bound
# here (confirmed via `llvm-mca -mcpu=haswell`: the Cholesky base k-reduction runs 10 cyc/iter vs a 4-cyc
# resource bound). Kernels can opt into extra-accumulator splits keyed on this (see `_CHOL_BASE_SPLIT`).
# Detected at build (const-folds, trim-safe); AMD / AVX-512 / non-x86 → false. Width and cache size can't
# distinguish this — it's a microarchitecture trait, so it needs the vendor + feature bits. A feature
# counts only when the codegen target can emit it (`_TARGET_SIMD_CAP` above): an x86-64-v3 build on an
# AVX-512 Intel part sees AVX2 without AVX-512, and a generic build sees neither.
const _INTEL_AVX2 = try
    cap = something(_TARGET_SIMD_CAP, typemax(Int))
    cpuvendor() === :Intel && cpufeature(:AVX2) && cap >= 32 && !(cpufeature(:AVX512F) && cap >= 64)
catch
    false
end

# Darwin cache geometry, read from sysctl AT PRECOMPILE TIME and folded into the consts below.
#
# WHY THIS EXISTS (measured 2026-09-22, Apple M6). `CPUSummary.cache_size` reported **L2 = 3 MiB** on a
# part whose real per-core L2 is **20 MiB** — a 6.7x under-detection, and `_L2_BYTES` feeds
# `_at_gemm_mc` (A-block ≤ 30% L2) plus every other residency formula, so the whole L3 blocking stack
# was sized for a cache a seventh of the real one.
#
# THE TRAP THE OLD COMMENT ALREADY WARNED ABOUT, now acted on: the UNPREFIXED Darwin keys
# (`hw.l1dcachesize`, `hw.l2cachesize`) do NOT describe the fastest cores. On this M6 they read
# 96 KiB / 8 MiB, which is the **Efficiency** tier; the `perflevel0` ("Super") cores are 128 KiB / 20 MiB.
# Benchmarks and real workloads run on the fast tier, so `perflevel0` is the authoritative one — and this
# chip has THREE tiers (`hw.nperflevels` = 3: Super / Performance / Efficiency), not the usual two.
#
# Trim-safe: the `ccall` runs at precompile time inside a `const` initializer and folds to a literal,
# exactly as the `CpuId` cpuid calls do — no runtime syscall on any code path (req#4).
function _sysctl_probe(name::String)
    Sys.isapple() || return (false, 0)
    return try
        out = Ref{Int64}(0)
        sz = Ref{Csize_t}(sizeof(Int64))
        rc = ccall(
            :sysctlbyname, Cint, (Cstring, Ptr{Cvoid}, Ptr{Csize_t}, Ptr{Cvoid}, Csize_t),
            name, out, sz, C_NULL, 0
        )
        rc == 0 ? (true, Int(out[])) : (false, 0)
    catch
        (false, 0)
    end
end

# A missing key and a key reading 0 are the same answer for a cache size — both mean "fall back" —
# so this discards the distinction that `_sysctl_probe` keeps.
_sysctl_int(name::String) = _sysctl_probe(name)[2]

# A FEATURE BIT MUST BE PRESENT AND SET, and the difference matters in a way it does not for a
# cache size. `_sysctl_int` answers 0 both for "this key reads zero" and for "this key does not
# exist", so a gate built on it treats a renamed or mistyped oid as "the hardware lacks the
# feature": the route goes dead on every machine, no error is raised, and the symptom presents as
# a kernel that never helps rather than as a detection fault.
#
# DARWIN NAMES THE SME ELEMENT-TYPE CAPABILITIES IN TWO STYLES AND THE SPLIT IS NOT COSMETIC. The
# 32-bit outer products are unprefixed, being base SME — `SME_F32F32`, `SME_F16F32`, `SME_I8I32`,
# `SME_B16F32`, `SME_BI32I32`, `SME_I16I32` — while the 64-bit and 16-bit EXTENSIONS carry `FEAT_`:
# `FEAT_SME_F64F64`, `FEAT_SME_I16I64`, `FEAT_SME_F16F16`, `FEAT_SME_B16B16`. So
# `hw.optional.arm.FEAT_SME_F32F32` exists on no machine, and a gate written by analogy with
# `_SME_F64`'s key is permanently false everywhere. `test/cpuinfo_tests.jl` asserts that a bogus
# oid and a real one give DIFFERENT answers, so a probe that cannot fail cannot pass for a gate.
_sysctl_feature(name::String) = let (found, v) = _sysctl_probe(name)
    found && v == 1
end

# L1 data-cache size in bytes (folded to a const; fallback if a level reports 0). Unused by the
# bandwidth-bound Level-1 kernels, but L2/L3 blocking for the M2 dgemm will read these.
# Darwin: prefer the fast-tier `perflevel0` figure over CPUSummary (see `_sysctl_int` above).
const _L1_BYTES = let d = _sysctl_int("hw.perflevel0.l1dcachesize")
    s = d > 0 ? d : Int(cache_size(Val(1)))
    s > 0 ? s : 32 * 1024
end

# Cache-line size in bytes (folded to a const). Governs software-prefetch density — one prefetch per
# line (the ger column-RMW prefetch) — and the prefetch-distance unit.
#
# `CpuId.cachelinesize()` throws on any non-x86 host (its `cpuid` is an all-zeros stub off x86), so the
# `catch` takes over there. The generic 64 is an x86 figure and is WRONG on Apple Silicon, which uses
# 128-byte lines — confirmed as `hw.cachelinesize: 128` in the M4 Pro `sysctl` dump quoted in
# kb/findings/apple-silicon-cache-detection.md. That is an architectural fact about the part, not a
# tuned magic number, so it is keyed on the arch rather than probed; a `sysctl` subprocess at
# precompile time would buy nothing here and could not be validated on this fleet either.
#
# Only prefetch density and loop alignment (`@_line_aligned` below) depend on this, so a wrong value
# costs tuning and never correctness.
# `_L3_BYTES` (no SLC is queryable at all on M-series) and `_L1D_ASSOC` remain approximate on ARM for
# the same reason — see docs/src/design.md: ARM is untested, not supported.
const _CACHELINE = let s = try
        Int(cachelinesize())
    catch
        0
    end
    if s > 0
        s
    elseif Sys.ARCH === :aarch64 && Sys.isapple()
        128
    else
        64
    end
end

# `@_line_aligned while …` / `@_line_aligned for …`: start the loop's header at a `_CACHELINE` boundary
# (LLVM `llvm.loop.align` loop metadata, applied after vectorization to every loop LLVM derives from it).
# Without it a hot loop's start offset moves whenever unrelated code in the same function or image
# changes size, and identical loop bodies measured 0.5-2% apart on arm64 with only that offset moved.
# PDM: Derived — the detected line size; it assumes the instruction-cache line equals `_CACHELINE`.
macro _line_aligned(ex)
    ex isa Expr && ex.head in (:while, :for) || error("@_line_aligned expects a `while` or `for` loop")
    push!(ex.args[2].args, Expr(:loopinfo, (Symbol("llvm.loop.align"), _CACHELINE)))
    return esc(ex)
end

# L1d associativity (ways). One way of an L1d indexed by page-offset bits is at most one memory page,
# so ways = L1 bytes ÷ page size. Every known part has exactly one page per way:
#   Zen3/Zen4 32 KiB 8-way, 4 KiB pages  -> 8     Zen5 48 KiB 12-way, 4 KiB pages -> 12
#   Apple M 128 KiB 8-way, 16 KiB pages  -> 8
# `Sys.PAGESIZE` is the OS allocation unit: the page size on Unix, the 64 KiB allocation granularity
# on Windows, where it exceeds L1; the cap at `_L1_BYTES` then gives associativity 1 (one way spans
# the whole L1). The way size (_L1_WAY_BYTES) is the address stride at which parallel streams collide in
# ONE L1 set: gemvN column streams at lda·sizeof ≡ 0 (mod way) all index the same set, so at most
# `ways` of them can coexist — the panel width selector keys on this.
# PDM: Derived — one L1d way is one memory page (page-offset indexing); Sys.PAGESIZE, capped at L1; the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _L1D_ASSOC = @load_preference("l1d_assoc", max(1, _L1_BYTES ÷ min(Sys.PAGESIZE, _L1_BYTES)))::Int

# A way is a whole number of lines: L1 bytes = ways * sets * line. A triple that violates this
# describes no real cache (typically an inconsistent preference pin), and every way-stride formula
# below would silently be wrong, so precompilation stops here. Pure so it can be tested against
# geometries no host has.
function _check_l1_geometry(l1::Int, assoc::Int, line::Int; assoc_pinned::Bool = false)
    (assoc > 0 && line > 0 && l1 > 0 && l1 % (assoc * line) == 0) && return nothing
    src = assoc_pinned ? "associativity $assoc comes from the \"l1d_assoc\" preference; fix or remove it" :
        "no cache-geometry preference is set, so all three values come from detection; this indicates an unsupported or virtualized CPU"
    error(
        "PureBLAS: inconsistent L1d cache geometry: L1 size $l1 B is not a whole multiple of " *
            "associativity $assoc x line $line B (way size $(l1 / max(assoc, 1)) B is not a whole " *
            "number of lines); $src."
    )
end
const _L1_GEOMETRY_CHECKED = _check_l1_geometry(
    _L1_BYTES, _L1D_ASSOC, _CACHELINE; assoc_pinned = !isnothing(load_preference(@__MODULE__, "l1d_assoc", nothing))
)
const _L1_WAY_BYTES = max(_CACHELINE, _L1_BYTES ÷ _L1D_ASSOC)
# Doubles per L1 way, as a PURE FUNCTION of (L1 bytes, associativity) so it can be tested against cache
# geometries no fleet box has. It exists because the same quantity was once spelled
# `max(64, _L1_BYTES ÷ 64)` — associativity hardcoded to 8 — which is right on every 32 KiB/8-way part
# BY COINCIDENCE and wrong by 1.5x on Zen5's 48 KiB 12-way L1 (768 doubles where the truth is 512).
# `_alias_ld` gates the trsm/trmm side-R de-aliasing copy on it, so on that box the guard tested
# multiples of 6144 B and MISSED every power-of-two leading dimension — the exact strides that alias.
# A const folded from the live machine can only ever be wrong on hardware you do not own; a pure
# function can be tested against hardware you do not own. See test/autotune_tests.jl.
@inline _way_doubles(l1::Int, assoc::Int) = max(64, max(_CACHELINE, l1 ÷ assoc) ÷ sizeof(Float64))

# L2 data-cache size in bytes (folded to a const; fallback 512 KiB if unreported). Governs the
# "operand fits L2 → one resident panel vs stream" thresholds (e.g. complex gemv _CGEMV_RB).
const _L2_BYTES = let d = _sysctl_int("hw.perflevel0.l2cachesize")
    s = d > 0 ? d : Int(cache_size(Val(2)))
    s > 0 ? s : 512 * 1024
end

# L3 TOTAL size in bytes. NOTE: CPUSummary.cache_size(Val(3)) returns a PER-CORE SHARE (Zen4: 2.67M),
# but L3 is shared — nc blocking wants the TOTAL. CpuId.cachesize()[3] gives the total (16M).
#
# The `max(…, _L2_BYTES)` floor is a COHERENCE guard, not a tuning choice. `_at_gemm_nc` sizes the
# B-block as `(l3 ÷ 4) ÷ (kc · sizeof(T))`, so an L3 that reads SMALLER than L2 produces an nc-block
# narrower than the mc-block it is supposed to contain — a broken 5-loop configuration. That is
# exactly what a machine with no reportable L3 gets: the fallback is a fixed 8 MiB, and on any part
# whose L2 exceeds it the invariant inverts.
#
# Measured on the real Apple M4 Pro descriptor (`hw.perflevel0`: l1d 128 KiB, l2 16 MiB, line 128 B;
# `CpuId.cachesize()` throws off x86 so the fallback is what applies): with l3 = 8 MiB the formulas
# give kc=1024 mc=612 nc=248 and l3 < l2; with l3 floored to l2 = 16 MiB, nc=504. Fleet-neutral —
# every x86 box here has l3 ≫ l2 (Zen4 16M/1M, Zen3 32M/0.5M), so the floor never binds there.
#
# This is a guard, not ARM support. Deriving the real values needs a portable probe — Linux sysfs
# `/sys/devices/system/cpu/cpu0/cache/index*/size`, Darwin `sysctl hw.perflevel0.l2cachesize`. Two
# traps for whoever writes it: the UNPREFIXED Darwin keys (`hw.l1dcachesize`, `hw.l2cachesize`)
# mirror perflevel1, i.e. the EFFICIENCY cores (64 KiB / 4 MiB), so the prefixed `perflevel0` keys
# are the authoritative ones for P-cores; and `hw.cachesize[1]` (~3.18 GiB on an M4 Pro) is NOT a
# cache size and must not be used as L3 — Apple exposes no SLC size at all.
#
# WHAT THE FLOOR IS STANDING IN FOR, and why it is acceptable meanwhile. M-series parts have no L3;
# they have a System Level Cache that behaves like one (bandwidth comparable to x86 L3). Reported
# sizes: ~32 MB on M4 Pro, ~64 MB on M4 Max, ~16 MB on the base M4. NONE of that is queryable — there
# is no sysctl for it — so it cannot be Derived from a detected const (req#8's D-vs-M question
# answers "No" here). The floor therefore leaves an M4 Pro at l3 = l2 = 16 MiB against a true ~32 MB
# SLC: an UNDER-estimate, which is the safe direction. `nc` is `(l3 ÷ 4) ÷ (kc·sizeof(T))`, so
# under-estimating makes the B-block smaller — more passes over B, but it still fits. Over-estimating
# would thrash. Half-sized and correct beats guessed and wrong.
#
# For whoever wires this up on real hardware: `Sys.CPU_NAME` is "apple-m4" for the base M4, the Pro
# AND the Max, so it CANNOT distinguish 16/32/64 MB on its own. The core-count split does —
# `hw.perflevel0.physicalcpu`/`perflevel1.physicalcpu` read 10+4 on this M4 Pro (base M4 is 4+6, Max
# is 12+4) — as does `hw.cpusubfamily`. A table keyed on that is a legitimate req8-ok literal, since
# the quantity is genuinely not detectable; a table keyed on `Sys.CPU_NAME` is not, it is a wrong
# answer for two of the three parts.
# PDM: Derived — the detected L3 size itself (`cachesize()`, floored at L2 where no L3/SLC is queryable, see above); the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _L3_BYTES = @load_preference(
    "l3_bytes",
    let s = try
            Int(cachesize()[3])
        catch
            0
        end
        max(s > 0 ? s : 8 * 1024 * 1024, _L2_BYTES)
    end
)::Int

# ── SME (Scalable Matrix Extension) ────────────────────────────────────────────────────────────
# On Apple Silicon the unit that does fast FP64 matrix work is SME, not NEON: `fmopa za.d` is an
# 8x8 FP64 outer product, 128 flops in one instruction, against NEON's 16 flops/cycle. Measured on
# an M6: NEON FP64 roofline 60.4 GFLOP/s (OpenBLAS sits at 66, i.e. already there), SME microkernel
# 549. No NEON tuning reaches those numbers — it is a different execution unit.
#
# `_SME_F64` gates the Float64 gemm path: SME2 plus FEAT_SME_F64F64, which is the feature that
# makes the double-precision outer product legal. SME without F64F64 is useless here.
#
# `_SME_LANES` is the FP64 lane count of a streaming vector, read from the OS rather than assumed:
# `sme_max_svl_b` is the streaming vector length in BYTES (64 on this M6 = 512 bits = 8 lanes), and
# a ZA tile is `_SME_LANES` x `_SME_LANES`. Kernel tile geometry derives from it, so a machine with
# a different vector length gets different code rather than wrong results.
# THE ARCH TERM LEADS THE PREFERENCE, not the other way round: the override exists for cross-compile
# and trim builds, and `sme_f64 = true` set on an x86 box would otherwise have this file emit aarch64
# IR there. A preference may relax a detection result; it may not contradict the instruction set.
# PDM: Derived — the detected FEAT_SME2 + FEAT_SME_F64F64 pair itself (`sysctlbyname`); the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _SME_F64 = Sys.ARCH === :aarch64 && @load_preference(
    "sme_f64",
    _sysctl_int("hw.optional.arm.FEAT_SME2") == 1 &&
        _sysctl_int("hw.optional.arm.FEAT_SME_F64F64") == 1
)::Bool

# PDM: Derived — the detected streaming vector length itself (`hw.optional.arm.sme_max_svl_b`); the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _SME_LANES = @load_preference(
    "sme_lanes",
    let b = _sysctl_int("hw.optional.arm.sme_max_svl_b")
        b > 0 ? b ÷ sizeof(Float64) : 0
    end
)::Int

# CORES OUTSIDE THE SLOWEST PERFORMANCE LEVEL, 0 when there is only one level or this is not Darwin.
# Darwin numbers its levels fastest first, so the slowest is `hw.perflevel<nperflevels-1>`; on an M6
# the levels read "Super" 2, "Performance" 4, "Efficiency" 6, and this is 6. `set_num_threads` caps
# the pool at it.
#
# A threaded job is split into equal chunks and the join waits for the slowest, so a chunk that lands
# on an Efficiency core sets the time of the whole job, and macOS cannot pin a thread to keep it off
# one. Measured on that M6: inside threaded getrf at 12 workers the larger trailing updates split six
# fast chunks against six about 3x slower, the slow six on different threads from one update to the
# next; at 6 workers no chunk ran above 3x its update's median. Whole calls, 6 workers against 12:
#   potrf 2.2-2.75x, getrf 1.8-2.3x, nrm2 1.5-3.75x, blascopy! 1.9-2.7x faster (n = 512..2048)
#   trsm 1.9-2.2x faster to n = 1024, equal at 2048
#   ComplexF64 gemm 0.92x at n = 1024, 0.85x at 2048 — the one pooled kernel the cap slows
#
# `hw.perflevelN.physicalcpu` is a 32-bit integer, read into a 32-bit buffer. A missing key fails the
# call and reads as 0, so an OS without these keys gets no cap rather than a wrong one.
# Trim-safe for the same reason as `_sysctl_probe`: precompile time, folded into the const.
function _sysctl_i32(name::String)
    Sys.isapple() || return 0
    return try
        out = Ref{Int32}(0)
        sz = Ref{Csize_t}(sizeof(Int32))
        rc = ccall(
            :sysctlbyname, Cint, (Cstring, Ptr{Cvoid}, Ptr{Csize_t}, Ptr{Cvoid}, Csize_t),
            name, out, sz, C_NULL, 0
        )
        (rc == 0 && sz[] == sizeof(Int32)) ? Int(out[]) : 0
    catch
        0
    end
end
# PDM: Derived — the detected core count itself (`hw.perflevelN.physicalcpu`); the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _FAST_CORES = @load_preference(
    "fast_cores",
    let n = _sysctl_i32("hw.nperflevels")
        n > 1 ? sum(l -> _sysctl_i32("hw.perflevel$l.physicalcpu"), 0:(n - 2)) : 0
    end
)::Int


# `_SME_F32` gates the Float32 gemm path. It differs from `_SME_F64` in two ways, both of which
# were established by executing the instruction rather than by reading the feature table:
#
#   * THE GATE IS WIDER, because the 32-bit outer product is base SME rather than an extension.
#     An `fmopa za.s` assembles and runs with `+sme,+sme2` alone — `+sme-f64f64` is absent from the
#     target features and is not needed. `_SME_F64` is a strictly narrower condition.
#   * THE KEY IS UNPREFIXED: `hw.optional.arm.SME_F32F32`. See `_sysctl_feature` for why Darwin
#     splits the names that way and what a gate written by analogy with `_SME_F64`'s key costs.
#
# FEAT_SME2 is CONJOINED rather than relied on to imply the 32-bit capability. No part is available
# on which the two bits disagree, so "SME2 implies the 32-bit outer product" cannot be checked;
# a conjunction fails safe where an assumed implication does not.
# PDM: Derived — the detected FEAT_SME2 + SME_F32F32 pair itself (`sysctlbyname`); the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _SME_F32 = Sys.ARCH === :aarch64 && @load_preference(
    "sme_f32",
    _sysctl_feature("hw.optional.arm.FEAT_SME2") &&
        _sysctl_feature("hw.optional.arm.SME_F32F32")
)::Bool

# A machine that advertises SME2 but publishes NO 32-bit capability key is the one state that must
# not pass quietly: either the key has been renamed, or this is the first part with SME2 and no
# 32-bit outer product. Both deserve a look. Neither is a correctness hazard — the Float32 route
# just stays on NEON — which is why `_sme_init!` warns here and errors for a failed self-test: a
# geometry assumption that does not hold produces wrong numbers, this produces slower ones.
const _SME_F32_KEY_ABSENT = Sys.ARCH === :aarch64 &&
    _sysctl_feature("hw.optional.arm.FEAT_SME2") &&
    !_sysctl_probe("hw.optional.arm.SME_F32F32")[1]

# FP32 lanes per streaming vector, and so the dimension of a 32-bit ZA tile.
#
# ZA IS `svl` x `svl` BYTES, so the tile count equals the element size in bytes while the tile
# dimension equals the lane count: at svl = 64 that is 8 tiles of 8x8 for Float64 against 4 tiles
# of 16x16 for Float32. One `fmopa za.s` is therefore 256 FMAs where `fmopa za.d` is 64 — four
# times the work per instruction, because the outer product is a square and only its side scales
# with the lane count. Measured 3.94x on an M6 against that 4.00x structural prediction.
#
# THE TILE BUDGET IS TIGHTER AND STILL SUFFICIENT. Float64 uses 4 of its 8 tiles for a 2x2 register
# tile; the same arrangement in Float32 uses 4 of 4. That leaves nothing spare only if two users
# needed tiles at once, and none do: every ZA user is its own `llvmcall` that enables ZA on entry
# and disables it on exit, and the driver calls them strictly in sequence — pack B, pack A, then the
# macrokernel. So the transpose packer and the register tile can both own tile 0.
# PDM: Derived — the detected streaming vector length itself (`hw.optional.arm.sme_max_svl_b`); the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _SME_LANES_F32 = @load_preference(
    "sme_lanes_f32",
    let b = _sysctl_int("hw.optional.arm.sme_max_svl_b")
        b > 0 ? b ÷ sizeof(Float32) : 0
    end
)::Int

# ── AutoTune (req#8): derive machine-dependent tuning from detected cache + ISA + µarch, NOT hardcoded
# per-µarch literals. Julia JITs to the host, so we COMPUTE block sizes for the ACTUAL machine (incl. CPUs
# never benchmarked) — the structural advantage over static C/Rust BLAS. Every formula is a pure function
# of these load-time consts, so it const-folds (no runtime CpuId); every consumer keeps its Preferences
# override. Validated to reproduce the fleet's measured optima (see test/autotune_tests.jl). ─────────────
const _CPU_VENDOR = try
    cpuvendor()
catch
    :Unknown
end
# CpuId.cpumodel()[:Family] is raw-packed (ext<<4 | base); display family adds ext only when base==0xF
# (Zen4: raw 0xaf → 0xF + 0xA = 0x19 = Zen4; Zen5 = 0x1A). Baked to a const, Preferences-overridable.
_display_family(raw::Integer) = (raw & 0x0F) == 0x0F ? Int(raw & 0x0F) + Int(raw >> 4) : Int(raw & 0x0F)
# PDM: Derived — the detected CPU display family itself (CPUID, via `cpumodel()`); the override exists for cross-compile and trim builds, not tuning. | tune: n/a
const _CPU_FAMILY = @load_preference(
    "cpu_family",
    try
        _display_family(cpumodel()[:Family])
    catch
        0
    end
)::Int
# Architectural vector registers: 32 (AVX-512, AArch64 NEON) vs 16 (AVX2/SSE) — the register budget cap.
_nvreg(simd_bytes::Int) = simd_bytes >= 64 ? 32 : (Sys.ARCH === :x86_64 ? 16 : 32)
const _NVREG = _nvreg(_SIMD_BYTES)

# FP EXECUTION DATAPATH WIDTH in bytes — a DETECTED CAPABILITY, not an identity lookup.
#
# A "double-pumped" core has full-width vector REGISTERS but a narrower FP datapath: a 512-bit FMA
# occupies the 256-bit pipes twice. AMD reports this directly in CPUID Fn8000_001A EAX ("performance
# optimization identifiers"): bit0 FP128, bit2 FP256, bit3 FP512 = "512-bit AVX full-width pipelines".
#
# WHY A CAPABILITY BIT AND NOT A FAMILY/MODEL TABLE. This was a family lookup (`family == 0x19`) until
# 2026-09-09, when it was found WRONG: family 0x1A covers both native-512 parts (Granite Ridge desktop,
# Turin server, Strix Halo) and double-pumped mobile ones (Strix Point, Krackan). Zen5 — a
# Krackan Ryzen AI 5 340 — was declared native and ran TEN arms off the wrong datapath; correcting just
# `_at_gemvn_minner` was worth +24.8% on gemvN@2100, the fleet's worst gate cell. A model table would
# not have fixed it either: AMD firmware can switch Turin between FP512 and FP256 mode on the SAME
# silicon, so identity does not determine the fact. The bit does, and it describes parts nobody has
# benchmarked — which is the whole point of req#7/#8.
#
# Verified against live CPUID on all three fleet boxes and public dumps for every Zen5 variant:
#   Zen3 0b0110 FP256 · Zen4 0b0110 FP256 · Zen5 Krackan 0b0110 FP256
#   Granite Ridge 0x0A FP512 · Turin 0x0A · Strix Halo 0x0A · Strix Point 0x06 · Krackan 0x06
# Zen1 reads FP128, i.e. a 16 B datapath, which no one has ever tuned for and now falls out for free.
#
# NON-AMD: the leaf does not exist, so this degrades to the register width — exactly the previous
# default for every non-AMD part, so nothing regresses. `hasleaf` is REQUIRED: `CpuId.cpufeature` has no
# max-leaf guard and Intel returns the highest basic leaf's data for out-of-range queries, which would
# make bit 2 garbage there.
# PDM: Derived — the detected FP datapath width itself (CPUID Fn8000_001A FP128/FP256/FP512, else the register width); the preference exists for cross-compile and trim builds. | tune: n/a
const _FP_DATAPATH_BYTES = @load_preference(
    "fp_datapath_bytes", let w = _SIMD_BYTES
        ok = (Sys.ARCH === :x86_64 || Sys.ARCH === :i686) && (
            try
                hasleaf(0x8000_001a)
            catch
                false
            end
        )
        if !ok
            w
        elseif (
                try
                    cpufeature(:FP128)
                catch
                    false
                end
            )
            min(w, 16)
        elseif (
                try
                    cpufeature(:FP256)
                catch
                    false
                end
            )
            min(w, 32)
        else
            w
        end
    end
)::Int

# Hardware descriptor: the detected machine as a plain NamedTuple const (every field a load-time const →
# the derivation functions below const-fold when called with `_HW`). The functions take a `hw` arg (not the
# globals) so they are PURE and the fleet table is an offline unit test (test/autotune_tests.jl feeds
# Zen3/Zen4/Zen5/TigerLake descriptors and asserts the measured optima). req#8.
const _HW = (
    simd = _SIMD_BYTES, fpw = _FP_DATAPATH_BYTES, l1 = _L1_BYTES, l2 = _L2_BYTES, l3 = _L3_BYTES,
    vendor = _CPU_VENDOR, family = _CPU_FAMILY, nvreg = _NVREG,
)

@inline _lanes(hw, ::Type{T}) where {T} = max(1, hw.simd ÷ sizeof(T))
# Double-pumped SIMD: full-width registers but a HALF-width FP datapath. Read straight off the detected
# `fpw` (see `_FP_DATAPATH_BYTES`) — no vendor, family or model branch, so it is correct on silicon
# nobody has benchmarked. `min` keeps a pinned `simd_bytes` cross-compile coherent with a detected fpw.
@inline _datapath_bytes(hw) = min(hw.simd, hw.fpw)
@inline _double_pumped(hw) = hw.fpw < hw.simd

@inline _round_dn(x::Int, m::Int) = max(m, x - rem(x, m))        # largest multiple of m ≤ x (≥ m)
@inline _avoid_po2(x::Int, m::Int) = ispow2(x) ? x - m : x       # dodge power-of-2 strides (set aliasing)

# (c) Datapath unrolls — criterion: latency×throughput. Keep ILP_TARGET independent FMA accumulator chains
# in flight (2 × FMA_latency(4) × FMA_ports(2) = 16) to cover latency on all pipes + hide panel loads.
# PDM: Literal — 2 x FMA latency(4) x FMA ports(2); an architectural assumption, and neither latency nor port count is detectable.
const _ILP_TARGET = 16
@inline _at_gemm_nr(hw, ::Type{T} = Float64) where {T} = max(_lanes(hw, T), _ILP_TARGET ÷ _lanes(hw, T))
@inline function _at_gemm_mr(hw, ::Type{T} = Float64) where {T}                               # MR (row W-blocks)
    nr = _at_gemm_nr(hw, T)
    return min(cld(_ILP_TARGET, nr), (hw.nvreg - 1) ÷ (nr + 1))              # capped by reg budget
end
# Below max(m,n,k) ≤ this, the single-row unpacked tile beats the full _MR·W-row tile (can't fill one full
# tile of rows, so its 16-acc setup doesn't amortize). Criterion: the full tile's row height _MR·W. req#8
# (was a bare 40). W=8 → 2·8=16 (routes n=32 to the full tile). NOTE: W=4 → 3·4=12, but Zen3 measured
# gating at 40 — sweep/pin before trusting W=4 (see gemm.jl _GEMM_MR1_MAX).
@inline _at_gemm_mr1_max(hw, ::Type{T} = Float64) where {T} = _at_gemm_mr(hw, T) * _lanes(hw, T)
# (a) L1-resident block: a `unit`-element micro-operand per k-step stays in (num/den)·L1 across the sweep.
@inline _l1_block(hw, ::Type{T}, unit::Int; num::Int = 1, den::Int = 2, mult::Int = 8) where {T} =
    _round_dn(((hw.l1 * num) ÷ den) ÷ (unit * sizeof(T)), mult)
@inline _at_gemm_kc(hw, ::Type{T} = Float64) where {T} = _l1_block(hw, T, _at_gemm_nr(hw, T))  # B micropanel ≤ ½·L1
# (b) L2/L3 blocks — A block ≤ ~30% L2 (rest streams B/C/prefetch); B block ≤ ¼ shared L3, po2-dodged.
@inline function _at_gemm_mc(hw, ::Type{T} = Float64) where {T}
    kc = _at_gemm_kc(hw, T)
    return _round_dn(((hw.l2 * 3) ÷ 10) ÷ (kc * sizeof(T)), _at_gemm_mr(hw, T) * _lanes(hw, T))
end
@inline function _at_gemm_nc(hw, ::Type{T} = Float64) where {T}
    nr = _at_gemm_nr(hw, T)
    return _avoid_po2(_round_dn((hw.l3 ÷ 4) ÷ (_at_gemm_kc(hw, T) * sizeof(T)), nr), nr)
end
# (e) Short-k split-reduction tile (small-n, wide-AVX-512 only). The wide steady-state tile (_MR×_NR)
# UNDER-FILLS at short k: each C-cell's reduction chain is only k deep, so during the fill few independent
# FMAs are in flight and the pipeline stalls (measured n=32: PB 0.85× OB — chains ready, but not enough of
# them early). A TALL tile with an S-way k-split keeps _ILP_TARGET partial chains live from iter 0 (every
# cell splits into S independent accumulators summed at store), covering latency during the fill. SAME
# _ILP_TARGET register budget as the wide tile, just redistributed. Gate to wide-reg AVX-512 (nvreg≥32):
# on AVX2 (16 regs) the _ILP_TARGET accumulators + load temps spill, AND small-n gemm there is already ≥1.0
# via _GEMM_MR1_MAX — so it const-folds off on Zen3. Derived: S=2 (double ILP for the fill), cells=_ILP_TARGET÷S
# arranged TALL (NR=2 → a B-reuse column pair; MR=cells÷NR), giving 4×2 on W=8. Validated n=32 0.85→1.07× OB
# (Zen4); crossover ~n=56 (the wide tile self-fills beyond). req#8.
# PDM: Literal — split-reduction factor, measured crossover ~n=56 on Zen4. TUNABLE.
const _GEMM_SPLIT_S = 2
@inline _at_gemm_split_ok(hw) = hw.nvreg >= 32 && hw.simd >= 64
@inline _at_gemm_split_nr(hw) = 2
@inline _at_gemm_split_mr(hw) = (_ILP_TARGET ÷ _GEMM_SPLIT_S) ÷ _at_gemm_split_nr(hw)
# Upper size: split helps until the wide tile self-fills. TWO tall split tiles (2·_split_mr·W rows), i.e.
# the split path keeps paying until m would fill the wide tile twice over.
#
# WAS `(_split_mr + _MR)·W` = 48 on W=8, and its own comment said "fleet-validate before trusting" — it
# never was. Gate-measured 2026-08-30, freq-locked, ABBA, pb-vs-pb, forcing cap 48 vs 64:
#     box            cap A -> B    flipped cell   ratio    control spread   gate -> projected
#     Zen4           48 -> 64      n=50           0.9244   0.985-1.004      0.905 -> 0.979
#     Zen5           48 -> 64      n=50           0.9628   0.993-1.002      0.878 -> 0.912  (3 reps)
#     Zen3           28 -> 32      n=32           1.0002   0.995-1.005      0.974 -> 0.974  (3 reps)
# On each box exactly ONE gate size changes routing; every other size routes identically in both arms
# and reads flat, which is what makes the delta readable at all.
#
# Zen3 IS THE REASON THIS FORMULA AND NOT A W=8 LITERAL. No formula can give 64 on W=8 while leaving
# Zen3 at 28, because Zen3's `_MR` is 3 where W=8 has 2 — so any change here moves Zen3 too, from 28
# to 32, which flips routing at its RED `gemm@32` (0.974). Measured: exactly neutral (1.0002). The
# change is a real gain on both W=8 boxes and a no-op on AVX2, with no regression anywhere.
#
# ⚠ THE CROSSOVER IS BOUNDED, NOT LOCATED. The gate samples nothing between 32 and 100, so this measures
# only that the cap belongs ABOVE 50 on W=8 — it cannot distinguish 56 from 64 from 128, because every
# cap >= 50 routes n=50 identically. `2·_split_mr` is the smallest clean criterion that clears 50; it is
# not a measured optimum, and locating the real crossover needs a size sweep, not a cap sweep.
#
# NEITHER CELL FLIPS: 0.979 and 0.912 are both still short of the 0.995 bar. This is margin on two red
# cells, not a gate win — shipped because it is a real, control-clean gain with no measured cost.
@inline _at_gemm_split_max(hw, ::Type{T} = Float64) where {T} =
    2 * _at_gemm_split_mr(hw) * _lanes(hw, T)
# (f) ROW-TAIL vector width. A row block with `mre < W` live rows still computes a WHOLE vector and masks
# the store, so its cost is the vector's ISSUE cost, not its live lanes. On a double-pumped part a
# full-width op occupies the FP pipes twice while a datapath-width op occupies them once — so a tail that
# `_datapath_bytes` already covers costs HALF a full-width tail for the same live rows. Going narrower than
# the datapath buys nothing: the path is the floor. The criterion is therefore the DATAPATH itself, which
# is why this is a derivation and not a lookup — `_lanes` (the register width) is the wrong unit here
# precisely because Zen4's register is wider than its pipes. Fleet: Zen4 32 B ⇒ 4 (half of W=8, the narrow
# arm exists); Zen3 32 B = its own simd ⇒ 4 = W (identical, branch const-folds away); Zen5 64 B ⇒ 8 = W
# (same). So only the double-pumped box takes the narrow arm, which is exactly where the mechanism is.
@inline _at_tail_vw(hw, ::Type{T} = Float64) where {T} = max(1, _datapath_bytes(hw) ÷ sizeof(T))
# (c2) Real-axpy DRAM-regime arm. Past L3 the kernel is bandwidth-bound, so the FULL-width vector buys no
# bandwidth on a datapath that must split it anyway — the narrow 256-bit phase arm (208) wins there and
# only there. That criterion IS the datapath, so `_double_pumped` is the honest predictor rather than a
# µarch lookup. Native-256 (Zen3) and native-512 (Zen5) parts both take the interleaved arm (4).
# Measured, arms called directly at n=3e6 (bench/probes/axpy_arm_regime_ab.jl, µs, lower better):
#   Zen4 double-pumped:  arm4 3412  arm208 2821  → 208 by 17%
#   Zen3 native 256:     arm4 3028  arm208 3146  → 4 (and at 6e6/12e6 too)
# Zen5 predicts 4; unconfirmed (that box's frequency lock was not holding). Replaced a OncePerProcess duel
# that resolved the 17%-slower arm on Zen4 in 7 of 9 processes and flipped in the other 2.
@inline _at_axpy_dram(hw) = _double_pumped(hw) ? 208 : 4
# (c3) Real-axpy CACHE-BAND arm (L1 < ws < L3). SAME predicate, SEPARATE knob — do not merge them; the
# two regimes are independently measured and simd_kernels.jl records what happened the last time one
# value was applied across both. This one is pinned down by the GATE rather than by a probe, because on
# every fleet box the whole BLAS-1 size ladder (n ≤ 1e6, ws = 2·n·8 ≤ 16 MB) sits BELOW L3 and is
# therefore governed here — `_axpy_dram` is not exercised by the gate at all.
# The value reproduces each box's incumbent exactly, so the conversion is behaviour-neutral and buys only
# determinism: Zen4 208 (the narrow arm that closed the long-standing n=1e6 miss, +5.6-10% at that cell),
# Zen3 4. Zen5 also wants 4 — the narrow arm LOSES 0.6-1.4% there — and `_double_pumped` is what
# separates Zen4 from Zen5, the two boxes with identical L3 and vector width. That inversion was read as
# "not predictable from a detected const"; it is, just not from L3 or W.
# NOTE (2026-08-19): a direct-call A/B probe measured the interleaved arm FASTER on Zen4 at n=1e5
# and n=1e6 (49.7 vs 52.8 µs, 815 vs 928 µs), contradicting the gate-regime numbers above. Not acted on
# — the probe-regime rule says the in-situ gate measurement wins, and this knob's history is of probes
# picking arms the gate then rejects. Unresolved; re-measure IN plots.jl before touching the value.
@inline _at_axpy_band(hw) = _double_pumped(hw) ? 208 : 4
# (c4) Complex-axpy width past L2. The narrow arm is a fixed 32-BYTE step; the wide arm is always two
# registers' worth (2·_vwidth(Float64) Float64 lanes). On a memory-bound stream the wide vector only
# pays off if the machine can actually move it in one go, so narrow wins exactly when the REAL datapath
# is no wider than 32 B — `_datapath_bytes`, which already folds the double-pump fact in.
# MEASURED, 6 fresh processes per box (the duel is stable here, unlike the real-axpy pair):
#   Zen3  simd=32, dp=false → datapath 32 → narrow ... true  6/6 ✓
#   Zen4  simd=64, dp=true  → datapath 32 → narrow ... true  6/6 ✓
#   Zen5  simd=64, dp=false → datapath 64 → WIDE     ... UNMEASURED PREDICTION
# ⚠ Zen5 is the one arm this formula CHANGES and the one nobody has measured. It agrees with what
# simd_kernels.jl and test/Project.toml both already expect of a true-512-bit datapath ("a trim build
# for a true-512-bit datapath should re-pin it"), but expectation is not measurement — verify on
# Zen5 and demote this to a falsified-derivation literal if it disagrees.
# NOTE `_double_pumped` alone is NOT the criterion: it would say Zen3 wants the wide arm, and Zen3
# measures narrow 6/6. Only the datapath WIDTH separates the three correctly.
@inline _at_zaxpy_narrow(hw) = _datapath_bytes(hw) <= 32
# (c4b) Copy with half-vector stores past L1 (`_COPY_HALVES`). A KEYED LITERAL, NOT A DERIVATION: the
# gain is measured on Zen3 (table at `_COPY_HALVES`), no property of the store path that a detected
# const reports is known to produce it, and the key is the vector size because that is what sets the
# two store sizes compared. Every machine with 64-byte or 16-byte vectors keeps whole-vector stores;
# halves of a 64-byte vector are not measured.
# req8-ok: keyed literal, measured on Zen3 only
@inline _at_copy_halves(hw) = hw.simd == 32
# (c5) gemv-T route mode. ⚠ THIS IS A KEYED LITERAL, NOT A DERIVATION, AND IT IS LABELLED AS ONE.
# The label is CORRECT, and was re-confirmed the hard way on 2026-08-20: a `_wide_simd` "derivation"
# was written, argued from a loads-per-cache-line mechanism, and FALSIFIED by measurement before it
# shipped. Do not re-attempt a formula here without reading the table below.
#
# WHY NO FORMULA CAN WORK — the split lives at n=1024, where the two boxes are IDENTICAL in every
# detected const this code can see: same L2 (1 MiB), same L3 (16 MiB), same `_NVREG` (32), same SIMD
# width (64 B), same 8 MiB working set. They still want OPPOSITE arms, stably and by a wide margin.
# That is the textbook Measure-tier tell from the PDM ladder: the optimum INVERTS across µarchs and
# our own model mispredicts a box we HAVE.
#
# EVIDENCE (bench/probes/gemvt_route_window.jl — per-column ÷ blocked, same-process paired A/B through
# the REAL `gemv!` entry, `reps` matched to plots.jl's `_L2REP` so the regime IS the gate's, THREE
# INDEPENDENT PROCESSES per box, both freq-locked):
#              Zen4          Zen3               Zen5
#     n=512    1.113                    0.953/0.964/0.973        1.043/1.032/1.041
#              percol                   BLOCKED                  percol
#     n=1024   1.254/1.248/1.238        1.013/1.027/1.016        0.865/0.903/0.912
#              percol                   percol                   BLOCKED
#     n=2048   1.056/0.951/0.954        0.731/0.741/0.743        (1 proc: 1.117)
#              FLIPS between processes  blocked                  --
#     n=4096   0.683  blocked           --                       0.794  blocked
#
# EVERY PAIR OF BOXES DISAGREES AT SOME SIZE, and no detected const partitions them:
#   * NOT L1 — Zen4 and Zen3 BOTH have 32 KiB L1 and want OPPOSITE arms at n=512. This was the
#     last live derivation candidate (Zen4/Zen5 differ only in L1, so an L1 rule was arithmetically
#     possible); Zen3 kills it. Measured 2026-08-20, three processes, gate regime.
#   * NOT L2 (Zen3 0.5 MiB vs 1 MiB), NOT L3 (32 vs 16 MiB), NOT SIMD width — Zen4 and
#     Zen5 share width 64 and disagree at n=1024.
# So Zen4 -> 1, Zen5 -> 0 (must NOT take per-column at n=1024, ~10% there), Zen3 -> 0 (per-column loses
# 3-5% at n=512 and 26% at n=2048; it wins only ~1.9% at n=1024, which mode 1 cannot buy without the
# other two). `_double_pumped` encodes exactly that, and nothing more.
#
# ⚠ THE KNOB IS ALSO TOO COARSE, which the table makes obvious: the optimum is per-(box, SIZE), not
# per-box. A single 3-valued mode cannot express "per-column at 1024 only", so Zen3 leaves ~1.9% at
# n=1024 and Zen5 leaves ~3.9% at n=512 (task #160). Closing either needs a per-size route pin from
# `tune!()` — a knob-SHAPE change, not another predicate.
#
# ⚠ n=2048 IS NOT ADJUDICABLE AND MUST NOT BE ROUTED ON. A = 32 MiB = 2x L3; the gate cell re-measured
# 0.960/1.001/0.899/0.938/0.939 at ONE HEAD (11.3% spread) and the A/B verdict above flips sign between
# processes. The whole (NC x U) grid ties there too, including AOCL's own NC=8 x U=4. It is the
# `OncePerProcess` failure mode appearing as a SIZE rather than a knob. See
# kb/findings/pureblas-gate-repeatability-null-measurement.md.
#
# ⚠ TWO WEAKER INSTRUMENTS THAT HAVE ALREADY GIVEN WRONG ANSWERS HERE:
#  (1) an OP-LEVEL gate cannot settle a PER-SIZE routing question, because this op's gate is dominated
#      by the non-adjudicable n=2048 cell — that is how "mode 1 costs Zen5 2.0%" got read as evidence
#      about routing, and how a previous revision claimed mode 0 was "best at every measured size";
#  (2) a probe at reps=1 measures a COLD matrix while the gate runs `_L2REP(n)` reps on a warm one.
#      That difference ALONE inverted the n=2048 verdict (1.087 percol-wins -> 0.951 blocked-wins).
#
# KNOWN RESIDUAL, not a bug: n=512 wants per-column on BOTH boxes (+11% Zen4, +3.9% Zen5), but Zen5
# ships mode 0 and takes blocked there — leaving ~3.9% on a cell that gates at 0.993. No window over
# detected consts separates n=512 from n=1024 (2 vs 8 MiB, identical caches), so closing it wants a PIN
# from `tune!()`, not another predicate. Reported, not fixed: the Pin tier is the user's.
# DEFAULT 0, predicate DROPPED (2026-09-09). It was `_double_pumped(hw) ? 1 : 0`, i.e. mode 1 for Zen4.
# Two reasons it goes:
#  (1) The datapath fix would flip Zen5 (FP256) from 0 to 1 — and the notes above record mode 1
#      costing Zen5 2.0%. Keeping the predicate would ship a known regression on that box.
#  (2) Mode 1 was never actually shipping anywhere. Zen4's derivation said 1, but this machine pins
#      `gemvt_perscan = false` and `juliac/build.jl:123` pins it false for the trim build, so every
#      box already runs mode 0. The predicate's Zen4 win (+11% at n=512) is unrealised either way.
# The notes above are explicit that this is a PER-SIZE routing question that no window over detected
# consts can settle (n=512 vs n=1024 have identical caches), and that it wants a PIN from `tune!()`.
# `bench/calibrate.jl:125 calibrate_gemvt_window` already exists for exactly that. So: ship the arm that
# is correct on two of three boxes and unrealised on the third, and let the Pin tier recover Zen4's cell.
# PDM: Literal — falsified derivation; per-size routing belongs to `tune!()`, not a µarch predicate. | req8-ok
@inline _at_gemvt_perscan(hw) = 0
# STRASSEN threshold and the trmm side-R pack cut — both key on the REAL DATAPATH WIDTH, and both are
# derivations, not lookups. `_datapath_bytes` separates the fleet exactly: Zen3 is 32 B natively, Zen4
# double-pumps its 512-bit ops over a 256-bit path so it is ALSO 32 B, and only Zen5 is a native 64 B
# datapath. That is why Zen3 and Zen4 measure alike here and Zen5 does not — the split is silicon, not
# a per-box table.
#
# MECHANISM (req#8's narrowed clause: name it, map it 1:1 onto the predicate, give the fleet table):
# Strassen buys a FLOP CUT and pays in extra additions and memory passes. Doubling the datapath doubles
# per-cycle FMA throughput, so the base gemm kernel gets ~2x faster per cycle while the extra Strassen
# traffic does NOT — the flops-vs-traffic crossover moves DOWN, and the threshold must follow it down.
# Same argument for the trmm side-R cut: raising it AVOIDS the packed path for k in 512..1792, and
# packing is pure traffic that a wider datapath cannot accelerate.
#
# FLEET TABLE, freq-locked (boost off; Zen5 pinned 2000 MHz, 1980 achieved under load), every arm
# correctness-checked before timing, ratio vs the SHIPPED value (>1 = candidate faster):
#   strassen_min   n=256   n=512   n=1024  n=2048  n=4096
#     Zen5  256    1.0155  1.0756  1.0625  1.0565  1.0000    <- ADOPTED; no losing cell
#     Zen5  512    1.0005  1.0745  1.0626  1.0607  0.9995
#     Zen5  128    0.9464  1.0006  1.0676  1.0590  1.0005    <- loses 5.4% at n=256
#     Zen5  2048   1.0006  1.0009  0.9408  0.9366  0.9374    <- loses ~6% at large n
#     Zen3/Zen4    FLAT at every size (74-cell sweeps on both boxes) => keep 1024
#   Reproduced in FOUR Zen5 runs (2 unlocked + 2 locked); locked agrees with unlocked to ~0.5%, which
#   also confirms the paired per-round ratio in Measure.ab is clock-invariant by construction.
#
#   trmm_rpack     n=256   n=512   n=1024  n=2048
#     Zen5  1792   1.0011  1.0813  1.0703  0.9975    <- ADOPTED
#     Zen5  896    1.0003  1.0806  1.0001  0.9986    <- helps n=512 only
#     Zen5  224    0.8854  1.0000  0.9996  0.9981    <- loses 11.5% at n=256
#     Zen3/Zen4    FLAT => keep 448
# CAVEAT, stated because it cannot be gate-verified: `trmm_rpack` drives `_trmm_right!`, and
# bench/plots.jl has NO real trmmR row (it benchmarks trmm side-L, trsm side-L, trsmR, and complex
# ztrmmR). This knob is probe-measured only; the gate is blind to it. Coverage gap filed separately.
# gemv-N m-inner panel: pays only while the FMA units, not the loads, are the bottleneck. m-inner
# sweeps columns inner and needs ~NP concurrent STRIDED A-streams, which the prefetcher cannot sustain;
# on a 32 B datapath the register reuse still wins, on a native 64 B path the loads dominate and it
# does not. Same predicate as the two above, same reason: it IS the datapath.
# Measured on all three boxes freq-locked and verified (see blas2/level2.jl for the table):
#   datapath 32 (Zen3, Zen4-double-pumped) -> m-inner WINS  (gate 0.925 vs 0.901; 0.969 vs 0.953)
#   datapath 64 (Zen5 native)              -> m-inner LOSES (n=512 0.916, n=1024 0.964)
# potrf uplo='U' tiny-n DIRECT cutoff. The direct path keeps the upper triangle's columns live in
# vector registers while factoring, so the register FILE sets how large n can get before it spills and
# the blocked path wins. Hence `_NVREG`, not width or cache: it is a register-capacity crossover.
# Measured with bench/calibrate.jl (stabilise + per-arm anchor + 8 rounds + `decide` requiring a CI
# excluding 1.0 AND a 2% margin), each box freq-locked and verified, ratio vs the shipped 12:
#   Zen3  nvreg=16  ->  8 0.990 | 16 0.988 | 20 0.946 | 24 0.860   => 12 (20 costs 5.4%)
#   Zen4  nvreg=32  ->  8 0.979 | 16 1.004 | 20 1.068 | 24 1.016   => 20 (+6.8%)
#   Zen5  nvreg=32  ->  8 0.982 | 16 1.002 | 20 1.082 | 24 1.001   => 20 (+8.2%)
# Both 32-register boxes resolve 20 with a CI excluding 1.0; the 16-register box resolves 12 and would
# LOSE 5.4% at 20 — so a flat 20 was not shippable and this is not a two-point fit.
#
# This knob's duel was DELETED in August as unresolvable ("20 / 16 / 18 / 12 — four different cutoffs
# from one binary"). It was not unresolvable; the duel predated stabilise/anchor/decide.
@inline _at_potrf_udirect(hw) = hw.nvreg >= 32 ? 20 : 12

@inline _at_gemvn_minner(hw) = _datapath_bytes(hw) < 64

# FALSIFIED PREDICATE, now a fleet-evidenced literal (2026-09-09). This was
# `_datapath_bytes(hw) >= 64 ? 256 : 1024`, justified as "Zen3 and Zen4 measured FLAT while Zen5 wants
# very different values". That reasoning died with the datapath fix: the box that supplied the "Zen5
# native-512" optimum is Zen5, which reads FP256 — a 32 B datapath, the SAME side as Zen3/Zen4.
# So the real fleet evidence is: FLAT on two boxes (zen3, zen4 — see test/autotune_tests.jl), and 256
# WINS on the third (freq-locked, 4 runs, 1.0155/1.0756/1.0625/1.0565/1.0000 at n=256..4096, no losing
# cell). A value that is flat on two machines and wins on the third is a LITERAL with fleet evidence,
# not a derivation — and keeping the predicate would now flip Zen5 to 1024, the arm it measured
# as WORSE. The mechanism prose was backwards on its face too: cheaper FMAs make Strassen's
# flops-for-adds trade LESS attractive, not more.
# PDM: Literal — falsified derivation, fleet table above. | req8-ok: flat on 2 boxes, measured win on the 3rd
#
# This is the SERIAL flop-cut floor, and it is consulted at level 1 only by callers whose sole
# alternative to the recursion is serial (`_STR_LVL1`, gemm.jl). `gemm!` and `_symm!` hold level 1 to
# the leaf-width floor `2 * _STRASSEN_BASE` instead (`_STR_FLOOR`), because they have a classical
# threaded route that a ragged level-1 leaf split would forfeit. Raising THIS value to reach that
# effect was measured and rejected: it doubles `_trmm_split_L!`'s split floor and takes trmm's
# threaded 2048 / 2100 / 4096 cells on Zen4 from 0.482 / 0.515 / 0.620 to 0.170 / 0.170 / 0.279.
@inline _at_strassen_min(hw) = 256
# FALSIFIED PREDICATE, now a fleet-evidenced literal — same story as `_at_strassen_min` directly above.
# Was `_datapath_bytes(hw) >= 64 ? 1792 : 448`. FLAT on zen3/zen4; 1792 measured on Zen5
# (2 locked runs: 1.0011/1.0813/1.0703 at n=256/512/1024) — and Zen5 is a 32 B datapath, so the
# predicate would now hand it 448, the arm it measured as worse.
# PDM: Literal — falsified derivation, fleet table above. | req8-ok: flat on 2 boxes, measured win on the 3rd
@inline _at_trmm_rpack(hw) = 1792
# (c5b) The two BOUNDS of the per-column window, made pinnable 2026-08-21. They were hardcoded as
# `_L2_BYTES` and `_L1_BYTES ÷ 2` inside the predicate; the defaults below are those same two values,
# so an unpinned build routes IDENTICALLY — this is a knob-SHAPE change, not a behaviour change.
#
# WHY: the measured optimum is per-(box, SIZE), and a 3-valued mode cannot express it (see (c5)). With
# the bounds exposed, the window `A > AMIN && x <= XMAX` CAN express every measured optimum:
#     box          needs                       vs default (A > L2, x <= L1/2)
#     Zen4         AMIN=1 MiB,  XMAX=16 KiB   IS the default — already optimal, nothing to pin
#     Zen3         AMIN=2 MiB,  XMAX=8 KiB    AMIN raised (excludes n=512), XMAX halved (excludes 2048)
#     Zen5         AMIN=1 MiB,  XMAX=4 KiB    XMAX quartered (percol at n=512 only)
# Those two rows are worth ~1.9% (Zen3 n=1024) and ~3.9% (Zen5 n=512, on a cell that gates 0.988).
# They also need `gemvt_perscan = 1`, since both boxes ship mode 0.
#
# ⚠ THE VALUES ABOVE ARE NOT PINNED HERE AND MUST NOT BE. The Pin tier is the user's; `tune!()` is the
# route. They are recorded so the tuner has a derived candidate set to search rather than a blind one.
@inline _at_gemvt_percol_amin(hw) = hw.l2
@inline _at_gemvt_percol_xmax(hw) = hw.l1 ÷ 2
# (c6) Banded-Cholesky panel widths. THE FLEET SPLITS BY VECTOR WIDTH, not by µarch:
# resolved 6 fresh processes on each of three boxes (2026-08-19), Zen4 and Zen5
# agree on every row below and Zen3 differs on every one — and what Zen4/Zen5 share
# is simd=64, while `_double_pumped` SEPARATES them. Width is also the physically right unit here: a
# panel width is counted in vector registers. Two independent AVX-512 boxes agreeing is what makes this
# a criterion rather than the two-point fit that `zaxpy_narrow` and `ger_np` both punished today.
#            knob             Zen4      Zen5         Zen3
#   pbtrf_nb      F32           8          8            16
#   pbtrf_nb      C32/C64      32         32            24
#   pbtrf_nb_small F32         16         16             8      (= exactly _lanes(hw, Float32))
#   pbtrf_nb_small F64          8          8            16
# Only rows stable in ALL SIX processes on ALL THREE boxes are here; the rest keep their duel.
@inline _wide_simd(hw) = hw.simd >= 64
@inline _at_pbtrf_nb(hw, ::Type{Float32}) = _wide_simd(hw) ? 8 : 16
@inline _at_pbtrf_nb(hw, ::Type{ComplexF32}) = _wide_simd(hw) ? 32 : 24
@inline _at_pbtrf_nb(hw, ::Type{ComplexF64}) = _wide_simd(hw) ? 32 : 24
# F32 is a real formula, not a table: one vector of lanes per panel step, reproduced on all three boxes.
@inline _at_pbtrf_nbs(hw, ::Type{Float32}) = _lanes(hw, Float32)
@inline _at_pbtrf_nbs(hw, ::Type{Float64}) = _wide_simd(hw) ? 8 : 16
# (c7) Banded-LU crossovers and the bidiagonalisation panel — same vector-width
# criterion as (c6), same three-box evidence. Rows marked MODAL had one box flip; its 5-of-6 value is
# used and named, so nobody has to re-derive where the number came from.
#          knob                   Zen4      Zen5         Zen3
#   gbtrf_cross  F32               48         48          64
#   gbtrf_cross  F64               32         32          64  MODAL (64,64,48,64,64,64)
#   gbtrf_cross  C64                8          8          16
#   brd_nb                          4          4           8      (= exactly 32 ÷ _lanes(hw, Float64))
# NOT converted, deliberately: gbtrf_cross C32 is a true 3-3 TIE on Zen4 (16,16,8,16,8,8) — not a
# modal.
@inline _at_gbtrf_cross(hw, ::Type{Float32}) = _wide_simd(hw) ? 48 : 64
@inline _at_gbtrf_cross(hw, ::Type{Float64}) = _wide_simd(hw) ? 32 : 64
@inline _at_gbtrf_cross(hw, ::Type{ComplexF64}) = _wide_simd(hw) ? 8 : 16

# (c8) The last two convertible rows. WEAKER EVIDENCE THAN EVERYTHING ABOVE — labelled, not hidden.
# gbtrf_cross C32: Zen4 is a true 3-3 TIE across 6 processes (16,16,8,16,8,8) while Zen5
# and Zen3 are both stably 16. So 16 does not overrule any box's stable measurement — it resolves a
# coin flip in favour of what the other two agree on, and 16 is one of the two values the tied box
# itself returns. Note this row does NOT follow the width split its C64 sibling does (8 / 16); the
# AVX-512 boxes disagree with each other here, which is exactly why it is a literal and not a formula.
@inline _at_gbtrf_cross(hw, ::Type{ComplexF32}) = 16

# (c9) The banded-Cholesky kernel switches of a machine that `tune!()` has not measured. They match the
# machines in the table; elsewhere they are a starting point, and `tune!()` replaces them.
#          knob                   Zen4      Zen5         Zen3      (6 processes each)
#   pbtrf_cross  F32               32         32          40  MODAL (40,40,32,40,40,40)
#   pbtrf_cross  F64               32         32          36  modes of 5, 4 and 4 processes
#   pbtrf_cross  C32               24 MODAL   24          16      (24,24,24,24,24,16)
#   pbtrf_cross  C64               16                     16
#   pbtrf_ucross F32/C32          256        256         128      (= exactly hw.l2 ÷ 4096)
#   pbtrf_ucross F64              256        256         192  MODAL (192x4, 256, 192)
# C64 `ucross` moves between 176 and 256 from process to process, where the two kernels tie, so it
# follows the F32/C32 formula. F64 does not follow that formula: Zen3 measures 192 where it gives 128.
@inline _at_pbtrf_cross(hw, ::Type{Float32}) = _wide_simd(hw) ? 32 : 40
@inline _at_pbtrf_cross(hw, ::Type{Float64}) = _wide_simd(hw) ? 32 : 36
@inline _at_pbtrf_cross(hw, ::Type{ComplexF32}) = _wide_simd(hw) ? 24 : 16
@inline _at_pbtrf_cross(hw, ::Type{ComplexF64}) = 16
@inline _at_pbtrf_ucross(hw) = hw.l2 ÷ 4096
@inline _at_pbtrf_ucross(hw, ::Type) = _at_pbtrf_ucross(hw)
@inline _at_pbtrf_ucross(hw, ::Type{Float64}) = _wide_simd(hw) ? 256 : 192
# (d)Complex-Cholesky tuning. cpotf2 base row-unroll: line-rate match — unroll until one step consumes a
# 64B cache line at datapath width (native-512 → 1 op, MR=1; double-pump/AVX2 32B → MR=2). base/nbmax:
# implementation crossovers (fleet-measured cache-independent, width-dominant) → affine in W (width-
# independent overhead floor + per-lane slope): base 32+4W (48/64), nbmax 64+16W (128/192).
# A-row block for the ACTUAL local kc + element type (joint residency mc·kc·sizeof ≤ 30%·L2). The single
# authority for mc across ALL gemm/L3 sites (real & complex) — a standalone `_MC` const would bake the
# canonical kc + Float64, so it under-blocks small-kc callers (potrf's trailing gemm at kc=nb) AND mis-sizes
# complex (16 B/elt vs 8). Recomputes from the local kc/T; capped at `cap` (=cld(dim,mr)*mr), rounded to the
# local mr — so real (mr=_MR·W) and complex (mr=_CMR·W) sites each round correctly. req#8.
@inline _at_mc_kc(hw, ::Type{T}, kc::Int, mr::Int, cap::Int) where {T} =
    min(max(mr, (((((hw.l2 * 3) ÷ 10) ÷ (kc * sizeof(T))) ÷ mr) * mr)), cap)
@inline _at_cpotf2_mr(hw) = max(1, 64 ÷ _datapath_bytes(hw))
@inline _at_cpotrf_base(hw) = 32 + 4 * _lanes(hw, Float64)
@inline _at_cpotrf_nbmax(hw) = 64 + 16 * _lanes(hw, Float64)

# (f) Pack crossovers for gemm/syrk/syr2k (req#8). Above `n`, a single-pass PACKED kernel is used; at/below,
# the cheaper "re-stream the operand directly from cache" path (unpacked microkernel for gemm, recursion for
# rank-k). Criterion: REGISTER CAPACITY, not cache residency. The fleet's measured Zen4 crossover (448) puts
# one square operand at 448²·8 = 1.6 MB ≫ 1 MB L2 — the re-stream path demonstrably wins while only L3-
# resident, which FALSIFIES an L2-residency law (a `sqrt(L2)·W²` fit only appeared to work because on this
# fleet the small-L2 box is also the narrow-W box: L2 and W are collinear). The re-stream path wins while the
# microkernel's accumulator working set stays register-bound; it loses once the packed kernel's contiguous
# reuse amortizes. Base quantity = the FP register file's accumulator capacity in elements:
#   _acc_cap = (nvreg − 4)·W,  where 4 = the k-step's operand registers (MR A-loads + 1 B-broadcast; the same
#   budget `_at_gemm_mr` reserves — Zen3's 3×4 tile uses all 16 regs: 12 acc + 3 A + 1 B). Op multiples are
#   machine-INDEPENDENT op-shape calibration (like `_l1_block`'s ½, `_at_gemm_mc`'s 3/10): gemm pays 2 passes
#   (read+write) to pack → ×2; rank-k's re-stream alternative is recursion (2×-flop diagonal + split overhead)
#   so it packs slightly earlier → ×7/4. Reproduces Zen3 (nvreg16,W4): gemm 96 (measured tie-band 80–112),
#   rank-k 84 (routes n=80→recursion, 96→packed). req#8.
# PATH-DEPENDENT crossover (the ×7/4·acc_cap form was calibrated for the AVX2 MULTI-pack `_trgemm_packed!`,
# whose double-A-pack keeps the recursion competitive to ~84). AVX-512 uses the UNIFIED single-pack
# `_trgemm_packed_u!` (half the pack traffic, 8 well-fed accumulators, mirror `_unified_ok`: W≥8 && W==NR),
# whose real crossover is ≈W — the recursion's 2×-flop diagonal waste + per-call overhead loses from ≈W up.
# The 392 the old formula gave on AVX-512 (mis)routed all n≤256 to the recursion → the syrk n=128 gate miss
# (Zen5 0.88 / Zen4 0.91); packed is +14% there (→~1.04). Fleet-validated: AVX-512 → W, Zen3 AVX2 → 84.
@inline _acc_cap(hw, ::Type{T} = Float64) where {T} = (hw.nvreg - 4) * _lanes(hw, T)
@inline _at_gemm_unpack_max(hw, ::Type{T} = Float64) where {T} = 2 * _acc_cap(hw, T)
@inline function _at_rank_k_pack_cut(hw, ::Type{T} = Float64) where {T}
    W = _lanes(hw, T)
    return (W >= 8 && W == _at_gemm_nr(hw, T)) ? W : (7 * _acc_cap(hw, T)) >> 2   # unified single-pack vs AVX2 multi-pack
end
# ONE PRODUCT vs TWO — why syrk does NOT share the cut above on the multi-pack path.
#
# The ×7/4·acc_cap form was calibrated for syr2k's shape and then reused for syrk on the stated grounds
# that both are "the same REGISTER-capacity criterion". Measured on Zen3 2026-08-28 (full-arms, boost
# locked, PB/AOCL, 8 rounds, ABBA-rotated), forcing each op's cut to route n either way:
#
#         n=8            n=32           n=50
#   syrk    rec 10.42     rec 1.114      rec 0.837      <- packed WINS from n=32 (+14.9%, +5.0%)
#           pack 10.07    pack 1.280     pack 0.879
#   syr2k   rec 38.5      rec 3.74       rec 2.00       <- recursion WINS everywhere (+47%, +28%, +24%)
#           pack 26.2     pack 2.93      pack 1.62
#
# Opposite crossovers, so no single cut is right for both: the shipped 84 costs syrk 5-15% at n=32/50,
# and lowering it to fix that would have cost syr2k 24-28% — a regression nothing would have caught,
# because syrk is the op with the visible gate miss and syr2k passes.
#
# The mechanism is the operand COUNT, not the register budget. syr2k's fused kernel packs BOTH A and B
# per block where syrk packs A alone, so syr2k pays ~2x the pack traffic against the same 2x-flop
# diagonal waste in the recursion, and needs many more rows before packing amortizes. That is the same
# asymmetry `kb/findings/pureblas-l3-syrk-syr2k-symm.md` records when it explains why syr2k "sits ~7%
# below parity while syrk (one product) mostly gates".
#
# So syrk's multi-pack crossover is 2W: the unified path's is W (validated fleet-wide, the 392->W fix),
# and multi-pack packs A twice for the same work, so amortization needs about twice the rows. On Zen3
# that is 8, which routes n=8 to the recursion (correct: it wins there by 3.5%) and n>=32 to packed.
# HONEST LIMIT: the benchmark's L3 size list jumps 8 -> 32, so the crossover is bracketed to (8, 32] and
# NOT pinned inside it. Every value in [8,31] routes the measured sizes identically; 2W is chosen for the
# mechanism above, not fitted to a size that was measured. n in 9..31 is an extrapolation.
@inline function _at_syrk_pack_cut(hw, ::Type{T} = Float64) where {T}
    W = _lanes(hw, T)
    return (W >= 8 && W == _at_gemm_nr(hw, T)) ? W : 2 * W   # unified single-pack vs AVX2 multi-pack
end

# ── PDM "Measure" tier: the estimator ───────────────────────────────────────────────────────────────
# Measure-tier knobs run a real timing loop ON THE HOST, once per process, to pick a kernel variant or a
# block size (zaxpy narrow-vs-wide, ger stream count, pstrf batched swap, gebrd nb, …). Those harnesses
# cannot use Chairmarks — PureBLAS must not depend on it and must stay trim-safe — so `time_ns` is
# unavoidable here, and this is the ONLY place in the package permitted to touch a clock.
#
# THE ESTIMATOR IS STILL THE MEDIAN. Until 2026-08-05 every one of these harnesses reduced with
# `min(t, time_ns() - s)` over 3-5 samples. `min` is optimistic AND tail-blind: it reports the luckiest
# window and is blind to exactly the tail behaviour that separates two kernels on real data. That is the
# same estimator that ranked an iamax unroll backwards and cost a day — except a probe only misleads the
# person reading it, whereas THIS selects the code that ships, on every machine PureBLAS runs on, and
# `test/estimator_lint.jl` could not see it (it scanned bench/ only; it now scans src/ too).
#
# A/B INTERLEAVED, so drift between the two candidates is common-mode rather than assigned to whichever
# ran second, and the first (cold) round is discarded.
"""
    _tune_ab(fa, fb; reps=5) -> (ta, tb)

Median elapsed ns for two candidate implementations, measured alternately. Returns medians, never minima.
`reps` is the number of TIMED rounds; one untimed warmup round runs first.
"""
function _tune_ab(fa::FA, fb::FB; reps::Int = 5) where {FA, FB}
    ta = Vector{UInt64}(undef, reps)
    tb = Vector{UInt64}(undef, reps)
    fa(); fb()                                     # warmup, untimed (first touch + any JIT)
    for r in 1:reps
        s = time_ns(); fa(); ta[r] = time_ns() - s
        s = time_ns(); fb(); tb[r] = time_ns() - s
    end
    sort!(ta); sort!(tb)
    m = (reps + 1) ÷ 2
    return (ta[m], tb[m])
end

"""
    _tune_one(f; reps=9) -> t

Median elapsed ns for a single candidate (for sweeps over a candidate SET, where each candidate is timed
in its own call). Same estimator rule as `_tune_ab`.
"""
function _tune_one(f::F; reps::Int = 9) where {F}
    ts = Vector{UInt64}(undef, reps)
    f()                                            # warmup, untimed
    for r in 1:reps
        s = time_ns(); f(); ts[r] = time_ns() - s
    end
    sort!(ts)
    return ts[(reps + 1) ÷ 2]
end

"""
    _tune_better(t, best) -> Bool

Should a candidate at time `t` displace the incumbent at `best`? Only if it wins by a MARGIN.

WHY A MARGIN AND NOT `<`. A plain `t < best` switches on noise: when two candidates are within the
probe's resolution the winner is whichever got the luckier window, so the pick changes from process to
process — and since these knobs select a SHIPPED kernel, the emitted code then varies run to run.
MEASURED on Zen5, 2026-08-05: two fresh processes of the SAME binary resolved the axpy
DRAM knob to 208 and to 4. That is not a tuning result, it is a coin flip that changes what executes, and
it feeds straight back into the run-to-run variance that makes that box hard to measure at all.
5% is above the probes' resolution on every fleet box and far below the gaps worth switching for (the
phase body won Zen4 by ~11% at n=1e6). Ties therefore go to the INCUMBENT, which is the derived default.
"""
@inline _tune_better(t::UInt64, best::UInt64) = t * 100 < best * 95

# ROUND COUNT IS DERIVED, NOT PICKED. There is exactly ONE free choice in this whole rule and it is
# `_TUNE_ALPHA` below; everything else follows by arithmetic from it.
#
# `_tune_wins_it` demands `rounds-1` wins, so at a GENUINE TIE one duel displaces with probability
# `(rounds+1)/2^rounds` — that is exact, a property of the rule alone, and needs no assumption about
# any machine. A sweep runs one duel PER CANDIDATE, so what governs whether a knob is stable is the
# FAMILY-WISE rate `ncand·(rounds+1)/2^rounds`. Solve that for `rounds` and the constant disappears.
#
# Measured consequence of getting this wrong (2026-08-06, Zen4, one knob per fresh process, 5
# rounds throughout): `cgemvn_nc_big` (2 candidates) and `ger_np` (3) came out STABLE while `axpy_band`
# (6) and `axpy_dram` (4) still flipped. The instability tracked CANDIDATE COUNT — the signature of a
# multiple-comparisons error, not of a noisy machine, and the reason a single global round count was
# the wrong shape for this knob in the first place.
#
# WHY THIS IS NOT THE 5% MARGIN IN NEW CLOTHES. That margin was an empirical CLAIM about hardware
# ("5% is above the probes' resolution on every fleet box") — unverified, and measurement later put the
# real figure anywhere from 0.02% to 6.5% on ONE box. `_TUNE_ALPHA` claims nothing about hardware. It
# is a stated risk budget: how often we are willing to let a library load ship a different kernel than
# the last one WHEN THE CANDIDATES ARE GENUINELY TIED — in which case the two kernels are equivalent by
# construction and the cost of the flip is bounded by δ. Spread over the ~13 Measure knobs in the tree,
# 5% library-wide is ~0.4% per knob. Raise or lower it as a product decision; the rounds follow.
"""
    _force_knob(name) -> Int      # -1 when unset

`PUREBLAS_FORCE_<name>` overrides what a Measure-tier resolver returns, for ONE process, without
editing source or setting a Preference. Purely a MEASUREMENT INSTRUMENT — nothing ships reading it.

WHY IT EXISTS. Settling "is the tuner picking the wrong arm?" requires running the arm through the
REAL entry path and reading `bench/plots.jl`, because a standalone probe can rank the arms backwards
(see the falsification block in `simd_kernels.jl`: a probe put phase-narrow 8-13% ahead at axpy n=1e6
while forcing it moved the gate 0.962 -> 0.921). Before this, forcing an arm meant one of:
  - a Preference — but `bench/plots.jl` runs under `--project=bench`, which does NOT see the root
    `LocalPreferences.toml`. Verified: the same key read 108 under `--project=.` and 4 under
    `--project=bench`. Two full gate runs were spent producing the same configuration twice before the
    `tune=` stamp exposed it.
  - editing source and reverting — which works, and is one forgotten `git checkout` from a fake result.
An env var is per-process, cannot outlive the run, and is invisible to a run that does not set it.

SELF-DOCUMENTING BY CONSTRUCTION: `_tunestamp()` reads the RESOLVED values, so a forced run stamps its
forcing into the cache header. A forced cache can never be mistaken for a measured one.

Reading `ENV` here is trim-safe by placement, not by luck: every call site sits inside the
`@static if isnothing(<pref>)` branch that a pinned/trim build does not compile at all.
"""
# ── A/B override hooks for the knobs converted off the Measure tier (2026-08-19) ────────────────────
# WHY THESE EXIST. Retiring the OncePerProcess duels also removed the only cheap way to test an
# alternative arm: with the value baked into a derivation, answering "is 32 really better than 36 here?"
# costs a source edit + commit + push + fleet_sync. That was paid twice in one day on `axpy_band`, and it
# is why several converted values are still UNVERIFIED — notably the modal-derived ones, where a 5-of-6
# majority was taken from a duel that was itself flipping. A force hook makes that
# `PUREBLAS_FORCE_<knob>=<v> julia --project=bench bench/plots.jl bench op=<op> arms=pb`, ~10 minutes.
#
# SENTINEL -1 = not forced ⇒ the derived value stands. Read ONCE from `_init_force_knobs!` (called by
# __init__), never per call: an ENV read in a BLAS hot path is itself a regression — measured, the
# gemv-T m-unroll instrument cost Zen5 gemvT n=64 0.959 -> 0.767 with the VALUE unchanged.
#
# ALWAYS COMPILED, the trimmed shared library included: every `_fh_<knob>()` accessor reads its
# `_FKR_<knob>` Ref unconditionally, so the Refs cannot be switched off without the accessors.
const _FK_NAMES = (
    "gbtrf_cmult", "bt_nb", "cgemm_3m_kmin", "cgemm_3m_max", "cgemm_3m_min", "cgemm_tiny", "csyr2k_pack_cut", "csyrk_3m_min", "csyrk_pack_cut", "csyrk_pack_cut_t", "ctrmm_pack_min", "ctrsm_direct_max", "ctrsm_ncut", "ctrsm_rec_l", "qr_nb_c", "strassen_maxdepth", "strassen_min", "syrk_dbase", "syrk_pack_cut", "syr2k_pack_cut", "syrk_unified_max", "potrf_unative_min", "tri_c_t_unb", "tri_t_unb", "trmm_ddirect", "trmm_rkc", "trmm_rpack", "trsm_narrow_max", "zhemv_pf_tiles", "trsm_base", "trsm_ncut", "trsm_ncut_r", "trsm_dbase", "trsm_r_fuse", "trmm_rpanel", "trtri_base", "syrk_base",
    "ger_panel_np", "brd_nb", "brd_unb", "potrf_upper_direct_max", "sytrf_cmult", "gbtrf_cross",
    "pbtrf_nb", "pbtrf_nb_small", "pbtrf_cross_kd", "pbtrf_u_native_kd",
    "axpy_unroll", "axpy_dram", "zaxpy_narrow", "gemvt_perscan", "gemm_split_max",
    "gemvn_rb", "gemvn_mb", "cger_cold_den", "strassen_nopad", "strassen_base",
    "geqp3_blk_area",
)
# One NAMED const Ref per knob, so a knob read is a const-resolved Ref load — never a keyed lookup.
#
# This block used to be a `Dict{String,Ref}` read through `_fk(name) = _FK[name][]`, and its own
# comment claimed "the hot path only ever reads the Ref it captured" — which the implementation did
# NOT do: every call hashed a String. It went unnoticed while the hooks sat on cold paths; wiring 28
# more (this campaign) put it inside hemm/L3 and StrictMode's @owned check caught it immediately:
# "hot path resolves a runtime AbstractDict lookup (owned-scratch/GKH violation): give the type a
# const-dispatched accessor instead of a runtime keyed lookup." That is the GKH ownership rule.
#
# `_FK` survives as a name => the SAME Ref map, because __init__ and the probes want to reach a knob
# by string. Only the hot accessors changed: they now read `_FKR_<knob>[]` directly.
for _n in _FK_NAMES
    @eval const $(Symbol("_FKR_", _n)) = Ref(-1)
end
const _FK = Dict{String, Base.RefValue{Int}}(
    n => getfield(@__MODULE__, Symbol("_FKR_", n)) for n in _FK_NAMES
)
# Keyed reader — for __init__ and probes ONLY. Never call it from a kernel: it is the very lookup
# the named Refs exist to avoid.
@inline _fk(name::String) = _FK[name][]

# ── Values measured on this host ────────────────────────────────────────────────────────────────────
# No formula over the detected consts places a few switches, and a wrong value can cost a multiple of
# the run time. `tune!()` measures them and keeps the results in a per-host store (tune.jl), which
# `__init__` reads into the Refs below; -1 means "not measured on this host", and the built-in value
# then applies. Each knob holds one value per element type; a knob that is not per type keeps the same
# value in all four slots.
const _TUNE_ELTYPES = (Float32, Float64, ComplexF32, ComplexF64)
const _TUNE_STORE = (
    pbtrf_cross_kd = ntuple(_ -> Ref(-1), 4),
    pbtrf_u_native_kd = ntuple(_ -> Ref(-1), 4),
    geqp3_blk_area = ntuple(_ -> Ref(-1), 4),
)

"""
    _tune_pin(pref, T, key) -> Union{Nothing, Int}

The value a Preference pins for element type `T`. `pref` is what `@load_preference(key, nothing)`
returned: `nothing` (not pinned), an integer (every type), or a table from element-type name to
integer (`{Float32 = 32, ComplexF64 = 24}`), which pins only the types it names.
"""
function _tune_pin(pref, ::Type{T}, key::String) where {T}
    isnothing(pref) && return nothing
    pref isa Integer && return Int(pref)
    names = string.(_TUNE_ELTYPES)
    pref isa AbstractDict && all(in(names), keys(pref)) && all(v -> v isa Integer, values(pref)) ||
        error("PureBLAS: preference `$key` must be an integer or a table of integers keyed by $(join(names, ',')); got $(repr(pref))")
    v = get(pref, string(T), nothing)
    return isnothing(v) ? nothing : Int(v)
end

# What a knob resolves to: the `PUREBLAS_FORCE_<knob>` instrument, then the Preference pin, then the
# value measured on this host, then the fallback.
@inline _tune_value(force::Int, pin::Int, stored::Int, fallback::Int) = force >= 0 ? force : pin
@inline _tune_value(force::Int, ::Nothing, stored::Int, fallback::Int) =
    force >= 0 ? force : stored >= 0 ? stored : fallback

@inline function _force_knob(name::String)::Int
    v = get(ENV, "PUREBLAS_FORCE_" * name, "")
    isempty(v) && return -1
    x = tryparse(Int, v)
    return isnothing(x) ? -1 : x
end

const _TUNE_ALPHA = 0.05                    # library-wide P(ANY knob flips at a tie), the one dial

"""
    _tune_rounds(ncand) -> Int

Rounds needed so that `ncand` duels together risk at most `_TUNE_ALPHA/_TUNE_NKNOBS` of a spurious
displacement at a tie. Pure, integer, evaluated at the call site — so a sweep with 2 candidates does
not pay for a sweep with 6, and adding a candidate automatically buys the rounds it costs.
`_TUNE_NKNOBS`, the Bonferroni denominator, is counted from the knob list in tune.jl.
"""
@inline function _tune_rounds(ncand::Int)
    budget = _TUNE_ALPHA / _TUNE_NKNOBS
    r = 5
    while r < 25 && ncand * (r + 1) / 2.0^r > budget
        r += 1
    end
    return r
end

"""
    _tune_duel(fa, fb; rounds=_TUNE_ROUNDS, reps=5, δ=2) -> Int

How many of `rounds` the candidate `fb` beats the incumbent `fa`. Feed to [`_tune_wins_it`](@ref).
Each round reduces BOTH arms with the MEDIAN of `reps` timings, then records ONE bit: who won. Arm
order alternates per round (ABBA). One untimed warmup of each runs first.

WHY THIS REPLACES A MARGIN ON TWO MEDIANS. The old rule compared one median against one median and
demanded a fixed 5% win. Measured 2026-08-06 (Zen4, freq-locked, quiet): the complex gemvN NC
pair differs by a stable ~3-4%, which sits just under that threshold, so NOISE decided whether it
cleared — four fresh processes of the same binary resolved the knob to 8, 12, 8, 8. The threshold did
not prevent the coin flip, it *caused* it, by putting the decision boundary inside the noise band.

Counting round wins instead is distribution-free and self-calibrating: the evidence required scales
with the machine's own noise without ever estimating a noise floor. On a quiet shape a reproducible
3% win takes every round; on a noisy one it takes about half, and the supermajority refuses. Measured
separation for that same pair, in the tuner's own regime — null (an arm against ITSELF) 2/5, power
5/5. The margin could not resolve what this resolves cleanly.

⚠ THE ORDER OF OPERATIONS IS THE WHOLE TRICK, and getting it backwards is why an earlier attempt
failed. A sign test whose per-round statistic is a SINGLE timing makes every round a coin flip, and
null then overlaps power at every number of rounds (measured: null up to 7/15 against power 4/15).
AGGREGATE FIRST — median within a round — THEN count signs across rounds. Reducing twice is the point,
not redundancy: the median kills within-round outliers, the sign count kills between-round drift and
mode-hops.

`δ` is a REGRET bound in percent — "do not churn the shipped kernel for less than this" — machine
independent POLICY, not a noise estimate. That separation is the correction: the old 5% did both jobs
and only the policy half was ever legitimately a constant.

Cost is `rounds*reps*2` timings (~50 at the defaults) — tens of ms once per process, so this stays a
load-time self-tune and needs no pin and no persisted calibration.
"""
function _tune_duel(
        fa::FA, fb::FB; rounds::Int = _TUNE_ROUNDS, reps::Int = 5, δ::Int = 2,
        refresh::RF = nothing
    ) where {FA, FB, RF}
    fa(); fb()                                     # warmup, untimed (first touch + any JIT)
    wins = 0
    need = rounds - 1                              # the supermajority `_tune_wins_it` will demand
    # ⚠ TWO DIFFERENT QUESTIONS, AND δ ANSWERS ONLY THE SECOND. "Is the candidate faster?" is EVIDENCE
    # and is settled by the sign count. "Is it faster by enough to be worth changing the shipped
    # kernel?" is POLICY and is settled by δ. Testing δ inside each round conflates them, and that
    # conflation rejected a real win: measured 2026-08-07 on Zen4, freq-locked and quiet, the
    # axpy DRAM candidate 208 beats the incumbent by 5.6% pooled, but its PER-ROUND ratios ran
    # 1.015 1.004 1.116 1.100 — two rounds under 2%, so a per-round δ=2 scored them as losses and the
    # supermajority then refused a candidate that is 5.6% faster. Six fresh processes all resolved to
    # the incumbent while a controlled gate-regime A/B put the candidate 3.9-10.2% ahead.
    #
    # It also disagreed with the α this test claims. `_tune_rounds` derives `rounds` from
    # `(r+1)/2^r` = P(≥ r-1 wins of r | fair coin) — the null of a PURE sign test. δ inside the round
    # makes the realized test stricter than the α it advertises, so the false-NEGATIVE rate was
    # uncontrolled and unmeasured while the false-positive rate was over-bought.
    #
    # So: sign count at δ=0 (matches the derivation exactly), and the regret bound applied ONCE to the
    # POOLED effect. Both protections the docstring argues for survive; each is now applied at the
    # level it belongs to.
    ratios = Vector{Float64}(undef, rounds)        # per-round ta/tb, pooled for the regret check
    nr = 0
    for r in 1:rounds
        # `refresh` RESAMPLES THE OPERANDS between rounds, and for some knobs it is the difference
        # between a decidable and an undecidable question. Duelling resamples TIME; if the candidates'
        # relative speed depends on state fixed ONCE PER PROCESS — page placement, THP promotion, the
        # addresses the allocator happened to hand out — then every round re-measures the same draw and
        # no number of rounds converges. `axpy_band` demonstrated it: with 15 rounds a tie-driven false
        # positive has probability 0.05%, yet it still resolved 208 in some processes and 4 in others,
        # which can only mean the winner genuinely differs per process. Rotating operands makes each
        # round a fresh draw, so the sign count aggregates over placements — which is what production
        # sees anyway, since callers do not all share one lucky allocation.
        refresh === nothing || refresh(r)
        local ta::UInt64, tb::UInt64
        if isodd(r)                                # ABBA: neither arm always runs second
            ta = _tune_one(fa; reps = reps); tb = _tune_one(fb; reps = reps)
        else
            tb = _tune_one(fb; reps = reps); ta = _tune_one(fa; reps = reps)
        end
        nr += 1; ratios[nr] = ta / tb               # >1 ⇒ candidate faster this round
        tb < ta && (wins += 1)                      # EVIDENCE: pure sign test, δ handled below
        # EARLY EXIT once the verdict is settled — this is what pays for the round count. A candidate
        # that has already lost twice cannot reach `rounds-1`, and most candidates in a sweep are
        # hopeless, so the common case costs 2 rounds rather than `rounds`. Only a genuinely close
        # contest runs to the end, which is exactly where the extra rounds are needed.
        wins + (rounds - r) < need && return wins   # cannot still reach the threshold
        wins >= need && return _tune_regret(wins, ratios, nr, δ)
    end
    return _tune_regret(wins, ratios, nr, δ)
end

# POLICY gate, applied once to the POOLED effect (see the note in `_tune_duel`). The sign count has
# already established the candidate is faster; this asks whether it is faster by enough to justify
# changing which kernel ships. Median over rounds for the same reason `_tune_one` medians over reps —
# it is the estimator this project gates on, and it is insensitive to the window tails that a single
# unlucky round contributes. Returning 0 makes a candidate that wins but does not clear the regret
# bound indistinguishable from one that lost, which is exactly the intent: the incumbent holds.
@inline function _tune_regret(wins::Int, ratios::Vector{Float64}, nr::Int, δ::Int)
    nr == 0 && return wins
    r = sort!(view(ratios, 1:nr))[(nr + 1) ÷ 2]
    return r * 100 >= (100 + δ) ? wins : 0
end

"""
    _tune_wins_it(wins, rounds=_TUNE_ROUNDS) -> Bool

Does a candidate with `wins` of `rounds` displace the incumbent? Requires a SUPERMAJORITY (`rounds-1`),
so one spoiled round — a mode hop, a stray interrupt — cannot decide what ships.

DETERMINISM, the property the old fixed margin was defending: at an exact performance tie the chance of
displacing is `(rounds+1)/2^rounds` — 18.75% at 5 rounds, 2% at 9, 0.17% at 13 — and it is DIALLED by
`rounds` rather than assumed. The margin, by contrast, was deterministic only if the host's noise
happened to fall below it, which was asserted fleet-wide and never verified. Note also that a tie here
means the candidates are genuinely equivalent, so a flip costs at most `δ`; the old failure flipped
between candidates differing by a real 3-4%.
"""
@inline _tune_wins_it(wins::Int, rounds::Int = _TUNE_ROUNDS) = wins >= rounds - 1

"""
    _tune_duel_pick(inc, cands) -> value or `nothing`

Duel-based sibling of [`_tune_pick`](@ref): the SAME two rules, for sweeps whose arms are closures
rather than pre-measured times. `cands` is an iterable of `(value, thunk)`.

**THE BUG THIS EXISTS TO KILL.** Every duel-based sweep open-coded

    for c in (8, 2, 1)                                    # some fixed order
        _tune_wins_it(_tune_duel(inc, arm(c))) && return c
    end

which returns **the first candidate that beats the incumbent, in list order** — not the best one. It
never compares the candidates against each other, so a non-monotonic optimum is unreachable and the
shipped value depends on how someone wrote a tuple literal. Measured consequence (2026-08-09, Zen5):
`_ger_np` shipped 8 while the gate showed 1 faster by ~12% at n=2048; 8 came first, beat the incumbent
4, and 1 was never evaluated. The same loop also explains that knob's `1 8 8 8 8` instability across
fresh processes — not a tie, a FALL-THROUGH: when 8's duel misses its supermajority, control reaches
2 (fails) and then 1 (wins), so the answer flips on which duels happened to land.

Both of `_tune_pick`'s rules are preserved:

  * **Qualification is against the FIXED incumbent**, never a running best — so what a candidate must
    beat does not depend on what won earlier (that is the documented hazard, see `_tune_pick`).
  * **Selection is an argmin AMONG QUALIFIERS.** Comparing two qualifiers to each other is not the
    forbidden re-basing: they have each already cleared the same fixed bar.

Ties go to the incumbent (`nothing`), matching `_tune_pick`'s `0`. Costs at most `2N-1` duels against
the old `N`; this runs once per process at load time, never in a kernel.
"""
function _tune_duel_pick(inc::FA, cands; kwargs...) where {FA}
    champ = nothing
    champ_f = inc
    for (v, f) in cands
        _tune_wins_it(_tune_duel(inc, f; kwargs...)) || continue   # bar = the INCUMBENT, fixed
        if isnothing(champ)
            champ = v; champ_f = f
        elseif _tune_wins_it(_tune_duel(champ_f, f; kwargs...))     # argmin among qualifiers only
            champ = v; champ_f = f
        end
    end
    return champ
end

"""
    _tune_pick(t_inc, ts::NTuple{N,UInt64}) -> Int

Which candidate displaces the incumbent? `0` keeps it; otherwise the index into `ts`. Pure — no clock,
no allocation — so the SELECTION RULE is unit-testable independently of any measurement
(`test/tuner_tests.jl`). Every Measure-tier sweep should route its decision through this rather than
open-coding a loop, which is how the two properties below came to differ per site.

TWO RULES, and the first is the one that is easy to get wrong:

  * QUALIFY AGAINST THE INCUMBENT, never against a running best. The open-coded form
    `_tune_better(t, bt) && (bt = t; best = c)` re-bases the comparison after each win, so what a
    later candidate must beat depends on what happened to win earlier. Here `t_inc` is fixed.
  * Among QUALIFIERS the margin applies again, ties going to the EARLIER candidate. Callers order
    candidates smallest-first, so a tie keeps the cheaper one (fewer live registers, less scratch).

⚠ HONEST NOTE ON WHAT THIS CHANGED: for a MONOTONE ladder (each candidate faster than the last) this
is behaviourally IDENTICAL to the chained form — if `b` cannot beat `a` by the margin, both rules
return `a`. The difference appears only when a later candidate qualifies against the incumbent while an
earlier one that beat it did not, which cannot happen when times are ordered. So the rewrite buys
testability and a stated invariant, NOT a different answer on the case that motivated it; the measured
outcome was unchanged, and the unit tests below pin that down rather than letting the claim drift.
"""
@inline function _tune_pick(t_inc::UInt64, ts::NTuple{N, UInt64}) where {N}
    best = 0
    bt = t_inc
    for i in 1:N
        _tune_better(ts[i], t_inc) || continue        # qualify vs the INCUMBENT, fixed
        (best == 0 || _tune_better(ts[i], bt)) && (best = i; bt = ts[i])
    end
    return best
end

# A PAIRED ABBA SIGN TEST WAS PROPOSED TO REPLACE THE MARGIN, BUILT, AND MEASURED. It does not work
# here, and the reason is worth more than the rule was.
#
# The proposal (Fable, 2026-08-06): instead of comparing two block-timed medians against a fixed 5%,
# run k adjacent pairs with the order alternated (ABBA), record only WHICH arm won each pair, and
# displace on a supermajority. Attractive because it is distribution-free, needs no noise-floor
# estimate, and self-scales — a noisy shape demands a bigger true gap, a quiet one accepts a small
# reproducible win. The motivating case was the complex gemvN NC knob, where the 5% margin discards a
# measured 3.9% (W vs 3W/2 at A≈L3 on Zen4).
#
# MEASURED on Zen4, freq-locked, quiet box, at the knob's own probe shape (1024², A≈L3), sweeping
# k ∈ {9,15,21} and legs of r ∈ {1,5,15} calls — null (an arm against ITSELF), power (3W/2 over W) and
# reverse (W over 3W/2), all in one run:
#     r=1    null up to 6/15, power 4/15   → null and power OVERLAP at every k
#     r=5    null up to 7/15, power 6/15
#     r=15   null up to 7/9,  power 0/9
# No (k, threshold) separates them. And the diagnosis is NOT that the test is weak: as the legs get
# heavier the effect DISAPPEARS — at r=15 the plain median ratio is W/3W2 = 0.997, i.e. the two panel
# widths are EQUAL in this regime. The 3.9% is real, but it lives in the GATE regime (fresh arrays per
# sample, `_L1REP` dependent passes) and does not exist in the TUNER's regime (one pre-touched buffer,
# back-to-back calls on hot data).
#
# SO THE PREMISE WAS WRONG: the margin is not discarding a real win. There is no win here to discard,
# and no decision rule can select for an effect its own measurement regime does not reproduce. Which
# makes this a probe-regime finding about the TUNERS themselves — they measure in a regime that differs
# from the one the gate scores, so they can pick the wrong candidate however good the statistics are.
# That is the open problem (see the task tracker); the threshold is not.
# Do not re-propose the sign test without first showing the effect survives in the tuner's own regime.
# Harness kept: bench/probes/tune_signtest_validate.jl (null + power + reverse + cross-process modes).
# ── HUGE-PAGE ADVICE FOR DRAM-RESIDENT BLAS-2 OPERANDS ───────────────────────────────────────────
# BLAS-2 streams several columns of A at once, `lda*sizeof(T)` bytes apart, so with 4 KiB pages each
# inner iteration touches as many distinct pages as there are concurrent column streams. That is a
# TLB-walk rate the hardware cannot hide once A leaves L3, and it is the whole of symv's AVX-512
# plateau: counters on Zen5 at n=8192 show the SAME cycles (1.05x) and instructions (1.07x)
# as an equivalent pure read stream but 2.60x the dTLB-load-misses.
#
# A 2 MiB page covers 256 KiB of column stride and collapses that rate. Measured on Zen4 at
# n=4096, madvise alone, no kernel change (bench/probes/thp_sweep.jl):
#     symv +38.6% · gemvT +18.5% · gemvN +17.2% · ger +9.7% · syrk 0.0% · gemm 0.0%
# BLAS-3 is flat BECAUSE it packs its operands into contiguous panels — it already has the locality
# huge pages would buy, which is independent confirmation of the mechanism rather than a null.
#
# WHY THIS IS SAFE. `madvise` is ADVISORY: it changes how the kernel backs pages, never their
# contents, addresses or semantics, and a failure is simply ignored. It is a no-op where THP is
# `never`, and off Linux the call is not compiled at all.
#
# WHY IT IS GATED ON L3. The syscall costs ~1-2 µs. At the threshold the operation itself is
# ~0.4 ms, so the advice is <0.5% of it and pays for itself many times over; below the threshold A
# is cache-resident, there is nothing to win, and the syscall would be pure overhead on exactly the
# small-n cells that are hardest to hold. So it fires ONLY when A cannot fit in L3.
#
# THE CAPABILITY IS DETECTED, NOT SWITCHED: the call is compiled on Linux only (`Sys.islinux()`), and
# a kernel that cannot honour it (THP `never`, or built without it) refuses the advice and is ignored.
const _MADV_HUGEPAGE = Cint(14)
const _HUGEPAGE_BYTES = 2 * 1024 * 1024

"""
Ask the kernel to back `A`'s pages with huge pages, if `A` is large enough to be DRAM-resident.
Advisory and best-effort: any failure is ignored. Returns nothing.
"""
@inline function _advise_huge!(A::AbstractMatrix{T}) where {T}
    @static if Sys.islinux()
        # Only DRAM-resident operands, and only ones we can take a real pointer to.
        if T <: Union{BlasReal, BlasComplex} && _strided1(A)
            nb = length(A) * sizeof(T)
            if nb > _L3_BYTES
                GC.@preserve A begin
                    p = UInt(pointer(A))
                    # madvise needs a page-aligned start; round UP and shrink to stay inside A.
                    s = (p + _HUGEPAGE_BYTES - 1) & ~UInt(_HUGEPAGE_BYTES - 1)
                    if s < p + nb
                        len = (p + nb - s) & ~UInt(_HUGEPAGE_BYTES - 1)
                        len == 0 || @ccall madvise(
                            Ptr{Cvoid}(s)::Ptr{Cvoid}, len::Csize_t,
                            _MADV_HUGEPAGE::Cint
                        )::Cint
                    end
                end
            end
        end
    end
    return nothing
end

"Array form of `_advise_huge!` — any rank, used by the public `alloc` below."
@inline function _advise_huge_arr!(A::Array{T}) where {T}
    @static if Sys.islinux()
        nb = length(A) * sizeof(T)
        if nb > _HUGEPAGE_BYTES
            GC.@preserve A begin
                p = UInt(pointer(A))
                s = (p + _HUGEPAGE_BYTES - 1) & ~UInt(_HUGEPAGE_BYTES - 1)
                if s < p + nb
                    len = (p + nb - s) & ~UInt(_HUGEPAGE_BYTES - 1)
                    len == 0 || @ccall madvise(
                        Ptr{Cvoid}(s)::Ptr{Cvoid}, len::Csize_t,
                        _MADV_HUGEPAGE::Cint
                    )::Cint
                end
            end
        end
    end
    return A
end

"""
    PureBLAS.alloc(T, dims...) -> Array{T}

Allocate an uninitialised array whose pages are requested as 2 MiB huge pages.

Use this instead of `Array{T}(undef, …)` for matrices large enough to leave L3. BLAS-2 streams
several columns of a matrix at once, `lda*sizeof(T)` bytes apart, so on 4 KiB pages every inner
iteration touches one page per concurrent column stream — a TLB-walk rate the hardware cannot hide.
Measured on Zen4 at n=4096, the same kernels on 2 MiB pages:

| routine | gain |
|---|---|
| `symv!`  | +38.6% |
| `gemv!` (trans='T') | +18.5% |
| `gemv!` (trans='N') | +17.2% |
| `ger!`   | +9.7% |
| `gemm!` / `syrk!` | 0% — BLAS-3 packs its operands, so it already has the locality |

WHY AN ALLOCATOR RATHER THAN SOMETHING PureBLAS CAN DO FOR YOU. `MADV_HUGEPAGE` governs how pages
are backed WHEN THEY FAULT. By the time a matrix reaches a BLAS call it has already been filled, so
its pages are faulted at 4 KiB and only khugepaged's partial background collapse remains — measured,
that recovers about an eighth of the available gain. The advice has to precede the first touch,
which means it belongs to whoever allocates. This function is that hook; the array comes back
untouched, so whatever fills it faults straight into huge pages.

Requires Linux with transparent huge pages in `madvise` or `always` mode (`cat
/sys/kernel/mm/transparent_hugepage/enabled`). Everywhere else it is exactly `Array{T}(undef, …)` —
the advice is best-effort and a refusal is ignored, so this is always safe to call.

```julia
A = PureBLAS.alloc(Float64, 4096, 4096)
rand!(A)                      # faults into 2 MiB pages
PureBLAS.symv!(y, A, x)
```

See also `PureBLAS.hugepages_enabled()`.
"""
@inline alloc(::Type{T}, dims::Integer...) where {T} = _advise_huge_arr!(Array{T}(undef, dims...))

"""
    PureBLAS.hugepages_enabled() -> Bool

Whether this system can back `PureBLAS.alloc` with huge pages: Linux with transparent huge pages in
`madvise` or `always` mode. When false, `alloc` still works and simply returns an ordinary array.
"""
function hugepages_enabled()
    Sys.islinux() || return false
    return try
        s = read("/sys/kernel/mm/transparent_hugepage/enabled", String)
        occursin("[madvise]", s) || occursin("[always]", s)
    catch
        false
    end
end
