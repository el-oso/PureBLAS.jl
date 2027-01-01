# REGIME: gate-exact for L1 `blascopy`: `reps = clamp(8e6 ÷ n, 30, 20000)` passes inside the timed
# core, ONE thread, base clock locked. Two operand regimes, both printed: F = one fixed pair reused by
# every sample, G = a fresh `randn` pair per sample (what `bench/plots.jl` does). n runs from L1-resident
# to past L2; no size here leaves L3 on a machine with 16 MiB or more.
#
# WHAT IT MEASURES. `y .= x` with each vector stored whole against the same loop with each vector
# stored as two halves (`PureBLAS._copy_halves!`), for Float64 and Float32, and for operands moved off
# a multiple of the vector size. It prints time(whole) / time(halves): above 1 the halves are faster.
# `PureBLAS._COPY_HALVES` decides which of the two `blascopy!` uses; this probe times both on any
# machine, whatever that constant is.
#
#   taskset -c <core> julia --startup-file=no --project=bench bench/probes/copy_store_halves.jl

using PureBLAS, Printf, Random
using PureBLAS: _copy_halves!, _vec, _vwidth
using SIMD: vload, vstore
include(joinpath(@__DIR__, "..", "measure.jl"))

# The package loop with whole-vector stores: four vectors a step.
function whole!(n::Int, px::Ptr{T}, py::Ptr{T}) where {T}
    V = _vec(T); W = _vwidth(T); sz = sizeof(T); i = 0
    while i + 4W <= n
        o = i * sz
        vstore(vload(V, px + o), py + o)
        vstore(vload(V, px + o + W * sz), py + o + W * sz)
        vstore(vload(V, px + o + 2W * sz), py + o + 2W * sz)
        vstore(vload(V, px + o + 3W * sz), py + o + 3W * sz)
        i += 4W
    end
    return i
end

const L1REP = s -> clamp(8_000_000 ÷ s, 30, 20000)
# `ox`, `oy` are offsets in elements; n is a multiple of the step, so both arms copy every element.
arm(f::F, ox, oy) where {F} = c -> (x = c[1]; y = c[2]; n = length(x) - 64; GC.@preserve x y f(n, pointer(x) + ox * sizeof(eltype(x)), pointer(y) + oy * sizeof(eltype(x))); nothing)
function row(::Type{T}, s, fixed, ox, oy) where {T}
    fx = (randn(T, s + 64), randn(T, s + 64))
    setup = fixed ? (() -> fx) : (() -> (randn(T, s + 64), randn(T, s + 64)))
    reps = L1REP(s * sizeof(T) ÷ 8)
    chk = c -> view(c[2], (oy + 1):(oy + s)) == view(c[1], (ox + 1):(ox + s))
    r = Measure.ab(
        Pair{String, Any}["whole" => arm(whole!, ox, oy), "halves" => arm(_copy_halves!, ox, oy)];
        rounds = 5, reps, setup, samples = 400, seconds = 0.1, check = chk
    )
    return r[1].secs / (reps * s) * 1.0e12, r[2].ratio, r[2].lo, r[2].hi
end

@printf(
    "vector %d bytes, L1 %d, L2 %d, L3 %d, _COPY_HALVES = %s, estimator %s\n", PureBLAS._SIMD_BYTES,
    PureBLAS._L1_BYTES, PureBLAS._L2_BYTES, PureBLAS._L3_BYTES, PureBLAS._COPY_HALVES, Measure.ESTIMATOR
)
for T in (Float64, Float32), (rn, fixed) in (("F", true), ("G", false))
    println("$T, regime $rn, operands at a multiple of the vector size: n, ps per element whole, whole/halves [95 % interval]")
    k = 8 ÷ sizeof(T)
    for s in k .* (1024, 3008, 4000, 4992, 10000, 30000, 65008, 100000, 300000, 1000000)
        t, q, lo, hi = row(T, s, fixed, 0, 0)
        @printf("  %-9d %7.1f   %.3f [%.3f, %.3f]\n", s, t, q, lo, hi); flush(stdout)
    end
end
println("Float64, regime F, x and y moved by whole elements: n, x offset, y offset (bytes), ps whole, whole/halves")
for s in (10000, 300000), (ox, oy) in ((0, 1), (0, 2), (1, 0), (1, 1), (2, 2), (0, 8), (8, 0))
    t, q, lo, hi = row(Float64, s, true, ox, oy)
    @printf("  %-9d x+%-3d y+%-3d %7.1f   %.3f [%.3f, %.3f]\n", s, 8ox, 8oy, t, q, lo, hi); flush(stdout)
end
