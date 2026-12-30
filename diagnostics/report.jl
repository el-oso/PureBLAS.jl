# PureBLAS diagnostics report: what PureBLAS detected and derived for this CPU, and how its Float64
# kernels compare with OpenBLAS here, single-threaded.
#
#   julia path/to/PureBLAS/diagnostics/report.jl [out=<file>] [sizes=n1,n2,...]
#
# Writes one plain-text file (default ./pureblas_report_<yyyy-mm-dd>.txt) and prints it. The file
# records no hostname, username or path.
#
# The script runs in a temporary environment that develops the PureBLAS checkout it lives in and adds
# Chairmarks, so no user environment is modified.

using Pkg
const ROOT = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(; temp = true, io = devnull)
Pkg.develop(; path = ROOT, io = devnull)
Pkg.add("Chairmarks"; io = devnull)

using PureBLAS, LinearAlgebra, InteractiveUtils, Printf, Dates, Statistics
using Chairmarks: @be
include(joinpath(ROOT, "bench", "measure.jl"))    # Measure.tstat: the approved estimator (median)

const P = PureBLAS
const B = LinearAlgebra.BLAS
const LP = LinearAlgebra.LAPACK
B.set_num_threads(1)

out = let a = filter(startswith("out="), ARGS)
    isempty(a) ? "pureblas_report_$(Dates.format(today(), "yyyy-mm-dd")).txt" : a[end][5:end]
end
io = IOBuffer()

# ── environment ──────────────────────────────────────────────────────────────────────────────────
println(io, "PureBLAS diagnostics report, ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
commit = try
    readchomp(pipeline(`git -C $ROOT rev-parse HEAD`; stderr = devnull))
catch
    "not a git checkout"
end
println(io, "PureBLAS version: ", pkgversion(P), "   commit: ", commit)
println(
    io, "CPU: ", strip(Sys.cpu_info()[1].model), "   logical CPUs: ", Sys.CPU_THREADS,
    "   Julia threads: ", Threads.nthreads(), "   BLAS threads: ", B.get_num_threads(),
    "   PureBLAS threads: ", P.get_num_threads()
)
println(io, "BLAS config: ", B.get_config())
println(io)
# `versioninfo()` ends with an "Environment:" section listing HOME, PATH and JULIA_* variables, which
# carry the username and home paths; only the lines before it are kept.
vi = sprint(versioninfo)
println(io, rstrip(first(split(vi, "Environment:"))))
println(io)

# ── what PureBLAS detected and derived ───────────────────────────────────────────────────────────
const DETECT = [
    :_CPU_VENDOR, :_CPU_FAMILY, :_SIMD_BYTES, :_NVREG, :_L1_BYTES, :_L2_BYTES, :_L3_BYTES,
    :_CACHELINE, :_INTEL_AVX2,
]
const DERIVED = [
    :_MR, :_NR, :_NC, :_KC, :_GEMM_UNPACK_MAX, :_POTRF_BASE, :_TRSM_BASE,
    :_CHOL_BASE_SPLIT, :_SYRK_PACK_CUT, :_CSYRK_UNPACK_MAX,
]
_c(s) = isdefined(P, s) ? string(getfield(P, s)) : "?"
for (lbl, names) in (("detected", DETECT), ("derived", DERIVED))
    println(io, lbl, ":")
    foreach(s -> println(io, "  ", rpad(s, 20), _c(s)), names)
end
println(io, "tuning_status: ", P.tuning_status())
println(io)

# ── timing ───────────────────────────────────────────────────────────────────────────────────────
# Sizes: the n at which one n×n Float64 operand fills L1, L2 and L3. Every op holds two or three such
# operands, so each size puts the working set just past that cache level. n is capped at 2048 to keep
# the whole run near five minutes; a part whose L3 exceeds 32 MiB is measured at 2048.
# `sizes=256,512` on the command line replaces them.
const SIZES = let a = filter(startswith("sizes="), ARGS)
    isempty(a) ? unique(sort([min(2048, 8 * (isqrt(c ÷ 8) ÷ 8)) for c in (P._L1_BYTES, P._L2_BYTES, P._L3_BYTES)])) :
        parse.(Int, split(a[end][7:end], ','))
end
const ROUNDS = 7

spd(n) = (M = randn(n, n); M * M' + n * I)
lowtri(n) = tril(randn(n, n)) + n * I

# Each op: `prep()` resets the operand an arm overwrites and returns it, `pb`/`ob` take that operand,
# and `res(w)` is what the correctness check compares.
function ops(n)
    A = randn(n, n); Bm = randn(n, n); C = zeros(n, n)
    x = randn(n); y = zeros(n)
    T = lowtri(n); S = spd(n); W = similar(A)
    return [
        ("gemm", () -> C, w -> P.gemm!(w, A, Bm), w -> B.gemm!('N', 'N', 1.0, A, Bm, 0.0, w), identity),
        ("gemv", () -> y, w -> P.gemv!(w, A, x), w -> B.gemv!('N', 1.0, A, x, 0.0, w), identity),
        (
            "syrk", () -> C, w -> P.syrk!(w, A; uplo = 'L', trans = 'N', alpha = 1.0, beta = 0.0),
            w -> B.syrk!('L', 'N', 1.0, A, 0.0, w), tril,
        ),
        (
            "trsm", () -> copyto!(W, Bm),
            w -> P.trsm!(w, T; side = 'L', uplo = 'L', transA = 'N', diag = 'N', alpha = 1.0),
            w -> B.trsm!('L', 'L', 'N', 'N', 1.0, T, w), identity,
        ),
        (
            "trmm", () -> copyto!(W, Bm),
            w -> P.trmm!(w, T; side = 'L', uplo = 'L', transA = 'N', diag = 'N', alpha = 1.0),
            w -> B.trmm!('L', 'L', 'N', 'N', 1.0, T, w), identity,
        ),
        ("potrf", () -> copyto!(W, S), w -> P.potrf!(w; uplo = 'L'), w -> LP.potrf!('L', w), tril),
        ("getrf", () -> copyto!(W, A), w -> P.getrf!(w), w -> LP.getrf!(w), identity),
    ]
end

println(io, "timing: Float64, single-threaded, PureBLAS native API vs LinearAlgebra.BLAS/LAPACK")
println(
    io, "ratio = OpenBLAS time / PureBLAS time (>1 means PureBLAS is faster); $(Measure.ESTIMATOR) of ",
    ROUNDS, " rounds, PB and OB back to back in each round, first arm alternating; q1/q3 are quartiles of the per-round ratio"
)
@printf(io, "%-6s %6s %7s %7s %7s %11s  %s\n", "op", "n", "ratio", "q1", "q3", "PB ms", "check")
head = String(take!(io)); print(head); print(io, head)
_ms(b) = Measure.tstat(Float64[s.time for s in b.samples])
for n in SIZES, (name, prep, pb, ob, res) in ops(n)
    w = prep(); pb(w); rp = copy(res(w))
    w = prep(); ob(w); ro = copy(res(w))
    ok = isapprox(rp, ro; rtol = sqrt(eps()))
    # Rotation: every round times both arms back to back, so clock drift on an unlocked CPU lands on
    # both arms of the same round instead of on one arm; the arm that goes first alternates by round.
    ratios = Float64[]; tpb = Float64[]
    for r in 1:ROUNDS
        if isodd(r)
            tp = _ms(@be prep() pb evals = 1 seconds = 0.1)
            to = _ms(@be prep() ob evals = 1 seconds = 0.1)
        else
            to = _ms(@be prep() ob evals = 1 seconds = 0.1)
            tp = _ms(@be prep() pb evals = 1 seconds = 0.1)
        end
        push!(ratios, to / tp); push!(tpb, tp)
    end
    q1, q3 = quantile(ratios, [0.25, 0.75])
    line = @sprintf(
        "%-6s %6d %7.2f %7.2f %7.2f %11.4f  %s\n", name, n, Measure.tstat(ratios), q1, q3,
        1.0e3 * Measure.tstat(tpb), ok ? "ok" : "FAIL: PureBLAS result differs from OpenBLAS"
    )
    print(io, line); print(line)
end

# ── write ────────────────────────────────────────────────────────────────────────────────────────
# Nothing above prints a path or a machine name; the replacement keeps that true if the output of
# `versioninfo()` or a library changes.
txt = String(take!(io))
txt = replace(txt, homedir() => "~", gethostname() => "<host>")
write(out, txt)
println("\nwrote ", out, ": attach it to a \"Performance report\" issue at https://github.com/el-oso/PureBLAS.jl/issues")
