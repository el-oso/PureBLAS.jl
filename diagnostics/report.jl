# PureBLAS performance report: what PureBLAS detected and derived for this CPU, and how its Float64
# kernels compare with the BLAS that Julia ships, single-threaded. The clock need not be locked.
#
#   julia path/to/PureBLAS/diagnostics/report.jl [out=<file>] [sizes=n1,n2,...]
#
# Writes one text file (default ./pureblas_report_<yyyy-mm-dd>.txt) and prints it. The file holds the
# fields written below and nothing else: no hostname, username or path. `reportformat.jl` defines its
# format and the rules that mark a cell unusable.
#
# The script runs in a temporary environment that develops the PureBLAS checkout it lives in and adds
# Chairmarks, so no user environment is modified.

using Pkg
const ROOT = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(; temp = true, io = devnull)
Pkg.develop(; path = ROOT, io = devnull)
Pkg.add("Chairmarks"; io = devnull)

using PureBLAS, LinearAlgebra, Dates, Libdl, Statistics
using Chairmarks: @be
include(joinpath(ROOT, "bench", "measure.jl"))    # Measure.tstat: the approved estimator (median)
include(joinpath(@__DIR__, "reportformat.jl"))
using .ReportFormat: clock_chain, clock_drift, write_head, write_cell, write_tail, ROUNDS

const P = PureBLAS
const B = LinearAlgebra.BLAS
const LP = LinearAlgebra.LAPACK
B.set_num_threads(1)
P.set_num_threads(1)

out = let a = filter(startswith("out="), ARGS)
    isempty(a) ? "pureblas_report_$(Dates.format(today(), "yyyy-mm-dd")).txt" : a[end][5:end]
end

# ── environment ──────────────────────────────────────────────────────────────────────────────────
# The enabled instruction-set extensions, from the LLVM library inside Julia; "" where LLVM cannot
# tell.
function cpu_features()
    f = dlsym(dlopen(Base.libllvm_path()), :LLVMGetHostCPUFeatures; throw_error = false)
    isnothing(f) && return ""
    flags = split(unsafe_string(ccall(f, Cstring, ())), ','; keepempty = false)
    return join(sort!([s[2:end] for s in flags if startswith(s, '+')]), ' ')
end

# Asked only when ROOT is itself a checkout: an installed package can sit inside an unrelated
# repository of the user, whose commit does not belong in the report.
function commit()
    ispath(joinpath(ROOT, ".git")) || return "not a git checkout"
    return try
        readchomp(pipeline(`git -C $ROOT rev-parse HEAD`; stderr = devnull))
    catch
        "unknown"
    end
end

const DETECT = [
    :_CPU_VENDOR, :_CPU_FAMILY, :_SIMD_BYTES, :_NVREG, :_L1_BYTES, :_L2_BYTES, :_L3_BYTES,
    :_CACHELINE, :_INTEL_AVX2,
]
const DERIVED = [
    :_MR, :_NR, :_NC, :_KC, :_GEMM_UNPACK_MAX, :_POTRF_BASE, :_TRSM_BASE,
    :_CHOL_BASE_SPLIT, :_SYRK_PACK_CUT, :_CSYRK_UNPACK_MAX,
]
constants(names) = [s => getfield(P, s) for s in names if isdefined(P, s)]

# ── timing ───────────────────────────────────────────────────────────────────────────────────────
# Sizes: the n at which one n×n Float64 operand fills L1, L2 and L3. Every op holds two or three such
# operands, so each size puts the working set just past that cache level. n is capped at 2048 to keep
# the whole run near five minutes; a part whose L3 exceeds 32 MiB is measured at 2048.
# `sizes=256,512` on the command line replaces them.
const SIZES = let a = filter(startswith("sizes="), ARGS)
    isempty(a) ? unique(sort([min(2048, 8 * (isqrt(c ÷ 8) ÷ 8)) for c in (P._L1_BYTES, P._L2_BYTES, P._L3_BYTES)])) :
        parse.(Int, split(a[end][7:end], ','))
end

spd(n) = (M = randn(n, n); M * M' + n * I)
lowtri(n) = tril(randn(n, n)) + n * I

# Each op: `prep()` resets the operand an arm overwrites and returns it, `pb`/`ob` take that operand,
# `res(w)` is what the correctness check compares, and `evals` is Chairmarks' number of calls per
# sample. An op that only overwrites its output can repeat without a reset, so Chairmarks chooses
# (`nothing`) and a short call is not lost in the timer's resolution; the others need a reset per call.
function ops(n)
    A = randn(n, n); Bm = randn(n, n); C = zeros(n, n)
    x = randn(n); y = zeros(n)
    T = lowtri(n); S = spd(n); W = similar(A)
    return [
        ("gemm", () -> C, w -> P.gemm!(w, A, Bm), w -> B.gemm!('N', 'N', 1.0, A, Bm, 0.0, w), identity, nothing),
        ("gemv", () -> y, w -> P.gemv!(w, A, x), w -> B.gemv!('N', 1.0, A, x, 0.0, w), identity, nothing),
        (
            "syrk", () -> C, w -> P.syrk!(w, A; uplo = 'L', trans = 'N', alpha = 1.0, beta = 0.0),
            w -> B.syrk!('L', 'N', 1.0, A, 0.0, w), tril, nothing,
        ),
        (
            "trsm", () -> copyto!(W, Bm),
            w -> P.trsm!(w, T; side = 'L', uplo = 'L', transA = 'N', diag = 'N', alpha = 1.0),
            w -> B.trsm!('L', 'L', 'N', 'N', 1.0, T, w), identity, 1,
        ),
        (
            "trmm", () -> copyto!(W, Bm),
            w -> P.trmm!(w, T; side = 'L', uplo = 'L', transA = 'N', diag = 'N', alpha = 1.0),
            w -> B.trmm!('L', 'L', 'N', 'N', 1.0, T, w), identity, 1,
        ),
        ("potrf", () -> copyto!(W, S), w -> P.potrf!(w; uplo = 'L'), w -> LP.potrf!('L', w), tril, 1),
        ("getrf", () -> copyto!(W, A), w -> P.getrf!(w), w -> LP.getrf!(w), identity, 1),
    ]
end

med(b) = Measure.tstat(Float64[s.time for s in b.samples])

# Every round times both arms back to back and the clock before, between and after them; the arm that
# goes first alternates. An arm's time divided by the length of a clock cycle around it is its cycle
# count (in units of `clock_chain`), and the round's ratio is the ratio of those counts. The clock
# measurement sees the core that runs it, between the arms: a clock that changes during a long call and
# returns before its end shows up only as disagreement between rounds.
function measure_cell(n, (op, prep, pb, ob, res, evals))
    w = prep(); pb(w); rp = copy(res(w))
    w = prep(); ob(w); ro = copy(res(w))
    correct = isapprox(rp, ro; rtol = sqrt(eps()))
    arms = (pb, ob)
    ratios = Float64[]; drifts = Float64[]
    cycles = zeros(2); chain = zeros(3)
    for r in 1:ROUNDS
        chain[1] = med(@be rand(UInt64) clock_chain evals = 1 seconds = 0.005)
        for (k, arm) in enumerate(isodd(r) ? (1, 2) : (2, 1))
            f = arms[arm]
            t = med(@be prep() f evals = evals seconds = 0.1)
            chain[k + 1] = med(@be rand(UInt64) clock_chain evals = 1 seconds = 0.005)
            cycles[arm] = t / Measure.tstat(chain[k:(k + 1)])
        end
        push!(ratios, cycles[2] / cycles[1]); push!(drifts, clock_drift(chain))
    end
    q1, q3 = quantile(ratios, [0.25, 0.75])
    # The worst round decides: one round at two clocks makes the cell unusable.
    return (; op, n, ratio = Measure.tstat(ratios), q1, q3, drift = maximum(drifts), correct)
end

# ── report ───────────────────────────────────────────────────────────────────────────────────────
io = IOBuffer()
"Print what `f` writes, and add it to the report."
function emit(f)
    s = sprint(f)
    print(s); print(io, s)
    return nothing
end

tuning = P.tuning_status()
emit() do s
    write_head(
        s;
        machine = [
            "cpu" => strip(Sys.cpu_info()[1].model), "cpu_name" => Sys.CPU_NAME,
            "cpu_features" => cpu_features(), "cores" => Int(P.num_cores()),
            "logical_cpus" => Sys.CPU_THREADS, "os" => Sys.KERNEL, "arch" => Sys.ARCH,
        ],
        # The library name without its folder or its extension, which depends on the system.
        software = [
            "julia" => VERSION, "pureblas" => pkgversion(P), "pureblas_commit" => commit(),
            "reference" => join((first(split(basename(l.libname), '.')) for l in B.get_config().loaded_libs), ' '),
        ],
        detected = constants(DETECT), derived = constants(DERIVED), tuning.tuned, tuning.pins
    )
end
for n in SIZES, op in ops(n)
    c = measure_cell(n, op)
    emit(s -> write_cell(s, c))
end
emit(write_tail)
write(out, take!(io))
println("\nwrote ", out, ": read it, then attach it to a \"Performance report\" issue at https://github.com/el-oso/PureBLAS.jl/issues")
