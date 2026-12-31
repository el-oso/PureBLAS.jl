module PureBLAS

# Pure-Julia BLAS (levels 1 to 3) and LAPACK for the Pure ecosystem, generic over the element type.
# It is used two ways: directly (the native API, which automatic differentiation can trace) and as a
# libblastrampoline backend (`activate()` inside Julia; juliac --trim → libpureblas.so for other hosts).

# Only the two lazy transpose wrappers, so `_lazyop` (ptrmat.jl) can fold `A'`/`transpose(A)` into a
# BLAS trans char instead of packing them through generic indexing. Types only -- no LinearAlgebra
# routine is called from the kernels.
using LinearAlgebra: Adjoint, Transpose

# While this package is precompiled, Julia optimizes and emits its image in one LLVM thread. The
# count is read from JULIA_IMAGE_THREADS when the image is written, after this file has run, and
# every extra thread holds its own part of the module at the same time: on arm64 with 12 cores the
# peak of the process is 3.9 GB with one thread and 9.4 GB with Julia's default count, for 26 s more
# build time (image without the C entry points and checks). A value the user has set is kept. The
# kernels compile to the same code at any count; with more than one thread a call into another
# thread's part of the image goes through a stub, with one thread it is direct. The extensions
# that compile the LAPACK entries call this too, each in its own process.
function _one_image_thread!()
    if ccall(:jl_generating_output, Cint, ()) == 1 && !haskey(ENV, "JULIA_IMAGE_THREADS")
        ENV["JULIA_IMAGE_THREADS"] = "1"
    end
    return
end
_one_image_thread!()

# The dual-number protocol (docs/src/dual.md); defined in simd_kernels.jl.
public pair_eltype, pair_nplanes, pair_parts, pair_make

include("core.jl")          # type aliases, _ld/_st! accessors, lassq, |·|
include("ptrmat.jl")        # PtrMatrix/PtrVector: isbits Ptr-backed operands for the C-ABI boundary
include("cpuinfo.jl")       # SIMD width detection (const-folded, trim-safe)
include("arena.jl")         # scratch arena: borrow shape+stride in a @scope, no field per role
include("simd_kernels.jl")  # SIMD.jl fast paths (real, unit-stride, dense)
include("blas1/level1.jl")        # low-level (n,…,inc) kernels — shared by both modes
include("blas2/level2.jl")        # Level-2 gemv/ger/symv/hemv/trmv/trsv kernels (on the L1 column kernels)
include("blas2/level2_packed.jl") # Level-2 packed storage: spmv/hpmv/tpmv/tpsv
include("blas2/level2_banded.jl") # Level-2 band storage: gbmv/sbmv/hbmv/tbmv/tbsv
include("contracts.jl")     # TypeContracts AbstractBLAS1 / AbstractBLAS2 interfaces
include("backend.jl")       # SIMDBackend: high-level AbstractVector ops (Mode 2)
include("native.jl")        # bare native API → default backend
include("workspace.jl")     # L3Workspace: owned per-type Level-3/LAPACK scratch (replaces global caches)
include("blas3/sme_kernel.jl")    # Level-3 GEMM: Apple SME Float64 path (Float64 only; NEON elsewhere)
include("blas1/sme_l1.jl")      # BLAS-1 reductions on SME: dot/asum accumulate into ZA
# MUST follow sme_l1.jl: a constant `@cfunction` binds its callee when the enclosing method is defined.
include("blas1/sme_l1_cf.jl")   # @cfunction trampolines for the BLAS-1 SME kernels
using Scratch: scratch_path, get_scratch!   # the per-host stores: keep-awake onset, tuned knobs
include("blas3/keepawake.jl")     # pool keep-awake window + the on-host onset store deps/build.jl writes
include("blas3/gemm.jl")          # Level-3 GEMM (BLIS 5-loop + SIMD microkernel; generic fallback)
include("blas3/level3.jl")        # Level-3 trmm/trsm (recursive blocking, reuses gemm!)
include("lapack/lapack.jl")        # LAPACK: Cholesky (potrf) on the gated L3
include("lapack/qr.jl")            # LAPACK: QR (geqrf) — faer panel reduction + gemm! dlarfb
include("lapack/wy.jl")            # compact-WY block-reflector kernels (dlarft/dlarfb roles), caller-
# owned workspace — PureSparse.jl M5b multifrontal QR's P1a/P1b
include("lapack/lu.jl")            # LAPACK: LU (getrf) — pivoted panel + gemm!/trsm! trailing
include("lapack/svd_dqds.jl")      # LAPACK: dqds (dlasq1-6) — fast bidiagonal singular VALUES (values-only path)
include("lapack/svd.jl")           # LAPACK: SVD (gesvd) — gebrd + bidiagonal implicit-QR + back-transform
include("lapack/svd_dc.jl")        # LAPACK: SVD divide-and-conquer bidiagonal solver (dbdsdc, dlasd0-5)
include("lapack/eigen.jl")         # LAPACK: symmetric/Hermitian eigensolver (syev/heev) — sytrd/hetrd + steqr + ormtr/unmtr
include("lapack/eigen_dc.jl")      # LAPACK: symmetric tridiagonal divide-and-conquer (stedc, Cuppen) — jobz='V' path
include("lapack/lq.jl")            # LAPACK: LQ (gelqf/orglq/ormlq) — row-wise dual of QR, generic s/d/c/z
include("lapack/bidiag_band.jl")   # LAPACK: two-stage bidiagonalization stage 1 (dense → band) — needs qr.jl + lq.jl
include("lapack/bunchkaufman.jl")  # LAPACK: Bunch-Kaufman (sytrf/hetrf + sytrs/hetrs) symmetric-indefinite/Hermitian
include("lapack/laqps.jl")         # LAPACK: blocked pivoted-QR panel (dlaqps) — BLAS-3 path for geqp3
include("lapack/geqp3.jl")         # LAPACK: column-pivoted QR (geqp3) — rank-revealing, generic s/d/c/z
include("lapack/gels.jl")          # LAPACK: least-squares / min-norm solve (gels) over QR/LQ
include("lapack/gecon.jl")         # LAPACK: condition estimation (gecon/trcon/pocon) — Higham–Hager estimator
include("lapack/hessenberg.jl")    # LAPACK: Hessenberg reduction (gebal/gehrd/orghr) — nonsymmetric-eigen front half
include("lapack/hseqr.jl")         # LAPACK: Schur decomposition of upper-Hessenberg (hseqr, Francis double-shift QR)
include("lapack/laqr.jl")          # LAPACK: multishift QR + aggressive early deflation (dlaqr0/5) — hseqr's perf path
include("lapack/trevc.jl")         # LAPACK: right eigenvectors of Schur form (trevc, back-substitution)
include("lapack/geev.jl")          # LAPACK: general eigensolver drivers (geev/gees + gebak) — eigen/eigvals/schur
include("lapack/sygvd.jl")         # LAPACK: generalized sym/Herm-definite eigensolver (sygvd/hegvd) — eigen(Sym,Sym)
include("lapack/tridiag.jl")       # LAPACK: tridiagonal solvers (gtsv/gttrf/gttrs) + _gt_asmat helper
include("lapack/banded_chol.jl")   # LAPACK: band Cholesky (pbtrf/pbtrs)
include("lapack/packed_chol.jl")   # LAPACK: packed Cholesky (pptrf/pptrs)
include("lapack/qz.jl")            # LAPACK: generalized-eigen QZ kernels (gghrd/hgeqz + auxiliaries)
include("lapack/tgevc_gen.jl")     # LAPACK: generalized right eigenvectors (tgevc) — needs qz.jl first
include("lapack/ggev.jl")          # LAPACK: generalized eigensolver drivers (ggev/gges) — eigen(A,B)/eigvals/schur(A,B)
include("lapack/sysv.jl")          # LAPACK: symmetric-indefinite/Hermitian solve+inverse (sysv/hesv/sytri/hetri)
include("lapack/gbtrf.jl")         # LAPACK: general banded LU (gbtrf/gbtrs)
include("lapack/pttrf.jl")         # LAPACK: SPD tridiagonal LDLᴴ (pttrf/pttrs/ptsv)
include("lapack/stebz.jl")         # LAPACK: sym-tridiag eigvals by bisection (stebz) / eigvecs by inverse iteration (stein)
include("lapack/pstrf.jl")         # LAPACK: pivoted/semidefinite Cholesky (pstrf)
include("lapack/solves.jl")        # LAPACK: solves on given factors (potrs/getrs/trtrs) — native + C-ABI share these
include("lapack/inverses.jl")      # LAPACK: explicit inverses (trtri/potri) — native + C-ABI share these
include("lapack/qlrq.jl")          # LAPACK: QL/RQ factorizations (geqlf/gerqf/orgql/orgrq/ormql/ormrq + complex duals)
include("lapack/gelsy.jl")         # LAPACK: rank-deficient LS via RZ (gelsy/tzrzf/ormrz) — needs geqp3.jl + gels.jl
include("lapack/gelsd.jl")         # LAPACK: rank-deficient LS via SVD (gelsd) — needs svd.jl
include("lapack/trsyl.jl")         # LAPACK: Sylvester solve (trsyl) — standalone
include("lapack/trsen.jl")         # LAPACK: Schur reorder (trexc/trsen) — needs trsyl.jl
include("lapack/gglse.jl")         # LAPACK: equality-constrained LS (gglse)
include("lapack/ggsvd.jl")         # LAPACK: generalized SVD (ggsvd) — rank-deficient-capable, all s/d/c/z (dggsvp + dtgsja)
include("lapack/syconv.jl")        # LAPACK: Bunch-Kaufman factorization convert (syconv)
include("lapack/trrfs.jl")         # LAPACK: triangular-solve forward/backward error bounds (trrfs)
include("lapack/tgsen.jl")         # LAPACK: generalized Schur reorder (tgsen) — real (with 2×2 blocks) and complex
include("lapack/gesvx.jl")         # LAPACK: expert general solve (gesvx) — equilibrate + LU + refine + error bounds
include("cabi/cabi.jl")          # @ccallable Fortran-ABI symbols (Mode 1): BLAS-1 + gemm
include("cabi/cabi_cdot.jl")     # Mode 1: complex BLAS-1 dot (c/zdotu, c/zdotc) — needs _dotu/_dotc in scope from cabi.jl
include("cabi/cabi_l2.jl")       # Mode 1: BLAS-2 (gemv/ger/symv/…, packed, banded)
include("cabi/cabi_l3.jl")       # Mode 1: BLAS-3 rest (symm/syrk/trmm/trsm/…)
include("cabi/cabi_lapack.jl")   # Mode 1: LAPACK factorizations, solves, eigen and SVD drivers
include("cabi/cabi_lapack2.jl")  # Mode 1: LAPACK batch 2 (gesv/posv/lacpy/larfg/larf/gebak/hseqr/trevc/
# sytrd·hetrd/orgtr·ungtr/ormtr·unmtr/orgqr·ungqr/ormqr·unmqr/ormhr·unmhr/
# gebrd/bdsqr/bdsdc) — OpenBLAS-removal ratchet follow-up
include("cabi/cabi_lapack3.jl")  # Mode 1: LAPACK batch 3 (syconv/trrfs, tgsen, complex bdsqr)
include("cabi/cabi_forward.jl")  # in-process LBT forward registry (@cfunction pointers to the above)
include("lbt.jl")           # activate/deactivate via BLAS.lbt_set_forward
include("tune.jl")          # per-machine tuning: store, status, tune!() (starts the bench/ calibrators; NO benchmark here)

# ── Precompile workload ────────────────────────────────────────────────────────────────────────────
# Run the hot native kernels once at precompile time so their native code is cached in the .ji — first-call
# gemm!/potrf!/eigen drops from ~3.5ms (base inference only) to ~0.06ms. Precompile-time only (the macros
# guard on jl_generating_output); NOT reachable from the @ccallable roots, so juliac --trim excludes it
# (verified: the .so still builds). Small n keeps the cost low (~18s of the ~140s module precompile — the
# base kernel surface dominates, not this). ALWAYS ON: an env/@static gate on the workload is cache-UNSAFE
# (ENV is not part of the .ji key → a .ji built once with the workload skipped is silently reused later),
# and the CI saving was only ~18s, so it isn't worth gating. Covers L1/L2/L3 + Cholesky/LU/QR + sym/Herm
# eigen across Float64/Float32/ComplexF64.
using PrecompileTools: @setup_workload, @compile_workload
@setup_workload begin
    n = 8
    @compile_workload begin
        for T in (Float64, Float32, ComplexF64)
            x = ones(T, n); y = fill(T(2), n)
            axpy!(copy(y), one(T), x); dot(x, y); dotu(x, y); nrm2(x)
            A = reshape(collect(T, 1:(n * n)), n, n) ./ T(n)
            gemv(A, x); gemv(A, x; trans = 'T')
            C = zeros(T, n, n)
            gemm!(C, A, A; alpha = one(T), beta = zero(T))
            gemm!(copy(C), A, A; alpha = one(T), beta = one(T), transA = 'T', transB = 'N')
        end
        for T in (Float64, ComplexF64)
            A = reshape(collect(T, 1:(n * n)), n, n) ./ T(n)
            S = A * A'; @inbounds for i in 1:n
                S[i, i] += T(n)
            end   # Hermitian PD
            potrf!(copy(S); uplo = 'L')
            G = copy(A); @inbounds for i in 1:n
                G[i, i] += T(n)
            end  # nonsingular
            getrf!(G)
            tau = zeros(T, n); geqrf!(copy(A), tau)
        end
        # The register-tiled trsm-L base (k > 16 on AVX2) calls generated block solvers; compiling every
        # (up, unit) form here keeps those calls out of the runtime-compiled, argument-boxing path.
        Lt = zeros(21, 21); Bt = ones(21, 5); for i in 1:21
            Lt[i, i] = 2.0
        end
        GC.@preserve Lt Bt for up in (false, true), unit in (false, true)
            _trsm_tile_L_f64!(up, unit, pointer(Lt), 21, pointer(Bt), 21, 21, 5)
        end
        As = reshape(collect(Float64, 1:(n * n)), n, n); As = As .+ As'
        _syev!('V', 'L', copy(As))
        Ah = reshape(collect(ComplexF64, 1:(n * n)), n, n); Ah = Ah .+ Ah'
        _heev!('V', 'L', copy(Ah))
    end
end

# The precompile-time StrictMode checks (`@verify_strict SIMDBackend` and the policies in verify.jl) are
# for developing PureBLAS: on when this repository or its test environment is the active project, which
# set this preference in their Project.toml, and off for users. StrictMode's own switch cannot do this:
# its default is on, and Julia reads preferences only from the environment a user works in, never from a
# dependency's Project.toml. The checks need every op and C-ABI entry defined first, and run after the
# workload so that they reuse the code it inferred.
# PDM: Literal — a build switch, not a tuning value. | tune: n/a
const _STRICT_CHECKS = @load_preference("strict_checks", false)::Bool
@static if _STRICT_CHECKS
    include("verify.jl")
end

# The threaded setup path runs only in a process with more than one thread, which a precompile process
# never is, so the workload above cannot reach it. These directives compile it without running it: the
# pool's creation and host measurement, and the worker loop with every chunk body it dispatches to.
precompile(set_num_threads, (Int,))
precompile(Tuple{XferJob})
precompile(Tuple{AffinityJob})
precompile(Tuple{YieldJob})
precompile(Tuple{SmtJob})
for T in (Float64, Float32, ComplexF64, ComplexF32)
    precompile(Tuple{PoolWorkerJob{T}})
end

end # module
