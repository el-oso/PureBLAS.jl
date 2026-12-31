# Guard-page memory-safety regression check for the DIRECT-READ gemm microkernels — StrictMode's
# `memsafe_report` (issue #15), a PROT_NONE electric-fence harness built for exactly this
# bug class. Run STANDALONE under the package's own project (NOT the ReTestItems suite):
#
#     julia --project=. test/memsafe_verify.jl
#
# It is kept OUT of `Pkg.test()` and runs as its own CI job: every probe runs in a julia subprocess
# with `--project=$(Base.active_project())` that must `using Serialization` (StrictMode's arg-marshaling dep) —
# resolvable here (a direct/transitive dep of THIS project) but NOT under Pkg.test's merged temp env, where
# Serialization is only transitive.
#
# WHY THIS OP: the blocked direct-B masked kernel (`_microkernel_db_masked!`, src/gemm.jl) reads B's columns
# DIRECTLY (no packed padding), so a partial last col-tile (nre < NR) must clamp its read to the last valid
# column (`min(j-1, nre-1)`) or it walks off B's end → OOB (the historical directb-masked-oob flaky segfault).
# n=453 (mod 8 = 5) forces that partial tile in the BLOCKED path (max > _GEMM_UNPACK_MAX). memsafe_report runs
# gemm! in the isolated subprocess on guard-page-backed COPIES of A/B/C: the clamp keeps every read in-bounds
# ⇒ clean. POSITIVE-CONTROL verified (2026-07-17): deleting the clamp makes THIS EXACT shape SIGSEGV at the
# guard page (caught as a violation) — the guard genuinely bites, it is not a vacuous pass.
using PureBLAS, StrictMode, LinearAlgebra
import PureBLAS as P
include("memsafe_wrappers.jl")

function main()
    if !(Sys.islinux() || Sys.isapple())
        @info "memsafe_verify skipped — Linux/macOS only (needs mmap/mprotect)"
        return
    end
    fails = 0
    # unpacked direct-read (partial rows/cols) + BLOCKED direct-B masked partial cols (n=453 → nre=5).
    for (m, k, n) in ((12, 8, 5), (13, 7, 11), (64, 64, 453))
        C = zeros(m, n); A = randn(m, k); B = randn(k, n)
        r = memsafe_report(P.gemm!, C, A, B; using_module = :PureBLAS)
        if r.violation === nothing
            println("  clean  gemm! m=$m k=$k n=$n")
        else
            fails += 1; println("  VIOLATION  gemm! m=$m k=$k n=$n : ", r.violation)
        end
    end
    fails == 0 || error("memsafe_verify: $fails direct-read gemm OOB violation(s) — a partial-tile read walked off bounds")
    println("memsafe_verify: all direct-read gemm shapes clean.")

    # ── PHASE 2 (added 2026-08-16): broad op × SHAPE sweep for OOB WRITES ────────────────────────
    #
    # WHY THIS EXISTS. Two OOB writes shipped and were found on the same day (186f63f gbmv, 76ffd06
    # complex ger). Both were the same class — a loop bound or dispatched tile width taken from the
    # WRONG operand — and neither was reachable from the suite's shapes. gbmv's is the sharp case:
    # its two bounds coincide algebraically when m == n, so the buggy code is genuinely in-bounds on
    # EVERY square input. More sizes would never have found it. Only a different SHAPE would.
    #
    # So this phase varies SHAPE, not size: m > n and m < n (they fail differently — m > n overruns
    # the destination, m < n produces the empty-column suffix), odd extents, and every trans/uplo.
    #
    # Each probe runs in a reused subprocess, so a read past the end (a guard-page fault) and a write
    # past the end (a changed canary) are both reported as a VIOLATION line.
    #
    # POSITIVE CONTROL: restoring the buggy gbmv bound (`chi = (m-kl)-2W`) faults this sweep inside
    # `_gbmv_t_conv_block!`, at the x super-window read.
    #
    # HONEST LIMIT, stated because a passing harness invites over-reading: this inherits the very
    # blindness it was written to fix — it can only catch a bug some shape HERE reaches. It is a
    # complement to the correctness suite's shape matrix, not a substitute for widening it.
    println("\nphase 2: out-of-bounds sweep over shapes")
    shapes = 0
    chk(f, args...; nm) = begin
        shapes += 1
        r = memsafe_report(f, args...)
        isnothing(r.violation) || (fails += 1; println("  VIOLATION  ", nm, " : ", r.violation))
    end

    for T in (Float64, Float32, ComplexF64, ComplexF32)
        # gbmv — the 186f63f shape class. m>n is what overran `y` (length n on trans='T'); m<n adds
        # the empty-column suffix. Odd n hits the single-column remainder of any paired column loop.
        for (kl, ku) in ((15, 16), (31, 32)), (m, n) in ((40, 96), (96, 40), (40, 97), (97, 40), (41, 41))
            AB = randn(T, kl + ku + 1, n)
            chk(gbmvN!, randn(T, m), AB, randn(T, n), m, kl, ku; nm = "gbmv!N $T $(m)x$n kl=$kl ku=$ku")
            chk(gbmvT!, randn(T, n), AB, randn(T, m), m, kl, ku; nm = "gbmv!T $T $(m)x$n kl=$kl ku=$ku")
        end
        # ger — the 76ffd06 shape class: rectangular, and n not a multiple of any panel width. The
        # 1024x1027 cell is DRAM-resident on purpose: the panel driver only runs past L3.
        for (m, n) in ((1024, 1027), (97, 40), (40, 97))
            chk(geru!, randn(T, m), randn(T, n), randn(T, m, n); nm = "geru! $T $(m)x$n")
            T <: Complex && chk(gerc!, randn(T, m), randn(T, n), randn(T, m, n); nm = "gerc! $T $(m)x$n")
        end
        # gemv — rectangular + odd, both trans: masked-tail territory.
        for (m, n) in ((97, 40), (40, 97), (41, 41))
            A = randn(T, m, n)
            chk(gemvN!, randn(T, m), A, randn(T, n); nm = "gemv!N $T $(m)x$n")
            chk(gemvT!, randn(T, n), A, randn(T, m); nm = "gemv!T $T $(m)x$n")
        end
    end
    println("  swept $shapes shape(s)")

    # ── PHASE 3: operands of two element types, and LAPACK entries with pivots and right-hand sides
    # of the wrong length ──────────────────────────────────────────────────────────────────────────
    # A kernel that takes a raw pointer to an operand reads it at the element type it was compiled
    # for. With a real operand beside complex ones that is twice the operand's bytes, and with a pivot
    # vector or right-hand side shorter than the factor it is a read or a write past the end. Each
    # probe below is one such call.
    println("\nphase 3: mixed element types, short and long LAPACK arguments")
    shapes = 0
    # A probe that must not fault. `memsafe_report` raises for a call that fails in any other way
    # (`refuses` does when the entry accepts what it must reject); that is a failure here too.
    function probe(f, args...; nm)
        shapes += 1
        return try
            r = memsafe_report(f, args...)
            isnothing(r.violation) || (fails += 1; println("  VIOLATION  ", nm, " : ", r.violation))
        catch e
            fails += 1
            println("  FAILED  ", nm, " : ", first(sprint(showerror, e), 600))
        end
    end
    # Controls: the harness reports a load and a store one element past the end.
    for ctl in (ctl_read_past, ctl_write_past!)
        r = memsafe_report(ctl, randn(512))
        isnothing(r.violation) && error("memsafe_verify: the control $ctl was not reported; the harness detects nothing")
    end
    # And `refuses` reports an entry that accepts its arguments.
    accepted = try
        memsafe_report(refuses, tolerates, sum, randn(8)); false
    catch
        true
    end
    accepted || error("memsafe_verify: `refuses` did not report a call that returned")

    for R in (Float32, Float64)
        T = Complex{R}
        for n in (8, 33, 200)
            # complex result, one real operand: the real operand is half the bytes of a complex one
            probe(tolerates, gemm3!, zeros(T, n, n), randn(R, n, n), randn(T, n, n); nm = "gemm! C::$T A::$R B::$T n=$n")
            probe(tolerates, gemm3!, zeros(T, n, n), randn(T, n, n), randn(R, n, n); nm = "gemm! C::$T A::$T B::$R n=$n")
            probe(tolerates, gemvN!, zeros(T, n), randn(R, n, n), randn(T, n); nm = "gemv!N y::$T A::$R x::$T n=$n")
            probe(tolerates, gemvT!, zeros(T, n), randn(T, n, n), randn(R, n); nm = "gemv!T y::$T A::$T x::$R n=$n")
            probe(tolerates, geru!, randn(R, n), randn(T, n), randn(T, n, n); nm = "ger! x::$R y::$T A::$T n=$n")
            probe(tolerates, axpy3!, zeros(T, n), one(T), randn(R, n); nm = "axpy! y::$T x::$R n=$n")
        end
        # real result, wider and narrower operands
        S = R === Float32 ? Float64 : Float32
        probe(tolerates, gemm3!, zeros(R, 33, 33), randn(S, 33, 33), randn(R, 33, 33); nm = "gemm! C::$R A::$S B::$R")
        probe(tolerates, axpy3!, zeros(R, 200), one(R), randn(S, 200); nm = "axpy! y::$R x::$S")
    end

    for T in (Float32, Float64, ComplexF32, ComplexF64), n in (5, 40, 130)
        A = randn(T, n, n) + n * I
        F = copy(A); ipiv = zeros(Int, n); P.getrf!(F, ipiv)
        B = randn(T, n, 3)
        long = vcat(ipiv, fill(1, 7)); short = ipiv[1:(n - 1)]
        bad = copy(ipiv); bad[n] = 2n + 5                      # a pivot outside the matrix
        for (nm, f) in (("getrs!N", getrsN!), ("getrs!T", getrsT!))
            probe(f, copy(F), copy(ipiv), copy(B); nm = "$nm $T n=$n")
            probe(tolerates, f, copy(F), long, copy(B); nm = "$nm $T n=$n long ipiv")
            probe(refuses, f, copy(F), short, copy(B); nm = "$nm $T n=$n short ipiv")
            probe(refuses, f, copy(F), bad, copy(B); nm = "$nm $T n=$n pivot out of range")
            probe(refuses, f, copy(F), copy(ipiv), B[1:(n - 1), :]; nm = "$nm $T n=$n short B")
            probe(tolerates, f, copy(F), copy(ipiv), vcat(B, B[1:2, :]); nm = "$nm $T n=$n long B")
            probe(f, copy(F), copy(ipiv), B[:, 1]; nm = "$nm $T n=$n vector B")
        end
        probe(getrf2!, copy(A), zeros(Int, n); nm = "getrf! $T n=$n")
        probe(tolerates, getrf2!, copy(A), zeros(Int, n + 7); nm = "getrf! $T n=$n long ipiv")
        probe(refuses, getrf2!, copy(A), zeros(Int, n - 1); nm = "getrf! $T n=$n short ipiv")
        probe(getri2!, copy(F), copy(ipiv); nm = "getri! $T n=$n")
        probe(refuses, getri2!, copy(F), short; nm = "getri! $T n=$n short ipiv")
        probe(refuses, getri2!, copy(F), bad; nm = "getri! $T n=$n pivot out of range")

        # Bunch-Kaufman: symmetric factor, then the solve.
        Sy = A + transpose(A)
        Fs = copy(Sy); ips = zeros(Int, n); P.sytrf!(Fs, ips; uplo = 'L')
        probe(sytrf2!, copy(Sy), zeros(Int, n); nm = "sytrf! $T n=$n")
        probe(refuses, sytrf2!, copy(Sy), zeros(Int, n - 1); nm = "sytrf! $T n=$n short ipiv")
        probe(sytrsL!, copy(Fs), copy(ips), copy(B); nm = "sytrs! $T n=$n")
        probe(refuses, sytrsL!, copy(Fs), ips[1:(n - 1)], copy(B); nm = "sytrs! $T n=$n short ipiv")
        probe(refuses, sytrsL!, copy(Fs), copy(ips), B[1:(n - 1), :]; nm = "sytrs! $T n=$n short B")
        bads = copy(ips); bads[1] = 2n + 5
        probe(refuses, sytrsL!, copy(Fs), bads, copy(B); nm = "sytrs! $T n=$n pivot out of range")

        # Tridiagonal.
        dl = randn(T, n - 1); d = randn(T, n) .+ 4; du = randn(T, n - 1); du2 = zeros(T, n - 2); ipt = zeros(Int, n)
        P.gttrf!(dl, d, du, du2, ipt)
        probe(gttrsN!, copy(dl), copy(d), copy(du), copy(du2), copy(ipt), copy(B); nm = "gttrs! $T n=$n")
        probe(refuses, gttrsN!, copy(dl), copy(d), copy(du), copy(du2), ipt[1:(n - 1)], copy(B); nm = "gttrs! $T n=$n short ipiv")
        probe(refuses, gttrsN!, copy(dl), copy(d), copy(du), copy(du2), copy(ipt), B[1:(n - 1), :]; nm = "gttrs! $T n=$n short B")
        probe(refuses, gttrsN!, copy(dl), copy(d), copy(du), du2[1:(n - 3)], copy(ipt), copy(B); nm = "gttrs! $T n=$n short du2")

        # Banded.
        kl, ku = 2, 1
        AB = randn(T, 2kl + ku + 1, n); AB[kl + ku + 1, :] .+= 8
        ipb = zeros(Int, n); P.gbtrf!(kl, ku, n, AB, ipb)
        probe(gbtrsN!, copy(AB), copy(ipb), copy(B), kl, ku; nm = "gbtrs! $T n=$n")
        probe(refuses, gbtrsN!, copy(AB), ipb[1:(n - 1)], copy(B), kl, ku; nm = "gbtrs! $T n=$n short ipiv")
        probe(refuses, gbtrsN!, copy(AB), copy(ipb), B[1:(n - 1), :], kl, ku; nm = "gbtrs! $T n=$n short B")
        probe(refuses, gbtrsN!, AB[1:(end - 1), :], copy(ipb), copy(B), kl, ku; nm = "gbtrs! $T n=$n short AB")
    end
    println("  swept $shapes probe(s)")
    fails == 0 || error("memsafe_verify: $fails OOB violation(s)")
    return println("memsafe_verify: all clean.")
end
main()
