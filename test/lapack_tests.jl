@testitem "potrf (Cholesky) vs LAPACK — lower/upper, sizes" begin
    using PureBLAS, LinearAlgebra
    spd(T, n) = (M = randn(T, n, n); M * M' + n * I)
    tol(::Type{T}) where {T} = sqrt(eps(real(T))) * 50
    @testset "$T n=$n" for T in (Float32, Float64),
            n in (1, 2, 5, 31, 96, 256, 512, 513, 700, 1025, 1536, 2049)

        A = Matrix{T}(spd(T, n)); F = cholesky(A)              # LAPACK reference
        L = PureBLAS.potrf!(copy(A); uplo = 'L')
        U = PureBLAS.potrf!(copy(A); uplo = 'U')
        @test norm(tril(L) - Matrix(F.L)) <= tol(T) * (norm(F.L) + 1)
        @test norm(triu(U) - Matrix(F.U)) <= tol(T) * (norm(F.U) + 1)
        @test norm(tril(L) * tril(L)' - A) <= tol(T) * (norm(A) + 1)   # reconstruction
    end
end

@testitem "potrf — non-positive-definite throws, shape check" begin
    using PureBLAS, LinearAlgebra
    @test_throws PosDefException PureBLAS.potrf!([1.0 2.0; 2.0 1.0]; uplo = 'L')   # indefinite
    @test_throws PosDefException PureBLAS.potrf!(zeros(3, 3); uplo = 'U')          # singular
    @test_throws DimensionMismatch PureBLAS.potrf!(randn(3, 4))
end

@testitem "pbtrf/pbtrs (banded Cholesky) — both triangles, kd across the blocked crossover" begin
    using PureBLAS, LinearAlgebra, Random
    # pbtrf had NO correctness coverage — only a StrictMode trim check at uplo='L', kd=2. Everything at
    # kd >= _pbtrf_cross (the BLOCKED kernel, both triangles, the panel/corner blocks and the work-array
    # copy-back) was untested, so a broken blocked kernel passed the whole suite. Julia's stdlib has no
    # pbtrf wrapper, so the oracle here is self-contained: factor the band, reconstruct UᴴU / LLᴴ, and
    # compare against the dense matrix it came from. kd is chosen to straddle the crossover (32 on Zen4)
    # and to include a power-of-two and the nb boundary.
    function dense_from_band(AB, n, kd, uplo)
        A = zeros(eltype(AB), n, n)
        if uplo == 'L'
            for j in 1:n, i in j:min(n, j + kd)
                A[i, j] = AB[1 + i - j, j]
            end
        else
            for j in 1:n, i in max(1, j - kd):j
                A[i, j] = AB[kd + 1 + i - j, j]
            end
        end
        A
    end
    @testset "$T uplo=$uplo kd=$kd n=$n" for T in (Float64, Float32, ComplexF64, ComplexF32),
            uplo in ('L', 'U'), kd in (1, 2, 8, 31, 32, 33, 40, 64), n in (65, 300)

        kd >= n && continue
        R = real(T)
        # Seed from a STRING, never from `hash((T, ...))`. `Random.seed!(::AbstractString)` runs the
        # text through SHA-256, so the stream is fixed by the text alone; `hash(::DataType)` is not
        # documented stable and does change — `hash(ComplexF32)` differs between Julia 1.13.1 and
        # 1.13.2, and between x86_64 and aarch64 on the same version. A hash-derived seed therefore
        # redraws every matrix on a patch upgrade or a different runner, which turns a thin-margin
        # assertion into a lottery and makes a CI failure impossible to reproduce locally. Every
        # seed in this file is a string for that reason; the text must stay unique per testset.
        Random.seed!("pbtrf T=$T uplo=$uplo kd=$kd n=$n")
        AB = zeros(T, kd + 1, n)                       # diagonally dominant ⇒ SPD/HPD
        for j in 1:n
            if uplo == 'L'
                AB[1, j] = T(2kd + 4) + abs(randn(R))
                for i in 1:min(kd, n - j)
                    AB[1 + i, j] = randn(T) * R(0.3)
                end
            else
                AB[kd + 1, j] = T(2kd + 4) + abs(randn(R))
                for i in 1:min(kd, j - 1)
                    AB[kd + 1 - i, j] = randn(T) * R(0.3)
                end
            end
        end
        Aband = dense_from_band(AB, n, kd, uplo)
        Afull = uplo == 'L' ? Matrix(Hermitian(Aband, :L)) : Matrix(Hermitian(Aband, :U))
        F = PureBLAS.pbtrf!(copy(AB); uplo = uplo, kd = kd)
        Fd = dense_from_band(F, n, kd, uplo)
        rec = uplo == 'L' ? Fd * Fd' : Fd' * Fd        # A = L·Lᴴ  /  A = Uᴴ·U
        @test maximum(abs, rec - Afull) < sqrt(eps(R)) * 50 * (norm(Afull) + 1)
        # and the solve round-trips
        B = randn(T, n, 2)
        X = PureBLAS.pbtrs!(F, copy(B); uplo = uplo, kd = kd)
        @test maximum(abs, Afull * X - B) < sqrt(eps(R)) * 200 * (norm(Afull) + 1)

        # uplo='U' has TWO blocked kernels and pbtrf! picks between them at a MEASURED bandwidth
        # crossover (_pbtrf_ucross), so which one the loop above exercised depends on the host —
        # on this box it is 256 for Float64 and typemax for Float32, i.e. the native kernel would
        # never be reached by any kd this test can afford. Call both directly so each is covered
        # on every machine regardless of what the harness measured.
        # NOT guarded on _pbtrf_cross(T): that is a per-process measurement, so gating on it made
        # the number of assertions vary between runs (336 one run, 332 the next). kd ≥ 4 is the
        # blocked kernels' own documented precondition (reference dpbtrf takes the blocked branch
        # only for 1 < NB ≤ KD, and nb = min(nb_tuned, kd) here).
        if uplo == 'U' && T <: PureBLAS.BlasFloat && kd >= 4
            for k! in (PureBLAS._pbtrf_repack_U!, PureBLAS._pbtrf_blocked_U!)
                Fk = copy(AB)
                @test iszero(k!(Fk, n, kd))
                Fkd = dense_from_band(Fk, n, kd, 'U')
                @test maximum(abs, Fkd' * Fkd - Afull) < sqrt(eps(R)) * 50 * (norm(Afull) + 1)
            end
        end
    end
end

@testitem "getrs/potrs/trtrs (solves on given factors) vs LAPACK" begin
    using PureBLAS, LinearAlgebra, Random
    # These back `lu(A) \ b`, `cholesky(A) \ b` and triangular `\`. Until now they existed ONLY as
    # C-ABI shims, so there was no native entry point to test or to gate — and gating them turned up
    # getrs at 0.07-0.27 vs OpenBLAS for a single RHS. nrhs=1 is covered explicitly because that is
    # the `\` case and the one that was broken.
    @testset "$T n=$n nrhs=$nrhs" for T in (Float64, Float32, ComplexF64, ComplexF32),
            n in (1, 7, 64, 129), nrhs in (1, 3)

        R = real(T); tol = sqrt(eps(R)) * 100
        Random.seed!("solves T=$T n=$n nrhs=$nrhs")
        A = randn(T, n, n) + n * I
        B = randn(T, n, nrhs)
        # Factors come from LAPACK on purpose: these solves are specified to operate on
        # standard-convention factors from ANY backend (that is what makes forwarding them correct
        # under a mixed backend), so testing against reference-produced factors is the faithful check.
        F, ipiv, _ = LinearAlgebra.LAPACK.getrf!(copy(A))
        for tr in ('N', 'T', 'C')
            x1 = PureBLAS.getrs!(copy(F), ipiv, copy(B); trans = tr)
            x2 = LinearAlgebra.LAPACK.getrs!(tr, copy(F), ipiv, copy(B))
            @test maximum(abs, x1 - x2) < tol * (norm(x2) + 1)
        end
        S = A * A' + n * I                                  # HPD for the Cholesky solve
        for u in ('L', 'U')
            C = copy(S); PureBLAS.potrf!(C; uplo = u)
            y1 = PureBLAS.potrs!(copy(C), copy(B); uplo = u)
            y2 = LinearAlgebra.LAPACK.potrs!(u, copy(C), copy(B))
            @test maximum(abs, y1 - y2) < tol * (norm(y2) + 1)
        end
        for u in ('L', 'U'), tr in ('N', 'T', 'C'), dg in ('N', 'U')
            Tm = u == 'L' ? tril(A) : triu(A)
            z1 = PureBLAS.trtrs!(copy(Tm), copy(B); uplo = u, trans = tr, diag = dg)
            z2 = LinearAlgebra.LAPACK.trtrs!(u, tr, dg, copy(Tm), copy(B))
            @test maximum(abs, z1 - z2) < tol * (norm(z2) + 1)
        end
    end
end

@testitem "trtrs: zero diagonal is singular (native throws, C ABI sets info)" begin
    using PureBLAS, LinearAlgebra, Random
    @testset "$T $u nrhs=$nrhs" for T in (Float64, Float32, ComplexF64, ComplexF32),
            u in ('U', 'L'), nrhs in (1, 3)

        Random.seed!("trtrs singular $T $u $nrhs")
        n = 9
        A = randn(T, n, n) + n * I
        A = u == 'U' ? triu(A) : tril(A)
        A[4, 4] = 0; A[7, 7] = 0                       # the first zero is the one reported
        B = randn(T, n, nrhs); B0 = copy(B)
        @test_throws SingularException(4) LinearAlgebra.LAPACK.trtrs!(u, 'N', 'N', copy(A), copy(B))
        @test_throws SingularException(4) PureBLAS.trtrs!(A, B; uplo = u, diag = 'N')
        @test B == B0                                   # rejected before any solve
        # diag='U' never reads the diagonal, so the same matrix solves, as in LAPACK.
        x1 = PureBLAS.trtrs!(copy(A), copy(B); uplo = u, diag = 'U')
        x2 = LinearAlgebra.LAPACK.trtrs!(u, 'N', 'U', copy(A), copy(B))
        @test x1 ≈ x2

        # The C-ABI shim reports the same index as reference LAPACK, through `info`.
        p = T === Float64 ? "d" : T === Float32 ? "s" : T === ComplexF64 ? "z" : "c"
        f = getfield(PureBLAS, Symbol(p, "trtrs_64_"))
        cu, cn, ni, ri, info = [UInt8(u)], [UInt8('N')], [Int64(n)], [Int64(nrhs)], [Int64(-1)]
        Bc = copy(B)
        GC.@preserve A Bc cu cn ni ri info f(
            pointer(cu), pointer(cn), pointer(cn), pointer(ni), pointer(ri),
            pointer(A), pointer(ni), pointer(Bc), pointer(ni), pointer(info), 1, 1, 1
        )
        @test info[1] == 4
        @test Bc == B0
    end
end

@testitem "trtrs, one real right side: the screened solve returns the bits of trsv" begin
    using PureBLAS, LinearAlgebra, Random
    # Sizes straddle the register kernel's bound, the panel width and the reciprocal buffer.
    r = PureBLAS._TRSV_REG_MAX; m = PureBLAS._TRSV_RRCP_N
    bits(x) = reinterpret(Base.uinttype(eltype(x)), x)
    @testset "$T n=$n $u$tr$dg" for T in (Float64, Float32), n in unique([0, 1, 8, r, r + 1, 24, 50, 100, m, m + 1]),
            u in ('U', 'L'), tr in ('N', 'T'), dg in ('N', 'U')

        Random.seed!("trtrs screened $T $n $u $tr $dg")
        A = randn(T, n, n) + n * I
        A = u == 'U' ? triu(A) : tril(A)
        b = randn(T, n)
        ref(M) = PureBLAS.trsv!(M, copy(b); uplo = u, trans = tr, diag = dg)
        @test bits(PureBLAS.trtrs!(A, copy(b); uplo = u, trans = tr, diag = dg)) == bits(ref(A))
        (iszero(n) || dg == 'U') && continue
        for k in unique([1, (n + 1) ÷ 2, n])
            Z = copy(A); Z[k, k] = 0; x = copy(b)
            @test_throws SingularException(k) PureBLAS.trtrs!(Z, x; uplo = u, trans = tr)
            @test x == b                                # rejected before any store
            # Nonzero, and its reciprocal overflows: the screen rejects it and the solve divides.
            Z[k, k] = nextfloat(zero(T), 4)
            @test isequal(bits(PureBLAS.trtrs!(Z, copy(b); uplo = u, trans = tr)), bits(ref(Z)))
        end
    end
end

@testitem "potri vs LAPACK across the lauum leaf size" begin
    using PureBLAS, LinearAlgebra, Random
    # Sizes straddle `_trtri_base()`, where `_lauum!` switches from its in-place leaf to the recursion.
    b = PureBLAS._trtri_base()
    @testset "$T $u n=$n" for T in (Float64, Float32, ComplexF64, ComplexF32), u in ('L', 'U'),
            n in unique([1, 2, 5, 8, b - 1, b, b + 1, 2b + 1, 64, 100])
        Random.seed!("potri $T $u $n")
        X = randn(T, n, n); H = X * X' + n * I
        F = LinearAlgebra.LAPACK.potrf!(u, copy(H))[1]
        tri = u == 'U' ? triu : tril
        got = tri(PureBLAS.potri!(copy(F); uplo = u))
        ref = tri(LinearAlgebra.LAPACK.potri!(u, copy(F)))
        @test isapprox(got, ref; rtol = 1000eps(real(T)) * n)
    end
end

@testitem "singular inputs: native throws SingularException, C ABI sets info (trtri/getri/potri/sytri/sysv/gels)" begin
    using PureBLAS, LinearAlgebra, Random
    pre(T) = T === Float64 ? "d" : T === Float32 ? "s" : T === ComplexF64 ? "z" : "c"
    # Call a C-ABI shim as Fortran would: every array argument goes by pointer (a scalar is boxed in a
    # 1-vector with `r`), a trailing hidden string length goes by value. All are kept alive for the call.
    r(x) = [x]
    function call(T, name, args...)
        f = getfield(PureBLAS, Symbol(pre(T), name, "_64_"))
        return GC.@preserve args f(map(a -> a isa AbstractArray ? pointer(a) : a, args)...)
    end
    n = 9
    @testset "$T" for T in (Float64, Float32, ComplexF64, ComplexF32)
        Random.seed!("singular $T")
        # trtri, and potri (which inverts its triangular factor first): first zero on the diagonal.
        for u in ('U', 'L')
            A = randn(T, n, n) + n * I; A = u == 'U' ? triu(A) : tril(A)
            A[4, 4] = 0; A[7, 7] = 0; A0 = copy(A)
            @test_throws SingularException(4) PureBLAS.trtri!(A; uplo = u, diag = 'N')
            @test A == A0
            @test_throws SingularException(4) PureBLAS.potri!(A; uplo = u)
            @test A == A0
            @test PureBLAS.trtri!(copy(A); uplo = u, diag = 'U') ≈ LinearAlgebra.LAPACK.trtri!(u, 'U', copy(A))
            info = r(Int64(-1)); Ac = copy(A)
            call(T, "trtri", r(UInt8(u)), r(UInt8('N')), r(Int64(n)), Ac, r(Int64(n)), info, 1, 1)
            @test info[1] == 4 && Ac == A0
            info[1] = -1
            call(T, "potri", r(UInt8(u)), r(Int64(n)), Ac, r(Int64(n)), info, 1)
            @test info[1] == 4 && Ac == A0
        end
        # getri: LU factors with U(4,4) exactly zero.
        F = triu(randn(T, n, n) + n * I) + tril(randn(T, n, n), -1); F[4, 4] = 0
        ipiv = collect(Int64, 1:n); F0 = copy(F)
        @test_throws SingularException(4) PureBLAS.getri!(F, ipiv)
        @test F == F0
        info = r(Int64(-1)); work = zeros(T, n)
        call(T, "getri", r(Int64(n)), F, r(Int64(n)), ipiv, work, r(Int64(n)), info)
        @test info[1] == 4 && F == F0
        # sytri/hetri with all-1×1 pivots: 'L' reports the first zero D(k,k), 'U' the last (dsytri scan order).
        for (u, k) in (('L', 3), ('U', 6)), (fn, nm) in ((PureBLAS.sytri!, "sytri"), (PureBLAS.hetri!, "hetri"))
            T <: Real && nm == "hetri" && continue
            S = randn(T, n, n) + n * I; S = u == 'U' ? triu(S) : tril(S)
            S[3, 3] = 0; S[6, 6] = 0; S0 = copy(S)
            @test_throws SingularException(k) fn(S, ipiv; uplo = u)
            @test S == S0
            info = r(Int64(-1))
            call(T, nm, r(UInt8(u)), r(Int64(n)), S, r(Int64(n)), ipiv, work, info, 1)
            @test info[1] == k && S == S0
        end
        # sysv/hesv: a zero first row/column makes D(1,1) exactly zero; info must equal LAPACK's sytrf info.
        for (fn, nm, fac) in (
                (PureBLAS.sysv!, "sysv", LinearAlgebra.LAPACK.sytrf!),
                (PureBLAS.hesv!, "hesv", LinearAlgebra.LAPACK.hetrf!),
            )
            T <: Real && nm == "hesv" && continue
            S = randn(T, n, n); S = nm == "sysv" ? S + transpose(S) : S + S'
            S[1, :] .= 0; S[:, 1] .= 0
            kref = fac('L', copy(S))[3]
            @test kref > 0
            B = randn(T, n, 2); B0 = copy(B)
            @test_throws SingularException(kref) fn('L', copy(S), B, zeros(Int64, n))
            @test B == B0
            info = r(Int64(-1))
            call(
                T, nm, r(UInt8('L')), r(Int64(n)), r(Int64(2)), copy(S), r(Int64(n)), zeros(Int64, n), B,
                r(Int64(n)), work, r(Int64(n)), info, 1
            )
            @test info[1] == kref && B == B0
        end
        # gels: a zero column (overdetermined) or zero row (underdetermined) gives R(2,2) exactly zero.
        for (m, k) in ((12, 7), (5, 11))
            A = randn(T, m, k)
            m >= k ? (A[:, 2] .= 0) : (A[2, :] .= 0)
            B = randn(T, max(m, k), 2); B0 = copy(B)
            @test_throws SingularException(2) PureBLAS.gels!('N', A, B)
            @test B == B0
            info = r(Int64(-1))
            call(
                T, "gels", r(UInt8('N')), r(Int64(m)), r(Int64(k)), r(Int64(2)), copy(A), r(Int64(m)), B,
                r(Int64(max(m, k))), work, r(Int64(1)), info, 1
            )
            @test info[1] == 2 && B == B0
        end
    end
end

@testitem "singular inputs: gesvx/gglse/trsyl report LAPACK's info, and Dual pivots are judged on the value" begin
    using PureBLAS, LinearAlgebra, Random, ForwardDiff
    LA = LinearAlgebra.LAPACK
    pre(T) = T === Float64 ? "d" : T === Float32 ? "s" : T === ComplexF64 ? "z" : "c"
    r(x) = [x]
    function call(T, name, args...)
        f = getfield(PureBLAS, Symbol(pre(T), name, "_64_"))
        return GC.@preserve args f(map(a -> a isa AbstractArray ? pointer(a) : a, args)...)
    end
    # Reference info from LinearAlgebra.LAPACK, which raises LAPACKException(info) for these three.
    refinfo(f) = try
        f(); 0
    catch e
        e isa LAPACKException ? e.info : rethrow()
    end
    n = 6
    @testset "$T" for T in (Float64, Float32, ComplexF64, ComplexF32)
        Random.seed!("singular2 $T"); Tr = real(T)
        # gesvx: a zero column 3 makes U(3,3) exactly zero (info = 3); a 1e-30 pivot makes rcond < eps/2
        # with no zero pivot (info = n+1, X still computed).
        Bv = randn(T, n, 2)
        for (A, want) in (
                (
                    begin
                        G = randn(T, n, n) + n * I; G[:, 3] .= 0; G
                    end, 3,
                ),
                (
                    begin
                        H = Matrix{T}(I, n, n); H[n, n] = T(1.0e-30); H
                    end, n + 1,
                ),
            )
            mk() = (copy(A), similar(A), zeros(Int64, n), 'N', zeros(Tr, n), zeros(Tr, n), copy(Bv))
            @test refinfo(() -> LA.gesvx!('N', 'N', mk()...)) == want
            if want <= n
                @test_throws SingularException(want) PureBLAS.gesvx!('N', 'N', mk()...)
            else
                res = PureBLAS.gesvx!('N', 'N', mk()...)
                @test res[3] < eps(Tr) / 2
            end
            Ac, AF, ip, _, Rv, Cv, Bc = mk()
            X = zeros(T, n, 2); rc = zeros(Tr, 1); fe = zeros(Tr, 2); be = zeros(Tr, 2); eq = r(UInt8('N'))
            info = r(Int64(-1)); wk = zeros(T, 4n); iw = zeros(Int64, n); rw = zeros(Tr, 2n)
            common = (
                r(UInt8('N')), r(UInt8('N')), r(Int64(n)), r(Int64(2)), Ac, r(Int64(n)), AF, r(Int64(n)),
                ip, eq, Rv, Cv, Bc, r(Int64(n)), X, r(Int64(n)), rc, fe, be,
            )
            T <: Real ? call(T, "gesvx", common..., wk, iw, info, 1, 1, 1) :
                call(T, "gesvx", common..., wk, rw, info, 1, 1, 1)
            @test info[1] == want
            want <= n && @test rc[1] == 0
        end
        # gglse: parallel rows in B (info = 1); a column that is zero in both A and B (info = 2).
        A = T[1 2 3 4; 5 6 7 9; 2 1 0 3; 1 1 1 1; 0 2 5 1]; c = T[1, 2, 3, 4, 5]; d = T[1, 2]
        A2 = copy(A); A2[:, 1] .= 0
        for (Aa, B, want) in ((A, T[1 0 0 0; 2 0 0 0], 1), (A2, T[0 1 0 0; 0 0 1 0], 2))
            @test refinfo(() -> LA.gglse!(copy(Aa), copy(c), copy(B), copy(d))) == want
            @test_throws LAPACKException(want) PureBLAS.gglse!(copy(Aa), copy(c), copy(B), copy(d))
            info = r(Int64(-1))
            call(
                T, "gglse", r(Int64(5)), r(Int64(4)), r(Int64(2)), copy(Aa), r(Int64(5)), copy(B), r(Int64(2)),
                copy(c), copy(d), zeros(T, 4), zeros(T, 64), r(Int64(64)), info
            )
            @test info[1] == want
        end
        # trsyl: A and B share the eigenvalue 1 with isgn = -1, so dtrsyl perturbs and reports info = 1.
        @test refinfo(() -> LA.trsyl!('N', 'N', T[1;;], T[1;;], T[2;;], -1)) == 1
        C, sc = PureBLAS.trsyl!('N', 'N', -1, T[1;;], T[1;;], T[2;;])  # returns a solution, no throw
        @test all(isfinite, C)
        info = r(Int64(-1)); sco = zeros(Tr, 1)
        call(
            T, "trsyl", r(UInt8('N')), r(UInt8('N')), r(Int64(-1)), r(Int64(1)), r(Int64(1)), T[1;;], r(Int64(1)),
            T[1;;], r(Int64(1)), T[2;;], r(Int64(1)), sco, info, 1, 1
        )
        @test info[1] == 1
    end
    # A Dual pivot with value 0 and nonzero partial is not `iszero`, but it is a zero pivot.
    D = ForwardDiff.Dual
    U = [D(2.0, 1.0) D(1.0, 0.0); D(0.0, 0.0) D(0.0, 1.0)]
    @test !iszero(U[2, 2])
    @test_throws SingularException(2) PureBLAS.trtri!(copy(U); uplo = 'U')
    @test_throws SingularException(2) PureBLAS.trtrs!(copy(U), [D(1.0, 0.0), D(1.0, 0.0)]; uplo = 'U')
end

@testitem "pptrf/pptrs (packed Cholesky) — both triangles, s/d/c/z" begin
    using PureBLAS, LinearAlgebra, Random
    # Same coverage hole pbtrf had: pptrf's only test was a StrictMode trim check at uplo='L', so
    # neither triangle was ever checked for correctness. Julia's stdlib has no pptrf! wrapper either,
    # so the oracle is again self-contained — factor, reconstruct, compare to the dense original.
    packL(M, n) = [M[i, j] for j in 1:n for i in j:n]     # column-packed lower
    packU(M, n) = [M[i, j] for j in 1:n for i in 1:j]     # column-packed upper
    function unpack(AP, n, uplo)
        M = zeros(eltype(AP), n, n); k = 1
        if uplo == 'L'
            for j in 1:n, i in j:n
                M[i, j] = AP[k]; k += 1
            end
        else
            for j in 1:n, i in 1:j
                M[i, j] = AP[k]; k += 1
            end
        end
        M
    end
    @testset "$T uplo=$uplo n=$n" for T in (Float64, Float32, ComplexF64, ComplexF32),
            uplo in ('L', 'U'), n in (1, 2, 7, 32, 33, 64, 129)

        R = real(T)
        Random.seed!("pptrf T=$T uplo=$uplo n=$n")
        B = randn(T, n, n); A = B * B' + n * I           # HPD
        A = (A + A') / 2
        Af = Matrix{T}(A)
        AP = uplo == 'L' ? packL(Af, n) : packU(Af, n)
        F = PureBLAS.pptrf!(copy(AP); uplo = uplo)
        Fd = unpack(F, n, uplo)
        rec = uplo == 'L' ? Fd * Fd' : Fd' * Fd
        @test maximum(abs, rec - Af) < sqrt(eps(R)) * 50 * (norm(Af) + 1)
        b = randn(T, n, 2)
        x = PureBLAS.pptrs!(copy(F), copy(b); uplo = uplo)
        @test maximum(abs, Af * x - b) < sqrt(eps(R)) * 500 * (norm(Af) + 1)
    end
end

@testitem "potrf — PosDefException reports the FIRST failing column (LAPACK info)" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    # LAPACK's dpotrf sets info = the first column whose pivot is non-positive; `cholesky(A; check=true)`
    # surfaces it, so a wrong value is user-visible through the C-ABI. The blocked/hybrid drivers factor
    # sub-blocks of VIEWS, so the base kernel's column index has to be lifted back through every recursion
    # level — this pins that. (Previously every failure reported column 1 regardless.)
    function pb_info(A, uplo)
        B = copy(A)
        try
            PureBLAS.potrf!(B; uplo = uplo); return 0
        catch e
            e isa PosDefException && return e.info
            rethrow()
        end
    end
    ref_info(A, uplo) = LA.potrf!(uplo, copy(A))[2]        # LAPACK.potrf! RETURNS (A, info); it does not throw
    @testset "$T uplo=$uplo n=$n" for T in (Float64, Float32, ComplexF64, ComplexF32),
            uplo in ('L', 'U'), n in (8, 17, 33, 64, 129, 257)

        Random.seed!("potrf-firstcol T=$T n=$n")
        X = randn(T, n, n)
        A0 = Matrix(T <: Complex ? Hermitian(X'X + real(T)(n) * I, :L) : Symmetric(X'X + T(n) * I, :L))
        @test pb_info(A0, uplo) == 0                                  # SPD ⇒ no throw
        for col in unique(clamp.([1, 2, n ÷ 2, n - 1, n], 1, n))
            A = copy(A0)
            A[col, col] = -abs(A[col, col]) * T(1.0e-3)                # poison one pivot
            @test pb_info(A, uplo) == ref_info(A, uplo)
        end
    end
end

@testitem "geqrf (QR) vs LAPACK — square/tall/wide, R + reconstruction" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK
    maxe(x, y) = maximum(abs.(x .- y)) / max(maximum(abs.(y)), 1.0e-300)
    # reconstruct A = Q*R from faer-convention factored output (H_k = I − v vᵀ/τ, τ=Inf ⇒ identity)
    function recon(F, tau)
        m, n = size(F); k = min(m, n)
        R = [i <= j ? F[i, j] : 0.0 for i in 1:m, j in 1:n]
        for kk in k:-1:1
            isfinite(tau[kk]) || continue
            v = zeros(m); v[kk] = 1.0; v[(kk + 1):m] = F[(kk + 1):m, kk]
            R .-= (v * (v' * R)) ./ tau[kk]
        end
        R
    end
    @testset "$m×$n" for (m, n) in ((1, 1), (8, 8), (40, 25), (64, 64), (129, 96), (200, 200), (96, 160), (600, 513))
        A0 = randn(m, n)
        F = copy(A0); tau = zeros(min(m, n)); PureBLAS.geqrf!(F, tau)
        Fl = copy(A0); LAPACK.geqrf!(Fl)                                   # LAPACK reference
        k = min(m, n)
        @test maxe(abs.(triu(F)[1:k, :]), abs.(triu(Fl)[1:k, :])) < 1.0e-11   # |R| matches up to sign
        @test maxe(recon(F, tau), A0) < 1.0e-11                              # Q·R ≈ A
    end
    @test_throws DimensionMismatch PureBLAS.geqrf!(randn(5, 5), zeros(2))
end

@testitem "geqrf delayed trailing update — shapes, widths, chunks, lda > m, thread counts, no allocation" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK
    # Qᵀ·A0 = R and QᵀQ = I, with Q applied by LAPACK from the reflectors geqrf! stored.
    function resid(F, tau, A0)
        m = size(F, 1)
        tl = PureBLAS.geqrf_tau_lapack!(copy(tau))
        Fm = Matrix(F)
        QtA = LAPACK.ormqr!('L', 'T', Fm, tl, copy(A0))
        Q = LAPACK.ormqr!('L', 'N', Fm, tl, Matrix{Float64}(I, m, m))
        return maximum(abs, QtA - triu(Fm)) / maximum(abs, A0), maximum(abs, Q'Q - I)
    end
    # Outer widths that are, and are not, multiples of the inner one; nbo == nb; a last outer panel
    # that is full, partial, and narrower than the inner width.
    @testset "$m×$n nb=$nb nbo=$nbo ld+$pad" for (m, n) in ((96, 96), (97, 64), (64, 97), (200, 130), (130, 200), (257, 257)),
            (nb, nbo) in ((8, 8), (8, 16), (8, 20), (8, 64), (16, 48), (32, 128)), pad in (0, 5)
        P = randn(m + pad, n); A = view(P, 1:m, :); A0 = Matrix(A); keep = P[(m + 1):end, :]
        k = min(m, n); tau = zeros(k)
        PureBLAS.geqrf!(A, tau; nb, nbo)
        rec, orth = resid(A, tau, A0)
        @test rec < 1.0e-12
        @test orth < 1.0e-12
        @test P[(m + 1):end, :] == keep                      # rows of the parent below the view are not written
        F1 = copy(A0); t1 = zeros(k); PureBLAS.geqrf!(F1, t1; nb, nbo = 0)   # the plain loop
        @test maximum(abs.(abs.(diag(F1)) .- abs.(diag(A))[1:k]) ./ abs.(diag(F1))) < 1.0e-10
    end
    # Chunk widths below, at and above the number of trailing columns, through the loop itself.
    @testset "$m×$n nb=$nb nbo=$nbo cw=$cw" for (m, n) in ((150, 150), (200, 90), (90, 200)),
            (nb, nbo, cw) in ((8, 24, 8), (8, 32, 20), (16, 16, 16), (8, 20, 7), (8, 24, 126), (8, 24, 1000))
        A0 = randn(m, n); A = copy(A0); k = min(m, n); tau = zeros(k)
        V = zeros(m + 8, nbo); Tm = zeros(nb, nbo); G = zeros(nb, nb); Wb = zeros(nb, max(nbo, min(cw, n)))
        PureBLAS._geqrf_wyd!(A, tau, m, n, k, nbo, nb, min(cw, n), V, Tm, G, Wb)
        rec, orth = resid(A, tau, A0)
        @test rec < 1.0e-12
        @test orth < 1.0e-12
    end
    # A zero column gives τ = Inf (identity reflector) in both loops.
    let A0 = randn(80, 60)
        A0[:, 13] .= 0; A0[:, 40] .= 0
        F = copy(A0); tau = zeros(60); PureBLAS.geqrf!(F, tau; nb = 8, nbo = 24)
        F1 = copy(A0); t1 = zeros(60); PureBLAS.geqrf!(F1, t1; nb = 8, nbo = 0)
        @test isinf(tau[13]) && isinf(t1[13])
        @test maximum(abs, abs.(triu(F)[1:60, :]) - abs.(triu(F1)[1:60, :])) < 1.0e-11
    end
    # The derived settings: the plain loop up to `_QR_DELAY_BYTES`, an outer width that is a
    # positive multiple of the inner one beyond it, a chunk of at least one inner width, and nothing
    # but the plain loop for an element type without the SIMD panel.
    let n0 = isqrt(PureBLAS._L3_BYTES ÷ sizeof(Float64))
        nbf(m, n) = PureBLAS._qr_nbo(Float64, m, n, PureBLAS._qr_nb(m, n))
        @test nbf(64, 64) == 0
        @test nbf(n0 ÷ 2, n0 ÷ 2) == 0
        @test nbf(n0 - 1, n0 - 1) == 0
        for (m, n) in ((2n0, 2n0), (4n0, 4n0), (16n0, n0), (n0, 16n0), (64n0, 64n0))
            nb = PureBLAS._qr_nb(m, n); nbo = nbf(m, n)
            @test nbo == 0 || (nbo >= nb && nbo % nb == 0)
            nbo > 0 && @test PureBLAS._qr_cw(Float64, m, nbo, nb) >= nb
        end
        @test nbf(2n0, 2n0) > 0
        @test PureBLAS._qr_nbo(Float32, 2n0, 2n0, 32) == 0
        if n0 <= 2048                                       # larger L3: these sizes are too big for a unit test
            n1 = isqrt(PureBLAS._QR_DELAY_BYTES ÷ sizeof(Float64))     # the delayed update starts here
            for n in (n1 - 1, n1 + 2, n1 + 130)
                A0 = randn(n, n); F = copy(A0); tau = zeros(n); PureBLAS.geqrf!(F, tau)
                rec, orth = resid(F, tau, A0)
                @test rec < 1.0e-11
                @test orth < 1.0e-11
            end
        end
    end
    # Bitwise identical at every thread count (req#11), and no allocation at steady state (req#10).
    let A0 = randn(700, 700), tau = zeros(700), nt0 = PureBLAS.get_num_threads()
        ref = copy(A0); PureBLAS.set_num_threads(1); PureBLAS.geqrf!(ref, tau; nb = 16, nbo = 96)
        for nt in 2:min(Threads.nthreads(), 6)
            PureBLAS.set_num_threads(nt)
            F = copy(A0); PureBLAS.geqrf!(F, tau; nb = 16, nbo = 96)
            @test reinterpret(UInt64, F) == reinterpret(UInt64, ref)
        end
        PureBLAS.set_num_threads(nt0)
        f!(F, tau) = (PureBLAS.geqrf!(F, tau; nb = 16, nbo = 96); nothing)
        F = copy(A0); f!(F, tau); copyto!(F, A0)
        @test (@allocated f!(F, tau)) == 0
    end
end

@testmodule WYHelpers begin
    using PureBLAS, LinearAlgebra
    export explicit_v_panel, lapack_tau, wy_qtc!, wy_qc!

    # Build the EXPLICIT unit-diagonal panel wy_t!/wy_apply! require (see src/wy.jl's header:
    # `Apanel` must NOT be a raw post-factorization view — its diagonal/above-diagonal entries
    # hold R values, not the implicit 0/1 structure VᵀV needs).
    function explicit_v_panel(Af::AbstractMatrix{Float64}, k::Int)
        m = size(Af, 1)
        V = zeros(m, k)
        for c in 1:k, i in 1:m
            V[i, c] = i == c ? 1.0 : (i > c ? Af[i, c] : 0.0)
        end
        return V
    end

    # qr_unblocked! stores tau in the inverted "faer" convention (H = I - vvᵀ/tau); wy_t!/wy_apply!
    # take standard LAPACK convention (H = I - tau·vvᵀ) — the one-documented-convention P1 requirement.
    lapack_tau(tau_stored) = [isfinite(t) ? 1.0 / t : 0.0 for t in tau_stored]

    # Multi-block Qᵀ·C / Q·C sweeps — caller-side looping is wy_apply!'s documented contract
    # (single-block kernel; forward order for 'T', reverse for 'N').
    function wy_qtc!(C::AbstractMatrix{Float64}, V::AbstractMatrix{Float64}, tau::AbstractVector{Float64}, nb::Int)
        m, k = size(V)
        nblk = cld(k, nb)
        for b in 1:nblk
            pc = (b - 1) * nb + 1
            pb = min(nb, k - pc + 1)
            Vv = view(V, pc:m, pc:(pc + pb - 1))
            Tv = zeros(pb, pb); G = zeros(pb, pb)
            PureBLAS.wy_t!(Tv, Vv, view(tau, pc:(pc + pb - 1)), G)
            Cb = view(C, pc:m, :)
            ws = PureBLAS.WYApplyWorkspace{Float64}(size(Cb, 1), pb, size(Cb, 2))
            PureBLAS.wy_apply!('T', Cb, Vv, Tv, ws)
        end
        return C
    end

    function wy_qc!(C::AbstractMatrix{Float64}, V::AbstractMatrix{Float64}, tau::AbstractVector{Float64}, nb::Int)
        m, k = size(V)
        nblk = cld(k, nb)
        for b in nblk:-1:1
            pc = (b - 1) * nb + 1
            pb = min(nb, k - pc + 1)
            Vv = view(V, pc:m, pc:(pc + pb - 1))
            Tv = zeros(pb, pb); G = zeros(pb, pb)
            PureBLAS.wy_t!(Tv, Vv, view(tau, pc:(pc + pb - 1)), G)
            Cb = view(C, pc:m, :)
            ws = PureBLAS.WYApplyWorkspace{Float64}(size(Cb, 1), pb, size(Cb, 2))
            PureBLAS.wy_apply!('N', Cb, Vv, Tv, ws)
        end
        return C
    end
end

@testitem "wy_t!/wy_apply! — Qᵀ·A reconstructs R, Q·(Qᵀ·A) reconstructs A, single+multi block" setup = [WYHelpers] begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(303)
    maxe(A, B) = maximum(abs.(A .- B))
    @testset "$m×$n, nb=$nb" for (m, n) in ((1, 1), (8, 8), (30, 12), (64, 64), (96, 40), (200, 150)),
            nb in (min(m, n), 5, 16)
        A0 = randn(m, n)
        k = min(m, n)
        Af = copy(A0); tau_stored = zeros(k)
        PureBLAS.qr_unblocked!(Af, tau_stored)
        V = explicit_v_panel(Af, k)
        tau = lapack_tau(tau_stored)

        C = copy(A0)
        wy_qtc!(C, V, tau, nb)
        @test maxe(triu(C), triu(Af)) < 1.0e-10          # Qᵀ·A upper part == R

        C2 = copy(C)
        wy_qc!(C2, V, tau, nb)
        @test maxe(C2, A0) < 1.0e-10                      # Q·(Qᵀ·A) == A
    end
end

@testitem "wy_apply!: trans argument validation" begin
    using PureBLAS, LinearAlgebra
    V = Matrix{Float64}(I, 4, 2)
    Tm = zeros(2, 2)
    C = zeros(4, 3)
    ws = PureBLAS.WYApplyWorkspace{Float64}(4, 2, 3)
    @test_throws ArgumentError PureBLAS.wy_apply!('X', C, V, Tm, ws)
end

@testitem "wy_t!/wy_apply!: zero-allocation after warmup" setup = [WYHelpers] begin
    using PureBLAS, Random
    Random.seed!(404)
    m, n = 64, 20
    A0 = randn(m, n)
    Af = copy(A0); tau_stored = zeros(n)
    PureBLAS.qr_unblocked!(Af, tau_stored)
    V = explicit_v_panel(Af, n)
    tau = lapack_tau(tau_stored)
    Tm = zeros(n, n); G = zeros(n, n)
    C = copy(A0)
    ws = PureBLAS.WYApplyWorkspace{Float64}(m, n, n)

    PureBLAS.wy_t!(Tm, V, tau, G)                    # warm up
    PureBLAS.wy_apply!('T', C, V, Tm, ws)
    # Measured through a function barrier, per req#10: at top level the operands are `Any`-typed and
    # the first compile of each such call site caches a method instance, which reports as allocation
    # a caller passing concrete types never pays. `wy_apply!` reaches gemm, whose SME route is behind
    # a function pointer (one dynamic dispatch), so this call site is where that shows.
    steady(f, args...) = (f(args...); @allocated f(args...))
    @test steady(PureBLAS.wy_t!, Tm, V, tau, G) == 0
    @test steady(PureBLAS.wy_apply!, 'T', C, V, Tm, ws) == 0
    @test steady(PureBLAS.wy_apply!, 'N', C, V, Tm, ws) == 0
end

@testitem "getrf: subnormal pivot gives finite multipliers" begin
    using PureBLAS, LinearAlgebra
    # 1/pivot overflows for a subnormal pivot; the multipliers A[i,1]/pivot are ≤ 1 and must stay finite.
    @testset "$T n=$n" for T in (Float64, Float32, ComplexF64, ComplexF32), n in (4, 40, 200)
        R = real(T); tiny = floatmin(R) / 64
        A = randn(T, n, n) + n * I; A[:, 1] = T.(range(R(1), R(2); length = n)) .* (T <: Complex ? (1 + im) * tiny : tiny)
        A[1, 1] *= -1                                       # the pivot is the last row, |2 tiny|
        F = copy(A); ip = zeros(Int, n); PureBLAS.getrf!(F, ip)
        @test ip[1] == n
        col = A[:, 1]
        for i in 1:n                                        # every row exchange, later pivots included
            col[i], col[ip[i]] = col[ip[i]], col[i]
        end
        @test all(isfinite, F)
        @test F[2:n, 1] ≈ col[2:n] ./ col[1] rtol = 4eps(R)
    end
end

@testitem "getrf (LU) vs LAPACK — square/tall/wide, factor + ipiv + P·A=L·U" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK
    maxe(x, y) = maximum(abs.(x .- y)) / max(maximum(abs.(y)), 1.0e-300)
    function recon(A0, F, ipiv)                       # P·A ≈ L·U
        m, n = size(F); k = min(m, n)
        L = [i > j ? F[i, j] : (i == j ? 1.0 : 0.0) for i in 1:m, j in 1:k]
        U = [i <= j ? F[i, j] : 0.0 for i in 1:k, j in 1:n]
        PA = copy(A0)
        for i in 1:k
            ip = ipiv[i]
            if ip != i
                tmp = PA[i, :]; PA[i, :] = PA[ip, :]; PA[ip, :] = tmp
            end
        end
        maxe(L * U, PA)
    end
    @testset "$m×$n" for (m, n) in ((1, 1), (8, 8), (40, 25), (64, 64), (129, 96), (200, 200), (96, 160), (600, 513))
        A0 = randn(m, n)
        F = copy(A0); ip = zeros(Int, min(m, n)); PureBLAS.getrf!(F, ip)
        Fl = copy(A0); _, ipl, _ = LAPACK.getrf!(Fl)                  # LAPACK reference
        @test maxe(F, Fl) < 1.0e-11                                    # same factorization
        @test ip == ipl                                             # same pivot sequence
        @test recon(A0, F, ip) < 1.0e-11                              # P·A = L·U
    end
    @test_throws DimensionMismatch PureBLAS.getrf!(randn(5, 5), zeros(Int, 2))
end

# REGRESSION: getrf!'s padded scratch, factored DESCENDING in one task.
#
# THE BUG. `getrf!` copies A into a per-task scratch when `m >= 512 && stride(A,2) % 512 == 0`, to
# escape the aliased leading dimension. The copy strode by `R = m + 8`; `_getrf_core!` factored
# `view(b, 1:m, 1:n)`, which strides by `size(b, 1)`. The scratch is REUSED whenever it is already big
# enough, so after a LARGER call the two strides disagree and the columns are written to addresses the
# factorization does not read. Silent wrong answer: no throw, no NaN, no `info`. Measured 1024-then-512
# in one task: relative error **140** on ‖P·L·U − A‖.
#
# WHY NOTHING CAUGHT IT. Every ladder in this file ASCENDS, and on an ascending ladder the scratch is
# regrown at each step so `size(b, 1)` happens to equal `m + 8` every time. The defect is invisible
# unless one task goes big THEN small. The item above stops at 600×513 and never revisits a smaller
# padded size, so it cannot reach this at all.
#
# The check is ABSOLUTE — rebuild P·L·U and compare to the input — so it cannot pass by agreeing with a
# reference that was computed in the same polluted task. Order matters: the sizes below MUST stay in
# this order and MUST stay in one testitem, because the per-task scratch is the state under test.
@testitem "getrf! — DESCENDING padded ladder in one task: P·L·U = A (scratch stride regression)" begin
    using PureBLAS, LinearAlgebra
    # ‖P·L·U − A‖∞ / ‖A‖∞ from getrf!'s own output, undoing the interchanges last-pivot-first.
    function plu_relerr(A0)
        T = eltype(A0); m, n = size(A0); k = min(m, n)
        F = copy(A0); ipiv = zeros(Int, k)
        _, _, info = PureBLAS.getrf!(F, ipiv)
        L = Matrix{T}(I, m, k); U = zeros(T, k, n)
        for j in 1:n, i in 1:m
            i <= j ? (i <= k && (U[i, j] = F[i, j])) : (j <= k && (L[i, j] = F[i, j]))
        end
        R = L * U
        for p in k:-1:1
            q = ipiv[p]
            p == q || (
                for j in 1:n
                    R[p, j], R[q, j] = R[q, j], R[p, j]
                end
            )
        end
        return maximum(abs, R .- A0) / max(one(real(T)), maximum(abs, A0)), info
    end
    # Powers of two so `stride(A,2) % 512 == 0` holds and the padded path is actually taken. 768 is not
    # 512-aliased, so it skips the pad entirely and passes either way — kept so a failure localises.
    #
    # ASCENDING RUNS FIRST, and that order is load-bearing. Both arms share this testitem's task, so the
    # scratch is shared: run descending first and it leaves the buffer 1032 wide, which makes the
    # "ascending control" fail too. Measured with the fix disabled: descending 2 of 4 wrong AND ascending
    # 2 of 4 wrong, which tells you nothing about direction. Ascending-first keeps the buffer growing
    # monotonically, so that arm is a genuine control and only the descending arm can indict the stride.
    @testset "$T" for T in (Float64, ComplexF64)
        @testset "ascending (control — must pass even with the bug)" begin
            for n in (512, 768, 1024)
                A0 = randn(T, n, n) + n * I
                e, info = plu_relerr(A0)
                @test iszero(info)
                @test e < 1.0e-10
            end
        end
        @testset "descending (the regression)" begin
            for n in (1024, 768, 512)
                A0 = randn(T, n, n) + n * I
                e, info = plu_relerr(A0)
                @test iszero(info)
                @test e < 1.0e-10
            end
        end
    end
end

@testitem "potrf — ForwardDiff AD through the factor" begin
    using PureBLAS, LinearAlgebra, ForwardDiff
    # L[1,1] of [[x+4, 1],[1, 3]] = sqrt(x+4); d/dx = 1/(2 sqrt(x+4))
    f(x) = (A = [x + 4.0 1.0; 1.0 3.0]; PureBLAS.potrf!(A; uplo = 'L')[1, 1])
    @test ForwardDiff.derivative(f, 1.0) ≈ 0.5 / sqrt(5.0) rtol = 1.0e-10
    # gradient of logdet via Cholesky: logdet(A) = 2 Σ log(L[i,i])
    g(v) = (A = [v[1] + 5.0 1.0; 1.0 v[2] + 5.0]; L = PureBLAS.potrf!(A; uplo = 'L'); 2 * (log(L[1, 1]) + log(L[2, 2])))
    gr = ForwardDiff.gradient(g, [1.0, 2.0])
    @test all(isfinite, gr)
end

@testitem "gesvd (SVD) vs LAPACK — square/tall/wide, σ + reconstruction + orthogonality" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(20)
    maxe(A, B) = maximum(abs.(A .- B))
    @testset "$m×$n" for (m, n) in (
            (1, 1), (2, 2), (8, 8), (40, 25), (64, 64),
            (129, 96), (200, 200), (96, 160), (300, 257),
        )
        A0 = randn(m, n)
        sref = svdvals(A0)
        # full factorization
        U, S, Vt = PureBLAS.gesvd!(copy(A0))
        @test maxe(S, sref) / maximum(sref) < 1.0e-11                  # singular values match LAPACK
        @test maxe(U * Diagonal(S) * Vt, A0) < 1.0e-10                 # A = U Σ Vᵀ
        @test maxe(U' * U, Matrix(I, size(U, 2), size(U, 2))) < 1.0e-10   # U orthonormal columns
        @test maxe(Vt * Vt', Matrix(I, size(Vt, 1), size(Vt, 1))) < 1.0e-10  # Vᵀ orthonormal rows
        # values-only path
        Sv = PureBLAS.gesvd!(copy(A0); want_vectors = false)[1]
        @test maxe(Sv, sref) / maximum(sref) < 1.0e-11
    end
end

@testitem "gebrd real: the fused panel agrees with the two-sweep panel, and the driver that uses it does not allocate" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(21)
    # Panel level, at a size no residency predicate has to admit: both panels reduce the same block.
    @testset "panel $mm×$nn" for (mm, nn) in ((60, 50), (37, 37), (9, 9))
        nb = 8
        A0 = randn(mm, nn)
        run(f, tmplen) = begin
            As = copy(A0); d = zeros(nb); e = zeros(nb); tq = zeros(nb); tp = zeros(nb)
            X = zeros(mm, nb); Y = zeros(nn, nb)
            f(As, d, e, tq, tp, X, Y, nb, zeros(nn), zeros(tmplen))
            # X[r, c] with r <= c is panel scratch that no later step reads; a zero reflector
            # leaves it unset in the fused panel.
            (As, d, e, tq, tp, tril(X, -1), Y)
        end
        ref = run(PureBLAS._labrd!, nb)
        fus = run(PureBLAS._labrd_fused!, 4 * nb)
        for (r, f) in zip(ref, fus)
            @test isapprox(r, f; rtol = 1.0e-11, atol = 1.0e-12)
        end
    end
    # Driver level, at the smallest order whose first panels take the fused route on this machine.
    n = isqrt(PureBLAS._L2_BYTES ÷ sizeof(Float64)) + 2 * PureBLAS._brd_nb() + 8
    if n <= 1024
        @test PureBLAS._brd_fuse(n, n, PureBLAS._brd_nb(), Float64)
        A0 = randn(n, n); sref = svdvals(A0)
        U, S, Vt = PureBLAS.gesvd!(copy(A0))
        @test maximum(abs, S .- sref) / sref[1] < 1.0e-11
        @test opnorm(U * Diagonal(S) * Vt - A0, 1) / opnorm(A0, 1) < 1.0e-11
        d = zeros(n); e = zeros(n); tq = zeros(n); tp = zeros(n); A = copy(A0)
        brd!(A, d, e, tq, tp) = (PureBLAS.gebrd!(A, d, e, tq, tp); nothing)
        brd!(A, d, e, tq, tp); copyto!(A, A0)
        @test (@allocated brd!(A, d, e, tq, tp)) == 0
    end
end

@testitem "zgesvd (complex SVD) vs LAPACK — U/S/Vᴴ residual + orthonormality, scaled + rank-deficient" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(202)
    # residual ‖A−U·Σ·Vᴴ‖/(‖A‖·max(m,n)·eps), orthonormality ‖UᴴU−I‖, ‖VᴴV−I‖ (all ≲ O(1)·eps units).
    function chk(A)
        m, n = size(A); mn = min(m, n); T = eltype(A); R = real(T)
        U, S, Vt = PureBLAS.gesvd!(copy(A))
        sref = svdvals(A)
        sc = max(opnorm(A), floatmin(R)) * max(m, n) * eps(R)
        resid = opnorm(U * Diagonal(S) * Vt - A) / sc
        orthU = opnorm(U' * U - I) / (mn * eps(R))
        orthV = opnorm(Vt * Vt' - I) / (mn * eps(R))
        verr = maximum(abs, S .- sref) / max(maximum(sref), floatmin(R))
        return resid, orthU, orthV, verr
    end
    @testset "$T $m×$n" for T in (ComplexF64, ComplexF32),
            (m, n) in (
                (2, 2), (4, 4), (8, 8), (32, 32), (64, 64), (128, 128),
                (8, 4), (4, 8), (64, 40), (40, 64), (129, 96), (96, 129),
            )
        tol = T === ComplexF64 ? 64.0 : 512.0
        resid, orthU, orthV, verr = chk(randn(T, m, n))
        @test resid < tol
        @test orthU < tol
        @test orthV < tol
        @test verr < tol * eps(real(T))
    end
    @testset "$T scaled ‖A‖=$s" for T in (ComplexF64, ComplexF32), s in (1.0e-10, 1.0e-14, 1.0e8)
        resid, orthU, orthV, verr = chk(randn(T, 48, 48) .* T(s))
        @test resid < 128 && orthU < 128 && orthV < 128
    end
    @testset "$T rank-deficient / large-imag" for T in (ComplexF64, ComplexF32)
        A = randn(T, 32, 20); A[:, 12:20] .= 0                       # exact zero singular values
        r = chk(A); @test r[1] < 128 && r[2] < 128 && r[3] < 128
        # Repeated/exact-clustered σ: routed through the D&C path (every n ≥ 2). The simplified
        # forward-only bdsqr! does NOT converge on tightly-clustered σ — a PRE-EXISTING limitation
        # shared by the real Float64 gesvd path (bdsqr! is uarch-shared); D&C (bdsdc!) handles them.
        Q1 = Matrix(qr(randn(T, 128, 128)).Q); Q2 = Matrix(qr(randn(T, 128, 128)).Q)
        Arep = Q1 * Diagonal(T[fill(3.0, 40); fill(1.0, 48); fill(0.05, 40)]) * Q2'   # repeated σ
        r = chk(Arep); @test r[1] < 256 && r[2] < 256 && r[3] < 256
        Abig = randn(T, 32, 32) .+ T(0, 100) .* randn(T, 32, 32)      # large imaginary parts
        r = chk(Abig); @test r[1] < 128 && r[2] < 128 && r[3] < 128
    end
    @testset "values-only path matches" begin
        A = randn(ComplexF64, 50, 30)
        Sv = PureBLAS.gesvd!(copy(A); want_vectors = false)[1]
        @test maximum(abs, Sv .- svdvals(A)) / maximum(svdvals(A)) < 1.0e-11
    end
end

@testitem "syev (symmetric eigen) vs LAPACK — eigenvalues + residual + orthonormality, both uplo + stress" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(21)
    # ‖A·V − V·Diag(w)‖ / (‖A‖·n·eps) and ‖V'V − I‖ / (n·eps): sidesteps eigenvector non-uniqueness.
    function checkpair(Afull, w, Z)
        n = size(Afull, 1); nA = opnorm(Afull); sc = max(nA, 1.0) * n * eps()
        resid = opnorm(Afull * Z - Z * Diagonal(w)) / sc
        orth = opnorm(Z' * Z - I) / (n * eps())
        return resid, orth
    end
    @testset "$(uplo) n=$n" for n in (4, 16, 64, 128), uplo in ('L', 'U')
        A0 = randn(n, n); A0 = A0 + A0'
        S = Symmetric(A0, Symbol(uplo))
        Afull = Matrix(S)
        wref = eigvals(S)
        # jobz='V' — eigenvalues + vectors
        w, Z, info = PureBLAS._syev!('V', uplo, copy(Afull))
        @test info == 0
        @test maximum(abs, w .- wref) / max(1.0, maximum(abs, wref)) < 1.0e-12   # eigenvalues match LAPACK
        @test issorted(w)                                                       # ascending
        resid, orth = checkpair(Afull, w, Z)
        @test resid < 32                                                        # residual ≲ 32·n·eps·‖A‖
        @test orth < 32                                                         # orthonormality ≲ 32·n·eps
        # jobz='N' — eigenvalues only (same values)
        wN, _, iN = PureBLAS._syev!('N', uplo, copy(Afull))
        @test iN == 0
        @test maximum(abs, wN .- wref) / max(1.0, maximum(abs, wref)) < 1.0e-12
    end
    @testset "stress: eps-clustered spectrum" begin
        n = 60
        Q = Matrix(qr(randn(n, n)).Q)                         # random orthogonal
        dvals = [1.0 + (k - 1) * eps() for k in 1:n]          # spacings = eps (deflation-tolerance stress)
        A = Symmetric(Q * Diagonal(dvals) * Q')
        Afull = Matrix(A)
        w, Z, info = PureBLAS._syev!('V', 'L', copy(Afull))
        @test info == 0
        @test maximum(abs, w .- eigvals(A)) < 1.0e-12
        resid, orth = checkpair(Afull, w, Z)
        @test resid < 64 && orth < 64
    end
    @testset "stress: glued Wilkinson W21+" begin
        # Two glued Wilkinson W21+ blocks: many pathologically-close eigenvalue pairs.
        m = 21
        wdiag = Float64[abs(k - (m + 1) ÷ 2) for k in 1:m]    # [10,9,…,1,0,1,…,9,10]
        n = 2m
        d = vcat(wdiag, wdiag)
        A = zeros(n, n)
        for i in 1:n
            A[i, i] = d[i]
        end
        for i in 1:(n - 1)
            i == m && continue                                # weak glue link between the two blocks
            A[i + 1, i] = 1.0; A[i, i + 1] = 1.0
        end
        A[m + 1, m] = 1.0e-3; A[m, m + 1] = 1.0e-3                    # faint coupling
        S = Symmetric(A, :L); Afull = Matrix(S)
        w, Z, info = PureBLAS._syev!('V', 'L', copy(Afull))
        @test info == 0
        @test maximum(abs, w .- eigvals(S)) < 1.0e-10
        resid, orth = checkpair(Afull, w, Z)
        @test resid < 128 && orth < 128
    end
end

@testitem "syev Float32 (native) vs LAPACK — eigenvalues + residual + orthonormality, both uplo" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(31)
    function checkpair(Afull, w, Z, R)
        n = size(Afull, 1); nA = opnorm(Afull); sc = max(nA, one(R)) * n * eps(R)
        resid = opnorm(Afull * Z - Z * Diagonal(w)) / sc
        orth = opnorm(Z' * Z - I) / (n * eps(R))
        return resid, orth
    end
    @testset "$(uplo) n=$n" for n in (4, 17, 64, 128), uplo in ('L', 'U')
        A0 = randn(Float32, n, n); A0 = A0 + A0'
        S = Symmetric(A0, Symbol(uplo)); Afull = Matrix(S)
        wref = eigvals(Symmetric(Float64.(Afull)))                     # F64 LAPACK reference
        w, Z, info = PureBLAS._syev!('V', uplo, copy(Afull))
        @test info == 0
        @test eltype(w) === Float32 && eltype(Z) === Float32
        @test issorted(w)
        @test maximum(abs, Float64.(w) .- wref) / max(1.0, maximum(abs, wref)) < 1.0e-4
        resid, orth = checkpair(Afull, w, Z, Float32)
        @test resid < 64 && orth < 64
        wN, _, iN = PureBLAS._syev!('N', uplo, copy(Afull))            # values-only (sterf)
        @test iN == 0
        @test maximum(abs, Float64.(wN) .- wref) / max(1.0, maximum(abs, wref)) < 1.0e-4
    end
end

@testitem "_unmtr!: Q·C and Qᴴ·C agree with the reflectors applied one by one, at every block width" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    Random.seed!(77)
    @test all(nc -> P._unmtr_nb(nc) >= 8 && P._unmtr_nb(nc) % 8 == 0, 1:5000)
    @test issorted(P._unmtr_nb.(1:5000))
    @testset "$T n=$n nc=$nc" for T in (ComplexF64, ComplexF32), (n, nc) in ((2, 3), (9, 1), (23, 70), (70, 70), (150, 40), (150, 300))
        R = real(T)
        G = randn(T, n, n); A = G + G'
        d = zeros(R, n); e = zeros(R, n - 1); tau = zeros(T, n - 1)
        P._hetrd!(A, d, e, tau)
        Q = Matrix{T}(I, n, n)
        for i in (n - 1):-1:1                       # Q = H_1·…·H_{n-1}, H_i = I − τ_i·v·vᴴ
            v = zeros(T, n); v[i + 1] = 1; v[(i + 2):n] .= A[(i + 2):n, i]
            Q .-= tau[i] .* v .* (v' * Q)
        end
        @test opnorm(Q' * Q - I) <= 50 * n * eps(R)
        C = randn(T, n, nc)
        @test opnorm(P._unmtr!(A, tau, copy(C); side = 'L', trans = 'N') - Q * C) <= 50 * n * eps(R) * opnorm(C)
        @test opnorm(P._unmtr!(A, tau, copy(C); side = 'L', trans = 'C') - Q' * C) <= 50 * n * eps(R) * opnorm(C)
    end
end

@testitem "heev (Hermitian eigen) vs LAPACK — ComplexF64/F32, residual + orthonormality, both uplo" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(32)
    # _heev! is generic: on ComplexF32 it computes natively (Float32 eigenvalues, ComplexF32 vectors) —
    # the mixed-precision promotion is only in the C-ABI cheev shim, not the engine. Check at native eps(R).
    function checkpair(Afull, w, Z, R)
        n = size(Afull, 1); nA = opnorm(Afull); sc = max(nA, one(R)) * n * eps(R)
        resid = opnorm(Afull * Z - Z * Diagonal(complex(w))) / sc
        orth = opnorm(Z' * Z - I) / (n * eps(R))
        return resid, orth
    end
    @testset "$T $(uplo) n=$n" for T in (ComplexF64, ComplexF32),
            n in (2, 4, 16, 64, 128), uplo in ('L', 'U')

        B0 = randn(T, n, n); A0 = B0 + B0'
        S = Hermitian(A0, Symbol(uplo)); Afull = Matrix(S)
        R = real(T)
        wref = eigvals(Hermitian(ComplexF64.(Afull)))                 # F64 LAPACK reference
        w, Z, info = PureBLAS._heev!('V', uplo, copy(Afull))
        @test info == 0
        @test eltype(w) === R && eltype(Z) === T                       # native element type
        @test issorted(w)
        vtol = R === Float64 ? 1.0e-11 : 1.0e-4
        @test maximum(abs, Float64.(w) .- wref) / max(1.0, maximum(abs, wref)) < vtol
        resid, orth = checkpair(Afull, w, Z, R)
        @test resid < 64 && orth < 64
        wN, _, iN = PureBLAS._heev!('N', uplo, copy(Afull))           # values-only (sterf)
        @test iN == 0
        @test maximum(abs, Float64.(wN) .- wref) / max(1.0, maximum(abs, wref)) < vtol
    end
end

@testitem "sterf (tridiagonal eigenvalues, values-only) vs LAPACK" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(33)
    @testset "$T n=$n" for T in (Float64, Float32), n in (1, 2, 10, 31, 128, 257)
        A = randn(T, n, n); A = A + A'
        d = Vector{T}(undef, n); e = Vector{T}(undef, max(n - 1, 1)); tau = Vector{T}(undef, max(n - 1, 1))
        PureBLAS._sytd2_lower!(copy(Symmetric(A, :L) |> Matrix), d, e, tau)   # tridiagonalize
        info = PureBLAS._sterf!(d, e)
        @test info == 0
        @test issorted(d)
        wref = eigvals(Symmetric(Float64.(A)))
        tol = T === Float64 ? 1.0e-11 : 1.0e-4
        @test maximum(abs, Float64.(d) .- wref) / max(1.0, maximum(abs, wref)) < tol
    end
end

@testitem "lq (LQ) vs LAPACK — gelqf L·Q reconstruct, orglq orthonormal rows, ormlq apply" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK
    maxe(x, y) = maximum(abs.(x .- y)) / max(maximum(abs.(y)), 1.0e-300)
    @testset "$T $m×$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n) in ((1, 1), (8, 8), (25, 40), (64, 64), (96, 129), (60, 60))

        A0 = randn(T, m, n)
        F = copy(A0); tau = zeros(T, min(m, n)); PureBLAS.gelqf!(F, tau)
        # LAPACK reference: gelqf produces the SAME τ convention → compare L directly (lower trapezoid).
        Fl = copy(A0); tl = LAPACK.gelqf!(Fl)[2]
        k = min(m, n)
        @test maxe(abs.(tril(F)[:, 1:k]), abs.(tril(Fl)[:, 1:k])) < 100 * eps(real(T))
        # Reconstruct A = L·Q by forming Q (orglq) on the min(m,n)×n reflector rows.
        mq = k
        Qrows = copy(F)[1:mq, :]                        # first mq rows hold reflectors + tau[1:mq]
        Q = PureBLAS.orglq!(Qrows, tau[1:mq])
        @test maxe(Q * Q', Matrix{T}(I, mq, mq)) < 200 * eps(real(T))   # orthonormal rows
        L = tril(F)[:, 1:k]
        @test maxe(L * Q, A0) < 200 * eps(real(T))                      # L·Q = A
        # ormlq: apply Qᴴ then Q to a matrix, round-trips. side='L' applies the ORDER-n Q (of which orglq's
        # thin mq×n is the leading rows), so C is n×7 and Q·Qᴴ·C = C (full n×n orthogonal round-trip).
        C = randn(T, n, 7)
        trN = 'N'; trC = T <: Complex ? 'C' : 'T'
        C1 = PureBLAS.ormlq!('L', trC, copy(F)[1:mq, :], tau[1:mq], copy(C))
        C2 = PureBLAS.ormlq!('L', trN, copy(F)[1:mq, :], tau[1:mq], copy(C1))
        @test maxe(C2, C) < 200 * eps(real(T))
    end
end

# Bunch-Kaufman is a PIVOTED factorization, so the test has to constrain the PIVOTS, and until this
# item was rewritten nothing did. The old version factored with PureBLAS and solved with PureBLAS,
# then checked ‖A·X−B‖ — a closed loop that ANY self-consistent pivot sequence passes, including a
# numerically terrible one. It also used only well-conditioned randoms, so the 2×2-pivot branches of
# both `_sytf2_*` and `_sytrs_*` were barely reached. Three additions fix that, and they are what a
# blocked `dlasyf` port has to be built against:
#
#   1. CROSS-SOLVE, both directions. PureBLAS factor → `LAPACK.sytrs!`, and `LAPACK.sytrf!` →
#      PureBLAS solve. This IS a P·L·D·Lᵀ·Pᵀ reconstruction, performed by an independent
#      implementation, so it pins the `ipiv` encoding in BOTH the writing and the reading direction
#      without a hand-written extractor that would just reimplement the convention under test.
#   2. MULTIPLIER + BACKWARD-ERROR BOUNDS, both calibrated against LAPACK on the same input.
#      Cross-solve alone still admits a *valid but poor* pivot — one that stays self-consistent but
#      divides by a near-zero and blows up ‖L‖. NOTE the bound here is comparative, not the textbook
#      |l_ij| ≤ 1/(1−α) ≈ 2.781: that is the Bunch-PARLETT (complete-pivoting) bound. Bunch-KAUFMAN
#      *partial* pivoting bounds the growth factor but leaves ‖L‖ genuinely unbounded — which is the
#      entire reason `sytrf_rook` exists. Asserting 2.781 fails on ordinary random input (measured
#      2.87–4.94 against the known-good unblocked kernel). What IS true, measured over every cell
#      below: PureBLAS's max|L| equals LAPACK's to a ratio of 1.00, and the solve backward error is
#      0.05·n·eps. The asserted slack (4× and 100·n·eps) is ~1000× looser than observed, so it can't
#      flake, while a mis-selected pivot moves both by orders of magnitude. The D entries of a 2×2
#      block are not multipliers, so they're skipped via `ipiv`.
#   3. HARD MATRIX CLASSES. `hollow` (zero diagonal) forces EVERY pivot to 2×2 with a search that
#      reaches an arbitrary row — the decisive class for a blocked kernel's panel boundary. `rankdef`
#      reaches the `max(absakk,colmax)==0 ⇒ info=k` branch, which no test touched before.
#
# Bit-exact `ipiv` vs LAPACK is deliberately NOT asserted: a blocked path re-associates the column
# update (one length-(k−1) gemv reduction vs k−1 successive axpys), so near-ties can rank
# differently, and PureBLAS's nb differs from OpenBLAS's ILAENV value regardless. It would be a flaky
# test on the one routine whose entire point is pivot selection.
@testitem "sytrf/hetrf: a NaN pivot is a 1×1 singular step, as in LAPACK" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    # A NaN diagonal makes every pivot comparison false; the last (lower) or first (upper) column must
    # still take a 1×1 step and report info, never a 2×2 step past the matrix edge.
    @testset "$T $ul n=$n" for T in (Float64, ComplexF64), ul in ('L', 'U'), n in (1, 2, 5, 200)
        Random.seed!(n); A = randn(T, n, n); A = A + A' + 2n * I
        j = ul == 'L' ? n : 1                                    # column reached last
        A[j, j] = NaN
        for (pb!, la!) in ((PureBLAS.sytrf!, LA.sytrf!), (PureBLAS.hetrf!, LA.hetrf!))
            T <: Real && pb! === PureBLAS.hetrf! && continue
            Ap = copy(A); ip = zeros(Int, n + 1)                 # one spare slot: an overrun lands there
            info = pb!(Ap, view(ip, 1:n); uplo = ul)
            _, ipl, infol = la!(ul, copy(A))
            @test ip[n + 1] == 0
            @test ip[1:n] == ipl
            @test info == infol
        end
    end
end

@testitem "bunchkaufman (sytrf/hetrf) — cross-solve vs LAPACK, growth bound, hollow + rank-deficient" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK
    # Backward-error tolerance, NOT the usual sqrt(eps)*100. Measured worst over every cell here is
    # 0.05·n·eps, so 100·n·eps keeps ~2000× headroom while being ~5 orders of magnitude tighter than
    # sqrt(eps)*100 — tight enough that a factorization with real growth cannot slip through.
    tol(::Type{T}, n) where {T} = 100 * max(n, 4) * eps(real(T))

    # Largest |L| entry, skipping the D entries of every 2×2 block (read off ipiv, both uplo).
    function maxmult(LD, ipiv, uplo, n)
        m = 0.0
        if uplo == 'L'
            k = 1
            while k <= n
                if ipiv[k] > 0                          # 1×1: column k below the diagonal is all L
                    for i in (k + 1):n
                        m = max(m, abs(LD[i, k]))
                    end
                    k += 1
                else                                    # 2×2 at (k,k+1): LD[k+1,k] is D, not L
                    for i in (k + 2):n
                        m = max(m, abs(LD[i, k]), abs(LD[i, k + 1]))
                    end
                    k += 2
                end
            end
        else
            k = n
            while k >= 1
                if ipiv[k] > 0
                    for i in 1:(k - 1)
                        m = max(m, abs(LD[i, k]))
                    end
                    k -= 1
                else                                    # 2×2 at (k-1,k): LD[k-1,k] is D, not L
                    for i in 1:(k - 2)
                        m = max(m, abs(LD[i, k - 1]), abs(LD[i, k]))
                    end
                    k -= 2
                end
            end
        end
        return m
    end

    # Every negative ipiv entry must come as an adjacent equal pair, oriented by uplo.
    function ipiv_wellformed(ipiv, uplo, n)
        k = uplo == 'L' ? 1 : n
        while uplo == 'L' ? k <= n : k >= 1
            p = ipiv[k]
            (1 <= abs(p) <= n) || return false
            if p > 0
                k += uplo == 'L' ? 1 : -1
            else
                j = uplo == 'L' ? k + 1 : k - 1
                (1 <= j <= n && ipiv[j] == p) || return false
                k += uplo == 'L' ? 2 : -2
            end
        end
        return true
    end

    @testset "$T n=$n uplo=$uplo herm=$herm cls=$cls" for T in (Float32, Float64, ComplexF32, ComplexF64),
            n in (1, 2, 5, 17, 49, 64, 100, 129, 200), uplo in ('L', 'U'),
            herm in (false, true), cls in (:generic, :hollow)

        (herm && !(T <: Complex)) && continue           # herm==sym for real; skip dup
        Random.seed!("sytrf-crosssolve T=$T n=$n uplo=$uplo herm=$herm cls=$cls")
        M = randn(T, n, n)
        A = herm ? (M + M') : (M + transpose(M))        # Hermitian / symmetric indefinite
        # hollow: a zero diagonal makes absakk==0 at every step, so the 1×1 tests can never fire and
        # EVERY pivot is 2×2 with imax an arbitrary row — the panel-boundary stress case.
        cls === :hollow && (A[diagind(A)] .= zero(T))

        ipiv = zeros(Int, n); LD = copy(A)
        info = herm ? PureBLAS.hetrf!(LD, ipiv; uplo = uplo) :
            PureBLAS.sytrf!(LD, ipiv; uplo = uplo)
        LDr = copy(A); ipr = zeros(Int, n)               # LAPACK's factor of the SAME matrix
        herm ? LAPACK.hetrf!(uplo, LDr, ipr) : LAPACK.sytrf!(uplo, LDr, ipr)

        @test ipiv_wellformed(ipiv, uplo, n)
        # Multiplier bound, calibrated against LAPACK's own pivot sequence on this exact input
        # (measured ratio 1.00 everywhere; 4× is slack, not a fitted threshold).
        @test maxmult(LD, ipiv, uplo, n) <=
            4 * maxmult(LDr, ipr, uplo, n) + sqrt(eps(real(T)))
        # zhetrf's D must stay real; a missing real() site shows up here exactly, no tolerance.
        herm && @test all(isreal, diag(LD))

        if info == 0
            B = randn(T, n, 3)
            # (1) PureBLAS factor → LAPACK solve. Independent reconstruction of P·L·D·Lᵀ·Pᵀ.
            Xl = copy(B)
            herm ? LAPACK.hetrs!(uplo, LD, ipiv, Xl) : LAPACK.sytrs!(uplo, LD, ipiv, Xl)
            @test norm(A * Xl - B) <= tol(T, n) * (norm(A) * norm(Xl) + norm(B))
            # (2) LAPACK factor → PureBLAS solve. Pins the READING side of the ipiv convention.
            Xr = copy(B)
            herm ? PureBLAS.hetrs!(LDr, ipr, Xr; uplo = uplo) :
                PureBLAS.sytrs!(LDr, ipr, Xr; uplo = uplo)
            @test norm(A * Xr - B) <= tol(T, n) * (norm(A) * norm(Xr) + norm(B))
        end
    end

    # BLOCKED panel, called BY NAME with an explicit nb. Going through `sytrf!` would tie coverage to
    # the host's measured nb and to n crossing it; this sweeps `nb in 2:12`, which hits EVERY panel-
    # boundary parity — so the k=nb-1/kstep=2 case (the one that touches W's last column) and the
    # "2×2 deferred to the next panel" case both occur many times with no per-cell reasoning. The
    # hollow class matters most here: a zero diagonal forces every pivot to 2×2 with a search that
    # reaches an arbitrary row, which is exactly what a panel boundary can get wrong.
    @testset "blocked $T n=$n nb=$nb cls=$cls uplo=$uplo herm=$hm" for
        T in (Float64, Float32, ComplexF64, ComplexF32),
            n in (7, 13, 40, 100, 129), nb in 2:12, cls in (:generic, :hollow, :rankdef),
            uplo in ('L', 'U'), hm in (false, true)

        nb >= n && continue
        (hm && !(T <: Complex)) && continue      # herm == sym for real; skip the duplicate
        Random.seed!("sytrf-blocked T=$T n=$n nb=$nb cls=$cls hm=$hm")
        M = randn(T, n, n); A = hm ? (M + M') : (M + transpose(M))
        cls === :hollow && (A[diagind(A)] .= zero(T))
        if cls === :rankdef
            B0 = randn(T, n, max(1, n - 3))
            A = hm ? (B0 * B0') : (B0 * transpose(B0))
        end

        ip = zeros(Int, n); LD = copy(A)
        info = uplo == 'L' ? PureBLAS._sytrf_blocked_lower!(LD, ip, nb, hm) :
            PureBLAS._sytrf_blocked_upper!(LD, ip, nb, hm)
        @test ipiv_wellformed(ip, uplo, n)
        @test all(isfinite, LD)
        # zhetrf's D must be EXACTLY real. Measured 0.0 against LAPACK on every cell, so no
        # tolerance — this is the assertion that catches a missing real() site, and it is the same
        # class of bug the unblocked kernel was carrying (see the header of this testitem).
        hm && @test all(isreal, diag(LD))
        if info == 0
            Bv = randn(T, n, 3); X = copy(Bv)
            # independent P·L·D·Lᴴ·Pᵀ reconstruction, performed by LAPACK
            hm ? LAPACK.hetrs!(uplo, LD, ip, X) : LAPACK.sytrs!(uplo, LD, ip, X)
            @test norm(A * X - Bv) <= tol(T, n) * (norm(A) * norm(X) + norm(Bv))
        end
    end

    # Rank-deficient / exactly-singular: reaches the `max(absakk,colmax)==0 ⇒ info=k` branch, which
    # nothing else in the suite touches (every other item adds n*I to stay well away from it).
    @testset "singular $T n=$n uplo=$uplo" for T in (Float32, Float64, ComplexF64),
            n in (8, 60), uplo in ('L', 'U')

        Random.seed!("sytrf-singular T=$T n=$n uplo=$uplo")
        B = randn(T, n, n - 3); A = B * transpose(B)     # rank n-3, symmetric
        LD = copy(A); ipiv = zeros(Int, n)
        info = PureBLAS.sytrf!(LD, ipiv; uplo = uplo)
        @test all(isfinite, LD)                          # must not NaN/Inf out
        @test ipiv_wellformed(ipiv, uplo, n)

        c = n ÷ 2                                        # exactly-zero row/column ⇒ info names it
        A2 = randn(T, n, n); A2 = A2 + transpose(A2)
        A2[:, c] .= zero(T); A2[c, :] .= zero(T)
        LD2 = copy(A2); ip2 = zeros(Int, n)
        info2 = PureBLAS.sytrf!(LD2, ip2; uplo = uplo)
        @test info2 > 0
        @test all(isfinite, LD2)
    end
end

@testitem "geqp3 (pivoted QR) vs LAPACK — A·P = Q·R reconstruct, |R| non-increasing" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK
    maxe(x, y) = maximum(abs.(x .- y)) / max(maximum(abs.(y)), 1.0e-300)
    # The shapes sit on both sides of the entry rule, sized from its own terms: `w` is the narrowest
    # panel and `s` the smallest square that takes the panels. Past the four small ones come the
    # squares around `s` and one whose pivot count `w` does not divide; with a panel width of 8 or 16
    # the last four are a tall and a wide operand that take the panels, then a tall one with too few
    # columns for a panel and a wide one with the fewest rows a panel can run on.
    w = PureBLAS._geqp3_nbmin()
    s = findfirst(n -> PureBLAS._geqp3_blocked(n, n), 1:1000)
    @testset "$T $m×$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n) in (
                (6, 6), (40, 25), (25, 40), (50, 50), (s - 1, s - 1), (s, s), (s + 5, s + 5),
                (4s, 3w), (4w, 8s), (4s, 2w - 1), (2w, 8s),
            )

        A0 = randn(T, m, n)
        F = copy(A0); jpvt = zeros(Int, n); tau = zeros(T, min(m, n))
        PureBLAS.geqp3!(F, jpvt, tau)
        k = min(m, n)
        # Rebuild Q from the reflectors (standard τ: H_i = I − τ v vᴴ) and check A[:,jpvt] = Q·R.
        R = [i <= j ? F[i, j] : zero(T) for i in 1:m, j in 1:n]
        Q = Matrix{T}(I, m, m)
        for i in 1:k                                    # Q = H_1·H_2···H_k (right-multiply from I, in order)
            v = zeros(T, m); v[i] = one(T); v[(i + 1):m] = F[(i + 1):m, i]
            Q = Q - (tau[i] * Q * v) * v'
        end
        @test maxe(Q * R, A0[:, jpvt]) < 300 * eps(real(T))
        rdiag = [abs(R[i, i]) for i in 1:k]
        @test issorted(rdiag; rev = true) || maximum(diff(rdiag)) < 1.0e-6 * rdiag[1]  # non-increasing
    end
end

@testitem "geqp3: the entry rule picks the path, and the force knob moves it" begin
    using PureBLAS, LinearAlgebra, Random
    w = PureBLAS._geqp3_nbmin()
    blocked(m, n) = PureBLAS._geqp3_blocked(m, n)
    nlast = 2w + w ÷ 2
    knob = PureBLAS._FK["geqp3_blk_area"]
    old = knob[]
    try
        # The rule itself: at least 2w pivots, and, for a positive area, the rows times the columns
        # past 2w reaching it. Area 0 takes the panels wherever there are 2w pivots.
        knob[] = 0
        @test !blocked(2w - 1, 10^6)
        @test !blocked(10^6, 2w - 1)
        @test blocked(2w, 2w)
        a = 3w^2
        knob[] = a
        @test !blocked(10^6, 2w)                         # no columns past the narrowest layout
        @test blocked(a, 2w + 1)
        @test !blocked(a - 1, 2w + 1)
        @test blocked(2w, 2w + cld(a, 2w))
        @test !blocked(2w, 2w + cld(a, 2w) - 1)
        knob[] = -1
        s = findfirst(n -> blocked(n, n), 1:1000)
        # The unblocked loop and the blocked panels round differently, so the bits of a factor tell
        # which path produced it. Each shape is factored with the panels forced and with the unblocked
        # loop forced, and the unforced call must equal the arm the rule names. The last shape is tall
        # enough for a panel wider than `w`, with so few columns that its panel is narrowed to keep a
        # trailing block as wide as itself.
        @testset "$T $m×$n" for T in (Float32, Float64),
                (m, n) in (
                    (s - 1, s - 1), (s, s), (s + 5, s + 5), (4s, 3w), (4w, 8s), (4s, 2w - 1), (2w, 8s),
                    (cld(3 * PureBLAS._L2_BYTES, 8nlast), nlast),
                )

            Random.seed!(170)
            A0 = randn(T, m, n)
            knob[] = typemax(Int)
            U, ju, _ = PureBLAS.geqp3!(copy(A0))
            knob[] = 0
            @test iszero(PureBLAS._geqp3_blk_area())
            B, jb, _ = PureBLAS.geqp3!(copy(A0))
            @test (U != B) == (min(m, n) >= 2w)             # below 2w pivots no panel runs
            @test ju == jb
            @test isapprox(abs.(triu(U)), abs.(triu(B)); rtol = sqrt(eps(T)))
            knob[] = -1
            S, _, _ = PureBLAS.geqp3!(copy(A0))
            @test S == (blocked(m, n) ? B : U)
        end
    finally
        knob[] = old
    end
end

@testitem "gels (least-squares / min-norm) vs LAPACK — overdetermined + underdetermined residual" begin
    using PureBLAS, LinearAlgebra
    tol(::Type{T}) where {T} = sqrt(eps(real(T))) * 100
    @testset "$T $m×$n trans=$trans" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n) in ((40, 20), (20, 40), (30, 30)), trans in ('N',)

        A = randn(T, m, n)
        p, q = size(A)                                  # op = A (trans N): p×q
        nrhs = 2
        B = zeros(T, max(p, q), nrhs); b0 = randn(T, p, nrhs); B[1:p, :] = b0
        PureBLAS.gels!(trans, copy(A), B)
        X = B[1:q, :]
        if p >= q                                       # overdetermined → normal equations Aᴴ(Ax−b)=0
            @test norm(A' * (A * X - b0)) <= tol(T) * (norm(A)^2 * norm(X) + norm(A) * norm(b0))
        else                                            # underdetermined → A·x = b exactly, min-norm
            @test norm(A * X - b0) <= tol(T) * (norm(A) * norm(X) + norm(b0))
        end
    end
end

@testitem "gecon/trcon/pocon (condition estimate) vs LAPACK" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK
    @testset "$T n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64), n in (5, 20, 50)
        A = randn(T, n, n) + n * I
        # gecon: estimate from LU vs LAPACK.gecon! on the same factors.
        for nrm in ('1', 'I')
            an = opnorm(A, nrm == '1' ? 1 : Inf)
            LU = lu(copy(A))
            LUf = Matrix(LU.factors)
            rc = PureBLAS.gecon!(an, LUf, LU.ipiv; norm = nrm)
            rc_ref = LAPACK.gecon!(nrm, copy(LUf), real(T)(an))   # Julia's LAPACK wrapper wants '1'/'I' (not 'O')
            @test isapprox(rc, rc_ref; rtol = 1.0e-3)
        end
        # trcon: triangular condition vs LAPACK.trcon!.
        U = triu(A)
        rct = PureBLAS.trcon!(copy(U); uplo = 'U', diag = 'N', norm = '1')
        rct_ref = LAPACK.trcon!('1', 'U', 'N', copy(U))   # Julia's LAPACK wrapper wants '1'/'I' (not 'O')
        @test isapprox(rct, rct_ref; rtol = 1.0e-3)
        # pocon: SPD Cholesky condition; compare to reciprocal true condition (loose).
        SPD = A * A' + n * I
        Cf = PureBLAS.potrf!(copy(SPD); uplo = 'L')
        an = opnorm(SPD, 1)
        rcp = PureBLAS.pocon!(an, Cf; uplo = 'L')
        @test 0 < rcp <= 1
        @test isapprox(rcp, 1 / cond(SPD, 1); rtol = 0.5)   # estimator within ~2× of true rcond
    end
end

@testitem "gehrd (Hessenberg reduction) vs LAPACK — H = Qᴴ·A·Q reconstruct, orghr Q unitary" begin
    using PureBLAS, LinearAlgebra
    maxe(x, y) = maximum(abs.(x .- y)) / max(maximum(abs.(y)), 1.0e-300)
    # n=160 is ABOVE `_GEHRD_UNBLK_MAX` (128), so it is the only size here that reaches the blocked
    # driver — every smaller one exercises the unblocked reference path only. Without it the blocked
    # `gehrd!`/`_lahr2!` added for the geev gap would have shipped with no test coverage at all. The
    # real types route through the blocked path at that size; the complex ones stay unblocked by
    # design, so this one size covers both halves of the dispatch.
    @testset "$T n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64), n in (1, 2, 5, 20, 64, 160)
        A0 = randn(T, n, n)
        H = copy(A0); tau = zeros(T, max(n - 1, 0)); PureBLAS.gehrd!(H, 1, n, tau)
        Q = PureBLAS.orghr!(copy(H), 1, n, tau)
        @test maxe(Q' * Q, Matrix{T}(I, n, n)) < 500 * eps(real(T))         # Q unitary
        Hu = triu(H, -1)                                                     # upper Hessenberg part
        @test maxe(Q * Hu * Q', A0) < 500 * eps(real(T))                    # Q·H·Qᴴ = A
    end
end

@testitem "geev (general eigen) vs LAPACK — eigenvalues + A·V=V·Λ residual, real+complex, conj-pairs" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0xEE)
    evmatch(a, b) = (
        a = sort(collect(a); by = x -> (real(x), imag(x)));
        b = sort(collect(b); by = x -> (real(x), imag(x)));
        maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1)
    )
    # reconstruct the complex eigenvector matrix from real-packed VR (LAPACK conj-pair convention)
    function evecs_real(wr, wi, VR)
        n = length(wr); E = zeros(ComplexF64, n, n); j = 1
        while j <= n
            if wi[j] == 0
                E[:, j] = VR[:, j]
            else
                for i in 1:n
                    E[i, j] = VR[i, j] + im * VR[i, j + 1]; E[i, j + 1] = VR[i, j] - im * VR[i, j + 1]
                end
                j += 1
            end
            j += 1
        end
        E
    end
    @testset "real n=$n" for n in (2, 4, 8, 16, 32, 64)
        A = randn(n, n)
        wr, wi, VL, VR = PureBLAS.geev!('N', 'V', copy(A))
        λ = complex.(wr, wi); E = evecs_real(wr, wi, VR)
        @test maximum(abs.(A * E - E * Diagonal(λ))) / (opnorm(A, 1) * n * eps()) < 100
        @test evmatch(λ, eigvals(copy(A))) < 1.0e-8            # vs LinearAlgebra (OpenBLAS)
        wr2, wi2 = PureBLAS.geev!('N', 'N', copy(A))         # values-only path
        @test evmatch(complex.(wr2, wi2), λ) < 1.0e-10
    end
    @testset "conj-pair real n=$n" for n in (4, 8, 16)       # block rotations → guaranteed complex pairs
        B = zeros(n, n); i = 1
        while i + 1 <= n
            θ = randn(); a = randn()
            B[i, i] = a; B[i + 1, i + 1] = a; B[i, i + 1] = θ; B[i + 1, i] = -θ; i += 2
        end
        Q, _ = qr(randn(n, n)); A = Matrix(Q) * B * Matrix(Q)'
        wr, wi, VL, VR = PureBLAS.geev!('N', 'V', copy(A))
        @test count(!iszero, wi) > 0                          # actually has conjugate pairs
        E = evecs_real(wr, wi, VR)
        @test maximum(abs.(A * E - E * Diagonal(complex.(wr, wi)))) / (opnorm(A, 1) * n * eps()) < 100
        @test evmatch(complex.(wr, wi), eigvals(copy(A))) < 1.0e-8
    end
    @testset "complex n=$n" for n in (2, 4, 8, 16, 32)
        A = randn(ComplexF64, n, n)
        w, VL, VR = PureBLAS.geev!('N', 'V', copy(A))
        @test maximum(abs.(A * VR - VR * Diagonal(w))) / (opnorm(A, 1) * n * eps()) < 100
        @test evmatch(w, eigvals(copy(A))) < 1.0e-8
        w2, = PureBLAS.geev!('N', 'N', copy(A))
        @test evmatch(w2, w) < 1.0e-10
    end
    @test_throws ArgumentError PureBLAS.geev!('V', 'N', randn(4, 4))   # left vectors not implemented
end

@testitem "trevc! — clustered eigenvalues: back-substitution does not overflow" begin
    using PureBLAS, LinearAlgebra, Random
    # Diagonal entries 1 + δ·i·cis(0.3i) make the unscaled back-substitution grow like (1/δ)^n.
    resid(T, V, A) = maximum(norm(A * V[:, k] - T[k, k] * V[:, k]) / (opnorm(A, 1) * norm(V[:, k])) for k in axes(T, 1)) /
        eps(real(eltype(T)))
    for C in (ComplexF64, ComplexF32, Float64, Float32), (n, δ) in ((40, 1.0e-3), (200, 1.0e-6))
        Random.seed!(1)
        T = triu(randn(C, n, n))
        for i in 1:n
            T[i, i] = C(1 + δ * i * (C <: Complex ? cis(0.3i) : 1))
        end
        V = Matrix{C}(undef, n, n)
        PureBLAS.trevc!('R', 'A', T, nothing, V)
        Vl = LAPACK.trevc!('R', 'A', Int[], copy(T))
        @test all(isfinite, V)
        @test resid(T, V, T) <= max(100, 4 * resid(T, Vl, T))
        Z = Matrix(qr(randn(C, n, n)).Q)
        VB = copy(Z)
        PureBLAS.trevc!('R', 'B', T, nothing, VB)
        @test all(isfinite, VB)
        @test resid(T, VB, Z * T * Z') <= 100
    end
end

@testitem "gees (Schur) vs LAPACK — Z·T·Zᴴ=A reconstruction, Z orthonormal, real+complex" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x5C)
    evmatch(a, b) = (
        a = sort(collect(a); by = x -> (real(x), imag(x)));
        b = sort(collect(b); by = x -> (real(x), imag(x)));
        maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1)
    )
    @testset "real n=$n" for n in (2, 4, 8, 16, 32)
        A = randn(n, n)
        T, Z, w = PureBLAS.gees!('V', copy(A))
        @test maximum(abs.(Z * T * Z' - A)) / max(opnorm(A, 1), 1) < 1.0e-11    # A = Z·T·Zᵀ
        @test maximum(abs.(Z' * Z - I)) < 1.0e-12                                # Z orthonormal
        @test evmatch(w, eigvals(copy(A))) < 1.0e-8
        @test all(iszero, [T[i, j] for j in 1:n for i in (j + 2):n])              # quasi-upper-triangular
    end
    @testset "conj-pair real n=$n" for n in (4, 8, 16)
        B = zeros(n, n); i = 1
        while i + 1 <= n
            θ = randn(); a = randn(); B[i, i] = a; B[i + 1, i + 1] = a; B[i, i + 1] = θ; B[i + 1, i] = -θ; i += 2
        end
        Q, _ = qr(randn(n, n)); A = Matrix(Q) * B * Matrix(Q)'
        T, Z, w = PureBLAS.gees!('V', copy(A))
        @test maximum(abs.(Z * T * Z' - A)) / max(opnorm(A, 1), 1) < 1.0e-11
        @test maximum(abs.(Z' * Z - I)) < 1.0e-12
    end
    @testset "complex n=$n" for n in (2, 4, 8, 16, 32)
        A = randn(ComplexF64, n, n)
        T, Z, w = PureBLAS.gees!('V', copy(A))
        @test maximum(abs.(Z * T * Z' - A)) / max(opnorm(A, 1), 1) < 1.0e-11
        @test maximum(abs.(Z' * Z - I)) < 1.0e-12
        @test evmatch(w, eigvals(copy(A))) < 1.0e-8
        @test all(iszero, [T[i, j] for j in 1:n for i in (j + 1):n])              # upper-triangular (complex)
    end
end

@testitem "ggev (generalized eigen) vs LAPACK — (βA−αB)x residual, eigval match, conj-pair + infinite-eig" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x6617)
    # chordal metric on (α,β) — robust to infinite/huge eigenvalues (α/β on the Riemann sphere)
    chord(a, b, c, d) = abs(a * d - c * b) / (sqrt(abs2(a) + abs2(b)) * sqrt(abs2(c) + abs2(d)))
    function evmatch(a1, b1, a2, b2)
        n = length(a1); used = falses(n); w = 0.0
        for i in 1:n
            best = Inf; bj = 0
            for j in 1:n
                used[j] && continue
                d = chord(a1[i], b1[i], a2[j], b2[j]); d < best && (best = d; bj = j)
            end
            used[bj] = true; w = max(w, best)
        end
        w
    end
    packR(vr, ai) = (
        n = size(vr, 1); VC = zeros(ComplexF64, n, n); j = 1;
        while j <= n
            if iszero(ai[j])
                VC[:, j] = vr[:, j]; j += 1
            else
                VC[:, j] = vr[:, j] .+ im .* vr[:, j + 1]; VC[:, j + 1] = vr[:, j] .- im .* vr[:, j + 1]; j += 2
            end
        end; VC
    )
    function resid(A, B, al, be, VC)
        n = size(A, 1); w = 0.0
        for j in 1:n
            x = VC[:, j]
            d = norm(x) * (abs(be[j]) * opnorm(A, 1) + abs(al[j]) * opnorm(B, 1))
            d < eps() && continue
            w = max(w, norm(be[j] * (A * x) - al[j] * (B * x)) / d)
        end
        w
    end

    @testset "real random n=$n" for n in (6, 20, 40)
        A = randn(n, n); B = randn(n, n)
        ar, ai, be, vl, vr = PureBLAS.ggev!('N', 'V', copy(A), copy(B))
        @test size(vl, 2) == 0
        VC = packR(vr, ai)
        @test resid(A, B, complex.(ar, ai), be, VC) < 1.0e-11
        ar2, ai2, be2, _, _ = LA.ggev3!('N', 'V', copy(A), copy(B))
        @test evmatch(complex.(ar, ai), complex.(be), complex.(ar2, ai2), complex.(be2)) < 1.0e-10
    end
    @testset "real guaranteed conj-pairs n=$n" for n in (8, 20)
        Bp = zeros(n, n); i = 1
        while i + 1 <= n
            Bp[i, i] = randn(); Bp[i + 1, i + 1] = Bp[i, i]; Bp[i, i + 1] = randn(); Bp[i + 1, i] = -Bp[i, i + 1]; i += 2
        end
        Qr, _ = qr(randn(n, n)); A = Matrix(Qr) * Bp * Matrix(Qr)'
        M = randn(n, n); B = M'M + I                        # SPD, well conditioned
        ar, ai, be, _, vr = PureBLAS.ggev!('N', 'V', copy(A), copy(B))
        @test count(!iszero, ai) > 0                        # actually produced conjugate pairs
        @test resid(A, B, complex.(ar, ai), be, packR(vr, ai)) < 1.0e-11
    end
    @testset "real infinite eigenvalue (singular B)" begin
        n = 12
        A = randn(n, n); B = randn(n, n); B[:, n] .= 0; B[n, :] .= 0    # rank-deficient B → infinite eig
        ar, ai, be, _, vr = PureBLAS.ggev!('N', 'V', copy(A), copy(B))
        @test count(x -> abs(x) < 1.0e-10, be) >= 1           # at least one infinite eigenvalue (β≈0)
        @test resid(A, B, complex.(ar, ai), be, packR(vr, ai)) < 1.0e-9
    end
    @testset "complex n=$n" for n in (6, 20, 40)
        A = randn(ComplexF64, n, n); B = randn(ComplexF64, n, n)
        al, be, vl, vr = PureBLAS.ggev!('N', 'V', copy(A), copy(B))
        @test size(vl, 2) == 0
        @test resid(A, B, al, be, vr) < 1.0e-11
        al2, be2, _, _ = LA.ggev3!('N', 'V', copy(A), copy(B))
        @test evmatch(al, be, al2, be2) < 1.0e-10
    end
    @testset "eigenvalues-only path (jobvr='N') n=$n" for n in (10, 24)
        A = randn(n, n); B = randn(n, n)
        ar, ai, be, _, vr = PureBLAS.ggev!('N', 'N', copy(A), copy(B))
        @test size(vr, 2) == 0
        ar2, ai2, be2, _, _ = LA.ggev3!('N', 'N', copy(A), copy(B))
        @test evmatch(complex.(ar, ai), complex.(be), complex.(ar2, ai2), complex.(be2)) < 1.0e-10
    end
    @test_throws ArgumentError PureBLAS.ggev!('V', 'V', randn(4, 4), randn(4, 4))   # left vectors unsupported
end

@testitem "gges (generalized Schur) vs LAPACK — A=Q·S·Zᴴ, B=Q·P·Zᴴ, Q/Z orthonormal, real+complex" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x9a55)
    @testset "$T n=$n" for T in (Float64, ComplexF64), n in (5, 16, 33)
        A = randn(T, n, n); B = randn(T, n, n)
        S, P, al, be, Q, Z = PureBLAS.gges!('V', 'V', copy(A), copy(B))
        tol = 1.0e-11 * (opnorm(A, 1) + opnorm(B, 1) + 1)
        @test maximum(abs, Q * S * Z' - A) < tol
        @test maximum(abs, Q * P * Z' - B) < tol
        @test maximum(abs, Q' * Q - I) < 1.0e-12
        @test maximum(abs, Z' * Z - I) < 1.0e-12
        @test length(al) == n && length(be) == n
    end
    @testset "singular B (infinite eig) n=12" begin
        n = 12; A = randn(n, n); B = randn(n, n); B[:, n] .= 0; B[n, :] .= 0
        S, P, al, be, Q, Z = PureBLAS.gges!('V', 'V', copy(A), copy(B))
        @test maximum(abs, Q * S * Z' - A) < 1.0e-10 * (opnorm(A, 1) + 1)
        @test maximum(abs, Q * P * Z' - B) < 1.0e-12
    end
end

@testitem "sygvd/hegvd (generalized sym/Herm-definite eigen) vs LAPACK — itype 1/2/3, both uplo" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x5aa5)
    @testset "$T itype=$it uplo=$ul n=$n" for T in (Float64, ComplexF64), it in (1, 2, 3),
            ul in ('L', 'U'), n in (1, 4, 13, 40)

        M = randn(T, n, n); A = M + M'                     # Hermitian
        N = randn(T, n, n); B = N * N' + n * I             # Hermitian positive definite
        gvd! = T <: Complex ? PureBLAS.hegvd! : PureBLAS.sygvd!
        w, Z = gvd!(it, 'V', ul, copy(A), copy(B))
        wref = LA.sygvd!(it, 'V', ul, copy(A), copy(B))[1]
        @test maximum(abs, w .- wref) < 1.0e-9 * (norm(w) + 1)
        # verify the defining relation per itype
        if it == 1                                         # A z = λ B z
            R = A * Z - B * Z * Diagonal(w)
        elseif it == 2                                     # A B z = λ z
            R = A * (B * Z) - Z * Diagonal(w)
        else                                               # itype 3: B A z = λ z
            R = B * (A * Z) - Z * Diagonal(w)
        end
        @test maximum(abs, R) < 1.0e-8 * (opnorm(A, 1) * opnorm(B, 1) + 1)
        wN = gvd!(it, 'N', ul, copy(A), copy(B))[1]        # values-only path
        @test maximum(abs, wN .- wref) < 1.0e-9 * (norm(w) + 1)
    end
    @test_throws PosDefException PureBLAS.sygvd!(1, 'V', 'L', [2.0 0; 0 2], [1.0 0; 0 -1.0])  # B not PD
end

@testitem "gtsv/gttrf/gttrs (tridiagonal solve) vs LAPACK — all four types, multi-RHS, trans" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA
    Random.seed!(0x7331)
    @testset "$T n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64), n in (1, 2, 7, 40)
        dl = randn(T, n - 1); d = randn(T, n) .+ T(3); du = randn(T, n - 1)   # diag-dominant → nonsingular
        A = diagm(-1 => dl, 0 => d, 1 => du)
        for nrhs in (1, 3)
            B = randn(T, n, nrhs)
            X = PureBLAS.gtsv!(copy(dl), copy(d), copy(du), copy(B))            # combined factor+solve
            @test maximum(abs, A * X - B) < sqrt(eps(real(T))) * 50 * (norm(A) + 1)
        end
        # factor once, solve with trans variants
        dl2, d2, du2, du22, ipiv = PureBLAS.gttrf!(
            copy(dl), copy(d), copy(du), Vector{T}(undef, max(n - 2, 0)),
            Vector{Int}(undef, n)
        )
        for (tr, Aop) in (('N', A), ('T', transpose(A)), ('C', A'))
            B = randn(T, n, 2)
            X = PureBLAS.gttrs!(tr, dl2, d2, du2, du22, ipiv, copy(B))
            @test maximum(abs, Aop * X - B) < sqrt(eps(real(T))) * 100 * (norm(A) + 1)
        end
    end
    @test_throws LinearAlgebra.SingularException PureBLAS.gtsv!([0.0], [0.0, 0.0], [1.0], [1.0, 1.0])  # [[0 1];[0 0]] singular

    # Row-interchange coverage. Everything above is diagonally dominant, so it only ever takes the
    # no-interchange branch — which leaves gtsv!'s fast loop → general loop transition, its deferred
    # dl prefix fill, and its 2-term/3-term back-solve selection untested. "pivot" makes |d| ≪ |dl| so
    # nearly every step swaps; "mixed" is dominant for the first half and swap-heavy for the second,
    # which is the case that actually crosses between the two loops mid-factorization.
    @testset "interchange $T n=$n $tag" for T in (Float32, Float64, ComplexF32, ComplexF64),
            n in (2, 7, 40, 129), tag in ("pivot", "mixed")

        # VERSION-STABLE SEED. `hash` is NOT stable across Julia releases, so seeding with it drew a
        # different matrix on CI (1.12) than locally (1.13): the case was unreproducible by
        # construction, and that is why master's red CI read as an AVX2-only kernel bug for two days
        # when it was neither AVX2-specific nor a kernel bug.
        Random.seed!(
            1000 * findfirst(==(T), (Float32, Float64, ComplexF32, ComplexF64)) +
                10 * n + (tag == "pivot" ? 1 : 2)
        )
        dl = randn(T, n - 1); du = randn(T, n - 1)
        d = tag == "pivot" ? randn(T, n) .* real(T)(1.0e-3) :
            [i <= n ÷ 2 ? randn(T) + T(4) : randn(T) * real(T)(1.0e-3) for i in 1:n]
        A = diagm(-1 => dl, 0 => d, 1 => du)
        B = randn(T, n, 2)
        # solution AND the overwritten factor arrays must both match LAPACK (dl is a documented gtsv
        # output — the deferred fill must reproduce it exactly, not just leave B correct)
        pdl, pd, pdu, pB = copy(dl), copy(d), copy(du), copy(B)
        rdl, rd, rdu, rB = copy(dl), copy(d), copy(du), copy(B)
        PureBLAS.gtsv!(pdl, pd, pdu, pB)
        LA.gtsv!(rdl, rd, rdu, rB)
        tol = sqrt(eps(real(T))) * 100 * (norm(A) + 1)
        # BACKWARD error, not a forward residual. A solver's contract is backward stability; a small
        # forward residual is NOT implied by it and is not the solver's to promise. With the "pivot"
        # tag the diagonal is ~1e-3, and Float32 at n=129 can draw cond(A) ~ 1e11 — there a forward
        # residual of 724 against a tol of 0.57 is the MATRIX's doing, and LAPACK's residual is
        # identical to the last bit (measured: |pB - rB| == 0 exactly, every seed).
        #
        # ⚠ AND THE RESIDUAL IS LARGE BECAUSE THE SOLUTION IS LARGE — NOT because accuracy was lost.
        # Measured against a BigFloat solve of the same A,B at cond(A) = 8.9e10: relative forward
        # error 9.7e-08 for BOTH PureBLAS and OpenBLAS, i.e. essentially full Float32 accuracy, where
        # the classical cond*eps bound would permit 1.1e+04. (cond*eps is a worst case over all
        # right-hand sides; a random B rarely aligns with the offending singular direction, and
        # tridiagonal partial pivoting is governed by componentwise conditioning, far smaller than the
        # normwise cond for this structure.) Near-singular A simply makes ‖x‖ enormous, so an absolute
        # residual ‖Ax - b‖ is large for a CORRECT answer. The old assertion penalised the magnitude
        # of a right answer. Normalising by
        # ‖A‖·‖x‖ + ‖b‖ removes the conditioning. BOUND CHOSEN FROM MEASUREMENT, not taste: the worst
        # backward error over this exact grid (4 types × 4 n × 2 tags, these seeds) is 0.35·eps
        # (ComplexF32 n=2 pivot), so 16·eps is 46× headroom — enough to absorb platform and LLVM
        # variation, tight enough to still fail a solver that is actually broken. 100·eps was the
        # first draft and was a 286× rubber stamp.
        nrmA = opnorm(A, Inf); nrmB = norm(B, Inf)
        @test maximum(abs, A * pB - B) / (nrmA * norm(pB, Inf) + nrmB) < 16 * eps(real(T))
        # NO SOLUTION-VS-SOLUTION COMPARISON HERE, for the reason the residual assertion above
        # already gives, applied to the line that used to follow it. The `pivot` tag builds a
        # diagonal of 1e-3, and in Float32 that is cond(A) 6.6e6 at n=40 and 1.2e7 at n=129, so
        # cond*eps is of order one and two backward-stable solvers are ENTITLED to differ by O(1)
        # in the answer itself. Measured on this grid: backward error 1.5e-8 for PureBLAS against
        # 3.8e-9 for the reference at n=40, both far inside eps; and at n=129 PureBLAS is the
        # CLOSER of the two to the exact solution, 3.86 against 5.11. `maximum(abs, pB - rB) < tol`
        # failed the better answer for disagreeing with the worse one, and no tolerance fixes that
        # — the quantity is not bounded. Backward error is, and it is asserted above.
        @test maximum(abs, pd - rd) < tol
        n > 1 && @test maximum(abs, pdu - rdu) < tol
        n > 2 && @test maximum(abs, pdl[1:(n - 2)] - rdl[1:(n - 2)]) < tol
        # gttrf's pivot bookkeeping (ipiv/du2 defaults now written inside the branches, not prologues)
        pf = PureBLAS.gttrf!(copy(dl), copy(d), copy(du), Vector{T}(undef, max(n - 2, 0)), Vector{Int}(undef, n))
        rf = LA.gttrf!(copy(dl), copy(d), copy(du))
        @test pf[5] == rf[5]                                       # ipiv identical
        @test maximum(abs, pf[2] - rf[2]) < tol                    # U diagonal
        n > 2 && @test maximum(abs, pf[4] - rf[4]) < tol           # du2 second superdiagonal
        Xg = PureBLAS.gttrs!('N', pf[1], pf[2], pf[3], pf[4], pf[5], copy(B))
        @test maximum(abs, A * Xg - B) / (nrmA * norm(Xg, Inf) + nrmB) < 16 * eps(real(T))
    end
end

@testitem "stev engine (_sterf!/_steqr!) vs LAPACK — SymTridiagonal values + vectors (stev C-ABI core)" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(0x1234)
    # The stev/stegr C-ABI wrappers compose these native kernels: _sterf! (values) and _steqr!('I',
    # values + eigenvectors). Test them directly (there is no public PureBLAS.stev! — it is C-ABI only).
    @testset "$T n=$n" for T in (Float32, Float64), n in (1, 2, 8, 50)
        dv = randn(T, n); ev = randn(T, n - 1)
        A = SymTridiagonal(dv, ev)
        wref = eigvals(A)                                            # LAPACK stev/steqr reference
        d = copy(dv); e = copy(ev); PureBLAS._sterf!(d, e)          # values-only (stev job='N')
        @test maximum(abs, sort(d) .- sort(wref)) < sqrt(eps(T)) * 50 * (norm(dv) + norm(ev) + 1)
        dv2 = copy(dv); ev2 = copy(ev); Z = Matrix{T}(I, n, n)     # init I (steqr('I') skips init at n=1)
        PureBLAS._steqr!('I', dv2, ev2, Z)                          # values + vectors (stev job='V')
        @test maximum(abs, sort(dv2) .- sort(wref)) < sqrt(eps(T)) * 50 * (norm(dv) + norm(ev) + 1)
        @test maximum(abs, Z' * Z - I) < sqrt(eps(T)) * 50           # orthonormal vectors
        @test maximum(abs, Matrix(A) * Z - Z * Diagonal(dv2)) < sqrt(eps(T)) * 100 * (norm(dv) + norm(ev) + 1)
    end
end

@testitem "sytri/hetri on indefinite matrices with 2x2 pivots vs LAPACK" begin
    using PureBLAS, LinearAlgebra, Random
    # Sizes straddle the inline bound of the per-column update (`_sytri_inline_max`); indefinite
    # matrices make Bunch-Kaufman take 2x2 pivots, which the diagonally shifted tests never reach.
    b = PureBLAS._sytri_inline_max(Float64)
    twobytwo = Ref(0)
    @testset "$T $u herm=$herm n=$n" for T in (Float64, Float32, ComplexF64, ComplexF32), u in ('L', 'U'),
            herm in (false, true), n in unique([3, 8, b, b + 1, b + 2, 2b + 3, 64])
        (herm && T <: Real) && continue
        Random.seed!("sytri2x2 $T $u $herm $n")
        X = randn(T, n, n); H = herm ? X + X' : X + transpose(X)
        F = copy(H)
        F, ipiv = herm ? LinearAlgebra.LAPACK.hetrf!(u, F) : LinearAlgebra.LAPACK.sytrf!(u, F)
        twobytwo[] += count(<(0), ipiv)
        got = herm ? PureBLAS.hetri!(copy(F), copy(ipiv); uplo = u) : PureBLAS.sytri!(copy(F), copy(ipiv); uplo = u)
        ref = herm ? LinearAlgebra.LAPACK.hetri!(u, copy(F), copy(ipiv)) : LinearAlgebra.LAPACK.sytri!(u, copy(F), copy(ipiv))
        tri = u == 'U' ? triu : tril
        @test isapprox(tri(got), tri(ref); rtol = sqrt(eps(real(T))) * n)
    end
    @test twobytwo[] > 0
end

@testitem "sytri 'L': trailing blocks at every row offset, storage and thread count" tags = [:checks] begin
    using PureBLAS, LinearAlgebra, Random
    using Base.Threads: nthreads
    const P = PureBLAS
    bitsame(X, Y) = reinterpret(UInt8, vec(X)) == reinterpret(UInt8, vec(Y))
    # The column update of the lower inverse takes single columns up to the next multiple of the
    # vector width and symv on the rest. All row offsets occur within one call; the parent offsets
    # below move the block against the cache lines, which must not change a bit.
    @testset "$T n=$n" for T in (Float64, Float32), n in (19, 67, 130, 257)
        Random.seed!("sytri lower $T $n")
        X = randn(T, n, n); H = X + transpose(X)
        F, ipiv = LinearAlgebra.LAPACK.sytrf!('L', copy(H))
        ref = LinearAlgebra.LAPACK.sytri!('L', copy(F), copy(ipiv))
        got = P.sytri!(copy(F), copy(ipiv); uplo = 'L')
        @test isapprox(tril(got), tril(ref); rtol = sqrt(eps(T)) * n)
        for off in 1:3                                     # the same matrix `off` rows into a parent
            Q = fill(T(NaN), n + 5, n); V = view(Q, (off + 1):(off + n), :); copyto!(V, F)
            P.sytri!(V, copy(ipiv); uplo = 'L')
            @test bitsame(tril(V), tril(got))
            @test all(isnan, view(Q, 1:off, :)) && all(isnan, view(Q, (off + n + 1):(n + 5), :))
        end
    end
    if nthreads() < 2
        @test_skip "needs >= 2 julia threads"
    else
        n = 1500; Random.seed!(1500)
        X = randn(n, n); H = X + transpose(X) + 4n * I
        F = copy(H); ipiv = Vector{Int}(undef, n); P.sytrf!(F, ipiv; uplo = 'L')
        P.set_num_threads(1); r = P.sytri!(copy(F), ipiv; uplo = 'L')
        for nw in (2, nthreads())
            P.set_num_threads(nw)
            @test bitsame(P.sytri!(copy(F), ipiv; uplo = 'L'), r)
        end
        P.set_num_threads(1)
        g(A, ip) = (P.sytri!(A, ip; uplo = 'L'); @allocated P.sytri!(A, ip; uplo = 'L'))
        @test iszero(g(Matrix{Float64}(I, 300, 300), collect(1:300)))
    end
end

@testitem "sysv/hesv (symmetric-indefinite/Hermitian solve) + sytri/hetri (inverse) vs LAPACK" begin
    using PureBLAS, LinearAlgebra
    tol(::Type{T}) where {T} = sqrt(eps(real(T))) * 200
    @testset "$T n=$n uplo=$uplo herm=$herm" for T in (Float32, Float64, ComplexF32, ComplexF64),
            n in (1, 2, 5, 17, 40), uplo in ('L', 'U'), herm in (false, true)

        (herm && !(T <: Complex)) && continue
        M = randn(T, n, n)
        A = herm ? (M + M') : (M + transpose(M))
        A += n * I     # keep well away from exact singularity (sytri divides by pivots)
        B = randn(T, n, 3)
        Asol = copy(A); Bsol = copy(B)
        herm ? PureBLAS.hesv!(uplo, Asol, Bsol) : PureBLAS.sysv!(uplo, Asol, Bsol)
        @test norm(A * Bsol - B) <= tol(T) * (norm(A) * norm(Bsol) + norm(B))

        # inverse: sytrf/hetrf then sytri/hetri; A*Ainv ≈ I (only the uplo triangle of Ainv is filled).
        ipiv = zeros(Int, n)
        LD = copy(A)
        herm ? PureBLAS.hetrf!(LD, ipiv; uplo = uplo) : PureBLAS.sytrf!(LD, ipiv; uplo = uplo)
        Ainv = copy(LD)
        herm ? PureBLAS.hetri!(Ainv, ipiv; uplo = uplo) : PureBLAS.sytri!(Ainv, ipiv; uplo = uplo)
        Afull = uplo == 'L' ? (herm ? Hermitian(Ainv, :L) : Symmetric(Ainv, :L)) :
            (herm ? Hermitian(Ainv, :U) : Symmetric(Ainv, :U))
        @test norm(A * Matrix(Afull) - I) <= tol(T) * n
    end
end

# `gbtrf` is a PIVOTED factorization, and until this item was widened its inputs could not pivot: it
# built the band then did `A += n*I`, so every column's argmax was the diagonal and `ipiv[j] == j`
# throughout. The bit-exact `ipiv == ipivl` assertion was therefore true but vacuous — it never once
# compared a nontrivial pivot. Three generators fix that, and the third is the one that matters:
#
#   :dominant — the old behaviour. `ju` never runs ahead, so the fill-in/deep-swap machinery is idle.
#   :pivot    — random band with a shrunk diagonal. Most columns now pivot; the `nontrivial > half`
#               assertion below FAILS LOUDLY if a future change makes the generator stop pivoting.
#   :deep     — forces the argmax onto the LAST subdiagonal of every column, so `jp == km+1`, `ju`
#               runs maximally ahead, and the swap reaches its furthest column. This is the only
#               generator that exercises the deep-pivot path at all.
#
# Bit-exact `ipiv` IS a sound oracle here (unlike Bunch-Kaufman): partial pivoting is a single
# well-defined argmax per column with no re-association. If a blocked port ever makes a cell flake on
# a near-tie, the fix is a different seed, not a weaker assertion.
@testitem "gbtrf/gbtrs (general banded LU) vs LAPACK — pivoting, deep pivots, rectangular, padded ldab" begin
    using PureBLAS, LinearAlgebra, Random
    import LinearAlgebra.LAPACK as LA

    # Dense band -> LAPACK GB storage with a caller-chosen ldab (>= 2kl+ku+1).
    function tob(A, m, n, kl, ku, ldab)
        AB = zeros(eltype(A), ldab, n)
        for j in 1:n, i in max(1, j - ku):min(m, j + kl)
            AB[kl + ku + 1 + i - j, j] = A[i, j]
        end
        return AB
    end

    @testset "$T $m×$n kl=$kl ku=$ku gen=$gen pad=$pad" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n, kl, ku) in (
                (8, 8, 1, 1), (20, 20, 2, 3), (35, 35, 3, 1),
                (48, 48, 12, 6), (50, 32, 10, 6), (32, 50, 10, 6),
            ),
            gen in (:dominant, :pivot, :deep), pad in (0, 3)

        Random.seed!("gbtrf-vs-lapack T=$T m=$m n=$n kl=$kl ku=$ku gen=$gen pad=$pad")
        A = zeros(T, m, n)
        for j in 1:n, i in max(1, j - ku):min(m, j + kl)
            A[i, j] = randn(T)
        end
        # :pivot is just the plain random band — with no diagonal boost the argmax lands off the
        # diagonal most of the time. :deep RAISES the last subdiagonal rather than shrinking the
        # diagonal: shrinking it (tried first) forces the pivots but also drives cond(A) through the
        # roof, and the solve residuals then blow past any backward-error bound for reasons that have
        # nothing to do with gbtrf. Raising the subdiagonal forces jp = km+1 while the matrix stays
        # generically conditioned.
        if gen === :dominant
            for j in 1:min(m, n)
                A[j, j] += T(4 * (kl + ku + 1))
            end
        elseif gen === :deep && kl > 0
            for j in 1:n
                i = min(m, j + kl)
                i > j && (A[i, j] = T(100))                      # argmax onto the LAST subdiagonal
            end
        end

        ldab = 2kl + ku + 1 + pad                                # pad ⇒ the port must use stride(AB,2)
        ABp = tob(A, m, n, kl, ku, ldab)
        # Sentinel below the band: dgbtrf never touches storage rows kv+kl+2..ldab. An ld-1 view whose
        # declared rectangle overruns writes here, and nothing else in the suite would notice.
        pad > 0 && (ABp[(kl + ku + kl + 2):ldab, :] .= T(-12345))
        ABl = copy(ABp)

        _, ipiv, info = PureBLAS.gbtrf!(kl, ku, m, ABp)
        @test info == 0
        _, ipivl = LA.gbtrf!(kl, ku, m, ABl)
        @test ipiv == ipivl                                      # bit-exact pivot sequence
        @test maximum(abs, ABp .- ABl) < 200 * eps(real(T)) * maximum(abs, ABl)
        pad > 0 && @test all(==(T(-12345)), ABp[(kl + ku + kl + 2):ldab, :])

        mn = min(m, n)
        # Guards the GENERATOR, not the factorization: it fails loudly if a future change makes the
        # test matrices stop pivoting, which would let `ipiv == ipivl` pass with every pivot trivially
        # j. Restricted to kl >= 2 because no threshold at kl=1 is both meaningful and reliable — the
        # (8,8,1,1) shape has mn=8 and a near-even chance per column, so its whole distribution sits
        # in the tail of any threshold worth asserting.
        #
        # The margin is thin, so treat a failure here as a redraw before suspecting gbtrf. Measured
        # over 20000 draws of ComplexF32 20×20 kl=2 ku=3: mean 10.9, sd 2.24 — the threshold of 5 is
        # 2.6σ down, P ≈ 0.14% per cell. The diagonal accumulates variance from prior eliminations, so
        # it wins the argmax more often than the naive kl/(kl+1) per-column rate predicts.
        if gen !== :dominant && kl >= 2
            @test count(!=(0), ipiv .- (1:mn)) >= mn ÷ 4
        end

        if m == n
            for tr in ('N', 'T', 'C')
                Bv = randn(T, n, 2); Bp = copy(Bv)
                PureBLAS.gbtrs!(tr, kl, ku, n, ABp, ipiv, Bp)
                Aop = tr == 'N' ? A : (tr == 'T' ? transpose(A) : A')
                # Backward-error form: the ‖A‖·‖X‖ term is what makes this conditioning-independent.
                # Without it (the old bound) an ill-conditioned cell fails for reasons unrelated to
                # gbtrf, because the residual scales with ‖X‖ but the bound did not.
                @test norm(Aop * Bp - Bv) <=
                    200 * n * eps(real(T)) * (norm(A) * norm(Bp) + norm(Bv))
            end
        end
    end

    # BLOCKED kernel, called BY NAME with an explicit nb. Going through `gbtrf!` would not do: its
    # gate is kl ≥ 2·nb with nb = 48, so reaching the blocked path through the front door needs
    # kl ≥ 96 and n in the thousands — far too slow for a correctness item, and the coverage would
    # silently depend on the host's measured nb. This is the `pbtrf` precedent (see :24-31), whose
    # header is a post-mortem of a blocked kernel that shipped with no test reaching it.
    #
    # ORACLE is `_gbtf2!` on the same input, which is sharper than comparing against stdlib: a wrong
    # undo loop or a mis-offset ipiv produces a STRUCTURALLY different factor, not a roundoff-level
    # one. Measured separation is ~13 orders of magnitude (valid cells 1e-13, nb>kl cells 1e0-1e4).
    # `ipiv` and `info` are asserted bit-exact, and that is a STRUCTURAL check, not a numerical one:
    # a wrong undo loop or a mis-offset ipiv reorders pivots wholesale. It is not a theorem — the
    # argmax runs on entries the two paths have already updated in a different order, so a column
    # whose updated candidates cancel can flip the choice (≈1% of random draws on the ku=0 Float32
    # shape, where the reference LAPACK sequence sides with the blocked path). It holds here because
    # the seed is fixed; a flip after an RNG change is a redraw, not a regression.
    @testset "blocked $T $m×$n kl=$kl ku=$ku nb=$nb gen=$gen pad=$pad" for
        T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n, kl, ku) in (
                (24, 24, 8, 4), (64, 64, 16, 16), (40, 40, 8, 8),
                (40, 40, 12, 0), (50, 32, 10, 6), (32, 50, 10, 6),
            ),
            nb in (1, 2, 3, 5, 8), gen in (:dominant, :pivot, :deep), pad in (0, 3)

        nb > kl && continue                                  # structural precondition of dgbtrf
        # ku=0 leaves the band lower-triangular, which fixes det(A) and so repays ALL pivot growth in
        # the last pivot. Unless the generator makes the matrix diagonally dominant, the resulting
        # max|U|/min|U_jj| outruns the precision — measured at these seeds: 6.3e9 (Float32 pivot),
        # 3.8e15 (Float32 deep) and 1.7e18 (Float64 deep) against 1/eps of 8.4e6 and 4.5e15. The last
        # pivot is then below what the format resolves, so the two paths legitimately disagree on
        # `info` (one rounds it to exactly 0, the other does not) and the solve divides by zero. The
        # cell still RUNS — the out-of-band canary is a memory-safety check and is independent of
        # conditioning — but the cross-path comparisons below mean nothing on it. `gen=:dominant`
        # keeps ku=0 covered by those comparisons with data the precision can resolve.
        resolvable = !(ku == 0 && gen !== :dominant)
        Random.seed!("gbtrf-blocked T=$T m=$m n=$n kl=$kl ku=$ku gen=$gen pad=$pad")
        A = zeros(T, m, n)
        for j in 1:n, i in max(1, j - ku):min(m, j + kl)
            A[i, j] = randn(T)
        end
        if gen === :dominant
            for j in 1:min(m, n)
                A[j, j] += T(4 * (kl + ku + 1))
            end
        elseif gen === :deep && kl > 0
            for j in 1:n
                i = min(m, j + kl); i > j && (A[i, j] = T(100))
            end
        end

        ldab = 2kl + ku + 1 + pad
        ABb = tob(A, m, n, kl, ku, ldab); ABu = copy(ABb)
        if pad > 0                                           # out-of-band canary on BOTH copies
            ABb[(kl + ku + kl + 2):ldab, :] .= T(-12345)
            ABu[(kl + ku + kl + 2):ldab, :] .= T(-12345)
        end
        ipb = zeros(Int, min(m, n)); ipu = zeros(Int, min(m, n))
        infb = PureBLAS._gbtrf_blocked!(kl, ku, m, ABb, ipb, nb)
        infu = PureBLAS._gbtf2!(kl, ku, m, ABu, ipu)

        # BACKWARD error, not entrywise factor agreement. Comparing factor entries against an
        # eps-scaled bound is not a theorem: the forward error of an LU factor scales with
        # 1/min|U_jj|, not with eps, so an entrywise bound is exceeded by ~12% of random draws on
        # the ill-conditioned shape (worst 112×) while both factors still solve correctly. What both
        # paths owe is a small residual, which holds in every precision and every shape measured
        # here, with ~70× margin at this constant. `gbtrs!` needs a square factor, hence m == n.
        if resolvable
            @test ipb == ipu
            @test infb == infu
            if m == n
                Bv = randn(T, n, 2)
                Bb = copy(Bv); Bu2 = copy(Bv)
                PureBLAS.gbtrs!('N', kl, ku, n, ABb, ipb, Bb)
                PureBLAS.gbtrs!('N', kl, ku, n, ABu, ipu, Bu2)
                @test norm(A * Bb - Bv) <= 200 * n * eps(real(T)) * (norm(A) * norm(Bb) + norm(Bv))
                @test norm(A * Bu2 - Bv) <= 200 * n * eps(real(T)) * (norm(A) * norm(Bu2) + norm(Bv))
            end
        end
        pad > 0 && @test all(==(T(-12345)), ABb[(kl + ku + kl + 2):ldab, :])
    end

    # nb > kl is outside the algorithm's domain (i2 = kl-jb goes negative) — must throw, not
    # silently return a wrong factor. Verified: those cells diverge from _gbtf2! by O(1).
    @test_throws ArgumentError PureBLAS._gbtrf_blocked!(
        4, 2, 20, zeros(Float64, 11, 20),
        zeros(Int, 20), 8
    )

    # Singular: an exactly-zero band column ⇒ info names it. Note LA.gbtrf! runs chklapackerror and
    # THROWS on info>0, so it cannot be used as an oracle here — assert against PureBLAS directly.
    @testset "singular $T n=$n kl=$kl ku=$ku" for T in (Float64, ComplexF64),
            (n, kl, ku) in ((20, 2, 3), (48, 12, 6))

        Random.seed!("gbtrf-singular T=$T n=$n kl=$kl ku=$ku")
        A = zeros(T, n, n)
        for j in 1:n, i in max(1, j - ku):min(n, j + kl)
            A[i, j] = randn(T)
        end
        for j in 1:n
            A[j, j] += T(4 * (kl + ku + 1))
        end
        c = n ÷ 2
        for i in max(1, c - ku):min(n, c + kl)
            A[i, c] = zero(T)
        end
        AB = zeros(T, 2kl + ku + 1, n)
        for j in 1:n, i in max(1, j - ku):min(n, j + kl)
            AB[kl + ku + 1 + i - j, j] = A[i, j]
        end
        _, _, info = PureBLAS.gbtrf!(kl, ku, n, AB)
        @test info == c
        @test all(isfinite, AB)
    end
end

@testitem "pttrf/pttrs/ptsv (SPD/Hermitian-PD tridiagonal) vs LAPACK" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    @testset "$T n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64), n in (1, 2, 8, 40)
        R = real(T)
        d = rand(R, n) .+ R(n + 2)                              # diagonally dominant → SPD/HPD
        e = randn(T, max(n - 1, 0)) .* R(0.3)
        A = zeros(T, n, n)
        for i in 1:n
            A[i, i] = d[i]
        end
        for i in 1:(n - 1)
            A[i + 1, i] = e[i]; A[i, i + 1] = conj(e[i])
        end
        d1 = copy(d); e1 = copy(e)
        _, _, info = PureBLAS.pttrf!(d1, e1)
        @test info == 0
        dl = copy(d); el = copy(e); LA.pttrf!(dl, el)
        @test maximum(abs, d1 .- dl) < 200 * eps(R) * maximum(d)
        n > 1 && @test maximum(abs, e1 .- el) < 200 * eps(R) * (maximum(abs, e1) + 1)
        Bv = randn(T, n, 3)
        Bp = copy(Bv); PureBLAS.pttrs!(d1, e1, Bp; uplo = 'L')
        @test norm(A * Bp - Bv) < sqrt(eps(R)) * 200 * (norm(A) + 1)
        d2 = copy(d); e2 = copy(e); B2 = copy(Bv)
        _, _, _, info2 = PureBLAS.ptsv!(d2, e2, B2)
        @test info2 == 0
        @test norm(A * B2 - Bv) < sqrt(eps(R)) * 200 * (norm(A) + 1)
    end
end

@testitem "stebz/stein (sym-tridiag eigenvalues by bisection / eigenvectors by inverse iteration) vs LAPACK" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    @testset "$T n=$n" for T in (Float32, Float64), n in (2, 8, 30)
        d = randn(T, n); e = randn(T, max(n - 1, 0))
        A = SymTridiagonal(d, e)
        wref = eigvals(A)
        w, iblock, isplit, info = PureBLAS.stebz!('A', 'E', T(0), T(0), 0, 0, T(-1), copy(d), copy(e))
        @test info == 0
        @test length(w) == n
        @test maximum(abs, sort(w) .- sort(wref)) < sqrt(eps(T)) * 50 * (norm(d) + norm(e) + 1)
        Z = PureBLAS.stein!(d, e, w, iblock, isplit)
        @test size(Z) == (n, n)
        @test maximum(abs, Matrix(A) * Z - Z * Diagonal(w)) < sqrt(eps(T)) * 400 * (norm(d) + norm(e) + 1)
        for j in 1:n
            @test abs(norm(view(Z, :, j)) - 1) < sqrt(eps(T)) * 10
        end
        wl, ibl, isl = LA.stebz!('A', 'E', T(0), T(0), 0, 0, T(-1), copy(d), copy(e))
        @test maximum(abs, sort(w) .- sort(wl)) < sqrt(eps(T)) * 50 * (norm(d) + norm(e) + 1)
    end
end

@testitem "gelsd (rank-deficient LS via SVD) vs LAPACK — over/under-determined + rank-deficient" begin
    using PureBLAS, LinearAlgebra
    tol(::Type{T}) where {T} = sqrt(eps(real(T))) * 200
    @testset "$T $m×$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n) in ((30, 15), (15, 30), (20, 20))

        A = randn(T, m, n)
        nrhs = 2
        Bv = zeros(T, max(m, n), nrhs); b0 = randn(T, m, nrhs); Bv[1:m, :] = b0
        Bsol, rk, s = PureBLAS.gelsd!(copy(A), Bv, -1.0)
        @test rk == min(m, n)
        X = Bsol[1:n, :]
        sref = svdvals(A)
        @test maximum(abs, s .- sref) / maximum(sref) < 1.0e-3
        if m >= n
            @test norm(A' * (A * X - b0)) <= tol(T) * (norm(A)^2 * norm(X) + norm(A) * norm(b0))
        else
            @test norm(A * X - b0) <= tol(T) * (norm(A) * norm(X) + norm(b0))
        end
    end
    @testset "rank-deficient $T" for T in (Float64, ComplexF64)
        m, n = 20, 10
        U = Matrix(qr(randn(T, m, m)).Q); V = Matrix(qr(randn(T, n, n)).Q)
        s = Float64[5, 4, 3, 0, 0, 0, 0, 0, 0, 0]
        A = U[:, 1:n] * Diagonal(T.(s)) * V'
        Bv = zeros(T, m, 1); Bv[:, 1] = randn(T, m)
        _, rk, _ = PureBLAS.gelsd!(copy(A), copy(Bv), 1.0e-8)
        @test rk == 3
    end
end

@testitem "gelsy (rank-deficient LS via RZ) + tzrzf/ormrz vs LAPACK" begin
    using PureBLAS, LinearAlgebra
    tol(::Type{T}) where {T} = sqrt(eps(real(T))) * 200
    @testset "$T $m×$n" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n) in ((30, 15), (15, 30), (20, 20))

        A = randn(T, m, n)
        nrhs = 2
        Bv = zeros(T, max(m, n), nrhs); b0 = randn(T, m, nrhs); Bv[1:m, :] = b0
        jpvt = zeros(Int, n)
        Bsol, rk = PureBLAS.gelsy!(copy(A), Bv, jpvt, -1.0)
        @test rk == min(m, n)
        X = Bsol[1:n, :]
        if m >= n
            @test norm(A' * (A * X - b0)) <= tol(T) * (norm(A)^2 * norm(X) + norm(A) * norm(b0))
        else
            @test norm(A * X - b0) <= tol(T) * (norm(A) * norm(X) + norm(b0))
        end
    end
    # tzrzf/ormrz directly: reduce an already-upper-trapezoidal (m≤n) A to upper-triangular R via a
    # Householder-Z from the right, then round-trip through ormrz to recover A (Z orthogonal/unitary).
    @testset "tzrzf/ormrz $T m=$m n=$n" for T in (Float32, Float64, ComplexF32, ComplexF64), (m, n) in ((5, 5), (4, 9))
        A0 = triu(randn(T, m, n))
        F = copy(A0); tau = zeros(T, m)
        PureBLAS.tzrzf!(F, tau)
        R = triu(F[:, 1:m])
        C = zeros(T, m, n); C[:, 1:m] = R
        PureBLAS.ormrz!('R', 'N', F, tau, C)
        @test maximum(abs, C .- A0) < 2000 * eps(real(T)) * max(maximum(abs, A0), 1)
        trH = T <: Complex ? 'C' : 'T'
        C2 = copy(C)
        PureBLAS.ormrz!('R', trH, F, tau, C2)
        @test maximum(abs, C2[:, 1:m] .- R) < 2000 * eps(real(T)) * max(maximum(abs, R), 1)
    end
end

@testitem "pstrf (pivoted/semidefinite Cholesky) vs LAPACK — full-rank + rank-deficient, both uplo" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    @testset "$T n=$n uplo=$uplo" for T in (Float32, Float64, ComplexF32, ComplexF64), n in (1, 5, 20), uplo in ('L', 'U')
        M = randn(T, n, n); A = M * M' + n * I    # full-rank PD
        piv = zeros(Int, n)
        F, pv, rk, info = PureBLAS.pstrf!(copy(A), piv, -1.0; uplo = uplo)
        @test info == 0
        @test rk == n
        Aperm = A[pv, pv]
        recon = uplo == 'L' ? tril(F) * tril(F)' : triu(F)' * triu(F)
        @test maximum(abs, recon .- Aperm) < 2000 * eps(real(T)) * maximum(abs, A)
        Fl, pvl, rankl, infol = LA.pstrf!(uplo, copy(A), -1.0)
        @test rankl == rk
    end
    @testset "rank-deficient $T" for T in (Float64, ComplexF64)
        n = 10; k = 4
        M = randn(T, n, k); A = M * M'             # rank k ≤ n, PSD
        piv = zeros(Int, n)
        F, pv, rk, info = PureBLAS.pstrf!(copy(A), piv, -1.0; uplo = 'L')
        @test rk == k
        Aperm = A[pv, pv]
        Lr = tril(F)[:, 1:rk]
        @test maximum(abs, Lr * Lr' .- Aperm) < 1.0e-6 * maximum(abs, A)
    end
end

@testitem "QL/RQ (geqlf/gerqf/orgql/orgrq/ormql/ormrq) vs LAPACK — reconstruction + orthonormal Q + apply" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    maxe(x, y) = maximum(abs.(x .- y)) / max(maximum(abs.(y)), 1.0e-300)
    @testset "QL $T $m×$n" for T in (Float32, Float64, ComplexF32, ComplexF64), (m, n) in ((8, 5), (8, 8), (30, 18))
        A0 = randn(T, m, n); k = min(m, n)
        F = copy(A0); tau = zeros(T, k); PureBLAS.geqlf!(F, tau)
        Fl = copy(A0); taul = zeros(T, k); LA.geqlf!(Fl, taul)     # LAPACK reference, SAME τ convention
        @test maxe(tril(F[(m - k + 1):m, (n - k + 1):n]), tril(Fl[(m - k + 1):m, (n - k + 1):n])) < 400 * eps(real(T))
        @test maxe(tau, taul) < 400 * eps(real(T))
        Q = PureBLAS.orgql!(copy(F), copy(tau))
        @test maxe(Q' * Q, Matrix{T}(I, n, n)) < 800 * eps(real(T))
        Lql = tril(F[(m - n + 1):m, :])          # economy L: n×n lower-tri bottom block, A = Q(m×n)·L(n×n)
        @test maxe(Q * Lql, A0) < 800 * eps(real(T))
        C = randn(T, m, 6); trH = T <: Complex ? 'C' : 'T'
        C1 = PureBLAS.ormql!('L', trH, copy(F), tau, copy(C))
        C2 = PureBLAS.ormql!('L', 'N', copy(F), tau, copy(C1))
        @test maxe(C2, C) < 800 * eps(real(T))
    end
    @testset "RQ $T $m×$n" for T in (Float32, Float64, ComplexF32, ComplexF64), (m, n) in ((5, 8), (8, 8), (18, 30))
        A0 = randn(T, m, n); k = min(m, n)
        F = copy(A0); tau = zeros(T, k); PureBLAS.gerqf!(F, tau)
        Fl = copy(A0); taul = zeros(T, k); LA.gerqf!(Fl, taul)
        @test maxe(triu(F[:, (n - m + 1):n]), triu(Fl[:, (n - m + 1):n])) < 400 * eps(real(T))
        @test maxe(tau, taul) < 400 * eps(real(T))
        Q = PureBLAS.orgrq!(copy(F), copy(tau))
        @test maxe(Q * Q', Matrix{T}(I, m, m)) < 800 * eps(real(T))
        Rrq = triu(F[:, (n - m + 1):n])          # economy R: m×m upper-tri right block, A = R(m×m)·Q(m×n)
        @test maxe(Rrq * Q, A0) < 800 * eps(real(T))
        C = randn(T, 6, n); trH = T <: Complex ? 'C' : 'T'
        C1 = PureBLAS.ormrq!('R', 'N', copy(F), tau, copy(C))
        C2 = PureBLAS.ormrq!('R', trH, copy(F), tau, copy(C1))
        @test maxe(C2, C) < 800 * eps(real(T))
    end
end

@testitem "trsyl (triangular Sylvester solve) vs LAPACK — op(A)X ± X op(B) = scale·C, all trans/isgn" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    @testset "$T m=$m n=$n ta=$ta tb=$tb isgn=$isgn" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n) in ((5, 5), (8, 6)), ta in (T <: Complex ? ('N', 'C') : ('N', 'T')),
            tb in (T <: Complex ? ('N', 'C') : ('N', 'T')), isgn in (1, -1)

        A0 = triu(randn(T, m, m)) + m * I           # well-separated diagonal (avoid a near-singular Sylvester op)
        B0 = triu(randn(T, n, n)) .* T(0.3) + 3m * I
        C0 = randn(T, m, n)
        Ap = copy(A0); Bp = copy(B0); Cp = copy(C0)
        Xp, scale = PureBLAS.trsyl!(ta, tb, isgn, Ap, Bp, Cp)
        opA = ta == 'N' ? A0 : (ta == 'T' ? transpose(A0) : A0')
        opB = tb == 'N' ? B0 : (tb == 'T' ? transpose(B0) : B0')
        resid = opA * Xp + isgn * Xp * opB - scale * C0
        @test norm(resid) < sqrt(eps(real(T))) * 400 * (norm(A0) * norm(B0) * norm(Xp) + norm(C0))
        Al = copy(A0); Bl = copy(B0); Cl = copy(C0)
        Xl, scalel = LA.trsyl!(ta, tb, Al, Bl, Cl, isgn)
        @test norm(Xp .- Xl) < sqrt(eps(real(T))) * 400 * (norm(Xl) + 1)
    end
end

@testitem "trexc/trsen (Schur reorder) vs LAPACK — similarity-preserving block swap, condition numbers" begin
    using PureBLAS, LinearAlgebra
    @testset "trexc $T n=$n" for T in (Float64, ComplexF64), n in (5, 12)
        A0 = randn(T, n, n)
        S = schur(A0)
        Torig = Matrix(S.T); Q0 = Matrix(S.Z)
        Tm = copy(Torig); Qm = copy(Q0)
        ifst, ilst = 1, min(3, n)
        PureBLAS.trexc!('V', Tm, Qm, ifst, ilst)
        @test maximum(abs, Qm * Tm * Qm' - A0) < 1.0e-9 * (opnorm(A0, 1) + 1)
        @test maximum(abs, Qm' * Qm - I) < 1.0e-9
    end
    @testset "trsen $T n=$n" for T in (Float64, ComplexF64), n in (6, 14)
        A0 = randn(T, n, n)
        S = schur(A0)
        Torig = Matrix(S.T); Q0 = Matrix(S.Z)
        Tm = copy(Torig); Qm = copy(Q0)
        sel = falses(n); sel[1] = true               # select the leading eigenvalue('s conjugate-pair block)
        Tr, Qr, w, s, sep = PureBLAS.trsen!('B', 'V', sel, Tm, Qm)
        @test maximum(abs, Qr * Tr * Qr' - A0) < 1.0e-8 * (opnorm(A0, 1) + 1)
        @test maximum(abs, Qr' * Qr - I) < 1.0e-8
        @test 0 < s <= 1 + 1.0e-8
        @test sep >= 0
    end
end

@testitem "gglse (equality-constrained least squares) vs LAPACK — Bx=d exactly, ‖Ax−c‖ residual" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    @testset "$T m=$m n=$n p=$p" for T in (Float32, Float64, ComplexF32, ComplexF64),
            (m, n, p) in ((10, 6, 3), (8, 8, 4), (12, 7, 7))

        A = randn(T, m, n); c = randn(T, m)
        B = randn(T, p, n); d = B * randn(T, n)     # ensure B·x=d is consistent
        x, res = PureBLAS.gglse!(copy(A), copy(c), copy(B), copy(d))
        @test norm(B * x - d) < sqrt(eps(real(T))) * 400 * (norm(B) * norm(x) + norm(d) + 1)
        @test abs(res - norm(A * x - c)) < sqrt(eps(real(T))) * 400 * (norm(A) * norm(x) + norm(c) + 1)
        xl, resl = LA.gglse!(copy(A), copy(c), copy(B), copy(d))
        @test norm(x .- xl) < sqrt(eps(real(T))) * 1000 * (norm(xl) + 1)
    end
end

@testitem "ggsvd (generalized SVD, rank-deficient-capable, s/d/c/z) vs LAPACK — UᴴAQ=D1·[0 R], VᴴBQ=D2·[0 R]" begin
    using PureBLAS, LinearAlgebra
    import LinearAlgebra.LAPACK as LA
    # D1/D2 block forms from the LAPACK dggsvd doc
    function d1d2(::Type{T}, m, p, k, l, alpha, beta) where {T}
        kl = k + l
        D1 = zeros(T, m, kl); D2 = zeros(T, p, kl)
        for i in 1:k
            D1[i, i] = 1
        end
        if m - kl >= 0
            for i in 1:l
                D1[k + i, k + i] = alpha[k + i]; D2[i, k + i] = beta[k + i]
            end
        else
            for i in (k + 1):m
                D1[i, i] = alpha[i]
            end
            for i in 1:(m - k)
                D2[i, k + i] = beta[k + i]
            end
            for i in (m - k + 1):l
                D2[i, k + i] = 1
            end
        end
        return D1, D2
    end
    @testset "T=$T m=$m p=$p n=$n rA=$rA rB=$rB" for T in (Float64, Float32, ComplexF64, ComplexF32),
            (m, p, n) in ((10, 8, 6), (6, 10, 6), (4, 5, 9)), (rA, rB) in ((99, 99), (2, 2))

        RT = real(T)
        A = rA >= min(m, n) ? randn(T, m, n) : randn(T, m, rA) * randn(T, rA, n)
        B = rB >= min(p, n) ? randn(T, p, n) : randn(T, p, rB) * randn(T, rB, n)
        U, V, Q, al, be, k, l, R = PureBLAS.ggsvd!('U', 'V', 'Q', copy(A), copy(B))
        _, _, _, alo, beo, ko, lo, _ = LA.ggsvd3!('U', 'V', 'Q', copy(A), copy(B))
        @test (k, l) == (ko, lo)                       # rank parameters match LAPACK exactly
        @test sort(al) ≈ sort(alo) atol = (RT === Float64 ? 1.0e-9 : 1.0e-4)
        @test sort(be) ≈ sort(beo) atol = (RT === Float64 ? 1.0e-9 : 1.0e-4)
        otol = 100 * max(m, p, n) * eps(RT)
        @test opnorm(U'U - I) < otol
        @test opnorm(V'V - I) < otol
        @test opnorm(Q'Q - I) < otol
        D1, D2 = d1d2(T, m, p, k, l, al, be)
        ZR = [zeros(T, k + l, n - k - l) R]
        rtol = 500 * max(m, p, n) * eps(RT)
        @test opnorm(U' * A * Q - D1 * ZR) < rtol * (opnorm(A) + 1)
        @test opnorm(V' * B * Q - D2 * ZR) < rtol * (opnorm(B) + 1)
        @test maximum(abs, al .^ 2 .+ be .^ 2 .- vcat(ones(RT, k + l), zeros(RT, n - k - l))) < otol
        # job='N' variants reproduce the same k, l, alpha, beta, R
        _, _, _, a2, b2, k2, l2, R2 = PureBLAS.ggsvd!('N', 'N', 'N', copy(A), copy(B))
        @test (k2, l2) == (k, l) && a2 == al && b2 == be && R2 == R
    end
end

# ── generic `T<:Real` factorizations (req#3: Mode 2 must stay differentiable) ──────────────────────────
# WHY THESE EXIST AS TESTS AND NOT PROBES. getrf!/geqrf!/gesvd! were widened from Float64 to T<:Real on
# 2026-08-30 so a ForwardDiff.Dual matrix can reach LU/QR/SVD at all. Nothing in the suite covered a
# non-Float64 Real, so the guarantee had NO CI protection: re-narrowing a signature, or reintroducing an
# unguarded `pointer()` fast path, would have gone unnoticed. The latter is not hypothetical — a
# `_strided1` that tested unit-stride without `isbitstype(eltype)` handed a `Matrix{BigFloat}` to
# `pointerref` and SEGFAULTED Julia's codegen; it took a segfault to find, because no test looked.
#
# THE THREE ELEMENT TYPES ARE NOT INTERCHANGEABLE — each covers a different path:
#   Float32   rides the SIMD kernels (it is a BlasReal) and so proves NOTHING about genericity;
#   Float16   is a bits Real that is NOT a BlasReal ⇒ the generic scalar path a Dual takes;
#   BigFloat  is NON-BITS ⇒ exercises every `pointer()` guard on the route.
# Float64 is included so a regression in the fast path shows up here too.

@testitem "getrf! — generic T<:Real: PA = LU across Float64/Float32/Float16/BigFloat" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(4242)
    function recon_err(A0, A, ipiv)
        m, n = size(A); k = min(m, n); T = eltype(A)
        L = Matrix(LowerTriangular(A))
        for i in 1:min(m, n)
            L[i, i] = one(T)
        end
        U = Matrix(UpperTriangular(A))
        p = collect(1:m)
        for i in 1:k
            p[i], p[ipiv[i]] = p[ipiv[i]], p[i]
        end
        return maximum(abs, (L * U)[:, 1:n] .- A0[p, :])
    end
    @testset "$T" for (T, tol) in ((Float64, 1.0e-12), (Float32, 1.0e-4), (Float16, 0.5), (BigFloat, 1.0e-60))
        @testset "n=$n" for n in (8, 16, 33)
            A0 = T.(randn(n, n) + n * I)
            A = copy(A0); ipiv = Vector{Int}(undef, n)
            PureBLAS.getrf!(A, ipiv)
            @test recon_err(A0, A, ipiv) < tol
        end
        # the 1-arg convenience form must accept a non-Float64 Real too
        _, ip, info = PureBLAS.getrf!(T.(randn(12, 12) + 12 * I))
        @test info == 0 && length(ip) == 12
    end
end

@testitem "geqrf! → orgqr!: the native pair needs τ converted, and nothing else does it" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(20261031)
    # `geqrf!` stores faer τ; `orgqr!` takes LAPACK τ. The C-ABI shim converts, so Mode 1 is a true
    # drop-in — but a Mode 2 caller composing the two public functions gets a NaN Q, which is how this
    # was found. The conversion is `τ_L = 1/τ_f` with `Inf ⇒ 0`, and this item is the only place that
    # says so executably.
    @testset "$(m)x$(n)" for (m, n) in ((8, 8), (33, 20), (96, 64))
        A = randn(m, n); k = min(m, n)
        F = copy(A); tau = zeros(Float64, k)
        PureBLAS.geqrf!(F, tau)
        tl = [isfinite(t) && !iszero(t) ? inv(t) : 0.0 for t in tau]
        Q = PureBLAS.orgqr!(copy(F), tl)
        @test all(isfinite, Q)
        @test maximum(abs, Q' * Q - I) < 1.0e-11                          # orthonormal
        @test maximum(abs, Q * triu(F)[1:n, 1:n] - A) < 1.0e-10           # Q·R = A
    end
end

@testitem "geqrf! — extreme scales: no underflow or overflow in the reflector" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(20261124)
    # Per column, each scale reaches a different guard. Squares that underflow (Float64 1e-170, 1e-300)
    # or overflow (1e300) take the scaled norm. A subnormal column (1e-315) takes the rescale before
    # 1/(α − β), which overflows otherwise. The two shapes reach the single-column path, the paired
    # panel and the blocked driver. The bound is LAPACK's own error on the same matrix: a subnormal
    # input carries only a few significant bits, so LAPACK's residual there is about 1e7·eps too.
    err(Q, R, A) = (res = opnorm(Q * R - A, 1) / opnorm(A, 1), orth = opnorm(Q' * Q - I, 1))
    scales = Dict(Float64 => (1.0e-170, 1.0e-300, 1.0e-315, 1.0e300), Float32 => (1.0f-25, 1.0f-41, 1.0f30))
    @testset "$T $(m)x$(n) s=$s" for T in (Float64, Float32, ComplexF64, ComplexF32),
            (m, n) in ((41, 31), (200, 150)), s in scales[real(T)]
        A = randn(T, m, n) .* s; k = min(m, n)
        F = copy(A); tau = zeros(T, k)
        PureBLAS.geqrf!(F, tau); PureBLAS.geqrf_tau_lapack!(tau)
        Q = PureBLAS.orgqr!(copy(F[:, 1:k]), tau, k)
        @test all(isfinite, F) && all(isfinite, Q)                     # opnorm can skip a NaN entry
        pb = err(Q, triu(F[1:k, :]), A)
        L = qr(A); ref = err(Matrix(L.Q), L.R, A)
        tol = 100 * eps(real(T))
        @test pb.res <= max(tol, 4 * ref.res)
        @test pb.orth <= max(tol, 4 * ref.orth)
    end
end

@testitem "geqrf! — generic T<:Real: A = QR under the faer tau convention" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(31415)
    # faer convention (NOT LAPACK's): H_k = I − v·vᵀ/τ, and τ=Inf means the identity reflector. Storing
    # LAPACK's τ here instead would make the convention depend on the ELEMENT TYPE — the mismatch class
    # that got a faer-τ/orgqr pairing retracted once already.
    function recon(F, tau, ::Type{T}) where {T}
        m, n = size(F); k = min(m, n)
        R = T[i <= j ? F[i, j] : zero(T) for i in 1:m, j in 1:n]
        for kk in k:-1:1
            isfinite(tau[kk]) || continue
            v = zeros(T, m); v[kk] = one(T); v[(kk + 1):m] = F[(kk + 1):m, kk]
            R .-= (v * (transpose(v) * R)) ./ tau[kk]
        end
        return R
    end
    # (96,64)/(64,96)/(70,50) exceed _QR_UNBLK_MAX: the BLOCKED compact-WY driver, generic over T since
    # 2026-09-13 (a partial last panel, a wide trailing block, and no trailing block on the last panel).
    @testset "$T" for (T, tol) in ((Float64, 1.0e-11), (Float32, 1.0e-4), (Float16, 0.1), (BigFloat, 1.0e-60))
        @testset "$(m)x$(n)" for (m, n) in ((1, 1), (8, 8), (16, 8), (8, 16), (33, 20), (96, 64), (64, 96), (70, 50))
            A0 = T.(randn(m, n))
            F = copy(A0); tau = zeros(T, min(m, n))
            PureBLAS.geqrf!(F, tau)
            rel = maximum(abs, recon(F, tau, T) .- A0) / max(maximum(abs, A0), eps(T))
            @test rel < tol
        end
    end
end

@testitem "gesvd! — generic T<:Real: singular values, and vectors refuse loudly" begin
    using PureBLAS, LinearAlgebra, Random
    Random.seed!(2718)
    @testset "$T" for (T, tol) in ((Float64, 1.0e-12), (Float32, 1.0e-5), (Float16, 5.0e-2), (BigFloat, 1.0e-12))
        @testset "$(m)x$(n)" for (m, n) in ((1, 1), (6, 6), (12, 7), (7, 12), (20, 20))
            A64 = randn(m, n)
            ref = svdvals(A64)                       # Float64 oracle — bounds BigFloat's achievable error
            S = PureBLAS.gesvd!(T.(A64); want_vectors = false)[1]
            @test maximum(abs, Float64.(S) .- ref) / ref[1] < tol
        end
    end
    # Vectors are Float64/complex only. Silently returning values where vectors were asked for is the
    # worse failure, so the generic path must throw.
    @test_throws ArgumentError PureBLAS.gesvd!(Float16.(randn(4, 4)))
    @test_throws ArgumentError PureBLAS.gesvd!(BigFloat.(randn(4, 4)); want_vectors = true)
end

# Regression: `orgtr!`/`ungtr!`'s in-place forms take a SEPARATE output Q, but netlib's DORGTR/ZUNGTR
# OVERWRITE A — so `orgtr!('L', A, tau, A)` is precisely what a caller migrating from LAPACK writes.
# That call used to return silently with ‖Q'Q − I‖ = 1.0 (garbage): `fill!(Q, 0)` destroys the
# reflectors stored in A before `_ormtr!` reads them. Measured with genuine sytrd/hetrd reflectors at
# n=64 — a distinct Q gives 2e-15, the aliased call 1.0, no error raised.
#
# NOTE the test needs REAL reflectors. An earlier version of this check passed `tau = zeros(...)`, which
# makes Q = I for both the aliased and non-aliased call — it reported "ok" for a live bug, and the tell
# was that BOTH arms printed exactly 0.000e+00.
@testitem "orgtr!/ungtr! reject an aliased output Q (netlib overwrites A; this form does not)" begin
    using PureBLAS, LinearAlgebra
    for (T, R, red, fn) in (
            (Float64, Float64, PureBLAS._sytrd_lower!, PureBLAS.orgtr!),
            (ComplexF64, Float64, PureBLAS._hetrd!, PureBLAS.ungtr!),
        )
        n = 32
        S = randn(T, n, n); S = (S + S') / 2
        A = copy(S); d = zeros(R, n); e = zeros(R, n - 1); tau = zeros(T, n)
        red(A, d, e, tau)
        @test count(!iszero, tau) > n ÷ 2            # guards against a vacuous zero-tau test
        Q = zeros(T, n, n)
        fn('L', copy(A), tau, Q)
        @test isapprox(Q' * Q, Matrix{T}(I, n, n); atol = 1.0e-12)   # the good call still works
        @test_throws ArgumentError fn('L', A, tau, A)              # the aliased one must THROW
    end
end

# A = F·D·Fᵀ (or F·D·Fᴴ) with dyadic entries, so every product is exact, and D[k] = 0 with column k of
# A nonzero: column k becomes exactly zero only after the panel's update. k sits inside the first panel
# the blocked driver factors (from the top for 'L', from the bottom for 'U'), and the factor must then
# reproduce A exactly, with D[k,k] == 0 where `info` points.
@testitem "sytrf/hetrf blocked: a column zeroed by the panel update reconstructs A" begin
    using PureBLAS, LinearAlgebra, Random
    n = 200
    for T in (Float64, ComplexF64), herm in (false, true), uplo in ('L', 'U')
        (herm && T <: Real) && continue
        @test PureBLAS._sytrf_nb(T, n) < n                      # the blocked path runs
        k = uplo == 'L' ? 3 : n - 2
        rng = MersenneTwister(1)
        q() = T <: Real ? T(rand(rng, (-0.25, 0.0, 0.25))) :
            T(rand(rng, (-0.25, 0.0, 0.25)), rand(rng, (-0.25, 0.0, 0.25)))
        L = Matrix{T}(I, n, n)
        for j in 1:n, i in (j + 1):n
            L[i, j] = q()
        end
        L[k, 1] = 1 / 4; L[k, 2] = -1 / 4                         # column k of A is nonzero
        uplo == 'U' && (L[n, k] = 1 / 4; L[n - 1, k] = -1 / 4)   # same, through Fᵀ
        d = fill(8.0, n); d[k] = 0.0
        Fm = uplo == 'L' ? L : Matrix(transpose(L))
        A0 = herm ? Fm * Diagonal(d) * Fm' : Fm * Diagonal(d) * transpose(Fm)
        @test !iszero(A0[k, k])
        A = copy(A0); ipiv = zeros(Int, n)
        info = herm ? PureBLAS.hetrf!(A, ipiv; uplo) : PureBLAS.sytrf!(A, ipiv; uplo)
        @test info == k
        @test iszero(A[k, k])
        @test all(iszero, uplo == 'L' ? A[(k + 1):n, k] : A[1:(k - 1), k])
        # LinearAlgebra's `Matrix(::BunchKaufman)` misassembles a complex symmetric factor (it does so
        # for reference LAPACK's nonsingular factor too), so reconstruct only where it is reliable.
        if !(T <: Complex && !herm)
            F = BunchKaufman(A, ipiv, uplo, !herm, false, info)
            @test iszero(opnorm(Matrix(F) - A0, 1))
        end
    end
end

# Every entry near underflow (2^-1018 ≈ 4·floatmin) or near overflow (2^1000 ≈ 1e301): the eigenvalue
# drivers scale A (and B) into LAPACK's safe band first, so σ·λ(A) must come back as λ(σA). Compared
# against the same driver at scale 1. A Schur form must come back at the input's scale too.
@testitem "geev/gees/ggev/gges: eigenvalues survive near-underflow and near-overflow scaling" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    key(z) = (round(real(z), sigdigits = 8), round(imag(z), sigdigits = 8))
    rel(a, b) = norm(sort(collect(a), by = key) - sort(collect(b), by = key)) / norm(b)
    n = 40
    for T in (Float64, ComplexF64)
        rng = MersenneTwister(5)
        A1 = T <: Real ? randn(rng, n, n) : randn(rng, T, n, n)
        B1 = T <: Real ? randn(rng, n, n) : randn(rng, T, n, n)
        ev(A) = (r = P.geev!('N', 'N', copy(A)); T <: Real ? complex.(r[1], r[2]) : r[1])
        sv(A) = (r = P.gees!('V', copy(A)); (r[3], r[1], r[2]))
        gv(A, B) = (r = P.ggev!('N', 'N', copy(A), copy(B)); T <: Real ? complex.(r[1], r[2]) ./ r[3] : r[1] ./ r[2])
        gs(A, B) = (r = P.gges!('V', 'V', copy(A), copy(B)); (r[3] ./ r[4], r[1], r[2], r[5], r[6]))
        # At 2^-1018 many entries of A1·s are subnormal and have already lost bits, so the reference is the
        # matrix the driver actually receives, brought back by the same power of two (exact).
        for s in (2.0^-1018, 2.0^1000)
            As = A1 .* s
            λ = ev(As ./ s)
            @test rel(ev(As) ./ s, λ) < 1.0e-12
            w, S, Z = sv(As)
            @test rel(w ./ s, λ) < 1.0e-12
            @test norm(Z * S * Z' - As) / (norm(A1) * s) < 1.0e-12              # Schur form at the input's scale
            for t in (1.0, s)                                                # A and B scaled independently
                Bt = B1 .* t
                μ = gv(As ./ s, Bt ./ t)
                @test rel(gv(As, Bt) .* (t / s), μ) < 1.0e-12
                ν, Sg, Pg, Q, Zg = gs(As, Bt)
                @test rel(ν .* (t / s), μ) < 1.0e-12
                @test norm(Q * Sg * Zg' - As) / (norm(A1) * s) < 1.0e-12
                @test norm(Q * Pg * Zg' - Bt) / (norm(B1) * t) < 1.0e-12
            end
        end
    end
end

@testitem "small-n register kernels (potrf, getri, complex geqrf) agree with the general-size paths" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    Random.seed!(2912)
    # Cholesky: every n the one-vector kernel accepts, against the vector base kernel — factor, failing
    # column, and the state left behind on failure (columns < j factored, the rest of the triangle
    # as the base kernel leaves it, the upper triangle never written).
    for T in (Float64, Float32)
        N = P._chol_tiny_max(T); W = P._vwidth(T)
        for n in 1:N, bad in 0:n
            G = randn(T, n, n); A0 = G * G' + n * I
            bad > 0 && (A0[bad, bad] = isodd(bad) ? -one(T) : T(NaN))
            ld = n + 3; Pa = randn(T, ld, n); Pb = copy(Pa)
            Pa[1:n, :] .= A0; Pb[1:n, :] .= A0
            fa = GC.@preserve Pa P._chol_tiny_f64!(pointer(Pa), n, ld, Val(W), Val(N))
            fb = GC.@preserve Pb P._chol_base_f64!(pointer(Pb), n, ld)
            @test fa == fb == bad
            @test triu(Pa[1:n, :], 1) == triu(A0, 1) && Pa[(n + 1):ld, :] == Pb[(n + 1):ld, :]
            La = tril(Pa[1:n, :]); Lb = tril(Pb[1:n, :])
            @test isequal(isnan.(La), isnan.(Lb))
            if bad == 0
                @test norm(La - Lb) <= 100 * eps(T) * norm(Lb)
                @test norm(La * La' - A0) <= 100 * eps(T) * norm(A0)
                @test tril(P.potrf!(copy(A0))) == La                  # the entry reaches this kernel
            end
        end
    end
    # Hermitian Cholesky: every n the register kernel accepts, against the vector base kernel, with the
    # same three checks. A column past the failing one keeps its input.
    for T in (Float64, Float32)
        Tc = Complex{T}; N = P._cchol_tiny_max(T)
        for n in 1:N, bad in 0:n
            G = randn(Tc, n, n); A0 = G * G' + n * I
            bad > 0 && (A0[bad, bad] = isodd(bad) ? -one(T) : T(NaN))
            ld = n + 3; Pa = randn(Tc, ld, n); Pb = copy(Pa)
            Pa[1:n, :] .= A0; Pb[1:n, :] .= A0
            fa = P._potf2b_lower!(view(Pa, 1:n, :), n); fb = P._cpotf2_lower!(view(Pb, 1:n, :), n)
            @test fa == fb == bad
            @test triu(Pa[1:n, :], 1) == triu(A0, 1) && Pa[(n + 1):ld, :] == Pb[(n + 1):ld, :]
            c = bad == 0 ? n : bad - 1
            La = tril(Pa[1:n, :])[:, 1:c]; Lb = tril(Pb[1:n, :])[:, 1:c]
            @test norm(La - Lb) <= 100 * eps(T) * norm(Lb)
            @test Pa[1:n, (bad + 1):n] == A0[:, (bad + 1):n] || bad == 0
            if bad == 0
                @test all(isreal, diag(La))
                @test norm(La * La' - A0) <= 100 * eps(T) * norm(A0)
                @test tril(P.potrf!(copy(A0))) == La                  # the entry reaches this kernel
            end
        end
    end
    # getri: the two-vector kernel against the blocked form (explicit width), plus a strided view.
    for T in (Float64, Float32)
        for n in 1:(P._getri_small_max(T) + 2), piv in (false, true)
            A = piv ? randn(T, n, n) : Matrix{T}(randn(T, n, n) + n * I)
            F = copy(A); ip = zeros(Int, n); P.getrf!(F, ip)
            X = P.getri!(copy(F), ip); B = copy(F)
            @test iszero(P._getri_info!(B, ip, n))
            @test norm(X - B) <= 2000 * eps(T) * cond(A) * norm(B)
            Pv = randn(T, n + 2, n + 1); P0 = copy(Pv); V = view(Pv, 2:(n + 1), 1:n); V .= F
            @test P.getri!(V, ip) == X
            Pv[2:(n + 1), 1:n] .= P0[2:(n + 1), 1:n]
            @test Pv == P0
        end
        F = Matrix{T}(randn(T, 6, 6) + 6I); ip = zeros(Int, 6); P.getrf!(F, ip)
        Z = copy(F); Z[4, 4] = 0
        @test_throws SingularException(4) P.getri!(Z, ip)
        ip[2] = 7; G = copy(F)
        @test_throws "outside 1:6" P.getri!(G, ip)
        @test G == F                                                  # rejected before A is touched
    end
    # complex QR: the one-vector column kernel against the pair-wise panel, including columns outside
    # the range the unscaled form accepts, trivial reflectors, and wide/tall shapes.
    for T in (ComplexF64, ComplexF32)
        R = real(T); W = P._vwidth(R)
        P._zqr_tiny_ok(R, 1) || continue
        for m in 1:W, n in (1, m, m + 3), kind in 1:6
            A = randn(T, m, n)
            kind == 2 && (A[:, 1] .= 0)
            kind == 3 && m > 1 && (A[2:end, 1] .= 0)
            kind == 4 && m > 1 && (A[2:end, 1] .= 0; A[1, 1] = real(A[1, 1]))
            kind == 5 && (A .*= sqrt(floatmin(R)))
            kind == 6 && (A .*= sqrt(floatmax(R)) / 4)
            k = min(m, n)
            X = copy(A); tx = zeros(T, k); P.qr_unblocked!(X, tx)
            Y = copy(A); ty = zeros(T, k); P._zqr_pairs!(Y, ty, m, n, m, sizeof(T), k)
            @test norm(X - Y) <= 200 * eps(R) * norm(Y)
            @test norm(tx - ty) <= 200 * eps(R) * max(norm(ty), one(R))
        end
    end
end

@testitem "trsm side L at the orders of the register kernel: it agrees with the dense base" begin
    using PureBLAS, LinearAlgebra, Random
    P = PureBLAS
    Random.seed!(3112)
    for T in (Float64, Float32)
        W = P._vwidth(T)
        for k in 1:(W * P._trsm_tiny_hmax(T)), n in (2, 3, W - 1, W, W + 1, 2W + 3), up in (true, false), tr in (true, false), unit in (true, false)
            n >= 2 || continue
            k <= P._trsm_tiny_kmax(T, tr) || continue
            # the fused leaf takes these; its columns are not independent of their position
            (up && T === Float64 && k >= P._TRSM_FUSED_MIN && P._trsm_fused_small(k, n, tr)) && continue
            A = Matrix{T}(randn(T, k, k) / 2k + I); B0 = randn(T, k, n)
            kw = (; side = 'L', uplo = up ? 'U' : 'L', transA = tr ? 'T' : 'N', diag = unit ? 'U' : 'N')
            X = copy(B0); P.trsm!(X, A; kw...)
            R = copy(B0); P._trsm_dense_L!(up, tr, unit, A, R)
            @test norm(X - R) <= 100 * k * eps(T) * norm(R)
            # one column's result does not depend on n or on where the column sits
            Y = hcat(B0[:, n], B0[:, n]); P.trsm!(Y, A; kw...)
            @test Y[:, 1] == Y[:, 2] == X[:, n]
            # views with larger leading dimensions: same bits, nothing outside written
            P0 = randn(T, k + 3, n + 2); Pv = copy(P0); Bv = view(Pv, 2:(k + 1), 2:(n + 1)); Bv .= B0
            Ap = randn(T, k + 2, k + 1); Av = view(Ap, 2:(k + 1), 1:k); Av .= A
            P.trsm!(Bv, Av; kw...)
            @test Bv == X
            Pv[2:(k + 1), 2:(n + 1)] .= P0[2:(k + 1), 2:(n + 1)]
            @test Pv == P0
        end
        A = Matrix{T}(randn(T, W, W) + W * I); A[2, 2] = 0; B0 = randn(T, W, W)
        X = copy(B0); P.trsm!(X, A); R = copy(B0); P._trsm_dense_L!(true, false, false, A, R)
        @test isequal(isfinite.(X), isfinite.(R))
        C = randn(T, W, W); A[2, 2] = W; P.trsm!(C, A)
        @test (@allocated P.trsm!(C, A)) == 0
    end
end

@testitem "small-n register kernels: extreme and unequal scales" begin
    using PureBLAS, LinearAlgebra, Random
    const P = PureBLAS
    Random.seed!(0x7e11)
    # Cholesky: the square of an entry leaves the number range although the factor is representable.
    @testset "potrf $T" for T in (Float32, Float64)
        fmin = floatmin(T); fmax = floatmax(T)
        for s in (T(1.0e20), T(1.0e-25), sqrt(fmin), sqrt(fmin) / 8, sqrt(fmax) / 4, sqrt(fmax) * 4, fmin * 64, fmax / 64)
            A = s .* T[1 0.5; 0.5 1]
            L = tril(P.potrf!(copy(A); uplo = 'L'))
            @test L ≈ sqrt(s) .* T[1 0; 0.5 sqrt(T(0.75))] rtol = 8 * eps(T)
            @test_throws PosDefException P.potrf!(s .* T[1 2; 2 1]; uplo = 'L')
            for n in (3, 4, 5, 7, 8, 9, 15, 16, 18)
                G = randn(T, n, n); M = G * G' + n * I; M ./= maximum(M)
                L1 = tril(P.potrf!(copy(M); uplo = 'L')); Ls = tril(P.potrf!(s .* M; uplo = 'L'))
                @test Ls ./ sqrt(s) ≈ L1 rtol = 64 * n * eps(T)
            end
        end
    end
    @test P.potrf!([1.0e-300 1.0e-170; 1.0e-170 1.5e-40]; uplo = 'L')[2, 2] ≈ sqrt(0.5e-40) rtol = 1.0e-14
    @testset "potrf $T" for T in (ComplexF32, ComplexF64)
        R = real(T); fmin = floatmin(R); fmax = floatmax(R)
        for s in (R(1.0e20), R(1.0e-25), sqrt(fmin), sqrt(fmin) / 8, sqrt(fmax) / 4, sqrt(fmax) * 4, fmin * 64, fmax / 64)
            @test_throws PosDefException P.potrf!(s .* T[1 2im; -2im 1]; uplo = 'L')
            for n in (2, 3, 4, 5, 7, 8, 9, 10)
                G = randn(T, n, n); M = G * G' + n * I; M ./= maximum(abs, M)
                L1 = tril(P.potrf!(copy(M); uplo = 'L')); Ls = tril(P.potrf!(s .* M; uplo = 'L'))
                @test Ls ./ sqrt(s) ≈ L1 rtol = 64 * n * eps(R)
            end
        end
    end
    # Complex QR: each column has its own scale. R[:, j] and Q do not depend on the scale of column j
    # beyond the factor itself, so the scaled matrix is compared with the unscaled one.
    @testset "geqrf $T" for T in (ComplexF32, ComplexF64)
        R = real(T)
        exps = R === Float32 ? (-33, -24, -12, 0, 12, 24, 31) : (-300, -170, -80, 0, 80, 170, 300)
        for m in 1:P._vwidth(R), n in (1, 2, m), rep in 1:6, realdata in (false, true)
            A0 = realdata ? T.(randn(R, m, n)) : randn(T, m, n)
            s = [R(10)^exps[rand(1:length(exps))] for _ in 1:n]
            F0 = copy(A0); t0 = zeros(T, min(m, n)); P.geqrf!(F0, t0)
            F = A0 .* transpose(s); t = zeros(T, min(m, n)); P.geqrf!(F, t)
            tol = 200 * m * n * eps(R) * cond(A0[:, 1:min(m, n)])
            @test all(j -> norm(F[1:min(j, m), j] ./ s[j] - F0[1:min(j, m), j]) <= tol * (1 + norm(A0[:, j])), 1:n)
            @test norm(t - t0) <= tol * (1 + norm(t0))
        end
        F = T[3; 4;;] .* floatmin(R) .* 256; t = zeros(T, 1); a = copy(F); P.geqrf!(F, t)
        P._vwidth(R) >= 2 && @test abs(F[1]) ≈ norm(a ./ floatmin(R)) * floatmin(R) rtol = 1.0e-3
    end
    # Triangular solve: the answer does not depend on the number of right-hand sides.
    @testset "trsm $T" for T in (Float32, Float64)
        sub = nextfloat(zero(T), 8); huge = floatmax(T) / 2
        for k in 1:P._vwidth(T), d in (sub, huge), up in ('U', 'L'), tr in ('N', 'T')
            A = Matrix{T}(I, k, k); A[1, 1] = d
            X0 = T.(rand(1:4, k, 3)); B = d === sub ? copy(X0) : ones(T, k, 3); d === sub && (B[1, :] .*= d)
            X = P.trsm!(copy(B), A; side = 'L', uplo = up, transA = tr)
            for j in 1:3
                @test X[:, j] == P.trsv!(A, B[:, j]; uplo = up, trans = tr)
            end
            d === sub && @test X == X0
        end
    end
end
