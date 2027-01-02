# Mode 1 C-ABI, batch 3: build-required LAPACK routines PureBLAS implements natively — syconv (syconv.jl)
# + trrfs (trrfs.jl). Shims forward the @ccallable _64_ symbols to those kernels; registered in
# cabi_forward.jl. Sigs cross-checked vs LinearAlgebra/src/lapack.jl. Also here: tgsen, gesvx and the
# complex bdsqr.

# ── syconv: convert a Bunch-Kaufman factorization's 2×2 D off-diagonals into `work` (LAPACK d/z/csyconv,
# WAY='C' — the only mode Julia's wrapper drives). `syconv!(uplo, A, ipiv, work) -> (A, work)`. All 4 types
# (the factorization is symmetric — sytrf — for real AND complex; no Hermitian syconv exists).
# `{s,d,c,z}syconv_64_(uplo, way, n, A, lda, ipiv, work, info, len_uplo, len_way)` — 2 chars.
for (p, T) in (("s", Float32), ("d", Float64), ("c", ComplexF32), ("z", ComplexF64))
    @eval @_cabi_lapack function $(Symbol(p, "syconv_64_"))(
            uplo::Ptr{UInt8}, way::Ptr{UInt8},
            n::Ptr{Int64}, A::Ptr{$T}, lda::Ptr{Int64}, ipiv::Ptr{Int64}, work::Ptr{$T},
            info::Ptr{Int64}, lu::Clong, lw::Clong
        )::Cvoid
        _cabi_bad!(
            info, !_cabi_uplo_ok(_cabi_char(uplo)) ? -1 : _cabi_char(way) != 'C' ? -2 : _ival(n) < 0 ? -3 :
                _ival(lda) < max(1, _ival(n)) ? -5 : 0
        ) && return
        N = Int(unsafe_load(n))
        Am = PtrMatrix(A, N, N, Int(unsafe_load(lda)))
        ip = PtrVector(ipiv, N)
        _cabi_badpiv!(info, _ipiv_bk_ok(ip, N), _throw_ipiv_bk, :syconv!, N) && return
        # The kernel does WAY='C', the one value the check above admits.
        iszero(N) || _syconv!(_cabi_char(uplo), Am, ip, PtrVector(work, N))
        unsafe_store!(info, Int64(0)); return
    end
end

# ── trrfs: triangular-solve error bounds (LAPACK d/z/c/strrfs). `trrfs!(uplo,trans,diag,A,B,X,Ferr,Berr)`.
# REAL: `{s,d}trrfs_64_(uplo,trans,diag,n,nrhs,A,lda,B,ldb,X,ldx,Ferr,Berr,work,iwork,info, 3 lens)`.
for (p, T) in (("s", Float32), ("d", Float64))
    @eval @_cabi_lapack function $(Symbol(p, "trrfs_64_"))(
            uplo::Ptr{UInt8}, trans::Ptr{UInt8},
            diag::Ptr{UInt8}, n::Ptr{Int64}, nrhs::Ptr{Int64}, A::Ptr{$T}, lda::Ptr{Int64},
            B::Ptr{$T}, ldb::Ptr{Int64}, X::Ptr{$T}, ldx::Ptr{Int64}, Ferr::Ptr{$T}, Berr::Ptr{$T},
            work::Ptr{$T}, iwork::Ptr{Int64}, info::Ptr{Int64}, lu::Clong, lt::Clong, ld::Clong
        )::Cvoid
        _cabi_bad!(
            info, !_cabi_uplo_ok(_cabi_char(uplo)) ? -1 : !_cabi_trans_ok(_cabi_char(trans)) ? -2 :
                !_cabi_diag_ok(_cabi_char(diag)) ? -3 : _ival(n) < 0 ? -4 : _ival(nrhs) < 0 ? -5 : _ival(lda) < max(1, _ival(n)) ? -7 :
                _ival(ldb) < max(1, _ival(n)) ? -9 : _ival(ldx) < max(1, _ival(n)) ? -11 : 0
        ) && return
        N = Int(unsafe_load(n)); R = Int(unsafe_load(nrhs))
        Am = PtrMatrix(A, N, N, Int(unsafe_load(lda)))
        Bm = PtrMatrix(B, N, R, Int(unsafe_load(ldb)))
        Xm = PtrMatrix(X, N, R, Int(unsafe_load(ldx)))
        _trrfs!(
            _cabi_char(uplo), _cabi_char(trans), _cabi_char(diag), Am, Bm, Xm,
            PtrVector(Ferr, R), PtrVector(Berr, R)
        )
        unsafe_store!(info, Int64(0)); return
    end
end
# COMPLEX: Ferr/Berr are REAL; `rwork` (real) replaces `iwork`.
for (p, T, Tr) in (("c", ComplexF32, Float32), ("z", ComplexF64, Float64))
    @eval @_cabi_lapack function $(Symbol(p, "trrfs_64_"))(
            uplo::Ptr{UInt8}, trans::Ptr{UInt8},
            diag::Ptr{UInt8}, n::Ptr{Int64}, nrhs::Ptr{Int64}, A::Ptr{$T}, lda::Ptr{Int64},
            B::Ptr{$T}, ldb::Ptr{Int64}, X::Ptr{$T}, ldx::Ptr{Int64}, Ferr::Ptr{$Tr}, Berr::Ptr{$Tr},
            work::Ptr{$T}, rwork::Ptr{$Tr}, info::Ptr{Int64}, lu::Clong, lt::Clong, ld::Clong
        )::Cvoid
        _cabi_bad!(
            info, !_cabi_uplo_ok(_cabi_char(uplo)) ? -1 : !_cabi_trans_ok(_cabi_char(trans)) ? -2 :
                !_cabi_diag_ok(_cabi_char(diag)) ? -3 : _ival(n) < 0 ? -4 : _ival(nrhs) < 0 ? -5 : _ival(lda) < max(1, _ival(n)) ? -7 :
                _ival(ldb) < max(1, _ival(n)) ? -9 : _ival(ldx) < max(1, _ival(n)) ? -11 : 0
        ) && return
        N = Int(unsafe_load(n)); R = Int(unsafe_load(nrhs))
        Am = PtrMatrix(A, N, N, Int(unsafe_load(lda)))
        Bm = PtrMatrix(B, N, R, Int(unsafe_load(ldb)))
        Xm = PtrMatrix(X, N, R, Int(unsafe_load(ldx)))
        _trrfs!(
            _cabi_char(uplo), _cabi_char(trans), _cabi_char(diag), Am, Bm, Xm,
            PtrVector(Ferr, R), PtrVector(Berr, R)
        )
        unsafe_store!(info, Int64(0)); return
    end
end

# ── tgsen: reorder a generalized Schur pair so selected eigenvalues lead. ijob/wantq/wantz are INTEGER
# args (no chars → no Clong). Julia calls twice (lwork=-1 query then real); the scratch comes from
# the arena, so the query reports minimal sizes. Only ijob = 0 is implemented, so pl/pr/dif are not
# referenced (Ptr{Cvoid}). `info` is 0, or 1 when a swap was rejected, and `m` is the dimension of the
# selected cluster; both come from `_tgsen_info!`, which updates A/B/Q/Z in place.
# `ztgsen_64_(ijob,wantq,wantz,select,n,A,lda,B,ldb,alpha,beta,Q,ldq,Z,ldz,m,pl,pr,dif,work,lwork,iwork,liwork,info)`.
#
# tgsen! always updates Q and Z. When wantq/wantz is 0, LAPACK does not reference Q/Z (ldq/ldz may be
# 1), so the update goes to an N×N arena scratch instead of the caller's buffer.
function _tgsen_cabi!(
        sel, S::PtrMatrix{T}, Tm::PtrMatrix{T}, Q::Ptr{T}, ldq::Ptr{Int64}, wantq::Ptr{Int64},
        Z::Ptr{T}, ldz::Ptr{Int64}, wantz::Ptr{Int64}, N::Int, al::PtrVector, be::PtrVector
    ) where {T}
    wq = !iszero(unsafe_load(wantq)); wz = !iszero(unsafe_load(wantz))
    nq = wq ? 0 : N; nz = wz ? 0 : N
    @scope arn begin
        qs = borrow!(arn, T, nq, nq); zs = borrow!(arn, T, nz, nz)
        fill!(qs, zero(T)); fill!(zs, zero(T))
        Qm = wq ? PtrMatrix(Q, N, N, Int(unsafe_load(ldq))) : qs
        Zm = wz ? PtrMatrix(Z, N, N, Int(unsafe_load(ldz))) : zs
        return _tgsen_info!(sel, S, Tm, Qm, Zm, al, be)
    end
end
# dtgsen's checks on ijob, n, lda, ldb, in its numbering. Only ijob = 0 (no condition estimates) is
# implemented, so any other value is reported as an invalid first argument.
# `pq` is the position of ldq (14 real, 13 complex); ldz is two places after it.
@inline _tgsen_cabi_argcheck(ijob::Int64, N::Int, lda::Int64, ldb::Int64, wq::Bool, ldq::Int, wz::Bool, ldz::Int, pq::Int) =
    !iszero(ijob) ? -1 : N < 0 ? -5 : lda < max(1, N) ? -7 : ldb < max(1, N) ? -9 :
    (ldq < 1 || (wq && ldq < N)) ? -pq : (ldz < 1 || (wz && ldz < N)) ? -(pq + 2) : 0
for (p, T) in (("c", ComplexF32), ("z", ComplexF64))
    @eval @_cabi_lapack function $(Symbol(p, "tgsen_64_"))(
            ijob::Ptr{Int64}, wantq::Ptr{Int64},
            wantz::Ptr{Int64}, select::Ptr{Int64}, n::Ptr{Int64}, A::Ptr{$T}, lda::Ptr{Int64},
            B::Ptr{$T}, ldb::Ptr{Int64}, alpha::Ptr{$T}, beta::Ptr{$T}, Q::Ptr{$T}, ldq::Ptr{Int64},
            Z::Ptr{$T}, ldz::Ptr{Int64}, m::Ptr{Int64}, pl::Ptr{Cvoid}, pr::Ptr{Cvoid}, dif::Ptr{Cvoid},
            work::Ptr{$T}, lwork::Ptr{Int64}, iwork::Ptr{Int64}, liwork::Ptr{Int64},
            info::Ptr{Int64}
        )::Cvoid
        N = Int(unsafe_load(n))
        if _cabi_query(lwork, liwork)                        # workspace query — the arena holds the scratch
            unsafe_store!(work, $T(1)); unsafe_store!(iwork, Int64(1))
            unsafe_store!(info, Int64(0)); return
        end
        bad = _tgsen_cabi_argcheck(
            unsafe_load(ijob), N, unsafe_load(lda), unsafe_load(ldb), !iszero(unsafe_load(wantq)), _ival(ldq),
            !iszero(unsafe_load(wantz)), _ival(ldz), 13
        )
        iszero(bad) || (unsafe_store!(info, Int64(bad)); return)
        S = PtrMatrix(A, N, N, Int(unsafe_load(lda)))
        Tm = PtrMatrix(B, N, N, Int(unsafe_load(ldb)))
        sel = PtrVector(select, N)
        inf, mm = _tgsen_cabi!(sel, S, Tm, Q, ldq, wantq, Z, ldz, wantz, N, PtrVector(alpha, N), PtrVector(beta, N))
        unsafe_store!(m, Int64(mm)); unsafe_store!(info, Int64(inf)); return
    end
end
# Real tgsen (dtgsen/stgsen): separate alphar/alphai/beta where the complex routines have alpha/beta.
# `{d,s}tgsen_64_(ijob,wantq,wantz,select,n,A,lda,B,ldb,alphar,alphai,beta,Q,ldq,Z,ldz,m,pl,pr,dif,work,lwork,iwork,liwork,info)`.
for (p, T) in (("s", Float32), ("d", Float64))
    @eval @_cabi_lapack function $(Symbol(p, "tgsen_64_"))(
            ijob::Ptr{Int64}, wantq::Ptr{Int64},
            wantz::Ptr{Int64}, select::Ptr{Int64}, n::Ptr{Int64}, A::Ptr{$T}, lda::Ptr{Int64},
            B::Ptr{$T}, ldb::Ptr{Int64}, alphar::Ptr{$T}, alphai::Ptr{$T}, beta::Ptr{$T},
            Q::Ptr{$T}, ldq::Ptr{Int64}, Z::Ptr{$T}, ldz::Ptr{Int64}, m::Ptr{Int64}, pl::Ptr{Cvoid},
            pr::Ptr{Cvoid}, dif::Ptr{Cvoid}, work::Ptr{$T}, lwork::Ptr{Int64}, iwork::Ptr{Int64},
            liwork::Ptr{Int64}, info::Ptr{Int64}
        )::Cvoid
        N = Int(unsafe_load(n))
        if _cabi_query(lwork, liwork)
            unsafe_store!(work, $T(1)); unsafe_store!(iwork, Int64(1))
            unsafe_store!(info, Int64(0)); return
        end
        bad = _tgsen_cabi_argcheck(
            unsafe_load(ijob), N, unsafe_load(lda), unsafe_load(ldb), !iszero(unsafe_load(wantq)), _ival(ldq),
            !iszero(unsafe_load(wantz)), _ival(ldz), 14
        )
        iszero(bad) || (unsafe_store!(info, Int64(bad)); return)
        S = PtrMatrix(A, N, N, Int(unsafe_load(lda)))
        Tm = PtrMatrix(B, N, N, Int(unsafe_load(ldb)))
        sel = PtrVector(select, N)
        al = borrow!(arn, Complex{$T}, N)
        inf, mm = _tgsen_cabi!(sel, S, Tm, Q, ldq, wantq, Z, ldz, wantz, N, al, PtrVector(beta, N))
        ar = PtrVector(alphar, N); ai = PtrVector(alphai, N)
        @inbounds for i in 1:N
            ar[i] = real(al[i]); ai[i] = imag(al[i])
        end
        unsafe_store!(m, Int64(mm)); unsafe_store!(info, Int64(inf)); return
    end
end

# ── gesvx: expert general solve (gesvx.jl driver). fact/trans/equed are chars (3 Clong lengths). equed
# is IN/OUT (written back for fact='E'). rpgf → work[1] (REAL gesvx) / rwork[1] (COMPLEX gesvx). REAL R/C/
# rcond/ferr/berr for complex. d/c/z are native (getrf! exists); s is mixed-precision (no native F32 getrf!).
# REAL: `{d}gesvx_64_(fact,trans,n,nrhs,A,lda,AF,ldaf,ipiv,equed,R,C,B,ldb,X,ldx,rcond,ferr,berr,work,iwork,info, 3 len)`.
let  # dgesvx (native Float64) + sgesvx (mixed-precision) share the REAL ABI (rpgf→work[1], trailing iwork).
    @eval @_cabi_lapack function dgesvx_64_(
            fact::Ptr{UInt8}, trans::Ptr{UInt8}, n::Ptr{Int64},
            nrhs::Ptr{Int64}, A::Ptr{Float64}, lda::Ptr{Int64}, AF::Ptr{Float64}, ldaf::Ptr{Int64},
            ipiv::Ptr{Int64}, equed::Ptr{UInt8}, R::Ptr{Float64}, C::Ptr{Float64}, B::Ptr{Float64},
            ldb::Ptr{Int64}, X::Ptr{Float64}, ldx::Ptr{Int64}, rcond::Ptr{Float64}, ferr::Ptr{Float64},
            berr::Ptr{Float64}, work::Ptr{Float64}, iwork::Ptr{Int64}, info::Ptr{Int64},
            lf::Clong, lt::Clong, le::Clong
        )::Cvoid
        _cabi_bad!(
            info, _cabi_gesvx_chk(
                _cabi_char(fact), _cabi_char(trans), _ival(n), _ival(nrhs), _ival(lda), _ival(ldaf), _cabi_char(equed), _ival(ldb),
                _ival(ldx)
            )
        ) && return
        _cabi_badpiv!(                                  # the pivots are an input for fact = 'F' alone
            info, _cabi_char(fact) != 'F' || _ipiv_ok(PtrVector(ipiv, _ival(n)), _ival(n), _ival(n)),
            _throw_ipiv, :gesvx!, _ival(n)
        ) && return
        _gesvx_real!(
            Float64, fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C, B, ldb, X, ldx,
            rcond, ferr, berr, work, info
        )
        return
    end
    @eval @_cabi_lapack function sgesvx_64_(
            fact::Ptr{UInt8}, trans::Ptr{UInt8}, n::Ptr{Int64},
            nrhs::Ptr{Int64}, A::Ptr{Float32}, lda::Ptr{Int64}, AF::Ptr{Float32}, ldaf::Ptr{Int64},
            ipiv::Ptr{Int64}, equed::Ptr{UInt8}, R::Ptr{Float32}, C::Ptr{Float32}, B::Ptr{Float32},
            ldb::Ptr{Int64}, X::Ptr{Float32}, ldx::Ptr{Int64}, rcond::Ptr{Float32}, ferr::Ptr{Float32},
            berr::Ptr{Float32}, work::Ptr{Float32}, iwork::Ptr{Int64}, info::Ptr{Int64},
            lf::Clong, lt::Clong, le::Clong
        )::Cvoid
        _cabi_bad!(
            info, _cabi_gesvx_chk(
                _cabi_char(fact), _cabi_char(trans), _ival(n), _ival(nrhs), _ival(lda), _ival(ldaf), _cabi_char(equed), _ival(ldb),
                _ival(ldx)
            )
        ) && return
        _cabi_badpiv!(                                  # the pivots are an input for fact = 'F' alone
            info, _cabi_char(fact) != 'F' || _ipiv_ok(PtrVector(ipiv, _ival(n)), _ival(n), _ival(n)),
            _throw_ipiv, :gesvx!, _ival(n)
        ) && return
        _gesvx_f32_mixed!(
            fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C, B, ldb, X, ldx,
            rcond, ferr, berr, work, info
        )
        return
    end
end
# COMPLEX: R/C/rcond/ferr/berr REAL; rpgf → rwork[1]; trailing rwork (not iwork).
for (p, T, Tr) in (("c", ComplexF32, Float32), ("z", ComplexF64, Float64))
    @eval @_cabi_lapack function $(Symbol(p, "gesvx_64_"))(
            fact::Ptr{UInt8}, trans::Ptr{UInt8},
            n::Ptr{Int64}, nrhs::Ptr{Int64}, A::Ptr{$T}, lda::Ptr{Int64}, AF::Ptr{$T}, ldaf::Ptr{Int64},
            ipiv::Ptr{Int64}, equed::Ptr{UInt8}, R::Ptr{$Tr}, C::Ptr{$Tr}, B::Ptr{$T}, ldb::Ptr{Int64},
            X::Ptr{$T}, ldx::Ptr{Int64}, rcond::Ptr{$Tr}, ferr::Ptr{$Tr}, berr::Ptr{$Tr},
            work::Ptr{$T}, rwork::Ptr{$Tr}, info::Ptr{Int64}, lf::Clong, lt::Clong, le::Clong
        )::Cvoid
        _cabi_bad!(
            info, _cabi_gesvx_chk(
                _cabi_char(fact), _cabi_char(trans), _ival(n), _ival(nrhs), _ival(lda), _ival(ldaf), _cabi_char(equed), _ival(ldb),
                _ival(ldx)
            )
        ) && return
        _cabi_badpiv!(                                  # the pivots are an input for fact = 'F' alone
            info, _cabi_char(fact) != 'F' || _ipiv_ok(PtrVector(ipiv, _ival(n)), _ival(n), _ival(n)),
            _throw_ipiv, :gesvx!, _ival(n)
        ) && return
        _gesvx_cplx!(
            $T, $Tr, fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C, B, ldb, X, ldx,
            rcond, ferr, berr, rwork, info
        )
        return
    end
end

# Shared shim bodies (kept out of @ccallable so the trimmer sees one concrete method each).
@inline function _gesvx_common!(
        ::Type{T}, ::Type{Tr}, fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv,
        equed, R, C, B, ldb, X, ldx, rcond, ferr, berr
    ) where {T, Tr}
    N = Int(unsafe_load(n)); RH = Int(unsafe_load(nrhs))
    Am = PtrMatrix(A, N, N, Int(unsafe_load(lda))); AFm = PtrMatrix(AF, N, N, Int(unsafe_load(ldaf)))
    Bm = PtrMatrix(B, N, RH, Int(unsafe_load(ldb))); Xm = PtrMatrix(X, N, RH, Int(unsafe_load(ldx)))
    ip = PtrVector(ipiv, N); Rv = PtrVector(R, N); Cv = PtrVector(C, N)
    _, eq, rc, _, _, rpgf, inf = _gesvx_info!(          # X, ferr and berr are left as they are when inf > 0
        _cabi_char(fact), _cabi_char(trans), Am, AFm, ip,
        _cabi_char(equed), Rv, Cv, Bm, Xm, PtrVector(ferr, RH), PtrVector(berr, RH)
    )
    unsafe_store!(equed, UInt8(eq)); unsafe_store!(rcond, Tr(rc))
    return rpgf, _gesvx_cabi_info(inf, rc, N, Tr)
end
# dgesvx's info: i for an exact zero pivot U(i,i); otherwise n+1 when rcond < dlamch('Epsilon') (half
# the spacing of 1, since LAPACK rounds), a warning that X was still computed; otherwise 0.
_gesvx_cabi_info(inf, rc, N, ::Type{Tr}) where {Tr} =
    Int64(inf > 0 ? inf : (rc < eps(Tr) / 2 ? N + 1 : 0))
function _gesvx_real!(
        ::Type{T}, fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C, B, ldb,
        X, ldx, rcond, ferr, berr, work, info
    ) where {T}
    rpgf, inf = _gesvx_common!(
        T, T, fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C, B, ldb,
        X, ldx, rcond, ferr, berr
    )
    unsafe_store!(work, T(rpgf)); unsafe_store!(info, inf); return
end
function _gesvx_cplx!(
        ::Type{T}, ::Type{Tr}, fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C,
        B, ldb, X, ldx, rcond, ferr, berr, rwork, info
    ) where {T, Tr}
    rpgf, inf = _gesvx_common!(
        T, Tr, fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C, B, ldb,
        X, ldx, rcond, ferr, berr
    )
    unsafe_store!(rwork, Tr(rpgf)); unsafe_store!(info, inf); return
end
# ── bdsqr (COMPLEX): SVD of a REAL bidiagonal (d,e real) accumulating real Givens into COMPLEX Vt/U/C.
# Native complex sweep (svd.jl `bdsqr!(uplo,d,e,Vt,U,C)`, robust Demmel–Kahan). `rwork` is the LAPACK
# real workspace (unused — the kernel needs none). `{c,z}bdsqr_64_(uplo,n,ncvt,nru,ncc,d,e,Vt,ldvt,U,ldu,
# C,ldc,rwork,info, len_uplo)`. Empty Vt/U/C (0 cols/rows) are handled by the kernel (isempty guards).
for (p, T, Tr) in (("c", ComplexF32, Float32), ("z", ComplexF64, Float64))
    @eval @_cabi_lapack function $(Symbol(p, "bdsqr_64_"))(
            uplo::Ptr{UInt8}, n::Ptr{Int64},
            ncvt::Ptr{Int64}, nru::Ptr{Int64}, ncc::Ptr{Int64}, d::Ptr{$Tr}, e::Ptr{$Tr}, Vt::Ptr{$T},
            ldvt::Ptr{Int64}, U::Ptr{$T}, ldu::Ptr{Int64}, C::Ptr{$T}, ldc::Ptr{Int64},
            rwork::Ptr{$Tr}, info::Ptr{Int64}, lu::Clong
        )::Cvoid
        N = Int(unsafe_load(n))
        NCVT = Int(unsafe_load(ncvt)); NRU = Int(unsafe_load(nru)); NCC = Int(unsafe_load(ncc))
        dv = PtrVector(d, N); ev = PtrVector(e, max(N - 1, 0))
        Vtm = PtrMatrix(Vt, N, NCVT, Int(unsafe_load(ldvt)))
        Um = PtrMatrix(U, NRU, N, Int(unsafe_load(ldu)))
        Cm = PtrMatrix(C, N, NCC, Int(unsafe_load(ldc)))
        ul = _cabi_char(uplo)
        bad = !_cabi_uplo_ok(ul) ? -1 : N < 0 ? -2 : NCVT < 0 ? -3 : NRU < 0 ? -4 : NCC < 0 ? -5 :
            _ival(ldvt) < (NCVT > 0 ? max(1, N) : 1) ? -9 : _ival(ldu) < max(1, NRU) ? -11 :
            _ival(ldc) < (NCC > 0 ? max(1, N) : 1) ? -13 : 0
        iszero(bad) || (unsafe_store!(info, Int64(bad)); return)
        unsafe_store!(info, Int64(_bdsqr_core!(ul == 'L', dv, ev, Vtm, Um, Cm))); return
    end
end

# sgesvx: promote to Float64, run the native driver, demote (no native real-F32 getrf!).
function _gesvx_f32_mixed!(
        fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, equed, R, C, B, ldb, X, ldx,
        rcond, ferr, berr, work, info
    )
    N = Int(unsafe_load(n)); RH = Int(unsafe_load(nrhs))
    Am = PtrMatrix(A, N, N, Int(unsafe_load(lda))); Bm = PtrMatrix(B, N, RH, Int(unsafe_load(ldb)))
    @scope arn begin
        Ad = borrow!(arn, Float64, N, N); _f32_to_f64!(Ad, Am, N, N)
        Bd = borrow!(arn, Float64, N, RH); _f32_to_f64!(Bd, Bm, N, RH)
        # AF/ipiv/R/C are inputs for fact='F' and outputs otherwise, and A/B are rescaled when equilibrated:
        # every one of them goes through the Float64 copies in both directions.
        AFm = PtrMatrix(AF, N, N, Int(unsafe_load(ldaf)))
        ipv = PtrVector(ipiv, N); Rv = PtrVector(R, N); Cv = PtrVector(C, N)
        AFd = borrow!(arn, Float64, N, N); _f32_to_f64!(AFd, AFm, N, N)
        Rd = borrow!(arn, Float64, N); Cd = borrow!(arn, Float64, N)
        @inbounds for j in 1:N
            Rd[j] = Float64(Rv[j]); Cd[j] = Float64(Cv[j])
        end
        Xd = borrow!(arn, Float64, N, RH); fd = borrow!(arn, Float64, RH); bd = borrow!(arn, Float64, RH)
        _, eq, rc, _, _, rpgf, inf = _gesvx_info!(
            _cabi_char(fact), _cabi_char(trans), Ad, AFd, ipv, _cabi_char(equed), Rd, Cd, Bd, Xd, fd, bd
        )
        _f64_to_f32!(AFm, AFd, N, N); _f64_to_f32!(Am, Ad, N, N); _f64_to_f32!(Bm, Bd, N, RH)
        @inbounds for j in 1:N
            Rv[j] = Float32(Rd[j]); Cv[j] = Float32(Cd[j])
        end
        if iszero(inf)
            _f64_to_f32!(PtrMatrix(X, N, RH, Int(unsafe_load(ldx))), Xd, N, RH)
            @inbounds for j in 1:RH
                PtrVector(ferr, RH)[j] = Float32(fd[j]); PtrVector(berr, RH)[j] = Float32(bd[j])
            end
        end
        unsafe_store!(equed, UInt8(eq)); unsafe_store!(rcond, Float32(rc))
        # n+1 is judged against single-precision epsilon: that is the precision the caller asked for.
        unsafe_store!(work, Float32(rpgf)); unsafe_store!(info, _gesvx_cabi_info(inf, rc, N, Float32))
    end
    return
end
