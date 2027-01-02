# Low-level BLAS Level-1 kernels in BLAS-native `(n, …, inc)` form. These are the single shared
# implementation behind both the C-ABI wrappers (cabi.jl) and the native/backend API
# (backend.jl, native.jl). Unit-stride dense inputs of real, complex and pair (`Dual{Tag,V,1}`) element
# types take SIMD.jl fast paths; every other `T<:Number`, mixed element types and any strided or
# negative increment use the generic scalar loop, which is exactly what makes Mode 2 differentiable.
#
# Increments: the two-vector kernels and `_scal!`/`_nrm2` walk backwards for a negative increment
# (`_start`); internal callers such as `_scale_y!` rely on that for `_scal!`. `_asum` and `_iamax`
# return 0 for `incx < 1`, as the reference routines do.

# y .= x
@inline function _copy!(n::Integer, x, incx::Integer, y, incy::Integer)
    n <= 0 && return y
    if incx == 1 && incy == 1 && _simd2(x, y)
        # One atomic read and a compare on the serial path, as at `_axpy!`. TWO streams — x read, y
        # written — so the working set is 2n·sizeof(T), the same as axpy's.
        nw = _l1_workers(2 * Int(n) * sizeof(_et(x)), Int(n), _et(x))
        nw > 1 && return _copy_threaded!(Int(n), x, y, nw)
        return _copy_simd!(Int(n), x, y)
    end
    # Complex and Dual vectors are contiguous 2n-real buffers and copy involves no arithmetic, so the real
    # SIMD kernel serves them as-is. LLVM does NOT vectorize the scalar loop below for ComplexF64 — it emits
    # a `memmove` call (bench/probes/cplx_copy_vec.jl: `_vectorized=false`), 1.9x slower than `_copy_simd!`
    # while L1-resident (89 vs 170 GB/s at n=1e3) and level from L2 on (within 2% at n=1e4/1e5).
    if incx == 1 && incy == 1 && (_cplx2(x, y) || _pair2(x, y))
        GC.@preserve x y _copy_simd!(2 * Int(n), _pairreal(x), _pairreal(y))
        return y
    end
    ix = _start(n, incx); iy = _start(n, incy)
    @inbounds for _ in 1:n
        _st!(y, iy, _ld(x, ix)); ix += incx; iy += incy
    end
    return y
end

# x ⇄ y
@inline function _swap!(n::Integer, x, incx::Integer, y, incy::Integer)
    n <= 0 && return nothing
    if incx == 1 && incy == 1 && _simd2(x, y)
        # FOUR streams, not two: swap reads AND writes both vectors, so the working set is 2n·sizeof(T)
        # of traffic in each direction. The admission floor is in bytes moved, so it takes 4n.
        nw = _l1_workers(4 * Int(n) * sizeof(_et(x)), Int(n), _et(x))
        nw > 1 && return _swap_threaded!(Int(n), x, y, nw)
        return _swap_simd!(Int(n), x, y)
    end
    # Same reasoning as `_copy!`; here the scalar loop lowers to memcpy+memmove through a temporary and runs
    # 2.4-3.1x slower than `_swap_simd!` at every size measured (n=1e3..1e5, same probe).
    if incx == 1 && incy == 1 && (_cplx2(x, y) || _pair2(x, y))
        GC.@preserve x y _swap_simd!(2 * Int(n), _pairreal(x), _pairreal(y))
        return nothing
    end
    ix = _start(n, incx); iy = _start(n, incy)
    @inbounds for _ in 1:n
        t = _ld(x, ix); _st!(x, ix, _ld(y, iy)); _st!(y, iy, t)
        ix += incx; iy += incy
    end
    return nothing
end

# x .*= a
@inline function _scal!(n::Integer, a::Number, x, incx::Integer)
    n <= 0 && return x
    # SME FIRST, AND IT MUST STAY FIRST: an SME-eligible call has to decline the pool. The matrix unit
    # is shared by the cluster, so splitting a call that could own it LOSES — M6 n=4096 Float64 reads
    # 503 GFLOP/s owned against 177 threaded-NEON. Taking the SME path before the pool is consulted
    # makes that true by construction rather than by a predicate someone has to remember.
    (incx == 1 && _sme_scal_ok(_et(x), Int(n), x)) && return _sme_scal!(Int(n), Float64(a), x)
    if incx == 1 && _simd1(x)
        ac = convert(_et(x), a)
        # One atomic read and a compare on the serial path, as at `_axpy!`. Elementwise, so the partition
        # cannot change a bit; ONE stream, so the working set is n·sizeof(T) rather than axpy's 2n.
        nw = _l1_workers(Int(n) * sizeof(_et(x)), Int(n), _et(x))
        nw > 1 && return _scal_threaded!(Int(n), ac, x, nw)
        return _scal_simd!(Int(n), ac, x)
    end
    if incx == 1 && _cplx_re(x)
        ac = convert(_et(x), a)
        if iszero(imag(ac))                                # real scalar × complex vec = real scal over 2n
            # THREADED ON THE SAME TERMS AS THE REAL BRANCH ABOVE. Reinterpreting to 2n reals makes this
            # an ordinary real scal, so it is eligible for the pool — but the admission has to be asked
            # for, and asking it from the REAL element type is what makes it answerable: `_l1_workers`
            # returns 1 for any complex `T` by construction, so a complex entry that reaches it is
            # declined whatever its size. Elementwise, so the partition cannot change a bit and there is
            # no reduction order to preserve — the same argument the real branch makes.
            R = real(_et(x))
            nw = _l1_workers(2 * Int(n) * sizeof(R), 2 * Int(n), R)
            GC.@preserve x begin
                p = _reptr(x)
                nw > 1 ? _scal_threaded!(2 * Int(n), real(ac), p, nw) :
                    _scal_simd!(2 * Int(n), real(ac), p)   # reals (OB fast-paths this too)
            end
            return x
        end
        return _scal_cmplx_simd!(Int(n), real(ac), imag(ac), x)   # true complex → interleaved swap-multiply
    end
    # Dual vector (ForwardDiff extension loaded): a REAL alpha scales value and partial alike, so it is the
    # real scal over the 2n-real buffer — exactly the complex bypass above. A dual alpha (nonzero partial)
    # runs the complex scal body under the dual multiply rule (`_pair_shuf`).
    if incx == 1 && _pairalg(x)
        av, ap = _parts(convert(_et(x), a))
        if iszero(ap)
            GC.@preserve x _scal_simd!(2 * Int(n), av, _pairreal(x))
            return x
        end
        return _scal_pair_simd!(Val(:dual), Int(n), av, ap, x)
    end
    # A complex alpha with zero imaginary part scales as the real number it equals, here as in the
    # unit-stride branches above, so the result does not depend on the stride or the element types
    # (`(2 + 0im)·(1 + Inf·im)` as a complex product has a NaN real part; as a real scaling it is 2).
    return (a isa Complex && _exactzero(imag(a))) ? _scal_loop!(n, real(a), x, incx) :
        _scal_loop!(n, a, x, incx)
end
@inline function _scal_loop!(n::Integer, a::Number, x, incx::Integer)
    ix = _start(n, incx)
    @inbounds for _ in 1:n
        _st!(x, ix, a * _ld(x, ix)); ix += incx
    end
    return x
end

# y .+= a .* x
#
# `@inline` is a MEASURED gate lever, not a style choice. The Zen4 BLAS-1 gate had six ops sitting a
# hair under 1.0 (axpy 0.999, dot 0.992, asum 0.990, scal 0.992, zaxpy 0.981, zdotc 0.973) — six
# independent kernel deficits of identical tiny size is implausible; one shared per-call cost is not.
# Decomposing the ladder (bench/probes/axpy_entry.jl, Chairmarks median) named it at n=1e4 on Zen4:
#   ob 1816.5 ns | raw kernel 1801.6 (1.0083 vs OB) | +knob 0.6 | +shape ladder 6.9 | +ENTRY 28.7
# i.e. the kernel already BEATS OpenBLAS and the public wrapper gives the win back. The knob lookup
# was the obvious suspect and is falsified at +0.6 ns. Out-of-line, this call cannot see that its
# arguments are a concrete `Vector{Float64}` with unit strides, so the whole branch chain below
# (`_simd2`/`_cplx2`/stride tests) stays live and the `convert` is a real call; inlined into a
# concrete call site every one of those tests const-folds to the single surviving branch.
@inline function _axpy!(n::Integer, a::Number, x, incx::Integer, y, incy::Integer)
    n <= 0 && return y
    # Reference quick return: with alpha exactly zero `x` is not read, so an Inf or NaN in it cannot
    # reach `y` and a `-0.0` in `y` keeps its sign. `_exactzero`, not `iszero`: a dual alpha with value 0
    # and a nonzero partial still changes `y`'s partials.
    _exactzero(a) && return y
    # SME first, and it must stay first — see `_scal!` above for why an SME-eligible call declines
    # the pool rather than being split across it.
    (incx == 1 && incy == 1 && _sme_axpy_ok(_et(x), Int(n), x, y)) &&
        return _sme_axpy!(Int(n), Float64(a), x, y)
    if incx == 1 && incy == 1 && _simd2(x, y)
        ac = convert(_et(x), a)
        # THREADING IS ONE ATOMIC READ ON THE SERIAL PATH. `_l1_workers` returns 1 after `_MT_NTHREADS[]`
        # alone when threading is off, which is the default, so this entry keeps the shape the `@inline`
        # note above is about: the whole branch chain const-folds at a concrete call site and the 28.7 ns
        # the public wrapper used to give back stays gone. The threaded call is `@noinline` and out of
        # line, so it costs the serial path nothing but the compare.
        nw = _l1_workers(2 * Int(n) * sizeof(_et(x)), Int(n), _et(x))
        nw > 1 && return _axpy_threaded!(Int(n), ac, x, y, nw)
        return _axpy_simd!(Int(n), ac, x, y)
    end
    if incx == 1 && incy == 1 && _cplx2(x, y)
        ac = convert(_et(x), a)
        if iszero(imag(ac))                                # real scalar × complex vecs = real axpy over 2n
            # Mirrors `_scal!`'s real-alpha branch, including why the admission is asked from `R`: two
            # streams of 2n reals, so the working set is twice the one-stream figure.
            R = real(_et(x))
            nw = _l1_workers(2 * (2 * Int(n)) * sizeof(R), 2 * Int(n), R)
            GC.@preserve x y begin
                px = _reptr(x); py = _reptr(y)
                nw > 1 ? _axpy_threaded!(2 * Int(n), real(ac), px, py, nw) :
                    _axpy_simd!(2 * Int(n), real(ac), px, py)
            end
            return y
        end
        return _axpy_cmplx_simd!(Int(n), real(ac), imag(ac), x, y)   # interleaved-complex SIMD axpy
    end
    # Dual vectors, real alpha: y_v += a·x_v and y_p += a·x_p are one real axpy over the 2n-real buffer
    # (see `_scal!`). A dual alpha runs the complex axpy body under the dual multiply rule (`_pair_shuf`).
    if incx == 1 && incy == 1 && _pair2(x, y)
        av, ap = _parts(convert(_et(x), a))
        if iszero(ap)
            GC.@preserve x y _axpy_simd!(2 * Int(n), av, _pairreal(x), _pairreal(y))
            return y
        end
        return _axpy_pair_simd!(Val(:dual), Int(n), av, ap, x, y)
    end
    # Zero-imaginary complex alpha: the real number it equals, as in `_scal!`.
    return (a isa Complex && _exactzero(imag(a))) ? _axpy_loop!(n, real(a), x, incx, y, incy) :
        _axpy_loop!(n, a, x, incx, y, incy)
end
@inline function _axpy_loop!(n::Integer, a::Number, x, incx::Integer, y, incy::Integer)
    ix = _start(n, incx); iy = _start(n, incy)
    @inbounds for _ in 1:n
        _st!(y, iy, muladd(a, _ld(x, ix), _ld(y, iy))); ix += incx; iy += incy
    end
    return y
end

# Σ (conjx ? conj(xᵢ) : xᵢ) · yᵢ
@inline function _dot_generic(n::Integer, x, incx::Integer, y, incy::Integer, conjx::Bool)
    s = zero(_et(x)) * zero(_et(y))
    n <= 0 && return s
    ix = _start(n, incx); iy = _start(n, incy)
    @inbounds for _ in 1:n
        xi = _ld(x, ix); yi = _ld(y, iy)
        s += (conjx ? conj(xi) : xi) * yi
        ix += incx; iy += incy
    end
    return s
end

# Unconjugated dot (BLAS ?dot / ?dotu).
@inline function _dotu(n::Integer, x, incx::Integer, y, incy::Integer)
    (incx == 1 && incy == 1 && _simd2(x, y)) && return _dot_blocked(Int(n), x, y, _et(x))
    (incx == 1 && incy == 1 && _cplx2(x, y)) && return _dot_cmplx_simd(Int(n), x, y, real(_et(x)), Val(false))
    # Dual vectors (ForwardDiff extension loaded): the complex dot body under the dual multiply rule; it hands
    # back (value, partial) and `_mkpair` builds the Dual with x's own tag. dotc is the same (no conj on a Real).
    (incx == 1 && incy == 1 && _pair2(x, y)) && return _mkpair(_et(x), _dot_pair_simd(Val(:dual), Int(n), x, y, _pairv(x), Val(false))...)
    return _dot_generic(n, x, incx, y, incy, false)
end

# Conjugated dot (BLAS ?dotc). For real T this equals `_dotu`.
@inline function _dotc(n::Integer, x, incx::Integer, y, incy::Integer)
    # SME first: the reduction accumulates into ZA rather than a z register, which is the whole of
    # the difference — see blas1/sme_l1.jl. Declines everything it cannot read directly, and taking it
    # ahead of `_dot_blocked` is what keeps an SME-eligible call off the pool.
    (incx == 1 && incy == 1 && _sme_dot_ok(_et(x), Int(n), x, y)) && return _sme_dot(Int(n), x, y)
    (incx == 1 && incy == 1 && _simd2(x, y)) && return _dot_blocked(Int(n), x, y, _et(x))
    (incx == 1 && incy == 1 && _cplx2(x, y)) && return _dot_cmplx_simd(Int(n), x, y, real(_et(x)), Val(true))
    (incx == 1 && incy == 1 && _pair2(x, y)) && return _mkpair(_et(x), _dot_pair_simd(Val(:dual), Int(n), x, y, _pairv(x), Val(false))...)
    return _dot_generic(n, x, incx, y, incy, true)
end

# The unscaled Σxᵢ² is exact to working precision only when it lies in [floatmin/eps, floatmax]. A
# square below floatmin is subnormal and carries an absolute error up to floatmin·eps/2; with the sum
# at least floatmin/eps that error is at most eps²·ss/2 per term. Below that bound, or on Inf/NaN, the
# scaled lassq path runs.
@inline _sumsq_ok(ss::R) where {R} = floatmin(R) / eps(R) <= ss <= floatmax(R)

# Euclidean norm. Fast path: SIMD sum-of-squares (real, unit-stride dense). If that sum is outside
# `_sumsq_ok`'s range, fall back to the overflow/underflow-safe scaled accumulation (LAPACK lassq) —
# the correctness boundary. Returns a real scalar.
@inline function _nrm2(n::Integer, x, incx::Integer)
    R = real(_et(x))
    n <= 0 && return zero(R)
    if incx == 1 && _simd1(x)
        ss = _sumsq_blocked(Int(n), x, _et(x))
        _sumsq_ok(ss) && return sqrt(ss)
    elseif incx == 1 && _cplx_re(x)
        GC.@preserve x begin                               # Σ|xᵢ|² over the interleaved 2n-real buffer
            # THE BLOCKED FORM, as the real branch above takes. Reinterpreting to 2n reals makes this an
            # ordinary real sum of squares, so it is eligible for the pool — but the eligibility has to
            # be asked for from the REAL element type, and the blocked entry is what asks. The grid is
            # `_red_block(R)` = 1024·_vwidth(R), which is even, so every block boundary and the ragged
            # tail land on a complex element boundary; and the fold is over block INDEX, so it depends
            # on (2n, R) alone and never on the worker count (req #11).
            ss = _sumsq_blocked(2 * Int(n), _reptr(x), R)
            _sumsq_ok(ss) && return sqrt(ss)
        end                                                # out of range → complex lassq fallback below
    elseif incx == 1 && _pairalg(x)
        # Dual: ‖x‖ = √(Σ x_v²) with partial Σ x_v·x_p / ‖x‖ — one `dupEven` FMA kernel gives both sums
        # (simd_kernels.jl). Guarded on BOTH sums: overflow/underflow of either takes the scaled slow path.
        GC.@preserve x begin
            xp = _pairreal(x)
            ss, sp = _sumsq_dual_simd(Int(n), xp)
            if _sumsq_ok(ss) && isfinite(sp)
                r = sqrt(ss)
                return _mkpair(_et(x), r, sp / r)
            end
            # OVERFLOW/UNDERFLOW: NOT the generic Dual lassq loop below. The design (docs/src/dual.md) said to
            # fall back to it, and the 1e200-scale test it prescribed showed that loop is numerically wrong
            # there: `_lassq` divides Duals, and ForwardDiff's quotient rule squares the denominator, so at
            # |x| ~ 1e200 the partial is garbage (measured −1.66 against the analytic −1.39; LinearAlgebra's
            # own `norm` over Duals gave −1.47 — the oracle is broken the same way). The value is fine either
            # way; only the derivative is lost. So scale on VALUES only — real lassq, no Dual division — and
            # take the partial as Σ (x_v/scale)·x_p / √ssq, every term of which is bounded by |x_p|.
            return _nrm2_dual_scaled(Int(n), xp, _et(x))
        end
    end
    scale = zero(R); ssq = one(R); z = zero(R)
    ix = _start(n, incx)
    @inbounds for _ in 1:n
        xi = _ld(x, ix); ix += incx
        scale, ssq = _nrm2_acc(scale, ssq, xi)
        z = _nrm2_zacc(z, xi)
    end
    return _nrm2_fin(scale, ssq, z)
end

# Dual nrm2, overflow/underflow-safe slow path (see the note in `_nrm2`). `xp` is the real Ptr over the
# interleaved [v p …] buffer; `D` the vector's Dual type. Two scalar passes: real lassq over the values,
# then the partial Σ (x_v/scale)·x_p / √ssq — no Dual arithmetic, so no Dual quotient rule to overflow.
# All-zero values return (0, 0), as the generic loop does. A NaN value leaves `scale` at 0 and puts the
# NaN in `ssq`; that case must not take the all-zero return, and falls through to a NaN result.
@noinline function _nrm2_dual_scaled(n::Int, xp::Ptr{V}, ::Type{D}) where {V <: BlasReal, D}
    scale = zero(V); ssq = one(V)
    @inbounds for j in 1:n
        scale, ssq = _lassq(scale, ssq, unsafe_load(xp, 2j - 1))
    end
    (iszero(scale) && !isnan(ssq)) && return _mkpair(D, zero(V), zero(V))
    sp = zero(V)
    @inbounds for j in 1:n
        sp = muladd(unsafe_load(xp, 2j - 1) / scale, unsafe_load(xp, 2j), sp)
    end
    rs = sqrt(ssq)
    return _mkpair(D, scale * rs, sp / rs)
end

# Σ |xᵢ|  (complex: Σ |Re|+|Im|). Returns a real scalar.
@inline function _asum(n::Integer, x, incx::Integer)
    R = real(_et(x))
    (n <= 0 || incx <= 0) && return zero(R)                # reference ?asum: 0 for incx < 1
    # SME first, same reason as `_dotc` above.
    (incx == 1 && _sme_asum_ok(_et(x), Int(n), x)) && return _sme_asum(Int(n), x)
    (incx == 1 && _simd1(x)) && return _asum_blocked(Int(n), x, _et(x))
    # dzasum = Σ|Re|+|Im| = asum over the 2n reals, through the BLOCKED entry for the reason given at
    # `_nrm2` above: the blocked form is what makes the call poolable, and its fold order is a function
    # of (2n, R) alone.
    (incx == 1 && _cplx_re(x)) &&
        (GC.@preserve x return _asum_blocked(2 * Int(n), _reptr(x), R))
    if incx == 1 && _pairalg(x)                            # Dual: Σ|x_v| with partial Σ flipsign(x_p, x_v)
        GC.@preserve x begin
            sa, sp = _asum_dual_simd(Int(n), _pairreal(x))
            return _mkpair(_et(x), sa, sp)
        end
    end
    s = zero(R); ix = _start(n, incx)
    @inbounds for _ in 1:n
        s += _l1(_ld(x, ix)); ix += incx
    end
    return s
end

# 1-based index of the first element maximising |xᵢ| (complex: |Re|+|Im|). 0 if n ≤ 0.
# Real unit-stride → SIMD argmax; complex unit-stride → complex SIMD argmax; else (strided, short, other
# T) → scalar below.
# The generic fallback also catches a dense Dual vector (ForwardDiff extension loaded): `_pairalg` is a
# compile-time `false` for every other type, so this stays the `= 0` it always was for them. The dual
# magnitude is |value| in both lanes of the pair (`_pmag2(Val(:dual), …)`) on the complex argmax scaffold.
@inline function _iamax_simd_try(n::Integer, x)
    _pairalg(x) || return 0
    xp = _pairreal(x)
    n < 4 * _vwidth(_et(xp)) && return 0
    GC.@preserve x return _iamax_pair_simd!(Val(:dual), Int(n), xp)
end
@inline _iamax_simd_try(n::Integer, x::Ptr{T}) where {T <: BlasReal} =
    n < 4 * _vwidth(T) ? 0 : _iamax_blocked(Int(n), x, T)
# Ptr{Complex} — the Mode-1 C-ABI shape. Without this method `icamax_64_`/`izamax_64_` fell through to
# the generic `= 0` above and ran the SCALAR loop, while the identical call on a `StridedVector{Complex}`
# (Mode 2, and everything bench/plots.jl measures) took the SIMD path. A wire-the-fastest-path miss that
# no gate row could see. Same n ≥ 4W guard as the sibling methods.
@inline _iamax_simd_try(n::Integer, x::Ptr{Complex{T}}) where {T <: BlasReal} =
    n < 4 * _vwidth(T) ? 0 : _iamax_cmplx_simd!(Int(n), Ptr{T}(x))
@inline function _iamax_simd_try(n::Integer, x::StridedVector{T}) where {T <: BlasReal}
    (stride(x, 1) == 1 && n >= 4 * _vwidth(T)) || return 0
    return _iamax_blocked(Int(n), x, T)   # `_iamax_blocked` holds its own `GC.@preserve`
end
@inline function _iamax_simd_try(n::Integer, x::StridedVector{Complex{T}}) where {T <: BlasReal}
    (stride(x, 1) == 1 && n >= 4 * _vwidth(T)) || return 0
    GC.@preserve x return _iamax_cmplx_simd!(Int(n), Ptr{T}(pointer(x)))
end
# An arena borrow (`borrow!(s, T, n)`, arena.jl) is a `PtrVector`, which is neither a `Ptr` nor in the
# `StridedVector` union — so a converted routine's scratch would fall to the generic `= 0` above and run
# the SCALAR argmax, where the `view(ws.field, 1:n)` it replaces took the StridedVector method. That is
# the izamax miss recorded three lines up, re-arriving through the workspace refactor. ONE forwarding
# method rather than a real/complex pair: `pointer` re-dispatches onto whichever `Ptr` method fits, and
# a non-`BlasReal` element type still lands on the generic `= 0`. No `GC.@preserve` — a PtrVector's
# buffer is owned by the arena slab (or by a C caller), never by this argument.
@inline _iamax_simd_try(n::Integer, x::PtrVector) = _iamax_simd_try(n, pointer(x))

@inline function _iamax(n::Integer, x, incx::Integer)
    (n <= 0 || incx <= 0) && return 0                      # reference i?amax: 0 for incx < 1
    if incx == 1
        v = _iamax_simd_try(n, x)
        v > 0 && return v
    end
    ix = _start(n, incx)
    best = _l1v(_ld(x, ix)); bi = 1; ix += incx           # `_l1v`: |value| for Dual, `_l1` otherwise
    @inbounds for k in 2:n
        v = _l1v(_ld(x, ix))
        if v > best
            best = v; bi = k
        end
        ix += incx
    end
    return bi
end
