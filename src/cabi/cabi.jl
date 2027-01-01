# Mode 1 C/Fortran-ABI boundary: `@ccallable` entry points that libblastrampoline forwards to.
#
# Names are the ILP64 reference-BLAS symbols Julia's LinearAlgebra resolves (`@blasfunc` →
# trailing `64_`). All arguments are by reference (`Ptr`), column-major, 64-bit integers — the
# Fortran ABI. BLAS-1 takes no character arguments, so there are no hidden string-length args.
# These wrappers only unpack scalars and call the shared kernels (level1.jl) — zero allocation,
# trim-safe, and the juliac --trim entry points for libpureblas.so.
#
# The complex dot symbols are in cabi_cdot.jl. LinearAlgebra itself calls the `cblas_*dot*` names
# defined at the end of the BLAS-1 block below, which take their integers by value.

# void-returning, all 4 element types: axpy, scal, copy, swap.
for (p, T) in (("s", Float32), ("d", Float64), ("c", ComplexF32), ("z", ComplexF64))
    @eval begin
        Base.@ccallable function $(Symbol(p, "axpy_64_"))(
                n::Ptr{Int64}, a::Ptr{$T},
                x::Ptr{$T}, incx::Ptr{Int64}, y::Ptr{$T}, incy::Ptr{Int64}
            )::Cvoid
            _axpy!(unsafe_load(n), unsafe_load(a), x, unsafe_load(incx), y, unsafe_load(incy))
            return
        end
        Base.@ccallable function $(Symbol(p, "scal_64_"))(
                n::Ptr{Int64}, a::Ptr{$T},
                x::Ptr{$T}, incx::Ptr{Int64}
            )::Cvoid
            ix = unsafe_load(incx)
            ix <= 0 && return                      # reference ?scal: no-op for incx <= 0
            _scal!(unsafe_load(n), unsafe_load(a), x, ix)
            return
        end
        Base.@ccallable function $(Symbol(p, "copy_64_"))(
                n::Ptr{Int64}, x::Ptr{$T},
                incx::Ptr{Int64}, y::Ptr{$T}, incy::Ptr{Int64}
            )::Cvoid
            _copy!(unsafe_load(n), x, unsafe_load(incx), y, unsafe_load(incy))
            return
        end
        Base.@ccallable function $(Symbol(p, "swap_64_"))(
                n::Ptr{Int64}, x::Ptr{$T},
                incx::Ptr{Int64}, y::Ptr{$T}, incy::Ptr{Int64}
            )::Cvoid
            _swap!(unsafe_load(n), x, unsafe_load(incx), y, unsafe_load(incy))
            return
        end
    end
end

# real dot (sdot, ddot) → real scalar.
for (p, T) in (("s", Float32), ("d", Float64))
    @eval Base.@ccallable function $(Symbol(p, "dot_64_"))(
            n::Ptr{Int64}, x::Ptr{$T},
            incx::Ptr{Int64}, y::Ptr{$T}, incy::Ptr{Int64}
        )::$T
        return _dotu(unsafe_load(n), x, unsafe_load(incx), y, unsafe_load(incy))
    end
end

# nrm2 → real scalar (real and complex inputs).
for (sym, T, R) in (
        (:snrm2_64_, Float32, Float32), (:dnrm2_64_, Float64, Float64),
        (:scnrm2_64_, ComplexF32, Float32), (:dznrm2_64_, ComplexF64, Float64),
    )
    @eval Base.@ccallable function $sym(n::Ptr{Int64}, x::Ptr{$T}, incx::Ptr{Int64})::$R
        return _nrm2(unsafe_load(n), x, unsafe_load(incx))
    end
end

# asum → real scalar (real and complex inputs).
for (sym, T, R) in (
        (:sasum_64_, Float32, Float32), (:dasum_64_, Float64, Float64),
        (:scasum_64_, ComplexF32, Float32), (:dzasum_64_, ComplexF64, Float64),
    )
    @eval Base.@ccallable function $sym(n::Ptr{Int64}, x::Ptr{$T}, incx::Ptr{Int64})::$R
        return _asum(unsafe_load(n), x, unsafe_load(incx))
    end
end

# iamax → Int64 index.
for (sym, T) in (
        (:isamax_64_, Float32), (:idamax_64_, Float64),
        (:icamax_64_, ComplexF32), (:izamax_64_, ComplexF64),
    )
    @eval Base.@ccallable function $sym(n::Ptr{Int64}, x::Ptr{$T}, incx::Ptr{Int64})::Int64
        return Int64(_iamax(unsafe_load(n), x, unsafe_load(incx)))
    end
end

# CBLAS dot: the symbols LinearAlgebra's `dot`/`BLAS.dot`/`dotc`/`dotu` call. Integers are passed by
# value, and the complex forms store the result through a trailing pointer instead of returning it.
# The ILP64 names carry the `64_` suffix with no underscore before it (`cblas_ddot64_`).
for (p, T) in (("s", Float32), ("d", Float64))
    @eval Base.@ccallable function $(Symbol("cblas_", p, "dot64_"))(
            n::Int64, x::Ptr{$T}, incx::Int64, y::Ptr{$T}, incy::Int64
        )::$T
        return _dotu(n, x, incx, y, incy)
    end
end
for (p, T) in (("c", ComplexF32), ("z", ComplexF64)), (nm, kern) in (("dotu", :_dotu), ("dotc", :_dotc))
    @eval Base.@ccallable function $(Symbol("cblas_", p, nm, "_sub64_"))(
            n::Int64, x::Ptr{$T}, incx::Int64, y::Ptr{$T}, incy::Int64, res::Ptr{$T}
        )::Cvoid
        unsafe_store!(res, $kern(n, x, incx, y, incy))
        return
    end
end

# axpby: y := α·x + β·y in one pass over the elements, so the result is right when x and y are the
# same memory (each y[i] is read before it is written, and x[i] with it). This is OpenBLAS's
# extension, and its conventions are kept: with α = 0, x is not read (y := β·y); with β = 0, y is
# not read (y := α·x); with both zero, y := 0. A negative increment starts at the far end.
# incy = 0 is not a defined call and does nothing.
#
# The loops carry no `@simd ivdep`: LLVM vectorizes the unit-stride form behind a runtime overlap
# test, which keeps the element order of the scalar loop when x and y overlap at an offset.
@inline function _axpby_loop!(n::Int, a::T, x::Ptr{T}, incx::Int, b::T, y::Ptr{T}, incy::Int) where {T}
    ix = _start(n, incx); iy = _start(n, incy)
    if _exactzero(b)
        for _ in 1:n
            unsafe_store!(y, a * unsafe_load(x, ix), iy); ix += incx; iy += incy
        end
    else
        for _ in 1:n
            unsafe_store!(y, muladd(a, unsafe_load(x, ix), b * unsafe_load(y, iy)), iy); ix += incx; iy += incy
        end
    end
    return
end
@inline function _axpby!(n::Int, a::T, x::Ptr{T}, incx::Int, b::T, y::Ptr{T}, incy::Int) where {T}
    (n <= 0 || iszero(incy)) && return
    if _exactzero(a)
        if _exactzero(b)
            iy = _start(n, incy)
            for _ in 1:n
                unsafe_store!(y, zero(T), iy); iy += incy
            end
        else
            _scal!(n, b, y, abs(incy))      # the same n elements of y as a negative increment covers
        end
        return
    end
    # The unit-stride call is spelled with literal increments so that the loop is compiled with
    # constant strides and vectorizes.
    if incx == 1 && incy == 1
        # x and y the same vector: one pointer, so no overlap test stands before the vector loop.
        x == y ? _axpby_loop!(n, a, y, 1, b, y, 1) : _axpby_loop!(n, a, x, 1, b, y, 1)
    else
        _axpby_loop!(n, a, x, incx, b, y, incy)
    end
    return
end
for (p, T) in (("s", Float32), ("d", Float64), ("c", ComplexF32), ("z", ComplexF64))
    @eval Base.@ccallable function $(Symbol(p, "axpby_64_"))(
            n::Ptr{Int64}, a::Ptr{$T}, x::Ptr{$T}, incx::Ptr{Int64},
            b::Ptr{$T}, y::Ptr{$T}, incy::Ptr{Int64}
        )::Cvoid
        _axpby!(
            Int(unsafe_load(n)), unsafe_load(a), x, Int(unsafe_load(incx)),
            unsafe_load(b), y, Int(unsafe_load(incy))
        )
        return
    end
end

# ── Level-3 GEMM: the character-argument ABI ─────────────────────────────────────────────────
# First BLAS op with char args (transA/transB). Julia's LinearAlgebra ccalls dgemm_64_ as
#   (Ref{UInt8}, Ref{UInt8}, Ref{Int64}×3, Ref{T}, Ptr{T}, Ref{Int64}, …, Clong, Clong)
# i.e. two char args by reference FIRST, all by-ref scalars/arrays, then TWO trailing hidden Fortran
# string-length Clongs (value 1 each — ignored). Deref chars with unsafe_load → UInt8 → Char.
# ASCII-uppercase the char at the boundary (reference BLAS is case-insensitive via lsame; gemm!
# checks `!= 'N'` and `== 'C'`, so a lowercase 'c' would transpose-without-conjugate — a bug). Manual
# byte uppercase, not `uppercase(::Char)` (Unicode tables aren't trim-safe / 0-alloc).
@inline function _cabi_char(p::Ptr{UInt8})
    b = unsafe_load(p)
    return (0x61 <= b <= 0x7a) ? Char(b - 0x20) : Char(b)
end

# Option-letter checks on the uppercased character. Reference BLAS calls XERBLA for any other letter
# and returns without computing; the BLAS entries return likewise (no message is printed). LAPACK
# entries store the negative argument position in `info`.
@inline _cabi_trans_ok(c::Char) = c == 'N' || c == 'T' || c == 'C'
@inline _cabi_uplo_ok(c::Char) = c == 'U' || c == 'L'
@inline _cabi_diag_ok(c::Char) = c == 'U' || c == 'N'
@inline _cabi_side_ok(c::Char) = c == 'L' || c == 'R'

# LAPACK workspace query: any of lwork / lrwork / liwork equal to -1.
@inline _cabi_query(a::Ptr{Int64}) = unsafe_load(a) == Int64(-1)
@inline _cabi_query(a::Ptr{Int64}, b::Ptr{Int64}) = _cabi_query(a) || _cabi_query(b)
@inline _cabi_query(a::Ptr{Int64}, b::Ptr{Int64}, c::Ptr{Int64}) = _cabi_query(a) || _cabi_query(b) || _cabi_query(c)

# Argument checks of the LAPACK entries. `_ival` loads a by-reference integer. `_cabi_bad!` takes
# the negative position of the first invalid argument, or 0 when all are valid; a nonzero value is
# stored in `info` and the result is `true`, on which the entry returns without computing.
@inline _ival(p::Ptr{Int64}) = Int(unsafe_load(p))
@inline _cabi_bad!(info::Ptr{Int64}, bad::Int) = iszero(bad) ? false : (unsafe_store!(info, Int64(bad)); true)
@inline _cabi_jobv_ok(c::Char) = c == 'N' || c == 'V'

# `info` of a LAPACK entry whose body threw an exception it does not translate itself. Negative, so
# a caller that tests `info < 0` treats the call as failed; larger in magnitude than any argument
# position, so it cannot be read as one.
const _CABI_INFO_THROWN = Int64(-1000)
# Data from the caller that LAPACK does not test and the cores rely on. Pivots: one that names a row
# outside the matrix would send a solver outside the caller's memory; `ok` is the answer of `_ipiv_ok`
# or `_ipiv_bk_ok` (lu.jl). The τ of orgqr: `ok` is false for a non-finite entry.
# If `ok` is false, `info` receives `_CABI_INFO_THROWN` and the result is `true`, on which the entry
# returns; after `activate()` the caller is Julia and gets the exception of the native routine, from
# `thrower` (`_throw_ipiv`, `_throw_ipiv_bk` or `_throw_orgqr_tau`).
@inline _cabi_badpiv!(info::Ptr{Int64}, ok::Bool, thrower::F, routine::Symbol, n::Int) where {F} =
    ok ? false : (_ACTIVE[] && thrower(routine, n); unsafe_store!(info, _CABI_INFO_THROWN); true)

# The LAPACK entries, `name => argument types`, in the order they are defined. Each is an ordinary
# function of this package. The extensions PureBLASLapack1Ext and PureBLASLapack2Ext compile them, each
# in a process of its own, so no process holds the machine code of the whole library. Without an
# extension's image the entries work the same, compiled at their first use. `juliac/entry.jl` gives them
# their C symbols in libpureblas. (One concrete pair type: a pair per tuple type would compile `push!`
# once for every signature.)
const _CABI_LAPACK = Pair{Symbol, Any}[]

# `@_cabi_entry function name(x::T, ...)::Cvoid ... end` defines the function and lists it in
# `_CABI_LAPACK`. Every argument carries a concrete type.
macro _cabi_entry(fdef)
    call = fdef.args[1].args[1]
    types = Expr(:tuple, (a.args[2] for a in call.args[2:end])...)
    return esc(
        quote
            $fdef
            push!(_CABI_LAPACK, Pair{Symbol, Any}($(QuoteNode(call.args[1])), $types))
        end
    )
end

# Compile `entries`, a part of `_CABI_LAPACK`, into the package image being written.
function _compile_entries(entries)
    _one_image_thread!()
    for (name, types) in entries
        precompile(getglobal(@__MODULE__, name), types) || error("$name does not compile for $types")
    end
    return
end

# `@_cabi_lapack function name(args..., info::Ptr{Int64}, ...)::Cvoid ... end` defines such an
# entry with its body inside a handler. Called from another language, no Julia exception
# leaves the function: one that reaches the handler stores `_CABI_INFO_THROWN` in `info`. After
# `activate()` the caller is Julia (LinearAlgebra), so the exception goes on to it with its message and
# stack, an interrupt included. The argument checks at the top of each entry are what report an invalid
# argument by its position; the handler is for what they do not cover.
#
# The body is a function of its own, `_body_<name>`, with the entry's arguments, inlined into the
# handler. An invalid argument and a numerical failure are `info` values it stores and no exceptions, so
# the proof that it allocates nothing ("registered signatures: proofs", test/strict_kernel_tests.jl)
# reads it as it reads a native routine: a throw that no valid call reaches is not an allocation.
#
# An entry that needs scratch writes `borrow!(arn, T, m, n)`: a body that mentions `arn` runs inside
# `@scope arn` (arena.jl), so an entry allocates nothing once the arena holds its largest request.
_cabi_mentions(ex, s::Symbol) = ex === s || (ex isa Expr && any(a -> _cabi_mentions(a, s), ex.args))
macro _cabi_lapack(fdef)
    (fdef isa Expr && fdef.head === :function) || error("@_cabi_lapack: expected a function definition")
    body = fdef.args[2]
    _cabi_mentions(body, :arn) && (body = :(@scope arn $body))
    call = fdef.args[1].args[1]
    inner = Expr(:call, Symbol(:_body_, call.args[1]), call.args[2:end]...)
    fdef.args[2] = quote
        try
            $(Expr(:call, inner.args[1], (a.args[1] for a in call.args[2:end])...))
        catch
            _ACTIVE[] && rethrow()
            unsafe_store!(info, _CABI_INFO_THROWN)
        end
        return
    end
    return esc(
        quote
            @inline $(Expr(:function, inner, Expr(:block, body, :(return))))
            @_cabi_entry $fdef
        end
    )
end

# Pointer→matrix bridge: wrap each operand as an isbits `PtrMatrix` (ptr, rows, cols, ld) — a
# stride(1)==1, stride(2)==ld dense-column operand, exactly what gemm!'s `_strided1` fast path wants.
# Trim-safe and 0-alloc: PtrMatrix is isbits, so it passes BY VALUE into the non-inlined pack/driver
# kernels with no heap box (the SubArray-of-unsafe_wrap bridge it replaces cost ~384 B/call).
@inline function _gemm_cabi!(
        transa::Ptr{UInt8}, transb::Ptr{UInt8}, m::Int64, n::Int64, k::Int64,
        alpha::T, A::Ptr{T}, lda::Int64, B::Ptr{T}, ldb::Int64,
        beta::T, C::Ptr{T}, ldc::Int64
    ) where {T}
    ta = _cabi_char(transa); tb = _cabi_char(transb)
    trA = ta != 'N'; trB = tb != 'N'
    Arows = trA ? k : m; Acols = trA ? m : k    # op(A)=Aᵀ ⇒ A stored k×m; op(A)=A ⇒ m×k
    Brows = trB ? n : k; Bcols = trB ? k : n
    Am = PtrMatrix(A, Int(Arows), Int(Acols), Int(lda))
    Bm = PtrMatrix(B, Int(Brows), Int(Bcols), Int(ldb))
    Cm = PtrMatrix(C, Int(m), Int(n), Int(ldc))
    # `gemm!`'s own strided route, not the public kwarg `gemm!` (the kwarg entry boxes its keyword
    # args, measured +64 B). Every operand here is a `PtrMatrix` of a BLAS type, which is the case
    # where `gemm!` asks `_gemm_workers` for a worker count.
    _gemm_strided!(
        Cm, Am, Bm, alpha, beta, trA, trB, ta == 'C', tb == 'C', Int(m), Int(n), Int(k),
        _gemm_workers(Int(m), Int(n), Int(k))
    )
    return
end

# s/d/c/z GEMM @ccallable entries — two Ptr{UInt8} chars, by-ref scalars/arrays, two trailing Clongs.
for (p, T) in (("s", Float32), ("d", Float64), ("c", ComplexF32), ("z", ComplexF64))
    @eval Base.@ccallable function $(Symbol(p, "gemm_64_"))(
            transa::Ptr{UInt8}, transb::Ptr{UInt8}, m::Ptr{Int64}, n::Ptr{Int64}, k::Ptr{Int64},
            alpha::Ptr{$T}, A::Ptr{$T}, lda::Ptr{Int64}, B::Ptr{$T}, ldb::Ptr{Int64},
            beta::Ptr{$T}, C::Ptr{$T}, ldc::Ptr{Int64}, len_ta::Clong, len_tb::Clong
        )::Cvoid
        _gemm_cabi!(
            transa, transb, unsafe_load(m), unsafe_load(n), unsafe_load(k),
            unsafe_load(alpha), A, unsafe_load(lda), B, unsafe_load(ldb),
            unsafe_load(beta), C, unsafe_load(ldc)
        )
        return
    end
end

# Thread-count interface, the shape of `openblas_get_num_threads64_`/`openblas_set_num_threads64_`.
# libblastrampoline finds these by name in each library it has loaded and calls them from
# `LinearAlgebra.BLAS.get_num_threads`/`set_num_threads`; `activate` registers the names (lbt.jl).
#
# The setter calls `set_num_threads` through `_SET_THREADS_FN`, which only `activate` fills, so no
# `@ccallable` reaches the pool-creation path and a trimmed library never compiles it. While the
# pointer is null — always, in a trimmed library — the setter does nothing.
const _SET_THREADS_FN = Ref{Ptr{Cvoid}}(C_NULL)
Base.@ccallable function pureblas_get_num_threads64_()::Cint
    return Cint(get_num_threads())
end
Base.@ccallable function pureblas_set_num_threads64_(n::Cint)::Cvoid
    f = _SET_THREADS_FN[]
    f == C_NULL || ccall(f, Cvoid, (Cint,), n)
    return
end
