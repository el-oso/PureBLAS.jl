# Overlap checks for the native entry points: an output that shares memory with an input of the same
# call raises an `ArgumentError`.
#
# The test never reports an overlap that is not there. Two operands are compared only when both are
# `_addressable`, and an overlap is reported only when it is proven:
#   * each operand is reduced to equally spaced runs of contiguous bytes (`_runs`): a matrix with unit
#     row stride is one run per column, a vector with step `s` is one run per element, and a
#     contiguous vector or a single column is one run;
#   * two operands with the same spacing between runs (two blocks of one parent matrix, a row and a
#     block of it, two vectors with the same step), or where one of them is a single run, get the
#     exact answer in O(1), including row blocks that interleave in memory;
#   * two operands with different spacings get `false` once their address ranges intersect, because
#     the exact answer is not O(1).
# Addresses are compared in bytes, so operands of different element types are handled alike.

const _PtrBacked = Union{PtrMatrix, PtrVector}

# Operands whose element addresses `pointer`, `strides` and `Base.elsize` give without a method that
# can throw: `Array`, `PtrMatrix`/`PtrVector`, and strided views and reshapes rooted at one of them.
@inline _addressable(::Union{Array, PtrMatrix, PtrVector}) = true
@inline _addressable(A::Union{Base.StridedSubArray, Base.StridedReshapedArray}) = _addressable(parent(A))
@inline _addressable(_) = false

@inline _mns(A::AbstractVector) = (length(A), 1, Int(stride(A, 1)), 0)
@inline _mns(A::AbstractMatrix) = (size(A, 1), size(A, 2), Int(stride(A, 1)), Int(stride(A, 2)))

# `(ok, p, w, n, L)`: the elements of a non-empty `A` are `n` runs of `w` bytes, run `j` (from 0)
# starting at address `p + j*L`. `L` is zero when `n` is one. `ok` is false for a layout that is not
# of this form (a matrix with more than one row and column whose row stride is not ±1).
@inline function _runs(A)
    es = Int(Base.elsize(A))
    m, n, s1, s2 = _mns(A)
    iszero(s1) && (m = 1)
    iszero(s2) && (n = 1)
    p = UInt(pointer(A))
    if m == 1 || n == 1                     # a line of k elements, s elements apart
        k, s = n == 1 ? (m, s1) : (n, s2)
        as = abs(s)
        s < 0 && (p -= ((k - 1) * as * es) % UInt)
        return (k == 1 || as == 1) ? (es > 0, p, k * es, 1, 0) : (es > 0, p, es, k, as * es)
    elseif abs(s1) == 1                     # n columns, each a contiguous run of m elements
        as = abs(s2)
        s1 < 0 && (p -= ((m - 1) * es) % UInt)
        s2 < 0 && (p -= ((n - 1) * as * es) % UInt)
        return (es > 0, p, m * es, n, as * es)
    else
        return (false, p, 0, 0, 0)
    end
end

# `(p, w)`: the elements of a non-empty `A` lie in the `w` bytes that start at address `p`. Computed
# without a branch for any strides; meaningless for an empty `A`.
@inline function _hull(A)
    es = Int(Base.elsize(A))
    m, n, s1, s2 = _mns(A)
    d1 = (m - 1) * s1 * es
    d2 = (n - 1) * s2 * es
    return UInt(pointer(A)) + (min(d1, 0) + min(d2, 0)) % UInt, (abs(d1) + abs(d2) + es) % UInt
end

# `false` only when `a` and `b` share no byte: one is empty or their address ranges are disjoint.
# One branch-free test; `_overlap` runs its exact analysis only after it.
@inline function _hulls_meet(a, b)
    pa, wa = _hull(a)
    pb, wb = _hull(b)
    return ((pb - pa < wa) | (pa - pb < wb)) & !isempty(a) & !isempty(b)
end

# Exact part of `_overlap`, for two run sets whose address ranges intersect and whose spacings agree
# (`L`; a single run takes the other operand's spacing). `d` is the address of b's first run minus
# that of a's. Run j of a and run k of b intersect iff  d - wa < (j - k)*L < d + wb,  and j - k takes
# every value in [1 - nb, na - 1].
@noinline function _runs_meet(d::Int, wa::Int, na::Int, wb::Int, nb::Int, L::Int)
    x = d - wa
    q = fld(x, L)                           # smallest admissible j - k is q + 1
    s = (x - q * L) + wa + wb - 1           # largest is fld(d + wb - 1, L) = q + fld(s, L)
    thi = q + (s < 3L ? (s >= L) + (s >= 2L) : fld(s, L))
    return max(q + 1, 1 - nb) <= min(thi, na - 1)
end

"""
    _overlap(a, b) -> Bool

`true` only when the strided arrays `a` and `b` are proven to share at least one byte. `false` for
an empty operand, for an operand that is not `_addressable`, and for a pair whose layouts do not
allow an exact O(1) answer.
"""
@inline function _overlap(a, b)
    (_addressable(a) && _addressable(b)) || return false
    _hulls_meet(a, b) || return false
    oka, pa, wa, na, La = _runs(a)
    okb, pb, wb, nb, Lb = _runs(b)
    (oka & okb) || return false
    dp = pb - pa                            # wraps: a small value exactly when pb is at or after pa
    dn = pa - pb
    ina = dp < ((na - 1) * La + wa) % UInt  # b's first byte lies in a's address range
    (ina || dn < ((nb - 1) * Lb + wb) % UInt) || return false
    (La == Lb || iszero(La) || iszero(Lb)) || return false
    return _runs_meet(ina ? dp % Int : -(dn % Int), wa, na, wb, nb, max(La, Lb, 1))
end

# Same elements in the same order: the one overlap an elementwise vector operation is defined for.
@inline _same_vec(a, b) =
    _addressable(a) && _addressable(b) && length(a) == length(b) &&
    stride(a, 1) == stride(b, 1) && Base.elsize(a) == Base.elsize(b) && UInt(pointer(a)) == UInt(pointer(b))

# A rectangle that lies strictly inside the `lower` (else upper) triangle of `A`. A routine that
# references one triangle of `A` may have another operand in the other triangle, so only this part
# of `A` is compared. Empty when `A` has fewer than two rows or columns.
@inline function _tri_part(A::AbstractMatrix, lower::Bool)
    m, n = size(A)
    if lower
        h = min(n, m >> 1)
        return view(A, (h + 1):m, 1:h)
    else
        h = min(m, n >> 1)
        return view(A, 1:h, (n - h + 1):n)
    end
end

# The first n(n+1)/2 elements of `AP`: all that a packed routine of order `n` references.
@inline _packed_part(AP::AbstractVector, n::Integer) = view(AP, 1:min(length(AP), (Int(n) * (Int(n) + 1)) >> 1))

# Columns `cols` of row `r` of band storage `AB`, as a 1×length(cols) block; empty when `AB` has no
# such row or columns. A band routine references only part of `AB`, so one fully referenced row is
# compared: the main diagonal for a general or symmetric band, the first off-diagonal for a
# triangular band (whose main diagonal is not referenced when `diag == 'U'`).
@inline function _band_row(AB::AbstractMatrix, r::Integer, cols::UnitRange{Int})
    ok = 1 <= r <= size(AB, 1) && 1 <= first(cols) && last(cols) <= size(AB, 2)
    return view(AB, ok ? (Int(r):Int(r)) : (1:0), ok ? cols : (1:0))
end

@noinline _throw_overlap(op::Symbol, out::Symbol, inp::Symbol) =
    throw(ArgumentError(lazy"$op: output `$out` overlaps input `$inp`; the result would depend on the order of evaluation"))

# The entry-point check. A `PtrMatrix`/`PtrVector` operand comes from the C interface, which keeps
# reference BLAS semantics and never throws, or from arena scratch, so such a pair is not checked.
@inline function _chk_overlap(op::Symbol, out, inp, outname::Symbol, inname::Symbol)
    (out isa _PtrBacked || inp isa _PtrBacked) && return nothing
    _overlap(out, inp) && _throw_overlap(op, outname, inname)
    return nothing
end

# `_chk_overlap` for an elementwise vector operation, which is defined when both are the same vector.
@inline function _chk_overlap_vec(op::Symbol, out, inp, outname::Symbol, inname::Symbol)
    (out isa _PtrBacked || inp isa _PtrBacked) && return nothing
    (_overlap(out, inp) && !_same_vec(out, inp)) && _throw_overlap(op, outname, inname)
    return nothing
end

# Predicate for the LAPACK entries that reject aliased arguments: the exact test for a strided pair,
# `Base.mightalias` (conservative) for any other pair, `false` for the C interface's operands.
@inline function _aliased(a, b)
    (a isa _PtrBacked || b isa _PtrBacked) && return false
    return (_addressable(a) && _addressable(b)) ? _overlap(a, b) : Base.mightalias(a, b)
end
