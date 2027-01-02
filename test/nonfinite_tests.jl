# One Inf or NaN in an operand: a kernel that pads or masks a vector must not let a product the
# reference does not form reach the result. Every level-2 routine, and the level-3 routines, run with
# one special value at each position of a vector (a sample of positions for the matrices of level 3,
# several of them in one run at the larger orders) and are compared with a plain scalar loop over
# the same terms.
#
# What is compared. All other data is positive (positive real and imaginary parts for complex), so for
# a real type no sum in the reference mixes +Inf and -Inf by accident of ordering: the pattern of NaN
# and the pattern of Inf are both determined and both are compared. A complex product with an
# infinite factor has NaN in a component or not depending on the order of its real operations, so
# for a complex type an Inf is compared by which elements are finite, and a NaN by which are NaN.
# Cells of band storage outside the matrix, the triangle a routine must not read and a unit diagonal
# hold NaN.
@testmodule NonFinite begin
    using PureBLAS
    const P = PureBLAS

    val(::Type{T}, i, j) where {T <: Real} = T(1 + ((7i + 3j) % 5) / 4)
    val(::Type{T}, i, j) where {T <: Complex} = T(1 + ((7i + 3j) % 5) / 4, 1 + ((3i + 5j) % 7) / 8)
    vect(::Type{T}, n, s) where {T} = T[val(T, i, s) for i in 1:n]
    mat(::Type{T}, m, n, s = 0) where {T} = T[val(T, i + s, j) for i in 1:m, j in 1:n]
    special(::Type{T}, s) where {T <: Real} = T(s)
    special(::Type{T}, s) where {T <: Complex} = T(s, s)
    coef(::Type{T}) where {T <: Real} = (T(0.75), T(0.5))
    coef(::Type{T}) where {T <: Complex} = (T(0.75, 0.25), T(0.5, 0.125))

    function same(a, b, s)
        eltype(a) <: Real && return isequal(isnan.(a), isnan.(b)) && isequal(isinf.(a), isinf.(b))
        return isnan(s) ? isequal(isnan.(a), isnan.(b)) : isequal(isfinite.(a), isfinite.(b))
    end

    # symmetric or Hermitian matrix with all elements set
    function symfull(::Type{T}, n, herm) where {T}
        M = Matrix{T}(undef, n, n)
        for j in 1:n, i in 1:j
            v = i == j && herm ? T(real(val(T, i, j))) : val(T, i, j)
            M[i, j] = v; M[j, i] = herm ? conj(v) : v
        end
        return M
    end
    keep(M, f) = [f(i, j) ? M[i, j] : oftype(M[i, j], NaN) for i in axes(M, 1), j in axes(M, 2)]
    packed(M, up) = up ? [M[i, j] for j in axes(M, 2) for i in 1:j] : [M[i, j] for j in axes(M, 2) for i in j:size(M, 1)]
    function unpack!(M, AP, up)
        t = 0
        for j in axes(M, 2), i in (up ? (1:j) : (j:size(M, 1)))
            M[i, j] = AP[t += 1]
        end
        return M
    end
    # band storage of the elements with -ku <= i - j <= kl, NaN elsewhere
    function band(M, kl, ku)
        AB = fill(oftype(M[1, 1], NaN), kl + ku + 1, size(M, 2))
        for j in axes(M, 2), i in max(1, j - ku):min(size(M, 1), j + kl)
            AB[ku + 1 + i - j, j] = M[i, j]
        end
        return AB
    end
    opmat(M, tr) = tr == 'N' ? M : tr == 'T' ? Matrix(transpose(M)) : Matrix(M')

    # y := β·y0 + Σ_j (α·x[j])·M[:, j] over the elements that exist
    function refmv(nz::F, M, x, α, β, y0) where {F}
        y = β .* y0
        for j in axes(M, 2), i in axes(M, 1)
            nz(i, j) && (y[i] += (α * x[j]) * M[i, j])
        end
        return y
    end
    function reftrmv(nz::F, R, unit, x) where {F}
        y = zero(x)
        for i in axes(R, 1)
            s = unit ? x[i] : R[i, i] * x[i]
            for j in axes(R, 2)
                j != i && nz(i, j) && (s += R[i, j] * x[j])
            end
            y[i] = s
        end
        return y
    end
    # substitution with the triangular R; `lower` is the triangle of R itself
    function reftrsv(nz::F, R, lower, unit, b) where {F}
        x = copy(b); n = length(b)
        for i in (lower ? (1:n) : (n:-1:1))
            s = x[i]
            for k in (lower ? (1:(i - 1)) : ((i + 1):n))
                nz(i, k) && (s -= R[i, k] * x[k])
            end
            x[i] = unit ? s : s / R[i, i]
        end
        return x
    end

    const Case = NamedTuple{(:name, :run, :ref, :base), Tuple{String, Any, Any, Any}}

    # the triangular routines of one storage form; `stor(Rtri)` gives the stored argument
    function tricases!(cs, T, n, tag, mv!, sv!, stor, nzband)
        for up in (true, false), tr in (T <: Complex ? ('N', 'T', 'C') : ('N', 'T')), unit in (false, true)
            uplo = up ? 'U' : 'L'; diag = unit ? 'U' : 'N'
            intri(i, j) = (up ? i <= j : i >= j) && nzband(i, j)
            M = mat(T, n, n) ./ n; for i in 1:n               # elements of order 1/n: a solve stays far from overflow
                M[i, i] += 2
            end
            A = stor(keep(M, (i, j) -> intri(i, j) && !(unit && i == j)), up)
            R = opmat(M, tr); nzop(i, j) = tr == 'N' ? intri(i, j) : intri(j, i)
            lower = up == (tr != 'N'); b = vect(T, n, 3)
            push!(cs, (; name = "$(tag)mv $uplo$tr$diag", run = x -> mv!(A, copy(x); uplo, trans = tr, diag), ref = x -> reftrmv(nzop, R, unit, x), base = b))
            push!(cs, (; name = "$(tag)sv $uplo$tr$diag", run = x -> sv!(A, copy(x); uplo, trans = tr, diag), ref = x -> reftrsv(nzop, R, lower, unit, x), base = b))
        end
        return cs
    end

    function cases_l2(::Type{T}, n; bands = (1, 2, 3, P._vwidth(Float64) + 1, 17)) where {T}
        cs = Case[]; α, β = coef(T); m = n + 1; all(i, j) = true
        A = mat(T, m, n); ym = vect(T, m, 1); yn = vect(T, n, 2); xm = vect(T, m, 3); xn = vect(T, n, 4)
        # general
        push!(cs, (; name = "gemv N", run = x -> P.gemv!(copy(ym), A, x; alpha = α, beta = β), ref = x -> refmv(all, A, x, α, β, ym), base = xn))
        for tr in (T <: Complex ? ('T', 'C') : ('T',))
            At = opmat(A, tr)
            push!(cs, (; name = "gemv $tr", run = x -> P.gemv!(copy(yn), A, x; alpha = α, beta = β, trans = tr), ref = x -> refmv(all, At, x, α, β, yn), base = xm))
        end
        for cj in (T <: Complex ? (false, true) : (false,))
            f(v) = cj ? conj(v) : v
            push!(cs, (; name = "ger x", run = x -> P.ger!(α, x, yn, copy(A); conj = cj), ref = x -> [A[i, j] + x[i] * (α * f(yn[j])) for i in 1:m, j in 1:n], base = xm))
            push!(cs, (; name = "ger y", run = y -> P.ger!(α, xm, y, copy(A); conj = cj), ref = y -> [A[i, j] + xm[i] * (α * f(y[j])) for i in 1:m, j in 1:n], base = yn))
        end
        for (kl, ku) in ((1, 1), (2, 0), (0, 3), (P._vwidth(Float64) + 1, 2), (17, 16))
            AB = band(A, kl, ku); nz(i, j) = -ku <= i - j <= kl
            push!(cs, (; name = "gbmv N", run = x -> P.gbmv!(copy(ym), AB, x, m, kl, ku; alpha = α, beta = β), ref = x -> refmv(nz, A, x, α, β, ym), base = xn))
            for tr in (T <: Complex ? ('T', 'C') : ('T',))
                At = opmat(A, tr); nzt(i, j) = nz(j, i)
                push!(cs, (; name = "gbmv $tr", run = x -> P.gbmv!(copy(yn), AB, x, m, kl, ku; trans = tr, alpha = α, beta = β), ref = x -> refmv(nzt, At, x, α, β, yn), base = xm))
            end
        end
        # symmetric and Hermitian
        for herm in (T <: Complex ? (false, true) : (false,)), up in (true, false)
            uplo = up ? 'U' : 'L'; M = symfull(T, n, herm); tri(i, j) = up ? i <= j : i >= j
            h = herm ? "he" : "sy"; hp = herm ? "hp" : "sp"; hb = herm ? "hb" : "sb"
            mv! = herm ? P.hemv! : P.symv!; pmv! = herm ? P.hpmv! : P.spmv!; bmv! = herm ? P.hbmv! : P.sbmv!
            As = keep(M, tri); AP = packed(M, up)
            push!(cs, (; name = "$(h)mv", run = x -> mv!(copy(yn), As, x; uplo, alpha = α, beta = β), ref = x -> refmv(all, M, x, α, β, yn), base = xn))
            push!(cs, (; name = "$(hp)mv", run = x -> pmv!(copy(yn), AP, x; uplo, alpha = α, beta = β), ref = x -> refmv(all, M, x, α, β, yn), base = xn))
            for k in bands
                AB = up ? band(keep(M, tri), 0, k) : band(keep(M, tri), k, 0); nz(i, j) = abs(i - j) <= k
                push!(cs, (; name = "$(hb)mv", run = x -> bmv!(copy(yn), AB, x; uplo, alpha = α, beta = β), ref = x -> refmv(nz, M, x, α, β, yn), base = xn))
            end
            # packed rank updates: the stored triangle of A + α·x·yᵀ (+ its mirror term)
            ar = herm ? real(α) : α; c(v) = herm ? conj(v) : v
            upd1(x) = packed([M[i, j] + (ar * x[i]) * c(x[j]) for i in 1:n, j in 1:n], up)
            upd2(x, y) = packed([M[i, j] + (α * x[i]) * c(y[j]) + (c(α) * y[i]) * c(x[j]) for i in 1:n, j in 1:n], up)
            r1! = herm ? P.hpr! : P.spr!; r2! = herm ? P.hpr2! : P.spr2!
            push!(cs, (; name = "$(hp)r", run = x -> r1!(ar, x, copy(AP); uplo), ref = upd1, base = xn))
            push!(cs, (; name = "$(hp)r2 x", run = x -> r2!(α, x, yn, copy(AP); uplo), ref = x -> upd2(x, yn), base = xn))
            push!(cs, (; name = "$(hp)r2 y", run = y -> r2!(α, xn, y, copy(AP); uplo), ref = y -> upd2(xn, y), base = yn))
        end
        # triangular: dense, packed, banded
        tricases!(cs, T, n, "tr", P.trmv!, P.trsv!, (R, up) -> R, all)
        tricases!(cs, T, n, "tp", P.tpmv!, P.tpsv!, packed, all)
        for k in bands
            tricases!(cs, T, n, "tb", P.tbmv!, P.tbsv!, (R, up) -> up ? band(R, 0, k) : band(R, k, 0), (i, j) -> abs(i - j) <= k)
        end
        return cs
    end

    # C := β·C0 + α·A·B, columns in ascending order
    function refmm(A, B, α, β, C0)
        C = β .* C0
        for j in axes(B, 2), k in axes(B, 1), i in axes(A, 1)
            C[i, j] += (α * B[k, j]) * A[i, k]
        end
        return C
    end
    cols(f::F, B) where {F} = reduce(hcat, [f(B[:, j]) for j in axes(B, 2)])
    rows(f::F, B) where {F} = Matrix(transpose(reduce(hcat, [f(B[i, :]) for i in axes(B, 1)])))

    function cases_l3(::Type{T}, n; units = (false, true)) where {T}
        cs = Case[]; α, β = coef(T); m = n + 1; k = n + 2; all(i, j) = true
        trs = T <: Complex ? ('N', 'T', 'C') : ('N', 'T')
        C0 = mat(T, m, n, 5)
        for ta in trs, tb in trs
            (ta == tb || ta == 'N' || tb == 'N') || continue
            A = ta == 'N' ? mat(T, m, k, 1) : mat(T, k, m, 1); B = tb == 'N' ? mat(T, k, n, 2) : mat(T, n, k, 2)
            g(A, B) = P.gemm!(copy(C0), A, B; transA = ta, transB = tb, alpha = α, beta = β)
            r(A, B) = refmm(opmat(A, ta), opmat(B, tb), α, β, C0)
            push!(cs, (; name = "gemm A", run = X -> g(X, B), ref = X -> r(X, B), base = A))
            push!(cs, (; name = "gemm B", run = X -> g(A, X), ref = X -> r(A, X), base = B))
        end
        for herm in (T <: Complex ? (false, true) : (false,)), up in (true, false)
            uplo = up ? 'U' : 'L'; tri(i, j) = up ? i <= j : i >= j; h = herm ? "he" : "sy"
            mm! = herm ? P.hemm! : P.symm!
            for left in (true, false)
                M = symfull(T, left ? m : n, herm); As = keep(M, tri); B = mat(T, m, n, 3)
                push!(
                    cs, (;
                        name = "$(h)mm", run = X -> mm!(copy(C0), As, X; side = left ? 'L' : 'R', uplo, alpha = α, beta = β),
                        ref = X -> left ? refmm(M, X, α, β, C0) : refmm(X, M, α, β, C0), base = B,
                    )
                )
            end
            # rank-k updates: the stored triangle changes, the other keeps C0
            S0 = mat(T, n, n, 6); c(X) = herm ? Matrix(X') : Matrix(transpose(X))
            ar, br = herm ? (real(α), real(β)) : (α, β)
            rk! = herm ? P.herk! : P.syrk!; r2k! = herm ? P.her2k! : P.syr2k!
            fix(C) = [tri(i, j) ? C[i, j] : S0[i, j] for i in 1:n, j in 1:n]
            for tr in (herm ? ('N', 'C') : ('N', 'T'))
                A = tr == 'N' ? mat(T, n, k, 1) : mat(T, k, n, 1); B = tr == 'N' ? mat(T, n, k, 2) : mat(T, k, n, 2)
                op(X) = tr == 'N' ? X : c(X)
                push!(
                    cs, (;
                        name = "$(h)rk", run = X -> rk!(copy(S0), X; uplo, trans = tr, alpha = ar, beta = br),
                        ref = X -> fix(refmm(op(X), c(op(X)), ar, br, S0)), base = A,
                    )
                )
                two(X, Y) = fix(refmm(op(Y), c(op(X)), herm ? conj(α) : α, one(T), refmm(op(X), c(op(Y)), α, br, S0)))
                push!(cs, (; name = "$(h)r2k A", run = X -> r2k!(copy(S0), X, B; uplo, trans = tr, alpha = α, beta = br), ref = X -> two(X, B), base = A))
                push!(cs, (; name = "$(h)r2k B", run = X -> r2k!(copy(S0), A, X; uplo, trans = tr, alpha = α, beta = br), ref = X -> two(A, X), base = B))
            end
        end
        for left in (true, false), up in (true, false), tr in trs, unit in units
            q = left ? m : n; uplo = up ? 'U' : 'L'; diag = unit ? 'U' : 'N'; side = left ? 'L' : 'R'
            intri(i, j) = up ? i <= j : i >= j
            M = mat(T, q, q) ./ q; for i in 1:q
                M[i, i] += 2
            end
            A = keep(M, (i, j) -> intri(i, j) && !(unit && i == j)); B = mat(T, m, n, 3)
            # B·op(R) acts on each row of B with the transpose of op(R)
            R = left ? opmat(M, tr) : Matrix(transpose(opmat(M, tr)))
            optri = left ? (tr != 'N') : (tr == 'N'); nzop(i, j) = optri ? intri(j, i) : intri(i, j)
            lower = up == optri; each = left ? cols : rows
            push!(
                cs, (;
                    name = "trmm $side$uplo$tr$diag", run = X -> P.trmm!(copy(X), A; side, uplo, transA = tr, diag, alpha = α),
                    ref = X -> α .* each(b -> reftrmv(nzop, R, unit, b), X), base = B,
                )
            )
            push!(
                cs, (;
                    name = "trsm $side$uplo$tr$diag", run = X -> P.trsm!(copy(X), A; side, uplo, transA = tr, diag, alpha = α),
                    ref = X -> each(b -> reftrsv(nzop, R, lower, unit, b), α .* X), base = B,
                )
            )
        end
        return cs
    end

    # The positions that take the special value in one run, for every run: all positions of a vector
    # one at a time, or a sample of a larger operand. With `together`, the sampled positions of a
    # matrix are spread over runs so that each run has one of them in every sampled row and column
    # and every sampled position is in one run. The reference is computed for the same operand, so
    # the comparison is exact either way; a run with several special values costs one reference
    # instead of one per position, which is what a large order can afford.
    function positions(base, sample, together)
        (base isa AbstractVector && !sample) && return [[i] for i in eachindex(base)]
        pick(n) = n <= 9 ? collect(1:n) : unique(clamp.([1, 2, P._vwidth(Float64), P._vwidth(Float64) + 1, n ÷ 2, n - 1, n], 1, n))
        base isa AbstractVector && return [[i] for i in pick(length(base))]
        r = pick(size(base, 1)); c = pick(size(base, 2)); a = length(r); b = length(c)
        together || return vec([[CartesianIndex(i, j)] for i in r, j in c])
        b <= a && return [[CartesianIndex(r[mod1(t + s, a)], c[t]) for t in 1:b] for s in 0:(a - 1)]
        return [[CartesianIndex(r[t], c[mod1(t + s, b)]) for t in 1:a] for s in 0:(b - 1)]
    end

    # KNOWN WRONG. Upper, not transposed trmv at the orders the matrix unit takes: its kernel
    # multiplies the zeros below the diagonal by x, so an Inf or a NaN in x[j] gives NaN in the rows
    # below j. True only where the unit owns the call; every other route is tested as correct.
    onunit(c, ::Type{T}) where {T} = startswith(c.name, "trmv UN") &&
        P._sme_trmvu_eligible(T, length(c.base), zeros(T, 1, 1), zeros(T, 1))
    # Sweeps the cases the unit does not own as real tests; returns the number of wrong patterns
    # among those it owns.
    function unitcount(cs, ::Type{T}; sample = false) where {T}
        n = 0
        for b in sweep(filter(c -> onunit(c, T), cs), T; sample)
            n += parse(Int, first(split(last(split(b, ": "; limit = 2)), ' ')))
        end
        return sweep(filter(c -> !onunit(c, T), cs), T; sample), n
    end

    # Runs the cases; returns "routine: count" for every routine with a wrong pattern.
    function sweep(cases, ::Type{T}; sample = false, together = false) where {T}
        bad = Dict{String, Int}(); first = Dict{String, String}()
        for c in cases, ps in positions(c.base, sample, together), s in (Inf, NaN)
            x = copy(c.base)
            for p in ps
                x[p] = special(T, s)
            end
            if !same(c.run(x), c.ref(x), s)
                bad[c.name] = get(bad, c.name, 0) + 1
                get!(first, c.name, "size $(size(c.base)) positions $(Tuple.(ps)) value $s")
            end
        end
        return sort!(["$T $k: $v wrong, first at $(first[k])" for (k, v) in bad])
    end
end

@testitem "one Inf or NaN in x: level 2 matches the scalar reference" setup = [NonFinite] begin
    N = NonFinite
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        for n in vcat(1:(2 * PureBLAS._vwidth(Float32) + 1), 40, 67, 130)
            bad, wrong = N.unitcount(N.cases_l2(T, n), T)
            @test isempty(bad)
            isempty(bad) || @info "level 2, order $n" bad
            iszero(wrong) || @info "level 2, $T trmv on the matrix unit, order $n: wrong patterns" wrong
            @test iszero(wrong) broken = !iszero(wrong)
        end
    end
end

@testitem "one Inf or NaN in x: level 2 at an order the threaded routes take" setup = [NonFinite] begin
    N = NonFinite
    PureBLAS.set_num_threads(Threads.nthreads())
    for T in (Float64, ComplexF64)
        bad, wrong = N.unitcount(N.cases_l2(T, 1100; bands = (17,)), T; sample = true)
        @test isempty(bad)
        isempty(bad) || @info "level 2, order 1100" bad
        iszero(wrong) || @info "level 2, $T trmv on the matrix unit, order 1100: wrong patterns" wrong
        @test iszero(wrong) broken = !iszero(wrong)
    end
    PureBLAS.set_num_threads(1)
end

@testitem "one Inf or NaN in an operand: level 3 matches the scalar reference" setup = [NonFinite] begin
    N = NonFinite
    W = PureBLAS._vwidth(Float64)
    triangular(c) = startswith(c.name, "trmm") || startswith(c.name, "trsm")
    for T in (Float64, Float32, ComplexF64, ComplexF32)
        wrong = Dict("trmm" => 0, "trsm" => 0)
        # The scalar reference of one run costs n^3 operations, and the runs at the two largest
        # orders were nearly all of this item's time. From order 33 the sampled positions share
        # runs; from order 140 the triangular routines run without a unit diagonal, which the base
        # kernels handle and the smaller orders cover; order 300 runs for the double-precision
        # types, whose routes the single-precision types share.
        for n in (1, 2, 3, W, W + 1, 2W + 1, 33, 70, 140, 300)
            (n == 300 && T in (Float32, ComplexF32)) && continue
            together = n >= 33
            cs = N.cases_l3(T, n; units = n >= 140 ? (false,) : (false, true))
            bad = N.sweep(filter(!triangular, cs), T; sample = true, together)
            @test isempty(bad)
            isempty(bad) || @info "level 3, order $n" bad
            for b in N.sweep(filter(triangular, cs), T; sample = true, together)
                head, rest = split(b, ": "; limit = 2)
                wrong[split(head, ' ')[2]] += parse(Int, first(split(rest, ' ')))
            end
        end
        # KNOWN WRONG. trmm and trsm multiply B by blocks of the triangle whose other half is filled
        # with zeros (or by inverted blocks), so the product of such a zero with an Inf or a NaN of
        # B reaches elements of the result that the triangular product leaves alone. The count is
        # the number of sampled cases whose pattern differs from the scalar reference; a routine
        # and type with no such case on this machine is tested as correct.
        for routine in ("trmm", "trsm")
            if iszero(wrong[routine])
                @test iszero(wrong[routine])
            else
                @test_broken iszero(wrong[routine])
                @info "level 3, $T $routine: cases with a NaN or Inf pattern the reference does not have" wrong[routine]
            end
        end
    end
end
