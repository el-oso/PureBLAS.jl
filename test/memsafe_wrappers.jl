# Positional wrappers for test/memsafe_verify.jl. The native API takes `trans`/`conj` as keywords,
# but `memsafe_report` forwards only positional arguments, so each keyword variant is a named
# function. They live in their own self-contained file because the probe's subprocess `include`s the
# file that defines the probed function and looks the function up by name.
using PureBLAS
import PureBLAS as P

gbmvN!(y, AB, x, m, kl, ku) = P.gbmv!(y, AB, x, m, kl, ku; trans = 'N')
gbmvT!(y, AB, x, m, kl, ku) = P.gbmv!(y, AB, x, m, kl, ku; trans = 'T')
gemvN!(y, A, x) = P.gemv!(y, A, x; trans = 'N')
gemvT!(y, A, x) = P.gemv!(y, A, x; trans = 'T')
geru!(x, y, A) = P.ger!(one(eltype(A)), x, y, A; conj = false)
gerc!(x, y, A) = P.ger!(one(eltype(A)), x, y, A; conj = true)

# Operands of two element types.
gemm3!(C, A, B) = P.gemm!(C, A, B)
axpy3!(y, a, x) = P.axpy!(y, a, x)

# The exceptions an entry may raise for an argument it does not accept. A memory fault is none of them.
const _Refusal = Union{DimensionMismatch, ArgumentError, BoundsError}

# `f(args...)` must refuse its arguments. A call that returns has accepted an argument that is too
# short or holds an index outside its matrix, and is reported as an error of its own.
function refuses(f, args...)
    try
        f(args...)
    catch e
        e isa _Refusal || rethrow()
        return nothing
    end
    error("accepted an argument it must refuse")
end
# `f(args...)` may refuse its arguments or run; either way it must stay inside them.
function tolerates(f, args...)
    try
        f(args...)
    catch e
        e isa _Refusal || rethrow()
    end
    return nothing
end

getrsN!(A, ipiv, B) = P.getrs!(A, ipiv, B; trans = 'N')
getrsT!(A, ipiv, B) = P.getrs!(A, ipiv, B; trans = 'T')
sytrsL!(A, ipiv, B) = P.sytrs!(A, ipiv, B; uplo = 'L')
gttrsN!(dl, d, du, du2, ipiv, B) = P.gttrs!('N', dl, d, du, du2, ipiv, B)
gbtrsN!(AB, ipiv, B, kl, ku) = P.gbtrs!('N', kl, ku, size(AB, 2), AB, ipiv, B)
getri2!(A, ipiv) = P.getri!(A, ipiv)
getrf2!(A, ipiv) = P.getrf!(A, ipiv)
sytrf2!(A, ipiv) = P.sytrf!(A, ipiv; uplo = 'L')

# Positive controls for the harness: a load and a store one element past the end of `x`.
ctl_read_past(x) = GC.@preserve x unsafe_load(pointer(x), length(x) + 1)
ctl_write_past!(x) = (GC.@preserve x unsafe_store!(pointer(x), zero(eltype(x)), length(x) + 1); nothing)
