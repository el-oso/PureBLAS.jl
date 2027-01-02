# juliac entry point for the trimmed shared library: loading PureBLAS defines the `Base.@ccallable`
# BLAS symbols (cabi.jl, cabi_cdot.jl, cabi_l2.jl, cabi_l3.jl), and the loop declares the LAPACK ones,
# which are plain functions in the package. `--compile-ccallable` exports both.
using PureBLAS
for (name, types) in PureBLAS._CABI_LAPACK
    Base._ccallable(nothing, Cvoid, Tuple{typeof(getglobal(PureBLAS, name)), types...})
end
