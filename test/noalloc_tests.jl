# The promise on every `!` function: at steady state, that is from the second call at a size not larger
# than one already seen in the same task and thread setting, it allocates 0 bytes. The table, what it
# covers and what it does not are in noalloc_table.jl, which also runs as a script. Each part is an item
# of its own, so that the parts can run in different processes.
#
# `StrictMode.allocated_bytes` does the measuring rather than its gating macro
# `@test_allocated_zero`, which stops at the first call that allocates: here one failure must not hide
# the others.
@testmodule Noalloc begin
    include(joinpath(@__DIR__, "noalloc_table.jl"))
    const N = NoallocTable
end

# The table is compared with the module's own method tables, so a new function or method without a case
# fails here; a C entry without a case fails in the item of its element type.
@testitem "No allocation: every public ! method has a case" setup = [Noalloc] begin
    Noalloc.N.test_coverage()
    # Every part of the table is an item of this file.
    text = read(joinpath(@__DIR__, "noalloc_tests.jl"), String)
    @test all(p -> occursin("test_part(\"$p\")", text), Noalloc.N.PARTS)
end

# A call that allocates is reported as such, by the measuring tool and by the table's wrapper around it.
@testitem "No allocation: control" setup = [Noalloc] begin
    N = Noalloc.N
    @test N.control() >= 8000
    empty!(N.ROWS)
    N.measure!("control", (v, n) -> zeros(n), (zeros(3), 1000), (;))
    @test only(N.ROWS).bytes >= 8000
end

@testitem "No allocation: Float64 blas" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 blas")
end

@testitem "No allocation: Float64 solve" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 solve")
end

@testitem "No allocation: Float64 qr" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 qr")
end

@testitem "No allocation: Float64 svd" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 svd")
end

@testitem "No allocation: Float64 eigen" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 eigen")
end

@testitem "No allocation: Float64 pencil" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 pencil")
end

@testitem "No allocation: ComplexF64 blas" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 blas")
end

@testitem "No allocation: ComplexF64 solve" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 solve")
end

@testitem "No allocation: ComplexF64 qr" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 qr")
end

@testitem "No allocation: ComplexF64 svd" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 svd")
end

@testitem "No allocation: ComplexF64 eigen" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 eigen")
end

@testitem "No allocation: ComplexF64 pencil" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 pencil")
end

@testitem "No allocation: Float32 blas" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 blas")
end

@testitem "No allocation: Float32 solve" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 solve")
end

@testitem "No allocation: Float32 qr" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 qr")
end

@testitem "No allocation: Float32 svd" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 svd")
end

@testitem "No allocation: Float32 eigen" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 eigen")
end

@testitem "No allocation: Float32 pencil" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 pencil")
end

@testitem "No allocation: ComplexF32 blas" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 blas")
end

@testitem "No allocation: ComplexF32 solve" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 solve")
end

@testitem "No allocation: ComplexF32 qr" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 qr")
end

@testitem "No allocation: ComplexF32 svd" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 svd")
end

@testitem "No allocation: ComplexF32 eigen" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 eigen")
end

@testitem "No allocation: ComplexF32 pencil" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 pencil")
end

@testitem "No allocation: Dual blas" setup = [Noalloc] begin
    Noalloc.N.test_part("Dual blas")
end

@testitem "No allocation: Dual solve" setup = [Noalloc] begin
    Noalloc.N.test_part("Dual solve")
end

@testitem "No allocation: Dual qr" setup = [Noalloc] begin
    Noalloc.N.test_part("Dual qr")
end

@testitem "No allocation: Dual svd" setup = [Noalloc] begin
    Noalloc.N.test_part("Dual svd")
end

@testitem "No allocation: Dual eigen" setup = [Noalloc] begin
    Noalloc.N.test_part("Dual eigen")
end

@testitem "No allocation: Dual pencil" setup = [Noalloc] begin
    Noalloc.N.test_part("Dual pencil")
end

@testitem "No allocation: views blas" setup = [Noalloc] begin
    Noalloc.N.test_part("views blas")
end

@testitem "No allocation: views solve" setup = [Noalloc] begin
    Noalloc.N.test_part("views solve")
end

@testitem "No allocation: views qr" setup = [Noalloc] begin
    Noalloc.N.test_part("views qr")
end

@testitem "No allocation: views svd" setup = [Noalloc] begin
    Noalloc.N.test_part("views svd")
end

@testitem "No allocation: views eigen" setup = [Noalloc] begin
    Noalloc.N.test_part("views eigen")
end

@testitem "No allocation: views pencil" setup = [Noalloc] begin
    Noalloc.N.test_part("views pencil")
end

@testitem "No allocation: Float64 forms" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 forms")
end

@testitem "No allocation: ComplexF64 forms" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 forms")
end

@testitem "No allocation: Float32 forms" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 forms")
end

@testitem "No allocation: ComplexF32 forms" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 forms")
end

@testitem "No allocation: Dual forms" setup = [Noalloc] begin
    Noalloc.N.test_part("Dual forms")
end

@testitem "No allocation: Float64 C" setup = [Noalloc] begin
    Noalloc.N.test_part("Float64 C")
end

@testitem "No allocation: ComplexF64 C" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF64 C")
end

@testitem "No allocation: Float32 C" setup = [Noalloc] begin
    Noalloc.N.test_part("Float32 C")
end

@testitem "No allocation: ComplexF32 C" setup = [Noalloc] begin
    Noalloc.N.test_part("ComplexF32 C")
end
