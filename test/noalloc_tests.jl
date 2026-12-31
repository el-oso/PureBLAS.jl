# The promise on every `!` function: at steady state, that is from the second call at a size not larger
# than one already seen in the same task and thread setting, it allocates 0 bytes. The table, what it
# covers and what it does not are in noalloc_table.jl, which also runs as a script.
#
# `StrictMode.allocated_bytes` does the measuring rather than its gating macro
# `@test_allocated_zero`, which stops at the first call that allocates: here one failure must not hide
# the others.
@testitem "Every public ! function and every C entry allocates 0 bytes from the second call" begin
    include(joinpath(@__DIR__, "noalloc_table.jl"))
    const N = NoallocTable
    N.run!()

    bad = map(N.describe, N.violations())
    isempty(bad) || @error "calls that allocate or throw:\n" * join(bad, "\n")
    @test isempty(bad)

    # The table is compared with the module's own method tables and with the C registry, so a new
    # function, method or entry without a case fails here.
    um = N.unmeasured(); isempty(um) || @error "methods without a case:\n" * join(um, "\n")
    @test isempty(um)
    uc = N.unmeasured_c(); isempty(uc) || @error "C entries without a case: $(join(uc, " "))"
    @test isempty(uc)

    # The pool ran in the threaded part, for native calls of every BLAS type and for C calls, and never
    # with one thread: without this the threaded rows could be serial calls.
    pooled(T) = any(r -> r.pool && !startswith(r.what, "1 thread(s)") && occursin(" $T ", r.what), N.ROWS)
    foreach(T -> (@test pooled(T)), (Float64, Float32, ComplexF64, ComplexF32, "C"))
    @test !any(r -> r.pool && startswith(r.what, "1 thread(s)"), N.ROWS)

    # Controls: a call that allocates is reported as such, by the measuring tool and by the table's own
    # wrapper around it.
    @test N.control() >= 8000
    empty!(N.ROWS)
    N.measure!("control", (v, n) -> zeros(n), (zeros(3), 1000), (;))
    @test only(N.ROWS).bytes >= 8000
end
