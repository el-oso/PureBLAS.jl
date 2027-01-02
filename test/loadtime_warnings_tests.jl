# The StrictMode checks in src/verify.jl (`@verify_strict`, `@strict_policy`) run at every precompile with
# the preference `strict_checks = true`, which test/Project.toml sets.
# A gating failure there stops the build; a heuristic one only logs a warning. src/verify.jl records each such
# warning in `PureBLAS._LOADTIME_WARNINGS`, saved with the package image, so this item reads the warnings
# of the build under test without compiling anything. None is expected, on any machine: a finding of the
# scan is either a fault or a reason to be stated in src/verify.jl, where the exemptions and barriers are.

@testitem "Load-time StrictMode block logs no warnings" tags = [:checks] begin
    using PureBLAS, StrictMode
    # With checks disabled the checks expand to bare calls and log nothing, so a pass would be vacuous.
    @test StrictMode.checks_enabled()
    @test PureBLAS._STRICT_CHECKS
    foreach(println, PureBLAS._LOADTIME_WARNINGS)
    @test isempty(PureBLAS._LOADTIME_WARNINGS)
end
