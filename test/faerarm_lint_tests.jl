# faer is a comparison arm of the benchmark harness and must never act as a gate reference. The checks
# are in faerarm_lint.jl (run standalone: `julia test/faerarm_lint.jl`); its header states what they cover.
@testitem "faer-arm lint: faer never enters a gate verdict" begin
    include(joinpath(@__DIR__, "faerarm_lint.jl"))
    bad = faerarm_lint()
    isempty(bad) || @error "The faer comparison arm can reach a gate verdict or a gate cache." bad
    @test isempty(bad)
end
