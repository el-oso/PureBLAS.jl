# The StrictMode checks in src/verify.jl (`@verify_strict`, `@strict_policy`) run at every precompile.
# A gating failure there stops the build; a heuristic one only logs a warning. src/verify.jl records each such
# warning in `PureBLAS._LOADTIME_WARNINGS`, saved with the package image, so this item reads the warnings
# of the build under test without compiling anything, and fails on any one not listed in
# test/loadtime_warnings_baseline.txt.

@testitem "Load-time StrictMode block logs no new warnings" tags = [:checks] begin
    using PureBLAS, StrictMode
    # With checks disabled the checks expand to bare calls and logs nothing, so a pass would be vacuous.
    @test StrictMode.checks_enabled()
    file = joinpath(@__DIR__, "loadtime_warnings_baseline.txt")
    baseline = Set(l for l in eachline(file) if !isempty(strip(l)) && !startswith(l, '#'))
    # One key per finding, `<guarantee>\t<code>\t<target>`. A `StrictViolation` names guarantee and
    # target in its first two lines; a `StrictMode: N finding(s)` report has one
    # `[✗ <guarantee> <code>] <target> — …` line per finding. The code is part of the key, so a target
    # whose finding changes kind (a scheduler wait, SM0017, becoming an allocation, SM0002) is new.
    # The source locations those messages carry are not part of the key.
    function keys_of(msg)
        m = match(r"^StrictViolation \(@(\w+)\)[^\n]*\n\s*target:\s*([^\n]*)", msg)
        if !isnothing(m)
            c = match(r"SM\d{4}", msg)
            return [m[1] * "\t" * (isnothing(c) ? "-" : c.match) * "\t" * strip(m[2])]
        end
        ks = [f[1] * "\t" * f[2] * "\t" * f[3] for f in eachmatch(r"\[✗ (\w+) (SM\d+)\] ([^\n]*?) — ", msg)]
        return isempty(ks) ? [msg] : ks
    end
    new_in(msgs) = filter(!in(baseline), unique(mapreduce(keys_of, vcat, msgs; init = String[])))

    # Controls. A planted warning is reported, and so is a baseline line whose code changed.
    @test new_in(["StrictMode: 1 finding(s), 1 failing.\n  [✗ noalloc SM0002] planted! (Vector{Float64}) — allocates\n"]) ==
        ["noalloc\tSM0002\tplanted! (Vector{Float64})"]
    if !isempty(baseline)
        g, c, t = split(first(baseline), '\t'; limit = 3)
        other = c == "SM0002" ? "SM0017" : "SM0002"
        @test length(new_in(["StrictMode: 1 finding(s), 1 failing.\n  [✗ $g $other] $t — changed kind\n"])) == 1
    end
    # The recorder ran: the block that fills `_LOADTIME_WARNINGS` was compiled in with checks enabled.
    @test isdefined(PureBLAS, :_LOADTIME_WARNINGS)

    new = new_in(PureBLAS._LOADTIME_WARNINGS)
    isempty(new) || println("load-time StrictMode warnings not in the baseline:\n  ", join(new, "\n  "))
    @test isempty(new)
    # A baseline line that no longer occurs must be removed, so the list states what the build logs.
    found = Set(mapreduce(keys_of, vcat, PureBLAS._LOADTIME_WARNINGS; init = String[]))
    gone = sort!(collect(setdiff(baseline, found)))
    isempty(gone) || println("baseline lines the build no longer logs:\n  ", join(gone, "\n  "))
    @test isempty(gone)
end
