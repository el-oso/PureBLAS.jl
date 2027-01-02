# The speed gate as numbers: loss index, worst 1 %, floor. The rules live in gatecrit.jl (`cell_loss`).
#
#   julia --startup-file=no bench/gate_index.jl <cache> [ref=<cache>] [base=<cache>] [top=15]
#
# `ref=` takes the reference arms (OpenBLAS, AOCL, Accelerate) from another cache of the same machine, so
# that a run of the `pb` arm alone can be judged against stored references. `base=` is the cache of the
# version to compare with; cells more than 3 % slower than there are listed as candidates for a direct
# measurement of both versions in turns, which is what decides the no-step-backwards rule.
# The ratio of a cell is best reference median / PureBLAS median and is not rounded; plots.jl pairs the
# rounds of one run, so its tables can differ in the third digit. With `ref=` the arms come from two runs,
# whose machine state can differ by a few percent per cell: read single cells with that in mind.
using Statistics, Printf
include(joinpath(@__DIR__, "gatecrit.jl"))

const Cell = Tuple{String, String, Int}
function medians(path)
    d = Dict{Cell, Dict{String, Float64}}()
    for ln in eachline(path)
        startswith(ln, '#') && continue
        f = split(ln, '\t'); length(f) >= 4 || continue
        arms = get!(d, (f[1], f[2], parse(Int, f[3])), Dict{String, Float64}())
        for a in f[4:end]
            p = split(a, '|')
            arms[p[1]] = median(parse.(Float64, split(p[end], ',')))
        end
    end
    isempty(d) && error("no cell in $path")
    return d
end
opt(k) = (i = findfirst(startswith(k * "="), ARGS); isnothing(i) ? nothing : ARGS[i][(length(k) + 2):end])

function main()
    path = ARGS[findfirst(!contains("="), ARGS)]; mt = is_mt_cache(path)
    pb = medians(path); refs = something(opt("ref"), path) |> medians
    ratio = Dict{Cell, Float64}(); skipped = Cell[]
    for (c, arms) in pb
        haskey(arms, pb_arm(mt)) || (push!(skipped, c); continue)
        haskey(refs, c) || (push!(skipped, c); continue)
        best = minimum((t for (a, t) in refs[c] if is_ref_arm(a, mt)); init = Inf)
        isfinite(best) ? (ratio[c] = best / arms[pb_arm(mt)]) : push!(skipped, c)
    end
    s = gate_index(ratio)
    @printf("%d cells, %d functions\n", length(ratio), length(s.functions))
    isempty(skipped) || println("NOT JUDGED (", length(skipped), " cells without the PureBLAS or a reference arm): ", join(unique((g, f) for (g, f, _) in sort!(skipped)), " "))
    @printf("1. loss index   %6.3f %%   (goal < %.1f %%)\n", 100s.index, 100LOSS_INDEX_GOAL)
    @printf("2. worst 1 %%    %6.2f %%   (goal < %.0f %%)\n", 100s.worst, 100LOSS_WORST_GOAL)
    @printf("3. below %.2f   %6d     (goal 0)\n", GATE_FLOOR, count(<(GATE_FLOOR), values(ratio)))
    @printf("   for information: speed index %.3f, cells below %.3f: %d\n", s.speed, GATE_MIN, count(!gate_pass, values(ratio)))
    println("\nlargest losses by function: group, function, loss, worst cell")
    for (k, l, n, r) in first(s.functions, parse(Int, something(opt("top"), "15")))
        l > 0 && @printf("  %-4s %-10s %6.2f %%   n=%d at %.3f\n", k..., 100l, n, r)
    end
    b = opt("base"); isnothing(b) && return
    old = medians(b); println("\nmore than 3 % slower than the base (measure both in turns):")
    for (c, arms) in sort!(collect(pb); by = first)
        haskey(old, c) && haskey(old[c], pb_arm(mt)) && haskey(arms, pb_arm(mt)) || continue
        r = old[c][pb_arm(mt)] / arms[pb_arm(mt)]
        r < 1 - GATE_STEP_BACK && @printf("  %-4s %-10s n=%-7d %.3f\n", c..., r)
    end
    return
end
main()
