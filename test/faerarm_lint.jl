# faer is a COMPARISON arm of bench/plots.jl, never a gate reference (docs/src/performance_faer.md).
# The gate is PureBLAS against max(OpenBLAS, AOCL) (Accelerate on Apple silicon), and a faer time must
# not be able to change a verdict, a gate table or a coverage table. Two things keep it out, and this
# lint checks both:
#
#   1. Every gate tool picks its reference arms from an allow-list (`REF_ARMS` in bench/gatecrit.jl,
#      `_is_vendor_ref` / `_REF_ALL` in bench/plots.jl, `_is_ref_arm` in bench/freqgate.jl). `faer` is
#      on none of them, so a cell that carried a faer arm would be judged exactly as without it.
#   2. A faer run writes `bench/faer_data_*.txt`, not the gate cache `bench/plots_data_*.txt`, and no
#      gate tool reads that file.
#
# Standalone: `julia test/faerarm_lint.jl`. Loads no package.
const _FA_ROOT = normpath(joinpath(@__DIR__, ".."))
const _FA_BENCH = joinpath(_FA_ROOT, "bench")
include(joinpath(_FA_BENCH, "gatecrit.jl"))   # REF_ARMS / arm_pair / gate_pass

# The source line that starts with `head`, plus the line after it (two of the definitions wrap).
function _fa_def(file, head)
    lines = readlines(joinpath(_FA_BENCH, file))
    i = findfirst(l -> startswith(l, head), lines)
    isnothing(i) && return nothing
    return join(lines[i:min(i + 1, end)], "\n")
end

"Allow-lists and predicates that select gate references must not name faer."
function faer_allowlist_hits()
    bad = String[]
    any(a -> occursin("faer", a), (REF_ARMS..., REF_ARMS_MT...)) &&
        push!(bad, "bench/gatecrit.jl: REF_ARMS or REF_ARMS_MT names faer")
    (is_ref_arm("faer", false) || is_ref_arm("faer", true)) &&
        push!(bad, "bench/gatecrit.jl: is_ref_arm accepts faer")
    for (file, head) in (
            ("plots.jl", "_is_vendor_ref(a::AbstractString) ="), ("plots.jl", "const _REF_ALL ="),
            ("plots.jl", "const _REF_MT ="), ("plots.jl", "const _REF_MT_ALL ="),
            ("freqgate.jl", "_is_ref_arm(name) ="),
        )
        def = _fa_def(file, head)
        if isnothing(def)
            push!(bad, "bench/$file: `$head` not found; this lint must be pointed at its new form")
        elseif occursin("faer", def)
            push!(bad, "bench/$file: `$head` names faer")
        end
    end
    return bad
end

"A cell judged through gatecrit.jl gets the same references and verdict with a faer arm as without."
function faer_verdict_hits()
    bad = String[]
    verdict(c) = ((p, refs) = arm_pair(c); (refs, gate_pass(minimum(c[r][1] / c[p][1] for r in refs))))
    # Reference time / PureBLAS time: a clear pass, a clear miss, and a miss by one rounding step.
    for (ob, ao) in ((1.2, 1.1), (0.9, 1.3), (1.0, 0.99))
        cell = Dict("pb" => [1.0], "openblas" => [ob], "aocl" => [ao])
        # A faer arm 1000 times faster than PureBLAS: it would fail every cell if it were a reference.
        verdict(cell) == verdict(merge(cell, Dict("faer" => [0.001]))) ||
            push!(bad, "gatecrit.jl: a faer arm changed the verdict of a cell with openblas=$ob aocl=$ao")
    end
    return bad
end

"The faer cache is a separate file, no gate cache holds a faer arm, and no gate tool reads the faer cache."
function faer_cache_hits()
    bad = String[]
    occursin("_FAER_RUN ? \"faer_data_\"", read(joinpath(_FA_BENCH, "plots.jl"), String)) ||
        push!(bad, "bench/plots.jl: CACHE no longer sends a faer run to faer_data_*")
    for f in readdir(_FA_BENCH)
        if (startswith(f, "plots_data_") || startswith(f, "mt_data_")) && endswith(f, ".txt")
            any(l -> occursin("\tfaer|", l), eachline(joinpath(_FA_BENCH, f))) &&
                push!(bad, "bench/$f: a gate cache holds a faer arm")
        elseif (endswith(f, ".jl") || endswith(f, ".sh") || endswith(f, ".awk")) &&
                f ∉ ("plots.jl", "faer_arm.jl", "gen_faer.jl", "publish_faer.sh")
            occursin("faer_data", read(joinpath(_FA_BENCH, f), String)) &&
                push!(bad, "bench/$f: reads the faer cache; only gen_faer.jl and publish_faer.sh may")
        end
    end
    return bad
end

# One v3 cache record: `rounds` rounds of 48 equal quantiles, so the time ratio of two arms is exact.
_fa_arm(name, t; rounds = 2) = string(name, "|2026-01-01T00:00|?|||||core||", join(fill(t, 48 * rounds), ","))
function _fa_cache(dir, with_faer::Bool)
    path = joinpath(dir, "plots_data_lint_x.txt")
    open(path, "w") do io
        println(io, "#pbbench\tversion=3\tslug=lint")
        # (PureBLAS, OpenBLAS, AOCL) seconds: the first cell passes, the second misses against OpenBLAS.
        for (n, (pb, ob, ao)) in ((64, (1.0, 1.2, 1.1)), (128, (1.0, 0.9, 1.3)))
            arms = [_fa_arm("aocl", ao), _fa_arm("openblas", ob), _fa_arm("pb", pb)]
            with_faer && insert!(arms, 2, _fa_arm("faer", 0.001))
            println(io, "LP\tpotrf\t", n, "\t", join(arms, "\t"))
        end
    end
    return path
end

"bench/gate_gaps.jl prints the same report for a cache with a faer arm in every cell as without it."
function faer_gategaps_hits()
    gaps(path) = read(`$(Base.julia_cmd()) --startup-file=no $(joinpath(_FA_BENCH, "gate_gaps.jl")) $path`, String)
    return mktempdir() do a
        mktempdir() do b
            without = gaps(_fa_cache(a, false))
            with = gaps(_fa_cache(b, true))
            bad = String[]
            # Positive control: the report must have judged both cells and found the planted miss.
            occursin("cells=2  below gate (round2sig < 1.00)=1", without) ||
                push!(bad, "gate_gaps.jl did not report the two synthetic cells with one miss:\n$without")
            with == without || push!(
                bad, "gate_gaps.jl reports differ once a faer arm is present:\n" *
                    "── without ──\n$without\n── with ──\n$with"
            )
            bad
        end
    end
end

faerarm_lint() = vcat(faer_allowlist_hits(), faer_verdict_hits(), faer_cache_hits(), faer_gategaps_hits())

if abspath(PROGRAM_FILE) == @__FILE__
    bad = faerarm_lint()
    if isempty(bad)
        println("faer-arm lint: PASS (faer is on no reference list, changes no verdict, and has its own cache)")
    else
        println("faer-arm lint: FAIL")
        foreach(b -> println("  ", b), bad)
        exit(1)
    end
end
