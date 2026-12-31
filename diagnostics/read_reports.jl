# Summary of the performance reports that users send, per CPU model.
#
#   julia diagnostics/read_reports.jl <folder>
#
# Prints, for each CPU model: the cache sizes PureBLAS detected and the values it derived or tuned, and
# the usable cells where PureBLAS is slower than the reference, worst first, with the number of reports
# that show it. Files that are not valid reports are listed at the end with the reason. Uses only the
# standard library.

include(joinpath(@__DIR__, "reportformat.jl"))

module ReadReports

    using Printf
    using ..ReportFormat: parse_report, Rejected, MARGIN, MAX_BYTES

    "The valid reports in `dir`, and `file name => reason` for every other file."
    function load(dir)
        reports = NamedTuple[]
        rejected = Pair{String, String}[]
        seen = Dict{String, String}()
        for file in readdir(dir)
            path = joinpath(dir, file)
            try
                isfile(path) || throw(Rejected("not a file"))
                filesize(path) <= MAX_BYTES || throw(Rejected("larger than $MAX_BYTES bytes"))
                text = read(path, String)
                report = parse_report(text)
                haskey(seen, text) && throw(Rejected("the same report as $(repr(seen[text]))"))
                seen[text] = file
                push!(reports, report)
            catch e
                e isa Rejected || rethrow()
                push!(rejected, file => e.why)
            end
        end
        return reports, rejected
    end

    "`value` when all reports agree, otherwise each value with the number of reports that have it."
    function tally(values)
        distinct = unique(values)
        length(distinct) == 1 && return only(distinct)
        return join(("$v ($(count(==(v), values)))" for v in distinct), ", ")
    end

    function show_constants(io, title, tables)
        println(io, "  ", title)
        names = sort!(unique(k for t in tables for (k, _) in t))
        for name in names
            println(io, "    ", rpad(name, 24), tally([v for t in tables for (k, v) in t if k == name]))
        end
        return nothing
    end

    function show_cpu(io, cpu, reports)
        cells = [c for r in reports for c in r.cells]
        println(io, "CPU: ", cpu)
        println(io, "  reports: ", length(reports), "   usable cells: ", count(c -> c.usable, cells), " of ", length(cells))
        println(io, "  PureBLAS: ", tally([r.pureblas for r in reports]), "   reference: ", tally([r.reference for r in reports]))
        show_constants(io, "detected", [r.detected for r in reports])
        show_constants(io, "derived", [r.derived for r in reports])
        show_constants(io, "tuning", [r.tuning for r in reports])

        wrong = [(c.op, c.n) for c in cells if !c.correct]
        isempty(wrong) || println(io, "  WRONG RESULTS")
        for (op, n) in sort!(unique(wrong))
            println(io, "    ", op, " n = ", n, ", in ", count(==((op, n)), wrong), " report(s)")
        end

        # Reports confirm each other only when they compare the same PureBLAS version with the same library.
        ratios = Dict{Tuple{String, Int, String, String}, Vector{Float64}}()
        for r in reports, c in r.cells
            c.usable && push!(get!(ratios, (c.op, c.n, r.pureblas, r.reference), Float64[]), c.ratio)
        end
        foreach(sort!, values(ratios))
        slower = sort!([k => v for (k, v) in ratios if first(v) < 1 - MARGIN]; by = p -> (first(p[2]), p[1]))
        @printf(io, "  slower than the reference by more than %.0f%%, usable cells, worst first\n", 100MARGIN)
        println(io, "  (one report alone is weak evidence: runs on one machine can differ by more than that)")
        isempty(slower) && println(io, "    none")
        for ((op, n, version, reference), v) in slower
            k = count(<(1 - MARGIN), v)
            println(
                io, "    ", rpad(op, 8), lpad(n, 6), "  ", k, " of ", length(v), " reports, ",
                k > 1 ? "confirmed" : "not confirmed", "; ratios ", join((@sprintf("%.2f", x) for x in v), " "),
                "; PureBLAS ", version, " against ", reference
            )
        end
        println(io)
        return nothing
    end

    "Print the summary of all reports in `dir`."
    function summarize(io, dir)
        reports, rejected = load(dir)
        cpu(r) = "$(r.cpu) ($(r.cpu_name))"
        for name in sort!(unique(map(cpu, reports)))
            show_cpu(io, name, filter(r -> cpu(r) == name, reports))
        end
        println(io, length(reports), " report(s) read, ", length(rejected), " file(s) rejected")
        # `repr` escapes control characters, which a file name may contain.
        for (file, why) in rejected
            println(io, "  REJECTED ", repr(file), ": ", why)
        end
        return nothing
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 && isdir(ARGS[1]) || error("usage: julia read_reports.jl <folder>")
    ReadReports.summarize(stdout, ARGS[1])
end
