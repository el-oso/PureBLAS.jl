# The performance report that users send (diagnostics/): the rule that marks a cell unusable, the file
# format, and the reader. Nothing here times anything.

@testitem "performance report: which cells are usable" begin
    # The scripts use only the standard library, which the test environment does not put on the load path.
    push!(LOAD_PATH, "@stdlib")
    try
        include(joinpath(@__DIR__, "..", "diagnostics", "reportformat.jl"))
    finally
        pop!(LOAD_PATH)
    end
    F = ReportFormat

    @test iszero(F.clock_drift([1.0, 1.0, 1.0]))
    # The clock between the arms counts, not only the first and the last.
    @test F.clock_drift([1.0, 1.1, 1.0]) ≈ 0.1
    @test F.clock_drift([1.1, 1.0, 1.0]) ≈ 0.1

    calm = (correct = true, drift = 0.01, ratio = 0.8, q1 = 0.79, q3 = 0.81)
    @test isempty(F.problem(; calm...))
    @test F.problem(; calm..., drift = 0.04) == "clock moved 4.0%"
    @test F.problem(; calm..., q3 = 0.87) == "rounds disagree by 10.0%"
    @test F.problem(; calm..., correct = false) == "result differs from the reference"
    @test F.problem(; calm..., correct = false, drift = 0.04) ==
        "result differs from the reference; clock moved 4.0%"
    # A number that is not finite never passes.
    @test !isempty(F.problem(; calm..., drift = NaN))
    @test !isempty(F.problem(; calm..., ratio = NaN))

    # The chain depends on its input and is not folded away.
    @test F.clock_chain(UInt64(1)) != F.clock_chain(UInt64(2))
end

@testitem "performance report: files are written, read and summarized" begin
    push!(LOAD_PATH, "@stdlib")
    try
        include(joinpath(@__DIR__, "..", "diagnostics", "read_reports.jl"))
    finally
        pop!(LOAD_PATH)
    end
    F = ReportFormat

    cell(op, n, ratio; drift = 0.01, correct = true) =
        (; op, n, ratio, q1 = ratio - 0.01, q3 = ratio + 0.01, drift, correct)
    function report(cells; cpu = "Test CPU \"A\"", l2 = 1048576)
        return sprint() do io
            F.write_head(
                io;
                machine = ["cpu" => cpu, "cpu_name" => :znver4, "cores" => 8],
                software = ["pureblas" => v"0.1.0", "reference" => "libopenblas64_"],
                detected = [:_L1_BYTES => 32768, :_L2_BYTES => l2, :_CPU_VENDOR => :AMD],
                derived = Pair{Symbol, Any}[:_KC => UInt(256), :_CHOL_BASE_SPLIT => false],
                tuned = true, pins = Dict{String, Any}("ger_panel_np" => 4)
            )
            foreach(c -> F.write_cell(io, c), cells)
            F.write_tail(io)
        end
    end

    first_report = report([cell("gemm", 64, 0.7), cell("gemv", 64, 0.6), cell("syrk", 64, 0.97), cell("trsm", 64, 0.5; drift = 0.2)])
    r = F.parse_report(first_report)
    @test r.cpu == "Test CPU \"A\""
    @test r.pureblas == "0.1.0"
    @test r.detected == ["_CPU_VENDOR" => "AMD", "_L1_BYTES" => "32768", "_L2_BYTES" => "1048576"]
    @test r.derived == ["_CHOL_BASE_SPLIT" => "false", "_KC" => "256"]
    @test r.tuning == ["tuned" => "true", "ger_panel_np" => "4"]
    @test [c.usable for c in r.cells] == [true, true, true, false]
    @test r.cells[1].ratio == 0.7
    @test r.cells[4].reason == "clock moved 20.0%"

    # Everything a stranger can put in a file is refused with a reason.
    function refused(text)
        return try
            F.parse_report(text)
            ""
        catch e
            e isa F.Rejected ? e.why : rethrow()
        end
    end
    @test refused("PureBLAS diagnostics report, 2026-01-01") == "not valid TOML"
    @test refused("a = 1") == "not a PureBLAS performance report"
    @test refused(replace(first_report, "format = 1" => "format = 2")) == "not in report format 1"
    @test refused("a = " * "["^60_000) == "too many brackets"
    @test refused("#"^70_000) == "larger than 65536 bytes"
    @test refused("\xff\xfe") == "not a text file"
    @test occursin("cpu", refused(replace(first_report, "Test CPU" => "\\u001b[31m")))
    @test occursin("operation", refused(replace(first_report, "\"gemm\"" => "\"g mm\"")))
    @test occursin("number", refused(replace(first_report, "0.700" => "nan")))
    @test occursin("size", refused(replace(first_report, "64,  0.700" => "-1,  0.700")))
    @test occursin("problem", refused(replace(first_report, "false, \"clock" => "true, \"clock")))
    @test occursin("invalid name", refused(replace(first_report, "_KC" => "\"a b\"")))
    @test refused(replace(first_report, "\"gemv\"" => "\"gemm\"")) == "a cell appears twice"

    mktempdir() do dir
        write(joinpath(dir, "a.txt"), first_report)
        write(joinpath(dir, "a_again.txt"), first_report)
        write(joinpath(dir, "b.txt"), report([cell("gemm", 64, 0.75), cell("gemv", 64, 1.2), cell("potrf", 64, 1.1; correct = false)]; l2 = 524288))
        write(joinpath(dir, "c.txt"), report([cell("gemm", 64, 0.9)]; cpu = "Test CPU B"))
        write(joinpath(dir, "junk.txt"), "run(`touch owned`)")
        out = sprint(ReadReports.summarize, dir)
        a, b = split(out, "CPU: Test CPU B")
        @test occursin("CPU: Test CPU \"A\" (znver4)\n  reports: 2   usable cells: 5 of 7", a)
        @test occursin(r"_L2_BYTES +1048576 \(1\), 524288 \(1\)", a)
        @test occursin(r"_L1_BYTES +32768\n", a)
        @test occursin(r"gemm +64  2 of 2 reports, confirmed; ratios 0.70 0.75; PureBLAS 0.1.0 against libopenblas64_", a)
        @test occursin(r"gemv +64  1 of 2 reports, not confirmed; ratios 0.60 1.20", a)
        @test first(findfirst("gemv", a)) < first(findfirst("gemm", a))      # worst first
        @test !occursin("syrk", a)                             # within the margin
        @test !occursin("trsm", a)                             # not usable
        @test occursin("WRONG RESULTS\n    potrf n = 64, in 1 report(s)", a)
        @test occursin(r"gemm +64  1 of 1 reports, not confirmed", b)
        @test occursin("3 report(s) read, 2 file(s) rejected", b)
        @test occursin("REJECTED \"a_again.txt\": the same report as \"a.txt\"", b)
        @test occursin("REJECTED \"junk.txt\": not valid TOML", b)
    end
end
