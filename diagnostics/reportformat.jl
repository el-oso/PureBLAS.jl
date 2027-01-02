# The performance report file: how `report.jl` judges and writes a cell, and how `read_reports.jl`
# reads one back. Needs only the standard library and never loads PureBLAS.
#
# A report is a TOML file, so any TOML parser reads it, with the timing table laid out in columns for a
# person. `FORMAT` changes whenever a field is added, removed or changes meaning.

module ReportFormat

using Printf, Statistics, TOML

const KIND = "PureBLAS performance report"
const FORMAT = 1

# The limits of the unlocked mode of `bench/calibrate.jl`: more rounds, a smaller allowed drift and a
# larger margin than on a machine with a locked clock.
const ROUNDS = 12
const CLOCK_TOLERANCE = 0.03
# The largest spread of a usable cell, and the difference from 1 at which the reader lists a ratio. It is
# not the accuracy of one report: two runs on one machine can differ by more.
const MARGIN = 0.05
# A cell needs this many clean rounds: half of `ROUNDS`, and enough that each quartile lies between the
# second and the third value from its end, so that one odd round cannot set it.
const MIN_CLEAN = 6
# Extra rounds stop here: a cell takes at most one and a half times as long as `ROUNDS` rounds.
const MAX_ROUNDS = 18

# ── judging a cell ───────────────────────────────────────────────────────────────────────────────
"""
    clock_chain(x)

A fixed chain of integer operations, each needing the result of the one before. It touches no memory
and cannot be vectorized or reordered, so on one core it always takes the same number of cycles and its
run time is the length of a clock cycle in a fixed unit. This is the portable clock measurement: it
needs no privileges and no operating-system interface.
"""
@noinline function clock_chain(x::UInt64)
    for _ in 1:20_000
        x ⊻= x << 13
        x ⊻= x >> 7
        x ⊻= x << 17
    end
    return x
end

"Relative distance between the fastest and slowest clock seen, from the `clock_chain` times."
function clock_drift(chain_times)
    lo, hi = extrema(chain_times)
    return hi / lo - 1
end

"A round is clean when its two arms ran at the same clock, up to `CLOCK_TOLERANCE`."
is_clean(drift) = drift <= CLOCK_TOLERANCE

"""
    another_round(drifts) -> Bool

Whether a cell needs a further round, given the clock drift of each round so far: `ROUNDS` rounds
always, then more until `MIN_CLEAN` are clean, up to `MAX_ROUNDS`. The ratios play no part in it.
"""
function another_round(drifts)
    done = length(drifts)
    return done < ROUNDS || (done < MAX_ROUNDS && count(is_clean, drifts) < MIN_CLEAN)
end

"""
    reduce_rounds(estimator, ratios, drifts) -> (; ratio, q1, q3, clean, rounds, drift)

The ratio of a cell and its quartiles, from the clean rounds only; `NaN` when no round is clean.
`drift` is the largest clock drift of all rounds, the discarded ones included.
"""
function reduce_rounds(estimator, ratios, drifts)
    kept = ratios[is_clean.(drifts)]
    ratio, q1, q3 = isempty(kept) ? (NaN, NaN, NaN) : (estimator(kept), quantile(kept, [0.25, 0.75])...)
    return (; ratio, q1, q3, clean = length(kept), rounds = length(ratios), drift = maximum(drifts))
end

"""
    problem(; correct, clean, rounds, ratio, q1, q3) -> String

Why a cell must not be used, or `""` when it is usable.
"""
function problem(; correct, clean, rounds, ratio, q1, q3)
    why = String[]
    correct || push!(why, "result differs from the reference")
    if clean < MIN_CLEAN
        push!(why, "clock steady in only $clean of $rounds rounds")
    else
        spread = (q3 - q1) / ratio
        spread <= MARGIN || push!(why, @sprintf("rounds disagree by %.1f%%", 100spread))
    end
    return join(why, "; ")
end

# ── writing ──────────────────────────────────────────────────────────────────────────────────────
_plain(v::Union{Bool, AbstractFloat}) = v
_plain(v::Integer) = Int(v)      # TOML writes and reads an unsigned integer as hexadecimal
_plain(v) = filter(isprint, string(v))

"Write one `[name]` table. Values that TOML has no type for are written as strings."
section(io, name, pairs) =
    TOML.print(io, Dict(name => Dict(string(k) => _plain(v) for (k, v) in pairs)); sorted = true)

function write_head(io; machine, software, detected, derived, tuned, pins)
    println(io, "# ", KIND, ". This is the whole content; read it before you send it.")
    println(io, "kind = \"", KIND, "\"")
    println(io, "format = ", FORMAT)
    for (name, pairs) in (
            "machine" => machine, "software" => software, "detected" => detected,
            "derived" => derived, "tuning" => ["tuned" => tuned], "pins" => pins,
        )
        println(io)
        section(io, name, pairs)
    end
    println(io)
    println(io, "# ratio = reference time / PureBLAS time in clock cycles; above 1 PureBLAS is faster.")
    println(io, "# A round is clean when the clock moved by at most clock_tolerance in it; the others are discarded.")
    println(io, "# ratio, q1, q3 = median and quartiles over the clean rounds; nan when there is none.")
    println(io, "# drift = largest clock change in any round, the discarded ones included.")
    println(io, "# A cell with usable = false must not be used, for the reason given.")
    println(io, "# Another run on the same machine can differ by more than q1 and q3 suggest.")
    section(
        io, "timing", [
            "clock" => "unlocked", "element_type" => "Float64", "threads" => 1, "estimator" => "median",
            "rounds" => ROUNDS, "max_rounds" => MAX_ROUNDS, "min_clean" => MIN_CLEAN,
            "clock_tolerance" => CLOCK_TOLERANCE, "margin" => MARGIN,
        ]
    )
    println(io, "cells = [")
    println(io, "  # op          n   ratio      q1      q3  clean  rounds   drift  correct  usable  reason")
    return nothing
end

_number(x) = isnan(x) ? "nan" : @sprintf("%.3f", x)      # TOML spells it in lower case

function write_cell(io, c)
    why = problem(; c.correct, c.clean, c.rounds, c.ratio, c.q1, c.q3)
    @printf(
        io, "  [%-9s %5d, %6s, %6s, %6s, %5d, %6d, %6s, %7s, %7s, \"%s\"],\n", "\"$(c.op)\",", c.n,
        _number(c.ratio), _number(c.q1), _number(c.q3), c.clean, c.rounds, _number(c.drift),
        c.correct, isempty(why), why
    )
    return nothing
end

write_tail(io) = println(io, "]")

# ── reading ──────────────────────────────────────────────────────────────────────────────────────
# A report comes from a stranger. Its text is parsed as TOML data and never evaluated, and every value
# is checked here, so that a value which passes can be printed to a terminal.

struct Rejected <: Exception
    why::String
end
_check(ok, why) = ok || throw(Rejected(why))

const MAX_BYTES = 65_536
# The TOML parser recurses once per open bracket; this bound keeps its stack small. A report has
# about 30 brackets.
const MAX_BRACKETS = 1_000

_isname(s) = occursin(r"^[A-Za-z0-9_]{1,40}$", s)

function _string(d, key; max = 200)
    v = get(d, key, nothing)
    _check(v isa String && length(v) <= max && all(isprint, v), "`$key` is not a short plain string")
    return v
end

function _table(d, key)
    v = get(d, key, nothing)
    _check(v isa Dict, "no [$key] table")
    return v
end

"A table of constants, as `name => printable value` in name order."
function _constants(d, key)
    t = _table(d, key)
    _check(length(t) <= 100 && all(_isname, keys(t)), "[$key] has an invalid name")
    ok(v) = v isa Union{Bool, Int, Float64} || (v isa String && length(v) <= 200 && all(isprint, v))
    _check(all(ok, values(t)), "[$key] has an invalid value")
    return [k => string(t[k]) for k in sort!(collect(keys(t)))]
end

function _cell(row)
    _check(row isa Vector && length(row) == 11, "a cell does not have 11 columns")
    op, n, ratio, q1, q3, clean, rounds, drift, correct, usable, reason = row
    _check(op isa String && _isname(op), "a cell has an invalid operation name")
    _check(n isa Int && 1 <= n <= 1_000_000, "a cell has an invalid size")
    _check(clean isa Int && rounds isa Int && 0 <= clean <= rounds <= MAX_ROUNDS, "a cell has an invalid number of rounds")
    number(v) = v isa Float64 && isfinite(v) && v >= 0
    _check(number(drift), "a cell has an invalid number")
    _check(all(v -> number(v) || (iszero(clean) && v isa Float64 && isnan(v)), (ratio, q1, q3)), "a cell has an invalid number")
    _check(correct isa Bool && usable isa Bool, "a cell has an invalid flag")
    _check(reason isa String && length(reason) <= 200 && all(isprint, reason), "a cell has an invalid reason")
    _check(
        !usable || (correct && isempty(reason) && ratio > 0 && clean >= MIN_CLEAN),
        "a cell is marked usable and has a problem"
    )
    return (; op, n, ratio, q1, q3, clean, rounds, drift, correct, usable, reason)
end

"""
    parse_report(text) -> NamedTuple

The checked contents of a report. Throws `Rejected` with a message that is safe to print.
"""
function parse_report(text::String)
    _check(ncodeunits(text) <= MAX_BYTES, "larger than $MAX_BYTES bytes")
    _check(isvalid(text), "not a text file")
    _check(count(in(('[', '{')), text) <= MAX_BRACKETS, "too many brackets")
    d = TOML.tryparse(text)
    _check(d isa Dict, "not valid TOML")
    _check(get(d, "kind", nothing) == KIND, "not a $KIND")
    _check(get(d, "format", nothing) === FORMAT, "not in report format $FORMAT")
    machine, software, timing = _table(d, "machine"), _table(d, "software"), _table(d, "timing")
    rows = get(timing, "cells", nothing)
    _check(rows isa Vector, "no list of cells")
    cells = map(_cell, rows)
    _check(allunique((c.op, c.n) for c in cells), "a cell appears twice")
    return (;
        cpu = _string(machine, "cpu"), cpu_name = _string(machine, "cpu_name"),
        pureblas = _string(software, "pureblas"), reference = _string(software, "reference"),
        detected = _constants(d, "detected"), derived = _constants(d, "derived"),
        tuning = [_constants(d, "tuning"); _constants(d, "pins")], cells,
    )
end

end # module
