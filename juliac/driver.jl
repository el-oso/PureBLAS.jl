# Runs JuliaC for juliac/build.jl and links the processor check (cpucheck.c) into the library.
# Usage: julia --project=juliac/toolenv driver.jl <cpucheck.c> <JuliaC arguments...>
#
# JuliaC's command line has no option for an extra C source, so this script fills the recipe that
# the command line produces and then runs the same three stages `JuliaC.main` runs. `_parse_cli_args`
# and the `c_sources`/`cflags` fields are JuliaC internals: if a JuliaC release drops them, this
# script stops with an error and the library is not built without its check.
using JuliaC

const CPUID = Base.BinaryPlatforms.CPUID

# LLVM feature name => Julia's feature bit, for the features cpucheck.c can test on x86.
const X86_FEATURES = [
    "popcnt" => :JL_X86_popcnt, "sse3" => :JL_X86_sse3, "ssse3" => :JL_X86_ssse3,
    "sse4.1" => :JL_X86_sse41, "sse4.2" => :JL_X86_sse42, "avx" => :JL_X86_avx,
    "avx2" => :JL_X86_avx2, "fma" => :JL_X86_fma, "bmi" => :JL_X86_bmi, "bmi2" => :JL_X86_bmi2,
    "avx512f" => :JL_X86_avx512f, "avx512dq" => :JL_X86_avx512dq, "avx512cd" => :JL_X86_avx512cd,
    "avx512bw" => :JL_X86_avx512bw, "avx512vl" => :JL_X86_avx512vl,
]
const X86_V2 = ["popcnt", "sse3", "ssse3", "sse4.1", "sse4.2"]
const X86_V3 = [X86_V2; "avx"; "avx2"; "fma"; "bmi"; "bmi2"]
const X86_V4 = [X86_V3; "avx512f"; "avx512dq"; "avx512cd"; "avx512bw"; "avx512vl"]
# NEON is in every AArch64 processor and needs no check. SME has no feature bit in Julia, so a
# "native" AArch64 target records it only when the target string names it.
const ARM_FEATURES = ["sve" => :JL_AArch64_sve]
const ARM_NAMED = ["sve", "sme", "sme2"]

host_has(sym::Symbol) = isdefined(CPUID, sym) && CPUID.test_cpu_feature(getfield(CPUID, sym))

# The features of `target`'s first group, restricted to those cpucheck.c can test. The first group is
# the one every processor must satisfy: later groups of a multi-target string are optional clones.
# Returns `(features, known)`; `known` is false when the processor name is not one this function can
# expand, and then only the features the string names with `+` are returned.
function required_features(target::AbstractString)
    x86 = Sys.ARCH === :x86_64 || Sys.ARCH === :i686
    arm = Sys.ARCH === :aarch64
    (x86 || arm) || return String[], false
    tokens = split(first(split(target, ';')), ',')
    name = first(tokens)
    table = x86 ? X86_FEATURES : ARM_FEATURES
    testable = x86 ? first.(X86_FEATURES) : ARM_NAMED
    known = true
    req = if name == "native"
        [f for (f, sym) in table if host_has(sym)]
    elseif name == "generic" || (x86 && name in ("x86-64", "x86_64", "x86-64-v1", "pentium4"))
        String[]
    elseif x86 && name == "x86-64-v2"
        copy(X86_V2)
    elseif x86 && name == "x86-64-v3"
        copy(X86_V3)
    elseif x86 && name == "x86-64-v4"
        copy(X86_V4)
    else
        known = false
        String[]
    end
    for tok in tokens[2:end]
        f = lowercase(SubString(tok, 2))
        f in testable || continue
        startswith(tok, '+') && !(f in req) && push!(req, f)
        startswith(tok, '-') && filter!(!=(f), req)
    end
    return req, known
end

function main(args::Vector{String})
    csrc = args[1]
    img, link, bun = JuliaC._parse_cli_args(args[2:end])
    hasproperty(img, :c_sources) && hasproperty(img, :cflags) ||
        error("this JuliaC has no `c_sources`/`cflags`; the processor check cannot be linked")

    # The target JuliaC will compile for, resolved the way `compile_products` resolves it, and then
    # set on the recipe so the check and the compiled code cannot disagree.
    target = img.cpu_target
    isnothing(target) && (target = get(ENV, "JULIA_CPU_TARGET", nothing))
    isnothing(target) && isdefined(JuliaC, :default_cpu_target) && (target = JuliaC.default_cpu_target())
    if !isnothing(target)
        isdefined(JuliaC, :expand_sysimage_target) && (target = JuliaC.expand_sysimage_target(target))
        img.cpu_target = target
    end
    # With no target at all, the compile step inherits this process's own, which is the host.
    effective = isnothing(target) ? "native" : target

    req, known = required_features(effective)
    known || @warn "processor check: the target name is not one the check can expand, so only the \
                    features the target string names with `+` are recorded" target = effective
    @info "processor check: the library will refuse to start on a processor without these" features = req target = effective
    push!(img.c_sources, csrc)
    for f in req
        push!(img.cflags, "-DPB_REQ_" * replace(uppercase(f), r"[^A-Z0-9]" => "_"))
    end

    JuliaC.compile_products(img)
    JuliaC.link_products(link)
    JuliaC.bundle_products(bun)
    return
end

main(ARGS)
