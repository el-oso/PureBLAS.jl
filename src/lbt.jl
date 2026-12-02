# Mode 1 runtime plug-in: reroute LinearAlgebra's BLAS/LAPACK to PureBLAS INSIDE a live Julia
# process, the way MKL.jl reroutes to libmkl_rt in its __init__ — same call sites (`A*B`, `mul!`,
# `cholesky`, `qr`, `svd`, `LinearAlgebra.BLAS.*`), different backend. We register in-process
# `@cfunction` pointers to our native `@ccallable` kernels via `lbt_set_forward` (see cabi_forward.jl).
#
# Why NOT `lbt_forward(libpureblas.so)`: the juliac-trimmed .so embeds its OWN libjulia; dlopen-
# forwarding it double-inits the shared runtime → signal 6. The .so is for NON-Julia hosts. The
# @cfunction path runs against THIS process's runtime, so there is no double-init — it just works.
#
# We do NOT auto-forward at load: the test suite needs OpenBLAS as the correctness oracle, so
# swapping is explicit via activate()/deactivate().

using LinearAlgebra: BLAS
using LinearAlgebra.BLAS: lbt_set_forward, lbt_get_forward, LBT_INTERFACE_ILP64,
    LBT_COMPLEX_RETSTYLE_NORMAL, LBT_F2C_PLAIN

const _DLEXT = Sys.iswindows() ? "dll" : (Sys.isapple() ? "dylib" : "so")

# activate() state. `_ACTIVE` tracks whether we forwarded; `_OUR_PTRS` maps each forwarded reference
# symbol → the @cfunction pointer we installed, so status()/is_active() can VERIFY (live) that the
# symbol still routes to PureBLAS (and wasn't cleared by another lbt_forward). Julia-side only — lbt.jl
# is not reachable from the @ccallable roots, so it is never in the trimmed .so.
const _ACTIVE = Ref(false)
const _OUR_PTRS = Dict{String, Ptr{Cvoid}}()

_live_forward(name::AbstractString) =
    lbt_get_forward(name, LBT_INTERFACE_ILP64, LBT_F2C_PLAIN)

# libblastrampoline routes `BLAS.get_num_threads`/`set_num_threads` only to libraries it has
# loaded, by looking each registered name up in each one; a per-symbol forward is never consulted.
# Julia loads this package's image as a shared library exporting every `@ccallable`, the
# `pureblas_{get,set}_num_threads64_` pair (cabi.jl) included, so `activate` registers those names
# and hands LBT the image it already has open. Loading the image adds no thread-count change of its
# own. `nothing` when no image of this package is loaded.
function _loaded_pkgimage()
    origin = get(Base.pkgorigins, Base.PkgId(@__MODULE__), nothing)
    isnothing(origin) && return nothing
    cache = origin.cachepath
    isnothing(cache) && return nothing
    so = string(splitext(cache)[1], ".", _DLEXT)
    return so in Base.Libc.Libdl.dllist() ? so : nothing
end

_set_num_threads_c(n::Cint) = (set_num_threads(n); nothing)

function _forward_thread_interface()
    _SET_THREADS_FN[] = @cfunction(_set_num_threads_c, Cvoid, (Cint,))
    so = _loaded_pkgimage()
    if isnothing(so)
        @warn "PureBLAS.activate: no package image of PureBLAS is loaded, so \
            LinearAlgebra.BLAS.set_num_threads does not reach PureBLAS; use PureBLAS.set_num_threads" maxlog = 1
        return
    end
    ccall(
        (:lbt_register_thread_interface, BLAS.libblastrampoline), Cvoid, (Cstring, Cstring),
        "pureblas_get_num_threads", "pureblas_set_num_threads"
    )
    any(l -> l.libname == so, BLAS.get_config().loaded_libs) && return
    BLAS.lbt_forward(so; clear = false, suffix_hint = "64_") > 0 ||
        error("PureBLAS.activate: libblastrampoline did not load the PureBLAS package image $so")
    return
end

"""Path to the locally-built PureBLAS shared library (juliac/build.jl output; for NON-Julia hosts)."""
libpureblas_path() = joinpath(@__DIR__, "..", "juliac", "build", "libpureblas." * _DLEXT)

# OpenBLAS (or whatever was loaded at startup), captured so deactivate() can restore it.
const _ORIG_LIBS = Ref{Vector{String}}()

function __init__()
    _ORIG_LIBS[] = try
        String[l.libname for l in BLAS.get_config().loaded_libs]
    catch
        String[]
    end
    # `PUREBLAS_FORCE_<knob>` instrumentation overrides (level2.jl). Read ONCE here rather than from a
    # `OncePerProcess` on first touch: these cache an env read and benchmark nothing, so the once-object
    # was a lock-guarded call where a load suffices, and it kept a resolver inside the BLAS-2 all-paths
    # @noalloc proof. Every write inside is `@static`-gated on its knob's pin, so a pinned/trim build
    # compiles no env access into `__init__` at all. Each Ref is pre-seeded with its no-env default, so
    # ordering here is not load-bearing — this only ever overrides.
    _init_force_knobs!()
    # Builds the SME trampoline on the host. It cannot live in the package image: a function
    # holding ZA state needs `rdsvl` to size its frame, which a generic-CPU image cannot select.
    _sme_init!()
    return
end

"""
    RoutingStatus

What [`activate`](@ref) and [`deactivate`](@ref) return. It displays PureBLAS's routing state as it
is when shown, so the REPL's echo of `PureBLAS.activate()` reports what is live:

    PureBLAS: ACTIVE — 312/312 BLAS/LAPACK symbols routed to PureBLAS

`config` is `BLAS.get_config()` at the time of the call. It lists the LOADED libraries: OpenBLAS,
and after `activate()` also PureBLAS's package image under its cache-file name, which carries the
thread-count interface. The BLAS/LAPACK symbols route through per-symbol forwards on top of them,
so `get_config()` does not show which library handles a call. [`status`](@ref) explains this in full.
"""
struct RoutingStatus
    config::BLAS.LBTConfig
end

# How many of the forwards `activate` installed still point at the PureBLAS kernel.
_live_count() = count(((name, p),) -> _live_forward(name) == p, _OUR_PTRS)

function Base.show(io::IO, ::MIME"text/plain", ::RoutingStatus)
    if is_active()
        printstyled(io, "PureBLAS: ACTIVE"; bold = true, color = :green)
        print(io, " — $(_live_count())/$(length(_LBT_REGISTRARS)) BLAS/LAPACK symbols routed to PureBLAS\n")
        print(io, "  BLAS.get_config() still lists the loaded library; PureBLAS.status() explains why.")
    else
        printstyled(io, "PureBLAS: INACTIVE"; bold = true, color = :yellow)
        print(io, " — LinearAlgebra uses the loaded BLAS; PureBLAS.activate() reroutes it.")
    end
end
Base.show(io::IO, ::RoutingStatus) = print(io, "PureBLAS.RoutingStatus(", is_active() ? "active" : "inactive", ")")

"""
    activate() -> RoutingStatus

Reroute LinearAlgebra's BLAS/LAPACK to PureBLAS in the current Julia process by registering
`@cfunction` forwards for every symbol PureBLAS implements (BLAS 1–3 + potrf/getrf/geqrf/gesvd).
After this, `A*B`, `mul!`, `cholesky`, `qr`, `svd`, and `LinearAlgebra.BLAS.*` dispatch to PureBLAS.
Reverse with [`deactivate`](@ref). This is the in-process path — no `libpureblas.so` needed (that is
the drop-in for non-Julia hosts). AD users should call the native `PureBLAS.*` API directly; this
C-ABI forward is not differentiable (no compiled BLAS is).

While active, `LinearAlgebra.BLAS.set_num_threads(n)` also calls [`set_num_threads`](@ref)`(n)`,
and `LinearAlgebra.BLAS.get_num_threads()` reports the largest count among PureBLAS and the loaded
libraries. `activate()` itself leaves PureBLAS's thread count unchanged.

The returned [`RoutingStatus`](@ref) displays as a one-line confirmation in the REPL; a script that
discards it prints nothing.
"""
function activate()
    # First: loading the image forwards every symbol it exports, and the loop below then installs
    # the `@cfunction` pointers that `is_active` checks.
    _forward_thread_interface()
    failed = String[]
    empty!(_OUR_PTRS)
    for (name, thunk) in _LBT_REGISTRARS
        p = thunk()
        r = lbt_set_forward(
            name, p, LBT_INTERFACE_ILP64,
            LBT_COMPLEX_RETSTYLE_NORMAL, LBT_F2C_PLAIN
        )
        r == 0 ? (_OUR_PTRS[name] = Base.unsafe_convert(Ptr{Cvoid}, p)) : push!(failed, name)
    end
    isempty(failed) ||
        error("PureBLAS.activate: lbt_set_forward rejected $(length(failed)) symbol(s): $failed")
    _ACTIVE[] = true
    return RoutingStatus(BLAS.get_config())
end

"""
    deactivate() -> RoutingStatus

Restore the BLAS backend that was loaded at startup (typically OpenBLAS), clearing PureBLAS's
per-symbol forwards and dropping its package image from libblastrampoline's loaded libraries, so
`LinearAlgebra.BLAS.set_num_threads` no longer reaches PureBLAS.
"""
function deactivate()
    (isassigned(_ORIG_LIBS) && !isempty(_ORIG_LIBS[])) ||
        error("PureBLAS.deactivate: no original BLAS recorded at load time")
    libs = _ORIG_LIBS[]
    BLAS.lbt_forward(first(libs); clear = true)     # clear=true wipes our @cfunction forwards too
    for l in Iterators.drop(libs, 1)
        BLAS.lbt_forward(l; clear = false)
    end
    _ACTIVE[] = false
    empty!(_OUR_PTRS)
    return RoutingStatus(BLAS.get_config())
end

"""
    is_active() -> Bool

`true` iff [`activate`](@ref) is in effect AND still live — verified by checking that a canonical
reference symbol (`dgemm_`) currently forwards to the PureBLAS kernel we installed (so it also returns
`false` if another `lbt_forward`/`deactivate` cleared our forwards since `activate`).

Note: `LinearAlgebra.BLAS.get_config()` is NOT a reliable check — it lists the *loaded libraries*
(OpenBLAS stays loaded), while `activate()` overlays per-symbol `@cfunction` forwards on top of it. Use
`is_active()` / [`status`](@ref) instead.
"""
function is_active()
    _ACTIVE[] || return false
    p = get(_OUR_PTRS, "dgemm_", C_NULL)
    p == C_NULL && return false
    return _live_forward("dgemm_") == p
end

"""
    status([io::IO = stdout])

Report whether PureBLAS is handling BLAS/LAPACK in this process, how many symbols are live-routed to
PureBLAS kernels, and why `LinearAlgebra.BLAS.get_config()` still lists `libopenblas` (it is the loaded
library; `activate()` forwards individual symbols on top of it — it does not swap the library).
"""
function status(io::IO = stdout)
    reg = length(_LBT_REGISTRARS)
    if !_ACTIVE[]
        printstyled(io, "PureBLAS: INACTIVE\n"; bold = true, color = :yellow)
        println(io, "  Call PureBLAS.activate() to forward $reg BLAS/LAPACK symbols to PureBLAS.")
        return nothing
    end
    live = _live_count()
    printstyled(io, "PureBLAS: ACTIVE"; bold = true, color = :green)
    println(io, " — $live/$reg forwarded symbols currently routed to PureBLAS kernels.")
    println(io, "  Every high-level LinearAlgebra op (*, \\, mul!, lu, cholesky, qr, svd, eigen, schur,")
    println(io, "  eigen(A,B), svd(A,B), least-squares, …) dispatches to PureBLAS. Low-level auxiliary")
    println(io, "  symbols no high-level op reaches (larf, gebrd, hseqr, tgsen, …) remain OpenBLAS-backed;")
    println(io, "  see the LAPACK/BLAS coverage docs for the exact list.")
    println(io, "  Note: BLAS.get_config() still lists libopenblas — that is the LOADED library. activate()")
    println(io, "  overlays per-symbol @cfunction forwards (lbt_set_forward); it does not swap the loaded")
    println(io, "  library. It also lists PureBLAS's package image, loaded so BLAS.set_num_threads reaches")
    println(io, "  PureBLAS; it does not say which library handles a call. This status / is_active() is the check.")
    return nothing
end
