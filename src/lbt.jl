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
# and hands LBT the image it already has open. `nothing` when no image of this package is loaded
# (`--pkgimages=no`, or PureBLAS built into the system image).
function _loaded_pkgimage()
    origin = get(Base.pkgorigins, Base.PkgId(@__MODULE__), nothing)
    isnothing(origin) && return nothing
    cache = origin.cachepath
    isnothing(cache) && return nothing
    so = string(splitext(cache)[1], ".", _DLEXT)
    # By file name, which is unique to this build: the loader may report another spelling of the path.
    return any(p -> basename(p) == basename(so), Base.Libc.Libdl.dllist()) ? so : nothing
end

_set_num_threads_c(n::Cint) = (set_num_threads(n); nothing)


function _forward_thread_interface(image)
    if isnothing(image)
        @warn "PureBLAS.activate: no package image of PureBLAS is loaded, so \
            LinearAlgebra.BLAS.set_num_threads does not reach PureBLAS; use PureBLAS.set_num_threads" maxlog = 1
        return
    end
    # A repeated registration is ignored by libblastrampoline.
    ccall(
        (:lbt_register_thread_interface, BLAS.libblastrampoline), Cvoid, (Cstring, Cstring),
        "pureblas_get_num_threads", "pureblas_set_num_threads"
    )
    if !any(l -> l.libname == image, BLAS.get_config().loaded_libs)
        BLAS.lbt_forward(image; clear = false, suffix_hint = "64_") > 0 ||
            error("PureBLAS.activate: libblastrampoline did not load the PureBLAS package image $image")
    end
    _SET_THREADS_FN[] = @cfunction(_set_num_threads_c, Cvoid, (Cint,))
    return
end

"""Path to the locally-built PureBLAS shared library (juliac/build.jl output; for NON-Julia hosts)."""
libpureblas_path() = joinpath(@__DIR__, "..", "juliac", "build", "libpureblas." * _DLEXT)

# The BLAS/LAPACK symbols LinearAlgebra's wrappers call that PureBLAS does not register: it has no
# kernel for them. `test/edge_cabi_tests.jl` compares this list with the installed LinearAlgebra, so a
# symbol that is in neither the registry nor this list fails the suite.
const _LBT_NOT_ROUTED = (
    "sgemmt_", "dgemmt_", "cgemmt_", "zgemmt_",
    "ssyr_", "dsyr_", "csyr_", "zsyr_", "cher_", "zher_",
    "srot_", "drot_", "crot_", "zrot_", "csrot_", "zdrot_",
    "sgeqrt3_", "dgeqrt3_", "cgeqrt3_", "zgeqrt3_",
    "ilaver_",
)

# The libraries libblastrampoline had loaded when `activate()` took over, as `(path, suffix)` in load
# order, so that `deactivate()` restores that state and not the one at package load.
const _PREV_LIBS = Tuple{String, String}[]

function __init__()
    # `PUREBLAS_FORCE_<knob>` instrumentation overrides (level2.jl). Read ONCE here rather than from a
    # `OncePerProcess` on first touch: these cache an env read and benchmark nothing, so the once-object
    # was a lock-guarded call where a load suffices, and it kept a resolver inside the BLAS-2 all-paths
    # @noalloc proof. Every write inside is `@static`-gated on its knob's pin, so a pinned/trim build
    # compiles no env access into `__init__` at all. Each Ref is pre-seeded with its no-env default, so
    # ordering here is not load-bearing — this only ever overrides.
    _init_force_knobs!()
    # The values `tune!()` measured on this host (tune.jl), read into the `_TUNE_STORE` Refs.
    _tune_store_init!()
    # Builds the SME trampoline on the host. It cannot live in the package image: a function
    # holding ZA state needs `rdsvl` to size its frame, which a generic-CPU image cannot select.
    _sme_init!()
    return
end

"""
    RoutingStatus

What [`activate`](@ref) and [`deactivate`](@ref) return. It displays PureBLAS's routing state as it
is when shown, so the REPL's echo of `PureBLAS.activate()` reports what is live:

    PureBLAS: ACTIVE — N/N BLAS/LAPACK symbols routed to PureBLAS

where `N` is the number of symbols PureBLAS registers. [`status`](@ref) lists what stays with the
loaded library.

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
    return if is_active()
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

Reroute LinearAlgebra's BLAS/LAPACK to PureBLAS in the current Julia process by registering a
`@cfunction` forward for every symbol in PureBLAS's registry: BLAS levels 1 to 3 and the LAPACK
routines behind `lu`, `cholesky`, `qr`, `svd`, `eigen`, `schur`, `\\` and their generalized forms.
After this, those functions, `A*B`, `mul!`, `dot` and `LinearAlgebra.BLAS.*` run PureBLAS.
[`status`](@ref) lists the symbols and options that stay with the loaded library.

Reverse with [`deactivate`](@ref). No `libpureblas.so` is involved; that library is for hosts other
than Julia. To differentiate through BLAS, call the native `PureBLAS.*` functions directly: a call
through this C interface cannot be traced.

While active, `LinearAlgebra.BLAS.set_num_threads(n)` also calls [`set_num_threads`](@ref)`(n)`,
and `LinearAlgebra.BLAS.get_num_threads()` reports the largest count among PureBLAS and the loaded
libraries. `activate()` itself leaves PureBLAS's thread count unchanged.

The returned [`RoutingStatus`](@ref) displays as a one-line confirmation in the REPL; a script that
discards it prints nothing.
"""
function activate()
    image = _loaded_pkgimage()
    if !is_active()                                    # keep the first record when called twice
        empty!(_PREV_LIBS)
        for l in BLAS.get_config().loaded_libs
            # The image is still listed when another library was loaded over an active PureBLAS.
            l.libname == image || push!(_PREV_LIBS, (l.libname, l.suffix))
        end
    end
    # Before the loop: loading the image forwards every symbol it exports, and the loop then installs
    # the `@cfunction` pointers that `is_active` checks.
    _forward_thread_interface(image)
    failed = String[]
    empty!(_OUR_PTRS)
    for (name, thunk) in _LBT_REGISTRARS
        p = thunk()
        r = lbt_set_forward(
            name, p, LBT_INTERFACE_ILP64,
            LBT_COMPLEX_RETSTYLE_NORMAL, LBT_F2C_PLAIN
        )
        iszero(r) ? (_OUR_PTRS[name] = Base.unsafe_convert(Ptr{Cvoid}, p)) : push!(failed, name)
    end
    if !isempty(failed)
        _restore_prev_libs!()                          # do not leave a partly rerouted process
        error("PureBLAS.activate: lbt_set_forward rejected $(length(failed)) symbol(s): $failed")
    end
    _ACTIVE[] = true
    return RoutingStatus(BLAS.get_config())
end

# Reload the libraries recorded by `activate()`, in their load order. `clear = true` on the first one
# removes every forward, PureBLAS's included. With no recorded library there is nothing to reload, so
# each forward PureBLAS installed is pointed back at libblastrampoline's default function, which is
# what a symbol without a backing library calls.
function _restore_prev_libs!()
    for (i, (path, suffix)) in enumerate(_PREV_LIBS)
        BLAS.lbt_forward(path; clear = i == 1, suffix_hint = suffix)
    end
    if isempty(_PREV_LIBS)
        dflt = BLAS.lbt_get_default_func()
        for name in keys(_OUR_PTRS)
            lbt_set_forward(name, dflt, LBT_INTERFACE_ILP64, LBT_COMPLEX_RETSTYLE_NORMAL, LBT_F2C_PLAIN)
        end
    end
    _SET_THREADS_FN[] = C_NULL
    _ACTIVE[] = false
    empty!(_OUR_PTRS)
    return
end

"""
    deactivate() -> RoutingStatus

Undo [`activate`](@ref): reload the libraries that were loaded when `activate()` was called, which
removes PureBLAS's forwards, and stop `LinearAlgebra.BLAS.set_num_threads` from reaching PureBLAS.
PureBLAS's own thread count is left as it is. A library loaded after `activate()` is not kept. If no
library was loaded then, PureBLAS's forwards are removed and the symbols are left without a backing
library, as they were. Without a preceding `activate()` this does nothing.
"""
function deactivate()
    _ACTIVE[] || return RoutingStatus(BLAS.get_config())
    _restore_prev_libs!()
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
    println(io, "  *, \\, mul!, dot, lu, cholesky, qr, svd, eigen, schur, eigen(A,B), svd(A,B) and")
    println(io, "  least squares run PureBLAS. These symbols that LinearAlgebra can call are not")
    println(io, "  registered and stay with the loaded library:")
    println(io, "    ", join(_LBT_NOT_ROUTED, ", "))
    println(io, "  Some registered routines do not implement every LAPACK option (for example left")
    println(io, "  eigenvectors in geev); they report info < 0 for those. The README lists them.")
    println(io, "  Note: BLAS.get_config() still lists libopenblas — that is the LOADED library. activate()")
    println(io, "  overlays per-symbol @cfunction forwards (lbt_set_forward); it does not swap the loaded")
    println(io, "  library. It also lists PureBLAS's package image, loaded so BLAS.set_num_threads reaches")
    println(io, "  PureBLAS; it does not say which library handles a call. This status / is_active() is the check.")
    return nothing
end
