# Scratch accounting: how many bytes the scratch owners hold, reserving them ahead of a call, and
# giving them back. User-facing description: docs/src/arena.md, "Reserving and releasing scratch".
#
# The three tuples below list every owner whose size follows the calls made, by lifetime. A new owner
# must be added to one of them: `test/workspace_query_tests.jl` fails on a `Base.OncePer*` constant in
# `src/` that is in none of them and not in its list of constants that are not growing scratch.
#
# Nothing here knows how an owner grows. Sizes are read from the buffers an owner holds, a reservation
# is made by running the call, and a release puts an owner back in the state a new task or thread
# starts in. So a change to a routine's scratch needs no change in this file.

# One per task. Released by deleting the task's entry, so the next call builds a new owner.
const _SCRATCH_TASK = (
    _GPK_F64, _GPK_F32, _GPK_OTHER,
    _M3_F64, _M3_F32, _M3_OTHER,
    _STR_F64, _STR_F32, _STR_OTHER,
    _SYMM_SCR_MT_F64, _SYMM_SCR_MT_F32,
    _LU_PAD, _CLU_PAD64, _CLU_PAD32,
    _QR_WS, _QR_WS_C,
    _SVDWS, _SVDWS_C, _SVDWS_C32,
    _TRDWS_F64, _TRDWS_F32, _TRDWS_C64, _TRDWS_C32,
    _EDCWS_F64, _EDCWS_F32, _EDCWS_OTHER,
    _GVDWS_F64, _GVDWS_F32, _GVDWS_C64, _GVDWS_C32,
)

# One per thread. The trsv reciprocal caches (`_TRSV_RRCP*`, `_TRSV_RCP*`) are not listed: their
# length is fixed and their users index them without a size test, so they must not be emptied.
const _SCRATCH_THREAD = (
    _ARENA,
    _L3WS_F64, _L3WS_F32, _L3WS_C64, _L3WS_C32, _L3WS_OTHER,
    _TRMM_BPF, _TRMM_BPF_F64, _TRMM_BPF_F32,
    _SYMM_SCR, _SYMM_SCR_F64, _SYMM_SCR_F32, _SYMM_SCR_C64, _SYMM_SCR_C32,
    _TRMV_ACC64, _TRMV_ACC32,
    _SME_GEMVT_SCR,
)

# One per process: the buffers the thread pool shares between its workers.
const _SCRATCH_PROCESS = (_GPKSH_F64, _GPKSH_F32, _REDP_F64, _REDP_F32, _REDI)

_scratch_value(o::Base.OncePerProcess) = o()
_scratch_value(o) = o

# Bytes of the buffers reachable from `x`: the elements of each array, and nothing for the objects
# that hold them.
function _scratch_bytes(x::Array)
    isbitstype(eltype(x)) && return sizeof(x)
    n = 0
    for i in eachindex(x)
        isassigned(x, i) && (n += _scratch_bytes(x[i]))
    end
    return n
end
function _scratch_bytes(d::AbstractDict)
    n = 0
    for v in values(d)
        n += _scratch_bytes(v)
    end
    return n
end
# A tuple, a `Ref` or a workspace struct: the sum over its fields.
function _scratch_bytes(x)
    isbits(x) && return 0
    n = 0
    for i in 1:nfields(x)
        n += _scratch_bytes(getfield(x, i))
    end
    return n
end

# Put a per-thread or per-process owner back in the state its initializer builds. Every user of these
# owners tests the size before use and grows through `_ws_grow!`/`_ws_slot!`, `get!` or a fresh
# `Matrix`, so an empty owner is a valid one.
_scratch_free!(v::Vector) = (empty!(v); sizehint!(v, 0); nothing)
_scratch_free!(d::AbstractDict) = (empty!(d); nothing)
_scratch_free!(r::Base.RefValue{Matrix{T}}) where {T} = (r[] = Matrix{T}(undef, 0, 0); nothing)
_scratch_free!(w::L3Workspace) = (foreach(_scratch_free!, w.cg); foreach(_scratch_free!, w.s2))
function _scratch_free!(a::Arena)
    iszero(a.depth) || error(
        "PureBLAS.release!: an arena scope is open on thread $(Threads.threadid()). " *
            "Release scratch only when no PureBLAS call is in progress."
    )
    resize!(a.slabs, 1)
    a.slabs[1] = UInt8[]
    a.cur = 1; a.off = 0; a.carried = 0; a.high = 0
    return nothing
end

# A task's per-task owners live in its task-local storage, keyed by the `OncePerTask` object.
function _scratch_task_bytes(t::Task)
    s = t.storage
    s isa IdDict || return 0
    n = 0
    for o in _SCRATCH_TASK
        n += _scratch_bytes(get(s, o, nothing))
    end
    return n
end
function _scratch_task_free!(t::Task)
    s = t.storage
    s isa IdDict || return nothing
    for o in _SCRATCH_TASK
        delete!(s, o)
    end
    return nothing
end

function _scratch_thread_bytes()
    n = 0
    for o in _SCRATCH_THREAD
        n += _scratch_bytes(o())
    end
    return n
end
function _scratch_thread_free!()
    for o in _SCRATCH_THREAD
        _scratch_free!(o())
    end
    return 0
end

# Run `f` on every Julia thread, one thread at a time, and add up what it returns.
function _scratch_each_thread(f)
    n = 0
    for tid in 1:(Threads.nthreads(:interactive) + Threads.nthreads(:default))
        n += fetch(_mt_on_thread(f, tid))::Int
    end
    return n
end

"""
    scratch_bytes() -> Int

Bytes of scratch memory that PureBLAS holds now: the arena and the other workspaces of every thread,
the workspaces of the calling task and of the thread-pool workers, and the buffers the pool shares.

The count is the size of the buffers in use. It does not include the few bytes of the objects that
hold them, or spare capacity the allocator may keep behind a buffer that grew in steps. Workspaces
that belong to other tasks are not counted; they are freed when their task is collected.

Call it when no PureBLAS call is running on another task.

See also [`reserve!`](@ref), [`release!`](@ref).
"""
function scratch_bytes()
    n = _scratch_task_bytes(current_task())
    for t in _MT_WORKER_TASKS
        n += _scratch_task_bytes(t)
    end
    n += _scratch_each_thread(_scratch_thread_bytes)
    for o in _SCRATCH_PROCESS
        n += _scratch_bytes(_scratch_value(o))
    end
    return n
end

"""
    reserve!(f) -> Int

Call `f()` until a call leaves the scratch memory unchanged, and return [`scratch_bytes`](@ref)`()`.
After it, a call that needs no more scratch than `f()` did allocates nothing.

`f` should make the calls you want to reserve for, on sample operands with the same sizes, strides,
element type and options as the real ones, and with the thread count ([`set_num_threads`](@ref)) you
will use. The values matter only where a routine's path depends on them. `f` runs once when the
scratch is already large enough and at least twice otherwise, so it must give the same call each
time: if the routine overwrites an operand, `f` must restore it first.

To learn how much scratch one call needs, release first: `release!(); reserve!(f)`.

The reservation belongs to the calling task and to the thread it ran on, plus the pool workers. A
different task has its own per-task workspaces and must reserve for itself. A task that the scheduler
moves to another thread (one started with `Threads.@spawn`) finds that thread's scratch as it was.

# Example
```julia
A0 = rand(500, 500); A = similar(A0); ipiv = zeros(Int, 500)
lu!() = (copyto!(A, A0); PureBLAS.getrf!(A, ipiv))
PureBLAS.release!()
PureBLAS.reserve!(lu!)     # bytes of scratch `getrf!` needs at this size
lu!()                      # allocates nothing
```
"""
function reserve!(f)
    n = scratch_bytes()
    while true
        f()
        m = scratch_bytes()
        m == n && return n
        n = m
    end
    return
end

"""
    release!() -> Nothing

Give back the scratch memory that [`scratch_bytes`](@ref) counts. Afterwards `scratch_bytes()` is 0,
and the next call of each routine allocates its scratch again, as in a new process.

Call it only when no PureBLAS call is in progress on any task. It throws if the thread pool is in use
or if an arena scope is open.
"""
function release!()
    Threads.atomic_cas!(_MT_CLAIM, false, true) && error(
        "PureBLAS.release!: the thread pool is in use. " *
            "Release scratch only when no PureBLAS call is in progress."
    )
    try
        _scratch_task_free!(current_task())
        foreach(_scratch_task_free!, _MT_WORKER_TASKS)
        _scratch_each_thread(_scratch_thread_free!)
        for o in _SCRATCH_PROCESS
            _scratch_free!(_scratch_value(o))
        end
    finally
        _MT_CLAIM[] = false
    end
    return nothing
end
