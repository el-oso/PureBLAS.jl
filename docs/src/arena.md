# The scratch arena

**The scratch arena is one growing block of memory. A routine borrows temporary matrices and vectors from it, and the arena takes them back automatically when the routine's code block ends.**

Think of a notepad with a bookmark:

1. When a routine starts a block, it puts a bookmark at the next free page.
2. Each borrow uses the next free pages.
3. When the block ends, the notepad goes back to the bookmark. The pages stay in the notepad for the next routine.

```julia
@scope arn begin
    W = borrow!(arn, T, n, nb)          # an n×nb matrix, leading dimension n
    v = borrow!(arn, Int, n)            # a vector of length n
    _panel!(A, W, v)                    # pass the handles down to other functions
end                                     # the arena takes W and v back here
```

## How it works

The arena keeps one position: which slab, which offset in that slab, and how deep the blocks are.

1. At the start of a block, `@scope` records that position.
2. Each `borrow!` gives a handle at the current offset, then moves the offset forward by the size of the borrow.
3. At the end of the block, `@scope` sets the position back to the recorded value.

```mermaid
sequenceDiagram
    participant C as caller
    participant S as "@scope"
    participant A as Arena
    C->>S: enter
    S->>A: record (slab, offset, depth)
    C->>A: borrow!(T, m, n)
    A-->>C: PtrMatrix at offset, offset += ld·n·sizeof(T)
    C->>A: borrow!(T, k)
    A-->>C: PtrVector, offset moves forward again
    Note over C: kernels run; handles pass into callees
    C->>S: exit
    S->>A: set (slab, offset, depth) back — both handles are now invalid
```

The position is set back to an exact recorded value. So when an outer block ends, it also takes back everything that an inner block did not.

### Growth

1. If a borrow fits in the current slab, the arena moves the offset and gives the handle.
2. If a borrow does not fit, the arena allocates a new slab. The old slab stays in use, so every handle already given out stays valid.
3. The arena records the largest total size that was requested (the high-water demand).
4. When the outermost block ends (depth 0), the arena joins its slabs into one slab of the high-water demand.

```mermaid
flowchart LR
    A["borrow! wants N bytes"] --> B{"fits in the current slab?"}
    B -- yes --> C["move the offset<br/>return a handle"]
    B -- no --> D["allocate a new slab<br/>keep the old one in use"]
    D --> E["record the high-water demand"]
    E --> C
    C --> F{"block ends at depth 0?"}
    F -- no --> G["set the recorded position back"]
    F -- yes --> H["join the slabs into ONE slab<br/>of the high-water demand"]
```

The joined slab has the size of the **demand**. This keeps the arena at the largest size that routines asked for.

### Handles

`borrow!` gives a `PtrMatrix{T}` or a `PtrVector{T}` (`src/ptrmat.jl`).

- Each handle is a small fixed-size value: a pointer, a shape and a leading dimension.
- You can index it, take a `view` of it, and pass it to a kernel, as you do with an `Array`.
- It passes into a function that is not inlined with no heap allocation.
- A `view` of a `PtrMatrix` is a `PtrMatrix`. A column view is a `PtrVector`.
- For an element type that is not a fixed-size value, such as `BigFloat`, `borrow!` gives a heap `Matrix`. That result is correct, but it allocates. No gated path uses such a type.

## The rules `@scope` checks

`@scope` checks three rules when it expands. If code breaks a rule, the error comes at compile time.

```mermaid
flowchart TD
    M["@scope arn begin … end"] --> R1{"is the TOKEN used anywhere<br/>other than as borrow!'s<br/>first argument?"}
    R1 -- yes --> E1["error: the token leaves the block"]
    R1 -- no --> R2{"is there a borrow! inside a<br/>for / while / comprehension /<br/>closure / do in this block?"}
    R2 -- yes --> E2["error: a borrow in a loop<br/>uses memory on every iteration"]
    R2 -- no --> R3{"does the block return a borrowed<br/>HANDLE, or end with one as its value?"}
    R3 -- yes --> E3["error: the handle would point<br/>at memory the arena took back"]
    R3 -- no --> OK["expand"]
```

The third rule applies to the handle itself as a value. You can return a value computed from a handle, for example `return sum(A)`. You can pass a handle down to other functions.

### The rules you must keep yourself

The checks read the source of the block. Keep these three rules yourself:

| rule | why the macro cannot see it |
|---|---|
| Keep each handle in its block. Do not store it in a field or a global, and do not capture it in a closure that lives longer than the block. | The macro tracks the token. A handle is an ordinary local variable. |
| Do not borrow in a loop that another macro makes (for example `@turbo` or `@nloops`). | The macro reads the body before other macros expand. There, such a loop is a macro call, not a `for`. |
| In a recursive routine, remember that each level holds its own borrows at the same time. | Recursion is not visible in the source of one block. |

To test the first rule, use `@fenced_scope`:

- Each borrow gets its own memory pages from `mmap`, with a `PROT_NONE` guard page after them.
- A use of a handle after its block ends stops the program at that line.
- It costs about one thousand times as much as a normal borrow. Add it to the source of the routine that you are testing, one block at a time.

## `@scope` or `@leafscope`

**Use `@leafscope` in a function that inlines a SIMD kernel. Use `@scope` everywhere else.**

`@scope` puts its body in `try`/`finally`. So the arena takes the memory back on all three exit paths:

1. The block runs to its end.
2. The block returns early.
3. The block throws an error.

The `try`/`finally` handler costs nothing in a routine that only dispatches. In a function that inlines a SIMD kernel with many live vectors, the handler makes LLVM keep fewer values in registers for the whole function.

Measured on Zen 3, where the SIMD leaf holds 18 live vectors and the CPU has 16 vector registers:

| | vector spills in `_trsm_rl_fused_drv!` | `trsmR@100` | `trsmR@128` |
|---|---|---|---|
| `@scope` (with handler) | **172** | 0.746 | 0.708 |
| `@leafscope` | **113** | 1.035 | 0.973 |

The AVX-512 machines have fourteen spare vector registers, so the handler did not change their results.

```mermaid
flowchart TD
    Q{"does this function inline<br/>a SIMD kernel?"} -- no --> S["@scope<br/>takes memory back on all<br/>three exit paths"]
    Q -- yes --> L["@leafscope<br/>no exception handler"]
    L --> N["needs a @scope somewhere<br/>ABOVE it in the call chain"]
```

`@leafscope` covers the first two exit paths itself. It changes each `return` in the block so that the return first gives the memory back. It skips a `return` that belongs to a closure or a `do` block inside it.

For a thrown error, the `@scope` above it gives the memory back. That works because each block sets the position back to an exact recorded value. This is why a `@leafscope` needs a `@scope` above it.

**A missing `@scope` above a `@leafscope` costs more than leaked bytes.** A thrown error leaves `depth` above zero, and a threaded `gemm!` refuses to run while `depth` is above zero (see [Threads](#Threads) below). That thread would then stop threading for the rest of the program.

## Fast-path checks on borrowed operands

**To check whether an operand can take a fast path, use `_strided1(A)` for a matrix and `_dense1(x)` for a vector** (`src/ptrmat.jl`).

- For an `Array` or a `SubArray`, these give the same answer as `isa StridedMatrix` / `isa StridedVector`, and they fold to the same constant check.
- They also accept `PtrMatrix` and `PtrVector`, which are outside Julia's closed `StridedMatrix` and `StridedVector` unions.
- `test/fastpath_lint.jl` fails the test suite on a new bare `isa StridedVector && stride(x, 1) == 1` gate.

## Costs and properties

- **First call at a new largest size:** the routine allocates, because the arena grows. From the second call it allocates 0 bytes.
- **Two borrows in one block never overlap.** Each borrow is its own range, so a routine cannot write over its own scratch.
- **Each borrow has an exact shape.** Its leading dimension is the value that the call asks for, on every call, whatever earlier calls asked for.

## Reserving and releasing scratch

A routine allocates only when its scratch has to grow. To keep that out of a time-critical or
memory-limited section, grow the scratch before the section starts. Three functions do this for the
arena and for every other workspace together:

| function | what it does |
|---|---|
| `PureBLAS.scratch_bytes()` | returns the bytes of scratch that PureBLAS holds now |
| `PureBLAS.reserve!(f)` | calls `f()` until a call leaves the scratch unchanged, then returns `scratch_bytes()` |
| `PureBLAS.release!()` | gives the scratch back; `scratch_bytes()` is then 0 |

```julia
A0 = rand(500, 500); A = similar(A0); ipiv = zeros(Int, 500)
lu!() = (copyto!(A, A0); PureBLAS.getrf!(A, ipiv))   # the call to reserve for, on sample data

PureBLAS.release!()                 # start from empty scratch, so the number is for this call alone
bytes = PureBLAS.reserve!(lu!)      # how much scratch `getrf!` needs at this size
lu!()                               # allocates nothing, and so does every later call of this size
```

How to use them:

1. Write `f` so that it makes the calls of the section, on operands of the same sizes, strides and
   element type, with the same options. Sample values are enough, unless the routine's path depends
   on the values.
2. `f` runs more than once. If a routine overwrites an operand, `f` must restore it first, as
   `copyto!(A, A0)` does above.
3. Set the thread count (`PureBLAS.set_num_threads`) before you reserve. The pool workers have
   scratch of their own, and `f` is what makes them grow it.
4. Reserve in the task that will make the calls. Some workspaces belong to the task, so another task
   must reserve for itself.
5. Scratch that belongs to a thread is reserved on the thread that `f` ran on. The main task and an
   `@async` task stay on their thread. A `Threads.@spawn` task can move to another thread, and its
   first call there can allocate.
6. Call `release!` and `scratch_bytes` only when no PureBLAS call is running on any task.

The number is the size of the buffers. It does not count the small objects that hold them, and it
does not count workspaces of other tasks, which are freed when those tasks are collected.

## Threads

There is one arena per THREAD (`_ARENA` is a `Base.OncePerThread`), and that is safe only because of
the three facts in the next paragraph.

**The threaded driver is pinned to its thread for the join.** The join in `_gemm_threaded!` yields,
and a yielded task usually resumes on a DIFFERENT thread. A routine that entered holding thread `t1`'s borrow would then finish on `t3` while `t1`'s arena
was free for any other task to claim the same bytes. So the driver sets `Task.sticky` for the join and
restores it after; Base requeues a sticky task on its own thread. That join is the only task-switch
point inside a scope besides the driver's `_pool_barrier` waits (`test/yield_lint.jl`; no chunk holds a
scope across a barrier), and the claim is ONE for the whole process — shared by the Float64, Float32,
ComplexF64 and ComplexF32 pools — so at most one task in the process is ever suspended mid-scope. Any
other task scheduled onto the pinned thread during the yield opens a scope ABOVE the driver's live
offset, cannot itself be suspended (its own threaded call, of any element type, loses the claim and runs
serial), and rewinds to exactly the driver's state before the driver resumes — the bump stack stays
LIFO. The full argument is the threading note in `src/arena.jl`.

### Workspaces that are NOT the arena

The pools that are not scopes — `_LU_PAD`, `_QR_WS`, the SVD / eigen / tridiagonal pools, the symm
materialize twin — are keyed on the TASK (`Base.OncePerTask`), not the thread, for the same migration
reason.

**The cost is a one-off per task, not a tax per call.** A brand-new task touches those pools cold and
allocates its own copies; under thread ownership it inherited whatever its thread already held. The
second call in the same task allocates nothing. A program that spawns many
short-lived tasks each doing one large factorization pays this repeatedly; one that reuses a task pool
pays it once per worker.

Lookup cost is ~14.7 ns per task-keyed fetch against ~1.51 ns per thread-keyed one. That is why the
hot small-op owners (`_TRMM_BPF`, the trsv reciprocal caches, the serial `_SYMM_SCR`) stayed
thread-keyed: they are provably never live across a threaded call, and `test/perthread_lint.jl` holds
each of those claims in a reviewed baseline.
