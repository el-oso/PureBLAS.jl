# SME (Scalable Matrix Extension) Float64 GEMM kernel for Apple Silicon.
#
# WHY THIS EXISTS. On Apple Silicon the unit that does fast FP64 matrix work is SME, not NEON.
# `fmopa za.d` is an 8x8 FP64 outer product — 64 FMAs, 128 flops, in one instruction — against
# NEON's 16 flops/cycle. Measured on an M6: NEON FP64 roofline 60.4 GFLOP/s, OpenBLAS 66 (i.e.
# already at that roofline), this kernel 549. The gap is a different execution unit, not tuning.
#
# The kernel is LLVM IR through `Base.llvmcall`, not inline assembly. Two structural rules make
# that work in a live Julia session:
#
#   1. `entry` is a trivial wrapper and the real body is a `noinline` sibling. `emit_llvmcall`
#      marks the llvmcall function `AlwaysInline`, and `AlwaysInlinerPass` does not consult
#      `AArch64TTIImpl::areInlineCompatible` — the check that otherwise refuses to merge a
#      streaming function into a non-streaming caller. Without the sibling the body is inlined
#      into ordinary Julia code, loses `aarch64_pstate_sm_body`, and executes z-register
#      instructions with PSTATE.SM = 0 (SIGILL).
#   2. `aarch64_inout_za` plus explicit `za.enable`/`za.disable`, NOT `aarch64_new_za`. The latter
#      emits prologue calls to the Arm SME ABI routines (`__arm_tpidr2_save` and friends), which
#      live as private-external symbols inside `libclang_rt.osx.a` and are exported by no system
#      dylib, so the JIT cannot resolve them.
#      A CONSEQUENCE FOR A NON-JULIA HOST: no kernel reads `TPIDR2_EL0`, so the lazy-save protocol
#      of the SME ABI is not honored. A host that keeps ZA live across a call into `libpureblas`
#      finds ZA off and its contents gone when the call returns. Inside a Julia process nothing
#      else owns ZA.
#
# Target features are `+sme,+sme2,+sme-f64f64` and deliberately NOT `+sve`: with `+sve` LLVM uses
# SVE for ordinary operations OUTSIDE streaming mode, and this hardware has no non-streaming SVE.
#
# SAFETY. A kernel must be a leaf — no allocation, yield, or throw inside the streaming region.
# The garbage collector is not a hazard: Julia parks threads by guard-page polling and a leaf
# kernel never polls, so a collection waits out the call in flight (measured: a full collection
# took 3.3 ms against a 225 ms kernel loop) rather than landing inside one. Verified over 82,442
# calls under a continuous allocate-and-collect storm with every value exact.

# WHERE THIS CODE BELONGS. This file is the one place hand-written LLVM IR lives in PureBLAS —
# roughly 100 lines of it, emitted by Julia functions that interpolate the detected tile geometry,
# so changing `_SME_LANES` changes the kernel. Everything else about SME is two detection constants
# in `cpuinfo.jl`, one dispatch line in `gemm.jl`, and one `__init__` hook in `lbt.jl`.
#
# The long-term aim is to find every extension and kernel this hardware needs, then upstream the lot
# to SIMD.jl — which already generates LLVM IR itself (49 `llvmcall` sites and a whole
# `LLVM_intrinsics.jl`), so generated IR is not the obstacle. The obstacle is a TYPE:
# `<vscale x 2 x double>` is a SCALABLE vector with no Julia representation, while `Vec{N,T}` is
# fixed-width by construction. Hosting this needs a new type concept, not a new function.
# That work can come LATER: no scalable type crosses the Julia boundary here — every entry point
# takes `Ptr` and `Int` — so these kernels are shippable exactly as they stand.
#
# A package extension was evaluated and REJECTED. It works mechanically: a package may appear in
# both `[deps]` and `[weakdeps]`, and the extension fires when the user loads the trigger — verified,
# including that it does NOT fire when the trigger merely arrives as a transitive dependency. It is
# wrong here because the `--trim` build does not load extensions, so `libpureblas.so` (Mode 1, the
# C-host drop-in) would silently lose SME and fall back to NEON. Mode 1 needs the matrix unit, so
# the kernel stays in `src/`.

# ZA holds the C tile as four 8x8 FP64 tiles:
#     za0 = rows 0-7,  cols 0-7      za1 = rows 0-7,  cols 8-15
#     za2 = rows 8-15, cols 0-7      za3 = rows 8-15, cols 8-15
# so the register tile is _SME_MR x _SME_NR. Four tiles is enough to saturate issue at one
# `fmopa` per cycle (measured 546 of a 549 ceiling in context), so the remaining four ZA tiles
# would buy panel traffic, not compute.
# Geometry falls back to the 8-lane shape on machines that report nothing, so the IR strings
# still build there. They are never executed: every entry point is gated on `_SME_F64`.
const _SME_L = (_SME_F64 && _SME_LANES > 0) ? _SME_LANES : 8
const _SME_MR = 2 * _SME_L
const _SME_NR = 2 * _SME_L

# Float32 register-tile geometry, from the same 2x2 arrangement of ZA tiles. A 32-bit tile is
# `svl/4` square where a 64-bit tile is `svl/8`, so MR and NR are TWICE the Float64 values on the
# same hardware and one register tile covers four times the area.
#
# The fallback mirrors `_SME_L`'s and exists for the same reason: off SME these bodies still build,
# and are never executed because every entry point is gated on `_SME_F32`.
const _SME_L32 = (_SME_F32 && _SME_LANES_F32 > 0) ? _SME_LANES_F32 : 16
const _SME_MR32 = 2 * _SME_L32
const _SME_NR32 = 2 * _SME_L32

# Register-tile geometry by element type. Every branch is a compile-time constant, so a
# `T`-dispatched read const-folds and the packers below carry no runtime geometry lookup.
@inline _sme_mr(::Type{Float64}) = _SME_MR
@inline _sme_nr(::Type{Float64}) = _SME_NR
@inline _sme_lanes_of(::Type{Float64}) = _SME_L
@inline _sme_mr(::Type{Float32}) = _SME_MR32
@inline _sme_nr(::Type{Float32}) = _SME_NR32
@inline _sme_lanes_of(::Type{Float32}) = _SME_L32

# ── Element descriptor for the IR generators ───────────────────────────────────────────────────
# ONE EMITTER SERVES BOTH PRECISIONS, because the macrokernel's shape carries measured properties
# that must not drift between them: the edge-tile bodies deliberately share no common tail, and an
# optimizer that merges them into one block of predicate phis costs 5x on EVERY tile. A second copy
# of the emitter would let that property hold on one precision and lapse on the other.
#
# `v` IS NOT THE LANE COUNT. It is LLVM's `nxv<v>` minimum element count — the element count of a
# 128-bit vector, so 2 for `double` and 4 for `float` — and it is fixed by the type. The LANE COUNT
# is `svl / sizeof(T)`, it comes from the hardware, and it is what sets the ZA tile dimension.
# Substituting one for the other emits IR that fails to legalize ("do not know how to split this
# operator's operand").
#
# ZA is `svl` x `svl` BYTES, so Float32 gets FOUR tiles of 16x16 where Float64 gets eight of 8x8 at
# svl = 64: one `fmopa za.s` is 256 FMAs against `fmopa za.d`'s 64. Four times the work per
# instruction, not two, because the outer product is a square and lanes scale only its side.
function _sme_eltype(::Type{T}, L::Int) where {T}
    sz = sizeof(T)
    v = 16 ÷ sz
    ty = T === Float64 ? "double" : "float"
    nx = "nxv$(v)f$(8 * sz)"
    # The ZA load/store width letter: `ld1d`/`st1d` move 64-bit elements, `ld1w`/`st1w` 32-bit.
    sfx = T === Float64 ? "d" : "w"
    # `+sme-f64f64` is the Float64 EXTENSION and must NOT appear for Float32, whose outer product is
    # base SME. `+sve` is absent from both deliberately: with it LLVM uses SVE for ordinary work
    # OUTSIDE streaming mode, and this hardware has no non-streaming SVE.
    feats = T === Float64 ? "+sme,+sme2,+sme-f64f64" : "+sme,+sme2"
    return (
        ty = ty, v = v, nx = nx, sfx = sfx, bytes = sz, feats = feats,
        L = L, MR = 2L, NR = 2L,
        pred = "<vscale x $v x i1>", vec = "<vscale x $v x $ty>",
        wl = "llvm.aarch64.sve.whilelt.nxv$(v)i1.i64",
        ld1 = "llvm.aarch64.sve.ld1.$nx",
    )
end

# (ZA tile, slice, C column, C row offset) for each vertical slice of the C register tile.
# VERTICAL slices, not horizontal: a vertical slice is one column over all `L` rows, which is
# exactly the contiguous run a column-major C holds. The 2x2 tile arrangement puts columns below
# `L` in tiles 0/2 and the rest in 1/3, rows below `L` in 0/1 and the rest in 2/3.
function _sme_c_slots(L::Int)
    slots = Tuple{Int, Int, Int, Int}[]
    for jj in 0:(L - 1)
        push!(slots, (0, jj, jj, 0))
        push!(slots, (2, jj, jj, L))
        push!(slots, (1, jj, jj + L, 0))
        push!(slots, (3, jj, jj + L, L))
    end
    return slots
end

_sme_attrs(T) = """
attributes #0 = { noinline "aarch64_inout_za" "aarch64_pstate_sm_body"
  "target-features"="$(T.feats)" }
"""

_sme_decls(T) = """
declare void @llvm.aarch64.sme.zero(i32)
declare void @llvm.aarch64.sme.za.enable()
declare void @llvm.aarch64.sme.za.disable()
declare void @llvm.aarch64.sme.mopa.$(T.nx)(i32, $(T.pred), $(T.pred), $(T.vec), $(T.vec))
declare void @llvm.aarch64.sme.mops.$(T.nx)(i32, $(T.pred), $(T.pred), $(T.vec), $(T.vec))
declare void @llvm.aarch64.sme.ld1$(T.sfx).vert($(T.pred), ptr, i32, i32)
declare void @llvm.aarch64.sme.st1$(T.sfx).vert($(T.pred), ptr, i32, i32)
declare void @llvm.aarch64.sme.ld1$(T.sfx).horiz($(T.pred), ptr, i32, i32)
declare void @llvm.aarch64.sme.st1$(T.sfx).horiz($(T.pred), ptr, i32, i32)
declare $(T.pred) @$(T.wl)(i64, i64)
declare $(T.vec) @$(T.ld1)($(T.pred), ptr)
"""

const _SME_T64 = _sme_eltype(Float64, _SME_L)
const _SME_T32 = _sme_eltype(Float32, _SME_L32)
const _SME_ATTRS = _sme_attrs(_SME_T64)
const _SME_DECLS = _sme_decls(_SME_T64)

# ── Macrokernel ────────────────────────────────────────────────────────────────────────────────
# The panel loops live INSIDE the streaming region, so streaming mode is entered once per
# macrokernel call rather than once per register tile.
#
# C is pre-offset by the caller to the (ic, jc) corner; tile (ip, jp) writes
# C + (ip*MR + jp*NR*ldc) and reads Ap + ip*kce*MR, Bp + jp*kce*NR.
#
# beta == 0 zeroes ZA; otherwise C is PRELOADED into ZA and the `fmopa`s accumulate on top, so
# the epilogue is a plain store with no read-modify-write. Same instruction count either way.
#
# RAGGED EDGES ARE PREDICATES, NOT COPIES. The last row tile holds `mrem` live rows and the last
# column tile `nrem` live columns (each 1..MR/NR; a whole tile when the block divides). A C slice
# is one column of a tile over 8 rows, so a row remainder is a lane predicate on the slice and a
# column remainder is an all-false predicate on the slices past it: a predicated `st1d` writes
# only the live rows of a live column and nothing else, and a predicated `ld1d` zeroes the dead
# lanes. The A loads of the last row tile carry the same row predicate and the B loads of the last
# column tile the column predicate, so an operand read IN PLACE never touches a row or column past
# its block, and a panel's padding is never read.
# `sub` subtracts the product instead of adding it (`fmops`), which is `alpha == -1` without a
# scaled operand.
function _sme_macro_ir(overwrite::Bool, T, sub::Bool = false)
    slots = _sme_c_slots(T.L)
    L = T.L
    io = IOBuffer()
    print(io, _sme_decls(T))
    # The four operand strides are RUNTIME arguments, which is what lets the kernel read an operand
    # IN PLACE instead of from a packed panel — a packed panel and a column-major operand differ in
    # nothing else (see `_sme_pack_A!`'s layout and `_sme_unpacked_a`). Making them dynamic costs
    # nothing: LLVM strength-reduces both loops to add chains either way, measured 0.994-1.018
    # against the constant-stride form at n=64..1024 with bit-identical output.
    args = "ptr %c, i64 %ldc, ptr %ap, ptr %bp, i64 %nip, i64 %njp, i64 %kce, " *
        "i64 %aip, i64 %aks, i64 %bjp, i64 %bks, i64 %mrem, i64 %nrem"
    mopa(t, a, b, s) = "  call void @llvm.aarch64.sme.$(sub ? "mops" : "mopa").$(T.nx)(i32 $t, $(T.pred) splat (i1 true), " *
        "$(T.pred) splat (i1 true), $(T.vec) %va$a$s, $(T.vec) %vb$b$s)"
    # Every C slice of a whole tile, unrolled under the constant all-true predicate.
    whole = function (op, s)
        tag = op == "ld1$(T.sfx)" ? "l" : "s"
        for (n, (tile, sl, col, row)) in enumerate(slots)
            println(io, "  %$(tag)o$s$n = mul nsw i64 %ldc, $col")
            println(io, "  %$(tag)p$s$n = getelementptr inbounds $(T.ty), ptr %ci, i64 %$(tag)o$s$n")
            println(io, "  %$(tag)q$s$n = getelementptr inbounds $(T.ty), ptr %$(tag)p$s$n, i64 $row")
            println(io, "  call void @llvm.aarch64.sme.$op.vert($(T.pred) splat (i1 true), ptr %$(tag)q$s$n, i32 $tile, i32 $sl)")
        end
        return
    end
    # The live C slices of an edge tile: a loop over the live columns with a register slice index,
    # rows under `%prlo`/`%prhi`. Columns below L live in tiles 0/2, the rest in tiles 1/3.
    # Entered from `pre` by a plain branch; leaves to `next`.
    live = function (op, t, pre, next)
        return print(
            io, """
              %nlo$t = icmp slt i64 %cols, $L
              %clo$t = select i1 %nlo$t, i64 %cols, i64 $L
              br label %$(t)lo

            $(t)lo:
              %j$(t)lo = phi i64 [ 0, %$pre ], [ %j$(t)lon, %$(t)lo ]
              %o$(t)lo = mul nsw i64 %j$(t)lo, %ldc
              %p$(t)lo = getelementptr inbounds $(T.ty), ptr %ci, i64 %o$(t)lo
              %q$(t)lo = getelementptr inbounds $(T.ty), ptr %p$(t)lo, i64 $L
              %s$(t)lo = trunc i64 %j$(t)lo to i32
              call void @llvm.aarch64.sme.$op.vert($(T.pred) %prlo, ptr %p$(t)lo, i32 0, i32 %s$(t)lo)
              call void @llvm.aarch64.sme.$op.vert($(T.pred) %prhi, ptr %q$(t)lo, i32 2, i32 %s$(t)lo)
              %j$(t)lon = add nuw nsw i64 %j$(t)lo, 1
              %d$(t)lo = icmp slt i64 %j$(t)lon, %clo$t
              br i1 %d$(t)lo, label %$(t)lo, label %$(t)mid

            $(t)mid:
              %any$(t)hi = icmp sgt i64 %cols, $L
              br i1 %any$(t)hi, label %$(t)hi, label %$next

            $(t)hi:
              %j$(t)hi = phi i64 [ $L, %$(t)mid ], [ %j$(t)hin, %$(t)hi ]
              %o$(t)hi = mul nsw i64 %j$(t)hi, %ldc
              %p$(t)hi = getelementptr inbounds $(T.ty), ptr %ci, i64 %o$(t)hi
              %q$(t)hi = getelementptr inbounds $(T.ty), ptr %p$(t)hi, i64 $L
              %r$(t)hi = sub nsw i64 %j$(t)hi, $L
              %s$(t)hi = trunc i64 %r$(t)hi to i32
              call void @llvm.aarch64.sme.$op.vert($(T.pred) %prlo, ptr %p$(t)hi, i32 1, i32 %s$(t)hi)
              call void @llvm.aarch64.sme.$op.vert($(T.pred) %prhi, ptr %q$(t)hi, i32 3, i32 %s$(t)hi)
              %j$(t)hin = add nuw nsw i64 %j$(t)hi, 1
              %d$(t)hi = icmp slt i64 %j$(t)hin, %cols
              br i1 %d$(t)hi, label %$(t)hi, label %$next

            """
        )
    end
    # Emits the k-loop of body `s`, continuing the block `from` (already open).
    kloop = function (s, pred, from)
        print(
            io, """
              %kpos$s = icmp sgt i64 %kce, 0
              br i1 %kpos$s, label %kloop_$s, label %tstore_$s

            kloop_$s:
              %kk$s = phi i64 [ 0, %$from ], [ %kkn$s, %kloop_$s ]
              %aoff$s = mul nsw i64 %kk$s, %aks
              %boff$s = mul nsw i64 %kk$s, %bks
              %pa0$s = getelementptr inbounds $(T.ty), ptr %api, i64 %aoff$s
              %pa1$s = getelementptr inbounds $(T.ty), ptr %pa0$s, i64 $L
              %pb0$s = getelementptr inbounds $(T.ty), ptr %bpj, i64 %boff$s
              %pb1$s = getelementptr inbounds $(T.ty), ptr %pb0$s, i64 $L
            """
        )
        if pred
            println(io, "  %va0$s = call $(T.vec) @$(T.ld1)($(T.pred) %prlo, ptr %pa0$s)")
            println(io, "  %va1$s = call $(T.vec) @$(T.ld1)($(T.pred) %prhi, ptr %pa1$s)")
            write(io, "  %vb0$s = call $(T.vec) @$(T.ld1)($(T.pred) %pclo, ptr %pb0$s)", '\n')
            write(io, "  %vb1$s = call $(T.vec) @$(T.ld1)($(T.pred) %pchi, ptr %pb1$s)", '\n')
        else
            println(io, "  %va0$s = load $(T.vec), ptr %pa0$s, align $(T.bytes)")
            println(io, "  %va1$s = load $(T.vec), ptr %pa1$s, align $(T.bytes)")
            println(io, "  %vb0$s = load $(T.vec), ptr %pb0$s, align $(T.bytes)")
            println(io, "  %vb1$s = load $(T.vec), ptr %pb1$s, align $(T.bytes)")
        end
        println(io, mopa(0, 0, 0, s))
        println(io, mopa(1, 0, 1, s))
        println(io, mopa(2, 1, 0, s))
        println(io, mopa(3, 1, 1, s))
        return print(
            io, """
              %kkn$s = add nuw nsw i64 %kk$s, 1
              %kdone$s = icmp eq i64 %kkn$s, %kce
              br i1 %kdone$s, label %tstore_$s, label %kloop_$s

            tstore_$s:
            """
        )
    end
    print(
        io, """
        define void @entry($args) {
          call void @macro($args)
          ret void
        }

        define internal void @macro($args) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %ldcnr = mul nsw i64 %ldc, $(T.NR)
          %anyi = icmp sgt i64 %nip, 0
          %anyj = icmp sgt i64 %njp, 0
          %go = and i1 %anyi, %anyj
          br i1 %go, label %jploop, label %done

        jploop:
          %jp = phi i64 [ 0, %entry ], [ %jpn, %jpend ]
          %jpn = add nuw nsw i64 %jp, 1
          %lastj = icmp eq i64 %jpn, %njp
          %cols = select i1 %lastj, i64 %nrem, i64 $(T.NR)
          %jrag = icmp ne i64 %cols, $(T.NR)
          %bo = mul nsw i64 %jp, %bjp
          %bpj = getelementptr inbounds $(T.ty), ptr %bp, i64 %bo
          %co = mul nsw i64 %jp, %ldcnr
          %cj = getelementptr inbounds $(T.ty), ptr %c, i64 %co
          br label %iploop

        iploop:
          %ip = phi i64 [ 0, %jploop ], [ %ipn, %ipend ]
          %ipn = add nuw nsw i64 %ip, 1
          %lasti = icmp eq i64 %ipn, %nip
          %rows = select i1 %lasti, i64 %mrem, i64 $(T.MR)
          %irag = icmp ne i64 %rows, $(T.MR)
          %edge = or i1 %irag, %jrag
          %ao = mul nsw i64 %ip, %aip
          %api = getelementptr inbounds $(T.ty), ptr %ap, i64 %ao
          %cio = mul nsw i64 %ip, $(T.MR)
          %ci = getelementptr inbounds $(T.ty), ptr %cj, i64 %cio
          br i1 %edge, label %tile_e, label %tile_f

        tile_f:
        """
    )
    # A WHOLE tile: the instruction stream of a kernel with no edge support at all.
    if overwrite
        println(io, "  call void @llvm.aarch64.sme.zero(i32 255)")
    else
        whole("ld1$(T.sfx)", "f")
    end
    kloop("f", false, "tile_f")
    whole("st1$(T.sfx)", "f")
    println(io, "  br label %ipend\n")
    # An EDGE tile. Four predicates are live across its k-loop (rows and columns, each in two
    # halves); the live-column loops add none, so nothing spills, and give the two bodies no
    # common tail for
    # the optimizer to merge into one block of predicate phis — which is what a shared epilogue
    # with one predicate per slice does, and it costs 5x on EVERY tile.
    println(io, "tile_e:")
    println(io, "  %prlo = call $(T.pred) @$(T.wl)(i64 0, i64 %rows)")
    println(io, "  %prhi = call $(T.pred) @$(T.wl)(i64 $L, i64 %rows)")
    write(io, "  %pclo = call $(T.pred) @$(T.wl)(i64 0, i64 %cols)", '\n')
    write(io, "  %pchi = call $(T.pred) @$(T.wl)(i64 $L, i64 %cols)", '\n')
    println(io, "  call void @llvm.aarch64.sme.zero(i32 255)")
    if overwrite
        println(io, "  br label %kdis_e\n")
    else
        live("ld1$(T.sfx)", "pl", "tile_e", "kdis_e")
    end
    println(io, "kdis_e:")
    kloop("e", true, "kdis_e")
    live("st1$(T.sfx)", "st", "tstore_e", "ipend")
    print(
        io, """
        ipend:
          br i1 %lasti, label %jpend, label %iploop

        jpend:
          br i1 %lastj, label %done, label %jploop

        done:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }
        """
    )
    print(io, _sme_attrs(T))
    return String(take!(io))
end

const _SME_MACRO_ACC = _sme_macro_ir(false, _SME_T64)
const _SME_MACRO_OVER = _sme_macro_ir(true, _SME_T64)
const _SME_MACRO_ACC_SUB = _sme_macro_ir(false, _SME_T64, true)
const _SME_MACRO_OVER_SUB = _sme_macro_ir(true, _SME_T64, true)
const _SME_MACRO32_ACC = _sme_macro_ir(false, _SME_T32)
const _SME_MACRO32_OVER = _sme_macro_ir(true, _SME_T32)

# `aip`/`bjp` step one panel-row / panel-column block; `aks`/`bks` step one depth position. A PACKED
# panel and an operand read IN PLACE differ only in these four numbers — see `_sme_panel_strides`.
# `mrem`/`nrem` are the live rows/columns of the LAST row/column tile, 1..MR and 1..NR.
@inline function _sme_macro!(
        C::Ptr{Float64}, ldc::Int, Ap::Ptr{Float64}, Bp::Ptr{Float64},
        nip::Int, njp::Int, kce::Int, aip::Int, aks::Int, bjp::Int, bks::Int,
        mrem::Int, nrem::Int, overwrite::Bool, sub::Bool = false
    )
    T = Tuple{
        Ptr{Float64}, Int64, Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64,
        Int64, Int64, Int64, Int64, Int64, Int64,
    }
    if sub
        if overwrite
            Base.llvmcall(
                (_SME_MACRO_OVER_SUB, "entry"), Cvoid, T,
                C, Int64(ldc), Ap, Bp, Int64(nip), Int64(njp), Int64(kce),
                Int64(aip), Int64(aks), Int64(bjp), Int64(bks), Int64(mrem), Int64(nrem)
            )
        else
            Base.llvmcall(
                (_SME_MACRO_ACC_SUB, "entry"), Cvoid, T,
                C, Int64(ldc), Ap, Bp, Int64(nip), Int64(njp), Int64(kce),
                Int64(aip), Int64(aks), Int64(bjp), Int64(bks), Int64(mrem), Int64(nrem)
            )
        end
    elseif overwrite
        Base.llvmcall(
            (_SME_MACRO_OVER, "entry"), Cvoid, T,
            C, Int64(ldc), Ap, Bp, Int64(nip), Int64(njp), Int64(kce),
            Int64(aip), Int64(aks), Int64(bjp), Int64(bks), Int64(mrem), Int64(nrem)
        )
    else
        Base.llvmcall(
            (_SME_MACRO_ACC, "entry"), Cvoid, T,
            C, Int64(ldc), Ap, Bp, Int64(nip), Int64(njp), Int64(kce),
            Int64(aip), Int64(aks), Int64(bjp), Int64(bks), Int64(mrem), Int64(nrem)
        )
    end
    return nothing
end

# The Float32 macrokernel. Same arguments and same meaning as `_sme_macro!`, over a register tile
# twice as wide in each direction because a 32-bit ZA tile is twice the dimension of a 64-bit one.
@inline function _sme_macro32!(
        C::Ptr{Float32}, ldc::Int, Ap::Ptr{Float32}, Bp::Ptr{Float32},
        nip::Int, njp::Int, kce::Int, aip::Int, aks::Int, bjp::Int, bks::Int,
        mrem::Int, nrem::Int, overwrite::Bool
    )
    T = Tuple{
        Ptr{Float32}, Int64, Ptr{Float32}, Ptr{Float32}, Int64, Int64, Int64,
        Int64, Int64, Int64, Int64, Int64, Int64,
    }
    if overwrite
        Base.llvmcall(
            (_SME_MACRO32_OVER, "entry"), Cvoid, T,
            C, Int64(ldc), Ap, Bp, Int64(nip), Int64(njp), Int64(kce),
            Int64(aip), Int64(aks), Int64(bjp), Int64(bks), Int64(mrem), Int64(nrem)
        )
    else
        Base.llvmcall(
            (_SME_MACRO32_ACC, "entry"), Cvoid, T,
            C, Int64(ldc), Ap, Bp, Int64(nip), Int64(njp), Int64(kce),
            Int64(aip), Int64(aks), Int64(bjp), Int64(bks), Int64(mrem), Int64(nrem)
        )
    end
    return nothing
end

# Strides for a PACKED panel of `kpad` depth positions: a row block is `kpad*MR` apart, a depth
# position `MR` apart. The unpacked forms are in `_sme_panel_strides`.
@inline _sme_packed_a_strides(kpad::Int) = (kpad * _SME_MR, _SME_MR)
@inline _sme_packed_b_strides(kpad::Int) = (kpad * _SME_NR, _SME_NR)

# ── B packing by ZA transpose ──────────────────────────────────────────────────────────────────
# The kernel wants _SME_NR contiguous B values per k-step, i.e. a ROW of a column-major B. A ZA
# tile supplies that directly: load L columns as VERTICAL slices, store L rows as HORIZONTAL
# slices, and the tile has transposed an LxL block with no scalar access at all. Measured 80 GB/s
# against 33 for an explicit-vector transpose and 25 for the scalar one.
#
# Pointers are pre-offset by the caller: `b` at B[pc, jc], `bp` at the panel base.
#   src(cb, pb, jj) = b  + (pb*L + (cb*L + jj)*ldb)
#   dst(cb, pb, i)  = bp + ((cb>>1)*kpad*NR + (pb*L + i)*NR + (cb&1)*L)
#
# The panel is `kpad` deep and `ncb*L` wide, both whole LxL blocks; the operand underneath is only
# `kce` deep and `nce` wide. The ragged remainder is handled by the LOADS: a depth block past
# `kce` loads under a `whilelt` lane predicate and a column past `nce` under an all-false one, so
# no load touches memory outside the operand and the dead lanes land in ZA as zeros. The stores
# then write whole horizontal slices as usual, so the panel's padding is zero-filled.
#
# `tri` keeps one triangle of the source and loads zero for the rest, by the same predicates: `e` is
# the block's first column minus its first row in the triangular matrix, `isup` selects the upper
# triangle and `strict` (0 or 1) drops the diagonal too. Column `c` of the block then keeps the
# depth positions below `c + e + 1 - strict` (upper) or from `c + e + strict` (lower).
function _sme_packb_ir(T, tri::Bool = false, at::Bool = false)
    L = T.L
    io = IOBuffer()
    print(io, _sme_decls(T))
    args = "ptr %bp, ptr %b, i64 %ldb, i64 %kpad, i64 %kce, i64 %nce, i64 %ncb" *
        (tri ? ", i64 %e, i64 %isup, i64 %strict" : "") * (at ? ", i64 %kstr" : "")
    print(
        io, """
        define void @entry($args) {
          call void @packb($args)
          ret void
        }

        define internal void @packb($args) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %up = icmp ne i64 $(tri ? "%isup" : "0"), 0
          %hiadd = sub nsw i64 1, $(tri ? "%strict" : "0")
          %kb = sdiv i64 %kpad, $L
          %anycb = icmp sgt i64 %ncb, 0
          %anykb = icmp sgt i64 %kb, 0
          %go = and i1 %anycb, %anykb
          br i1 %go, label %cbloop, label %done

        cbloop:
          %cb = phi i64 [ 0, %entry ], [ %cbnext, %cbend ]
          %jp = lshr i64 %cb, 1
          %jblk = and i64 %cb, 1
          %jpoff = mul nsw i64 %jp, $(at ? "%kstr" : "%kpad")
          %jpoffn = mul nsw i64 %jpoff, $(T.NR)
          %jbo = mul nsw i64 %jblk, $L
          %dstbase = add nsw i64 %jpoffn, %jbo
          %colbase = mul nsw i64 %cb, $L
          br label %pbloop

        pbloop:
          %pb = phi i64 [ 0, %cbloop ], [ %pbnext, %pbloop ]
          %p0 = mul nsw i64 %pb, $L
          %pk = call $(T.pred) @$(T.wl)(i64 %p0, i64 %kce)
        """
    )
    for jj in 0:(L - 1)
        println(io, "  %c$jj = add nsw i64 %colbase, $jj")
        println(io, "  %ck$jj = icmp slt i64 %c$jj, %nce")
        if tri
            write(io, "  %t$jj = add nsw i64 %c$jj, %e", '\n')
            write(io, "  %hr$jj = add nsw i64 %t$jj, %hiadd", '\n')
            write(io, "  %hc$jj = icmp slt i64 %hr$jj, %kce", '\n')
            write(io, "  %hu$jj = select i1 %hc$jj, i64 %hr$jj, i64 %kce", '\n')
            write(io, "  %hi$jj = select i1 %up, i64 %hu$jj, i64 %kce", '\n')
            write(io, "  %lr$jj = add nsw i64 %t$jj, %strict", '\n')
            write(io, "  %lo$jj = select i1 %up, i64 0, i64 %lr$jj", '\n')
            write(io, "  %ph$jj = call $(T.pred) @$(T.wl)(i64 %p0, i64 %hi$jj)", '\n')
            write(io, "  %pl$jj = call $(T.pred) @$(T.wl)(i64 %p0, i64 %lo$jj)", '\n')
            write(io, "  %pn$jj = xor $(T.pred) %pl$jj, splat (i1 true)", '\n')
            write(io, "  %pm$jj = and $(T.pred) %ph$jj, %pn$jj", '\n')
            write(io, "  %pg$jj = select i1 %ck$jj, $(T.pred) %pm$jj, $(T.pred) zeroinitializer", '\n')
        else
            println(io, "  %pg$jj = select i1 %ck$jj, $(T.pred) %pk, $(T.pred) zeroinitializer")
        end
        println(io, "  %cs$jj = mul nsw i64 %c$jj, %ldb")
        println(io, "  %so$jj = add nsw i64 %p0, %cs$jj")
        # Not `inbounds`: a dead column's address lies outside the operand and is never dereferenced.
        println(io, "  %sp$jj = getelementptr $(T.ty), ptr %b, i64 %so$jj")
        println(io, "  call void @llvm.aarch64.sme.ld1$(T.sfx).vert($(T.pred) %pg$jj, ptr %sp$jj, i32 0, i32 $jj)")
    end
    for i in 0:(L - 1)
        println(io, "  %r$i = add nsw i64 %p0, $i")
        println(io, "  %rn$i = mul nsw i64 %r$i, $(T.NR)")
        println(io, "  %do$i = add nsw i64 %dstbase, %rn$i")
        println(io, "  %dp$i = getelementptr inbounds $(T.ty), ptr %bp, i64 %do$i")
        println(io, "  call void @llvm.aarch64.sme.st1$(T.sfx).horiz($(T.pred) splat (i1 true), ptr %dp$i, i32 0, i32 $i)")
    end
    print(
        io, """
          %pbnext = add nuw nsw i64 %pb, 1
          %pbdone = icmp eq i64 %pbnext, %kb
          br i1 %pbdone, label %cbend, label %pbloop

        cbend:
          %cbnext = add nuw nsw i64 %cb, 1
          %cbdone = icmp eq i64 %cbnext, %ncb
          br i1 %cbdone, label %done, label %cbloop

        done:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }
        """
    )
    print(io, _sme_attrs(T))
    return String(take!(io))
end

const _SME_PACKB = _sme_packb_ir(_SME_T64)
const _SME_PACKB_TRI = _sme_packb_ir(_SME_T64, true)
const _SME_PACKB_AT = _sme_packb_ir(_SME_T64, false, true)
const _SME_PACKB32 = _sme_packb_ir(_SME_T32)

# `kpad` is the panel's depth (a whole number of L), `kce`/`nce` the operand's live depth and
# width, `ncb` the number of L-wide column blocks the panel holds.
@inline function _sme_packb!(
        bp::Ptr{Float64}, b::Ptr{Float64}, ldb::Int, kpad::Int, kce::Int, nce::Int, ncb::Int
    )
    Base.llvmcall(
        (_SME_PACKB, "entry"), Cvoid,
        Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64, Int64, Int64},
        bp, b, Int64(ldb), Int64(kpad), Int64(kce), Int64(nce), Int64(ncb)
    )
    return nothing
end

# `kpad` depth positions of a panel whose column tiles lie `kstr` depth positions apart: `bp` points
# at the first of them in the first column tile.
@inline function _sme_packb_at!(
        bp::Ptr{Float64}, b::Ptr{Float64}, ldb::Int, kpad::Int, kce::Int, nce::Int, ncb::Int, kstr::Int
    )
    Base.llvmcall(
        (_SME_PACKB_AT, "entry"), Cvoid,
        Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64, Int64, Int64, Int64},
        bp, b, Int64(ldb), Int64(kpad), Int64(kce), Int64(nce), Int64(ncb), Int64(kstr)
    )
    return nothing
end

# The B panel of a block of a triangular matrix whose first element `b` points at: the elements of
# its `upper` or lower triangle, without the diagonal when `strict`, and zero elsewhere. `e` is the
# block's first column minus its first row in that matrix.
@inline function _sme_packb_tri!(
        bp::Ptr{Float64}, b::Ptr{Float64}, ldb::Int, kpad::Int, kce::Int, nce::Int, ncb::Int,
        e::Int, upper::Bool, strict::Bool
    )
    Base.llvmcall(
        (_SME_PACKB_TRI, "entry"), Cvoid,
        Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64},
        bp, b, Int64(ldb), Int64(kpad), Int64(kce), Int64(nce), Int64(ncb),
        Int64(e), Int64(upper), Int64(strict)
    )
    return nothing
end

@inline function _sme_packb32!(
        bp::Ptr{Float32}, b::Ptr{Float32}, ldb::Int, kpad::Int, kce::Int, nce::Int, ncb::Int
    )
    Base.llvmcall(
        (_SME_PACKB32, "entry"), Cvoid,
        Tuple{Ptr{Float32}, Ptr{Float32}, Int64, Int64, Int64, Int64, Int64},
        bp, b, Int64(ldb), Int64(kpad), Int64(kce), Int64(nce), Int64(ncb)
    )
    return nothing
end

# ── A packing ──────────────────────────────────────────────────────────────────────────────────
# A panel: _SME_MR rows per k-step, k-major, so each k-step of a panel is _SME_MR CONTIGUOUS
# elements of one A column and the copy is a straight vector move. alpha is folded in here, as in
# the SIMD path, so no separate scaling pass touches C.
#
# Panel-outer, NOT k-outer: k-outer reads a column contiguously but scatters its writes across
# panels, and that measured 5x SLOWER (24 vs 120 GB/s) — the scattered stores cost far more than
# the strided loads save. Do not re-try it.
#
# Reading A in place instead of packing (giving the kernel an `lda` stride) was also measured and
# is much WORSE — 0.24x at n=4096 — because the panel is re-read once per column panel and the
# packed copy is what keeps it cache- and TLB-resident.
function _sme_pack_A!(
        Ap::Ptr{T}, A::Ptr{T}, lda::Int,
        ic::Int, pc::Int, mce::Int, kce::Int, kpad::Int, alpha::T
    ) where {T}
    MR = _sme_mr(T)
    sz = sizeof(T)
    np = cld(mce, MR)
    one_alpha = alpha == one(T)
    let pa = Ap
        @inbounds for ip in 0:(np - 1)
            base = ip * kpad * MR
            i0 = ip * MR
            full_rows = (i0 + MR) <= mce
            for p in 0:(kpad - 1)
                d = pa + (base + p * MR) * sz
                if p >= kce
                    for i in 0:(MR - 1)
                        unsafe_store!(d + i * sz, zero(T))
                    end
                elseif full_rows && one_alpha
                    s = A + (ic + i0 + (pc + p) * lda) * sz
                    for i in 0:(MR - 1)
                        unsafe_store!(d + i * sz, unsafe_load(s + i * sz))
                    end
                else
                    s = A + (ic + i0 + (pc + p) * lda) * sz
                    for i in 0:(MR - 1)
                        v = (i0 + i) < mce ? alpha * unsafe_load(s + i * sz) : zero(T)
                        unsafe_store!(d + i * sz, v)
                    end
                end
            end
        end
    end
    return nothing
end

# ── A packing in streaming mode ───────────────────────────────────────────────────────────────
# The same panel as the generic `_sme_pack_A!` above writes, moved by whole vectors inside one
# streaming region. A panel that the core has just written is slow to read from the matrix
# coprocessor, far beyond the cost of the copy, and scalar stores into a panel cost the same way.
# Measured on an Apple part with SME, one thread, left trmm with an upper triangle through the
# one-pass kernel, microseconds per call: the core packs the triangle and sets the zeros | this
# kernel packs and the core sets the zeros | this kernel packs the triangle (`:tri`):
#   n = 64  4.71 | 3.53 | 1.35,   n = 100  11.3 | 5.49 | 3.85,   n = 128  16.2 | 9.74 | 7.23,
#   n = 256  67.2 | 47.3 | 45.1.
# At n = 128 the pack of B takes 1.53 and the products alone 5.37.
#
# `a` is pre-offset to the block's first element. Row tile `ip` and depth `p` take `MR` contiguous
# elements of column `p`; the last row tile holds `mrem` live rows, loaded under a lane predicate
# so that no load reaches past the block and the dead lanes are zero. Depth positions from `kce`
# to `kpad` are set to zero.
#
# `mode`: `:plain` copies, `:scaled` multiplies every element by `alpha`, `:tri` keeps one triangle
# of the source and writes zero for the rest. For `:tri`, `off` is the block's first column minus
# its first row in the triangular matrix, `isup` selects the upper triangle and `strict` (0 or 1)
# drops the diagonal too. Lane `l` of row tile `ip` at depth `p` is `d = off + p - ip*MR` columns
# left of the diagonal, so the upper triangle keeps lanes below `d + 1 - strict` and the lower one
# lanes from `d + strict`.
function _sme_packa_ir(mode::Symbol, T)
    L = T.L
    io = IOBuffer()
    print(io, _sme_decls(T))
    args = "ptr %ap, ptr %a, i64 %lda, i64 %np, i64 %mrem, i64 %kce, i64 %kpad" *
        (mode === :scaled ? ", $(T.ty) %alpha" : mode === :tri ? ", i64 %off, i64 %isup, i64 %strict" : "")
    # Source and destination addresses of depth step `%k$s`.
    addr = s -> write(
        io, """
          %so$s = mul nsw i64 %k$s, %lda
          %s0$s = getelementptr inbounds $(T.ty), ptr %src, i64 %so$s
          %s1$s = getelementptr inbounds $(T.ty), ptr %s0$s, i64 $L
          %do$s = mul nsw i64 %k$s, $(T.MR)
          %d0$s = getelementptr inbounds $(T.ty), ptr %dst, i64 %do$s
          %d1$s = getelementptr inbounds $(T.ty), ptr %d0$s, i64 $L
        """
    )
    # Both vectors of one depth step: loaded whole or under `%plo$s`/`%phi$s`, then stored.
    move = function (s, pred)
        if pred
            write(io, "  %v0$s = call $(T.vec) @$(T.ld1)($(T.pred) %plo$s, ptr %s0$s)", '\n')
            write(io, "  %v1$s = call $(T.vec) @$(T.ld1)($(T.pred) %phi$s, ptr %s1$s)", '\n')
        else
            write(io, "  %v0$s = load $(T.vec), ptr %s0$s, align $(T.bytes)", '\n')
            write(io, "  %v1$s = load $(T.vec), ptr %s1$s, align $(T.bytes)", '\n')
        end
        if mode === :scaled
            write(io, "  %w0$s = fmul $(T.vec) %v0$s, %av", '\n')
            write(io, "  %w1$s = fmul $(T.vec) %v1$s, %av", '\n')
        end
        w = mode === :scaled ? "w" : "v"
        write(io, "  store $(T.vec) %$(w)0$s, ptr %d0$s, align $(T.bytes)", '\n')
        write(io, "  store $(T.vec) %$(w)1$s, ptr %d1$s, align $(T.bytes)", '\n')
        return
    end
    # The depth loop of one row tile, every step alike.
    body = function (s, pred, from)
        write(io, "loop_$s:", '\n')
        write(io, "  %k$s = phi i64 [ 0, %$from ], [ %kn$s, %loop_$s ]", '\n')
        addr(s)
        move(s, pred)
        return print(
            io, """
              %kn$s = add nuw nsw i64 %k$s, 1
              %kd$s = icmp eq i64 %kn$s, %kce
              br i1 %kd$s, label %zpre, label %loop_$s

            """
        )
    end
    print(
        io, """
        define void @entry($args) {
          call void @packa($args)
          ret void
        }

        define internal void @packa($args) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
        """
    )
    if mode === :scaled
        write(io, "  %ai = insertelement $(T.vec) poison, $(T.ty) %alpha, i64 0", '\n')
        write(io, "  %av = shufflevector $(T.vec) %ai, $(T.vec) poison, <vscale x $(T.v) x i32> zeroinitializer", '\n')
    elseif mode === :tri
        write(io, "  %up = icmp ne i64 %isup, 0", '\n')
        write(io, "  %hiadd = sub nsw i64 1, %strict", '\n')
    end
    print(
        io, """
          %aip = mul nsw i64 %kpad, $(T.MR)
          %go = icmp sgt i64 %np, 0
          br i1 %go, label %iploop, label %done

        iploop:
          %ip = phi i64 [ 0, %entry ], [ %ipn, %ipend ]
          %ipn = add nuw nsw i64 %ip, 1
          %lasti = icmp eq i64 %ipn, %np
          %rows = select i1 %lasti, i64 %mrem, i64 $(T.MR)
          %io = mul nsw i64 %ip, $(T.MR)
          %src = getelementptr inbounds $(T.ty), ptr %a, i64 %io
          %po = mul nsw i64 %ip, %aip
          %dst = getelementptr inbounds $(T.ty), ptr %ap, i64 %po
          %kpos = icmp sgt i64 %kce, 0
        """
    )
    if mode === :tri
        # One loop; a step whose kept lanes are the whole tile takes the plain loads.
        print(
            io, """
              %dz = sub nsw i64 %off, %io
              br i1 %kpos, label %loop_t, label %zpre

            loop_t:
              %kt = phi i64 [ 0, %iploop ], [ %knt, %tnext ]
              %dt = add nsw i64 %dz, %kt
              %hit = add nsw i64 %dt, %hiadd
              %hic = icmp slt i64 %hit, %rows
              %hiu = select i1 %hic, i64 %hit, i64 %rows
              %bt = select i1 %up, i64 %hiu, i64 %rows
              %lot = add nsw i64 %dt, %strict
              %at = select i1 %up, i64 0, i64 %lot
            """
        )
        addr("t")
        print(
            io, """
              %wa = icmp sle i64 %at, 0
              %wb = icmp sge i64 %bt, $(T.MR)
              %whole = and i1 %wa, %wb
              br i1 %whole, label %t_f, label %t_e

            t_f:
            """
        )
        move("t", false)
        print(
            io, """
              br label %tnext

            t_e:
              %pbl = call $(T.pred) @$(T.wl)(i64 0, i64 %bt)
              %pal = call $(T.pred) @$(T.wl)(i64 0, i64 %at)
              %nal = xor $(T.pred) %pal, splat (i1 true)
              %plox = and $(T.pred) %pbl, %nal
              %pbh = call $(T.pred) @$(T.wl)(i64 $L, i64 %bt)
              %pah = call $(T.pred) @$(T.wl)(i64 $L, i64 %at)
              %nah = xor $(T.pred) %pah, splat (i1 true)
              %phix = and $(T.pred) %pbh, %nah
              %v0x = call $(T.vec) @$(T.ld1)($(T.pred) %plox, ptr %s0t)
              %v1x = call $(T.vec) @$(T.ld1)($(T.pred) %phix, ptr %s1t)
              store $(T.vec) %v0x, ptr %d0t, align $(T.bytes)
              store $(T.vec) %v1x, ptr %d1t, align $(T.bytes)
              br label %tnext

            tnext:
              %knt = add nuw nsw i64 %kt, 1
              %kdt = icmp eq i64 %knt, %kce
              br i1 %kdt, label %zpre, label %loop_t

            """
        )
    else
        print(
            io, """
              br i1 %kpos, label %pick, label %zpre

            pick:
              %irag = icmp ne i64 %rows, $(T.MR)
              br i1 %irag, label %pre_e, label %loop_f

            """
        )
        body("f", false, "pick")
        print(
            io, """
            pre_e:
              %ploe = call $(T.pred) @$(T.wl)(i64 0, i64 %rows)
              %phie = call $(T.pred) @$(T.wl)(i64 $L, i64 %rows)
              br label %loop_e

            """
        )
        body("e", true, "pre_e")
    end
    print(
        io, """
        zpre:
          %zany = icmp slt i64 %kce, %kpad
          br i1 %zany, label %zloop, label %ipend

        zloop:
          %kz = phi i64 [ %kce, %zpre ], [ %kzn, %zloop ]
          %zo = mul nsw i64 %kz, $(T.MR)
          %z0 = getelementptr inbounds $(T.ty), ptr %dst, i64 %zo
          %z1 = getelementptr inbounds $(T.ty), ptr %z0, i64 $L
          store $(T.vec) zeroinitializer, ptr %z0, align $(T.bytes)
          store $(T.vec) zeroinitializer, ptr %z1, align $(T.bytes)
          %kzn = add nuw nsw i64 %kz, 1
          %kzd = icmp eq i64 %kzn, %kpad
          br i1 %kzd, label %ipend, label %zloop

        ipend:
          br i1 %lasti, label %done, label %iploop

        done:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }
        """
    )
    print(io, _sme_attrs(T))
    return String(take!(io))
end

const _SME_PACKA = _sme_packa_ir(:plain, _SME_T64)
const _SME_PACKA_SCALED = _sme_packa_ir(:scaled, _SME_T64)
const _SME_PACKA_TRI = _sme_packa_ir(:tri, _SME_T64)

# The Float64 panel is written in streaming mode (`_sme_packa_ir`).
@inline function _sme_pack_A!(
        Ap::Ptr{Float64}, A::Ptr{Float64}, lda::Int,
        ic::Int, pc::Int, mce::Int, kce::Int, kpad::Int, alpha::Float64
    )
    np = cld(mce, _SME_MR)
    a = A + (ic + pc * lda) * 8
    if isone(alpha)
        Base.llvmcall(
            (_SME_PACKA, "entry"), Cvoid,
            Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64, Int64, Int64},
            Ap, a, Int64(lda), Int64(np), Int64(mce - (np - 1) * _SME_MR), Int64(kce), Int64(kpad)
        )
    else
        Base.llvmcall(
            (_SME_PACKA_SCALED, "entry"), Cvoid,
            Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64, Int64, Int64, Float64},
            Ap, a, Int64(lda), Int64(np), Int64(mce - (np - 1) * _SME_MR), Int64(kce), Int64(kpad),
            alpha
        )
    end
    return nothing
end

# The A panel of rows `ic ..` and columns `pc ..` of a triangular matrix: the elements of its
# `upper` or lower triangle, without the diagonal when `strict`, and zero elsewhere.
@inline function _sme_pack_A_tri!(
        Ap::Ptr{Float64}, A::Ptr{Float64}, lda::Int,
        ic::Int, pc::Int, mce::Int, kce::Int, kpad::Int, upper::Bool, strict::Bool
    )
    np = cld(mce, _SME_MR)
    Base.llvmcall(
        (_SME_PACKA_TRI, "entry"), Cvoid,
        Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64},
        Ap, A + (ic + pc * lda) * 8, Int64(lda), Int64(np), Int64(mce - (np - 1) * _SME_MR),
        Int64(kce), Int64(kpad), Int64(pc - ic), Int64(upper), Int64(strict)
    )
    return nothing
end

# ── Reading A in place instead of packing it ────────────────────────────────────────────────────
# A packed A panel holds `Ap[ip*kpad*MR + p*MR + i] = A[ic + ip*MR + i, pc + p]`, so for op(A) = A
# the pack is a PURE STRIDED COPY: the kernel can read A itself by taking `aks = lda` for its depth
# step and `aip = MR` for its row-block step (`_sme_macro!`). A whole pass over A disappears — 17%
# of the gemm at n=128, 28% counting both operands.
#
# The two routes are BITWISE EQUAL, and that is load-bearing, not incidental: the kernel sees the
# same values in the same order either way, so which route a block takes cannot perturb a result.
# Threading splits columns, so `mce` — and hence the choice — is the same for every worker anyway.
#
# It is not free, and the cost grows with the block. A packed panel is one contiguous stream the
# hardware prefetcher covers; read in place, each depth step touches MR doubles — two whole cache
# lines at MR=16, so no bytes are wasted — but the next step is `lda` away, which puts consecutive
# steps on few L1 sets when `lda` is unlucky.
#
# Two preconditions, both structural:
#   - op(A) = A. When A is transposed its MR-run is strided, not contiguous, and a copy is the only
#     way to give the kernel what it loads.
#   - alpha == 1. Scaling happens inside the contiguous packer; with no copy there is nowhere for it
#     to ride. Routing it onto B instead would add a pass over the B panel, which is the cost this
#     is removing.
# Neither dimension of the block needs to be whole: the kernel's depth COUNT (`kce`) and a panel's
# depth STRIDE (`kpad`) are separate arguments, so a ragged k runs exactly `kce` steps, and the A
# loads of the last row tile carry a lane predicate (`mrem`), so a ragged m never reads a row past
# the block.
#
# THE CUT IS SIZED FOR THE WORST `lda`, because the caller's is not ours to choose. Square Float64
# through `gemm!`, A a view of a power-of-two-wide parent so the stride always aliases, packed
# against in place (`bench/probes/sme_inplace_worstcase.jl`, _EXP17 A/B in one process):
#
#     A block / L1  0.25   0.56   1.00   1.56   2.25   3.06   4.00   5.06   6.25   9.00  16.00
#     packed/inplc  1.939  1.599  1.418  1.111  1.102  1.053  1.057  0.968  0.982  0.959  0.949
#
# so in place pays up to four L1-fuls and loses beyond five. With a FRIENDLY stride (the same sizes
# at lda+1) it wins everywhere measured, 1.14-1.91, and `sme_inplace_alias.jl` isolates that to the
# stride alone: at n=512 the ratio is 0.967 at lda=512 and 1.143 at lda=513, nothing else changed.
#
# THE CUT KEEPS MARGIN, AND THAT IS NOT CAUTION — IT IS A MEASURED REQUIREMENT. The table above is
# gemm walking its own operand; a caller that drives more traffic through the same cache tips the
# same block negative. `symm` at n=256 measures 0.936 under a four-L1-ful cut and 1.006 under a
# two-L1-ful one (`bench/probes/sme_inplace_regress.jl`, three independent probes agreeing), which is
# exactly the 1.05-1.06 edge of the table giving way. Two L1-fuls costs gemm@256 5.7% and syrk@512
# 10.2% — neither is a binding cell, and neither gate moves — and buys no regression anywhere
# measured, which is the better resting state for a route every BLAS-3 routine reaches.
#
# WHY THE CUT IS RESIDENCY AND NOT AN ALIASING PREDICATE. `_alias_ld` exists for this class of
# problem, and its period `_L1_WAY_D` = L1 ÷ associativity is sound on this part even though
# `_L1D_ASSOC` is the fallback 8 on aarch64 rather than a CPUID reading: a pointer chase over `n`
# addresses one period apart, linked into a random cycle so no prefetcher can run ahead, holds L1
# latency through n = 8 and has fallen to L2 latency by n = 10, which places the associativity at 8
# (bench/probes/l1d_assoc.jl). So the predicate is founded on a measured number, not a guessed one.
# A residency criterion is still the right one here because it holds at ANY stride; the set-count
# criterion `_sme_inplace_njp` keys on separates strides only by how many sets their columns
# occupy, which is a different question. The 7-20% this cut gives up at blocks of 5-30 L1-fuls is
# recorded above rather than claimed.
# req8-ok: a coefficient over the DETECTED L1 with the falsifying tables above, not a fitted magic
# number — the criterion is A-block residency, and the coefficient sits one step inside the measured
# flip so a caller with its own cache traffic does not land on the edge.
# PDM: Derived — A-block residency against the detected L1: an in-place walk stays as cheap as a contiguous stream while the block the kernel re-reads is a couple of L1-fuls, and the coefficient sits one step inside the worst-case-stride flip point. | tune: n/a, follows _L1_BYTES
const _SME_INPLACE_MAX =
    @load_preference("sme_inplace_max", 2 * (_L1_BYTES ÷ sizeof(Float64)))::Int

@inline function _sme_inplace_cap()
    ov = @inbounds _EXPINT[4]           # sweep override; 0 = the shipped cut
    return ov > 0 ? ov : _SME_INPLACE_MAX
end

# RATIO DIRECTION IN THIS BLOCK. The cost tables divide in-place time by packed time, or a candidate
# cut's time by the shipped cut's, so higher is WORSE. The one speedup table says so where it sits,
# and there higher is better.
#
# The macrokernel re-reads the A block once per column panel, so `njp` is the multiplier on an
# in-place walk's cost: `njp` strided passes over the block against one strided pass plus `njp`
# contiguous ones. There is no closed form over the block's size and its page geometry that places
# the crossover — with A held at 64x2048 so neither moves, in place reads 2.36x at njp=4, 1.85x at
# njp=16 and 0.94x at njp=64, and holding njp while varying the columns per page from 1 to 32 moves
# the MAGNITUDE (1.52x to 2.40x) without moving the crossover.
#
# WHERE THE CUT SITS AND WHY NOT HIGHER. A shape loses as soon as the cut admits its own panel count:
# square gemm reads 1.078 at a cut of 32 (njp = 32 there) and 1.079 at a cut of 64 at n = 1024
# (njp = 64), both gate cells. Everything the rank-k ops have to gain is already in by 16 — syrk at
# n = 512 reads 0.883 at a cut of 16 and 0.880 to 0.883 at 24, 32 and 64, inside their own SE. So 16
# is the largest value that is both saturating and safe AT THE FOUR-SET COLUMN GEOMETRY THOSE SQUARE
# SHAPES HAVE (lda = n = 512 puts the columns in four L1 sets); `_sme_inplace_njp` halves it
# where a stride puts every column in ONE L1 set.
# A SECOND ROUTE MEASURES THE CROSSOVER, AND IT CANNOT RAISE THIS CUT. `bench/calibrate.jl` searches
# no cuts: it times the pack alone (`P`) and the marginal cost of one column panel with packed strides
# (`C`) and with in-place strides (`S`), differenced between two `njp` values so the kernel's fixed
# streaming-entry cost cancels, and reports `njp* = P/(S-C)`. That divisor is about a seventh of
# either panel time, so a 1% error in one of them moves `njp*` by some 7%: at the four-set geometry of
# the square gate shapes, seventeen cold processes span 13.2 to 23.0. What it locates is where packing
# starts to pay, which is not the property this cut carries — the bound above is the largest cut that
# loses no gate shape, and the cuts between 16 and a losing shape's own panel count are unmeasured.
# So the calibrator caps its grid at this value and can only lower the cut: every draw in that
# measured range rounds back onto 16 and pins nothing, and only a draw near 8 would move it.
# (bench/probes/sme_inplace_njp.jl for the
# end-to-end table, sme_inplace_njp_sweep.jl for the cut value, sme_inplace_njp_l3sz.jl for the gemm
# gate; each declares the regime its figures belong to.)
# PDM: Measured — the column-panel re-read count at which packing A starts to pay, for a stride whose columns spread over two or more L1 sets; neither block size nor page geometry places it. `_sme_inplace_njp` halves it for a one-set stride, which it identifies from the detected `_L1_WAY_BYTES`. | tune: 2 s; _EXPINT[10] sweeps it by hand
# req8-ok: a measured crossover bounded above by the two gate cells that lose when the cut reaches their own panel count -- the tables above are the whole justification. It is the value for a stride whose columns spread over two or more L1 sets; the one-set case takes half of it, from the cross-process table beside `_sme_inplace_njp`, and which strides those are is derived from the detected `_L1_WAY_BYTES`.
const _SME_INPLACE_NJP = @load_preference("sme_inplace_njp", 16)::Int

# A COLUMN STRIDE THAT PUTS EVERY COLUMN IN ONE L1 SET HALVES THIS CUT. The in-place walk reads one
# cache line per MR-row micro-panel per k-step, `lda*sizeof(T)` bytes apart, so those lines occupy
#     sets = _L1_WAY_BYTES / gcd(lda*sizeof(T), _L1_WAY_BYTES)
# distinct L1 sets, and the cost of one in-place column panel against one packed panel is a step
# function of THAT COUNT, not of the stride's magnitude. Differencing two `njp` values so the kernel's
# fixed entry cost cancels, with the strides PAIRED — two per set count, 2-3x apart in magnitude, so
# magnitude is controlled (bench/probes/sme_inplace_njp_sets.jl):
#     sets            16        8          4          2          1
#     cost ratio    1.00      1.10       1.12       2.20       4.68
#     lda pair   128/384   256/768   512/1536  1024/3072  2048/4096
# Inside each group the two strides agree to 1-2%; between groups they differ up to 4x. Block size and
# columns per page do not place the crossover; this count does, and it comes from a detected constant.
# One set is exactly `lda*sizeof(T) % _L1_WAY_BYTES == 0` — `_alias_ld` (level3.jl) spells the same
# test in doubles, but that file is included after this one, so the byte form off `_L1_WAY_BYTES` is
# used here, as `level2.jl` does for the same reason. Two sets behave like four and keep the flat cut.
#
# EVERY FIGURE FOR THIS BRANCH IS CROSS-PROCESS, AND HAS TO BE. The in-place arm's cost is drawn per
# PROCESS and then held for that process's life — 14 fresh operand sets inside one process span 1.10x
# and agree on the verdict, while cold processes span 2.6x — so a warm session reports ONE draw with a
# convincing SE, and two such sessions on identical source disagree in SIGN. The draws also drift and
# cluster over minutes, so cells must be sampled ROUND-ROBIN, one draw each per round: nine
# consecutive draws of one cell and then nine of the next align the drift with the variable under
# test, and a table built that way reverses between runs. Below: 15 rounds, arms paired INSIDE each
# process, SPEEDUP of the halved cut over the flat cut, so above 1.00 the halving pays.
#     lda    n   njp   sets      p10   median      p90   rounds won
#    1536  256    16      4    0.998    1.000    1.001   control, predicate false
#    3072  256    16      2    0.992    1.001    1.005   control, predicate false
#    2048  128     8      1    0.989    1.000    1.005    7/15
#    4096  128     8      1    0.998    1.001    1.005   10/15
#    2048  256    16      1    0.959    1.012    1.282    8/15
#    4096  256    16      1    1.235    1.547    1.690   15/15
# The two controls are a NULL CHECK ON THE HARNESS rather than evidence about the gate: at a
# predicate-false stride both arms return the flat cut, so they run the same code, and 1.000/1.001 is
# what a working instrument must report there. What keeps the gate shapes safe is the identity
# instead — the predicate is false for every `lda` that is not a multiple of
# `_L1_WAY_BYTES / sizeof(T)`, and there this function returns `_SME_INPLACE_NJP` for every override
# value, exactly as a cut taking no `lda` would. No one-set cell loses in the median, and the p10/p90
# spread at lda=2048 n=256 is the shape of the gain — small losses against large wins, which is why
# the estimator is a median over pooled rounds and not a mean over a batch.
#
# THE TEST ITSELF COSTS NOTHING, CHECKED RATHER THAN ASSUMED. `_sme_blocks` gives ONE (ic, pc)
# iteration for every square gate shape up to n = 512 and two at n = 1024, so this admission test runs
# once or twice per gemm call; at n = 128 the residency cap admits before it is reached at all. Cold
# round robin against a build whose cut takes no `lda`, arms interleaved with the within-pair order
# flipped each round, 15 rounds, old over new: medians 1.0014 / 1.0000 / 1.0016 / 1.0004 / 0.9994 /
# 1.0008 at gemm 128 / 192 / 256 / 512 / 1024 and syrk 512, every one inside 0.16% of flat. gemm 192,
# the shape the admission is worth most on, spans only 0.9987 to 1.0013 across all 15 rounds.
#
# A QUARTER of the cut is NOT safe: it reads 1.172 at lda=4096 njp=8 and 1.129 at lda=2048 njp=16 but
# 0.891 at lda=2048 njp=8, and a cut that regresses a cell is inadmissible here. Halving is the
# largest reduction that pays or holds at every cell measured.

@inline function _sme_inplace_njp(lda::Int)
    ov = @inbounds _EXPINT[10]          # sweep override; 0 = the shipped cut, negative = residency only
    ov == 0 || return ov
    return (lda * sizeof(Float64)) % _L1_WAY_BYTES == 0 ? _SME_INPLACE_NJP >> 1 : _SME_INPLACE_NJP
end

# TWO ADMISSIONS, ANSWERING DIFFERENT QUESTIONS. The residency cut keeps the strided re-reads CHEAP by
# holding the block in L1; this one keeps them FEW. At a small column-panel count the pack cannot
# amortize whatever the block's size, so a block far above the residency cut still wants to be read
# in place.
@inline function _sme_inplace_a(mce::Int, kce::Int, njp::Int, lda::Int, alpha::Float64, tA::Bool)
    (!tA && alpha == 1.0 && !(@inbounds _EXPFLAG[_EXP17])) || return false
    mce * kce <= _sme_inplace_cap() && return true
    njp <= _sme_inplace_njp(lda) || return false
    # Witness: the widest panel count this branch has admitted, so a sweep can tell a shape that
    # declined the branch from one the knob never reached. Diagnostic only -- a racing update
    # under-reports and changes nothing the kernel reads.
    @inbounds _EXPINT[11] = max(_EXPINT[11], njp)
    return true
end

# The same trick on the other operand, and the transpose condition is the MIRROR of A's: the kernel
# wants NR contiguous values of B per depth step, which is a row of column-major B — strided when B
# is k x n and contiguous when B is n x k. So in place needs `op(B) = B'` where A needed `op(A) = A`,
# and it is the N,T form that gets both (`_syrk_gemm!` at trans='N', `_gemm_accR!` at transA='T').
# `bscale`, not `alpha`: which panel carries the scaling is decided by `tA` in the driver, and the
# condition is that this panel carries none.
@inline function _sme_inplace_b(nce::Int, kce::Int, bscale::Float64, tB::Bool)
    (tB && bscale == 1.0 && !(@inbounds _EXPFLAG[_EXP18])) || return false
    nce % _SME_NR == 0 || return false
    return nce * kce <= _sme_inplace_cap()
end

# Scales a packed panel in place. Needed only when alpha must ride a panel built by the ZA
# transpose, which has no scaling form; the panel is cache-resident at this point.
function _sme_scale_panel!(P::Ptr{T}, len::Int, s::T) where {T}
    sz = sizeof(T)
    for i in 0:(len - 1)
        q = P + i * sz
        unsafe_store!(q, s * unsafe_load(q))
    end
    return nothing
end

# ── Block sizes ────────────────────────────────────────────────────────────────────────────────
# Derived, per req#8, but from a criterion the SIMD path does not have: C RE-STREAMING.
#
# The BLIS `jc -> pc -> ic` order reads and writes C once per `pc` block, i.e. cld(k, KC) times.
# On a SIMD microkernel that term is noise against compute. SME multiplies compute by ~8x while
# leaving memory untouched, so it inverts and becomes dominant — measured at n=2048, grouping a
# block-size sweep by C passes: 8 passes 399, 4 passes 450, 2 passes 477, 1 pass 509 GFLOP/s.
#
# So KC is made as large as a packed-panel memory budget allows (minimizing C passes) rather than
# sized for L1 residency, and NC spans the whole of n so A is packed exactly once. MC then sets
# the A-panel working set against L2.
# PDM: Measured — a packing-memory ceiling, not a residency criterion: KC is grown to minimize C passes, and where a larger panel stops paying depends on packing throughput against kernel throughput. | tune: none — orphaned; sweep
const _SME_PANEL_BUDGET = @load_preference("sme_panel_bytes", 64 * 1024 * 1024)::Int

@inline function _sme_blocks(::Type{T}, m::Int, n::Int, k::Int) where {T}
    MR = _sme_mr(T); NR = _sme_nr(T); L = _sme_lanes_of(T)
    NC = max(NR, n)
    # Depth block: as deep as the budget allows, so C is re-streamed as few times as possible.
    kb = max(L, (_SME_PANEL_BUDGET ÷ sizeof(T)) ÷ max(NC, 1))
    KC = min(k, kb)
    # ROUND ONLY A KC THAT IS ACTUALLY A SPLIT. Rounding down to a whole `L` keeps a depth
    # block's pack aligned, but applying it when `KC == k` turns any k not divisible by the lane
    # count into TWO blocks — 96 + 4 at k=100 — and the tail block pays a second pack, a second
    # full pass over C, and every ragged edge tile again. The pack already zero-fills `kce` up to
    # `kpad`, so a single block of the true k needs no rounding at all.
    #
    # Measured on an M6, driver KC against KC = k, output bitwise identical:
    #   n,k = 100,100 -> 1.31x   128,100 -> 1.20x   256,250 -> 1.10x
    #         500,500 -> 1.07x  2100,2100 -> 1.04x
    # It costs every SME caller at every `k % L != 0`, and n=100 is a gate cell.
    if KC < k
        KC -= KC % L
        KC = max(KC, L)
    end
    # Row block: the A panel (MC x KC) is the operand re-read per column panel, so hold it to a
    # share of L2 the way the SIMD path holds its own A block.
    # The same rule as KC: round only a block that is actually a split. A single block takes the
    # true m — the kernel predicates its last row tile — where rounding it would carve m = 50 into
    # 48 + 2 and run the two rows as a second block with its own pack and its own macrokernel call.
    mb = max(MR, ((_L2_BYTES * 3) ÷ 10) ÷ (KC * sizeof(T)))
    MC = min(m, mb)
    if MC < m
        MC -= MC % MR
        MC = max(MC, MR)
    end
    return MC, NC, KC
end

# The Float64 geometry is the default for every existing caller; the type-dispatched form above is
# what lets the Float32 route share one derivation instead of carrying a second set of literals.
@inline _sme_blocks(m::Int, n::Int, k::Int) = _sme_blocks(Float64, m, n, k)

# ── Driver ─────────────────────────────────────────────────────────────────────────────────────
# C = beta*C + alpha*op(A)*op(B), column-major, Float64, on the SME path. alpha rides in the A
# pack; beta is applied by scaling C once up front, after which every depth block accumulates.
#
# Ragged edges: the packed panels are padded to whole MRxNR tiles, so the macrokernel always runs
# whole tiles, and it predicates the C slices of its last row and column tile (`mrem`, `nrem`) so
# a tile that overhangs C writes only the live part — no scratch tile and no copy.
function _sme_gemm!(
        C::Ptr{Float64}, ldc::Int, A::Ptr{Float64}, lda::Int, B::Ptr{Float64}, ldb::Int,
        m::Int, n::Int, k::Int, alpha::Float64, beta::Float64, tA::Bool, tB::Bool,
        Ap::Ptr{Float64}, Bp::Ptr{Float64}, MC::Int, NC::Int, KC::Int
    )
    MR = _SME_MR
    NR = _SME_NR
    # beta == 0 is handled by ZEROING ZA on the first depth block instead of zeroing C here.
    # The whole point of this path is that C traffic dominates once compute is ~8x faster, so an
    # extra full pass over C costs real throughput -- 134 MB of pointless writes at n = 4096.
    # Any other beta needs one scaling pass, after which every block accumulates.
    if beta != 0.0 && beta != 1.0
        @inbounds for j in 0:(n - 1), i in 0:(m - 1)
            p = C + (i + j * ldc) * 8
            unsafe_store!(p, beta * unsafe_load(p))
        end
    end
    # alpha folds into whichever panel is built by the scaling (contiguous) packer. The ZA
    # transpose cannot scale, so when A is transposed alpha rides B -- and B is packed once per
    # (jc, pc) rather than once per (jc, pc, ic), which is the cheaper side anyway.
    bscale = tA ? alpha : 1.0
    if m == 0 || n == 0 || k == 0 || alpha == 0.0
        # No product to add. C still needs beta applied, including the beta == 0 case that the
        # block loop would otherwise have handled.
        if beta == 0.0
            @inbounds for j in 0:(n - 1), i in 0:(m - 1)
                unsafe_store!(C + (i + j * ldc) * 8, 0.0)
            end
        end
        return nothing
    end
    overwrite_first = beta == 0.0
    # alpha == -1 subtracts in the kernel (`sub` of `_sme_macro!`): no panel carries a scaling, so
    # either operand may be read in place.
    sub = alpha == -1.0
    sub && (alpha = 1.0; bscale = 1.0)

    jc = 0
    while jc < n
        nce = min(NC, n - jc)
        npad = cld(nce, NR) * NR
        pc = 0
        while pc < k
            kce = min(KC, k - pc)
            kpad = cld(kce, _SME_L) * _SME_L
            # Which side needs transposing follows from the storage, not from preference:
            #   op(A)=A  -- A is m x k, so MR rows of a column are already contiguous
            #   op(A)=A2 -- A is k x m, so that run is strided and needs a transpose
            #   op(B)=B  -- B is k x n, so the run is strided and needs a transpose
            #   op(B)=B2 -- B is n x k, so the run is contiguous
            # So N,T needs no transpose at all and T,N needs two. The ZA transpose predicates its
            # loads, so a ragged depth or width is packed by the same kernel as a whole one.
            local pb::Ptr{Float64}, bjp::Int, bks::Int
            if _sme_inplace_b(nce, kce, bscale, tB)
                # B itself IS the panel — the op(B)=B2 row of the table above is the contiguous case,
                # so this is the same trick `_sme_inplace_a` plays on the other operand.
                pb = B + (jc + pc * ldb) * 8
                bjp = NR
                bks = ldb
            else
                if tB
                    _sme_pack_A!(Bp, B, ldb, jc, pc, nce, kce, kpad, bscale)
                else
                    _sme_packb!(Bp, B + (pc + jc * ldb) * 8, ldb, kpad, kce, nce, npad ÷ _SME_L)
                    bscale == 1.0 || _sme_scale_panel!(Bp, npad * kpad, bscale)
                end
                pb = Bp
                bjp = kpad * NR
                bks = NR
            end
            njp = npad ÷ NR
            nrem = nce - (njp - 1) * NR
            ic = 0
            while ic < m
                mce = min(MC, m - ic)
                mpad = cld(mce, MR) * MR
                local pa::Ptr{Float64}, aip::Int, aks::Int
                if _sme_inplace_a(mce, kce, njp, lda, alpha, tA)
                    # A itself IS the panel: the kernel walks it at `lda` and no copy happens.
                    pa = A + (ic + pc * lda) * 8
                    aip = MR
                    aks = lda
                else
                    if !tA
                        _sme_pack_A!(Ap, A, lda, ic, pc, mce, kce, kpad, alpha)
                    else
                        _sme_packb!(Ap, A + (pc + ic * lda) * 8, lda, kpad, kce, mce, mpad ÷ _SME_L)
                    end
                    pa = Ap
                    aip = kpad * MR
                    aks = MR
                end
                nip = mpad ÷ MR
                _sme_macro!(
                    C + (ic + jc * ldc) * 8, ldc, pa, pb, nip, njp, kce, aip, aks, bjp, bks,
                    mce - (nip - 1) * MR, nrem, overwrite_first && pc == 0, sub
                )
                ic += MC
            end
            pc += KC
        end
        jc += NC
    end
    return nothing
end

# ── Float32 driver ─────────────────────────────────────────────────────────────────────────────
# The `jc -> pc -> ic` loop order and every block size come from `_sme_blocks(Float32, ...)`, which
# is the same derivation the Float64 path uses with `sizeof(T)` and the register tile substituted —
# so a machine with a different streaming vector length gets different blocking rather than wrong
# results, and no Float32 literal is written down.
#
# BOTH OPERANDS ARE ALWAYS PACKED HERE, where `_sme_gemm!` can read either in place. That is a
# deliberate omission, not an oversight: reading A in place needs `op(A) = A` and reading B in place
# needs `op(B) = B'`, and the shapes this path exists for issue `op(A) = A'` with `op(B) = B`, which
# qualifies for neither. Adding it would mean re-deriving the residency caps those predicates read,
# for no effect on the calls that reach here.
function _sme_gemm_f32!(
        C::Ptr{Float32}, ldc::Int, A::Ptr{Float32}, lda::Int, B::Ptr{Float32}, ldb::Int,
        m::Int, n::Int, k::Int, alpha::Float32, beta::Float32, tA::Bool, tB::Bool,
        Ap::Ptr{Float32}, Bp::Ptr{Float32}, MC::Int, NC::Int, KC::Int
    )
    MR = _SME_MR32
    NR = _SME_NR32
    L = _SME_L32
    # beta == 0 is handled by ZEROING ZA on the first depth block rather than zeroing C here: C
    # traffic dominates once compute is this much faster, so an extra full pass over C is real.
    # Any other beta needs one scaling pass, after which every block accumulates.
    if beta != 0.0f0 && beta != 1.0f0
        @inbounds for j in 0:(n - 1), i in 0:(m - 1)
            p = C + (i + j * ldc) * 4
            unsafe_store!(p, beta * unsafe_load(p))
        end
    end
    # alpha folds into whichever panel the scaling (contiguous) packer builds. The ZA transpose has
    # no scaling form, so when A is transposed alpha rides B — which is packed once per (jc, pc)
    # rather than once per (jc, pc, ic), the cheaper side in any case.
    bscale = tA ? alpha : 1.0f0
    if m == 0 || n == 0 || k == 0 || alpha == 0.0f0
        # No product to add. C still needs beta applied, including the beta == 0 case the block
        # loop would otherwise have covered.
        if beta == 0.0f0
            @inbounds for j in 0:(n - 1), i in 0:(m - 1)
                unsafe_store!(C + (i + j * ldc) * 4, 0.0f0)
            end
        end
        return nothing
    end
    overwrite_first = beta == 0.0f0

    jc = 0
    while jc < n
        nce = min(NC, n - jc)
        npad = cld(nce, NR) * NR
        pc = 0
        while pc < k
            kce = min(KC, k - pc)
            kpad = cld(kce, L) * L
            # Which side needs transposing follows from the storage, not from preference:
            #   op(A)=A  -- A is m x k, so MR rows of a column are already contiguous
            #   op(A)=A' -- A is k x m, so that run is strided and needs a transpose
            #   op(B)=B  -- B is k x n, so the run is strided and needs a transpose
            #   op(B)=B' -- B is n x k, so the run is contiguous
            if tB
                _sme_pack_A!(Bp, B, ldb, jc, pc, nce, kce, kpad, bscale)
            else
                _sme_packb32!(Bp, B + (pc + jc * ldb) * 4, ldb, kpad, kce, nce, npad ÷ L)
                bscale == 1.0f0 || _sme_scale_panel!(Bp, npad * kpad, bscale)
            end
            njp = npad ÷ NR
            nrem = nce - (njp - 1) * NR
            ic = 0
            while ic < m
                mce = min(MC, m - ic)
                mpad = cld(mce, MR) * MR
                if !tA
                    _sme_pack_A!(Ap, A, lda, ic, pc, mce, kce, kpad, alpha)
                else
                    _sme_packb32!(Ap, A + (pc + ic * lda) * 4, lda, kpad, kce, mce, mpad ÷ L)
                end
                nip = mpad ÷ MR
                _sme_macro32!(
                    C + (ic + jc * ldc) * 4, ldc, Ap, Bp, nip, njp, kce,
                    kpad * MR, MR, kpad * NR, NR,
                    mce - (nip - 1) * MR, nrem, overwrite_first && pc == 0
                )
                ic += MC
            end
            pc += KC
        end
        jc += NC
    end
    return nothing
end

# Packed-panel sizes for a given problem, so callers can size workspace without replaying the loop.
@inline function _sme_scratch_sizes(::Type{T}, m::Int, n::Int, k::Int) where {T}
    MC, NC, KC = _sme_blocks(T, m, n, k)
    L = _sme_lanes_of(T)
    kpad = cld(min(KC, k), L) * L
    apad = cld(min(MC, m), _sme_mr(T)) * _sme_mr(T)
    bpad = cld(min(NC, n), _sme_nr(T)) * _sme_nr(T)
    return (apad * kpad, bpad * kpad, MC, NC, KC)
end

@inline _sme_scratch_sizes(m::Int, n::Int, k::Int) = _sme_scratch_sizes(Float64, m, n, k)

# ── Entry point from `_gemm_core!` ─────────────────────────────────────────────────────────────
# Float64, op(A)=A, op(B)=B, unit row stride on all three. Scratch comes from the shared Level-3
# workspace.
#
# Below a crossover the problem is too small for the packed panels to pay for themselves and the
# existing SIMD routes are better. It is a MEASURED crossover, not a residency formula: it depends on
# packing throughput against kernel throughput, neither predictable from a cache size.
#
# `_SME_MIN` IS READ BY NO ROUTE. `_sme_tile_ok` decides from `2 * _SME_MR` and `_SME_MIN_EXACT`
# alone, so the `sme_min` preference changes no routing; the constant records the size from which
# every remainder pays, per the table below.
#
# THE CROSSOVER IS NOT A THRESHOLD IN n, IT IS GOVERNED BY TILE OCCUPANCY, which is why the table
# has two cuts. Square Float64, SME against the SIMD path it displaces,
# measured at EVERY n in one process on one set of operands (`bench/probes/sme_min_crossover.jl`):
#
#     rem = n % MR       n=47   48   49   63   64   65   79   80   81   95   96   97
#     ratio             0.62 2.57 0.44 0.96 3.39 0.67 1.40 4.57 0.96 1.83 5.51 1.24
#
# An exact multiple wins from 3*MR up and keeps winning. Everything else packs a remainder row-panel
# and runs it at a fraction of tile occupancy, and the worst remainder — 1 — still LOSES at n=81.
# So a single cut cannot be both safe and small: 4*MR admits n=65 at 0.67 and n=81 at 0.96, and
# 3*MR admits n=49 at 0.44. Only at 6*MR does every remainder finally pay.
#
# Sampling every OTHER n hides this: a 2-step sweep reads 48, 56, 64 and concludes 3*MR is safe,
# which regressed gemm@50 by 38% (1142 -> 1582 us) before the dense sweep found 49, 51, 53.
# PDM: Measured — tile-occupancy crossover, not a residency formula: the general cut is where the worst remainder (1) starts paying, and exact multiples of MR are admitted earlier because they pack no remainder panel at all. | tune: none — orphaned; sweep
const _SME_MIN = @load_preference("sme_min", 6 * _SME_MR)::Int
# PDM: Measured — the same occupancy crossover for shapes that pack no remainder panel at all; one full row panel already pays, per the table above. | tune: none — orphaned; sweep
const _SME_MIN_EXACT = @load_preference("sme_min_exact", 3 * _SME_MR)::Int

# THE KERNEL MUST NOT ENTER THE PACKAGE IMAGE, and `@noinline` alone does not achieve that.
#
# A function holding ZA state needs the streaming vector length to size its stack frame, which
# lowers to `rdsvl`. A package image is generated for a GENERIC CPU, where that instruction cannot
# be selected at all (`LLVM ERROR: Cannot select: AArch64ISD::RDSVL`), so this code can only ever
# be compiled for the host. Precompilation reaches it by INFERENCE, not by execution -- the
# workload multiplies 8x8 matrices and never takes the branch -- and inference walks straight
# through a call boundary, so `@noinline` does not stop it.
#
# The barrier is a function pointer resolved at load time: inference sees an opaque `Ptr`, the
# trampoline (and hence the kernel) is compiled on the host, and the `ccall` through it has
# concrete argument types so nothing is boxed and nothing is allocated.
const _SME_TRAMPOLINE = Ref{Any}(nothing)      # roots the closure against collection
const _SME_ENTRY = Ref{Ptr{Cvoid}}(C_NULL)
const _SME_TRAMPOLINE32 = Ref{Any}(nothing)    # roots the Float32 closure against collection
const _SME_ENTRY32 = Ref{Ptr{Cvoid}}(C_NULL)

function _sme_entry_cabi(
        C::Ptr{Float64}, ldc::Int, A::Ptr{Float64}, lda::Int, B::Ptr{Float64}, ldb::Int,
        m::Int, n::Int, k::Int, alpha::Float64, beta::Float64, tA::Int, tB::Int,
        Ap::Ptr{Float64}, Bp::Ptr{Float64}, MC::Int, NC::Int, KC::Int
    )
    _sme_gemm!(
        C, ldc, A, lda, B, ldb, m, n, k, alpha, beta, tA != 0, tB != 0,
        Ap, Bp, MC, NC, KC
    )
    return nothing
end

function _sme_entry32_cabi(
        C::Ptr{Float32}, ldc::Int, A::Ptr{Float32}, lda::Int, B::Ptr{Float32}, ldb::Int,
        m::Int, n::Int, k::Int, alpha::Float32, beta::Float32, tA::Int, tB::Int,
        Ap::Ptr{Float32}, Bp::Ptr{Float32}, MC::Int, NC::Int, KC::Int
    )
    _sme_gemm_f32!(
        C, ldc, A, lda, B, ldb, m, n, k, alpha, beta, tA != 0, tB != 0,
        Ap, Bp, MC, NC, KC
    )
    return nothing
end

# Called from `__init__`. The target is fetched by NAME at run time, so inference sees only `Any`
# and never reaches the streaming kernel.
# A KERNEL THAT BUILDS IS NOT A KERNEL THAT IS CORRECT, and nothing else here checks the difference.
# The guards above cover a machine that lacks the feature and a build that raises; neither covers a
# geometry assumption that is wrong for this streaming vector length, which produces WRONG NUMBERS
# and no symptom. (Nor can the `try` above catch an instruction-selection failure: `Cannot select`
# is `report_fatal_error`, a process abort, not a Julia exception.)
#
# So every Float64 kernel whose entry built -- gemm, gemv, gemv-T, ger, dot, asum, axpy, scal --
# answers a known question before any route can reach it. The data is
# ASYMMETRIC and row/column distinguishable -- `i + 1000j` -- because a transposed or row-permuted
# geometry is invisible on symmetric input, which is exactly the bug class this is here to catch.
# Shapes are chosen to reach the edge paths: a ragged gemm exercises the predicated edge tiles and
# the predicated ZA transpose, and a gemv row count that is a sum of several ladder blocks plus a
# scrap exercises the block halving and the overlapping tail.
#
# NOT CHECKED HERE: gemv-T's multi-by-multi arm. It is selected by a matrix larger than
# `_SME_GEMVT_RESIDENT_MAX`, megabytes that every load of the package would have to allocate; the
# test suite reaches it instead.
#
# A MISMATCH THROWS. It means the hardware model in this file is wrong for this machine, which is a
# bug to report rather than a condition to degrade around; falling back silently would leave a wrong
# model undiscovered. `sme_f64 = false` in LocalPreferences is the escape hatch, and the message
# names it.
function _sme_selftest()
    L = _SME_L
    ref(m, n, k, a, b, A, B, C) = begin
        R = copy(C)
        for j in 1:n, i in 1:m
            s = 0.0
            for p in 1:k
                s = muladd(A[i, p], B[p, j], s)
            end
            R[i, j] = a * s + b * R[i, j]
        end
        R
    end
    gen(m, n) = [i + 1000.0 * j for i in 1:m, j in 1:n]
    worst = 0.0
    for (m, n, k) in ((2 * _SME_MR, 2 * _SME_NR, L), (2 * _SME_MR + 1, 2 * _SME_NR + 3, L + 1))
        _SME_ENTRY[] !== C_NULL || break
        A = gen(m, k); B = gen(k, n)
        for a in (1.5,), b in (0.0, 0.5)
            C = gen(m, n)
            want = ref(m, n, k, a, b, A, B, C)
            got = copy(C)
            _gemm_sme!(got, A, B, a, b, m, n, k, false, false)
            worst = max(worst, maximum(abs, got .- want) / maximum(abs, want))
        end
        # The same product with A, then B, handed over transposed: the transposing packers and
        # the strides they read.
        At = [A[i, p] for p in 1:k, i in 1:m]; Bt = [B[p, j] for j in 1:n, p in 1:k]
        Ct = gen(m, n)
        wantt = ref(m, n, k, 1.5, 0.5, A, B, Ct)
        for (tA, tB) in ((true, false), (false, true))
            gott = copy(Ct)
            _gemm_sme!(gott, tA ? At : A, tB ? Bt : B, 1.5, 0.5, m, n, k, tA, tB)
            worst = max(worst, maximum(abs, gott .- wantt) / maximum(abs, wantt))
        end
    end
    # gemv: several ladder blocks plus a scrap below one group, and an accumulate form
    for (m, bet) in (
            (_SME_GEMV_BLK * _SME_GEMV_NGMAX + _SME_GEMV_BLK * 2 + 5, 0.0),
            (_SME_GEMV_BLK * 3, 0.5),
        )
        _SME_GEMV_ENTRY[] !== C_NULL || break
        n = 7
        A = gen(m, n); x = [1.0 + 0.25 * j for j in 1:n]; y0 = gen(m, 1)[:, 1]
        want = copy(y0)
        for i in 1:m
            s = 0.0
            for j in 1:n
                s = muladd(A[i, j], x[j], s)
            end
            want[i] = 1.25 * s + bet * want[i]
        end
        got = copy(y0)
        _sme_gemv!(m, n, 1.25, A, x, bet, got)
        worst = max(worst, maximum(abs, got .- want) / maximum(abs, want))
    end
    # gemv-T: a row count that is NOT a multiple of the group height and a column count that is not
    # a multiple of NC, so both tails run, plus an accumulate form.
    for (m, n, bet) in (
            (_SME_GEMVT_MINM + 4 * _SME_L + 5, _SME_GEMVT_NC * 3 + 1, 0.0),
            (_SME_GEMVT_MINM, _SME_GEMVT_NC * 2, 0.5),
        )
        _SME_GEMVT_ENTRY[] !== C_NULL || break
        A = gen(m, n); x = [1.0 + 0.25 * i for i in 1:m]; y0 = gen(n, 1)[:, 1]
        want = copy(y0)
        for j in 1:n
            s = 0.0
            for i in 1:m
                s = muladd(A[i, j], x[i], s)
            end
            want[j] = 1.25 * s + bet * want[j]
        end
        got = copy(y0)
        _sme_gemvt!(m, n, 1.25, A, x, bet, got)
        worst = max(worst, maximum(abs, got .- want) / maximum(abs, want))
    end
    # ger: two whole row blocks plus one vector of scrap rows, and a column count that leaves a
    # tail past the last column group.
    if _SME_GER_ENTRY[] !== C_NULL
        mg = 9 * L; ng = 2 * _SME_GER_G + 1
        Ag = gen(mg, ng); xg = [1.0 + 0.25 * i for i in 1:mg]; yg = [2.0 + 0.125 * j for j in 1:ng]
        wantg = [muladd(xg[i], 1.25 * yg[j], Ag[i, j]) for i in 1:mg, j in 1:ng]
        _sme_ger!(mg, ng, 1.25, xg, yg, Ag)
        worst = max(worst, maximum(abs, Ag .- wantg) / maximum(abs, wantg))
    end
    # The level-1 kernels: lengths with whole blocks for every ZA group and a remainder below one.
    n1 = 2 * _SME_L1_G * _SME_L1_BLK + 7
    x1 = [(isodd(i) ? -1.0 : 1.0) * (1.0 + 0.25 * i) for i in 1:n1]
    y1 = [0.5 + 0.125 * i for i in 1:n1]
    if _SME_DOT_ENTRY[] !== C_NULL
        wd = 0.0; sd = 0.0
        for i in 1:n1
            wd = muladd(x1[i], y1[i], wd); sd += abs(x1[i] * y1[i])
        end
        worst = max(worst, abs(_sme_dot(n1, x1, y1) - wd) / sd)
    end
    if _SME_ASUM_ENTRY[] !== C_NULL
        wa = 0.0
        for i in 1:n1
            wa += abs(x1[i])
        end
        worst = max(worst, abs(_sme_asum(n1, x1) - wa) / wa)
    end
    n2 = 2 * _SME_RMW_G * _SME_L1_BLK + L + 3
    x2 = [(isodd(i) ? -1.0 : 1.0) * (1.0 + 0.25 * i) for i in 1:n2]
    if _SME_AXPY_ENTRY[] !== C_NULL
        y2 = [0.5 + 0.125 * i for i in 1:n2]
        want2 = [muladd(1.25, x2[i], y2[i]) for i in 1:n2]
        _sme_axpy!(n2, 1.25, x2, y2)
        worst = max(worst, maximum(abs, y2 .- want2) / maximum(abs, want2))
    end
    if _SME_SCAL_ENTRY[] !== C_NULL
        want3 = [1.25 * x2[i] for i in 1:n2]
        _sme_scal!(n2, 1.25, x2)
        worst = max(worst, maximum(abs, x2 .- want3) / maximum(abs, want3))
    end
    return worst
end

# Every Float64 entry pointer back to null: after a failed self-test no route may reach a kernel.
function _sme_unpublish_f64!()
    _SME_ENTRY[] = C_NULL; _SME_GEMV_ENTRY[] = C_NULL; _SME_GEMVT_ENTRY[] = C_NULL
    _SME_GER_ENTRY[] = C_NULL; _SME_DOT_ENTRY[] = C_NULL; _SME_ASUM_ENTRY[] = C_NULL
    _SME_AXPY_ENTRY[] = C_NULL; _SME_SCAL_ENTRY[] = C_NULL; _SME_SYRK_ENTRY[] = C_NULL
    _SME_TRMM_ENTRY[] = C_NULL
    return nothing
end

# The Float32 route answers the same known question before its pointer is published, and for the
# same reason: a kernel that builds is not a kernel that is correct, and a geometry assumption that
# is wrong for this streaming vector length produces wrong numbers with no symptom. The reference
# accumulates in Float64 so the check is against the exact product rather than another Float32
# summation order; the tolerance is a Float32 one because the kernel's result is Float32.
#
# Shapes reach the edge paths: one whole register tile pair, then a ragged m, n and k together,
# which exercises the predicated edge tiles and the predicated ZA transpose.
function _sme_selftest32()
    L = _SME_L32
    gen(m, n) = Float32[i + 1000.0f0 * j for i in 1:m, j in 1:n]
    worst = 0.0
    for (m, n, k) in ((2 * _SME_MR32, 2 * _SME_NR32, L), (2 * _SME_MR32 + 1, 2 * _SME_NR32 + 3, L + 1))
        A = gen(m, k); B = gen(k, n)
        for a in (1.5f0,), b in (0.0f0, 0.5f0)
            C = gen(m, n)
            want = Float64(a) .* (Float64.(A) * Float64.(B)) .+ Float64(b) .* Float64.(C)
            got = copy(C)
            _gemm_sme_f32!(got, A, B, a, b, m, n, k, false, false)
            worst = max(worst, maximum(abs, Float64.(got) .- want) / maximum(abs, want))
        end
    end
    return worst
end


function _sme_init!()
    # The disjunction, for the reason the trampoline-builder guard gives: the Float32 gate is wider
    # than the Float64 one, so either feature alone is enough to have work to do here.
    (_SME_F64 || _SME_F32) || return nothing
    # `__init__` also runs inside the PRECOMPILE process, whose codegen targets the generic image
    # CPU. Building the trampoline there compiles the kernel into the image and fails on `rdsvl`.
    ccall(:jl_generating_output, Cint, ()) == 0 || return nothing
    # Both trampolines come from the builders at the end of this file, which carry the barrier or
    # drop it according to the compiling process's own target — see the block comment there.
    if _SME_F64
        try
            cf = _sme_entry_cf()
            _SME_TRAMPOLINE[] = cf
            _SME_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, cf)
        catch
            # A machine that advertises the feature but cannot build the kernel keeps the SIMD path.
            _SME_ENTRY[] = C_NULL
        end
    end
    if _SME_F32
        try
            cf32 = _sme_entry32_cf()
            _SME_TRAMPOLINE32[] = cf32
            _SME_ENTRY32[] = Base.unsafe_convert(Ptr{Cvoid}, cf32)
        catch
            _SME_ENTRY32[] = C_NULL
        end
    end
    try
        gf = _sme_gemv_cf()
        _SME_GEMV_TRAMPOLINE[] = gf
        _SME_GEMV_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, gf)
    catch
        _SME_GEMV_ENTRY[] = C_NULL
    end
    try
        tf = _sme_gemvt_cf()
        _SME_GEMVT_TRAMPOLINE[] = tf
        _SME_GEMVT_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, tf)
    catch
        _SME_GEMVT_ENTRY[] = C_NULL
    end
    try
        df = _sme_dot_cf()
        _SME_DOT_TRAMPOLINE[] = df
        _SME_DOT_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, df)
    catch
        _SME_DOT_ENTRY[] = C_NULL
    end
    try
        af = _sme_asum_cf()
        _SME_ASUM_TRAMPOLINE[] = af
        _SME_ASUM_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, af)
    catch
        _SME_ASUM_ENTRY[] = C_NULL
    end
    try
        rf = _sme_ger_cf()
        _SME_GER_TRAMPOLINE[] = rf
        _SME_GER_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, rf)
    catch
        _SME_GER_ENTRY[] = C_NULL
    end
    if _SME_F64
        try
            kf = _sme_syrk_cf()
            _SME_SYRK_TRAMPOLINE[] = kf
            _SME_SYRK_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, kf)
        catch
            _SME_SYRK_ENTRY[] = C_NULL
        end
        try
            mf = _sme_trmm_cf()
            _SME_TRMM_TRAMPOLINE[] = mf
            _SME_TRMM_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, mf)
        catch
            _SME_TRMM_ENTRY[] = C_NULL
        end
    end
    try
        xf = _sme_axpy_cf()
        _SME_AXPY_TRAMPOLINE[] = xf
        _SME_AXPY_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, xf)
    catch
        _SME_AXPY_ENTRY[] = C_NULL
    end
    try
        sf = _sme_scal_cf()
        _SME_SCAL_TRAMPOLINE[] = sf
        _SME_SCAL_ENTRY[] = Base.unsafe_convert(Ptr{Cvoid}, sf)
    catch
        _SME_SCAL_ENTRY[] = C_NULL
    end
    # The pointers are live now, so every kernel that built can be asked a question with a known
    # answer. `_sme_selftest` checks each published entry by itself and skips one that is null, so a
    # kernel that failed to build does not excuse the others from the check.
    if _SME_F64
        err = try
            _sme_selftest()
        catch e
            _sme_unpublish_f64!()
            rethrow(e)
        end
        if !(err < 1.0e-12)
            _sme_unpublish_f64!()
            # The message carries NO interpolated value and prints nothing. `__init__` is in the
            # trim graph, where `error("...$x...")` lowers to `print_to_string` over a
            # `Vararg{Any}` tuple and `--trim=safe` rejects it as an unresolved call; and IO here
            # would be a task-switch point in a kernel file, which `test/yield_lint.jl` guards.
            # The measured error is not lost — `_sme_selftest()` returns it, and the message says
            # so. An error PATH is where a dynamic `string(...)` is easiest to write and hardest to
            # notice: it never runs, so nothing but a linter ever objects.
            error(_SME_SELFTEST_MSG)
        end
    end
    # The Float32 route is checked SEPARATELY and fails separately: it has its own feature gate, its
    # own kernels and its own entry pointer, so a Float32 geometry fault must not take the Float64
    # path down with it, nor the reverse. The tolerance is a Float32 one -- about 8 ulp at these
    # depths -- where the Float64 check uses 1e-12.
    if _SME_ENTRY32[] !== C_NULL
        err32 = try
            _sme_selftest32()
        catch e
            _SME_ENTRY32[] = C_NULL
            rethrow(e)
        end
        if !(err32 < 1.0e-6)
            _SME_ENTRY32[] = C_NULL
            error(_SME_SELFTEST32_MSG)
        end
    end
    return nothing
end

# BOTH C DIMENSIONS MUST CARRY AT LEAST TWO TILES, and `k` is not part of that test. The kernel
# computes an `_SME_MR` x `_SME_NR` output tile; when C is narrower than a tile, most of ZA is
# written and thrown away, and no amount of `k` recovers it. Measured against the SIMD path it
# displaces (`bench/probes/sme_min_crossover.jl`), same operands, same process:
#
#     (m,n,k)        SME/SIMD        (m,n,k)        SME/SIMD
#     (64,64,8)        2.97          (8,8,64)         0.14
#     (32,32,64)       1.68          (64,8,8)         0.14
#     (64,64,64)       3.41          (2048,8,8)       0.34
#
# A thin `k` is fine — (64,64,8) is the fastest relative win in that table — so the criterion is
# `min(m, n)`, not `min(m, n, k)`, and testing `max(m, n, k)` alone admits exactly the shapes whose
# only large dimension is the one that does not help.
#
# THE SIZE CUT HAS TWO ARMS because the cost is tile occupancy, not size (see `_SME_MIN`): a shape
# that divides the panel exactly pays from `_SME_MIN_EXACT`, everything else has to reach `_SME_MIN`
# before its remainder panel is amortized.
# ONE FLOOR, NOT TWO. A ragged operand used to need a much higher floor than a tile-exact one,
# because its edge tiles each cost a separate macrokernel call — measured at 0.26 us apiece, of
# which only 0.037 was the scratch copy, the rest a prologue paid for ~0.05 us of work. The kernel
# predicates its edge tiles (`mrem`/`nrem` in `_sme_macro!`), so a ragged block is one call, and the
# reason for the second, higher floor is gone with it.
#
# Measured on an M6 at the sizes the old ragged floor rejected, forced SME against the path taken
# today: n=40 0.81x (loses), n=50 1.25x, n=72 1.92x, n=88 2.52x. The wins begin at 50 and n=40 is
# still excluded by `_SME_MIN_EXACT` = 48, so the surviving floor is the one that separates them.
# Tile-exact sizes already on SME are unchanged: n=64 0.99, n=80 1.00, n=96 1.04.
# A TILE-EXACT SHAPE HAS ITS OWN, LOWER FLOOR — it pays no remainder panel at all, so the only cost
# it carries above two whole tiles is the kernel's own prologue. `_SME_MIN_EXACT` is the floor for a
# RAGGED shape, which must also amortise the padded block; that separation is what the surviving
# floor above was measuring, and re-running the crossover dense (every n, not every other, for the
# reason the `_SME_MIN` note records) puts the exact floor two tiles down:
#
#     n         16    24    32    33    40    47    48    49    64    80    96
#     SME/NEON 1.42  0.29  4.92  0.66  0.93  1.43  6.84  1.36  7.15  9.00  9.42
#
# Exact multiples of MR win from 32 — n=32 measures 4.92x the path it was declining to — while
# ragged shapes do not turn until ~47, which `_SME_MIN_EXACT` = 3*MR already separates. Lowering the
# single floor to 32 instead would admit n=33 at 0.66 and n=40 at 0.93.
#
# ⚠ Those ragged figures were 0.44 / 0.67 / 0.96 at n=49 / 65 / 81 when the floor was last set. They
# moved because gemm now reads its operands in place; see the stale-calibration note in
# `_SYR2K_SME_MIN`. This predicate is the same kind of frozen comparison and wants re-running
# whenever the kernel under it changes.
@inline function _sme_tile_ok(m, n)
    min(m, n) >= 2 * _SME_MR || return false
    (m % _SME_MR == 0 && n % _SME_MR == 0) && return true
    return max(m, n) >= _SME_MIN_EXACT
end

# Float32 size floors, as multiples of the Float32 register tile so no precision-specific literal
# is written down. There is ONE floor here against the Float64 path's two: `_SME_MIN` has no reader
# outside comments, and a preference that silently does nothing is the same hazard as a feature gate
# that silently reads false, so the Float32 side carries only the cut its predicate consults.
#
# The multiplier matches the Float64 one for a MEASURED reason rather than by inheritance — see the
# k = 10 row of the table on `_sme_tile_ok32`, where ragged shapes at 1.25 and 1.5 tiles lose 0.34x
# and 0.48x.
#
# PDM: Measured — the occupancy crossover for ragged Float32 shapes, a multiple of `_SME_MR32` chosen over depth as well as extent. | tune: none — orphaned; sweep
const _SME_MIN_EXACT32 = @load_preference("sme_min_exact32", 3 * _SME_MR32)::Int

# The Float32 twin of `_sme_tile_ok`, admitting ONE whole register tile each way where the Float64
# path requires two. The candidate set is multiples of `_SME_MR32`; WHICH multiple is a MEASURED
# selection, because the assumption that the occupancy crossover scales with the register tile does
# not survive contact with the hardware.
#
# Square Float32, this route against the SIMD path it displaces, median of interleaved runs:
#
#     m = n        24     32     40     48
#     k = 10     0.77   1.78   0.34   0.48
#     k = 64     0.61   1.15   1.12   1.38
#     k = 256    0.91   2.24   1.47   1.74
#
# ONE WHOLE TILE PAYS AT EVERY DEPTH and nothing below it does, so the first clause is one tile.
# The thin shapes say it more loudly: at n = 4096, k = 64, m = 32 reaches 7.8x and m = 48 reaches
# 8.5x, both of which a two-tile floor declines.
#
# THE RAGGED ARM STAYS AT `_SME_MIN_EXACT32`, and the k = 10 row is why, rather than inheritance:
# 40 and 48 carry one predicated edge tile, and at that depth the edge costs more than the tile
# earns — 0.34 and 0.48, a worse loss than anything this floor refuses elsewhere. Both win at k = 64
# and k = 256, so the floor gives up a 1.1x–1.7x gain to refuse a 3x loss. That is the right
# direction for a floor that cannot see k.
@inline function _sme_tile_ok32(m, n)
    min(m, n) >= _SME_MR32 || return false
    (m % _SME_MR32 == 0 && n % _SME_MR32 == 0) && return true
    return max(m, n) >= _SME_MIN_EXACT32
end

# Both precisions, each gated on its OWN feature constant, its OWN tile floor and its OWN
# published entry pointer. The Float32 gate is the wider of the two -- the 32-bit outer product is
# base SME where the 64-bit one is an extension -- so neither implies the other and neither arm may
# borrow the other's guard. `T === Float64` and `T === Float32` are compile-time tests, so a call
# site of either precision keeps exactly one branch and no runtime type check.
#
# `_all_eltype`: the drivers pass `pointer(A)` to a `ccall` slot typed `Ptr{T}`, and a pointer of
# another element type converts to it by reinterpretation, so all three operands must hold `T`.
@inline _sme_eligible(::Type{T}, m, n, k, tA, tB, cA, cB, C, A, B) where {T} =
    !cA && !cB && _all_eltype(T, C, A, B) && _strided1(C) && _strided1(A) && _strided1(B) && (
    (T === Float64 && _SME_F64 && _sme_tile_ok(m, n) && _SME_ENTRY[] !== C_NULL) ||
        (T === Float32 && _SME_F32 && _sme_tile_ok32(m, n) && _SME_ENTRY32[] !== C_NULL)
)

# AN SME-ELIGIBLE CALL IS NOT COLUMN-SPLIT, for the same reason a Strassen call is not: splitting it
# does not divide the work between units, it queues the workers behind one of them. The coprocessor
# is SHARED BY THE CLUSTER, so `nw` chunks that each route back into `_gemm_core_body!` all contend
# for the same hardware. Measured on an M6 at n=4096, Float64: 503 GFLOP/s with this guard against
# 301 without it (six workers, one unit) and 177 for the threaded NEON path that the guard declines.
#
# The threaded entry is the ONLY place this can be decided. A guard inside `_gemm_core_body!` is too
# late — `_gemm_threaded!` reaches that body once per chunk through `_gemm_run_chunk`, so by then the
# split has already happened.
@inline _sme_owns(::Type{T}, m, n, k, tA, tB, cA, cB, C, A, B) where {T} =
    _sme_eligible(T, m, n, k, tA, tB, cA, cB, C, A, B)

# Bumped once per SME gemm, and read by the threading liveness gate: a call this guard takes away
# from the pool has to show that the coprocessor ran instead. Once per call against milliseconds of
# kernel, so it costs nothing measurable; it is the SME counterpart of the pool's `gen` word.

# ══ GEMV ═══════════════════════════════════════════════════════════════════════════════════════
# y = alpha*A*x + beta*y, A column-major Float64.
#
# A DIFFERENT MECHANISM FROM THE GEMM ABOVE, found by elimination. The coprocessor is fast only
# when it accumulates into ZA and slow at ordinary vector arithmetic. Measured on an M6, one
# buffer, four independent chains throughout:
#
#     fadd into z registers ........   66.6 GB/s   (UNCHANGED by 4x wider loads)
#     NEON, 8 accumulators .........  136
#     fmla into ZA, ONE slice group .  256.7
#     fmla into ZA, FOUR groups ..... 1013         (Accelerate reaches 977)
#
# The decisive row is the second: quadrupling bytes per instruction moved the result by 0.1 GB/s,
# which proves the 66.6 wall is the ADD, not the load port. `fmopa` cannot serve here either — it
# reads at most 64 B per instruction, so at one per cycle its ceiling is ~250 GB/s.
#
# So `y` LIVES in ZA while the columns of A stream past: one round trip through the unit instead
# of one per column. Four independent slice groups rather than one is worth 4x, because every
# `fmla` into the same slice is a serial dependency chain.
#
# ⚠ THE vg1x4 SLICE ARGUMENT IS A GROUP SELECTOR, NOT A VECTOR INDEX. Passing `4g` happens to work
# at four groups — those values are distinct and in range — and silently produces WRONG RESULTS at
# eight and sixteen. Consecutive indices 0..NG-1 are correct.
function _gemv_ir(ng::Int, acc::Bool = true, L::Int = _SME_L)
    # ZA HOLDS 8L VECTORS AND A vgx4 GROUP INDEX IS REDUCED MOD 2L BY THE HARDWARE, so a group count
    # above 2L aliases onto low groups and silently sums the wrong rows into y. That is the same
    # wrap the slice-argument note above records, reached the other way. Refuse it here rather than
    # let a machine with a narrower streaming vector build a kernel that returns wrong answers.
    ng <= 2 * L || throw(
        ArgumentError(
            "SME gemv: $ng slice groups exceeds the $(2L) that ZA can address at $L lanes"
        )
    )
    q = Char(34)
    T4 = "{ <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double> }"
    rb = 4 * L * ng                   # rows of y per block: ng groups of four L-lane vectors
    io = IOBuffer()
    print(
        io, """
        declare void @llvm.aarch64.sme.za.enable()
        declare void @llvm.aarch64.sme.za.disable()
        declare void @llvm.aarch64.sme.zero(i32)
        declare target($(q)aarch64.svcount$(q)) @llvm.aarch64.sve.ptrue.c64()
        declare $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64(target($(q)aarch64.svcount$(q)), ptr)
        declare void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32, <vscale x 2 x double>,
          <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>)
        declare $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32)

        define void @entry(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %n, double %alpha, i64 %nb) {
          call void @k(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %n, double %alpha, i64 %nb)
          ret void
        }

        define internal void @k(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %n, double %alpha, i64 %nb) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %pn = call target($(q)aarch64.svcount$(q)) @llvm.aarch64.sve.ptrue.c64()
          %anyb = icmp sgt i64 %nb, 0
          br i1 %anyb, label %blk, label %fin

        blk:
          %b = phi i64 [ 0, %entry ], [ %bn, %bend ]
          %boff = mul nsw i64 %b, $rb
          %ablk = getelementptr inbounds double, ptr %a, i64 %boff
          %yblk = getelementptr inbounds double, ptr %y, i64 %boff
          call void @llvm.aarch64.sme.zero(i32 255)
          %anyc = icmp sgt i64 %n, 0
          br i1 %anyc, label %col, label %rd

        col:
          %j = phi i64 [ 0, %blk ], [ %jn, %col ]
          %xp = getelementptr inbounds double, ptr %x, i64 %j
          %xs = load double, ptr %xp, align 8
          %xa = fmul double %xs, %alpha
          %e0 = insertelement <vscale x 2 x double> poison, double %xa, i32 0
          %bc = shufflevector <vscale x 2 x double> %e0, <vscale x 2 x double> poison, <vscale x 2 x i32> zeroinitializer
          %co = mul nsw i64 %j, %lda
          %cp = getelementptr inbounds double, ptr %ablk, i64 %co
        """
    )
    for g in 0:(ng - 1)
        println(io, "  %p$g = getelementptr inbounds double, ptr %cp, i64 $(4 * L * g)")
        println(io, "  %r$g = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64(target($(q)aarch64.svcount$(q)) %pn, ptr %p$g)")
        for k in 0:3
            println(io, "  %w$(g)_$k = extractvalue $T4 %r$g, $k")
        end
        println(io, "  call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32 $g,")
        println(io, "    <vscale x 2 x double> %w$(g)_0, <vscale x 2 x double> %w$(g)_1,")
        println(io, "    <vscale x 2 x double> %w$(g)_2, <vscale x 2 x double> %w$(g)_3, <vscale x 2 x double> %bc)")
    end
    print(
        io, """
          %jn = add nuw nsw i64 %j, 1
          %cdone = icmp eq i64 %jn, %n
          br i1 %cdone, label %rd, label %col

        rd:
        """
    )
    for g in 0:(ng - 1)
        println(io, "  %o$g = call $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32 $g)")
        for k in 0:3
            off = 4 * L * g + L * k
            println(io, "  %z$(g)_$k = extractvalue $T4 %o$g, $k")
            println(io, "  %yp$(g)_$k = getelementptr inbounds double, ptr %yblk, i64 $off")
            if acc
                println(io, "  %yv$(g)_$k = load <vscale x 2 x double>, ptr %yp$(g)_$k, align 8")
                println(io, "  %ys$(g)_$k = fadd <vscale x 2 x double> %yv$(g)_$k, %z$(g)_$k")
                println(io, "  store <vscale x 2 x double> %ys$(g)_$k, ptr %yp$(g)_$k, align 8")
            else
                # beta == 0: ZA already holds exactly alpha*A*x for these rows, so store it. The
                # accumulate form costs a y-load and an fadd per vector -- both z-register ops at
                # ~4 cycles -- and forces a fill!(y, 0) pass beforehand.
                println(io, "  store <vscale x 2 x double> %z$(g)_$k, ptr %yp$(g)_$k, align 8")
            end
        end
    end
    print(
        io, """
          br label %bend

        bend:
          %bn = add nuw nsw i64 %b, 1
          %bdone = icmp eq i64 %bn, %nb
          br i1 %bdone, label %fin, label %blk

        fin:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }

        attributes #0 = { noinline "aarch64_inout_za" "aarch64_pstate_sm_body"
          "target-features"="+sme,+sme2,+sme-f64f64" }
        """
    )
    return String(take!(io))
end

# One kernel per group count, each looping over its own row blocks internally so streaming mode is
# entered ONCE per call rather than once per block. The remainder is handled by SMALLER ZA blocks,
# not a scalar loop: the scalar tail was the dominant cost whenever m was not a multiple of the
# block (0.08x Accelerate at m=256, 0.17x at m=768) and only a scrap below one vector group stays
# scalar now.
#
# Built even where SME is absent — the strings are constructed, never executed; every entry point
# is gated on `_SME_F64`, exactly as the gemm IR above.
# Rows per ZA vector group: four vectors of `_SME_L` doubles, the smallest block the kernel emits.
const _SME_GEMV_BLK = 4 * _SME_L

# THE LADDER IS BOUNDED BY WHAT ZA CAN ADDRESS, NOT BY A LITERAL. ZA holds 8L vectors and a vgx4
# group index is reduced MOD 2L, so `2L` groups is the largest kernel that addresses distinct rows;
# above it the groups alias and rows are summed into the wrong place, silently. At the 512-bit
# streaming length of an M4-class chip L is 8 and this is 16 groups of 32 rows — the 512-row block
# the ladder used to name as a literal. On a 256-bit part it is 8 groups, and the literal would have
# been wrong by a factor of two with no symptom but bad numbers.
const _SME_GEMV_NGMAX = 2 * _SME_L
const _SME_GEMV_NGS = Tuple(1 << i for i in 0:(ndigits(_SME_GEMV_NGMAX, base = 2) - 1))

const _SME_GEMV_IR = Dict{Tuple{Int, Bool}, String}(
    (ng, acc) => _gemv_ir(ng, acc) for ng in _SME_GEMV_NGS, acc in (true, false)
)

for ng in _SME_GEMV_NGS, acc in (true, false)
    nm = Symbol(acc ? "_sme_gemv_acc" : "_sme_gemv_sto", ng)
    ir = _SME_GEMV_IR[(ng, acc)]
    @eval @inline $nm(y, a, l, x, n, al, nb) = Base.llvmcall(
        ($ir, "entry"), Cvoid,
        Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Float64, Int64},
        y, a, Int64(l), x, Int64(n), al, Int64(nb)
    )
end

# Dispatch on the GROUP COUNT, which is what the kernel is parameterised by; the caller converts a
# row block to groups. A chain of `==` over the detected set keeps this a compile-time ladder rather
# than a dynamic lookup, and it cannot drift from `_SME_GEMV_NGS` because it is generated from it.
@eval @inline function _sme_gemv_run_ng(ng::Int, y, a, l, x, n, al, nb, store::Bool)
    $(
        Expr(
            :block, (
                quote
                    if ng == $g
                        return store ? $(Symbol("_sme_gemv_sto", g))(y, a, l, x, n, al, nb) :
                            $(Symbol("_sme_gemv_acc", g))(y, a, l, x, n, al, nb)
                    end
                end for g in _SME_GEMV_NGS
            )...
        )
    )
    return nothing
end

@inline _sme_gemv_run(rb::Int, y, a, l, x, n, al, nb, store::Bool) =
    _sme_gemv_run_ng(rb ÷ _SME_GEMV_BLK, y, a, l, x, n, al, nb, store)

# The work below which a ZA-resident y costs more than it saves. The cost is the ZA fill and the
# readback, both O(m) and both paid whatever n is, against a stream of m*n elements — so the
# criterion is the PRODUCT, not either dimension. Measured against the SIMD column-panel kernel it
# displaces, forced SME arm, one process (`bench/probes/sme_gemv_min_crossover.jl`):
#
#     m \ n      4      8     16     32     64    128    256    512
#       32    0.09   0.19   0.30   0.48   0.75   1.12   1.46   1.77
#       96    0.17   0.31   0.55   0.94   1.49   2.02   3.49   3.46
#      128    0.37   0.67   1.09   1.70   2.63   3.18   6.52   7.50
#      512    0.90   1.49   2.32   4.07   8.69  11.77   9.51   8.82
#     1024    1.37   2.12   3.69   7.60  10.40  10.62  12.45   8.77
#
# DERIVING THIS ON ONE n WOULD HAVE BEEN WRONG: an m-only sweep at n=512 put the cut at 96 rows, and
# that admitted 35 shapes at n=64 that run as slow as 0.82 of the path they displaced.
#
# THE FLOOR OF THE LEVEL-2 ROUTES ON THE MATRIX UNIT IS ONE NUMBER OF ELEMENTS MOVED: half of L1.
# gemv moves m*n elements (A is read once), ger 2*m*n (A is read and written), trmv n*n/2 (one
# triangle); each of the three goes to the unit when its count reaches this constant and its own
# geometric conditions hold. With 128 KiB of L1 that is 8192 elements: gemv from order 91, ger from
# 64, trmv from 128.
#
# Half of L1 stands in for "enough work to pay for waking the unit". A call that reaches the
# unit after about 0.2 microseconds without unit work costs 0.6 to 0.9 microseconds more than one
# that follows another unit call directly, and the wake time itself cannot be detected. The
# constant is fitted on one Apple part. Measured there, one thread, time on the core over time on
# the unit (above 1 the unit wins), operands restored by the core before every call, called back
# to back | after 1 microsecond of memory work on the core:
#     order      64          96          128         192         256
#     gemv    0.69|0.21   0.35|0.50   0.63|0.83   1.48|1.70   2.19|2.41
#     ger     0.58|0.54   1.36|1.32   2.00|1.76   2.76|2.56   3.12|3.03
#     trmv        -       0.48|0.60   0.68|0.80   1.23|1.41   1.90|2.23
# In a loop of calls with nothing between them the unit wins from smaller orders; the floor
# is set for a caller whose core works between the calls.
# PDM: Derived — formula over detected consts: half of L1 in elements, `_L1_BYTES ÷ (2 * sizeof(Float64))`, the elements a gemv, ger or trmv must move before waking the matrix unit pays; fitted on one Apple part.
const _SME_GEMV_MINWORK = @load_preference(
    "sme_gemv_minwork",
    _L1_BYTES ÷ (2 * sizeof(Float64))
)::Int

# A NON-MULTIPLE IS ADMISSIBLE ONLY WITH beta == 0. Its trailing rows are covered by an overlapping
# full block, which recomputes rows it shares with the previous one -- sound when those rows are
# STORED with the value they already hold, and wrong when they are accumulated into, because the
# overlap would add alpha*A*x twice. The scalar loop that served the tail before dominated the call
# long before it was a small fraction of the rows (m=40 at 0.45 of the SIMD path, m=144 at 0.90).
#
# THEREFORE THIS KERNEL MAY NEVER BE GIVEN A PARTITIONED ROW RANGE. The overlap is sound only
# because the rows it recomputes already hold the value being rewritten, which is a statement about
# the WHOLE call: two row bands that each extend their own trailing block overlap each other's rows
# and both write them, and nothing about `beta == 0` makes that ordering safe. A threaded gemv-N
# splits rows — that is its write-disjoint axis, since rows of A map to elements of y — so the split
# and this kernel are mutually exclusive by construction.
#
# The rule that keeps them apart is the one `_sme_owns` states for gemm: decide SME ownership at the
# threaded ENTRY, before any split, and run an owned call serially. It is also the faster answer on
# this hardware — one coprocessor shared by the cluster, measured 503 owned vs 301 split at n=4096 —
# so there is no case where splitting an eligible call is worth reopening this.
#
# Two size-keyed terms below would ALSO misroute a chunk if one ever reached them: `m * n` can fall
# under `_SME_GEMV_MINWORK` for a slice of a call that clears it whole, and `m % _SME_GEMV_BLK`
# flips with the band height. Both are moot under the entry rule above, and neither is worth a route
# parameter — an unused argument on a hot predicate is not free (see `_trsm!`'s ninth-parameter note).
# ⚠ THE `m % _SME_GEMV_BLK` TERM WAS A 10x CLIFF ON ACCUMULATE, AND IT IS GONE. It used to read
# `(m % _SME_GEMV_BLK == 0 || iszero(beta))`, so any `y += A*x` whose row count was not a whole number
# of blocks left SME entirely for the SIMD path. Measured, m=629 (629 % 32 = 21), beta=1 against beta=0:
#
#     n        128     160    2186
#     beta=0  1.09    1.34   16.06 us   (SME)
#     beta=1 10.35   13.42   99.42 us   (SIMD)
#     ratio   9.5x   10.0x    6.2x
#
# At m=640 there is no cliff at all (0.99 against 0.91 us), so this was purely the row-count term.
# The accumulate path never needed it: it uses the DESCENDING LADDER below, which does not overlap, and
# its scalar row tail accumulates — both already correct for a ragged m. Only STORE mode needs whole
# blocks, and store mode is the `iszero(beta)` branch that the term already admitted.
# Found because a real solver (PureQP, a QR working set) issues `y += A*x` at m=629 on nearly every
# call and was taking the SIMD path on all of them.
@inline _sme_gemv_shape_ok(m, n, beta) =
    m * n >= _SME_GEMV_MINWORK && m >= _SME_GEMV_BLK

# The kernel reads y and A as raw column-major Float64 with unit row stride, and x contiguously.
# ⚠ THIS KERNEL'S RATE IS GOVERNED BY ROWS, NOT BY TOTAL WORK, AND THE FLOOR ABOVE DOES NOT SAY SO.
# Measured through `_sme_gemv!`, Float64, β=1, every block resident, GB/s of A:
#
#     rows \ cols      64    128    256    512   1024
#         32           75    123    165    198    229
#         64          225    175    261    475    510
#        128          126    218    336    503    629
#        256          511    672    783    862    908
#        512          647    790    891    953    986
#
# So m >= 256 is where it performs, and below that it gives up 2-5x however many columns follow. Two
# consequences worth knowing before tuning anything that calls it:
#
#   * A SMALL-n SQUARE gemv IS NOT SLOW BECAUSE IT IS SMALL. At m=n=64 the kernel reaches 225 GB/s and
#     at m=n=512 it reaches 953 — the same kernel, the same residency, four times the rows.
#   * NO TRIANGULAR COVER ESCAPES IT. A block of the strictly-upper triangle with m >= 256 must sit in
#     the top-right corner, so the blocks nearest the diagonal are short BY CONSTRUCTION. That is why
#     `_trmv_split!`'s cover aggregates 283 GB/s out of blocks that individually reach 725: at n=512 the
#     recursive cover is one 256x256 at 783 plus two 128x128 at 218 and four 64x64 at 225, and the
#     staircase alternative is worse (its panels are 64 columns wide, and narrow costs rows).
@inline _sme_gemv_eligible(::Type{T}, m, n, trans, cj, A, x, y, incx, incy, beta) where {T} =
    T === Float64 && _SME_F64 && !trans && !cj && incx == 1 && incy == 1 &&
    eltype(x) === Float64 && eltype(y) === Float64 &&
    _strided1(A) && _dense1(x) && _dense1(y) &&
    _sme_gemv_shape_ok(m, n, beta) && n > 0 && _SME_GEMV_ENTRY[] !== C_NULL


# THE KERNEL MUST NOT ENTER THE PACKAGE IMAGE, and a runtime guard cannot achieve that: codegen
# happens when the caller is COMPILED, not when it runs, so a concrete call from `level2.jl` is
# enough to make the precompile process emit SME2 intrinsics for a generic image CPU and abort with
# `Cannot select: intrinsic llvm.aarch64.sve.ptrue.c64`. Measured, not feared.
#
# So gemv takes the same barrier the gemm path uses: the body is reached only through a function
# POINTER resolved at load time, which inference sees as an opaque `Ptr`. Every argument is
# `Ptr`/`Int`/`Float64`, so the `ccall` boxes nothing.
#
# ⚠ THE CROSSING COSTS ~90-110 ns, AND IT IS THE C ABI MEETING A BODY THAT USES ZA. Calling
# `_sme_gemv_cabi` directly — same body, same kernels, every argument a runtime value so nothing folds:
#
#     m, n            64,64   256,256
#     through pointer  169.7     684.8 ns
#     called directly   67.5     594.6
#
# A bare `za.enable` + `ptrue.c64` + `za.disable` region as a direct `llvmcall` is 12.5 ns, so ZA
# itself is nearly free. What costs is crossing INTO a body that then uses it: a `@cfunction` over a
# body with no ZA work costs +8 ns, and over a body with ONE real kernel +97. Six candidates are
# eliminated — do not re-run them:
#
#   * NOT constant folding: runtime versus literal args moves the direct arm 2 ns.
#   * NOT inlining: `_sme_gemv_cabi` marked `@noinline` still measures 67.5 direct against 169.7.
#   * NOT argument count: +8 ns at one argument and +8 at eight.
#   * NOT the signature: a trivial body under the real mixed signature costs +8.3.
#   * NOT the number of streaming regions: one reachable kernel costs +96.9, all ten +95.7.
#   * NOT the witness counter alone — but it is a SECOND ~95 ns cost that OVERLAPS this one. A
#     `Threads.atomic_add!` on a counter the kernel's stream has evicted costs +69 to +135 ns; a plain
#     `Ref{Int}` increment costs 0. Removing EITHER cost alone changes nothing end to end, because each
#     hides the other; both must go.
#
# ⛔ AND BOTH WAYS OUT ARE BLOCKED, BY DIFFERENT PARTS OF THE BUILD. Measured, not assumed:
#
#   * A DIRECT call is what inference resolves, and precompilation then codegens the kernel for the
#     generic image CPU: `LLVM ERROR: Cannot select: intrinsic llvm.aarch64.sve.ptrue.c64`. A
#     `Ref{typeof(f)}` is the same thing — its eltype is a singleton, so `code_typed` shows one static
#     `:invoke` — and aborts identically.
#   * A DYNAMIC call through a `Ref{Any}` precompiles fine and is as fast as a direct one, and with the
#     arguments written into ONE preallocated per-thread struct it allocates nothing. With both costs
#     removed that way, gemv-N at m=n=64 measured 168 -> 71 ns and n=128 261 -> 180. But
#     `juliac --trim` cannot resolve a dynamic dispatch and the authoritative build fails.
#
# So the prize is ~2.4x on every small-n SME call — gemv-N at n=64 gates 0.48 and would gate above 1 —
# and taking it needs a call that inference cannot resolve at precompile time but `--trim` can resolve
# at build time. That is a toolchain problem, not a kernel one.

# ── STORE-MODE ROW BLOCK WIDTH: WASTE AGAINST WIDTH ─────────────────────────────────────────────────
# The overlapping-block scheme below covers a ragged `m` by running the WIDEST block twice, so the rows
# actually streamed are `ceil(m/rb)*rb` and the redundancy is worst when m sits just above a block
# boundary. Measured at n=160, store mode, rows actually run against m:
#
#     m        512   544   629   700  1024  1100  1536  2048  2186
#     at rb=512 1.00  1.88  1.63  1.46  1.00  1.40  1.00  1.00  1.17
#
# m=629 streams 1024 rows to compute 629. Taking the widest rb unconditionally pays that, and width is
# not worth 1.6x of redundant work: the same shape at rb=128 runs 1.02x the rows and measures 1.24x
# faster END TO END through `gemv!`. So the width is chosen to minimise `rows * weight(ng)` instead.
#
# The weights are 100/(relative rate) by group count, measured through `_sme_gemv_run` at m=2048,
# n=160 — a shape with NO overlap waste, so width is the only variable:
#
#     ng        1     2     4     8    16
#     rb       32    64   128   256   512
#     us    10.28  5.62  3.33  2.86  2.71
#     weight  379   207   123   106   100
#
# That rule reproduces the measured best width at ALL TWELVE m values swept (100, 200, 300, 512, 544,
# 629, 700, 1024, 1100, 1536, 2048, 2186) — it keeps rb=512 wherever m is a whole number of blocks and
# narrows only where the waste pays for it. Gains through `gemv!`: 1.18-1.28x for m in 300..700, 1.09x
# at 1100, and nothing (by construction) at 512, 1024, 1536, 2048.
# PDM: Measured — relative cost of a row block by group count; it is the rate curve of this kernel's memory-level parallelism and no formula over cache sizes predicts it. | tune: sweep rb at an m with no overlap waste
const _SME_GEMV_RBW = (379, 207, 123, 106, 100)   # req8-ok: measured rate curve, table above

# Widest-is-not-best: minimise streamed rows weighted by the width's own cost. The widest width stays
# the DEFAULT and a narrower one has to beat it by a MARGIN. The weights are fitted at one n, and
# without the margin two near-ties flipped the wrong way and cost 4% each — m=2186 n=629, and square
# n=2100 where A is past L2 and the wider block streams better than the weights predict.
@inline function _sme_gemv_store_rb(m::Int)
    ng = 1
    while 2 * ng * _SME_GEMV_BLK <= m && 2 * ng <= _SME_GEMV_NGMAX
        ng *= 2
    end
    wide = ng * _SME_GEMV_BLK
    nbw = m ÷ wide
    # The weights are measured for the group counts of an 8-lane vector; a longer vector has wider
    # groups than the table, and those take the widest measured weight.
    wide_c = (nbw * wide + (nbw * wide < m ? wide : 0)) *
        _SME_GEMV_RBW[min(1 + trailing_zeros(ng), length(_SME_GEMV_RBW))]
    best_rb = wide
    g = 1
    i = 1
    while g <= _SME_GEMV_NGMAX && i <= length(_SME_GEMV_RBW)
        rb = g * _SME_GEMV_BLK
        if rb <= m && rb != wide
            nb = m ÷ rb
            c = (nb * rb + (nb * rb < m ? rb : 0)) * _SME_GEMV_RBW[i]
            if c * 10 < wide_c * 9
                wide_c = c * 10 ÷ 9
                best_rb = rb
            end
        end
        g <<= 1
        i += 1
    end
    return best_rb
end
# ══ trmv, upper, not transposed, on ZA ═══════════════════════════════════════════════════════
# `x := U*x` with the mechanism of the gemv above: a block of `rb = 4L*ng` rows of the result
# lives in ZA while the columns from the block's first row to `n` stream past. A column right of
# the block's diagonal part is loaded whole. A column `j` inside it is loaded whole for the vector
# groups above the group that holds row `j`, under a prefix predicate for that group (rows down to
# `j`, or to `j - 1` for a unit diagonal, whose `x[j]` the kernel adds after the readback), and
# not at all below it, so the other triangle is never read into the sum.
# The kernel copies x to `xi` first and reads only the copy, so the blocks store into x itself
# and the last block, which starts at `n - rb` when `n` is not a whole number of blocks, may
# overlap the one before it: both compute the shared rows from the same inputs.
function _trmvu_ir(ng::Int, L::Int = _SME_L)
    ng <= 2 * L || throw(ArgumentError("SME trmv: $ng slice groups exceeds the $(2L) that ZA can address"))
    q = Char(34)
    V = "<vscale x 2 x double>"
    T4 = "{ $V, $V, $V, $V }"
    CT = "target($(q)aarch64.svcount$(q))"
    gb = 4 * L                        # rows of one vector group
    rb = gb * ng
    out = String[]
    push!(
        out, """
        declare void @llvm.aarch64.sme.za.enable()
        declare void @llvm.aarch64.sme.za.disable()
        declare void @llvm.aarch64.sme.zero(i32)
        declare $CT @llvm.aarch64.sve.ptrue.c64()
        declare $CT @llvm.aarch64.sve.whilelt.c64(i64, i64, i32)
        declare $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($CT, ptr)
        declare void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32, $V, $V, $V, $V, $V)
        declare $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32)

        define void @entry(ptr %xo, ptr %a, i64 %lda, ptr %xi, i64 %n, i64 %isunit) {
          call void @k(ptr %xo, ptr %a, i64 %lda, ptr %xi, i64 %n, i64 %isunit)
          ret void
        }

        define internal void @k(ptr %xo, ptr %a, i64 %lda, ptr %xi, i64 %n, i64 %isunit) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %pn = call $CT @llvm.aarch64.sve.ptrue.c64()
          %unit = icmp ne i64 %isunit, 0
          %nl = sub nsw i64 %n, $L
          br label %cpy

        cpy:
          %ci = phi i64 [ 0, %entry ], [ %cin, %cpy ]
          %cs = getelementptr inbounds double, ptr %xo, i64 %ci
          %cv = load $V, ptr %cs, align 8
          %cd = getelementptr inbounds double, ptr %xi, i64 %ci
          store $V %cv, ptr %cd, align 8
          %cin = add nuw nsw i64 %ci, $L
          %cm = icmp sle i64 %cin, %nl
          br i1 %cm, label %cpy, label %cpt

        cpt:
          %ts = getelementptr inbounds double, ptr %xo, i64 %nl
          %tv = load $V, ptr %ts, align 8
          %td = getelementptr inbounds double, ptr %xi, i64 %nl
          store $V %tv, ptr %td, align 8
          %nb0 = add nsw i64 %n, $(rb - 1)
          %nb = sdiv i64 %nb0, $rb
          %rlast = sub nsw i64 %n, $rb
          br label %blk

        blk:
          %b = phi i64 [ 0, %cpt ], [ %bn, %rd ]
          %rowt = mul nsw i64 %b, $rb
          %rsm = icmp slt i64 %rowt, %rlast
          %row = select i1 %rsm, i64 %rowt, i64 %rlast
          %ablk = getelementptr inbounds double, ptr %a, i64 %row
          %oblk = getelementptr inbounds double, ptr %xo, i64 %row
          %iblk = getelementptr inbounds double, ptr %xi, i64 %row
          call void @llvm.aarch64.sme.zero(i32 255)
          br label %dg0
        """
    )
    # Columns of the diagonal part whose row `j` lies in vector group `gp`.
    for gp in 0:(ng - 1)
        nxt = gp == ng - 1 ? "fpre" : "dg$(gp + 1)"
        prev = gp == 0 ? "blk" : "dg$(gp - 1)"
        push!(
            out, """

            dg$gp:
              %d_c$gp = phi i64 [ 0, %$prev ], [ %d_cn$gp, %dg$gp ]
              %d_j$gp = add nuw nsw i64 %d_c$gp, $(gb * gp)
              %d_jr$gp = add nsw i64 %d_j$gp, %row
              %d_xp$gp = getelementptr inbounds double, ptr %iblk, i64 %d_j$gp
              %d_xs$gp = load double, ptr %d_xp$gp, align 8
              %d_e$gp = insertelement $V poison, double %d_xs$gp, i32 0
              %d_bc$gp = shufflevector $V %d_e$gp, $V poison, <vscale x 2 x i32> zeroinitializer
              %d_co$gp = mul nsw i64 %d_jr$gp, %lda
              %d_cp$gp = getelementptr inbounds double, ptr %ablk, i64 %d_co$gp
              %d_cq$gp = add nuw nsw i64 %d_c$gp, 1
              %d_cnt$gp = select i1 %unit, i64 %d_c$gp, i64 %d_cq$gp
              %d_pm$gp = call $CT @llvm.aarch64.sve.whilelt.c64(i64 0, i64 %d_cnt$gp, i32 4)
            """
        )
        for g in 0:gp
            t = "$(gp)_$g"
            push!(out, "  %d_p$t = getelementptr inbounds double, ptr %d_cp$gp, i64 $(gb * g)" * "\n")
            push!(out, "  %d_r$t = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($CT %$(g == gp ? "d_pm$gp" : "pn"), ptr %d_p$t)" * "\n")
            for k in 0:3
                push!(out, "  %d_w$(t)_$k = extractvalue $T4 %d_r$t, $k" * "\n")
            end
            push!(out, "  call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32 $g," * "\n")
            push!(out, "    $V %d_w$(t)_0, $V %d_w$(t)_1, $V %d_w$(t)_2, $V %d_w$(t)_3, $V %d_bc$gp)" * "\n")
        end
        push!(
            out, """
              %d_cn$gp = add nuw nsw i64 %d_c$gp, 1
              %d_cd$gp = icmp eq i64 %d_cn$gp, $gb
              br i1 %d_cd$gp, label %$nxt, label %dg$gp
            """
        )
    end
    push!(
        out, """

        fpre:
          %jf = add nsw i64 %row, $rb
          %anyc = icmp slt i64 %jf, %n
          br i1 %anyc, label %col, label %rd

        col:
          %j = phi i64 [ %jf, %fpre ], [ %jn, %col ]
          %xp = getelementptr inbounds double, ptr %xi, i64 %j
          %xs = load double, ptr %xp, align 8
          %e0 = insertelement $V poison, double %xs, i32 0
          %bc = shufflevector $V %e0, $V poison, <vscale x 2 x i32> zeroinitializer
          %co = mul nsw i64 %j, %lda
          %cp = getelementptr inbounds double, ptr %ablk, i64 %co
        """
    )
    for g in 0:(ng - 1)
        push!(out, "  %p$g = getelementptr inbounds double, ptr %cp, i64 $(gb * g)" * "\n")
        push!(out, "  %r$g = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($CT %pn, ptr %p$g)" * "\n")
        for k in 0:3
            push!(out, "  %w$(g)_$k = extractvalue $T4 %r$g, $k" * "\n")
        end
        push!(out, "  call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32 $g," * "\n")
        push!(out, "    $V %w$(g)_0, $V %w$(g)_1, $V %w$(g)_2, $V %w$(g)_3, $V %bc)" * "\n")
    end
    push!(
        out, """
          %jn = add nuw nsw i64 %j, 1
          %cdone = icmp eq i64 %jn, %n
          br i1 %cdone, label %rd, label %col

        rd:
        """
    )
    for g in 0:(ng - 1)
        push!(out, "  %o$g = call $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32 $g)" * "\n")
        for k in 0:3
            off = gb * g + L * k
            push!(out, "  %z$(g)_$k = extractvalue $T4 %o$g, $k" * "\n")
            push!(out, "  %ip$(g)_$k = getelementptr inbounds double, ptr %iblk, i64 $off" * "\n")
            push!(out, "  %iv$(g)_$k = load $V, ptr %ip$(g)_$k, align 8" * "\n")
            push!(out, "  %us$(g)_$k = fadd $V %z$(g)_$k, %iv$(g)_$k" * "\n")
            push!(out, "  %res$(g)_$k = select i1 %unit, $V %us$(g)_$k, $V %z$(g)_$k" * "\n")
            push!(out, "  %op$(g)_$k = getelementptr inbounds double, ptr %oblk, i64 $off" * "\n")
            push!(out, "  store $V %res$(g)_$k, ptr %op$(g)_$k, align 8" * "\n")
        end
    end
    push!(
        out, """
          %bn = add nuw nsw i64 %b, 1
          %bdone = icmp eq i64 %bn, %nb
          br i1 %bdone, label %fin, label %blk

        fin:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }

        attributes #0 = { noinline "aarch64_inout_za" "aarch64_pstate_sm_body"
          "target-features"="+sme,+sme2,+sme-f64f64" }
        """
    )
    return join(out)
end

# Group counts of the trmv kernel: blocks of 2, 4, 8 and 16 vector groups, as far as ZA addresses
# them (see `_SME_GEMV_NGMAX`).
const _SME_TRMV_NGS = Tuple(ng for ng in (2, 4, 8, 16) if ng <= _SME_GEMV_NGMAX)
for ng in _SME_TRMV_NGS
    ir = _trmvu_ir(ng)
    @eval @inline $(Symbol("_sme_trmvu", ng))(xo, a, l, xi, n, u) = Base.llvmcall(
        ($ir, "entry"), Cvoid,
        Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Int64},
        xo, a, Int64(l), xi, Int64(n), Int64(u)
    )
end

# The orders the trmv kernel takes. The lower bound is the order whose triangle holds
# `_SME_GEMV_MINWORK` elements (n*n/2, see there), and at least two row blocks, which the kernel
# needs. Measured on an Apple part with SME, one thread, the vector restored before every call,
# time of the two-sweep and fused paths over the kernel's:
#     n     128   256   512  1024  1500  2048  2560  3000  3500  4096
#          1.97  4.11  3.44  2.49  1.97  1.16  1.05  1.01  0.99  0.85
# The upper bound is the order whose column stride is one page, 2048 at the 16 KiB pages of that
# part: beyond it a block's rows of consecutive columns lie in different pages and the result
# depends on the placement of the matrix (n = 2100 read 1.28 and 1.06 in two processes and 0.81
# in bench/plots.jl, where n = 2048 read 1.12).
const _SME_TRMV_MIN = max(2 * _SME_GEMV_BLK, isqrt(2 * _SME_GEMV_MINWORK - 1) + 1)
const _SME_TRMV_MAX = Sys.PAGESIZE ÷ sizeof(Float64)

# The block is the widest with at least two blocks in `n`: a block that covers all of `n` is
# slower than two of half the width (n = 128: 1.25 against 0.38 microseconds; n = 256: 1.53
# against 0.62; n = 512: 2.48 against 1.52), and below that wider is faster (n = 1024: 8.8, 5.9,
# 5.1, 4.9 microseconds at 64, 128, 256, 512 rows).
@generated function _sme_trmvu_run(xo, a, lda::Int, xi, n::Int, unit::Bool)
    ex = :(return nothing)
    for ng in _SME_TRMV_NGS
        call = :($(Symbol("_sme_trmvu", ng))(xo, a, lda, xi, n, unit))
        ex = ng == first(_SME_TRMV_NGS) ? call : :(n >= $(2 * ng * _SME_GEMV_BLK) ? $call : $ex)
    end
    return ex
end

function _sme_gemv_cabi(
        y::Ptr{Float64}, a::Ptr{Float64}, lda::Int, x::Ptr{Float64},
        m::Int, n::Int, alpha::Float64, store::Int
    )
    # `store` 2 or 3: trmv, upper, with `y` the vector, `x` its scratch copy; 3 is a unit diagonal.
    if store >= 2
        _sme_trmvu_run(y, a, lda, x, n, store == 3)
        return nothing
    end
    st = store != 0
    ib = 0
    # ONE BLOCK SIZE, THEN ONE OVERLAPPING BLOCK — not a halving ladder, whenever the rows are being
    # STORED. A ladder covers a ragged `m` with progressively narrower blocks, and a narrow block is
    # slow twice over: its group count is its memory-level parallelism (measured 230 GB/s at two
    # groups, 608 at four, 845 at eight, 1009 at sixteen), and every extra block pays another ZA
    # prologue. At m=1000 the ladder issued SIX blocks (512+256+128+64+32+overlap) and at m=100 three
    # (64+32+overlap); the widest block plus one overlapping copy of itself covers either in TWO, at
    # the widest group count throughout. Measured against the ladder, same kernels, no other change:
    # m=100 1.71x, m=1000 1.28x, m=64 2.64x, and unchanged where the ladder already issued one block.
    #
    # Sound only in STORE mode, for the same reason the tail below is: the overlapped rows are
    # rewritten with the value they already hold. Accumulate mode keeps the ladder; `m` need not be
    # a multiple of the block there, and the rows the ladder leaves go to the scalar tail below.
    if st
        rb = _sme_gemv_store_rb(m)
        nb = m ÷ rb
        if nb > 0
            _sme_gemv_run(rb, y, a, lda, x, n, alpha, nb, true)
            ib = nb * rb
        end
        if ib < m
            off = m - rb
            _sme_gemv_run(rb, y + off * 8, a + off * 8, lda, x, n, alpha, 1, true)
            ib = m
        end
    else
        rb = _SME_GEMV_BLK * _SME_GEMV_NGMAX
        while rb >= _SME_GEMV_BLK
            nb = (m - ib) ÷ rb
            if nb > 0
                _sme_gemv_run(rb, y + ib * 8, a + ib * 8, lda, x, n, alpha, nb, false)
                ib += nb * rb
            end
            rb >>= 1
        end
    end
    if ib < m
        # THE TAIL IS AN OVERLAPPING BLOCK, NOT A SCALAR LOOP. A remainder below one vector group
        # used to run scalar, and that loop dominated the call long before it was a small fraction
        # of the rows: m=40 measured 0.45 of the SIMD path, m=72 0.87, m=144 0.90.
        #
        # Instead run one more full block at `m - BLK`, which recomputes the rows it overlaps. That
        # is only sound in STORE mode, where a row is written with the value it already holds; in
        # accumulate mode the overlap would add alpha*A*x to those rows twice, so accumulate takes the
        # SCALAR branch below instead. That branch is what lets `_sme_gemv_shape_ok` admit a ragged m
        # with beta != 0 at all; requiring an exact multiple there cost 4-7x (see its note).
        if st
            _sme_gemv_run(
                _SME_GEMV_BLK, y + (m - _SME_GEMV_BLK) * 8,
                a + (m - _SME_GEMV_BLK) * 8, lda, x, n, alpha, 1, true
            )
        else
            for j in 0:(n - 1)
                s = alpha * unsafe_load(x + j * 8)
                aj = a + j * lda * 8
                for i in ib:(m - 1)
                    q = y + i * 8
                    unsafe_store!(q, muladd(s, unsafe_load(aj + i * 8), unsafe_load(q)))
                end
            end
        end
    end
    return nothing
end

const _SME_GEMV_TRAMPOLINE = Ref{Any}(nothing)     # roots the closure against collection
const _SME_GEMV_ENTRY = Ref{Ptr{Cvoid}}(C_NULL)

# ══ gemv-T: y += alpha*A'x ══════════════════════════════════════════════════════════════════════
#
# THE TWO FORMS STREAM A IDENTICALLY — column by column, contiguous — and differ only in the
# arithmetic. gemv-N multiplies a column by a BROADCAST SCALAR and accumulates into a vector; gemv-T
# multiplies a column by a VECTOR of x and accumulates into a per-column partial sum that is reduced
# at the end. Because the traffic is the same, the bandwidth the N form reaches is available here
# too, and it is bandwidth that this routine wants: without it gemvT sits at DRAM speed while its
# operand is in L2.
#
# THE INNER LOOP IS `fmla.single.vg1x4` FED BY STRIDED-REGISTER LOADS, and that pairing is the whole
# kernel. The single form multiplies four vectors by ONE vector and issues one per cycle on this unit;
# the multi x multi `fmla.vg1x4` (four vectors by four vectors) issues one per TWO cycles, which caps
# any kernel built on it at 525-549 GB/s. The single form fits gemv-T only if its four vectors are
# the SAME rows of four DIFFERENT columns, with the one vector the matching rows of x — then ZA
# slice j accumulates column j. Loading that layout vector by vector is four 64-byte loads per
# `fmla` and measures 256-264 GB/s, load-issue bound. The strided-register multi-vector load
#
#     ld1d { z16.d, z20.d, z24.d, z28.d }, pn8/z, [col0]      (one contiguous 256-byte run)
#     ld1d { z17.d, z21.d, z25.d, z29.d }, pn8/z, [col1]
#     ld1d { z18.d, z22.d, z26.d, z30.d }, pn8/z, [col2]
#     ld1d { z19.d, z23.d, z27.d, z31.d }, pn8/z, [col3]
#
# reads each column as one 256-byte run and leaves { z16-z19 } holding rows 0-7 of columns 0-3,
# { z20-z23 } rows 8-15, and so on: the single form's operands, assembled by the load. One load and
# one `fmla` per 256 bytes of A, both at about one per cycle, and the kernel runs 600-730 GB/s where
# the multi x multi form ran 490-510.
#
# ⛔ THE LOOP IS INLINE ASSEMBLY BECAUSE THE ALLOCATOR CANNOT FORM THOSE TUPLES. LLVM selects the
# strided load from plain intrinsics (four `ld1.pn.x4` results consumed one element each by
# `fmla.single.vg1x4`), but with AArch64 subregister-liveness tracking off — LLVM 20's default — it
# treats each strided tuple as live until its last element is used, sees the contiguous tuple as
# interfering, and copies three of every four tuples through { z4-z7 }: twelve `mov z` per window,
# measured 264-285 GB/s for the same instruction sequence. The one fix on the LLVM side is the
# process-global, experimental `-aarch64-enable-subreg-liveness-tracking=true` (623 GB/s with it),
# which this package must not impose on every function in a session. Fewer tuples in flight and a
# reversed `fmla` order measure 272 and the two-vector form 229, so no pure-intrinsic shape reaches
# the rate. Upstream enables the tracking for streaming functions in LLVM 22; the asm can go once
# the bundled LLVM has it. The asm block is the row loop ONLY — pointer setup, ZA zero, the drain
# and the epilogue stay in IR, and the block declares every z and p register and the scratch x
# registers it touches so nothing of LLVM's is live across it.
#
# `NC` COLUMNS ARE IN FLIGHT AT ONCE in quads of four: quad q's four row phases (rows 8k..8k+7 of a
# 32-row window) own ZA vector groups 4q..4q+3, and slice j of each is column 4q+j. That buys three
# things at once: `x` is loaded once per 4L rows and reused NC times, the horizontal reduction is
# paid once per NC columns rather than once per column, and there are NC independent accumulator
# chains. It costs NC concurrent A streams, which is why the widest NC is not the fastest.
#
# ACCUMULATES into y, as the N form does, so `beta` is applied by the caller before the call.
#
# ⛔ A NEUTRAL-OR-WORSE REWRITE OF THE DRAIN, measured as an in-process A/B against the other: folding
# the drain's L lanes with a halving `llvm.vector.splice` tree (which lowers to `ext` and so CROSSES
# the 128-bit segments `faddp` cannot) is correct to the same 2e-15 as `faddv` and measures
# 0.76-0.90x of it, so `faddv` stands as the lane fold wherever one is still needed.
#
# ⚠ THE "DEFERRED ARM" THE COMMENTS BELOW MEASURE NO LONGER EXISTS. It wrote one `_SME_L`-lane strip
# per column to `_SME_GEMVT_SCR` and summed the lanes in the caller; the ZA-internal drain replaced
# it, and `_SME_GEMVT_SCR` now holds only the ragged-row `x` window. Its measurements are kept
# because they price a scratch round-trip, which is what any future arm that leaves streaming mode to
# fold would pay again — not because the arm is a live alternative.

# ══ gemv-T, ZA-internal drain ═══════════════════════════════════════════════════════════════════
#
# ⚠ THE DEFERRED ARM'S SCRATCH READBACK COSTS UP TO ~7 ns PER LINE, AND IT IS A PAGE EFFECT. That arm
# writes one `_SME_L`-lane strip per column from streaming mode and the caller sums the lanes in
# normal mode. Reading those lines back is cheap or expensive depending on how many of the most
# recently written strips share a 16 KB page: measured at n=128 (8 KB of strips), scratch offsets
# 0-8192 within the page cost ~912 ns beyond kernel plus lane-sum, offsets 9216-14336 cost 40-100.
# It is not latency — inserting a 0.2-5 us gap leaves it, and a prefetch loop of independent
# one-per-line loads absorbs none of it. It is in the shipped path at every n >= 128: about 900 ns of
# the 1.86 us call at n=256, and about a microsecond of 1.29 at n=128 against a 321 ns kernel.
#
# ⛔ IT IS ALSO WHY SMALL-m CELLS DO NOT REPRODUCE ACROSS PROCESSES. The per-thread scratch's page
# offset decides which state a process lands in, so the same shape has measured 374, 727, 1042 and
# 1300 ns in four harnesses. Any knob fitted against those numbers is fitted against a page map —
# which is what `_SME_GEMVT_NC` and `_SME_GEMVT_MINM` were, so both need re-deriving from here.
#
# THIS KERNEL REMOVES THE ROUND TRIP by reducing the lanes INSIDE ZA and storing y directly. ZA's
# two-dimensional addressing is what makes it possible, and it costs no transpose:
#
#   * A vg1x4 group `g` addresses ZA vectors {g, g+16, g+32, g+48}; vector v is tile `v mod 8`, row
#     `v div 8`. So group 0 is tile0 rows {0,2,4,6} and group 8 is tile0 rows {1,3,5,7} — TOGETHER
#     THEY ARE THE WHOLE OF TILE 0, with no copy.
#   * So the two column quads accumulate into groups 0-3 and 8-11 rather than 0-7, and each quad's
#     four row phases fold into its base group as before. Loading quad 0 as columns c, c+2, c+4, c+6
#     and quad 1 as c+1, c+3, c+5, c+7 then puts column c+r in tile row r, in natural order.
#   * `read.ver` reads a tile VERTICALLY. Vertical slice j of tile 0 is then `[col c lane j, col c+1
#     lane j, …, col c+7 lane j]`, so summing the eight vertical slices elementwise gives the eight
#     columns' dot products in one vector — the transpose is the read, not an operation.
#
# The drain is `zero {za1.d}`, two `read.ver.vg4`, two `add.za64` into tile 1, one `read.vg1x4`, three
# `fadd`, then one load of y, one `fmla` by alpha and one store: 8 columns of y per block, against the
# deferred arm's 8 scratch lines per block plus a caller pass over them.
#
# NC IS FIXED AT 8 HERE and the generator enforces it: the layout above is a statement about where a
# vg1x4 group sits inside a tile, and it only lands on tile 0 for the pair of groups {0, 8}.
function _gemvt_za_ir(nc::Int)
    nc == 8 || throw(
        ArgumentError(
            "SME gemv-T ZA drain: NC must be 8, not $nc — groups 0 and 8 are what tile 0 is made of"
        )
    )
    L = _SME_L
    T4 = "{ <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double> }"
    q = Char(34)
    # One 4L-row window of 8 columns. $0 column block, $1 lda in bytes, $2 x, $3 row count.
    # x9 row offset in elements, x10 walks columns, x12 = 2*lda, w8/w11 the ZA group bases 0 and 8.
    win = String[]
    push!(win, "ld1d {z0.d - z3.d}, pn8/z, [\$2, x9, lsl #3]")
    for qq in 0:1
        push!(win, qq == 0 ? "mov x10, \$0" : "add x10, \$0, \$1")
        for j in 0:3
            push!(
                win, "ld1d {z$(16 + j).d, z$(20 + j).d, z$(24 + j).d, z$(28 + j).d}, pn8/z, [x10, x9, lsl #3]",
                "add x10, x10, x12"
            )
        end
        for k in 0:3
            g = 8qq + k
            push!(win, "fmla za.d[$(g < 8 ? "w8" : "w11"), $(g % 8), vgx4], {z$(16 + 4k).d - z$(19 + 4k).d}, z$k.d")
        end
    end
    setup = ("ptrue pn8.d", "mov w8, #0", "mov w11, #8", "mov x9, #0", "lsl x12, \$1, #1")
    loop = join((setup..., "1:", win..., "add x9, x9, #$(4L)", "cmp x9, \$3", "b.lt 1b"), "\\0A")
    tailw = join((setup..., win...), "\\0A")
    clob = join(("~{z$i}" for i in 0:31), ",") * "," * join(("~{p$i}" for i in 0:15), ",") *
        ",~{x8},~{x9},~{x10},~{x11},~{x12},~{memory},~{cc}"
    io = IOBuffer()
    print(
        io, """
        declare void @llvm.aarch64.sme.za.enable()
        declare void @llvm.aarch64.sme.za.disable()
        declare void @llvm.aarch64.sme.zero(i32)
        declare $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32)
        declare $T4 @llvm.aarch64.sme.read.ver.vg4.nxv2f64(i32, i32)
        declare void @llvm.aarch64.sme.add.za64.vg1x4.nxv2f64(i32,
          <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>)

        define void @entry(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %m, double %alpha, i64 %nblk, ptr %atl, ptr %xt) {
          call void @k(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %m, double %alpha, i64 %nblk, ptr %atl, ptr %xt)
          ret void
        }

        define internal void @k(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %m, double %alpha, i64 %nblk, ptr %atl, ptr %xt) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %ldab = shl i64 %lda, 3
          %av = insertelement <vscale x 2 x double> poison, double %alpha, i64 0
          %asplat = shufflevector <vscale x 2 x double> %av, <vscale x 2 x double> poison, <vscale x 2 x i32> zeroinitializer
          %anyb = icmp sgt i64 %nblk, 0
          br i1 %anyb, label %blk, label %fin

        blk:
          %b = phi i64 [ 0, %entry ], [ %bn, %bend ]
          %jb = mul nsw i64 %b, $nc
          %yblk = getelementptr inbounds double, ptr %y, i64 %jb
          %aoff = mul nsw i64 %jb, %lda
          %ablk = getelementptr inbounds double, ptr %a, i64 %aoff
          call void @llvm.aarch64.sme.zero(i32 255)
          %anyr = icmp sgt i64 %m, 0
          br i1 %anyr, label %row, label %tailchk

        row:
          call void asm sideeffect "$loop", "r,r,r,r,$clob"(ptr %ablk, i64 %ldab, ptr %x, i64 %m)
          br label %tailchk

        tailchk:
          %notl = icmp eq ptr %atl, null
          br i1 %notl, label %rd, label %tail

        tail:
          %atlblk = getelementptr double, ptr %atl, i64 %aoff
          call void asm sideeffect "$tailw", "r,r,r,$clob"(ptr %atlblk, i64 %ldab, ptr %xt)
          br label %rd

        rd:
        """
    )
    # Fold each quad's four row phases into its base group, exactly as the other arms do.
    for (base, g1, g2, g3) in ((0, 1, 2, 3), (8, 9, 10, 11))
        for src in (g1, g2, g3)
            println(io, "  %f$(src) = call $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32 $src)")
            for k in 0:3
                println(io, "  %fv$(src)_$k = extractvalue $T4 %f$src, $k")
            end
            println(io, "  call void @llvm.aarch64.sme.add.za64.vg1x4.nxv2f64(i32 $base,")
            println(io, "    <vscale x 2 x double> %fv$(src)_0, <vscale x 2 x double> %fv$(src)_1,")
            println(io, "    <vscale x 2 x double> %fv$(src)_2, <vscale x 2 x double> %fv$(src)_3)")
        end
    end
    print(
        io, """
          call void @llvm.aarch64.sme.zero(i32 2)
          %v0 = call $T4 @llvm.aarch64.sme.read.ver.vg4.nxv2f64(i32 0, i32 0)
          %v4 = call $T4 @llvm.aarch64.sme.read.ver.vg4.nxv2f64(i32 0, i32 4)
        """
    )
    for (nm, v) in (("v0", "v0"), ("v4", "v4"))
        for k in 0:3
            println(io, "  %$(nm)e$k = extractvalue $T4 %$v, $k")
        end
        println(io, "  call void @llvm.aarch64.sme.add.za64.vg1x4.nxv2f64(i32 1,")
        println(io, "    <vscale x 2 x double> %$(nm)e0, <vscale x 2 x double> %$(nm)e1,")
        println(io, "    <vscale x 2 x double> %$(nm)e2, <vscale x 2 x double> %$(nm)e3)")
    end
    print(
        io, """
          %t = call $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32 1)
          %t0 = extractvalue $T4 %t, 0
          %t1 = extractvalue $T4 %t, 1
          %t2 = extractvalue $T4 %t, 2
          %t3 = extractvalue $T4 %t, 3
          %s01 = fadd reassoc <vscale x 2 x double> %t0, %t1
          %s23 = fadd reassoc <vscale x 2 x double> %t2, %t3
          %sum = fadd reassoc <vscale x 2 x double> %s01, %s23
          %yold = load <vscale x 2 x double>, ptr %yblk, align 8
          %scaled = call <vscale x 2 x double> @llvm.fma.nxv2f64(<vscale x 2 x double> %sum, <vscale x 2 x double> %asplat, <vscale x 2 x double> %yold)
          store <vscale x 2 x double> %scaled, ptr %yblk, align 8
          br label %bend

        bend:
          %bn = add nuw nsw i64 %b, 1
          %bdone = icmp eq i64 %bn, %nblk
          br i1 %bdone, label %fin, label %blk

        fin:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }

        declare <vscale x 2 x double> @llvm.fma.nxv2f64(<vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>)

        attributes #0 = { noinline "aarch64_inout_za" "aarch64_pstate_sm_body"
          "target-features"="+sme,+sme2,+sme-f64f64" }
        """
    )
    return String(take!(io))
end

# ── gemv-T, DRAM regime: the multi x multi form ─────────────────────────────────────────────────
#
# Same traffic, same ZA layout as the N form's mirror: column c owns one vg1x4 group whose four
# slices are the four row phases, fed by one contiguous `ld1.pn.x4` of A and the multi x multi
# `fmla.vg1x4` (four vectors by four vectors, one per TWO cycles). That caps it at 525-549 GB/s
# from L2, where the strided kernel above runs 600-730 — but ONCE A NO LONGER FITS IN L2 THIS LOOP
# WINS, because it is plain IR: LLVM schedules its loads freely and keeps more of them in flight
# against DRAM latency, where the asm loop's fixed sequence cannot. Measured in one process, same
# buffers, medians of three 1-1.5 s windows (N = 4-18k one-call samples), this kernel fused against
# the removed deferred arm of the strided kernel:
#
#     A MB      8    10    12    14    15    16    18    20    24.5   32 (2048^2)   134 (4096^2)
#     ratio  0.83  0.84  0.89  0.91  1.06  1.03  1.18  1.17   1.10      1.13           1.04
#
# `_SME_GEMVT_RESIDENT_MAX` routes on that crossover. Only the fused epilogue exists here: in the
# DRAM regime the removed deferred arm of this loop never beat it (0.90x at 16 MB, 0.96x at 32 MB wide,
# ties elsewhere), so there is nothing to defer.
#
# ⛔ Emitting all NC column loads before all NC `fmla`s gives the register allocator NC distinct z
# quads instead of one reused quad (verified in the emitted assembly). It measures 1.00x at every
# size — this core renames the write-after-read away, so the interleaved order costs nothing.
function _gemvt_mm_ir(nc::Int)
    nc <= 2 * _SME_L || throw(
        ArgumentError(
            "SME gemv-T: $nc column groups exceeds the $(2 * _SME_L) that ZA can address at $(_SME_L) lanes"
        )
    )
    L = _SME_L
    q = Char(34)
    T4 = "{ <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double> }"
    io = IOBuffer()
    print(
        io, """
        declare void @llvm.aarch64.sme.za.enable()
        declare void @llvm.aarch64.sme.za.disable()
        declare void @llvm.aarch64.sme.zero(i32)
        declare target($(q)aarch64.svcount$(q)) @llvm.aarch64.sve.ptrue.c64()
        declare $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64(target($(q)aarch64.svcount$(q)), ptr)
        declare void @llvm.aarch64.sme.fmla.vg1x4.nxv2f64(i32,
          <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>,
          <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>)
        declare $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32)
        declare double @llvm.vector.reduce.fadd.nxv2f64(double, <vscale x 2 x double>)

        define void @entry(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %m, double %alpha, i64 %nblk, ptr %atl, ptr %xt) {
          call void @k(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %m, double %alpha, i64 %nblk, ptr %atl, ptr %xt)
          ret void
        }

        define internal void @k(ptr %y, ptr %a, i64 %lda, ptr %x, i64 %m, double %alpha, i64 %nblk, ptr %atl, ptr %xt) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %pn = call target($(q)aarch64.svcount$(q)) @llvm.aarch64.sve.ptrue.c64()
          %anyb = icmp sgt i64 %nblk, 0
          br i1 %anyb, label %blk, label %fin

        blk:
          %b = phi i64 [ 0, %entry ], [ %bn, %bend ]
          %jb = mul nsw i64 %b, $nc
          %yblk = getelementptr inbounds double, ptr %y, i64 %jb
          %aoff = mul nsw i64 %jb, %lda
          %ablk = getelementptr inbounds double, ptr %a, i64 %aoff
          call void @llvm.aarch64.sme.zero(i32 255)
          %anyr = icmp sgt i64 %m, 0
          br i1 %anyr, label %row, label %tailchk

        row:
          %i = phi i64 [ 0, %blk ], [ %in, %row ]
          %xp = getelementptr inbounds double, ptr %x, i64 %i
          %xr = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64(target($(q)aarch64.svcount$(q)) %pn, ptr %xp)
          %xv0 = extractvalue $T4 %xr, 0
          %xv1 = extractvalue $T4 %xr, 1
          %xv2 = extractvalue $T4 %xr, 2
          %xv3 = extractvalue $T4 %xr, 3
        """
    )
    for c in 0:(nc - 1)
        println(io, "  %co$c = mul nsw i64 %lda, $c")
        println(io, "  %cb$c = getelementptr inbounds double, ptr %ablk, i64 %co$c")
        println(io, "  %ap$c = getelementptr inbounds double, ptr %cb$c, i64 %i")
        println(io, "  %ar$c = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64(target($(q)aarch64.svcount$(q)) %pn, ptr %ap$c)")
        for k in 0:3
            println(io, "  %av$(c)_$k = extractvalue $T4 %ar$c, $k")
        end
        println(io, "  call void @llvm.aarch64.sme.fmla.vg1x4.nxv2f64(i32 $c,")
        println(io, "    <vscale x 2 x double> %av$(c)_0, <vscale x 2 x double> %av$(c)_1,")
        println(io, "    <vscale x 2 x double> %av$(c)_2, <vscale x 2 x double> %av$(c)_3,")
        println(io, "    <vscale x 2 x double> %xv0, <vscale x 2 x double> %xv1,")
        println(io, "    <vscale x 2 x double> %xv2, <vscale x 2 x double> %xv3)")
    end
    print(
        io, """
          %in = add nuw nsw i64 %i, $(4 * L)
          %rdone = icmp sge i64 %in, %m
          br i1 %rdone, label %tailchk, label %row

        tailchk:
          %notl = icmp eq ptr %atl, null
          br i1 %notl, label %rd, label %tail

        tail:
          %atlblk = getelementptr double, ptr %atl, i64 %aoff
          %xtr = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64(target($(q)aarch64.svcount$(q)) %pn, ptr %xt)
          %txv0 = extractvalue $T4 %xtr, 0
          %txv1 = extractvalue $T4 %xtr, 1
          %txv2 = extractvalue $T4 %xtr, 2
          %txv3 = extractvalue $T4 %xtr, 3
        """
    )
    # The ragged rows ride in the SAME ZA accumulators as the full-window rows, exactly as in the
    # strided kernel: one extra 4L-row window per column, `%xt` zero over the overlap.
    for c in 0:(nc - 1)
        println(io, "  %tco$c = mul nsw i64 %lda, $c")
        println(io, "  %tcb$c = getelementptr inbounds double, ptr %atlblk, i64 %tco$c")
        println(io, "  %tar$c = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64(target($(q)aarch64.svcount$(q)) %pn, ptr %tcb$c)")
        for k in 0:3
            println(io, "  %tav$(c)_$k = extractvalue $T4 %tar$c, $k")
        end
        println(io, "  call void @llvm.aarch64.sme.fmla.vg1x4.nxv2f64(i32 $c,")
        println(io, "    <vscale x 2 x double> %tav$(c)_0, <vscale x 2 x double> %tav$(c)_1,")
        println(io, "    <vscale x 2 x double> %tav$(c)_2, <vscale x 2 x double> %tav$(c)_3,")
        println(io, "    <vscale x 2 x double> %txv0, <vscale x 2 x double> %txv1,")
        println(io, "    <vscale x 2 x double> %txv2, <vscale x 2 x double> %txv3)")
    end
    print(
        io, """
          br label %rd

        rd:
        """
    )
    for c in 0:(nc - 1)
        println(io, "  %o$c = call $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32 $c)")
        for k in 0:3
            println(io, "  %zv$(c)_$k = extractvalue $T4 %o$c, $k")
        end
        # The four slice vectors of a group are partial sums of ONE column, so folding them and the
        # lanes is a reduction of that column's dot product; `reassoc` lets it be a tree.
        println(io, "  %s$(c)_a = fadd reassoc <vscale x 2 x double> %zv$(c)_0, %zv$(c)_1")
        println(io, "  %s$(c)_b = fadd reassoc <vscale x 2 x double> %zv$(c)_2, %zv$(c)_3")
        println(io, "  %s$(c)_c = fadd reassoc <vscale x 2 x double> %s$(c)_a, %s$(c)_b")
        println(io, "  %h$c = call reassoc double @llvm.vector.reduce.fadd.nxv2f64(double 0.0, <vscale x 2 x double> %s$(c)_c)")
        println(io, "  %yp$c = getelementptr inbounds double, ptr %yblk, i64 $c")
        println(io, "  %yo$c = load double, ptr %yp$c, align 8")
        println(io, "  %r$c = call double @llvm.fmuladd.f64(double %h$c, double %alpha, double %yo$c)")
        println(io, "  store double %r$c, ptr %yp$c, align 8")
    end
    print(
        io, """
          br label %bend

        bend:
          %bn = add nuw nsw i64 %b, 1
          %bdone = icmp eq i64 %bn, %nblk
          br i1 %bdone, label %fin, label %blk

        fin:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }

        declare double @llvm.fmuladd.f64(double, double, double)
        """
    )
    print(io, _SME_ATTRS)
    return String(take!(io))
end

# Column groups in flight: multiples of four, because one strided-register load tuple spans four
# columns, and bounded above by the vg1x4 groups ZA can address. `_SME_GEMVT_NC` picks one.
const _SME_GEMVT_NCS = (4, 8)
# The multi x multi loop for the DRAM regime (`_gemvt_mm_ir`), fused epilogue only.
const _SME_GEMVT_MM_IR = Dict{Int, String}(nc => _gemvt_mm_ir(nc) for nc in _SME_GEMVT_NCS)

# The resident arm's drain. NC is 8 and not a knob: the layout is a statement about which ZA vectors a
# vg1x4 group occupies, and only the pair {0, 8} makes up a whole tile, which is what the vertical read
# needs. `_SME_GEMVT_NC` still chooses the DRAM arm's block.
const _SME_GEMVT_ZA_NC = 8   # req8-ok: not tuning — a vg1x4 group occupies ZA vectors {g, g+16, g+32, g+48}, so only the pair {0, 8} spans a whole tile, which is what the vertical read needs
const _SME_GEMVT_ZA_IR = _gemvt_za_ir(_SME_GEMVT_ZA_NC)
@eval @inline _sme_gemvt_za(y, a, l, x, m, al, nb, atl, xt) =
    Base.llvmcall(
    ($_SME_GEMVT_ZA_IR, "entry"), Cvoid, _SME_GEMVT_ARGT,
    y, a, Int64(l), x, Int64(m), al, Int64(nb), atl, xt
)

const _SME_GEMVT_ARGT = Tuple{
    Ptr{Float64}, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Float64, Int64,
    Ptr{Float64}, Ptr{Float64},
}

for nc in _SME_GEMVT_NCS
    @eval @inline $(Symbol("_sme_gemvtm", nc))(y, a, l, x, m, al, nb, atl, xt) =
        Base.llvmcall(
        ($(_SME_GEMVT_MM_IR[nc]), "entry"), Cvoid, _SME_GEMVT_ARGT,
        y, a, Int64(l), x, Int64(m), al, Int64(nb), atl, xt
    )
end

# ⚠ THE HORIZONTAL REDUCTION IS TWO THIRDS OF THE PER-COLUMN COST, AND NEITHER WAY OUT PAYS.
#
# Each column block ends with one `llvm.vector.reduce.fadd` per column — a streaming-mode `faddv`.
# Holding one column block and sweeping m separates the three costs: about 150 ns per call, about
# 40 ns per NC=4 block, of which only 14 ns is the column stream itself at 583 GB/s. Replacing the
# reduce with a lane-0 extract — wrong answer, timing only — prices it:
#
#     m = n          256    512   1024  |  m=256, n=64
#     with faddv    2608   6017  17541  |       811 ns
#     without       1366   4244  16666  |       349 ns
#     ratio         1.91   1.42   1.05  |      2.33
#
#   * PAIRWISE ADDS DO NOT REDUCE A VECTOR. SVE `faddp` is SEGMENT-WISE: it pairs lanes inside each
#     128-bit segment and never crosses one, so three of them leave four partial sums in a 512-bit
#     vector rather than one total. The variant measures 1.05-1.62x and returns the wrong answer;
#     that timing is a floor for any correct cross-segment sequence, not a result.
#   * DEFERRING THE REDUCTION WINS ONLY IN A BAND. Fold the four slices in the kernel as now, store
#     the folded vector into an n*L scratch instead of reducing, and sum the L lanes per column
#     outside streaming mode. Correct to 3e-16, and against the shipped `gemv!`: m=192 1.53x, 224
#     1.84x, 256 1.27x, 300 1.52x, 512 1.16x — but 0.94x at m=1024, where the scratch traffic and
#     the second pass outweigh a reduce already amortized over a long column, and 0.61x at m=128.
#     So it needs a second kernel and a second floor, and it moves NO gate cell: the binding cells
#     are m=128, which is below `_SME_GEMVT_MINM` and runs on NEON, and m=256, which would go from
#     0.338 to 0.43 while 128 stays where it is.
#
# ⚠ TAKE NO m=128 NUMBER FROM A SINGLE PROCESS. One run of the deferred prototype read 518 ns there
# and three later runs read 1385 ns for the same code. At m=128 the leading dimension is 1024 B, so
# four columns span exactly one page and the scratch can alias them.


# DRAM-regime arm: the multi x multi loop, fused epilogue. Selected by `_SME_GEMVT_RESIDENT_MAX`.
@inline function _sme_gemvt_mrun(nc::Int, y, a, l, x, m, al, nb, atl, xt)
    nc == 4 && return _sme_gemvtm4(y, a, l, x, m, al, nb, atl, xt)
    return _sme_gemvtm8(y, a, l, x, m, al, nb, atl, xt)
end


# One scratch strip per thread, grow-only through `_ws_grow!`, holding the zero-prefixed `x` window
# `_sme_gemvt_cabi` hands the kernel when `m` is not a whole multiple of the row block. A thread
# allocates it on its first ragged call and never again.
#
# IT IS NEVER LIVE INSIDE A PUBLISHED JOB, AND THE REASON IS THE SME ROUTING INVARIANT: SME
# eligibility is decided at the threaded entry and never inside a chunk, so every SME route declines
# the worker pool before a worker exists. That is what makes all four paths to the `_ws_grow!` below
# safe for ONE reason rather than four — `_gemv!` tests `_sme_gemvt_eligible` ahead of its thread
# seam, `_symv_split!` is selected ahead of symv's, trmv-T tests `_sme_gemvt_eligible` over the whole
# triangle ahead of `_trmvt_threaded!`, and trsv and trmv-N fork no task at all, which
# `test/level2_tests.jl` asserts and which the four `_TRMV_ACC*` / `_TRSV_*` entries in
# `test/perthread_lint_baseline.txt` rest on. Measured: symv at n=2428 with four workers available
# dispatches no pool.
#
# ⛔ A THREADED PATH WHOSE CHUNKS CAN REACH THIS STRIP BREAKS THIS, AND SILENTLY. Growth inside a published job
# allocates where the driver spins rather than yields, so it reaches no GC safepoint — a swallowed
# worker exception or a silent hang, by interleaving. A chunk body that can reach this strip needs it
# prefit by the driver and indexed by worker before publishing, the shape `_trmmr_prefit!` uses. A
# different owner does not fix it; the growth is the hazard, not the ownership.
const _SME_GEMVT_SCR = Base.OncePerThread{Vector{Float64}}(() -> Float64[])
# ⚠ THE HORIZONTAL REDUCTION IS TWO THIRDS OF THE PER-COLUMN COST, AND IT IS WHY THERE ARE TWO ARMS.
#
# Each column block ends with a fold of the four ZA slices plus, in the fused arm, one
# `llvm.vector.reduce.fadd` per column — a streaming-mode `faddv`. Holding one column block and
# sweeping m separates the three costs a square sweep leaves entangled: about 150 ns per call, about
# 40 ns per NC=4 block, of which only 14 ns is the column stream itself at 583 GB/s. Pricing the
# reduce by replacing it with a lane-0 extract — wrong answer, timing only:
#
#     m = n          256    512   1024  |  m=256, n=64
#     with faddv    2608   6017  17541  |       811 ns
#     without       1366   4244  16666  |       349 ns
#     ratio         1.91   1.42   1.05  |      2.33
#
# THE DEFERRED ARM takes that out of streaming mode: fold the four slices as before, store the folded
# vector into a per-column strip of `_SME_GEMVT_SCR`, and sum its `_SME_L` lanes in the caller. It is
# correct to 3e-16. Superseded by the ZA-internal drain, which needs neither the scratch nor a caller pass.
#
# ⛔ SVE `faddp` IS NOT AN ALTERNATIVE, and the shape of the failure is worth keeping: pairwise adds
# are SEGMENT-WISE — they pair lanes inside each 128-bit segment and never cross one — so three of
# them leave four partial sums in a 512-bit vector instead of one total. The variant measures
# 1.05-1.62x and returns the wrong answer. That timing is a floor on what a correct cross-segment
# sequence would have to beat, not a result.
#
# ⚠ TAKE NO SMALL-m NUMBER FROM A SINGLE PROCESS. One run of the deferred arm read 518 ns at m=128 and
# three later runs read 1385 ns for the same code. Below about m=256 the per-call cost dominates and
# the readings do not reproduce: the same m=144 shape measures the SME route at 0.81x of NEON at n=64
# and 2.04x at n=256, and pricing the ragged-row window there gives 0.0% at four row windows and 9% at
# five, which no cost model fits. Tune the floor from a multi-process sweep, not from one session.
#
# ⛔ THE CALLER-SIDE LANE SUM IS NOT WHERE THE DEFERRED ARM COSTS ITS OVERHEAD. Timed on its own over a
# pre-filled scratch it is 0.41-0.45 ns per column, flat from nb=64 to nb=1024 — 56 ns at n=128, 106 ns
# at n=256. Any larger figure for it comes from subtracting two whole-call timings, and at these sizes
# that difference is dominated by a per-call cost near 390 ns (fitted from the measured SME/NEON
# crossover over n=128..512, with a per-column drain near 1.5 ns). Spelling the lane sum as a
# whole-vector `sum(Vec{_SME_L,Float64})` measures 1.00x — LLVM already emits that.


#
# ⚠ THIS KERNEL IS FMA-ISSUE-BOUND, AND THE INSTRUCTION IT MUST USE RUNS AT HALF RATE. That is the
# whole of the 1.9x against gemv-N, and it is not a tuning deficit. Measured with one load feeding K
# INDEPENDENT `fmla`s into K distinct ZA groups, so chain count and throughput can be told apart:
#
#     K chains             1      2      4      8     16
#     fmla.single.vg1x4   68    133    262    261    255  GF/s   (x4 by a BROADCAST — gemv-N's form)
#     fmla.vg1x4          66    138    131    131    131  GF/s   (x4 by x4 — this kernel's form)
#     ratio             1.03   0.97   2.00   1.99   1.95
#
# Both forms PLATEAU at four chains and neither moves at eight or sixteen, so this is a throughput
# limit and not accumulator latency: `fmla.vg1x4` retires one per two cycles, `fmla.single.vg1x4` one
# per cycle. (The broadcast form needs four chains to get there and the multi-by-multi form only two,
# which is why the K=2 column looks inverted.)
#
# ⛔ AT K=1 THEY LOOK IDENTICAL. That arm is load-bound and hides the difference entirely; a first
# attempt measured 257 GB/s for both and concluded the forms were equal. Do not price these with one
# FMA per load.
#
# The ceiling follows directly. One `fmla.vg1x4` per two cycles covers 4 vectors x L lanes = 32
# Float64, so 16 elements per cycle, 128 B/cycle, 549 GB/s at this clock — and gemv-T measures 514,
# 94% of it. The broadcast form gives 256 B/cycle, 1098 GB/s — and gemv-N measures 988, 90% of it.
# Both kernels are already where their instruction stream puts them.
#
# ⛔ SO THE ONLY WAY UP IS THE BROADCAST FORM, WHICH NEEDS ROWS OF A. y[j] = sum_i A[i,j]*x[i] is
# elementwise in A and x, so multi-by-multi is forced. Reaching the broadcast form means accumulating
# y += x[i] * A[i,:], which wants ROWS of a column-major A. Transposing tiles through ZA (`mova` by
# vertical slices, read back horizontal) costs 8 moves in and 8 out per 8x8 Float64 tile — 64 elements
# for about 32 instructions against 32 elements per 2-cycle instruction today — so it loses by roughly
# 4x even before the second ZA tile it needs, and the SME2 vg2/vg4 `mova` forms only halve that.
# `fmopa` does not help: ZA[r,c] += A[i+r,j]*x[i+c] fills a tile to use its diagonal, 8x waste at this
# vector length. The indexed `fmla` forms broadcast one LANE, which is still a row of A.
#
# ⚠ ACCELERATE IS ABOVE THAT CEILING, WHICH MEANS IT IS NOT RUNNING THIS INSTRUCTION. It sustains
# 580-820 GB/s from n=256 to n=1024 SINGLE-THREADED against the 549 GB/s `fmla.vg1x4` allows; the table
# is below, measured with both arms in dedicated runs rather than as a cached quotient.
#
# ⚠ AND THE "ONLY WAY UP NEEDS ROWS, SO IT IS CLOSED" CONCLUSION IS WRONG: a rate above this
# instruction's ceiling is reachable on this hardware, so some route to the full-rate form exists.
# ZA is a candidate transpose engine for it — `ld1d` into a HORIZONTAL slice puts column-major memory
# into ZA rows and `mova` reads it back out — and `llvm.aarch64.sme.ld1d.horiz` is already declared in
# `_SME_DECLS` here, so the route looked open. The estimate above that transposing costs about 4x was
# never measured; it is an instruction count done on paper. So it was BUILT and measured — see below.
#
# ⛔ AND THE ZA TRANSPOSE ROUTE IS NOW MEASURED, NOT ESTIMATED: IT IS FOUR TIMES TOO SLOW. The mechanism
# works — `ld1d` into a tile's HORIZONTAL slices followed by `st1d` from its VERTICAL slices transposes
# an 8x8 Float64 block exactly (verified against `transpose(A)`) — but the rate is nowhere near enough:
#
#     8x8 blocks        128     256     512
#     GB/s of A         100     115      51
#     cycles per instr  1.37    1.19    2.72
#
# Sixteen instructions per 64 elements at about 1.2 cycles each is 3.2 elements per cycle, so roughly
# 110 GB/s — against the 514 GB/s this kernel already reaches with the half-rate FMA and no transpose
# at all. A transposing gemv-T cannot win, and the earlier paper estimate of "about 4x worse" was right.
#
# ⚠ WHICH LEAVES THE GAP UNEXPLAINED. A transposing route is ruled out by the rate above, so whatever
# reaches past this instruction's ceiling is not that, and this kernel has no candidate left to try.
#
# ⚠ AND THE SIZE OF THE GAP IS WITHIN REACH OF THE MEASUREMENT. Deriving the multi-form issue rate from
# this machine rather than from an assumed clock: the broadcast form measures 262 GF/s and the multi form
# 131, so 2.05 G instructions per second, 32 Float64 each, which is 525 GB/s — and gemv-T measures 514,
# 98% of it.
#
# ⛔ SETTLED: ACCELERATE REALLY DOES EXCEED THIS INSTRUCTION'S RATE. Measured in a dedicated process
# with `VECLIB_MAXIMUM_THREADS=1` set before vecLib initializes, square `BLAS.gemv!('T', ...)`, so no
# cross-run quotient is involved:
#
#     n              256   320   352   384   416   512   640  1024  2048  4096
#     Accelerate     579   755   820   762   809   593   758   581   150   144  GB/s
#     this kernel    496   -     -     504   -     507   -     512   136   -
#
# It sustains 580-820 GB/s from n=256 to n=1024 against the 549 this instruction allows, so the half-rate
# multi-by-multi form is not what it runs. Both arms collapse to the DRAM roofline near 145 GB/s at
# n >= 2048, where this kernel is at parity. The reachable gap is therefore n=256..1024 only.
#
# ⛔ AND THE BROADCAST FORM IS UNREACHABLE WITHOUT THE TRANSPOSE — MEASURED. The form itself fits gemv-T
# if the four vectors of its MULTI operand are 8 rows of four DIFFERENT columns and its SINGLE operand is
# the matching 8 entries of x: ZA slice j then accumulates column j, and the drain is unchanged. Built
# and verified to 1e-15, it is LOAD-bound and loses badly, because four columns at 8 rows each is four
# separate 64 B loads where this kernel issues one contiguous 256 B `ld1.pn.x4`:
#
#     n                        128   256   384   512  1024
#     broadcast, 1 ZA group    319   261   259   256   262  GB/s
#     broadcast, 4 ZA groups   228   195   216   203   204
#     this kernel (multi)      353   496   504   507   523
#
# More ZA groups make it worse, which is the load port and not the chains. So both ways to the full-rate
# form are closed: feeding it from ordinary memory is load-bound at ~260 GB/s, and feeding it through a
# ZA transpose is transpose-bound at ~110 GB/s (above). This kernel's 549 GB/s ceiling stands, and
# Accelerate's mechanism for exceeding it is NOT identified.
#
# ⚠ AND THE MEMORY PATTERN CONTRIBUTES NOTHING — the control that proves it is worth keeping. This
# kernel reads nc columns of A concurrently in 4L-element chunks, which looks like the obvious suspect
# next to gemv-N's single column read in rb-element runs. Call it with `lda = 0` and all nc streams
# collapse onto ONE set of cache lines: same instruction stream, same count, one stream instead of four.
# The result is garbage and the timing is valid:
#
#     m=n=1024, lda=1024   15.5 us   541 GB/s
#     m=n=1024, lda=0      15.5 us   540 GB/s      1.00x
#
# So there is nothing to win by rearranging the reads. An L1-resident panel says the same thing from
# the other side: m=1024 n=4 is 32 KB and measures 164 GB/s, BELOW the 516 of the 8 MB case, because at
# that size the call is almost entirely the entry cost — small and slow here means overhead, not memory.
#
# ⚠ THIS ALSO REINTERPRETS THE GROUP TABLE ABOVE `_sme_gemv_eligible`, which reads 230 GB/s at two
# groups rising to 1009 at sixteen. Two effects are stacked in it. Below four groups it is CHAIN COUNT:
# `fmla.single.vg1x4` needs four independent chains to reach its issue rate (68, 133, 262 GF/s at one,
# two, four), and gemv-N forced to ng=2 reproduces ~230 GB/s even on an L1-RESIDENT 32 KB panel, where
# no contiguity argument applies. Above four groups the FMA is already saturated — 262, 261, 255 GF/s at
# four, eight, sixteen — so the continued rise to 1009 is the taller row block: fewer row blocks, fewer
# ZA drains, longer runs per column.
#
# That is why more groups per column cannot help THIS kernel: at nc=4 it already holds the four chains
# its instruction needs, and everything above that is register pressure. See the note below.
#
# ⛔ MORE ZA GROUPS PER COLUMN DOES NOT LIFT THIS KERNEL'S RATE, AND THE gemv-N TABLE DOES NOT TRANSFER.
# gemv-T at n=1024 reaches 514 GB/s where gemv-N reaches 988 on the same bytes, and the obvious read of
# the note above `_sme_gemv_eligible` — group count IS memory-level parallelism, 230 GB/s at two groups
# rising to 1009 at sixteen — says to give each column more than one. It measures the other way.
# Prototyped as nc columns x G ZA row-groups, row step 4L*G, against the shipped kernel:
#
#     n        nc4 G1  nc4 G2  nc4 G4  nc2 G8  nc8 G2
#      256       0.79    0.66    0.42    0.23    0.60
#      512       0.85    0.69    0.47    0.24    0.61
#     1024       0.98    0.80    0.58    0.22    0.71
#
# The load count per element is IDENTICAL across G — G x-loads and 4G A-loads cover 4L*G rows of nc
# columns either way — so this is not traffic. The live set is what changes: G=4 at nc=4 needs sixteen
# x vectors and sixteen A vectors live per iteration, which is the whole register file.
#
# What the gemv-N table actually measures is CONTIGUITY PER COLUMN, not ZA groups: more groups there
# means a taller row block, so more consecutive bytes are read from each column. In the T form the
# columns are already swept whole, so there is nothing for extra groups to make more contiguous.
#
# The 1.9x against gemv-N is therefore still unexplained. A quarter of it is accounted: the T form
# re-reads x once per column block, which at nc=4 is m*n/4 elements — 2 MB against A's 8.4 at n=1024.
# Measured on square Float64 through `gemv!`, best NC per size (bench/probes/sme_gemvt_proto.jl):
#     n        128   256   512  1024  2048
#     NC=2    1.00  2.69  3.79  4.14  1.94
#     NC=4    1.00  2.64  3.93  4.30  2.05
#     NC=8    0.99  2.31  2.78  3.53  1.99
# Four is the best or within noise of it everywhere, and eight is worse at every size — the extra
# concurrent A streams cost more than the x traffic they save. So NC is not swept per call.
# Two is no longer admissible: one strided-register load tuple spans four columns, so NC is a multiple
# of four (`_SME_GEMVT_NCS`).
# PDM: Literal — a literal column-block width of 4; the widest NC that saves x traffic would be 8, which runs slower at every size. | tune: candidate, (4,8)
const _SME_GEMVT_NC = @load_preference("sme_gemvt_nc", 4)::Int   # req8-ok: falsified-derivation literal, see table above
# A pinned value outside the candidate set must fail HERE, at load: the DRAM arm's dispatch
# dispatch on NC without a fallback branch, so an unserved value would run the NC=8 kernel while
# `_sme_gemvt_cabi` sized its blocks and scratch for the pinned one — out-of-bounds stores, silently.
_SME_GEMVT_NC in _SME_GEMVT_NCS || throw(
    ArgumentError(
        "preference sme_gemvt_nc=$(_SME_GEMVT_NC) is not one of $(_SME_GEMVT_NCS): the SME gemv-T kernel " *
            "exists only for those column counts"
    )
)

# THE FLOOR IS ON m, NOT ON m*n, and that is the whole difference from the N form's cut. The fixed
# cost here is per COLUMN — zero ZA, read four slices back, fold — and the work a column does is
# proportional to m, so the overhead ratio falls as 1/m and does not care how many columns follow.
#
# Measured in ONE process, both arms on the same arrays, `_sme_gemvt!` (every tail included) against
# the `_gemv_t_simd!` NEON path it displaces. Two runs, Float64 square:
#
#     m          136   144   152  |  160   168   176   184   192   200   208   216   224   232   256
#     m % 4L       8    16    24  |    0     8    16    24     0     8    16    24     0     8     0
#     SME/NEON  0.69  0.78  0.80  | 1.10  1.19  1.26  1.17  1.60  1.70  1.63  1.52  1.90  1.92  2.23
#
# so it loses below 160 and wins at EVERY m from 160 up, and the floor sits at the break.
#
# ⚠ THE BAND USED TO BE HALF SPEED AT EVERY NON-MULTIPLE OF 4L, and it is not any more. The row tail
# is still scalar and still runs once per column, but it was never the dominant term: the streaming
# `faddv` was, and the ZA-internal drain removes it entirely. With that gone the tail is visible as
# a dip (216 and 248 sag against their neighbours) rather than as a cliff, and 168, 200, 232 — all
# non-multiples — win by 1.19x to 1.92x. The floor moved because the reduction moved, NOT because
# the tail was fixed; vectorising the tail was tried and measured neutral-to-worse, see the note
# above `_SME_GEMVT_SCR`.
#
# ⛔ STILL DO NOT SET THIS FLOOR FROM A SWEEP THAT ONLY LANDS ON MULTIPLES OF 4L, and do not set it
# from one process. The same prototype read m=160 at 1475 ns in one run and 621 ns in the next; at
# these sizes the leading dimension is a small multiple of a page and the operands alias. Every
# number in the table above is a median of five, taken in-process against a same-array control, and
# it reproduced across two runs.
#
# ⛔ m=128 IS AT THE NEON CEILING AND THE MATRIX UNIT CANNOT REACH IT. This is the cell that binds
# gemv-T's gate, so read this before trying to move it. The NEON path runs 128 KB in 844 ns, which is
# 155 GB/s — ABOVE what any other load-and-reduce kernel here reaches on L1-resident data:
#
#     dot 32 KB x2  168 GB/s    dot 128 KB x2  146    asum 64 KB  146    asum 128 KB  146
#
# so the displaced path is not leaving anything on the table. The SME arm cannot take the cell either,
# and the reason is structural rather than tunable: one ZA drain per column is irreducible, it costs
# about 7.8 ns, and at 128 rows a column's own stream is only 4 KB. Narrowing the drain from four ZA
# groups to one would remove three folds out of five ops and still land above the NEON time.
# ⛔ HIDING THE DRAIN RATHER THAN NARROWING IT IS ALSO MEASURED AND ALSO LOSES. A pair-unrolled
# variant accumulating even column blocks in ZA tiles 0-3 and odd blocks in the idle tiles 4-7, so a
# block's windows carry no dependency on the previous block's vertical read, is bitwise identical and
# reads 1.11-1.15x warm and 1.03x cold at this cell and 1.00 at every larger one. It confirms the
# latency is real — about 74 cycles a group, hidden by 32 row windows and not by the 4 this cell has —
# and prices recovering it at a tenth of what the cell needs. Five further mechanisms are measured
# dead here: the ZA fold itself, the zero-mask width, the zero, loop unrolling, and explicit `prfm`
# prefetch (1.002x here, 0.197x at m=1024).
# Accelerate reaches about 457 GB/s here, which is matrix-unit throughput at a per-column cost this
# kernel shape does not have. Moving this cell needs a different decomposition, not a better constant.
#
# ⛔ THE FLOOR IS NOT WHAT HOLDS THE GATE'S BINDING CELL DOWN, AND LOWERING IT MAKES THINGS WORSE.
# The square n=128 is gemv-T's worst gate cell, it sits below this floor, and the obvious move is to
# let SME have it. Measured whole-call, five INDEPENDENT PROCESSES, GB/s, every case verified against
# OpenBLAS:
#
#     n        NEON          SME        SME/NEON
#     128   158-165        103.0-103.7   0.62-0.66
#     100   171-179         64.8-64.9    0.36-0.38
#      64   168-174        117.9-119.4   0.68-0.71
#
# SME is 1.4-2.8x SLOWER at every one of them, and the five processes agree to within 2%. The floor is
# correct as it stands.
#
# ⚠ AND A SINGLE-PROCESS READING SAYS THE OPPOSITE, which is why this table is cross-process. In one
# session the same n=128 cell read SME 184 GB/s against NEON 154 — a 1.20x WIN — and the SME whole
# call there has also measured 374, 727, 1042 and 1300 ns in four different harnesses in one sitting.
# Anything cut against one of those is fitted to noise. The cell's own instability is recorded above;
# this is the second time it has produced a confident wrong answer, so take the cross-process form.
# PDM: Derived — the per-column ZA fill and readback is O(1) against O(m) of streamed column, so the crossover is a row count; it sits at the measured break against the NEON path it displaces. | tune: sweep m at fixed n
const _SME_GEMVT_MINM = @load_preference("sme_gemvt_minm", 5 * _SME_GEMV_BLK)::Int


# Bytes of A up to which the strided kernel runs; above it the multi x multi loop (`_gemvt_mm_ir`)
# does. The criterion is L2 RESIDENCY of the column stream: the strided loop is issue-bound and wins
# while A is served from L2, and loses once A streams from DRAM, where its fixed asm sequence keeps
# fewer loads in flight than the IR loop LLVM schedules. A alone does not get the whole L2 — x is
# re-read per column block, y and the deferred strips are written, and the core keeps other lines —
# so the crossover sits below the cache size. Measured in one process, same buffers, medians of three
# 1 s windows (N = 5-52k one-call samples), strided deferred over multi x multi fused, `_L2_BYTES` =
# 20 MB on the measuring part:
#
#     A MB     8.0   10.0   12.0   12.5   14.0   14.0   15.0   15.1   16.0   18.0   20.0   32.0
#     ratio   1.21   1.19   1.12   1.12   1.09   1.11   1.07   0.94   0.97   0.85   0.85   0.88
#
# The transition is at three quarters of L2, and that is the fraction the default carries.
# PDM: Derived — L2 residency of A, m*n*8 <= 3/4 * _L2_BYTES; the quarter left over is x (re-read per column block), y, the deferred strips and the core's own lines; measured crossover 15 MB of 20. | tune: candidate, sweep m*n at fixed m across _L2_BYTES
const _SME_GEMVT_RESIDENT_MAX = @load_preference("sme_gemvt_resident_max", (3 * _L2_BYTES) ÷ 4)::Int

# y += alpha*A'x. Columns run on ZA in groups of NC; rows run in 4L-row windows, and a ragged row
# count is absorbed by one extra overlapping window inside the kernel rather than a separate pass.
# Only the column tail — under NC whole columns — is scalar.
#
# ⚠ THE RAGGED ROWS MUST STAY INSIDE THE COLUMN BLOCK. A separate pass over the leftover rows is a
# gemv-T of its own over a (m mod 4L) x n block, i.e. n SHORT dots, and short-per-column is this
# kernel's worst shape. At the dominant shape of a real QR solve (m=629, n=2186; 629 mod 4L = 21) the
# 21 leftover rows are 3.3% of the data and cost 25% of the call:
#
#     m        608    629    640
#     m % 4L     0     21      0
#     GB/s     441    351    424      (this instruction's issue-rate ceiling is 525)
#
# ⛔ THE OVERLAPPING WINDOW AS A SECOND CALL IS CORRECT BUT SLOWER — do not reintroduce it. Calling the
# kernel again for one window at row `m - 4L`, x zeroed over the overlap, verifies to 3.9e-16 and
# measures 0.92x at m=629 n=2186 and 0.63x at n=160: a second call re-traverses every column and so
# pays n more per-column ZA drains, which outweigh the short dots it removes. Inside the row loop the
# same window costs one `fmla` per column and no extra drain.
function _sme_gemvt_cabi(
        y::Ptr{Float64}, a::Ptr{Float64}, lda::Int, x::Ptr{Float64},
        m::Int, n::Int, alpha::Float64
    )
    rb = 4 * _SME_L
    mb = (m ÷ rb) * rb                    # rows the kernel's row loop covers
    # ⚠ THE ARM DECIDES THE BLOCK WIDTH, so `nb` cannot be computed before the route. The resident arm
    # reduces inside ZA and is fixed at 8 columns by that layout; the DRAM arm keeps `_SME_GEMVT_NC`.
    # `_gemvt_za_ir` lays its groups, its vertical reads and its store of `y` out for 8 lanes, so at
    # any other streaming vector length every shape takes the DRAM arm, which follows `_SME_L`.
    resident = _SME_L == 8 && m * n * 8 <= _SME_GEMVT_RESIDENT_MAX
    nc = resident ? _SME_GEMVT_ZA_NC : _SME_GEMVT_NC
    nb = (n ÷ nc) * nc                    # columns the kernel covers
    kern = mb > 0 && nb > 0
    if kern
        # The only scratch either arm needs is the `rb`-element x window for the ragged-row chunk.
        # The resident arm writes y directly from streaming mode, so there are no per-column strips and
        # no caller pass over them — see `_gemvt_za_ir` for why that matters beyond the traffic.
        xs = _ws_grow!(_SME_GEMVT_SCR(), rb)
        GC.@preserve xs begin
            atl = Ptr{Float64}(C_NULL)
            xt = Ptr{Float64}(C_NULL)
            if mb < m
                # The chunk is a WHOLE rb-row window ending at row m, so it re-reads the `rb - (m - mb)`
                # rows the loop already accumulated; zeroing those entries of x makes them contribute
                # nothing. Requires m >= rb, which `_SME_GEMVT_MINM` guarantees.
                r0 = m - rb
                ndone = mb - r0
                @inbounds for k in 1:rb
                    xs[k] = k <= ndone ? 0.0 : unsafe_load(x + (r0 + k - 1) * 8)
                end
                atl = a + r0 * 8
                xt = pointer(xs)
            end
            if resident
                _sme_gemvt_za(y, a, lda, x, mb, alpha, nb ÷ nc, atl, xt)
            else
                _sme_gemvt_mrun(nc, y, a, lda, x, mb, alpha, nb ÷ nc, atl, xt)
            end
        end
    end
    # Row tail for the kernel's columns, used only when the kernel did not run at all (m below one
    # row window). When it did, the ragged rows rode in its accumulators. Without this the column tail
    # below starts at `nb` and columns 0..nb-1 would go uncomputed.
    if !kern && mb < m && nb > 0
        mt = m - mb
        At = PtrMatrix{Float64}(a + mb * 8, mt, nb, lda)
        _gemv_t_simd!(mt, nb, alpha, At, x + mb * 8, 1.0, y, Val(false), true)
    end
    # Column tail: whole columns past the last group.
    for j in nb:(n - 1)
        aj = a + j * lda * 8
        s = 0.0
        for i in 0:(m - 1)
            s = muladd(unsafe_load(aj + i * 8), unsafe_load(x + i * 8), s)
        end
        q = y + j * 8
        unsafe_store!(q, muladd(alpha, s, unsafe_load(q)))
    end
    return nothing
end

const _SME_GEMVT_TRAMPOLINE = Ref{Any}(nothing)    # roots the closure against collection
const _SME_GEMVT_ENTRY = Ref{Ptr{Cvoid}}(C_NULL)

# `y` is n long and `x` is m long here — the mirror of the N form — and the kernel reads A as raw
# column-major Float64 with unit row stride.
@inline _sme_gemvt_eligible(::Type{T}, m, n, trans, cj, A, x, y, incx, incy) where {T} =
    T === Float64 && _SME_F64 && trans && !cj && !(@inbounds _EXPFLAG[_EXP19]) && incx == 1 && incy == 1 &&
    eltype(x) === Float64 && eltype(y) === Float64 &&
    _strided1(A) && _dense1(x) && _dense1(y) &&
    m >= _SME_GEMVT_MINM && n > 0 && _SME_GEMVT_ENTRY[] !== C_NULL

# Mode 1 hands `x` and `y` as `PtrVector`s (`_cabi_vec` in `cabi_l2.jl`) and A as a `PtrMatrix`;
# `_dense1` also admits a raw `Ptr`. So an operand here is a `Ptr`, a `PtrVector`, a `PtrMatrix` or
# an array: `pointer` covers all but the first, and the `Ptr` identity covers that one.
@inline _sme_p(v::Ptr{Float64}) = v
@inline _sme_p(v) = pointer(v)

# x := U*x for an upper triangle of order `n >= 2 * _SME_GEMV_BLK`; `xi` is scratch of `n`
# elements.
@inline _sme_trmvu_eligible(::Type{T}, n, A, x) where {T} =
    T === Float64 && _SME_F64 && eltype(x) === Float64 && _strided1(A) && _dense1(x) &&
    _SME_TRMV_MIN <= n <= _SME_TRMV_MAX && _SME_GEMV_ENTRY[] !== C_NULL

@noinline function _sme_trmvu!(n::Int, unit::Bool, A, x, xi)
    Threads.atomic_add!(_SME_GEMV_CALLS, 1)
    GC.@preserve A x xi begin
        ccall(
            _SME_GEMV_ENTRY[], Cvoid,
            (Ptr{Float64}, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Float64, Int),
            _sme_p(x), _sme_p(A), stride(A, 2), _sme_p(xi), n, n, 1.0, unit ? 3 : 2
        )
    end
    return x
end

@noinline function _sme_gemv!(m::Int, n::Int, alpha::Float64, A, x, beta::Float64, y)
    Threads.atomic_add!(_SME_GEMV_CALLS, 1)
    lda = stride(A, 2)
    GC.@preserve y A x begin
        py = _sme_p(y)
        if !iszero(beta) && !isone(beta)
            for i in 0:(m - 1)
                q = py + i * 8
                unsafe_store!(q, beta * unsafe_load(q))
            end
        end
        ccall(
            _SME_GEMV_ENTRY[], Cvoid,
            (Ptr{Float64}, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Float64, Int),
            py, _sme_p(A), lda, _sme_p(x), m, n, alpha, iszero(beta) ? 1 : 0
        )
    end
    return y
end

const _SME_CALLS = Threads.Atomic{Int}(0)

# The gemv kernel's own witness, separate from `_SME_CALLS` so the threading liveness gate that
# reads that one is not perturbed by a gemv.
#
# IT EXISTS BECAUSE A ROUTE WITH NO WITNESS CANNOT BE A/B'd: a predicate that silently declines and
# a kernel that is genuinely no faster produce the same null result. Asking `_SME_CALLS` about a
# gemv answers zero whatever happens, and a control is the only thing that catches that — a plain
# `gemv!` reports zero there too, which is impossible if the counter covered it.
const _SME_GEMV_CALLS = Threads.Atomic{Int}(0)

# The transposed kernel's own witness, for the same reason the N form has one: a predicate that
# silently declines and a kernel that is genuinely no faster produce the same null result.
const _SME_GEMVT_CALLS = Threads.Atomic{Int}(0)

# y := alpha*A'x + beta*y. The kernel ACCUMULATES, so beta is applied here first — over `n` elements,
# which is the short side, so the extra pass is negligible against the m*n stream.
@noinline function _sme_gemvt!(m::Int, n::Int, alpha::Float64, A, x, beta::Float64, y)
    Threads.atomic_add!(_SME_GEMVT_CALLS, 1)
    lda = stride(A, 2)
    GC.@preserve y A x begin
        py = _sme_p(y)
        if iszero(beta)
            for j in 0:(n - 1)
                unsafe_store!(py + j * 8, 0.0)
            end
        elseif !isone(beta)
            for j in 0:(n - 1)
                q = py + j * 8
                unsafe_store!(q, beta * unsafe_load(q))
            end
        end
        ccall(
            _SME_GEMVT_ENTRY[], Cvoid,
            (Ptr{Float64}, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Float64),
            py, _sme_p(A), lda, _sme_p(x), m, n, alpha
        )
    end
    return y
end

# ══ ger: A += alpha * x * y' ON ZA ══════════════════════════════════════════════════════════════
#
# A RANK-1 UPDATE IS `axpy` IN TWO DIMENSIONS: column j is `A[:,j] += (alpha*y[j]) * x`, one fused
# multiply-add per element, read and written. That is the shape `_sme_rmw_ir` already serves in
# BLAS-1, and it is capped the same way — a streaming-mode copy of a resident buffer runs 404 GB/s
# and one `fmul` per vector in z registers drops it to 138, so the wall is z-register arithmetic and
# ZA is what removes it.
#
# ⚠ THE GROUPS GO ACROSS COLUMNS, NOT DOWN ROWS, and that is the whole design. Splitting the rows of
# ONE column across G groups looks natural and fails on short matrices: a column shorter than `4L*G`
# leaves the main loop with no trips, every block falls to a single-group tail, and `zero {za}` is
# still paid once per column. Measured, that arrangement took ger@50 from 0.99 to 0.096 and ger@100
# from 0.65 to 0.146 while helping only n >= 128. Giving each group its OWN COLUMN of the same row
# block instead makes the parallelism independent of `m`, amortizes one `zero {za}` over G columns,
# and loads the block of `x` once for all G of them rather than once per column.
#
# THE WHOLE MATRIX LIVES IN ONE STREAMING REGION. Calling the BLAS-1 `axpy` kernel once per column
# would pay the ~50 ns function-pointer barrier and a ZA prologue n times over, which at n=1024 costs
# more than the entire operation; and ordinary floating-point work between streaming calls carries
# its own ~50 ns whichever side it sits on.
#
# `alpha*y[j]` is hoisted and applied as one fused multiply-add, the operation `_ger_simd!` performs
# through `_axpy_simd!`. The two differ on special values only:
#   * `_ger_simd!` skips a column whose `alpha*y[j]` is zero, as reference `dger` does. This kernel
#     updates every column, so with a non-finite `x[i]` it stores `A[i,j] + x[i]*0 = NaN` where the
#     skip leaves `A[i,j]`.
#   * A is loaded into a zeroed ZA group as `0 + A*1`, so an `A[i,j]` of `-0.0` enters the update as
#     `+0.0`, and a result that would be `-0.0` is `+0.0`.
function _sme_ger_ir(G::Int)
    q = Char(34)
    SC = "target($(q)aarch64.svcount$(q))"
    T4 = "{ <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double> }"
    io = IOBuffer()
    # `alpha*y[j]` broadcast for the column named by `jexpr`.
    bcast = function (jexpr, sfx)
        println(io, "  %yp$sfx = getelementptr inbounds double, ptr %y, i64 $jexpr")
        println(io, "  %ys$sfx = load double, ptr %yp$sfx, align 8")
        println(io, "  %ya$sfx = fmul double %ys$sfx, %alpha")
        println(io, "  %be$sfx = insertelement <vscale x 2 x double> poison, double %ya$sfx, i32 0")
        println(io, "  %bc$sfx = shufflevector <vscale x 2 x double> %be$sfx, <vscale x 2 x double> poison, <vscale x 2 x i32> zeroinitializer")
        println(io, "  %cf$sfx = mul nsw i64 $jexpr, %lda")
        return println(io, "  %ac$sfx = getelementptr inbounds double, ptr %a, i64 %cf$sfx")
    end
    # One whole block of column `sfx` through ZA group `g`, with the block of x already in %xv*.
    blk = function (g, sfx, off)
        println(io, "  %pa$sfx = getelementptr inbounds double, ptr %ac$sfx, i64 $off")
        println(io, "  %ra$sfx = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($SC %pn, ptr %pa$sfx)")
        for k in 0:3
            println(io, "  %av$(sfx)_$k = extractvalue $T4 %ra$sfx, $k")
        end
        println(io, "  call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32 $g,")
        println(io, "    <vscale x 2 x double> %av$(sfx)_0, <vscale x 2 x double> %av$(sfx)_1,")
        println(io, "    <vscale x 2 x double> %av$(sfx)_2, <vscale x 2 x double> %av$(sfx)_3, <vscale x 2 x double> %one)")
        println(io, "  call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32 $g,")
        println(io, "    <vscale x 2 x double> %xv0, <vscale x 2 x double> %xv1,")
        println(io, "    <vscale x 2 x double> %xv2, <vscale x 2 x double> %xv3, <vscale x 2 x double> %bc$sfx)")
        println(io, "  %z$sfx = call $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32 $g)")
        for k in 0:3
            println(io, "  %q$(sfx)_$k = extractvalue $T4 %z$sfx, $k")
        end
        return println(io, "  call void @llvm.aarch64.sve.st1.pn.x4.nxv2f64(<vscale x 2 x double> %q$(sfx)_0, <vscale x 2 x double> %q$(sfx)_1, <vscale x 2 x double> %q$(sfx)_2, <vscale x 2 x double> %q$(sfx)_3, $SC %pn, ptr %pa$sfx)")
    end
    # Rows below one whole block, for column `sfx`, predicated.
    scrap = function (sfx, lbl, pred)
        println(io, "$lbl:")
        println(io, "  %si$sfx = phi i64 [ %whole, %$pred ], [ %sn$sfx, %$lbl ]")
        println(io, "  %sg$sfx = call <vscale x 2 x i1> @llvm.aarch64.sve.whilelt.nxv2i1.i64(i64 %si$sfx, i64 %m)")
        println(io, "  %sa$sfx = getelementptr inbounds double, ptr %ac$sfx, i64 %si$sfx")
        println(io, "  %sx$sfx = getelementptr inbounds double, ptr %x, i64 %si$sfx")
        println(io, "  %sav$sfx = call <vscale x 2 x double> @llvm.aarch64.sve.ld1.nxv2f64(<vscale x 2 x i1> %sg$sfx, ptr %sa$sfx)")
        println(io, "  %sxv$sfx = call <vscale x 2 x double> @llvm.aarch64.sve.ld1.nxv2f64(<vscale x 2 x i1> %sg$sfx, ptr %sx$sfx)")
        println(io, "  %sr$sfx = call <vscale x 2 x double> @llvm.fma.nxv2f64(<vscale x 2 x double> %bc$sfx, <vscale x 2 x double> %sxv$sfx, <vscale x 2 x double> %sav$sfx)")
        println(io, "  call void @llvm.aarch64.sve.st1.nxv2f64(<vscale x 2 x double> %sr$sfx, <vscale x 2 x i1> %sg$sfx, ptr %sa$sfx)")
        println(io, "  %sn$sfx = add nsw i64 %si$sfx, %lanes")
        return println(io, "  %sd$sfx = icmp slt i64 %sn$sfx, %m")
    end
    print(
        io, """
        declare void @llvm.aarch64.sme.za.enable()
        declare void @llvm.aarch64.sme.za.disable()
        declare void @llvm.aarch64.sme.zero(i32)
        declare $SC @llvm.aarch64.sve.ptrue.c64()
        declare <vscale x 2 x i1> @llvm.aarch64.sve.whilelt.nxv2i1.i64(i64, i64)
        declare $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($SC, ptr)
        declare void @llvm.aarch64.sve.st1.pn.x4.nxv2f64(<vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, $SC, ptr)
        declare <vscale x 2 x double> @llvm.aarch64.sve.ld1.nxv2f64(<vscale x 2 x i1>, ptr)
        declare void @llvm.aarch64.sve.st1.nxv2f64(<vscale x 2 x double>, <vscale x 2 x i1>, ptr)
        declare void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32, <vscale x 2 x double>,
          <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>)
        declare $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32)
        declare <vscale x 2 x double> @llvm.fma.nxv2f64(<vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>)
        declare i64 @llvm.vscale.i64()

        define void @entry(ptr %a, i64 %lda, ptr %x, ptr %y, i64 %m, i64 %n, double %alpha) {
          call void @k(ptr %a, i64 %lda, ptr %x, ptr %y, i64 %m, i64 %n, double %alpha)
          ret void
        }
        define internal void @k(ptr %a, i64 %lda, ptr %x, ptr %y, i64 %m, i64 %n, double %alpha) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %pn = call $SC @llvm.aarch64.sve.ptrue.c64()
          %vs = call i64 @llvm.vscale.i64()
          %lanes = shl i64 %vs, 1
          %w = shl i64 %vs, 3
          %e1 = insertelement <vscale x 2 x double> poison, double 1.0, i32 0
          %one = shufflevector <vscale x 2 x double> %e1, <vscale x 2 x double> poison, <vscale x 2 x i32> zeroinitializer
          %nb = sdiv i64 %m, %w
          %whole = mul nsw i64 %nb, %w
          %hasrow = icmp sgt i64 %nb, 0
          %hasscrap = icmp slt i64 %whole, %m
          %cg = sdiv i64 %n, $G
          %cov = mul nsw i64 %cg, $G
          %anyg = icmp sgt i64 %cg, 0
          br i1 %anyg, label %cgrp, label %ctailchk
        cgrp:
          %jg = phi i64 [ 0, %entry ], [ %jgn, %cgend ]
          %j0 = mul nsw i64 %jg, $G
        """
    )
    for g in 0:(G - 1)
        println(io, "  %jj$g = add nsw i64 %j0, $g")
        bcast("%jj$g", "m$g")
    end
    print(
        io, """
          br i1 %hasrow, label %row, label %mscrapchk
        row:
          %b = phi i64 [ 0, %cgrp ], [ %bn, %row ]
          %ro = mul nsw i64 %b, %w
          call void @llvm.aarch64.sme.zero(i32 255)
          %pxb = getelementptr inbounds double, ptr %x, i64 %ro
          %rxb = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($SC %pn, ptr %pxb)
          %xv0 = extractvalue $T4 %rxb, 0
          %xv1 = extractvalue $T4 %rxb, 1
          %xv2 = extractvalue $T4 %rxb, 2
          %xv3 = extractvalue $T4 %rxb, 3
        """
    )
    for g in 0:(G - 1)
        blk(g, "m$g", "%ro")
    end
    print(
        io, """
          %bn = add nuw nsw i64 %b, 1
          %bd = icmp eq i64 %bn, %nb
          br i1 %bd, label %mscrapchk, label %row
        mscrapchk:
          br i1 %hasscrap, label %mscrap0, label %cgend
        """
    )
    for g in 0:(G - 1)
        lbl = "mscrap$g"
        pred = g == 0 ? "mscrapchk" : "mscrap$(g)chk"
        g > 0 && println(io, "$pred:\n  br label %$lbl")
        scrap("m$g", lbl, pred)
        nxt = g == G - 1 ? "cgend" : "mscrap$(g + 1)chk"
        println(io, "  br i1 %sdm$g, label %$lbl, label %$nxt")
    end
    print(
        io, """
        cgend:
          %jgn = add nuw nsw i64 %jg, 1
          %jgd = icmp eq i64 %jgn, %cg
          br i1 %jgd, label %ctailchk, label %cgrp
        ctailchk:
          %hastailc = icmp slt i64 %cov, %n
          br i1 %hastailc, label %ctail, label %fin
        ctail:
          %jt = phi i64 [ %cov, %ctailchk ], [ %jtn, %ctend ]
        """
    )
    bcast("%jt", "t")
    print(
        io, """
          br i1 %hasrow, label %trow, label %tscrapchk
        trow:
          %tb = phi i64 [ 0, %ctail ], [ %tbn, %trow ]
          %tro = mul nsw i64 %tb, %w
          call void @llvm.aarch64.sme.zero(i32 255)
          %tpx = getelementptr inbounds double, ptr %x, i64 %tro
          %trx = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($SC %pn, ptr %tpx)
          %xv0t = extractvalue $T4 %trx, 0
          %xv1t = extractvalue $T4 %trx, 1
          %xv2t = extractvalue $T4 %trx, 2
          %xv3t = extractvalue $T4 %trx, 3
          %tpa = getelementptr inbounds double, ptr %act, i64 %tro
          %tra = call $T4 @llvm.aarch64.sve.ld1.pn.x4.nxv2f64($SC %pn, ptr %tpa)
          %tav0 = extractvalue $T4 %tra, 0
          %tav1 = extractvalue $T4 %tra, 1
          %tav2 = extractvalue $T4 %tra, 2
          %tav3 = extractvalue $T4 %tra, 3
          call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32 0,
            <vscale x 2 x double> %tav0, <vscale x 2 x double> %tav1,
            <vscale x 2 x double> %tav2, <vscale x 2 x double> %tav3, <vscale x 2 x double> %one)
          call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv2f64(i32 0,
            <vscale x 2 x double> %xv0t, <vscale x 2 x double> %xv1t,
            <vscale x 2 x double> %xv2t, <vscale x 2 x double> %xv3t, <vscale x 2 x double> %bct)
          %tz = call $T4 @llvm.aarch64.sme.read.vg1x4.nxv2f64(i32 0)
          %tq0 = extractvalue $T4 %tz, 0
          %tq1 = extractvalue $T4 %tz, 1
          %tq2 = extractvalue $T4 %tz, 2
          %tq3 = extractvalue $T4 %tz, 3
          call void @llvm.aarch64.sve.st1.pn.x4.nxv2f64(<vscale x 2 x double> %tq0, <vscale x 2 x double> %tq1, <vscale x 2 x double> %tq2, <vscale x 2 x double> %tq3, $SC %pn, ptr %tpa)
          %tbn = add nuw nsw i64 %tb, 1
          %tbd = icmp eq i64 %tbn, %nb
          br i1 %tbd, label %tscrapchk, label %trow
        tscrapchk:
          br i1 %hasscrap, label %tscrap, label %ctend
        """
    )
    scrap("t", "tscrap", "tscrapchk")
    print(
        io, """
          br i1 %sdt, label %tscrap, label %ctend
        ctend:
          %jtn = add nuw nsw i64 %jt, 1
          %jtd = icmp eq i64 %jtn, %n
          br i1 %jtd, label %fin, label %ctail
        fin:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }
        """
    )
    print(io, _SME_ATTRS)
    return String(take!(io))
end
# Columns handled at once, one ZA group each. Every group carries its own load, its own pair of ZA
# accumulates and its own store, so groups buy independent memory streams as well as independent
# dependency chains. Measured on the rank-1 update, GB/s over 2n^2 bytes:
#
#     n          128   256   512  1024
#     G=1        240   240   240   240
#     G=2        378   381   381   380
#     G=4        441   450   447   422
#     G=8          -   479   402   435
#
# Four is the best or within noise of it at every size and the ladder is flat from there.
# PDM: Measured — each group carries its own load, accumulates and store, so this is stream count and dependency depth together, not residency or width. | tune: none — orphaned; candidates (1,2,4,8)
const _SME_GER_G = @load_preference("sme_ger_groups", 4)::Int   # req8-ok: swept, see the table above

# The groups span COLUMNS, so a matrix narrower than G needs a narrower kernel; the driver picks the
# widest power of two the columns support from this ladder.
const _SME_GER_GS = Tuple(1 << i for i in 0:Int(log2(_SME_GER_G)))
const _SME_GER_IRS = Dict{Int, String}(g => _sme_ger_ir(g) for g in _SME_GER_GS)

for g in _SME_GER_GS
    @eval @inline $(Symbol("_sme_ger_k", g))(
        a::Ptr{Float64}, lda::Int, x::Ptr{Float64},
        y::Ptr{Float64}, m::Int, n::Int, alpha::Float64
    ) =
        Base.llvmcall(
        ($(_SME_GER_IRS[g]), "entry"), Cvoid,
        Tuple{Ptr{Float64}, Int64, Ptr{Float64}, Ptr{Float64}, Int64, Int64, Float64},
        a, Int64(lda), x, y, Int64(m), Int64(n), alpha
    )
end

# A compile-time ladder over the detected set, generated from it so the two cannot drift.
@eval @inline function _sme_ger_run(g::Int, a, lda, x, y, m, n, alpha)
    $(
        Expr(
            :block, (
                quote
                    if g == $gg
                        return $(Symbol("_sme_ger_k", gg))(a, lda, x, y, m, n, alpha)
                    end
                end for gg in _SME_GER_GS
            )...
        )
    )
    return nothing
end

const _SME_GER_CALLS = Threads.Atomic{Int}(0)
const _SME_GER_TRAMPOLINE = Ref{Any}(nothing)
const _SME_GER_ENTRY = Ref{Ptr{Cvoid}}(C_NULL)

function _sme_ger_cabi(
        a::Ptr{Float64}, lda::Int, x::Ptr{Float64}, y::Ptr{Float64},
        m::Int, n::Int, alpha::Float64
    )
    g = 1
    while 2 * g <= n && 2 * g <= _SME_GER_G
        g *= 2
    end
    _sme_ger_run(g, a, lda, x, y, m, n, alpha)
    return nothing
end

# ⛔ WHOLE ZA BLOCKS OF ROWS ONLY, AND THE REMAINDER IS AN OPEN PROBLEM.
#
# Rows below a whole block have to be finished somehow, and every way of doing it separately costs
# ONE PASS PER COLUMN, which is fatal here: at n=100 a 4-row remainder is 4% of the elements and
# roughly half the run time, because n small per-column calls at a few ns each rival the whole
# operation (Accelerate does the entire n=100 update in 0.57 us). Measured, m=100 against m=96:
# 83 GB/s with a NEON per-column remainder, 62 with a scalar one, 475 with none.
#
# Fusing it into the column body instead needs a PARTIAL `whilelt` predicate, and those are what
# collapse: with the remainder a whole number of vectors the kernel is fine (m=120, a 24-row
# remainder, 335 GB/s), with a partial one it is not (m=100 62, m=97 49, m=129 85).
#
# So the route is taken only where every predicate it issues is FULL, which means `m` a whole number
# of vectors. Rows below a whole ZA block are finished by the kernel's own vector loop, and that
# costs little when there are few of them (m=1000 leaves exactly one vector), which is why the
# condition is `_SME_L` and not the block. n=50 and n=100 are not whole vectors and stay on the SIMD
# path at 0.98 and 0.64.
# PDM: Derived — formula over detected consts: the kernel's own row granularity, `4 * _SME_L`, below and outside of which it has nothing to run.
const _SME_GER_MINM = @load_preference("sme_ger_minm", 4 * _SME_L)::Int

# ⚠ `m % _SME_L == 0` IS WHY ger's WORST CELL IS WORST, AND SPLITTING THE ROWS DOES NOT FIX IT.
# The predicate below sends every m that is not a whole number of vectors to the NEON path, and the
# two rates are far apart. Measured square, Float64, alpha tiny so A stays stable, no copy in the
# timed body, traffic counted as one read plus one write of A:
#
#     n          96   100   104   120   128   132   160   200   256   300
#     n % 8       0     4     0     0     0     4     0     0     0     4
#     GB/s      385   184   336   298   426   150   444   366   458   140
#     path      SME  NEON   SME   SME   SME  NEON   SME   SME   SME  NEON
#
# For scale, `scal` on the same read-modify-write traffic reaches 262-264 GB/s at 72-156 KB, so the
# SME arm is above that roofline and the NEON arm is well under it. ger@100 gates 0.638 while its
# neighbours at 128 and 256 gate 0.961 and 0.942 — the cell is not small-n overhead, it is this cut.
#
# ⛔ DO NOT FIX IT BY SPLITTING THE ROWS. Running the kernel over `(m ÷ L) * L` rows and finishing the
# scrap with a separate `_ger_simd!` measures WORSE than NEON on the whole matrix at every size that
# needs it: n=100 0.45x, 132 0.60x, 156 0.69x, 300 0.66x, 500 0.65x. The scrap pass is short per
# column, and the truncated call still carries the FULL matrix's leading dimension — which at exactly
# the sizes this route exists to serve is not a multiple of `_SME_L`, and that is the cliff below.
#
# ⚠ `stride(A, 2) % _SME_L == 0` IS A SEPARATE REQUIREMENT FROM `m % _SME_L == 0`, and it is only the
# same thing by accident. A plain `Matrix` has `lda == m`, so the row test covers the stride test and
# the second one looks redundant — until the operand is a VIEW. Scanned at m=n=96 against lda=96,
# every lda from 96 to 200:
#
#     lda % _SME_L == 0    1.00x        (96, 104, 112, 120, 128, 160, 176, 184, 192)
#     otherwise            2.4x - 3.1x  (91 of the 105 values tested)
#
# The kernel loads and STORES whole 512-bit vectors down each column, so a column stride that is not a
# whole number of them puts every column's writes at a different offset inside the line. Reads barely
# notice — the same scan through `_sme_gemv!` costs 4-16%, and through `_sme_gemvt!` 13-18% — but ger
# writes A, and that is the whole difference.
#
# It was reachable: `ger!` on `view(B, 1:96, 1:96)` with `B` 100x100 took the SME path at 153 GB/s
# where the plain 96x96 matrix runs 388, and at lda=129 it fell to 123, BELOW the NEON path it
# displaced. With the stride test in place those route to NEON: 963 -> 812 ns and 1196 -> 833.
#
# ⛔ AND THE KERNEL'S OWN PREDICATED SCRAP IS NOT THE ANSWER EITHER — it already exists (`mscrap0`..
# `mscrapG` below), it is CORRECT at every m, and it is slower than NEON everywhere it would be used:
#
#     n        100   101   132   156   255   300   500  1001
#     SME/NEON 0.56  0.45  0.63  0.43  0.44  0.55  0.56  0.66
#
# so relaxing the predicate is not a one-line win. The scrap runs once per COLUMN GROUP: at m=100 it
# adds 555 ns over the same call truncated to 96 rows, for 400 elements — 1.4 ns per element against
# 0.02 on the whole-vector path, about 7 cycles per predicated operation. That is the per-column
# remainder cost this file documents for gemv-T and `_sme_ger_ir`, and it is architectural.
#
# ⛔ AN OVERLAPPING FINAL VECTOR CANNOT RESCUE IT, unlike the N-form gemv store path. ger ACCUMULATES
# into A, so a last vector placed at `m - L` re-applies the update to the `L - m % L` rows it overlaps.
# Overlap is only sound when the kernel STORES.
@inline _sme_ger_eligible(::Type{T}, m, n, cj, A, x, y, incx, incy) where {T} =
    T === Float64 && _SME_F64 && !cj && incx == 1 && incy == 1 &&
    eltype(x) === Float64 && eltype(y) === Float64 &&
    _strided1(A) && _dense1(x) && _dense1(y) &&
    2 * m * n >= _SME_GEMV_MINWORK && m >= _SME_GER_MINM && m % _SME_L == 0 && stride(A, 2) % _SME_L == 0 &&
    n > 0 && _SME_GER_ENTRY[] !== C_NULL

@noinline function _sme_ger!(m::Int, n::Int, alpha::Float64, x, y, A)
    Threads.atomic_add!(_SME_GER_CALLS, 1)
    lda = stride(A, 2)
    GC.@preserve A x y begin
        ccall(
            _SME_GER_ENTRY[], Cvoid,
            (Ptr{Float64}, Int, Ptr{Float64}, Ptr{Float64}, Int, Int, Float64),
            _sme_p(A), lda, _sme_p(x), _sme_p(y), m, n, alpha
        )
    end
    return A
end

@noinline function _gemm_sme!(
        C, A, B, alpha::Float64, beta::Float64, m::Int, n::Int, k::Int,
        tA::Bool, tB::Bool
    )
    Threads.atomic_add!(_SME_CALLS, 1)
    asz, bsz, MC, NC, KC = _sme_scratch_sizes(m, n, k)
    # The pack buffers are per-TASK (`_gemm_scratch` -> `_gpackws`), not per-thread: cooperative
    # A-packing meets the other workers at a barrier while the packed B panel is live. Going
    # through `_gemm_scratch` keeps both growths at the one growth point, so a single barrier
    # covers them.
    Ap, Bp = _gemm_scratch(Float64, asz, bsz)
    ldc = stride(C, 2); lda = stride(A, 2); ldb = stride(B, 2)
    GC.@preserve C A B Ap Bp begin
        ccall(
            _SME_ENTRY[], Cvoid,
            (
                Ptr{Float64}, Int, Ptr{Float64}, Int, Ptr{Float64}, Int,
                Int, Int, Int, Float64, Float64, Int, Int,
                Ptr{Float64}, Ptr{Float64}, Int, Int, Int,
            ),
            pointer(C), ldc, pointer(A), lda, pointer(B), ldb,
            m, n, k, alpha, beta, tA ? 1 : 0, tB ? 1 : 0,
            pointer(Ap), pointer(Bp), MC, NC, KC
        )
    end
    return C
end

# ── syrk in one pass over the macrokernel ───────────────────────────────────────────────────────
# One triangle of C := alpha·op(A)·op(A)ᵀ (+ C). op(A) is packed ONCE per depth block and the panel
# serves as both operands, which the equal register tile (`_SME_MR == _SME_NR`) and the equal panel
# layouts allow. The macrokernel then runs on the tiles of the triangle only:
#   - row blocks of `MC` rows, each against every column on the far side of its diagonal block;
#   - inside a diagonal block, column groups of `_SME_SYRK_G` tiles against the rows between the
#     block's edge and the group;
#   - each group's own square into the scratch `S`, whose triangle is then moved into C. The other
#     triangle of C is never written.
# `alpha == -1` subtracts the products. Any other `alpha != 1` cannot ride in the panel, which is
# both operands, so a scaled copy of the panel is the left operand. With `alpha == ±1` and
# op(A) = A a small panel is read in place, as in `_sme_gemm!`. `over` overwrites the triangle;
# otherwise the product is added to it.
#
# Group width in register tiles. Measured on an Apple part with SME, one thread, square A, time in
# microseconds at G = 2 | G = 4: 128 11.1 | 12.9, 256 57.6 | 59.9, 512 350 | 389, 1024 2271 | 2313,
# 2048 21177 | 21320.
# PDM: Measured — tile groups per product of the one-pass syrk; 2 is 1 to 14 percent faster than 4 from n = 128 to 2048 on an Apple part with SME | tune: none (no calibrator yet); by hand: time syrk! at n = 128..2048 for 1, 2, 4
const _SME_SYRK_G = @load_preference("sme_syrk_g", 2)::Int   # req8-ok: measured, table above

# `D := s * P` for a panel of `len` elements, a whole number of register tiles, in streaming mode:
# the panel is one row tile of depth `len / MR` to the scaled pack.
function _sme_scaled_copy!(D::Ptr{Float64}, P::Ptr{Float64}, len::Int, s::Float64)
    d = len ÷ _SME_MR
    _sme_pack_A!(D, P, _SME_MR, 0, 0, _SME_MR, d, d, s)
    return nothing
end

# ── The triangle of a group's square, from the scratch to C, in streaming mode ──────────────────
# `c[i, j] (+)= s[i, j]` for the `upper` or lower triangle of the leading `gn` x `gn` part, and
# with `two` `s[i, j] + s[j, i]`. The core reads a square that a streaming region has just
# written slowly, so the move runs in streaming mode. Measured on an Apple part with SME, one
# thread, syrk at n = 32, microseconds per call: 1.18 with the move as a loop of the core, 0.28
# with this kernel.
#
# `two` first adds the transpose to `s` in place, in blocks of `L` x `L` of the triangle: the
# mirror block is loaded into ZA tile 0 by columns and read back by rows.
#
# The move takes each column in vectors that start on a vector boundary of C's memory, under a lane
# predicate for the rows of the triangle, so that no store into C crosses a cache line: a
# predicated store that does costs about 5 ns (syrk at n = 48 into a C with a leading dimension
# of 50: 1.45 microseconds with vectors that start at the column, 0.53 with these). `s` is
# loaded in whole vectors from the same rows and must be readable one vector before its first
# element and one past its last. Its leading dimension and extent are multiples of `L`.
function _sme_trimove_ir(two::Bool, acc::Bool, T)
    L = T.L
    io = IOBuffer()
    print(io, _sme_decls(T))
    args = "ptr %c, i64 %ldc, ptr %s, i64 %lds, i64 %gn, i64 %isup"
    print(
        io, """
        declare void @llvm.aarch64.sve.st1.$(T.nx)($(T.vec), $(T.pred), ptr)
        declare $(T.vec) @llvm.aarch64.sme.read.horiz.$(T.nx)($(T.vec), $(T.pred), i32, i32)

        define void @entry($args) {
          call void @trimove($args)
          ret void
        }

        define internal void @trimove($args) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %up = icmp ne i64 %isup, 0
          %go = icmp sgt i64 %gn, 0
          br i1 %go, label %$(two ? "jb" : "col"), label %done

        """
    )
    if two
        print(
            io, """
            jb:
              %J = phi i64 [ 0, %entry ], [ %Jn, %jbend ]
              %Jn = add nuw nsw i64 %J, $L
              br label %ib

            ib:
              %I = phi i64 [ 0, %jb ], [ %In, %ibend ]
              %In = add nuw nsw i64 %I, $L
              %su = icmp sge i64 %I, %Jn
              %sl = icmp sle i64 %In, %J
              %skip = select i1 %up, i1 %su, i1 %sl
              br i1 %skip, label %ibend, label %blk

            blk:
            """
        )
        for cc in 0:(L - 1)
            print(
                io, """
                  %mc$cc = add nuw nsw i64 %I, $cc
                  %mo$cc = mul nsw i64 %mc$cc, %lds
                  %mp$cc = getelementptr inbounds $(T.ty), ptr %s, i64 %mo$cc
                  %mq$cc = getelementptr inbounds $(T.ty), ptr %mp$cc, i64 %J
                  call void @llvm.aarch64.sme.ld1$(T.sfx).vert($(T.pred) splat (i1 true), ptr %mq$cc, i32 0, i32 $cc)
                """
            )
        end
        for cc in 0:(L - 1)
            print(
                io, """
                  %tc$cc = add nuw nsw i64 %J, $cc
                  %to$cc = mul nsw i64 %tc$cc, %lds
                  %tp$cc = getelementptr inbounds $(T.ty), ptr %s, i64 %to$cc
                  %tq$cc = getelementptr inbounds $(T.ty), ptr %tp$cc, i64 %I
                  %tv$cc = load $(T.vec), ptr %tq$cc, align $(T.bytes)
                  %th$cc = call $(T.vec) @llvm.aarch64.sme.read.horiz.$(T.nx)($(T.vec) zeroinitializer, $(T.pred) splat (i1 true), i32 0, i32 $cc)
                  %tw$cc = fadd $(T.vec) %tv$cc, %th$cc
                  store $(T.vec) %tw$cc, ptr %tq$cc, align $(T.bytes)
                """
            )
        end
        print(
            io, """
              br label %ibend

            ibend:
              %id = icmp slt i64 %In, %gn
              br i1 %id, label %ib, label %jbend

            jbend:
              %jd = icmp slt i64 %Jn, %gn
              br i1 %jd, label %jb, label %col

            """
        )
    end
    print(
        io, """
        col:
          %j = phi i64 [ 0, %$(two ? "jbend" : "entry") ], [ %jn, %colend ]
          %jn = add nuw nsw i64 %j, 1
          %a = select i1 %up, i64 0, i64 %j
          %b = select i1 %up, i64 %jn, i64 %gn
          %so = mul nsw i64 %j, %lds
          %sp = getelementptr inbounds $(T.ty), ptr %s, i64 %so
          %co = mul nsw i64 %j, %ldc
          %cp = getelementptr inbounds $(T.ty), ptr %c, i64 %co
          %ca = getelementptr inbounds $(T.ty), ptr %cp, i64 %a
          %ai = ptrtoint ptr %ca to i64
          %aw = lshr i64 %ai, $(trailing_zeros(T.bytes))
          %mis = and i64 %aw, $(L - 1)
          %r0 = sub nsw i64 %a, %mis
          br label %vec

        vec:
          %r = phi i64 [ %r0, %col ], [ %rn, %vec ]
          %rn = add nsw i64 %r, $L
          %pb = call $(T.pred) @$(T.wl)(i64 %r, i64 %b)
          %pa = call $(T.pred) @$(T.wl)(i64 %r, i64 %a)
          %na = xor $(T.pred) %pa, splat (i1 true)
          %p = and $(T.pred) %pb, %na
          %sq = getelementptr $(T.ty), ptr %sp, i64 %r
          %cq = getelementptr $(T.ty), ptr %cp, i64 %r
          %v0 = load $(T.vec), ptr %sq, align $(T.bytes)
        """
    )
    v = "v0"
    if acc
        print(
            io, """
              %cv = call $(T.vec) @$(T.ld1)($(T.pred) %p, ptr %cq)
              %v1 = fadd $(T.vec) %v0, %cv
            """
        )
        v = "v1"
    end
    print(
        io, """
          call void @llvm.aarch64.sve.st1.$(T.nx)($(T.vec) %$v, $(T.pred) %p, ptr %cq)
          %vd = icmp slt i64 %rn, %b
          br i1 %vd, label %vec, label %colend

        colend:
          %cd = icmp slt i64 %jn, %gn
          br i1 %cd, label %col, label %done

        done:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }
        """
    )
    print(io, _sme_attrs(T))
    return String(take!(io))
end

const _SME_TRIMOVE = _sme_trimove_ir(false, false, _SME_T64)
const _SME_TRIMOVE_ACC = _sme_trimove_ir(false, true, _SME_T64)
const _SME_TRIMOVE2 = _sme_trimove_ir(true, false, _SME_T64)
const _SME_TRIMOVE2_ACC = _sme_trimove_ir(true, true, _SME_T64)

@inline function _sme_trimove!(
        C::Ptr{Float64}, ldc::Int, S::Ptr{Float64}, lds::Int, gn::Int, up::Bool, two::Bool,
        acc::Bool
    )
    T = Tuple{Ptr{Float64}, Int64, Ptr{Float64}, Int64, Int64, Int64}
    if two
        if acc
            Base.llvmcall((_SME_TRIMOVE2_ACC, "entry"), Cvoid, T, C, ldc, S, lds, gn, Int64(up))
        else
            Base.llvmcall((_SME_TRIMOVE2, "entry"), Cvoid, T, C, ldc, S, lds, gn, Int64(up))
        end
    elseif acc
        Base.llvmcall((_SME_TRIMOVE_ACC, "entry"), Cvoid, T, C, ldc, S, lds, gn, Int64(up))
    else
        Base.llvmcall((_SME_TRIMOVE, "entry"), Cvoid, T, C, ldc, S, lds, gn, Int64(up))
    end
    return nothing
end

# ── A symmetric matrix from its stored triangle, in streaming mode ──────────────────────────────
# `d[i, j] = a[i, j]` on the `upper` or lower triangle of the order-`n` matrix `a` and
# `d[i, j] = a[j, i]` on the other one. symm hands `d` to the gemm kernel, which reads a matrix
# that the core has just written slowly, so the expansion runs in streaming mode.
#
# The stored triangle is walked in blocks of `L` x `L`. A block is loaded into ZA tile 0 by
# columns; its columns go to the same block of `d` and its rows to the mirror block. In a diagonal
# block each column takes the lanes of the other triangle from the row of the same index. Every
# store is a whole vector, so `d` must hold `cld(n, L) * L` rows; rows from `n` on receive
# unspecified values.
function _sme_symexp_ir(T)
    L = T.L
    io = IOBuffer()
    print(io, _sme_decls(T))
    args = "ptr %d, i64 %ldd, ptr %a, i64 %lda, i64 %n, i64 %isup"
    print(
        io, """
        declare $(T.vec) @llvm.aarch64.sme.read.horiz.$(T.nx)($(T.vec), $(T.pred), i32, i32)
        declare $(T.vec) @llvm.aarch64.sme.read.vert.$(T.nx)($(T.vec), $(T.pred), i32, i32)

        define void @entry($args) {
          call void @symexp($args)
          ret void
        }

        define internal void @symexp($args) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %up = icmp ne i64 %isup, 0
          %go = icmp sgt i64 %n, 0
          br i1 %go, label %jb, label %done

        jb:
          %J = phi i64 [ 0, %entry ], [ %Jn, %jbend ]
          %Jn = add nuw nsw i64 %J, $L
          %cleft = sub nsw i64 %n, %J
          %cfew = icmp slt i64 %cleft, $L
          %cols = select i1 %cfew, i64 %cleft, i64 $L
          br label %ib

        ib:
          %I = phi i64 [ 0, %jb ], [ %In, %ibend ]
          %In = add nuw nsw i64 %I, $L
          %su = icmp sgt i64 %I, %J
          %sl = icmp slt i64 %I, %J
          %skip = select i1 %up, i1 %su, i1 %sl
          br i1 %skip, label %ibend, label %blk

        blk:
          %rleft = sub nsw i64 %n, %I
          %rfew = icmp slt i64 %rleft, $L
          %rows = select i1 %rfew, i64 %rleft, i64 $L
          %prow = call $(T.pred) @$(T.wl)(i64 %I, i64 %n)
          %ao = mul nsw i64 %J, %lda
          %ab0 = getelementptr inbounds $(T.ty), ptr %a, i64 %ao
          %ab = getelementptr inbounds $(T.ty), ptr %ab0, i64 %I
          %do = mul nsw i64 %J, %ldd
          %db0 = getelementptr inbounds $(T.ty), ptr %d, i64 %do
          %db = getelementptr inbounds $(T.ty), ptr %db0, i64 %I
          br label %ld

        ld:
          %lc = phi i64 [ 0, %blk ], [ %lcn, %ld ]
          %lo = mul nsw i64 %lc, %lda
          %lp = getelementptr inbounds $(T.ty), ptr %ab, i64 %lo
          %ls = trunc i64 %lc to i32
          call void @llvm.aarch64.sme.ld1$(T.sfx).vert($(T.pred) %prow, ptr %lp, i32 0, i32 %ls)
          %lcn = add nuw nsw i64 %lc, 1
          %ldd1 = icmp slt i64 %lcn, %cols
          br i1 %ldd1, label %ld, label %pick

        pick:
          %diag = icmp eq i64 %I, %J
          br i1 %diag, label %dg, label %sv

        dg:
          %gc = phi i64 [ 0, %pick ], [ %gcn, %dg ]
          %gcn = add nuw nsw i64 %gc, 1
          %gs = trunc i64 %gc to i32
          %gv = call $(T.vec) @llvm.aarch64.sme.read.vert.$(T.nx)($(T.vec) zeroinitializer, $(T.pred) splat (i1 true), i32 0, i32 %gs)
          %gb = select i1 %up, i64 %gcn, i64 %gc
          %gw = call $(T.pred) @$(T.wl)(i64 0, i64 %gb)
          %gx = xor $(T.pred) %gw, splat (i1 true)
          %gm = select i1 %up, $(T.pred) %gx, $(T.pred) %gw
          %gh = call $(T.vec) @llvm.aarch64.sme.read.horiz.$(T.nx)($(T.vec) %gv, $(T.pred) %gm, i32 0, i32 %gs)
          %go2 = mul nsw i64 %gc, %ldd
          %gp = getelementptr inbounds $(T.ty), ptr %db, i64 %go2
          store $(T.vec) %gh, ptr %gp, align $(T.bytes)
          %gd = icmp slt i64 %gcn, %cols
          br i1 %gd, label %dg, label %ibend

        sv:
          %vc = phi i64 [ 0, %pick ], [ %vcn, %sv ]
          %vcn = add nuw nsw i64 %vc, 1
          %vs = trunc i64 %vc to i32
          %vo = mul nsw i64 %vc, %ldd
          %vp = getelementptr inbounds $(T.ty), ptr %db, i64 %vo
          call void @llvm.aarch64.sme.st1$(T.sfx).vert($(T.pred) splat (i1 true), ptr %vp, i32 0, i32 %vs)
          %vd = icmp slt i64 %vcn, %cols
          br i1 %vd, label %sv, label %shpre

        shpre:
          %mo = mul nsw i64 %I, %ldd
          %mb0 = getelementptr inbounds $(T.ty), ptr %d, i64 %mo
          %mb = getelementptr inbounds $(T.ty), ptr %mb0, i64 %J
          br label %sh

        sh:
          %hr = phi i64 [ 0, %shpre ], [ %hrn, %sh ]
          %hrn = add nuw nsw i64 %hr, 1
          %hs = trunc i64 %hr to i32
          %ho = mul nsw i64 %hr, %ldd
          %hp = getelementptr inbounds $(T.ty), ptr %mb, i64 %ho
          call void @llvm.aarch64.sme.st1$(T.sfx).horiz($(T.pred) splat (i1 true), ptr %hp, i32 0, i32 %hs)
          %hd = icmp slt i64 %hrn, %rows
          br i1 %hd, label %sh, label %ibend

        ibend:
          %id = icmp slt i64 %In, %n
          br i1 %id, label %ib, label %jbend

        jbend:
          %jd = icmp slt i64 %Jn, %n
          br i1 %jd, label %jb, label %done

        done:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }
        """
    )
    print(io, _sme_attrs(T))
    return String(take!(io))
end

const _SME_SYMEXP = _sme_symexp_ir(_SME_T64)

@inline function _sme_symexp_k!(
        D::Ptr{Float64}, ldd::Int, A::Ptr{Float64}, lda::Int, n::Int, up::Bool
    )
    Base.llvmcall(
        (_SME_SYMEXP, "entry"), Cvoid, Tuple{Ptr{Float64}, Int64, Ptr{Float64}, Int64, Int64, Int64},
        D, ldd, A, lda, n, Int64(up)
    )
    return nothing
end

# One block of the triangle. Rank-k: `la·raᵀ`. Rank-2k (`two`): `la·rbᵀ + lb·raᵀ`. `i0`/`j0` are
# the first row and column tile; `ipa`/`ksa` and `ipb`/`ksb` the strides of the A and B panels.
@inline function _sme_rk_block!(
        C::Ptr{Float64}, ldc::Int, la::Ptr{Float64}, ra::Ptr{Float64}, lb::Ptr{Float64},
        rb::Ptr{Float64}, ipa::Int, ksa::Int, ipb::Int, ksb::Int, i0::Int, j0::Int,
        nip::Int, njp::Int, kce::Int, mrem::Int, nrem::Int, ov::Bool, two::Bool, sub::Bool
    )
    if two
        _sme_macro!(
            C, ldc, la + i0 * ipa * 8, rb + j0 * ipb * 8, nip, njp, kce,
            ipa, ksa, ipb, ksb, mrem, nrem, ov, sub
        )
        _sme_macro!(
            C, ldc, lb + i0 * ipb * 8, ra + j0 * ipa * 8, nip, njp, kce,
            ipb, ksb, ipa, ksa, mrem, nrem, false, sub
        )
    else
        _sme_macro!(
            C, ldc, la + i0 * ipa * 8, ra + j0 * ipa * 8, nip, njp, kce,
            ipa, ksa, ipa, ksa, mrem, nrem, ov, sub
        )
    end
    return nothing
end

function _sme_syrk_k!(
        C::Ptr{Float64}, ldc::Int, A::Ptr{Float64}, lda::Int, B::Ptr{Float64}, ldb::Int,
        n::Int, k::Int, alpha::Float64, up::Bool, tr::Bool, over::Bool,
        P1::Ptr{Float64}, P2::Ptr{Float64}, MC::Int, KC::Int
    )
    MR = _SME_MR
    two = B != C_NULL
    sub = alpha == -1.0
    sub && (alpha = 1.0)
    np = cld(n, MR); npad = np * MR
    lrem = n - (np - 1) * MR                    # live rows (columns) of the last tile
    lds = _SME_SYRK_G * MR
    # The group square, with one vector of margin on both sides (`_sme_trimove!`), then the
    # scaled panel.
    S = P2 + _SME_L * 8; Ps = S + (lds * lds + _SME_L) * 8
    mct = max(1, MC ÷ MR)
    pc = 0
    while pc < k
        kce = min(KC, k - pc)
        kpad = cld(kce, _SME_L) * _SME_L
        ov = over && iszero(pc)
        local la::Ptr{Float64}, ra::Ptr{Float64}, lb::Ptr{Float64}, rb::Ptr{Float64}
        local ipa::Int, ksa::Int, ipb::Int, ksb::Int
        if _sme_inplace_a(n, kce, np, lda, alpha, tr) &&
                (!two || _sme_inplace_a(n, kce, np, ldb, alpha, tr))
            la = A + pc * lda * 8; ra = la; ipa = MR; ksa = lda
            lb = B + pc * ldb * 8; rb = lb; ipb = MR; ksb = ldb
        else
            # Rank-2k carries alpha in the A panel, which is the left operand of one product and
            # the right operand of the other. Rank-k cannot: its one panel is both operands.
            pal = two ? alpha : 1.0
            Pb = P1 + npad * kpad * 8
            if tr
                _sme_packb!(P1, A + pc * 8, lda, kpad, kce, n, npad ÷ _SME_L)
                isone(pal) || _sme_scale_panel!(P1, npad * kpad, pal)
                two && _sme_packb!(Pb, B + pc * 8, ldb, kpad, kce, n, npad ÷ _SME_L)
            else
                _sme_pack_A!(P1, A, lda, 0, pc, n, kce, kpad, pal)
                two && _sme_pack_A!(Pb, B, ldb, 0, pc, n, kce, kpad, 1.0)
            end
            la = P1; ra = P1; lb = Pb; rb = Pb
            if !two && !isone(alpha)
                _sme_scaled_copy!(Ps, P1, npad * kpad, alpha)
                la = Ps
            end
            ipa = kpad * MR; ksa = MR; ipb = ipa; ksb = MR
        end
        t0 = 0
        while t0 < np
            t1 = min(np, t0 + mct)
            tlast = t1 == np ? lrem : MR
            if up && t1 < np
                _sme_rk_block!(
                    C + (t0 + t1 * ldc) * MR * 8, ldc, la, ra, lb, rb, ipa, ksa, ipb, ksb,
                    t0, t1, t1 - t0, np - t1, kce, MR, lrem, ov, two, sub
                )
            elseif !up && t0 > 0
                _sme_rk_block!(
                    C + t0 * MR * 8, ldc, la, ra, lb, rb, ipa, ksa, ipb, ksb,
                    t0, 0, t1 - t0, t0, kce, tlast, MR, ov, two, sub
                )
            end
            g0 = t0
            while g0 < t1
                g1 = min(t1, g0 + _SME_SYRK_G)
                glast = g1 == np ? lrem : MR
                if up && g0 > t0
                    _sme_rk_block!(
                        C + (t0 + g0 * ldc) * MR * 8, ldc, la, ra, lb, rb, ipa, ksa, ipb, ksb,
                        t0, g0, g0 - t0, g1 - g0, kce, MR, glast, ov, two, sub
                    )
                elseif !up && g1 < t1
                    _sme_rk_block!(
                        C + (g1 + g0 * ldc) * MR * 8, ldc, la, ra, lb, rb, ipa, ksa, ipb, ksb,
                        g1, g0, t1 - g1, g1 - g0, kce, tlast, MR, ov, two, sub
                    )
                end
                # The group's own square: one product into S. Rank-2k adds S and its transpose.
                _sme_macro!(
                    S, lds, la + g0 * ipa * 8, (two ? rb + g0 * ipb * 8 : ra + g0 * ipa * 8),
                    g1 - g0, g1 - g0, kce, ipa, ksa, (two ? ipb : ipa), (two ? ksb : ksa),
                    glast, glast, true, sub
                )
                r0 = g0 * MR
                gn = min(n, g1 * MR) - r0
                _sme_trimove!(C + (r0 + r0 * ldc) * 8, ldc, S, lds, gn, up, two, !ov)
                g0 = g1
            end
            t0 = t1
        end
        pc += KC
    end
    return nothing
end

const _SME_SYRK_TRAMPOLINE = Ref{Any}(nothing)
const _SME_SYRK_ENTRY = Ref{Ptr{Cvoid}}(C_NULL)

# `B` is null for rank-k. `flags`: bit 0 upper, bit 1 transposed, bit 2 overwrite. Bit 3 selects
# the symmetric expansion instead: `C` (order `n`, `cld(n, L) * L` rows) from the triangle of `A`.
function _sme_syrk_cabi(
        C::Ptr{Float64}, ldc::Int, A::Ptr{Float64}, lda::Int, B::Ptr{Float64}, ldb::Int,
        n::Int, k::Int, alpha::Float64, flags::Int, P1::Ptr{Float64}, P2::Ptr{Float64},
        MC::Int, KC::Int
    )
    isodd(flags >> 3) && return _sme_symexp_k!(C, ldc, A, lda, n, isodd(flags))
    _sme_syrk_k!(
        C, ldc, A, lda, B, ldb, n, k, alpha, isodd(flags), isodd(flags >> 1), isodd(flags >> 2),
        P1, P2, MC, KC
    )
    return nothing
end

# Whether syrk (`B === A`) or syr2k takes the one-pass route: Float64 strided operands on a machine
# whose kernel is published, from an order of two register tiles. Measured on an Apple part with
# SME, one thread, time of the other route over time of this one, at k = 8 | k = 32 | k = n:
#   syrk   n = 8  - | 1.10 | 0.49,  12  0.75 | 1.76 | 0.94,  16  1.07 | 2.69 | 1.88,  24  1.33 | 2.87 | 2.49,
#          32  1.95 | 3.19 | 3.19,  47  2.07 | 3.94 | 4.48
#   syr2k  n = 8  - | 0.83 | 0.49,  12  0.78 | 1.46 | 0.92,  16  1.17 | 2.33 | 1.66,  24  1.47 | 2.54 | 2.26,
#          32  4.72 | 3.21 | 3.21,  47  2.50 | 4.44 | 4.81
# Called alone the route wins from one tile. Inside a factorization the blocks of that order have
# just been written by the core, which the matrix unit reads slowly: with a floor of one tile
# potrf took 1.79 times as long at n = 32 and 1.64 times at n = 50, potri 1.27 times at n = 32.
# PDM: Derived — two register tiles (`2 * _SME_MR`): the smallest order at which the route wins inside its LAPACK callers as well as alone, tables above. | tune: n/a, follows the tile
@inline _sme_syrk_owns(::Type{T}, n::Int, C, A, B) where {T} =
    _SME_F64 && T === Float64 && n >= 2 * _SME_MR &&
    _all_eltype(Float64, C, A, B) &&
    _strided1(C) && _strided1(A) && _strided1(B) && _SME_SYRK_ENTRY[] !== C_NULL

# C's triangle := alpha·op(A)·op(A)ᵀ (`two` false; B is not read) or
# alpha·(op(A)·op(B)ᵀ + op(B)·op(A)ᵀ), added to C unless `over`.
@noinline function _sme_syrk!(
        up::Bool, tr::Bool, alpha::Float64, A, B, C, n::Int, k::Int, over::Bool, two::Bool
    )
    Threads.atomic_add!(_SME_CALLS, 1)
    MC, _, KC = _sme_blocks(Float64, n, two ? 2 * n : n, k)
    kpad = cld(min(KC, k), _SME_L) * _SME_L
    npad = cld(n, _SME_MR) * _SME_MR
    sd = _SME_SYRK_G * _SME_MR
    P1, P2 = _gemm_scratch(
        Float64, (two ? 2 : 1) * npad * kpad,
        sd * sd + 2 * _SME_L + (two || isone(abs(alpha)) ? 0 : npad * kpad)
    )
    GC.@preserve C A B P1 P2 begin
        ccall(
            _SME_SYRK_ENTRY[], Cvoid,
            (
                Ptr{Float64}, Int, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Float64, Int,
                Ptr{Float64}, Ptr{Float64}, Int, Int,
            ),
            pointer(C), stride(C, 2), pointer(A), stride(A, 2),
            two ? pointer(B) : Ptr{Float64}(C_NULL), stride(B, 2), n, k, alpha,
            (up ? 1 : 0) | (tr ? 2 : 0) | (over ? 4 : 0), pointer(P1), pointer(P2), MC, KC
        )
    end
    return C
end

# `D := ` the symmetric matrix whose `up` or lower triangle `A` stores. `D` has at least
# `cld(n, _SME_L) * _SME_L` rows. `D` and `A` are Float64 with unit row stride (`_strided1`): an
# array, a view or a `PtrMatrix`, which is what a C caller's operand is.
@noinline function _sme_symexp!(D, up::Bool, A, n::Int)
    GC.@preserve D A begin
        ccall(
            _SME_SYRK_ENTRY[], Cvoid,
            (
                Ptr{Float64}, Int, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Float64, Int,
                Ptr{Float64}, Ptr{Float64}, Int, Int,
            ),
            pointer(D), stride(D, 2), pointer(A), stride(A, 2), Ptr{Float64}(C_NULL), 0, n, 0, 0.0,
            (up ? 1 : 0) | 8, Ptr{Float64}(C_NULL), Ptr{Float64}(C_NULL), 0, 0
        )
    end
    return D
end

# ── trmm in one pass over the macrokernel ───────────────────────────────────────────────────────
# B := op(A)·B (left) or B := B·op(A) (right), A triangular, unscaled. The operand that B supplies
# is packed before the rows it comes from are overwritten, so the product is written straight into
# B. The triangle is packed in groups of `_SME_TRMM_G` tiles, each with only the depth range on
# which it is nonzero; the pack loads zero for the part of a group's block that lies outside the
# triangle (`_sme_pack_A_tri!`, `_sme_packb_tri!`). A unit diagonal is packed as zero too, and the
# group's product is then added to B instead of replacing it. `upper` describes op(A), so the
# stored triangle is the other one when `tr`.
#
# Left: B is one packed panel (`_sme_trmm!` hands over as many columns as the panel budget holds).
# Rows are taken in blocks of `MC`; inside a block each group multiplies the block's own rows of B,
# and one more product adds the block's rectangle of A times the rows of B beyond the block.
# Right: B is packed in row blocks of `MC`, and each column group of the triangle is one product
# over its own depth range.
#
# Group width in register tiles. Measured on an Apple part with SME, one thread, left side, k =
# other, time in microseconds at G = 1 | 2 | 4: 128 14.3 | 13.3 | 13.5, 256 63.1 | 60.5 | 62.2,
# 1024 2423 | 2433 | 2486.
# PDM: Measured — tile groups per diagonal product of the one-pass trmm; 1, 2 and 4 are within 7 percent of each other from n = 128 to 1024 on an Apple part with SME | tune: none (no calibrator yet); by hand: time trmm! at n = 128..1024 for 1, 2, 4
const _SME_TRMM_G = @load_preference("sme_trmm_g", 1)::Int   # req8-ok: measured, table above

function _sme_trmm_left_k!(
        B::Ptr{Float64}, ldb::Int, A::Ptr{Float64}, lda::Int, k::Int, n::Int,
        upper::Bool, tr::Bool, unit::Bool, Ap::Ptr{Float64}, Bp::Ptr{Float64}, MC::Int
    )
    MR = _SME_MR; NR = _SME_NR; L = _SME_L
    np = cld(k, MR)
    njp = cld(n, NR); nrem = n - (njp - 1) * NR
    kpb = cld(k, L) * L
    _sme_packb!(Bp, B, ldb, kpb, k, n, (njp * NR) ÷ L)
    bjp = kpb * NR
    mct = max(1, MC ÷ MR)
    t0 = 0
    while t0 < np
        t1 = min(np, t0 + mct)
        r0 = t0 * MR; r1 = min(k, t1 * MR)
        g0 = t0
        while g0 < t1
            g1 = min(t1, g0 + _SME_TRMM_G)
            i0 = g0 * MR; mce = min(k, g1 * MR) - i0
            c0 = upper ? i0 : r0                       # depth range inside the block
            kce = (upper ? r1 : i0 + mce) - c0
            kpad = cld(kce, L) * L
            if tr
                _sme_packb_tri!(
                    Ap, A + (c0 + i0 * lda) * 8, lda, kpad, kce, mce, (cld(mce, MR) * MR) ÷ L,
                    i0 - c0, !upper, unit
                )
            else
                _sme_pack_A_tri!(Ap, A, lda, i0, c0, mce, kce, kpad, upper, unit)
            end
            _sme_macro!(
                B + i0 * 8, ldb, Ap, Bp + c0 * NR * 8, g1 - g0, njp, kce,
                kpad * MR, MR, bjp, NR, mce - (g1 - g0 - 1) * MR, nrem, !unit
            )
            g0 = g1
        end
        c0 = upper ? r1 : 0                            # the block's rectangle
        kce = upper ? k - r1 : r0
        if kce > 0
            mce = r1 - r0
            kpad = cld(kce, L) * L
            if tr
                _sme_packb!(Ap, A + (c0 + r0 * lda) * 8, lda, kpad, kce, mce, (cld(mce, MR) * MR) ÷ L)
            else
                _sme_pack_A!(Ap, A, lda, r0, c0, mce, kce, kpad, 1.0)
            end
            _sme_macro!(
                B + r0 * 8, ldb, Ap, Bp + c0 * NR * 8, t1 - t0, njp, kce,
                kpad * MR, MR, bjp, NR, mce - (t1 - t0 - 1) * MR, nrem, false
            )
        end
        t0 = t1
    end
    return nothing
end

function _sme_trmm_right_k!(
        B::Ptr{Float64}, ldb::Int, A::Ptr{Float64}, lda::Int, m::Int, k::Int,
        upper::Bool, tr::Bool, unit::Bool, Ap::Ptr{Float64}, Bp::Ptr{Float64}, MC::Int
    )
    MR = _SME_MR; NR = _SME_NR; L = _SME_L
    nj = cld(k, NR)
    kpa = cld(k, L) * L
    ic = 0
    while ic < m
        mce = min(MC, m - ic)
        nip = cld(mce, MR)
        _sme_pack_A!(Ap, B, ldb, ic, 0, mce, k, kpa, 1.0)
        g0 = 0
        while g0 < nj
            g1 = min(nj, g0 + _SME_TRMM_G)
            j0 = g0 * NR; nce = min(k, g1 * NR) - j0
            c0 = upper ? 0 : j0                        # depth range: rows of op(A) that reach the group
            kce = (upper ? j0 + nce : k) - c0
            kpad = cld(kce, L) * L
            if tr
                _sme_pack_A_tri!(Bp, A, lda, j0, c0, nce, kce, kpad, !upper, unit)
            else
                _sme_packb_tri!(
                    Bp, A + (c0 + j0 * lda) * 8, lda, kpad, kce, nce, (cld(nce, NR) * NR) ÷ L,
                    j0 - c0, upper, unit
                )
            end
            _sme_macro!(
                B + (ic + j0 * ldb) * 8, ldb, Ap + c0 * MR * 8, Bp, nip, g1 - g0, kce,
                kpa * MR, MR, kpad * NR, NR, mce - (nip - 1) * MR, nce - (g1 - g0 - 1) * NR, !unit
            )
            g0 = g1
        end
        ic += MC
    end
    return nothing
end

# ── trsm in one pass over the macrokernel ───────────────────────────────────────────────────────
# B := op(A)⁻¹·B (left) or B := B·op(A)⁻¹ (right), A triangular, unscaled. The triangle is taken in
# diagonal blocks of one register tile, in the order of the substitution. A block of B first loses
# the product of its part of op(A) outside the diagonal block with the blocks already solved (one
# subtracting product over the whole depth), then it is multiplied by the inverse of the diagonal
# block. `V` holds those inverses, one `MR x MR` slot per block, in the layout the macrokernel reads
# as a panel (`_sme_trsm_inv!`). `upper` describes op(A).
#
# Right: both products read the solved columns of B in place as their left operand; the second
# one overwrites the tile it reads, which is safe because a tile is read whole before it is stored
# and the product has one column tile. Rows are taken in blocks of `MC`.
# Left: the solved rows are the right operand, so they are kept in a packed panel `Bp` at their own
# depth positions; a block is packed once as the operand of its inverse and once solved.
function _sme_trsm_right_k!(
        B::Ptr{Float64}, ldb::Int, A::Ptr{Float64}, lda::Int, m::Int, k::Int,
        upper::Bool, tr::Bool, V::Ptr{Float64}, Bp::Ptr{Float64}, MC::Int
    )
    MR = _SME_MR; NR = _SME_NR; L = _SME_L
    nj = cld(k, NR)
    ic = 0
    while ic < m
        mce = min(MC, m - ic)
        nip = cld(mce, MR); mrem = mce - (nip - 1) * MR
        Bi = B + ic * 8
        for t in 0:(nj - 1)
            g = upper ? t : nj - 1 - t
            j0 = g * NR; nce = min(NR, k - j0)
            c0 = upper ? 0 : j0 + nce                  # the solved columns
            kce = upper ? j0 : k - c0
            if kce > 0
                if tr
                    _sme_macro!(
                        Bi + j0 * ldb * 8, ldb, Bi + c0 * ldb * 8, A + (j0 + c0 * lda) * 8, nip, 1, kce,
                        MR, ldb, NR, lda, mrem, nce, false, true
                    )
                else
                    kpad = cld(kce, L) * L
                    _sme_packb!(Bp, A + (c0 + j0 * lda) * 8, lda, kpad, kce, nce, NR ÷ L)
                    _sme_macro!(
                        Bi + j0 * ldb * 8, ldb, Bi + c0 * ldb * 8, Bp, nip, 1, kce,
                        MR, ldb, kpad * NR, NR, mrem, nce, false, true
                    )
                end
            end
            _sme_macro!(
                Bi + j0 * ldb * 8, ldb, Bi + j0 * ldb * 8, V + g * MR * NR * 8, nip, 1, nce,
                MR, ldb, NR, NR, mrem, nce, true
            )
        end
        ic += MC
    end
    return nothing
end

function _sme_trsm_left_k!(
        B::Ptr{Float64}, ldb::Int, A::Ptr{Float64}, lda::Int, k::Int, n::Int,
        upper::Bool, tr::Bool, V::Ptr{Float64}, Ap::Ptr{Float64}, Bp::Ptr{Float64}
    )
    MR = _SME_MR; NR = _SME_NR; L = _SME_L
    np = cld(k, MR)
    njp = cld(n, NR); nrem = n - (njp - 1) * NR
    kpb = cld(k, L) * L
    bjp = kpb * NR; ncb = (njp * NR) ÷ L
    for t in 0:(np - 1)
        g = upper ? np - 1 - t : t
        i0 = g * MR; mce = min(MR, k - i0)
        c0 = upper ? i0 + mce : 0                      # the solved rows
        kce = upper ? k - c0 : i0
        if kce > 0
            if tr
                kpad = cld(kce, L) * L
                _sme_packb!(Ap, A + (c0 + i0 * lda) * 8, lda, kpad, kce, mce, MR ÷ L)
                _sme_macro!(
                    B + i0 * 8, ldb, Ap, Bp + c0 * NR * 8, 1, njp, kce,
                    MR, MR, bjp, NR, mce, nrem, false, true
                )
            elseif (lda * 8) % (_L1_WAY_BYTES >> 2) == 0
                # The columns of the strip share four sets of L1 or fewer at this stride. Measured,
                # time read in place over time packed, order = stride: 128 0.98, 256 1.00,
                # 512 1.02, 1024 1.06, 2048 1.08; other strides 1.00.
                kpad = cld(kce, L) * L
                _sme_pack_A!(Ap, A, lda, i0, c0, mce, kce, kpad, 1.0)
                _sme_macro!(
                    B + i0 * 8, ldb, Ap, Bp + c0 * NR * 8, 1, njp, kce,
                    MR, MR, bjp, NR, mce, nrem, false, true
                )
            else
                _sme_macro!(
                    B + i0 * 8, ldb, A + (i0 + c0 * lda) * 8, Bp + c0 * NR * 8, 1, njp, kce,
                    MR, lda, bjp, NR, mce, nrem, false, true
                )
            end
        end
        kpd = cld(mce, L) * L
        _sme_packb_at!(Bp + i0 * NR * 8, B + i0 * 8, ldb, kpd, mce, n, ncb, kpb)
        _sme_macro!(
            B + i0 * 8, ldb, V + g * MR * NR * 8, Bp + i0 * NR * 8, 1, njp, mce,
            MR, MR, bjp, NR, mce, nrem, true
        )
        t < np - 1 && _sme_packb_at!(Bp + i0 * NR * 8, B + i0 * 8, ldb, kpd, mce, n, ncb, kpb)
    end
    return nothing
end

# The inverses of the diagonal blocks of a triangular matrix of order `k`, one register tile each
# (the last one smaller), in streaming mode. Block `g` goes to `d + g * MR * NR` with leading
# dimension `MR`: column-major, or transposed when `istrn`; zero in the other triangle and in the
# rows past the block. `isup`: the stored triangle is the upper one. Column `c` of a slot is the
# substitution of `X·A = I` (`A·X = I` when transposed) on whole columns of the slot, in the order
# in which the columns it needs are complete, and it takes the column stored last as its last
# term. The diagonal of a unit triangle is not used.
# The core does not write the slots: the products read them next, and a streaming region reads
# memory the core has just written slowly.
function _sme_trinv_ir(T)
    L = T.L
    V = T.vec; Pd = T.pred
    args = "ptr %d, ptr %a, i64 %lda, i64 %k, i64 %isup, i64 %isunit, i64 %istrn"
    return _sme_decls(T) * """
        declare $V @llvm.fma.$(T.nx)($V, $V, $V)

        define void @entry($args) {
          call void @trinv($args)
          ret void
        }

        define internal void @trinv($args) #0 {
        entry:
          call void @llvm.aarch64.sme.za.enable()
          %up = icmp ne i64 %isup, 0
          %unit = icmp ne i64 %isunit, 0
          %trn = icmp ne i64 %istrn, 0
          %asc = xor i1 %up, %trn
          %nblk0 = add nsw i64 %k, $(T.MR - 1)
          %nblk = sdiv i64 %nblk0, $(T.MR)
          %dstep = add nsw i64 %lda, 1
          %go = icmp sgt i64 %k, 0
          br i1 %go, label %gloop, label %done

        gloop:
          %g = phi i64 [ 0, %entry ], [ %gn, %gend ]
          %g16 = mul nsw i64 %g, $(T.MR)
          %rem = sub nsw i64 %k, %g16
          %small = icmp slt i64 %rem, $(T.MR)
          %nb = select i1 %small, i64 %rem, i64 $(T.MR)
          %aoff = mul nsw i64 %g16, %dstep
          %ag = getelementptr inbounds $(T.ty), ptr %a, i64 %aoff
          %doff = mul nsw i64 %g, $(T.MR * T.NR)
          %dg = getelementptr inbounds $(T.ty), ptr %d, i64 %doff
          %nbm1 = add nsw i64 %nb, -1
          br label %tloop

        tloop:
          %t = phi i64 [ 0, %gloop ], [ %tn, %fin ]
          %cdesc = sub nsw i64 %nbm1, %t
          %c = select i1 %asc, i64 %t, i64 %cdesc
          %cl = mul nsw i64 %c, %lda
          %has = icmp sgt i64 %t, 0
          br i1 %has, label %ploop, label %fin

        ploop:
          %q = phi i64 [ 0, %tloop ], [ %qn, %ploop ]
          %acc0 = phi $V [ zeroinitializer, %tloop ], [ %n0, %ploop ]
          %acc1 = phi $V [ zeroinitializer, %tloop ], [ %n1, %ploop ]
          %pd = sub nsw i64 %nbm1, %q
          %p = select i1 %asc, i64 %q, i64 %pd
          %pl = mul nsw i64 %p, %lda
          %i1 = add nsw i64 %c, %pl
          %i2 = add nsw i64 %p, %cl
          %ix = select i1 %trn, i64 %i1, i64 %i2
          %ap = getelementptr inbounds $(T.ty), ptr %ag, i64 %ix
          %av = load $(T.ty), ptr %ap, align $(T.bytes)
          %ins = insertelement $V poison, $(T.ty) %av, i64 0
          %spl = shufflevector $V %ins, $V poison, <vscale x $(T.v) x i32> zeroinitializer
          %yo = mul nsw i64 %p, $(T.MR)
          %y0 = getelementptr inbounds $(T.ty), ptr %dg, i64 %yo
          %y1 = getelementptr inbounds $(T.ty), ptr %y0, i64 $L
          %v0 = load $V, ptr %y0, align $(T.bytes)
          %v1 = load $V, ptr %y1, align $(T.bytes)
          %w0 = fneg $V %v0
          %w1 = fneg $V %v1
          %n0 = call $V @llvm.fma.$(T.nx)($V %w0, $V %spl, $V %acc0)
          %n1 = call $V @llvm.fma.$(T.nx)($V %w1, $V %spl, $V %acc1)
          %qn = add nuw nsw i64 %q, 1
          %qd = icmp eq i64 %qn, %t
          br i1 %qd, label %fin, label %ploop

        fin:
          %f0 = phi $V [ zeroinitializer, %tloop ], [ %n0, %ploop ]
          %f1 = phi $V [ zeroinitializer, %tloop ], [ %n1, %ploop ]
          %dix = mul nsw i64 %c, %dstep
          %dp = getelementptr inbounds $(T.ty), ptr %ag, i64 %dix
          %dv = load $(T.ty), ptr %dp, align $(T.bytes)
          %di = insertelement $V poison, $(T.ty) %dv, i64 0
          %ds = shufflevector $V %di, $V poison, <vscale x $(T.v) x i32> zeroinitializer
          %rd = fdiv $V splat ($(T.ty) 1.0), %ds
          %rs = select i1 %unit, $V splat ($(T.ty) 1.0), $V %rd
          %s0 = fmul $V %f0, %rs
          %s1 = fmul $V %f1, %rs
          %c1 = add nsw i64 %c, 1
          %ma = call $Pd @$(T.wl)(i64 0, i64 %c1)
          %mb = call $Pd @$(T.wl)(i64 0, i64 %c)
          %m0 = xor $Pd %ma, %mb
          %c8 = sub nsw i64 %c, $L
          %c9 = add nsw i64 %c8, 1
          %mc = call $Pd @$(T.wl)(i64 0, i64 %c9)
          %md = call $Pd @$(T.wl)(i64 0, i64 %c8)
          %m1 = xor $Pd %mc, %md
          %o0 = select $Pd %m0, $V %rs, $V %s0
          %o1 = select $Pd %m1, $V %rs, $V %s1
          %xo = mul nsw i64 %c, $(T.MR)
          %x0 = getelementptr inbounds $(T.ty), ptr %dg, i64 %xo
          %x1 = getelementptr inbounds $(T.ty), ptr %x0, i64 $L
          store $V %o0, ptr %x0, align $(T.bytes)
          store $V %o1, ptr %x1, align $(T.bytes)
          %tn = add nuw nsw i64 %t, 1
          %td = icmp eq i64 %tn, %nb
          br i1 %td, label %gend, label %tloop

        gend:
          %gn = add nuw nsw i64 %g, 1
          %gd = icmp eq i64 %gn, %nblk
          br i1 %gd, label %done, label %gloop

        done:
          call void @llvm.aarch64.sme.za.disable()
          ret void
        }
        """ * _sme_attrs(T)
end

const _SME_TRINV = _sme_trinv_ir(_SME_T64)

@inline function _sme_trsm_inv!(
        D::Ptr{Float64}, A::Ptr{Float64}, lda::Int, k::Int, up::Bool, unit::Bool, trn::Bool
    )
    Base.llvmcall(
        (_SME_TRINV, "entry"), Cvoid,
        Tuple{Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64, Int64, Int64},
        D, A, Int64(lda), Int64(k), Int64(up), Int64(unit), Int64(trn)
    )
    return nothing
end

# One block of `_sme_trsm_inv!` on the core: the `nb x nb` block at `A` to the slot `D`.
function _sme_trsm_inv_core!(D::Ptr{Float64}, A::Ptr{Float64}, lda::Int, nb::Int, up::Bool, unit::Bool, trn::Bool)
    V = Vec{_SME_MR, Float64}
    asc = up != trn
    for t in 0:(nb - 1)
        c = asc ? t : nb - 1 - t
        acc = zero(V)
        for p in (asc ? 0 : c + 1):(asc ? c - 1 : nb - 1)
            a = unsafe_load(A + (trn ? c + p * lda : p + c * lda) * 8)
            acc = muladd(vload(V, D + p * _SME_MR * 8), V(-a), acc)
        end
        r = unit ? 1.0 : 1.0 / unsafe_load(A + c * (lda + 1) * 8)
        vstore(acc * r, D + c * _SME_MR * 8)
        unsafe_store!(D + c * (_SME_MR + 1) * 8, r)
    end
    return nothing
end

const _SME_TRMM_TRAMPOLINE = Ref{Any}(nothing)
const _SME_TRMM_ENTRY = Ref{Ptr{Cvoid}}(C_NULL)

# `flags`: bit 0 left, bit 1 op(A) upper, bit 2 transposed, bit 3 unit diagonal, bit 4 solve
# instead of multiply, bit 5 the caller has inverted the diagonal blocks. A solve keeps those
# inverses at `Ap` and uses the memory behind them as the panel of A.
function _sme_trmm_cabi(
        B::Ptr{Float64}, ldb::Int, A::Ptr{Float64}, lda::Int, m::Int, n::Int, flags::Int,
        Ap::Ptr{Float64}, Bp::Ptr{Float64}, MC::Int
    )
    if isodd(flags >> 4)
        k = isodd(flags) ? m : n
        nv = cld(k, _SME_MR) * _SME_MR * _SME_NR
        pk = Ap + nv * 8
        V = Ap
        left = isodd(flags); tr = isodd(flags >> 2)
        isodd(flags >> 5) || _sme_trsm_inv!(V, A, lda, k, isodd(flags >> 1) != tr, isodd(flags >> 3), left == tr)
        if isodd(flags)
            _sme_trsm_left_k!(B, ldb, A, lda, m, n, isodd(flags >> 1), isodd(flags >> 2), V, pk, Bp)
        else
            _sme_trsm_right_k!(B, ldb, A, lda, m, n, isodd(flags >> 1), isodd(flags >> 2), V, Bp, MC)
        end
    elseif isodd(flags)
        _sme_trmm_left_k!(B, ldb, A, lda, m, n, isodd(flags >> 1), isodd(flags >> 2), isodd(flags >> 3), Ap, Bp, MC)
    else
        _sme_trmm_right_k!(B, ldb, A, lda, m, n, isodd(flags >> 1), isodd(flags >> 2), isodd(flags >> 3), Ap, Bp, MC)
    end
    return nothing
end

# Whether a real trmm runs as one pass: from the shapes where the entry to the coprocessor and its
# three streaming regions (about 0.15 microseconds together) cost less than the base kernels take.
# `k` is the order of the triangle and `other` the undivided extent of B across it, so a band of a
# threaded call decides as the whole call does.
# Measured on an Apple part with SME, one thread, upper triangle, time of the other route over
# time of this one, left | right, for k x other:
#   8x8 0.50 | 0.51, 10x10 0.54 | 0.66, 12x12 1.11 | 1.32, 14x14 1.84 | 2.22, 16x16 1.50 | 1.57,
#   32x32 3.50 | 3.54, 50x50 4.86 | 4.48, 64x64 4.10 | 4.53, 100x100 5.41 | 5.24,
#   256x256 2.81 | 2.62, 1024x1024 1.77 | 1.58, 64x1000 3.61 | 5.60, 1000x64 1.85 | 1.99;
#   few columns or rows of B: 12x8 0.49 | 1.08, 16x8 0.92 | 0.92, 24x8 1.23 | 1.05,
#   32x8 1.68 | 1.51, 48x8 2.30 | 1.92, 12x30 1.58 | 2.61, 16x100 2.92 | 3.19, 16x7 2.65 | 0.81,
#   32x2 2.45 | 0.23, 64x1 2.33 | 0.44, 100x7 11.4 | 2.33, 127x1 2.14 | 1.10, 200x4 8.10 | 1.71,
#   500x2 3.97 | 1.49, 1000x8 4.55 | 2.41; thin triangles: 8x32 0.79 | 0.95, 8x64 1.12 | 1.42,
#   4x200 0.60 | 0.85, 2x500 0.35 | 0.39.
# Inside the factorizations and inversions the small calls lose what they win alone: with a cut of
# three quarters of a tile in both extents, trtri, potri and getri at n = 32 and 50 take 14 to 39
# percent longer, and 12 to 52 percent less from n = 100, whose blocks are 50 and wider. The cut
# is therefore two register tiles in both extents.
@inline _sme_trmm_owns(k::Int, other::Int, A, B) =
    _SME_F64 && _all_eltype(Float64, B, A, A) && _strided1(A) && _strided1(B) &&
    k >= 2 * _SME_MR && other >= 2 * _SME_MR &&   # req8-ok: measured crossover, table above
    _SME_TRMM_ENTRY[] !== C_NULL

@noinline function _sme_trmm!(left::Bool, up::Bool, tr::Bool, unit::Bool, A, B)
    Threads.atomic_add!(_SME_CALLS, 1)
    m = size(B, 1); n = size(B, 2); k = left ? m : n
    L = _SME_L; MR = _SME_MR; NR = _SME_NR
    kp = cld(k, L) * L
    # Rows per block: the packed block of A (left) or of B (right) stays in L2, as in `_sme_blocks`.
    MC = max(MR, (((_L2_BYTES * 3) ÷ 10) ÷ (kp * sizeof(Float64)) ÷ MR) * MR)
    mp = cld(min(MC, m), MR) * MR
    # Left: columns of B per call, a whole number of tiles whose packed panel fits the budget.
    nc = left ? min(n, max(NR, (_SME_PANEL_BUDGET ÷ (kp * sizeof(Float64)) ÷ NR) * NR)) : n
    Ap, Bp = _gemm_scratch(Float64, mp * kp, (left ? cld(nc, NR) : _SME_TRMM_G) * NR * kp)
    ldb = stride(B, 2)
    GC.@preserve B A Ap Bp begin
        jc = 0
        while jc < n
            nce = min(nc, n - jc)
            ccall(
                _SME_TRMM_ENTRY[], Cvoid,
                (
                    Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Int,
                    Ptr{Float64}, Ptr{Float64}, Int,
                ),
                pointer(B) + jc * ldb * sizeof(Float64), ldb, pointer(A), stride(A, 2), m, nce,
                (left ? 1 : 0) | ((up != tr) ? 2 : 0) | (tr ? 4 : 0) | (unit ? 8 : 0),
                pointer(Ap), pointer(Bp), MC
            )
            jc += nc
        end
    end
    return B
end

# Whether a real trsm runs as one pass (`_sme_trsm_left_k!`, `_sme_trsm_right_k!`). `k` is the
# order of the triangle and `other` the undivided extent of B across it, so a band of a threaded
# call decides as the whole call does.
# Measured in a fresh process on an idle Apple part with SME, one thread, time of the other route
# over time of this one, left upper | right lower transposed, for k x other:
#   16x16 0.67 | 0.32, 24x24 1.03 | 0.67, 32x32 1.52 | 1.13, 40x40 1.85 | 0.99, 48x48 2.32 | 1.38,
#   64x64 2.20 | 2.15, 32x64 2.38 | 1.73, 64x32 2.53 | 1.66, 32x512 1.67 | 2.20,
#   128x32 2.79 | 1.79, 16x64 2.11 | 0.95, 64x16 1.13 | 0.79, 24x100 2.60 | 1.27,
#   100x24 2.03 | 1.90; gate cells, order 100, 128, 256, 512: 2.75 | 2.44, 1.98 | 2.71,
#   1.63 | 1.96, 1.39 | 1.70.
# The floor is two register tiles in both extents, as for the one-pass trmm. Above the ceiling
# the recursion halves the triangle down to it: order 1024 as one pass takes 3475 | 2997
# microseconds, as two halves 3135 | 2718.
# The right side reads B in place at B's own column stride, and declines a stride that puts every
# column in one set of L1 (order 2048: 0.31 of the other route).
# PDM: Measured — floor and ceiling of the one-pass trsm on an Apple part with SME | tune: none (no calibrator yet); by hand: time trsm! against the entry unpublished at the shapes of the table
const _SME_TRSM_MIN = 2 * _SME_MR    # req8-ok: measured crossover, table above
# Largest order whose diagonal blocks are inverted in streaming mode. The first streaming read of
# inverses the core has just written costs a call about 0.6 microseconds on an otherwise idle
# machine; a block inverted in streaming mode costs about 0.15 microseconds more than on the core.
# The same cost falls on the streaming inversion of a triangle the core has just written, so a
# caller that has just written it asks for the core (`core` of `_sme_trsm!`).
# Measured in a fresh process on an idle Apple part with SME, microseconds per call, inverted by
# the core | in streaming mode, left upper and right lower transposed, k x other:
#   16x16 1.10 1.08 | 0.46 0.48, 32x32 1.35 1.21 | 0.99 0.87, 48x48 1.91 1.59 | 1.77 1.44,
#   64x64 3.28 2.49 | 3.18 2.44, 128x32 4.53 3.69 | 5.11 4.10, 256x16 7.16 6.12 | 9.78 8.23.
const _SME_TRSM_INV_CORE = 4 * _SME_MR   # req8-ok: measured crossover, table above
const _SME_TRSM_MAX = 32 * _SME_MR   # req8-ok: measured, table above
@inline _sme_trsm_owns(left::Bool, k::Int, other::Int, A, B) =
    k >= _SME_TRSM_MIN && other >= _SME_TRSM_MIN && k <= _SME_TRSM_MAX &&
    _SME_F64 && _all_eltype(Float64, B, A, A) && _strided1(A) && _strided1(B) &&
    (left || (stride(B, 2) * sizeof(Float64)) % _L1_WAY_BYTES != 0) &&
    _SME_TRMM_ENTRY[] !== C_NULL

# `trsm!` with alpha = 1 for a triangle the core has just written, as a factorization does for the
# panel it has just factored: where the one-pass route owns the solve, the diagonal blocks are
# inverted on the core (see `_SME_TRSM_INV_CORE`); every other solve is the public `trsm!`.
@inline function _trsm_fresh!(B, A; side::Char, uplo::Char, transA::Char, diag::Char)
    left = side == 'L'
    if _sme_trsm_owns(left, size(A, 1), left ? size(B, 2) : size(B, 1), A, B)
        _sme_trsm!(left, uplo == 'U', transA != 'N', diag == 'U', A, B, true)
        return B
    end
    return trsm!(B, A; side, uplo, transA, diag)
end

@noinline function _sme_trsm!(
        left::Bool, up::Bool, tr::Bool, unit::Bool, A, B, core::Bool = size(A, 1) > _SME_TRSM_INV_CORE
    )
    Threads.atomic_add!(_SME_CALLS, 1)
    m = size(B, 1); n = size(B, 2); k = left ? m : n
    L = _SME_L; MR = _SME_MR; NR = _SME_NR
    kp = cld(k, L) * L; nv = cld(k, MR) * MR * NR
    MC = max(MR, (((_L2_BYTES * 3) ÷ 10) ÷ (kp * sizeof(Float64)) ÷ MR) * MR)
    # Left: columns of B per call, a whole number of tiles whose packed panel fits the budget.
    nc = left ? min(n, max(NR, (_SME_PANEL_BUDGET ÷ (kp * sizeof(Float64)) ÷ NR) * NR)) : n
    Ap, Bp = _gemm_scratch(Float64, nv + MR * kp, left ? cld(nc, NR) * NR * kp : NR * kp)
    ldb = stride(B, 2); lda = stride(A, 2)
    GC.@preserve B A Ap Bp begin
        pa = pointer(A); V = pointer(Ap)
        # Few blocks are inverted in streaming mode, many by the core: see `_SME_TRSM_INV_CORE`.
        if core
            for g in 0:(cld(k, MR) - 1)
                _sme_trsm_inv_core!(V + g * MR * NR * 8, pa + g * MR * (lda + 1) * 8, lda, min(MR, k - g * MR), up, unit, left == tr)
            end
        end
        jc = 0
        while jc < n
            nce = min(nc, n - jc)
            ccall(
                _SME_TRMM_ENTRY[], Cvoid,
                (
                    Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Int,
                    Ptr{Float64}, Ptr{Float64}, Int,
                ),
                pointer(B) + jc * ldb * sizeof(Float64), ldb, pa, lda, m, nce,
                (left ? 1 : 0) | ((up != tr) ? 2 : 0) | (tr ? 4 : 0) | (unit ? 8 : 0) | 16 | (core ? 32 : 0),
                pointer(Ap), pointer(Bp), MC
            )
            jc += nc
        end
    end
    return B
end

# The Float32 twin of `_gemm_sme!`. Same shape, same scratch source, same reason for the `ccall`
# through a published pointer rather than a direct call: the barrier is what keeps the streaming
# kernel out of the package image on a build whose target does not name `+sme`.
@noinline function _gemm_sme_f32!(
        C, A, B, alpha::Float32, beta::Float32, m::Int, n::Int, k::Int,
        tA::Bool, tB::Bool
    )
    Threads.atomic_add!(_SME_CALLS, 1)
    asz, bsz, MC, NC, KC = _sme_scratch_sizes(Float32, m, n, k)
    Ap, Bp = _gemm_scratch(Float32, asz, bsz)
    ldc = stride(C, 2); lda = stride(A, 2); ldb = stride(B, 2)
    GC.@preserve C A B Ap Bp begin
        ccall(
            _SME_ENTRY32[], Cvoid,
            (
                Ptr{Float32}, Int, Ptr{Float32}, Int, Ptr{Float32}, Int,
                Int, Int, Int, Float32, Float32, Int, Int,
                Ptr{Float32}, Ptr{Float32}, Int, Int, Int,
            ),
            pointer(C), ldc, pointer(A), lda, pointer(B), ldb,
            m, n, k, alpha, beta, tA ? 1 : 0, tB ? 1 : 0,
            pointer(Ap), pointer(Bp), MC, NC, KC
        )
    end
    return C
end

# The self-test's failure text, built at PRECOMPILE from consts rather than interpolated where it is
# thrown. Every value in it is a compile-time constant, so there is nothing to defer; and `__init__`
# is in the trim graph, where an interpolated `error("...$x...")` lowers to `print_to_string` over a
# `Vararg{Any}` tuple and `--trim=safe` rejects it as an unresolved call. It lives at the END of the
# file because a `const` is evaluated where it is written, and the gemv geometry below `_sme_init!`
# would not exist yet at that point; `_sme_init!` only reads it when `__init__` runs, by which time
# the module is fully loaded.
const _SME_SELFTEST_MSG = """
SME self-test failed against a scalar reference. Call `PureBLAS._sme_selftest()` for the
measured relative error. The kernels built and ran, so this is a geometry assumption that
does not hold on this machine -- lanes=$(_SME_LANES), L=$(_SME_L), MR=$(_SME_MR), NR=$(_SME_NR), gemv blocks up
to $(_SME_GEMV_BLK * _SME_GEMV_NGMAX) rows. Please report it.
Set `sme_f64 = false` in LocalPreferences.toml to keep the SIMD path meanwhile."""

# The Float32 route's failure text, built at PRECOMPILE from consts for the same reasons as the
# Float64 one above: `__init__` is in the trim graph, where an interpolated `error` lowers to
# `print_to_string` over a `Vararg{Any}` tuple and `--trim=safe` rejects it.
const _SME_SELFTEST32_MSG = """
SME Float32 self-test failed against an exact reference. Call
`PureBLAS._sme_selftest32()` for the measured relative error. The kernels built and ran, so
this is a geometry assumption that does not hold on this machine -- lanes=$(_SME_LANES_F32),
L=$(_SME_L32), MR=$(_SME_MR32), NR=$(_SME_NR32). Please report it.
Set `sme_f32 = false` in LocalPreferences.toml to keep the SIMD path meanwhile."""

# ⛔ THE BARRIER COSTS ~50 ns PER CALL AND CANNOT BE SKIPPED BY TESTING THE `-C` TARGET.
#
# Measured on `gemv`, the same kernel reached both ways: 607 against 794 GB/s at n=128, 845 against
# 918 at n=256, 1007 against 1032 at n=512 — a flat ~50 ns, which is 30% of the call at n=128 and is
# what holds gemv's small-n cells under the gate. It is not the call itself (an empty Julia cfunction
# is 3.3 ns, and an empty streaming body through one costs 7.6 ns more than reached directly), so it
# is the boundary into a kernel that holds ZA.
#
# The obvious escape does not work. `Base.JLOptions().cpu_target == C_NULL` looks like it means "this
# host", which would let an ordinary session call the kernel directly and leave the barrier to
# juliac's stripped pass. It does not: an ordinary `Pkg.precompile()` ALSO compiles for a generic
# image CPU, and routing `_sme_gemv!` straight at `_sme_gemv_cabi` under that test aborts the package
# build with `Cannot select: intrinsic llvm.aarch64.sve.ptrue.c64`. Tried 2026-09-30.

# ══ TRAMPOLINE CONSTRUCTION — TWO FORMS, CHOSEN BY THE COMPILING PROCESS'S OWN TARGET ═══════════
#
# The barrier below exists because AOT codegen OVERRIDES a function's own `target-features` with the
# process `-C` target, while the JIT leaves them alone. So the kernel's `+sme` survives in a normal
# session and is stripped in an ahead-of-time one, where `rdsvl` then has no pattern and the build
# aborts. `inferencebarrier` hides the callee so the kernel is never reached at all.
#
# That barrier is also why `--trim=safe` rejects the build: `Compiler/src/verifytrim.jl` resolves a
# `:cfunction` purely from the INFERRED TYPE of its target, and the barrier is what erases it. The
# two requirements are the same property seen twice, and no annotation squares them.
#
# What squares them is noticing the barrier is only needed when the target LACKS `+sme`. juliac runs
# two processes: `Pkg.precompile()` with the features stripped, then `--output-o` with the full
# target and `--output-incremental=no`, which makes it evaluate this source fresh rather than load
# the first one's image. So each process can take the form it needs.
#
# Measured on an M6: with `-C apple-m1,+sme,+sme2,+sme-f64f64` the constant form compiles the kernel
# INTO the image and the built dylib carries the `_jlcapi_` adapters, 20 `fmopa` and 36
# `smstart`/`smstop` pairs; with the default target the same source aborts on
# `Cannot select: intrinsic llvm.aarch64.sve.ptrue.c64`.
#
# These live after `_sme_gemv_cabi` because the CONSTANT form resolves its callee when the enclosing
# method is DEFINED, not when it runs — placed earlier they are an `UndefVarError` at load.
const _SME_STATIC = _SME_F64 && let p = Base.JLOptions().cpu_target   # C_NULL / "native" when no -C
    p != C_NULL && occursin("+sme", unsafe_string(p))
end

# THE GUARD IS THE DISJUNCTION, not `_SME_F64` alone: the Float32 gate is the wider one, so a part
# with SME2 and no `FEAT_SME_F64F64` has a usable Float32 route and must still get its trampoline.
# The property this branch exists to protect is unchanged, because off SME -- x86 included -- BOTH
# constants are false and nothing below is defined.
@static if !_SME_F64 && !_SME_F32
    # OFF SME HARDWARE THESE MUST NOT EXIST IN ANY FORM. `_sme_init!` returns at its first line
    # there, so they are unreachable — but a top-level definition is still INFERRED, and inferring
    # `inferencebarrier(_sme_entry_cabi)` + `@cfunction` drags the cabi entry and `_gemm_core!`
    # behind it. That is not hypothetical: hoisting these out of `_sme_init!`'s dead body, where
    # they had been compiled away, is what made two StrictMode dogfood items report
    # `OptimizationFailureReport in PureBLAS._gemm_core!` on x86.
    _sme_entry_cf() = throw(AssertionError("SME trampoline requested without SME"))
    _sme_entry32_cf() = throw(AssertionError("SME trampoline requested without SME"))
    _sme_gemv_cf() = throw(AssertionError("SME trampoline requested without SME"))
    _sme_gemvt_cf() = throw(AssertionError("SME trampoline requested without SME"))
    _sme_ger_cf() = throw(AssertionError("SME trampoline requested without SME"))
    _sme_syrk_cf() = throw(AssertionError("SME trampoline requested without SME"))
    _sme_trmm_cf() = throw(AssertionError("SME trampoline requested without SME"))
elseif _SME_STATIC
    # THE FLOAT32 TRAMPOLINE RIDES THE SAME TEST, which is about the TARGET and not the feature:
    # `+sme` in `-C` is what decides whether the barrier is needed, and it is named for both
    # precisions at once or for neither. A part with the Float32 capability and not the Float64 one
    # falls to the branch below and keeps the barrier — correct, just not barrier-free — where
    # splitting this block per precision would compile the Float64 constant form there and drag the
    # Float64 kernel in by inference, which is the hazard the first branch exists to prevent.
    _sme_entry_cf() = @cfunction(
        _sme_entry_cabi, Cvoid,
        (
            Ptr{Float64}, Int, Ptr{Float64}, Int, Ptr{Float64}, Int,
            Int, Int, Int, Float64, Float64, Int, Int,
            Ptr{Float64}, Ptr{Float64}, Int, Int, Int,
        )
    )
    _sme_entry32_cf() = @cfunction(
        _sme_entry32_cabi, Cvoid,
        (
            Ptr{Float32}, Int, Ptr{Float32}, Int, Ptr{Float32}, Int,
            Int, Int, Int, Float32, Float32, Int, Int,
            Ptr{Float32}, Ptr{Float32}, Int, Int, Int,
        )
    )
    _sme_gemv_cf() = @cfunction(
        _sme_gemv_cabi, Cvoid,
        (Ptr{Float64}, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Float64, Int)
    )
    _sme_gemvt_cf() = @cfunction(
        _sme_gemvt_cabi, Cvoid,
        (Ptr{Float64}, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Float64)
    )
    _sme_ger_cf() = @cfunction(
        _sme_ger_cabi, Cvoid,
        (Ptr{Float64}, Int, Ptr{Float64}, Ptr{Float64}, Int, Int, Float64)
    )
    _sme_syrk_cf() = @cfunction(
        _sme_syrk_cabi, Cvoid,
        (
            Ptr{Float64}, Int, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Float64, Int,
            Ptr{Float64}, Ptr{Float64}, Int, Int,
        )
    )
    _sme_trmm_cf() = @cfunction(
        _sme_trmm_cabi, Cvoid,
        (
            Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Int,
            Ptr{Float64}, Ptr{Float64}, Int,
        )
    )
else
    # `getfield(@__MODULE__, :name)` is NOT opaque — module and symbol are both constants, so
    # inference folds it back to the concrete function and walks into the kernel anyway.
    # `inferencebarrier` forces the value to `Any`, which is what actually stops it.
    function _sme_entry_cf()
        f = Base.inferencebarrier(_sme_entry_cabi)
        return @cfunction(
            $f, Cvoid,
            (
                Ptr{Float64}, Int, Ptr{Float64}, Int, Ptr{Float64}, Int,
                Int, Int, Int, Float64, Float64, Int, Int,
                Ptr{Float64}, Ptr{Float64}, Int, Int, Int,
            )
        )
    end
    function _sme_entry32_cf()
        f32 = Base.inferencebarrier(_sme_entry32_cabi)
        return @cfunction(
            $f32, Cvoid,
            (
                Ptr{Float32}, Int, Ptr{Float32}, Int, Ptr{Float32}, Int,
                Int, Int, Int, Float32, Float32, Int, Int,
                Ptr{Float32}, Ptr{Float32}, Int, Int, Int,
            )
        )
    end
    function _sme_gemv_cf()
        g = Base.inferencebarrier(_sme_gemv_cabi)
        return @cfunction(
            $g, Cvoid,
            (Ptr{Float64}, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Float64, Int)
        )
    end
    function _sme_gemvt_cf()
        h = Base.inferencebarrier(_sme_gemvt_cabi)
        return @cfunction(
            $h, Cvoid,
            (Ptr{Float64}, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Float64)
        )
    end
    function _sme_ger_cf()
        gr = Base.inferencebarrier(_sme_ger_cabi)
        return @cfunction(
            $gr, Cvoid,
            (Ptr{Float64}, Int, Ptr{Float64}, Ptr{Float64}, Int, Int, Float64)
        )
    end
    function _sme_syrk_cf()
        sk = Base.inferencebarrier(_sme_syrk_cabi)
        return @cfunction(
            $sk, Cvoid,
            (
                Ptr{Float64}, Int, Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Float64, Int,
                Ptr{Float64}, Ptr{Float64}, Int, Int,
            )
        )
    end
    function _sme_trmm_cf()
        tm = Base.inferencebarrier(_sme_trmm_cabi)
        return @cfunction(
            $tm, Cvoid,
            (
                Ptr{Float64}, Int, Ptr{Float64}, Int, Int, Int, Int,
                Ptr{Float64}, Ptr{Float64}, Int,
            )
        )
    end
end
