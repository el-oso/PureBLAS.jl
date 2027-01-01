# BLAS Level-3 GEMM: C := alpha·op(A)·op(B) + beta·C  (column-major, op ∈ {N,T,C}).
#
# Architecture = the GotoBLAS/BLIS 5-loop with packing (see ROADMAP M2): pack A and B into
# microkernel-friendly panels (zero-padded to mr/nr so edges need no special microkernel), then a
# register-blocked SIMD.jl microkernel accumulates an mr×nr C tile. alpha is folded into the A pack;
# beta is applied once up front. Real (Float32/Float64) take the blocked path; complex / Dual / any
# other T<:Number, and non-contiguous C, take the generic triple-loop (correct + AD-traceable).
#
# Block sizes are DERIVED from detected cache+ISA (`_at_gemm_*(_HW)`, cpuinfo.jl) per req#8 — _MR/_NR/_NC/_KC
# each = a residency/latency formula over _L1/_L2/_L3/_vwidth, Preferences-overridable for pinning/calibration.

# Register-blocked microkernel tile: _MR vector-rows × _NR columns = _MR*_NR vector accumulators.
# The k-loop holds _MR*_NR accumulators + _MR A-vectors + 1 B-broadcast live at once, so the tile
# must satisfy  _MR*_NR + _MR + 1 ≲ (vector registers).  Register count differs by ISA, so the tile
# is WIDTH-ADAPTIVE (keyed on the Float64 lane count as an ISA proxy), Preferences-overridable per
# host (the fleet calibration knob — see ROADMAP M7/Zen3 tuning):
#   W64=8  AVX-512, 32 zmm : 2×8 = 16 accs  (Zen4/Zen5 — the tuned sweet spot, UNCHANGED)
#   W64=4  AVX2,     16 ymm: 3×4 = 12 accs  (Zen3/Zen3 — 2×8 spilled; 3×4 gates, Zen3-swept 2026-07-02)
#   W64=2  NEON,     32 regs: 2×8            (placeholder; tune on M5 later)
# ponytail: per-width defaults below; override via Preferences "gemm_mr"/"gemm_nr" to sweep.
const _W64 = _vwidth(Float64)
# req#8: derived from detected hardware (cpuinfo.jl `_at_gemm_*`). Reproduce the fleet's tuned literals —
# MR/NR: Zen3 3/4, Zen4/Zen5 2/8 (behavior-preserving, was `_W64==4 ? …`). KC/MC/NC: Zen4 256/144/2040
# (bit-identical), Zen3 512/72/2044, Zen5 384/96/1360 — the KC=512 raises Zen3's B-micropanel from ¼ to
# ½ L1 (the "AVX-512-tile-on-AVX2" residency miss). Real-path (Float64/_NR); complex gemm uses `_CKC`.
# PDM: Derived — formula over detected consts: `_at_gemm_mr(_HW)`
const _MR = @load_preference("gemm_mr", _at_gemm_mr(_HW))::Int
# PDM: Derived — formula over detected consts: `_at_gemm_nr(_HW)`
const _NR = @load_preference("gemm_nr", _at_gemm_nr(_HW))::Int
# mc is derived per-CALLER from the LOCAL kc + element type via `_at_mc_kc` (joint residency
# mc·kc·sizeof ≤ 30%·L2), not a single const — a standalone `_MC` bakes the canonical kc and
# under-blocks small-kc callers (potrf's trailing gemm) / mis-sizes complex (16 B/elt). req#8.
# PDM: Derived — formula over detected consts: `_at_gemm_nc(_HW)`
const _NC = @load_preference("gemm_nc", _at_gemm_nc(_HW))::Int   # B col block ≤ ¼·L3, po2-dodged
# PDM: Derived — formula over detected consts: `_at_gemm_kc(_HW)`
const _KC = @load_preference("gemm_kc", _at_gemm_kc(_HW))::Int   # B micropanel kc·_NR·8 ≤ ½·L1 (BLIS)

# The `jc` blocks are BALANCED across `n`, not greedily filled to the cap. `_NC` is po2-dodged, so
# filling greedily leaves a remainder block of whatever happens to be left: 8 columns at n = 2048,
# 16 at n = 4096. A narrow `jc` block costs a full pass — it re-packs the whole of A and runs the
# entire k-loop — for a fraction of a percent of the output, and its A-panel reuse is `nce/nr` = 1
# instead of `nc/nr`.
#
# Measured on Zen4 (3468 MHz, 16 flops/cycle peak), classical real gemm as a fraction of peak: 93.0%
# at n = 2032 and 92.7% at n = 2040, both a single block, against 90.2% at n = 2048 and 89.7% at
# n = 4096, recovering to 91.9% once the remainder reaches 32 columns. The single-block figure equals
# OpenBLAS's rate at the same size, so the remainder is the whole of the gap — and it falls on exactly
# the power-of-two sizes, which is where `_NC`'s po2 dodge puts it.
#
# `nb` is the block count the cap implies, and `cld(cld(n, nb), nr) * nr` is the narrowest equal width
# in whole `nr` groups that still covers `n` in `nb` blocks. `min` with the cap preserves the L3
# residency bound `_NC` encodes, and `nb` itself never changes, so no additional A-pack pass appears.
#
# Bit-identity across thread counts is unaffected (req #11): `jc` splits COLUMNS, so every element of
# C lies in exactly one block and accumulates its whole k chain in the order `kc = min(_KC, k)` fixes
# — a function of the problem, never of the blocking or the worker count.
@inline function _gemm_nc(n::Int, nr::Int)
    n > 0 || return nr   # no columns: any positive width ends the caller's `jc` loop; `cap` would be 0
    cap = min(max(nr, (_NC ÷ nr) * nr), cld(n, nr) * nr)
    nb = cld(n, cap)
    return min(cap, cld(cld(n, nb), nr) * nr)
end
# Short-k split-reduction tile (cpuinfo.jl `_at_gemm_split_*`): tall _SMR·W×_SNR tile, S-way k-split, for the
# small-n window where the wide tile under-fills. _SPLIT_OK const-folds the whole path off on AVX2 (already ≥1.0
# there via _GEMM_MR1_MAX; would spill). req#8; measured n=32 0.85→1.07× OB (Zen4).
const _SPLIT_OK = _at_gemm_split_ok(_HW)
const _SMR = _at_gemm_split_mr(_HW)
const _SNR = _at_gemm_split_nr(_HW)
# PDM: Derived — formula over detected consts: `_at_gemm_split_max(_HW)`
const _GEMM_SPLIT_MAX = @load_preference("gemm_split_max", _at_gemm_split_max(_HW))::Int
# Forceable accessor (same shape as `_ger_np`): one const-resolved Ref load, folds to the const when
# unforced. Exists so the "fleet-validate before trusting" note on `_at_gemm_split_max` is actionable
# without a Preferences pin — a pin is the user's tier, an env force is not.
#
# FLEET NOTE, and the reason this hook was added: the derived 48 was validated on Zen4 2026-08-27 by
# forcing 48/64/96/128 (square real gemm, L1-resident, % of the 44.9 GF peak):
#     n      48(derived)   64      96     128
#     50        82.4      79.8    79.8    79.7
#     52        85.5      83.3    83.2    82.7
#     56        94.0      95.2    95.7    94.8
#     60        81.7      84.5    84.9    84.5
# So the derivation is RIGHT where it binds (50/52 are the sizes just above the cap, and raising it
# costs them 2.6 points) even though 56/60 would prefer a wider window. Do not raise it to chase the
# n%W!=0 dip at n=50: that dip is WASTED TILE AREA in the wide path (4x7=28 tiles covering 64x56 to
# compute 50x50), not a routing choice, and the split path is not its remedy — measured, not argued.
@inline _gemm_split_max() = (f = _FKR_gemm_split_max[]; f >= 0 ? f : _GEMM_SPLIT_MAX)

# Software prefetch hint (read, high locality, data cache) via the LLVM intrinsic. Used to pull the
# C output tile toward cache at microkernel entry so the read-modify-write at the end (cold C from
# memory for large n, reloaded once per kc-block) overlaps the k-loop instead of stalling.
@inline function _prefetch(p::Ptr{T}) where {T}
    return Base.llvmcall(
        (
            """
            declare void @llvm.prefetch.p0(ptr, i32, i32, i32)
            define void @entry(ptr %p) #0 {
              call void @llvm.prefetch.p0(ptr %p, i32 0, i32 3, i32 1)
              ret void
            }
            attributes #0 = { alwaysinline }
            """, "entry",
        ),
        Cvoid, Tuple{Ptr{T}}, p
    )
end
# (software prefetch tried and reverted — it regressed; the HW prefetcher already covers the
#  contiguous packed streams.)

# Register-blocked microkernel for a FULL mr×nr tile. @generated so the mr/nr fan-out is
# straight-line (literal indices — never index a tuple with a runtime var; that boxes/allocates).
# The k loop stays a runtime loop; its body is fully unrolled over (MR vectors)×(NR cols).
# Body of both `_microkernel!` arities. `SC` emits the scaled store, which multiplies the panel
# accumulator by α in the same form `_microkernel_u!` uses. The form is load-bearing, not cosmetic:
# a separate multiply and add in place of the fused one rounds differently, so a scaled multi-pack
# tile would stop agreeing bit for bit with a unified tile computing the same product.
function _mk_full_body(::Type{T}, MR::Int, NR::Int, B0::Bool, SC::Bool) where {T}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    # `@inline` on a `@generated` signature does not reach its CodeInfo; the meta must be in the body.
    push!(body.args, Expr(:meta, :inline))
    SC && push!(body.args, :(av = $V(alpha)))
    # prefetch the C output tile (NR columns) so the cold read-modify-write at the end overlaps the
    # k-loop — matters at large n where C doesn't fit cache.
    for j in 1:NR
        push!(body.args, :(_prefetch(C + $(j - 1) * ldc * $sz)))
    end
    # accumulator init
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    # k loop: load MR A-vectors, broadcast NR B-scalars, MR*NR FMAs
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap + (p * $MR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bp + (p * $NR + $(j - 1)) * $sz))))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(kc - 1)
                $inner
            end
        )
    )
    # store: C[:, j] += accumulators  (B0 ⇒ overwrite: C[:, j] = accumulators, skip the C read)
    for j in 1:NR
        push!(body.args, :(colp = C + $(j - 1) * ldc * $sz))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            st = SC ? (B0 ? :(vstore(av * $cs, q)) : :(vstore(muladd(av, $cs, vload($V, q)), q))) :
                (B0 ? :(vstore($cs, q)) : :(vstore(vload($V, q) + $cs, q)))
            push!(
                body.args, :(
                    let q = colp + $((mi - 1) * W * sz)
                        $st
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

@generated function _microkernel!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int,
        ::Val{MR}, ::Val{NR}, ::Val{B0}
    ) where {T, MR, NR, B0}
    return _mk_full_body(T, MR, NR, B0, false)
end

@generated function _microkernel!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int, alpha::T,
        ::Val{MR}, ::Val{NR}, ::Val{B0}
    ) where {T, MR, NR, B0}
    return _mk_full_body(T, MR, NR, B0, true)
end

# Clip kernel: a W-aligned partial row-tile (mre = VR·W < mr) reads the SAME mr-strided packed panel
# (PMR = _MR vectors per k-step) but computes/stores only the VR live row-vectors — clean, no mask, no
# wasted trailing-vector FMA. Closes the misaligned-m penalty (measured: aligned m ≈ 1.14× OB, m=32 with
# an 8-row=2·W remainder ≈ 0.97; the masked kernel computed _MR vectors to use VR and paid masked stores).
# Only for full columns (nre==nr); a column remainder still routes to the masked kernel.
function _mk_clip_body(::Type{T}, PMR::Int, VR::Int, NR::Int, B0::Bool, SC::Bool) where {T}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    SC && push!(body.args, :(av = $V(alpha)))
    for j in 1:NR
        push!(body.args, :(_prefetch(C + $(j - 1) * ldc * $sz)))
    end
    for mi in 1:VR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:VR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap + (p * $PMR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bp + (p * $NR + $(j - 1)) * $sz))))
        for mi in 1:VR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(kc - 1)
                $inner
            end
        )
    )
    for j in 1:NR
        push!(body.args, :(colp = C + $(j - 1) * ldc * $sz))
        for mi in 1:VR
            cs = Symbol(:c, mi, :_, j)
            st = SC ? (B0 ? :(vstore(av * $cs, q)) : :(vstore(muladd(av, $cs, vload($V, q)), q))) :
                (B0 ? :(vstore($cs, q)) : :(vstore(vload($V, q) + $cs, q)))
            push!(
                body.args, :(
                    let q = colp + $((mi - 1) * W * sz)
                        $st
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

@generated function _microkernel_clip!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int,
        ::Val{PMR}, ::Val{VR}, ::Val{NR}, ::Val{B0} = Val(false)
    ) where {T, PMR, VR, NR, B0}
    return _mk_clip_body(T, PMR, VR, NR, B0, false)
end

@generated function _microkernel_clip!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int, alpha::T,
        ::Val{PMR}, ::Val{VR}, ::Val{NR}, ::Val{B0}
    ) where {T, PMR, VR, NR, B0}
    return _mk_clip_body(T, PMR, VR, NR, B0, true)
end

# Vectorized edge kernel for partial blocked tiles. The packed panels are zero-padded to mr×nr, so
# the FULL MR×NR compute is correct (padded rows/cols give zero accumulators); we only mask the
# accumulating store — rows via a SIMD mask (mre), columns via a guard (nre). Same register blocking
# as the full kernel; far faster than the old scalar fallback (which tanked non-multiple sizes,
# e.g. n=100 was 0.40× OpenBLAS).
function _mk_masked_body(::Type{T}, MR::Int, NR::Int, B0::Bool, SC::Bool) where {T}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    SC && push!(body.args, :(av = $V(alpha)))
    lanetuple = Expr(:tuple, (0:(W - 1))...)
    push!(body.args, :(lanes = Vec{$W, Int}($lanetuple)))
    for mi in 1:MR
        push!(body.args, :($(Symbol(:msk, mi)) = (lanes + $((mi - 1) * W)) < mre))
    end
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap + (p * $MR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bp + (p * $NR + $(j - 1)) * $sz))))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(kc - 1)
                $inner
            end
        )
    )
    for j in 1:NR
        stores = quote end
        push!(stores.args, :(colp = C + $(j - 1) * ldc * $sz))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j); mk = Symbol(:msk, mi)
            st = SC ?
                (B0 ? :(vstore(av * $cs, q, $mk)) : :(vstore(muladd(av, $cs, vload($V, q, $mk)), q, $mk))) :
                (B0 ? :(vstore($cs, q, $mk)) : :(vstore(vload($V, q, $mk) + $cs, q, $mk)))
            push!(
                stores.args, :(
                    let q = colp + $((mi - 1) * W * sz)
                        $st
                    end
                )
            )
        end
        push!(
            body.args, :(
                if $(j - 1) < nre
                    $stores
                end
            )
        )
    end
    push!(body.args, :(return nothing))
    return body
end

@generated function _microkernel_masked!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int,
        mre::Int, nre::Int, ::Val{MR}, ::Val{NR}, ::Val{B0} = Val(false)
    ) where {T, MR, NR, B0}
    return _mk_masked_body(T, MR, NR, B0, false)
end

@generated function _microkernel_masked!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int, alpha::T,
        mre::Int, nre::Int, ::Val{MR}, ::Val{NR}, ::Val{B0}
    ) where {T, MR, NR, B0}
    return _mk_masked_body(T, MR, NR, B0, true)
end

# Columns packed together in one panel visit of `_pack_A_simd!`, chosen so
# the lines live simultaneously in an L1 set without evicting each other. A pass needs a slot for the
# demand line, its prefetched neighbour, and the packed-output store stream, so half the ways is the
# budget that leaves room for all three. DERIVED from the detected associativity, not a literal: the
# fleet is 8-way (G = 4), and a 4-way L1 would need G = 2 or the grouping reintroduces the thrash it
# exists to remove.
const _PACK_CG = max(1, _L1D_ASSOC >> 1)

# One panel column of `N` vectors, scaled and stored; no loop.
@inline function _pack_col!(dst::Ptr{T}, src::Ptr{T}, av::Vec{W, T}, ::Val{N}) where {T, W, N}
    sz = sizeof(T)
    ntuple(Val(N)) do q
        vstore(av * vload(Vec{W, T}, src + (q - 1) * W * sz), dst + (q - 1) * W * sz)
        nothing
    end
    return nothing
end

# The full panels of `_pack_A_simd!` in column-group-outer order, for panels `N` vectors high.
@inline function _pack_cg!(
        App::Ptr{T}, Aptr::Ptr{T}, av::Vec{W, T}, ic::Int, pc::Int, lda::Int, nf::Int, kce::Int,
        vn::Val{N}
    ) where {T, W, N}
    sz = sizeof(T); mr = N * W
    for p0 in 0:_PACK_CG:(kce - 1)
        pe = min(p0 + _PACK_CG - 1, kce - 1)
        for pi in 0:(nf - 1)
            base = pi * mr * kce
            r0 = ic + pi * mr
            for p in p0:pe
                _pack_col!(App + (base + p * mr) * sz, Aptr + (r0 + (pc + p) * lda) * sz, av, vn)
            end
        end
    end
    return nothing
end

# SIMD pack for tA='N', dense unit-column-stride A: each full mr-row panel column is a contiguous
# segment of A, so pack = vector load + scale + vector store. The scalar packing was the measured
# large-n bottleneck (pack_A ≈ 8.6 GB/s; this lifts it toward memory bandwidth). The partial last panel
# uses masked loads and is zero-padded.
#
# TRAVERSAL ORDER: column-group-outer, and that is a cache-residency property, not a style choice.
# Panel-outer reads `mr` rows from each of `kce` columns at stride `lda` and only returns to the
# next rows of those columns a whole pass later. If `lda * sizeof(T)` is a multiple of
# `_L1_WAY_BYTES` every column of that pass maps to ONE L1 set, the next pass's lines are evicted
# before use, and in-flight misses to the set are capped by its ways. Measured on Zen4, syrk n=2048
# (the unified route packs at `mr == W == 8`, `mce == n`, so it is 256 such passes back to back):
# 48.2 GF/s at lda = 2048 against 51.3 at lda = 2056 — and `trans='T'`, which packs 8 columns at a
# time through `_pack_A_simd_T!`, is flat at 50.8/51.4 across the same pair.
#
# Column-group-outer removes it without copying A: each column becomes a sequential run of lines down
# the panels, so the neighbour line is consumed on the next inner iteration and the pattern no longer
# depends on `lda`. The PACKED BYTES AND THEIR ADDRESSES ARE UNCHANGED — only the order of stores
# differs — so this is invariant across thread counts by construction (req#11) and the microkernel's
# k-loop still fixes summation order.
#
# With `mr > W` (a visit copies `mr/W` adjacent vectors) the same order pays less but still pays:
# gemm time against panel-outer, one thread, same process, mr = 2W on Zen4 and Zen3:
#     n        512     1000    1024    1536    2100
#     Zen4    0.997   0.993   0.995   0.994   0.999
#     Zen3    1.006   0.998   0.999   0.996   0.999
@inline function _pack_A_simd!(
        Ap::AbstractVector{T}, A, ic::Int, pc::Int, mce::Int,
        kce::Int, alpha::T, mr::Int
    ) where {T}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); lda = stride(A, 2)
    np = cld(mce, mr)
    nf = mce ÷ mr                             # full panels; a trailing partial one is handled below
    # Vectors per panel column (`mr` is a multiple of `W`). The column-group walk is compiled for a
    # literal count, so a panel column is straight-line code: with a loop over the vectors of a
    # column inside that walk LLVM emits a second copy of the `p0` loop that holds index
    # arithmetic only. Panels higher than 4 vectors take the panel-outer order.
    nv = mr ÷ W
    GC.@preserve A Ap begin
        Aptr = pointer(A); App = pointer(Ap); av = V(alpha)
        @inbounds begin
            # `nf > 0`: with no full panel the column-group walk below copies nothing, yet with
            # `_PACK_CG = 6` (a 12-way L1) LLVM keeps its empty `p0` loop, `kce / 6` idle trips,
            # where with 4 or 8 it deletes it.
            if nf > 0 && nv <= 4 && iszero(_EXPINT[14])
                if nv == 1
                    _pack_cg!(App, Aptr, av, ic, pc, lda, nf, kce, Val(1))
                elseif nv == 2
                    _pack_cg!(App, Aptr, av, ic, pc, lda, nf, kce, Val(2))
                elseif nv == 3
                    _pack_cg!(App, Aptr, av, ic, pc, lda, nf, kce, Val(3))
                else
                    _pack_cg!(App, Aptr, av, ic, pc, lda, nf, kce, Val(4))   # req8-ok: nv as a type
                end
            else
                for pi in 0:(nf - 1)          # full panel — vectorized column copy + scale
                    base = pi * mr * kce
                    r0 = ic + pi * mr
                    for p in 0:(kce - 1)
                        src = Aptr + (r0 + (pc + p) * lda) * sz
                        dst = App + (base + p * mr) * sz
                        o = 0
                        while o < mr
                            vstore(av * vload(V, src + o * sz), dst + o * sz)
                            o += W
                        end
                    end
                end
            end
            lane = Vec(ntuple(l -> l - 1, Val(W)))
            for pi in nf:(np - 1)             # partial panel — masked loads, zero-padded rows
                base = pi * mr * kce
                rem = mce - pi * mr           # rows of A left in this panel (< mr)
                for p in 0:(kce - 1)
                    src = Aptr + (ic + pi * mr + (pc + p) * lda) * sz
                    dst = App + (base + p * mr) * sz
                    o = 0
                    while o < mr
                        vm = lane < (rem - o)                      # lanes holding rows of A; the rest are padding
                        v = vload(V, src + o * sz, vm)
                        vstore(vifelse(vm, av * v, zero(V)), dst + o * sz)
                        o += W
                    end
                end
            end
        end
    end
    return
end

# One W×W transpose-pack block, FULLY unrolled (no runtime tuple indexing): load W contiguous A-columns
# (`src + r·lda`), transpose in registers (shuffle butterfly), store the W transposed rows scaled by α
# at `dst + pp·mrstride`. @generated so the loads/shuffles/stores schedule statically.
@generated function _tblk!(dst::Ptr{T}, src::Ptr{T}, lda::Int, mrstride::Int, av::Vec{W, T}, ::Val{W}) where {T, W}
    sz = sizeof(T); V = Vec{W, T}; q = Int(round(log2(W)))
    # `av` is a Vec ARGUMENT, so this body MUST emit the inline meta: `@inline` does not propagate into
    # @generated CodeInfo (Julia 1.12), and without it a Vec arg is passed BY POINTER and the CALLER's
    # accumulators get stack-demoted. That is the failure `_fold2_cmplx` documents a few hundred lines
    # down ("Any @generated helper taking/returning a Vec MUST carry it"), where it cost zgemvC
    # 0.26-0.64 -> 1.06-1.37 vs OpenBLAS. This one was missed — found by auditing every Vec-taking
    # @generated helper in src/ rather than by noticing it. Callers are `_pack_A_simd_T!` (transposed-A
    # packing) and `_transpose_dense!`, i.e. the transposed-operand paths: trsmR (gate uses transA='T'),
    # transposed gemm, and the potrf-upper transpose route.
    body = quote
        $(Expr(:meta, :inline))
    end
    cur = [Symbol(:c_, r) for r in 0:(W - 1)]
    for r in 0:(W - 1)
        push!(body.args, :($(cur[r + 1]) = vload($V, src + $r * lda * $sz)))
    end
    for stage in 0:(q - 1)
        s = 1 << stage; nxt = [Symbol(:s, stage, :_, i) for i in 0:(W - 1)]
        for i in 0:(W - 1)
            if (i & s) == 0
                j = i | s
                lo = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + w : W + blk * 2s + (w - s)), W)
                hi = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + s + w : W + blk * 2s + s + (w - s)), W)
                push!(body.args, :($(nxt[i + 1]) = shufflevector($(cur[i + 1]), $(cur[j + 1]), Val($lo))))
                push!(body.args, :($(nxt[j + 1]) = shufflevector($(cur[i + 1]), $(cur[j + 1]), Val($hi))))
            end
        end
        cur = nxt
    end
    for pp in 0:(W - 1)
        push!(body.args, :(vstore(av * $(cur[pp + 1]), dst + $pp * mrstride * $sz)))
    end
    push!(body.args, :(return nothing))
    return body
end

# W×W transpose of W vectors held in registers (the same shuffle butterfly as `_tblk!`): element `l` of
# input vector `r` becomes element `r` of output vector `l`.
@generated function _transpose_regs(c::Tuple{Vec{W, T}, Vararg{Vec{W, T}}}) where {W, T}
    length(c.parameters) == W || error("_transpose_regs needs W vectors of width W")
    q = Int(round(log2(W)))
    body = quote
        $(Expr(:meta, :inline))
    end
    cur = [Symbol(:c_, r) for r in 0:(W - 1)]
    for r in 0:(W - 1)
        push!(body.args, :($(cur[r + 1]) = c[$(r + 1)]))
    end
    for stage in 0:(q - 1)
        s = 1 << stage; nxt = [Symbol(:s, stage, :_, i) for i in 0:(W - 1)]
        for i in 0:(W - 1)
            if (i & s) == 0
                j = i | s
                lo = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + w : W + blk * 2s + (w - s)), W)
                hi = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + s + w : W + blk * 2s + s + (w - s)), W)
                push!(body.args, :($(nxt[i + 1]) = shufflevector($(cur[i + 1]), $(cur[j + 1]), Val($lo))))
                push!(body.args, :($(nxt[j + 1]) = shufflevector($(cur[i + 1]), $(cur[j + 1]), Val($hi))))
            end
        end
        cur = nxt
    end
    push!(body.args, :(return $(Expr(:tuple, cur...))))
    return body
end

# Partial form of `_tblk!`: transpose the block of `cn` source columns (`src + r·lda`, r < cn), each
# holding `kt` contiguous elements, and store the `kt` transposed rows at `dst + pp·mrstride`, scaled by
# `av`. Only lanes `< cs` of each row are written. Source elements outside the `kt × cn` block are never
# read. Lanes `cn <= lane < cs` of a stored row are exact zeros when `PAD` is true (the ragged edge of a
# zero-padded panel), and a `kt`/`cn`/`cs` of W reproduces `_tblk!`.
@inline function _tblk_part!(
        dst::Ptr{T}, src::Ptr{T}, lda::Int, mrstride::Int, av::Vec{W, T}, kt::Int, cn::Int, cs::Int,
        ::Val{PAD}
    ) where {T, W, PAD}
    sz = sizeof(T); lane = Vec(ntuple(l -> l - 1, Val(W)))
    kmsk = lane < kt; cmsk = lane < cn
    cols = ntuple(
        r -> (r - 1) < cn ? (kt >= W ? vload(Vec{W, T}, src + (r - 1) * lda * sz) : vload(Vec{W, T}, src + (r - 1) * lda * sz, kmsk)) : zero(Vec{W, T}),
        Val(W)
    )
    rows = _transpose_regs(cols)
    scaled = ntuple(
        pp -> begin
            row = av * rows[pp]
            PAD && (row = vifelse(cmsk, row, zero(row)))
            row
        end, Val(W)
    )
    _vstore_rows!(scaled, dst, mrstride, kt, cs)
    return nothing
end

# SIMD transpose pack for tA='T' (op(A)=Aᵀ), dense unit-stride A, mr a multiple of W. op(A)[gi,gp] =
# A[gp,gi] would need A's ROWS (strided) — the old scalar fallback. Instead read W contiguous A-columns
# (op(A) rows), W contraction-rows at a time, transpose the W×W register block, and store the transposed
# rows into Ap. Partial panels and the contraction tail use `_tblk_part!` (masked; padding is zero).
@inline function _pack_A_simd_T!(
        # `AbstractVector`, matching `_pack_A_simd!` above. A concrete `Vector` here excluded the
        # contiguous `view` that cooperative packing hands each worker for its own block, which showed
        # up as a MethodError inside a worker — and only on the transposed path, since the untransposed
        # pack was already wide enough to take it.
        Ap::AbstractVector{T}, A, ic::Int, pc::Int, mce::Int,
        kce::Int, alpha::T, mr::Int
    ) where {T}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); lda = stride(A, 2)
    np = cld(mce, mr); kfull = (kce ÷ W) * W; sub = mr ÷ W
    GC.@preserve A Ap begin
        Aptr = pointer(A); App = pointer(Ap); av = V(alpha)
        @inbounds for pi in 0:(np - 1)
            base = pi * mr * kce
            if pi * mr + mr <= mce                       # full panel
                for ri in 0:(sub - 1)
                    r0 = pi * mr + ri * W                 # op(A) row offset within the block
                    p = 0
                    while p < kfull                       # W×W transpose blocks
                        src = Aptr + ((ic + r0) * lda + (pc + p)) * sz   # A[pc+p, ic+r0]; col r at +r·lda
                        dst = App + (base + p * mr + ri * W) * sz        # row pp at +pp·mr
                        _tblk!(Ptr{T}(dst), Ptr{T}(src), lda, mr, av, Val(W))
                        p += W
                    end
                    if p < kce                             # contraction tail: partial transpose block
                        src = Aptr + ((ic + r0) * lda + (pc + p)) * sz
                        dst = App + (base + p * mr + ri * W) * sz
                        _tblk_part!(Ptr{T}(dst), Ptr{T}(src), lda, mr, av, kce - p, W, W, Val(false))
                    end
                end
            else                                          # partial panel — zero-padded rows
                for ri in 0:(sub - 1)
                    r0 = pi * mr + ri * W
                    cv = clamp(mce - r0, 0, W)            # op(A) rows of this block that exist
                    p = 0
                    while p < kce
                        kt = min(W, kce - p)
                        src = Aptr + ((ic + r0) * lda + (pc + p)) * sz
                        dst = App + (base + p * mr + ri * W) * sz
                        _tblk_part!(Ptr{T}(dst), Ptr{T}(src), lda, mr, av, kt, cv, W, Val(true))
                        p += W
                    end
                end
            end
        end
    end
    return
end

# Transpose A (k×m, the transA='T' operand) into `At` (m×k, column-major) via the W×W SIMD block
# transpose — so the unpacked microkernel can run it as a plain N·N product (no B-packing). At[i,p]=A[p,i].
# `AbstractVector`, not `Vector`: the transB-Strassen caller now hands a `PtrVector` over the grow-only
# `strbt` slot. Everything in the body goes through `pointer`/`setindex!`, which both containers provide
# identically, and `PtrVector` is `IndexLinear` — so this widening costs the `Vector` callers nothing.
@inline function _transpose_dense!(At::AbstractVector{T}, A, m::Int, k::Int) where {T}
    W = _vwidth(T); sz = sizeof(T); lda = stride(A, 2); ov = Vec{W, T}(one(T))
    mfull = (m ÷ W) * W; kfull = (k ÷ W) * W
    GC.@preserve A At begin
        Aptr = pointer(A); Tptr = pointer(At)
        i = 0
        @inbounds while i < mfull
            p = 0
            while p < kfull                              # W×W transpose block: A[p:p+W, i:i+W] → At[i:i+W, p:p+W]
                _tblk!(Ptr{T}(Tptr + (p * m + i) * sz), Ptr{T}(Aptr + (i * lda + p) * sz), lda, m, ov, Val(W))
                p += W
            end
            while p < k                                  # contraction tail for this W-row block — scalar
                for r in 0:(W - 1)
                    At[p * m + i + r + 1] = A[p + 1, i + r + 1]
                end
                p += 1
            end
            i += W
        end
        @inbounds while i < m                            # row tail (m not a multiple of W) — scalar
            for p in 0:(k - 1)
                At[p * m + i + 1] = A[p + 1, i + 1]
            end
            i += 1
        end
    end
    return
end

# Pack a mc_eff×kc_eff block of op(A) into mr-row panels (zero-padded), scaling by alpha.
function _pack_A!(Ap::AbstractVector{T}, A, ic::Int, pc::Int, mce::Int, kce::Int, tA::Bool, alpha::T, mr::Int) where {T}
    if !tA && _strided1(A)
        return _pack_A_simd!(Ap, A, ic, pc, mce, kce, alpha, mr)
    end
    if tA && _strided1(A) && T <: BlasReal && mr % _vwidth(T) == 0
        return _pack_A_simd_T!(Ap, A, ic, pc, mce, kce, alpha, mr)
    end
    np = cld(mce, mr)
    @inbounds for pi in 0:(np - 1)
        base = pi * mr * kce
        for p in 0:(kce - 1)
            for r in 0:(mr - 1)
                lr = pi * mr + r
                Ap[base + p * mr + r + 1] = if lr < mce
                    gi = ic + lr; gp = pc + p
                    alpha * (tA ? A[gp + 1, gi + 1] : A[gi + 1, gp + 1])
                else
                    zero(T)
                end
            end
        end
    end
    return
end

# Pack a kc_eff×nc_eff block of op(B) into nr-col panels (zero-padded). `boff` lets the block be written
# into the middle of a larger panel buffer (used by the in-place trmm, which packs a whole B column-panel
# across all pc-blocks before overwriting B). AbstractVector so a `view` into that buffer is accepted.
# ── B-pack: COMPILE-TIME nr on the hot width ─────────────────────────────────────────────────────
# `_pack_B_dyn!` below is the original, and it stays the fallback for any width. The problem it has is
# that `nr` is a runtime `::Int`: every caller derives it from a `Val{NR}` type parameter or from the
# `_NR` const, so the value IS known at each call site, but Julia specializes on TYPE, not value, and
# this function is far too big to inline — so the constant never reaches the loop body.
#
# That matters because the tB=true branch's inner loop is `for c in 0:(nr-1)`, i.e. FOUR iterations on
# AVX2. With a runtime bound LLVM must emit the full vectorized-loop scaffolding — guard, preheader,
# vector body, scalar remainder — around what should be one 32-byte move. Measured on the runtime-nr
# signature: 28 `<4 x double>` but 31 `vector.body` / 8 `vector.ph` across 620 LLVM lines.
#
# Why it was worth chasing: the syrk phase decomposition (bench/probes/syrk_small_phasefrac.jl, Zen3
# 1875dad, in-situ Profile attribution, consistency 0.956-1.027) put pack B at 23.6% of syrk@50 and
# 17.3% of syrk@100 — TWICE pack A's share for the same data volume, which is the tell that the cost is
# scaffolding rather than traffic. Isolated A/B, byte-identical output (bench/probes/packb_val_ab.jl):
#     n=50  1.060 -> 0.500 us (2.12x)    n=100 3.060 -> 1.570 (1.95x)
#     n=250 29.96 -> 15.14  us (1.98x)   n=500 89.56 -> 59.21 (1.51x)
# The dispatch below costs one integer compare per packed block (not per element), against a pack that
# is O(kce·nce).
@inline function _pack_B!(Bp::AbstractVector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int, tB::Bool, nr::Int, boff::Int = 0) where {T}
    nr == _NR && return _pack_B_val!(Bp, B, pc, jc, kce, nce, tB, Val(_NR), boff)
    return _pack_B_dyn!(Bp, B, pc, jc, kce, nce, tB, nr, boff)
end

@inline _nrval(::Val{N}) where {N} = N
@inline _nrval(n::Int) = n

# One row of a real op(B)=Bᵀ panel: copy the `cn` contiguous elements at `src` to `dst`, zero-padding
# to `nr`. A copy does no arithmetic, so a register wider than the FP datapath only splits into
# datapath-width operations; the copy moves datapath-width vectors (`Wc`), which equals `_vwidth`
# except on a double-pumped part. Zen4 (64-byte registers, 32-byte datapath), nr=10, kce=256,
# against the 64-byte copy: 0.81 at nce=256, 0.89 at nce=37, 0.91 at nce=63.
@inline function _pack_B_row_T!(dst::Ptr{T}, src::Ptr{T}, nr::Int, cn::Int) where {T}
    sz = sizeof(T); Wc = max(1, _datapath_bytes(_HW) ÷ sz); Vc = Vec{Wc, T}
    if cn == nr                                # full panel
        c = 0
        while c + Wc <= cn
            vstore(vload(Vc, src + c * sz), dst + c * sz); c += Wc
        end
        _tail_pieces(c, nr - c, Val(Wc)) do vh, j   # the remaining fewer than Wc elements are a plain copy
            Vh = Vec{_pw(vh), T}
            vstore(vload(Vh, src + j * sz), dst + j * sz)
        end
    else                                       # ragged last panel: full-width masked vectors, zero-padded to nr
        W = _vwidth(T); V = Vec{W, T}; lane = Vec(ntuple(l -> l - 1, Val(W)))
        c = 0
        while c + W <= cn
            vstore(vload(V, src + c * sz), dst + c * sz); c += W
        end
        while c < nr
            vm = lane < (cn - c)
            _vstore_r(vifelse(vm, vload(V, src + c * sz, vm), zero(V)), dst + c * sz, nr - c)
            c += W
        end
    end
    return nothing
end

# Calls `row(ji, p)` once for every panel `ji` in `0:np-1` and contraction row `p` in `0:kce-1`, in the
# order an op(B)=Bᵀ pack wants when the columns of `B` are a whole number of L1 ways apart. Every
# source row of one panel then falls in the same L1 set, and copying one panel at a time puts more of
# those lines in flight than the set has ways. So the panels go in pairs, walked on a skew: step `s`
# copies row `s` of the first panel, then row `s + 1` (wrapping to 0) of the second. Consecutive loads
# alternate between two set groups and consecutive stores stay on different lines. Measured on Zen4
# against one panel at a time, kce=256: real nr=10 at nce=512 and 1024 (4 and 8 KiB columns),
# 0.63 and 0.56; complex nr=8 at nce=256, 0.87.
@inline function _skew_panel_pairs(row::F, np::Int, kce::Int) where {F}
    for jg in 0:2:(np - 1)
        if jg + 1 < np
            for s in 0:(kce - 1)
                row(jg, s)
                row(jg + 1, s + 1 == kce ? 0 : s + 1)
            end
        else
            for p in 0:(kce - 1)
                row(jg, p)
            end
        end
    end
    return nothing
end

# The op(B)=Bᵀ case of `_pack_B_simd!` walked by `_skew_panel_pairs`; same rows, same result.
@inline function _pack_B_skew!(Bp::AbstractVector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int, nr::Int, boff::Int) where {T}
    sz = sizeof(T); ldb = stride(B, 2)
    GC.@preserve B Bp begin
        Bptr = pointer(B); Bpp = pointer(Bp)
        _skew_panel_pairs(cld(nce, nr), kce) do ji, p
            @inline
            _pack_B_row_T!(
                Bpp + (boff + ji * nr * kce + p * nr) * sz, Bptr + (jc + ji * nr + (pc + p) * ldb) * sz,
                nr, min(nr, nce - ji * nr)
            )
        end
    end
    return
end

# Vector B-pack for real `T` over a unit-row-stride `B`. `nrv` is the panel width, either an `Int` or a
# `Val` (a compile-time width gives the loops constant trip counts). Ragged panels, partial column
# blocks and the contraction tail go through masked loads and stores, so nothing outside `B[1:kce, 1:nce]`
# (as op(B) addresses it) is read and nothing outside the packed panels is written; padding lanes of a
# ragged panel are exact zeros.
@inline function _pack_B_simd!(Bp::AbstractVector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int, tB::Bool, nrv, boff::Int) where {T}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); ldb = stride(B, 2); nr = _nrval(nrv)
    # Nothing to pack. Without this, `kce = 0` leaves the op(B)=B column-block loop with an empty body
    # that LLVM cannot delete, because `c0 += W` may overflow.
    kce > 0 || return
    np = cld(nce, nr); ov = V(one(T))
    tB && iszero((ldb * sz) % _L1_WAY_BYTES) && return _pack_B_skew!(Bp, B, pc, jc, kce, nce, nr, boff)
    GC.@preserve B Bp begin
        Bptr = pointer(B); Bpp = pointer(Bp)
        for ji in 0:(np - 1)
            base = boff + ji * nr * kce
            j0 = jc + ji * nr
            cn = min(nr, nce - ji * nr)               # columns of op(B) in this panel
            if tB
                # op(B)=Bᵀ: for fixed p the c-run is down a B column (contiguous) — copy it, zero-padding to nr.
                for p in 0:(kce - 1)
                    _pack_B_row_T!(Bpp + (base + p * nr) * sz, Bptr + (j0 + (pc + p) * ldb) * sz, nr, cn)
                end
            else
                # op(B)=B: a column of B is contiguous in p; transpose W×W blocks into the panel rows.
                c0 = 0
                while c0 < nr
                    cnb = clamp(cn - c0, 0, W)         # valid columns in this block
                    csb = min(W, nr - c0)              # panel-row lanes this block owns
                    p = 0
                    while p < kce
                        kt = min(W, kce - p)
                        src = Ptr{T}(Bptr + ((pc + p) + (j0 + c0) * ldb) * sz)
                        dst = Ptr{T}(Bpp + (base + p * nr + c0) * sz)
                        if kt == W && cnb == W && csb == W
                            _tblk!(dst, src, ldb, nr, ov, Val(W))
                        else
                            _tblk_part!(dst, src, ldb, nr, ov, kt, cnb, csb, Val(true))
                        end
                        p += W
                    end
                    c0 += W
                end
            end
        end
    end
    return
end

# Compile-time-nr twin of `_pack_B_dyn!`. Same memory order, same zero-fill of the ragged tail; the ONLY
# difference is that `NR` is a type parameter, so the c-loops have constant trip counts.
function _pack_B_val!(Bp::AbstractVector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int, tB::Bool, ::Val{NR}, boff::Int = 0) where {T, NR}
    (T <: BlasReal && _strided1(B)) && return _pack_B_simd!(Bp, B, pc, jc, kce, nce, tB, Val(NR), boff)
    np = cld(nce, NR)
    @inbounds for ji in 0:(np - 1)
        base = boff + ji * NR * kce
        if ji * NR + NR <= nce
            j0 = jc + ji * NR
            if tB
                for p in 0:(kce - 1)
                    gp = pc + p
                    @simd ivdep for c in 0:(NR - 1)
                        Bp[base + p * NR + c + 1] = B[j0 + c + 1, gp + 1]
                    end
                end
            else
                for c in 0:(NR - 1)
                    j = j0 + c
                    @simd ivdep for p in 0:(kce - 1)
                        Bp[base + p * NR + c + 1] = B[pc + p + 1, j + 1]
                    end
                end
            end
            continue
        end
        for p in 0:(kce - 1)
            for c in 0:(NR - 1)
                lc = ji * NR + c
                Bp[base + p * NR + c + 1] = if lc < nce
                    gj = jc + lc; gp = pc + p
                    tB ? B[gj + 1, gp + 1] : B[gp + 1, gj + 1]
                else
                    zero(T)
                end
            end
        end
    end
    return
end

function _pack_B_dyn!(Bp::AbstractVector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int, tB::Bool, nr::Int, boff::Int = 0) where {T}
    (T <: BlasReal && _strided1(B)) && return _pack_B_simd!(Bp, B, pc, jc, kce, nce, tB, nr, boff)
    np = cld(nce, nr)
    @inbounds for ji in 0:(np - 1)
        base = boff + ji * nr * kce
        if ji * nr + nr <= nce                       # full panel. Reads stay elementwise (a wide vload
            j0 = jc + ji * nr                        # stalls on freshly-written C operands — geqrf's
            if tB                                    # trailing update: measured −25% with _tblk!).
                # op(B)=Bᵀ: B[j0+c, gp] — for fixed gp the c-run is down a B column (contiguous), so the
                # p-outer/c-inner order already streams the reads; keep it (contiguous vector stores too).
                for p in 0:(kce - 1)
                    gp = pc + p
                    @simd ivdep for c in 0:(nr - 1)
                        Bp[base + p * nr + c + 1] = B[j0 + c + 1, gp + 1]
                    end
                end
            else
                # op(B)=B: B[gp, j0+c] — the contiguous B direction is down a column (p), so loop c-outer/
                # p-inner: each read-stream is one sequential B column (1 stream vs nr strided), stores
                # scatter into the hot Bp panel. Measured 1.3–1.35× faster pack than p-outer (Zen3).
                for c in 0:(nr - 1)
                    j = j0 + c
                    @simd ivdep for p in 0:(kce - 1)
                        Bp[base + p * nr + c + 1] = B[pc + p + 1, j + 1]
                    end
                end
            end
            continue
        end
        for p in 0:(kce - 1)
            for c in 0:(nr - 1)
                lc = ji * nr + c
                Bp[base + p * nr + c + 1] = if lc < nce
                    gj = jc + lc; gp = pc + p
                    tB ? B[gj + 1, gp + 1] : B[gp + 1, gj + 1]
                else
                    zero(T)
                end
            end
        end
    end
    return
end
function _scale_C!(C, m::Int, n::Int, beta::T) where {T}
    if iszero(beta)
        @inbounds for j in 1:n, i in 1:m
            C[i, j] = zero(T)
        end
    elseif !isone(beta)
        @inbounds for j in 1:n, i in 1:m
            C[i, j] *= beta
        end
    end
    return
end

# Reusable GEMM packing buffers now live in the per-type L3Workspace (see src/workspace.jl):
# `_gemm_scratch(T, lenA, lenB)` returns its `gpackA`/`gpackB` fields, grown on demand.

# ── Direct-B microkernels (op(B)=B, no B-pack) ───────────────────────────────────────────────
# A comes from the packed panel (contiguous, PMR vectors/k-step, VR live rows), but B is read STRAIGHT
# from the user array: B[pc+p, jc+jr+j] = Bc + p + j·ldb — contiguous in the k-index p (col-major B), so
# op(B)=B needs NO pack. Eliminates the entire B-pack pass (measured: n=192 0.93→0.98 vs AOCL on Zen3).
# alpha is folded in the A-pack (as for _microkernel!), so no alpha here. VR<PMR ⇒ clip (no mask).
@generated function _microkernel_db!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bc::Ptr{T}, ldb::Int, kc::Int,
        ::Val{PMR}, ::Val{VR}, ::Val{NR}, ::Val{B0}
    ) where {T, PMR, VR, NR, B0}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    for j in 1:NR
        push!(body.args, :(_prefetch(C + $(j - 1) * ldc * $sz)))
    end
    for mi in 1:VR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:VR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap + (p * $PMR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bc + (p + $(j - 1) * ldb) * $sz))))
        for mi in 1:VR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(kc - 1)
                $inner
            end
        )
    )
    for j in 1:NR
        push!(body.args, :(colp = C + $(j - 1) * ldc * $sz))
        for mi in 1:VR
            cs = Symbol(:c, mi, :_, j)
            st = B0 ? :(vstore($cs, q)) : :(vstore(vload($V, q) + $cs, q))
            push!(
                body.args, :(
                    let q = colp + $((mi - 1) * W * sz)
                        $st
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Direct-B masked tile: partial rows (mre) via a SIMD mask, partial columns (nre) by running only the
# nre live columns. Same packed-A / direct-B split as _microkernel_db!. DIRECT B has no column padding
# (unlike the packed panel), so a partial-column tile must never read column j-1 ≥ nre — that walks off
# B's last column. The body therefore holds one k-loop per column count 1..NR, each addressing its
# columns as compile-time multiples of ldb like `_microkernel_db!`. A runtime per-column offset instead
# costs about 37% per call on Zen4 at kc = 252 even when every column is live.
@generated function _microkernel_db_masked!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bc::Ptr{T}, ldb::Int,
        kc::Int, mre::Int, nre::Int, ::Val{MR}, ::Val{NR}, ::Val{B0}
    ) where {T, MR, NR, B0}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    lanetuple = Expr(:tuple, (0:(W - 1))...)
    push!(body.args, :(lanes = Vec{$W, Int}($lanetuple)))
    for mi in 1:MR
        push!(body.args, :($(Symbol(:msk, mi)) = (lanes + $((mi - 1) * W)) < mre))
    end
    for nn in NR:-1:1
        arm = quote end
        for mi in 1:MR, j in 1:nn
            push!(arm.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
        end
        inner = quote end
        for mi in 1:MR
            push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap + (p * $MR + $(mi - 1)) * $(W * sz))))
        end
        for j in 1:nn
            push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bc + (p + $(j - 1) * ldb) * $sz))))
            for mi in 1:MR
                cs = Symbol(:c, mi, :_, j)
                push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
            end
        end
        push!(
            arm.args, :(
                for p in 0:(kc - 1)
                    $inner
                end
            )
        )
        for j in 1:nn
            push!(arm.args, :(colp = C + $(j - 1) * ldc * $sz))
            for mi in 1:MR
                cs = Symbol(:c, mi, :_, j); mk = Symbol(:msk, mi)
                st = B0 ? :(vstore($cs, q, $mk)) : :(vstore(vload($V, q, $mk) + $cs, q, $mk))
                push!(
                    arm.args, :(
                        let q = colp + $((mi - 1) * W * sz)
                            $st
                        end
                    )
                )
            end
        end
        push!(arm.args, :(return nothing))
        push!(body.args, :(nre == $nn && $arm))
    end
    push!(body.args, :(return nothing))
    return body
end

# One (jc,pc) sweep over the ic panels: pack A, run the microkernels over the nce×mce C-block.
# ::Val{B0} folds beta==0 on the FIRST kc-block (pc==0) into an OVERWRITE store — skips both the
# up-front _scale_C! zeroing AND the microkernel's C read-modify-write (~2× C traffic at small n,
# where k≤kc ⇒ a single kc-block; the measured small-n AOCL gap). Parity with the unpacked path.
# ::Val{DB} (op(B)=B and B unit row-stride): read B direct (Bp0/ldb), no B-pack — the compile-time
# branch const-folds; the packed side (DB=false) keeps Bpp for tB / strided-B.
function _blocked_pc_sweep!(
        ::Val{B0}, ::Val{DB}, Cp0::Ptr{T}, App::Ptr{T}, Bpp::Ptr{T}, Bp0::Ptr{T},
        Ap, A, jc::Int, pc::Int, m::Int, nce::Int, kce::Int, mc::Int, mr::Int, nr::Int, W::Int,
        ldc::Int, ldb::Int, sz::Int, tA::Bool, alpha::T, shp::Ptr{T} = Ptr{T}(0), blk::Int = 0
    ) where {T, B0, DB}
    # A non-null `shp` is the shared A-pack of this `pc` panel, complete before this call: block `b`
    # of the `ic` loop starts at element `b * blk`. The sweep then only reads it. With a null `shp`
    # the sweep packs each block into the private `Ap` itself. See `_gemm_blocked_coop!`.
    coop = shp != Ptr{T}(0)
    ic = 0
    blkno = 0
    while ic < m
        mce = min(mc, m - ic)
        Apb = coop ? shp + blkno * blk * sz : App
        coop || _pack_A!(Ap, A, ic, pc, mce, kce, tA, alpha, mr)
        jr = 0
        while jr < nce
            nre = min(nr, nce - jr)
            ir = 0
            while ir < mce
                mre = min(mr, mce - ir)
                Apanel = Apb + (div(ir, mr) * mr * kce) * sz
                Cblk = Cp0 + ((ic + ir) + (jc + jr) * ldc) * sz
                if DB
                    Bc = Bp0 + (pc + (jc + jr) * ldb) * sz   # B[pc, jc+jr]
                    if mre == mr && nre == nr
                        _microkernel_db!(
                            Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bc), ldb,
                            kce, Val(_MR), Val(_MR), Val(_NR), Val(B0)
                        )
                    elseif nre == nr && rem(mre, W) == 0
                        vr = div(mre, W)
                        if vr == 1
                            _microkernel_db!(
                                Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bc), ldb,
                                kce, Val(_MR), Val(1), Val(_NR), Val(B0)
                            )
                        elseif vr == 2
                            _microkernel_db!(
                                Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bc), ldb,
                                kce, Val(_MR), Val(2), Val(_NR), Val(B0)
                            )
                        else
                            _microkernel_db_masked!(
                                Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bc), ldb,
                                kce, mre, nre, Val(_MR), Val(_NR), Val(B0)
                            )
                        end
                    else
                        _microkernel_db_masked!(
                            Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bc), ldb,
                            kce, mre, nre, Val(_MR), Val(_NR), Val(B0)
                        )
                    end
                else
                    Bpanel = Bpp + (div(jr, nr) * nr * kce) * sz
                    if mre == mr && nre == nr
                        _microkernel!(
                            Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel),
                            kce, Val(_MR), Val(_NR), Val(B0)
                        )
                    elseif nre == nr && rem(mre, W) == 0   # W-aligned partial rows → clean clip (no mask)
                        vr = div(mre, W)
                        if vr == 1
                            _microkernel_clip!(
                                Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel),
                                kce, Val(_MR), Val(1), Val(_NR), Val(B0)
                            )
                        elseif vr == 2
                            _microkernel_clip!(
                                Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel),
                                kce, Val(_MR), Val(2), Val(_NR), Val(B0)
                            )
                        else
                            _microkernel_masked!(
                                Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel),
                                kce, mre, nre, Val(_MR), Val(_NR), Val(B0)
                            )
                        end
                    else
                        _microkernel_masked!(
                            Ptr{T}(Cblk), ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel),
                            kce, mre, nre, Val(_MR), Val(_NR), Val(B0)
                        )
                    end
                end
                ir += mr
            end
            jr += nr
        end
        ic += mc; blkno += 1
    end
    return nothing
end

# The sweep with `b0` (overwrite store) and `db` (direct B) as runtime flags: each arm calls a
# concrete `Val` pair, so no `Union{Val}` reaches dispatch (trim-safe).
@inline function _blocked_sweep!(
        b0::Bool, db::Bool, Cp0::Ptr{T}, App::Ptr{T}, Bpp::Ptr{T}, Bp0::Ptr{T},
        Ap, A, jc::Int, pc::Int, m::Int, nce::Int, kce::Int, mc::Int, mr::Int, nr::Int, W::Int,
        ldc::Int, ldb::Int, sz::Int, tA::Bool, alpha::T, shp::Ptr{T} = Ptr{T}(0), blk::Int = 0
    ) where {T}
    if db
        if b0
            _blocked_pc_sweep!(
                Val(true), Val(true), Cp0, App, Bpp, Bp0, Ap, A, jc, pc,
                m, nce, kce, mc, mr, nr, W, ldc, ldb, sz, tA, alpha, shp, blk
            )
        else
            _blocked_pc_sweep!(
                Val(false), Val(true), Cp0, App, Bpp, Bp0, Ap, A, jc, pc,
                m, nce, kce, mc, mr, nr, W, ldc, ldb, sz, tA, alpha, shp, blk
            )
        end
    else
        if b0
            _blocked_pc_sweep!(
                Val(true), Val(false), Cp0, App, Bpp, Bp0, Ap, A, jc, pc,
                m, nce, kce, mc, mr, nr, W, ldc, ldb, sz, tA, alpha, shp, blk
            )
        else
            _blocked_pc_sweep!(
                Val(false), Val(false), Cp0, App, Bpp, Bp0, Ap, A, jc, pc,
                m, nce, kce, mc, mr, nr, W, ldc, ldb, sz, tA, alpha, shp, blk
            )
        end
    end
    return nothing
end

# COOPERATIVE A-PACK: the loop nest of a worker `wi` of `nw` that share one packed copy of A.
#
# A packed block is a function of `(ic, pc)` and of nothing else — not of the columns of C a worker
# owns — so a column-split gemm in which every worker packs for itself packs all of A `nw` times.
# Measured by stubbing `_pack_A!`: 0.91 ms of the 2.98 ms that threaded classical gemm loses against
# perfect scaling at n=1024, and 4.16 ms of 18.54 ms at n=2048. Here the `ic` blocks of one `pc`
# panel are dealt out across the workers into one shared buffer instead.
#
# THE `pc` LOOP IS THE OUTER ONE, AND THE BARRIERS BELONG TO IT. Per `pc` panel a worker packs its
# share of the blocks, meets the others, sweeps ALL of its own `jc` blocks against the shared pack,
# and meets the others again. Its barrier visits are therefore `2 * cld(k, kc)`, and `k` and `kc`
# are the same for every worker of a job: a column split leaves `k` whole and `kc = min(_KC, k)`.
# The width of a worker's slice decides how many `jc` blocks it runs between two barriers and never
# how many barriers it reaches. With `jc` outside, a slice wider than one `nc` block would visit the
# barriers once more per extra block than its neighbors do, and `_pool_barrier` would wait forever
# for arrivals that never come.
#
# THE SECOND MEETING PROTECTS THE BUFFER. The next panel is packed over this one, so no worker may
# start packing before every worker has finished reading: without the meeting the product is wrong
# by O(1) (threaded against serial at m=n=k=512 differed by 90.6 absolute, at 1024 by 177.8).
#
# Results equal the `jc`-outer order bit for bit: every element of C still receives its `pc` panels
# in ascending order, and the `b0` overwrite store still lands on the first panel for every column.
#
# The caller guarantees what the count rests on: every one of the `nw` workers runs this function
# for the same `(m, k, alpha)` (see `_gemm_coop_nw`). The shared slot is sized by the driver
# (`_gpack_prefit!`) and hangs off a `const` pool, so it is permanently reachable.
function _gemm_blocked_coop!(
        b0first::Bool, db::Bool, Cp0::Ptr{T}, App::Ptr{T}, Bpp::Ptr{T}, Bp0::Ptr{T}, Ap, Bp, A, B,
        m::Int, n::Int, k::Int, mc::Int, kc::Int, nc::Int, mr::Int, nr::Int, W::Int,
        ldc::Int, ldb::Int, tA::Bool, tB::Bool, alpha::T, nw::Int, wi::Int
    ) where {T}
    p = _gemm_pool(T)
    sz = sizeof(T)
    # The stride of a block is the largest panel's, `kc`, not this panel's `kce`: the transposed
    # pack writes whole vectors and runs past the logical end of a short final panel.
    blk = cld(mc, mr) * mr * kc
    nblk = cld(m, mc)
    sh = _gpack_shared(T, nblk, blk)
    shp = pointer(sh)
    pc = 0
    while pc < k
        kce = min(kc, k - pc)
        b = wi - 1
        while b < nblk
            icb = b * mc
            _pack_A!(view(sh, (b * blk + 1):((b + 1) * blk)), A, icb, pc, min(mc, m - icb), kce, tA, alpha, mr)
            b += nw
        end
        _pool_barrier(p, nw) || return nothing
        jc = 0
        while jc < n
            nce = min(nc, n - jc)
            db || _pack_B!(Bp, B, pc, jc, kce, nce, tB, nr)
            _blocked_sweep!(
                b0first && iszero(pc), db, Cp0, App, Bpp, Bp0, Ap, A, jc, pc,
                m, nce, kce, mc, mr, nr, W, ldc, ldb, sz, tA, alpha, shp, blk
            )
            jc += nc
        end
        _pool_barrier(p, nw) || return nothing
        pc += kc
    end
    return nothing
end

# Blocked real GEMM (the optimized path). C must have unit column stride (pointer + vstore).
# Size the shared A-pack slot, with the SAME `mc`/`kc` formulas `_gemm_blocked!` uses three lines
# below — if those drift apart a worker writes past its block. The driver calls this inside the pool
# claim: `_ws_slot!` grows the pool vector, and growing it from a worker is a race on the vector.
@inline function _gpack_prefit!(::Type{T}, m::Int, k::Int) where {T <: BlasReal}
    W = _vwidth(T); mr = _MR * W
    kc = min(_KC, k)
    mc = _at_mc_kc(_HW, T, kc, mr, cld(m, mr) * mr)
    _gpack_shared(T, cld(m, mc), cld(mc, mr) * mr * kc)
    return nothing
end

# `nw`/`wi` say which of a threaded call's workers this is, so the `ic` blocks of each `pc` panel can
# be dealt out across them instead of every worker packing all of A. Both default to the serial call.
# `nw > 1` is a promise by the caller that all `nw` workers make this call with the same `m`, `k`
# and `alpha` and a nonempty column slice each; `_gemm_coop_nw` is where the pool's chunks keep it.
function _gemm_blocked!(
        tA::Bool, tB::Bool, m::Int, n::Int, k::Int,
        alpha::T, A, B, beta::T, C, nw::Int = 1, wi::Int = 1
    ) where {T <: BlasReal}
    (iszero(m) || iszero(n)) && return C   # no element of C exists; the block sizes below divide by n
    if iszero(alpha) || iszero(k)
        _scale_C!(C, m, n, beta)   # nothing to accumulate ⇒ C := βC (or 0)
        return C
    end
    b0first = iszero(beta)             # β=0 ⇒ overwrite on the first kc-block; no zeroing, no RMW read
    b0first || _scale_C!(C, m, n, beta)
    # op(B)=B with unit row-stride ⇒ read B direct in the microkernel (no B-pack, B is contiguous in k).
    db = !tB && _strided1(B)
    W = _vwidth(T); mr = _MR * W; nr = _NR
    # Cap block sizes by the actual problem so small GEMMs don't allocate/pack huge panels.
    kc = min(_KC, k)
    mc = _at_mc_kc(_HW, T, kc, mr, cld(m, mr) * mr)
    nc = _gemm_nc(n, nr)
    Ap, Bp = _gemm_scratch(T, cld(mc, mr) * mr * kc, db ? 0 : cld(nc, nr) * nr * kc)
    # `stride(B, 2)` only where B is read through a pointer: a B without strides (a `Symmetric`, a
    # view with a vector index) is packed element by element and has no leading dimension to ask for.
    ldc = stride(C, 2); ldb = db ? stride(B, 2) : 0; sz = sizeof(T)
    # `_EXPINT[12]` is the A/B arm: 1 sends every worker down the private per-worker pack instead, which
    # `Ap` is already sized for (one `mc`x`kc` block, independent of `nw`). `_EXPINT[13]` witnesses which
    # branch ran, because an A/B whose arm was never in the call graph produces a believable null.
    coop = nw > 1 && iszero(@inbounds _EXPINT[12])
    @inbounds _EXPINT[13] = coop ? 1 : 2
    GC.@preserve C Ap Bp B begin
        Cp0 = pointer(C); App = pointer(Ap); Bpp = pointer(Bp); Bp0 = db ? pointer(B) : Bpp
        if coop
            _gemm_blocked_coop!(
                b0first, db, Cp0, App, Bpp, Bp0, Ap, Bp, A, B,
                m, n, k, mc, kc, nc, mr, nr, W, ldc, ldb, tA, tB, alpha, nw, wi
            )
            return C
        end
        jc = 0
        while jc < n
            nce = min(nc, n - jc)
            pc = 0
            while pc < k
                kce = min(kc, k - pc)
                db || _pack_B!(Bp, B, pc, jc, kce, nce, tB, nr)
                _blocked_sweep!(
                    b0first && iszero(pc), db, Cp0, App, Bpp, Bp0, Ap, A, jc, pc,
                    m, nce, kce, mc, mr, nr, W, ldc, ldb, sz, tA, alpha
                )
                pc += kc
            end
            jc += nc
        end
    end
    return C
end

# ── Unpacked path for small matrices (BLASFEO-style size dispatch) ────────────────────────────
# For cache-resident matrices the O(n²) packing rivals the O(n³) compute, so we skip packing and run
# the register microkernel directly on column-major data: A's columns are contiguous (vector loads),
# B is strided scalar broadcasts. Requires tA='N' (transposed A would need strided loads). Reference:
# BLASFEO switches algorithms by matrix size (Frison et al., arXiv:1902.08115). See kb finding
# pureblas-gemm-performance.
# Use the unpacked path when max(m,n,k) ≤ this. The unpacked microkernel re-streams A directly from cache;
# it wins while the accumulator working set stays register-bound and loses once the blocked-direct-B path's
# contiguous reuse amortizes. DERIVED (req#8) from the register file via `_at_gemm_unpack_max` = 2·(nvreg−4)·W
# — a REGISTER-capacity criterion, not L2 residency (Zen4's crossover puts one operand at 1.6 MB ≫ L2, so
# L2-residency is falsified; see cpuinfo.jl). Reproduces Zen3 96 (measured unpk/blk tie-band 80–112) and
# Zen4/Zen5 448 (the validated literal, EXACT); overridable "gemm_unpack_max". ponytail: crude max() heuristic;
# a rectangular A (m·k fits but n huge) would also prefer unpacked — refine to an A-fits-registers test if
# skewed shapes matter. (n=128+ route to blocked-direct-B; measured Zen3 best=blk from ~128.)
# PDM: Derived — formula over detected consts: `_at_gemm_unpack_max(_HW)`
const _GEMM_UNPACK_MAX = @load_preference("gemm_unpack_max", _at_gemm_unpack_max(_HW))::Int
# `_EXPINT[2]` shifts the cut (its `_EXPINT[4]` witness was stripped once the campaign landed) — both
# default-inert. `_GEMM_UNPACK_MAX` is gemm's own unpacked/blocked crossover (2·(nvreg−4)·W = 448 on both
# AVX-512 boxes, 96 on AVX2), but the trsm/trmm side-R recursions hold m=n and split only k, so their
# off-diagonal sub-gemms are SKEWED — at n=449 the shape is 449×~224×~224 and this `max()` sends every one
# of them to the blocked path because ONE dim crossed. Suspected half of the 448 < n <= 480 gate cliff,
# which appears on exactly the two boxes where this constant is 448 and on neither where it is 96.
#
# A row extent below one full tile (`_GEMM_MR1_MAX` = the tile height) takes the unpacked path whatever
# n and k are: packing op(B) costs O(n·k) and each packed element is then used by fewer than a tile
# height of rows, so the pack is never amortized, while the unpacked kernel reads A (m×k, tiny) from
# cache. Measured on Zen4, one thread, β=0: 2×553×988 539 → 103 µs, 2×988×553 'T' 568 → 170 µs,
# and still ahead at m=12 and 16 (537 → 342, 338 → 328 µs); at m=24 the two routes tie.
@inline _use_unpacked(m, n, k) = m <= _GEMM_MR1_MAX || max(m, n, k) <= _GEMM_UNPACK_MAX + @inbounds(_EXPINT[2])

# Unpacked microkernel: full mr×nr tile, reading A (tA='N') and op(B) directly. alpha applied at
# store (C already beta-scaled). TB selects op(B); a compile-time Val so the address folds.
@generated function _microkernel_unpacked!(
        C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, ir::Int,
        B::Ptr{T}, ldb::Int, jr::Int, k::Int, alpha::T, beta::T,
        ::Val{MR}, ::Val{NR}, ::Val{TB}, ::Val{B0}
    ) where {T, MR, NR, TB, B0}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, A + ((ir + $((mi - 1) * W)) + p * lda) * $sz)))
    end
    for j in 1:NR
        baddr = TB ? :(B + ((jr + $(j - 1)) + p * ldb) * $sz) : :(B + (p + (jr + $(j - 1)) * ldb) * $sz)
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load($baddr))))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(k - 1)
                $inner
            end
        )
    )
    # store: C = alpha·acc (+ beta·C if beta≠0). beta folded here, so no separate scale-C pass; the
    # B0 (beta==0) path skips the C read entirely (and so ignores NaN in C, per BLAS).
    push!(body.args, :(av = $V(alpha)))
    B0 || push!(body.args, :(bv = $V(beta)))
    for j in 1:NR
        push!(body.args, :(colp = C + (ir + (jr + $(j - 1)) * ldc) * $sz))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            st = B0 ? :(vstore(av * $cs, q)) : :(vstore(muladd(bv, vload($V, q), av * $cs), q))
            push!(
                body.args, :(
                    let q = colp + $((mi - 1) * W * sz)
                        $st
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Masked-row kernel: partial rows (mre<mr), exactly NR valid columns (all in bounds). Full MR×NR
# register blocking (A reused across columns, B across rows), masking only the row loads/stores.
# Called with NR=_NR for the full-column partial-row case (concrete, common) and NR=nre for the
# partial-column strip (NR small; see the dispatch barrier below). Folds beta (B0 ⇒ beta=0).
# VW is the VECTOR WIDTH in elements: MR vectors of VW lanes cover MR·VW rows. Every steady-state caller
# passes the register width `_vwidth(T)`; the ≤VW row TAIL passes a narrower one (`_mrows_tail!` below),
# because a masked vector costs its full issue slot however few lanes are live. It is an explicit Val at
# every call site on purpose — a defaulting trampoline would be an abstract-`Val` forward, which is the
# `invoke ::Any` shape juliac --trim rejects.
@generated function _microkernel_unpacked_mrows!(
        C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, ir::Int,
        B::Ptr{T}, ldb::Int, jr::Int, k::Int, alpha::T, beta::T, mre::Int,
        ::Val{MR}, ::Val{NR}, ::Val{TB}, ::Val{B0}, ::Val{VW}
    ) where {T, MR, NR, TB, B0, VW}
    W = VW; sz = sizeof(T); V = Vec{W, T}
    body = quote end
    lanetuple = Expr(:tuple, (0:(W - 1))...)   # literal (0,1,…,W-1); @generated body must be pure
    push!(body.args, :(lanes = Vec{$W, Int}($lanetuple)))
    for mi in 1:MR
        push!(body.args, :($(Symbol(:msk, mi)) = (lanes + $((mi - 1) * W)) < mre))
    end
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, A + ((ir + $((mi - 1) * W)) + p * lda) * $sz, $(Symbol(:msk, mi)))))
    end
    for j in 1:NR
        baddr = TB ? :(B + ((jr + $(j - 1)) + p * ldb) * $sz) : :(B + (p + (jr + $(j - 1)) * ldb) * $sz)
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load($baddr))))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(k - 1)
                $inner
            end
        )
    )
    push!(body.args, :(av = $V(alpha)))
    B0 || push!(body.args, :(bv = $V(beta)))
    # A one-vector tile with β ≠ 0 reads every C column before storing any. When `ldc` is below the
    # vector's byte width the masked vector of column j+1 overlaps the masked store of column j in
    # address range only, and a load that follows such a store waits for it (~20 cycles per column,
    # 4.3 against 0.9 µs at m = 2, ldc = 2).
    # A taller tile cannot hold every column's C beside its accumulators, so it reads column j+1 before
    # storing column j: only adjacent columns overlap, as the masked last vector of j reaches past the
    # start of j+1 (m = 14, k = 8, n = 553: 6.8 against 3.6 µs with β = 0).
    oname(mi, j) = Symbol(:o_, mi, :_, j)
    cload(mi, j) = :($(oname(mi, j)) = vload($V, C + (ir + $((mi - 1) * W) + (jr + $(j - 1)) * ldc) * $sz, $(Symbol(:msk, mi))))
    if !B0
        for j in (MR == 1 ? (1:NR) : (1:1)), mi in 1:MR
            push!(body.args, cload(mi, j))
        end
    end
    for j in 1:NR
        if !B0 && MR > 1 && j < NR
            for mi in 1:MR
                push!(body.args, cload(mi, j + 1))
            end
        end
        push!(body.args, :(colp = C + (ir + (jr + $(j - 1)) * ldc) * $sz))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j); mk = Symbol(:msk, mi)
            st = B0 ? :(vstore(av * $cs, q, $mk)) : :(vstore(muladd(bv, $(oname(mi, j)), av * $cs), q, $mk))
            push!(
                body.args, :(
                    let q = colp + $((mi - 1) * W * sz)
                        $st
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# ONE ≤W-row tail block, dispatched at the narrowest ISSUE width that covers `mre`.
# The row tail computes a whole vector and masks the store, so `m = 50` (tail mre=2) and `m = 100`
# (tail mre=4) each pay a full W=8 vector for 2 and 4 live rows. Masking is not the cost — under
# AVX-512 it is free k-register predication — the ISSUE SLOT is: a 512-bit FMA on a double-pumped
# datapath occupies the FMA pipe twice, a 256-bit one occupies it once, for the same live rows. So the
# tail wants `_at_tail_vw` = the datapath width (cpuinfo.jl (f)), and nothing narrower.
# Two rungs is the whole ladder, not a truncation: below the datapath a vector cannot go faster than the
# path, and above it the register width is the only other legal size. Both are detected consts, so the
# branch const-folds — on Zen3/Zen5 `_at_tail_vw == _vwidth` and this compiles to the `else` arm alone.
@inline function _mrows_tail!(
        C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, ir::Int,
        B::Ptr{T}, ldb::Int, jr::Int, k::Int, alpha::T, beta::T, mre::Int,
        ::Val{NR}, ::Val{TB}, ::Val{B0}
    ) where {T, NR, TB, B0}
    if _at_tail_vw(_HW, T) < _vwidth(T) && mre <= _at_tail_vw(_HW, T)
        _microkernel_unpacked_mrows!(
            C, ldc, A, lda, ir, B, ldb, jr, k, alpha, beta,
            mre, Val(1), Val(NR), Val(TB), Val(B0), Val(_at_tail_vw(_HW, T))
        )
    else
        _microkernel_unpacked_mrows!(
            C, ldc, A, lda, ir, B, ldb, jr, k, alpha, beta,
            mre, Val(1), Val(NR), Val(TB), Val(B0), Val(_vwidth(T))
        )
    end
    return nothing
end

# A ragged multi-vector row block (`mre` not a multiple of W, more than one vector). When the rows past
# the first full vector fit in one datapath vector, they go to `_mrows_tail!` at that width instead of
# riding in a second full-width masked vector: on a double-pumped datapath the masked second vector
# costs a full register's issue slots for `mre - W` live rows (with it, m = 9 costs what m = 16 does). Two
# passes over B, each element still one chain over k with α at the store, so the bits match the
# one-pass kernel. Const-folds to the one-pass kernel where the datapath is the register width.
@inline function _mrows_ragged!(
        C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, ir::Int,
        B::Ptr{T}, ldb::Int, jr::Int, k::Int, alpha::T, beta::T, mre::Int,
        ::Val{NR}, ::Val{TB}, ::Val{B0}
    ) where {T, NR, TB, B0}
    W = _vwidth(T)
    if _at_tail_vw(_HW, T) < W && mre <= W + _at_tail_vw(_HW, T)
        _microkernel_unpacked!(C, ldc, A, lda, ir, B, ldb, jr, k, alpha, beta, Val(1), Val(NR), Val(TB), Val(B0))
        _mrows_tail!(C, ldc, A, lda, ir + W, B, ldb, jr, k, alpha, beta, mre - W, Val(NR), Val(TB), Val(B0))
    else
        _microkernel_unpacked_mrows!(
            C, ldc, A, lda, ir, B, ldb, jr, k, alpha, beta,
            mre, Val(_MR), Val(NR), Val(TB), Val(B0), Val(W)
        )
    end
    return nothing
end

# Partial-COLUMN strip (nre<nr): masked-row, vectorized, one k-loop per (row-vector, column) — less
# A-reuse than the full kernel, but concrete-typed (tB/b0 plain Bool) so NO dynamic dispatch, and it
# touches exactly nre columns (no wasted compute). Measured the best option for the thin n-remainder
# strip on small matrices: Val(nre) dispatch and clamp/guard both lost to dispatch cost / waste.
@inline function _microkernel_unpacked_edge!(
        C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, ir::Int,
        B::Ptr{T}, ldb::Int, jr::Int, k::Int, alpha::T, beta::T, mre::Int, nre::Int,
        tB::Bool, b0::Bool
    ) where {T}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    lanes = Vec{W, Int}(ntuple(i -> i - 1, Val(W)))
    av = V(alpha); bv = V(beta)
    @inbounds for j in 0:(nre - 1)
        for row0 in 0:W:(mre - 1)
            mask = (lanes + row0) < mre
            acc = zero(V)
            for p in 0:(k - 1)
                a = vload(V, A + ((ir + row0) + p * lda) * sz, mask)
                bsc = tB ? unsafe_load(B, (jr + j) + p * ldb + 1) : unsafe_load(B, p + (jr + j) * ldb + 1)
                acc = muladd(a, V(bsc), acc)
            end
            q = C + ((ir + row0) + (jr + j) * ldc) * sz
            res = av * acc
            if b0
                vstore(res, q, mask)
            else
                vstore(muladd(bv, vload(V, q, mask), res), q, mask)
            end
        end
    end
    return nothing
end

# One FULL nr-column block at column jrc: the ir loop with full/masked-row dispatch (concrete Vals).
@inline function _unpacked_cols_full!(
        Cp::Ptr{T}, ldc::Int, Ap::Ptr{T}, lda::Int, Bp::Ptr{T},
        ldb::Int, m::Int, jrc::Int, k::Int, alpha::T, beta::T, mr::Int,
        ::Val{TB}, ::Val{B0}
    ) where {T, TB, B0}
    W = _vwidth(T)
    ir = 0
    while ir < m
        mre = min(mr, m - ir)
        if mre == mr
            _microkernel_unpacked!(
                Cp, ldc, Ap, lda, ir, Bp, ldb, jrc, k, alpha, beta,
                Val(_MR), Val(_NR), Val(TB), Val(B0)
            )
        elseif mre == W
            # One full vector of rows: the unmasked kernel. A masked store costs about a cycle more
            # than a plain one on Zen4 (m = 8, k = 8, n = 552: 5882 against 5356 cycles).
            _microkernel_unpacked!(
                Cp, ldc, Ap, lda, ir, Bp, ldb, jrc, k, alpha, beta,
                Val(1), Val(_NR), Val(TB), Val(B0)
            )
        elseif cld(mre, W) == 1
            _mrows_tail!(
                Cp, ldc, Ap, lda, ir, Bp, ldb, jrc, k, alpha, beta,
                mre, Val(_NR), Val(TB), Val(B0)
            )
        else
            _mrows_ragged!(
                Cp, ldc, Ap, lda, ir, Bp, ldb, jrc, k, alpha, beta,
                mre, Val(_NR), Val(TB), Val(B0)
            )
        end
        ir += mr
    end
    return nothing
end

# Unpacked driver (tA='N'). TB and B0 (beta==0) are Vals so the microkernel specializes; resolved
# once at the boundary. beta is folded into the microkernel — no separate scale-C pass.
# Small-n unpacked driver with SINGLE-vector (W-row) tiles: below the full tile's row height (_MR·W) the
# matrix can't fill one full tile of rows, so its 16-acc setup doesn't amortize over short k. Same masked/
# edge kernels, Val(1) rows. DERIVED (req#8, was a bare 40): _at_gemm_mr·W → W=8=16 (measured: full tile now
# beats mr1 at n=32, 0.833→0.860). W=4→12: sweep-validate Zen3 (measured 40) or pin "gemm_mr1_max"=40 there.
# PDM: Derived — formula over detected consts: `_at_gemm_mr1_max(_HW)`
const _GEMM_MR1_MAX = @load_preference("gemm_mr1_max", _at_gemm_mr1_max(_HW))::Int
function _gemm_unpacked_mr1!(
        ::Val{TB}, ::Val{B0}, m::Int, n::Int, k::Int,
        alpha::T, A, B, beta::T, C
    ) where {T <: BlasReal, TB, B0}
    W = _vwidth(T); nr = _NR
    lda = stride(A, 2); ldb = stride(B, 2); ldc = stride(C, 2)
    # Preserve the parent arrays, not the (possibly SubArray) operands — GC.@preserve on a view forces
    # the otherwise-stack SubArray onto the heap to root it (64 B/call); pointers are computed anyway.
    parA = parent(A); parB = parent(B); parC = parent(C)
    GC.@preserve parA parB parC begin
        Ap = pointer(A); Bp = pointer(B); Cp = pointer(C)
        jr = 0
        while jr < n
            nre = min(nr, n - jr)
            ir = 0
            while ir < m
                mre = min(W, m - ir)
                if mre == W && nre == nr
                    _microkernel_unpacked!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                        Val(1), Val(_NR), Val(TB), Val(B0)
                    )
                elseif nre == nr
                    _mrows_tail!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                        mre, Val(_NR), Val(TB), Val(B0)
                    )
                else
                    _microkernel_unpacked_edge!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                        mre, nre, TB, B0
                    )
                end
                ir += W
            end
            jr += nr
        end
    end
    return C
end
# Tall split-reduction microkernel: MR row-blocks × NR cols, S independent partial accumulators per cell,
# summed at store — keeps MR·NR·S (=_ILP_TARGET) chains live from k=0 to cover the short-k fill the wide
# tile leaves exposed. Full COLUMN tile (NR cols in bounds); a partial row block is handled here under
# MASK, and a partial column tile goes to the edge kernel. Same store/beta folding as
# _microkernel_unpacked!. req#8; Zen4 n=32 0.85→1.07×.
# MASK=true computes a row block whose live row count `mre` is NOT a multiple of W: dead lanes load as
# zero, contribute zero to every chain, and are dropped at the store. A LIVE ROW THEREFORE SUMS k IN
# EXACTLY THE ORDER IT WOULD UNMASKED — same S chains, same fold — which is what lets the driver send
# every row block here regardless of alignment. That uniformity is a req#11 requirement, not a tidiness
# one: the block decomposition depends on how a caller split m, so a decomposition-dependent choice of
# kernel makes the result depend on the worker count.
#
# MASK=false emits no lane arithmetic at all, so the aligned path keeps the code it was measured with.
@generated function _microkernel_unpacked_split!(
        C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, ir::Int,
        B::Ptr{T}, ldb::Int, jr::Int, k::Int, alpha::T, beta::T, mre::Int,
        ::Val{MR}, ::Val{NR}, ::Val{S}, ::Val{TB}, ::Val{B0}, ::Val{MASK}
    ) where {T, MR, NR, S, TB, B0, MASK}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    if MASK
        lanetuple = Expr(:tuple, (0:(W - 1))...)   # literal; a @generated body must be pure
        push!(body.args, :(lanes = Vec{$W, Int}($lanetuple)))
        for mi in 1:MR
            push!(body.args, :($(Symbol(:msk, mi)) = (lanes + $((mi - 1) * W)) < mre))
        end
    end
    for mi in 1:MR, j in 1:NR, s in 0:(S - 1)
        push!(body.args, :($(Symbol(:c, mi, :_, j, :_, s)) = zero($V)))
    end
    step = (pex, s) -> begin
        q = quote end
        for mi in 1:MR
            addr = :(A + ((ir + $((mi - 1) * W)) + $pex * lda) * $sz)
            ld = MASK ? :(vload($V, $addr, $(Symbol(:msk, mi)))) : :(vload($V, $addr))
            push!(q.args, :($(Symbol(:a, mi)) = $ld))
        end
        for j in 1:NR
            baddr = TB ? :(B + ((jr + $(j - 1)) + $pex * ldb) * $sz) : :(B + ($pex + (jr + $(j - 1)) * ldb) * $sz)
            push!(q.args, :($(Symbol(:b, j)) = $V(unsafe_load($baddr))))
            for mi in 1:MR
                cs = Symbol(:c, mi, :_, j, :_, s)
                push!(q.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
            end
        end
        q
    end
    steps = [step(:(p + $s), s) for s in 0:(S - 1)]
    push!(
        body.args, quote
            p = 0
            while p + $S <= k
                $(steps...); p += $S
            end   # S independent chains per cell
            while p < k
                $(step(:p, 0)); p += 1
            end       # k-remainder into chain 0
        end
    )
    push!(body.args, :(av = $V(alpha)))
    B0 || push!(body.args, :(bv = $V(beta)))
    for j in 1:NR
        push!(body.args, :(colp = C + (ir + (jr + $(j - 1)) * ldc) * $sz))
        for mi in 1:MR
            red = Symbol(:c, mi, :_, j, :_, 0)
            for s in 1:(S - 1)
                red = :($red + $(Symbol(:c, mi, :_, j, :_, s)))
            end
            mk = Symbol(:msk, mi)
            st = if MASK
                B0 ? :(vstore(av * $red, q, $mk)) :
                    :(vstore(muladd(bv, vload($V, q, $mk), av * $red), q, $mk))
            else
                B0 ? :(vstore(av * $red, q)) : :(vstore(muladd(bv, vload($V, q), av * $red), q))
            end
            push!(
                body.args, :(
                    let q = colp + $((mi - 1) * W * sz)
                        $st
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Vector-row dispatch for the split kernel: `vt` is a runtime count, `Val(MR)` a compile-time tile
# height, and both the aligned and the masked driver branches need the same fan-out.
#
# THE ARMS ENUMERATE 1:_SMR AND THE `else` THROWS, because `_SMR` is NOT a hardware quantity:
# `_at_gemm_split_mr` ignores its `hw` argument and reduces to `(_ILP_TARGET ÷ _GEMM_SPLIT_S) ÷ _SNR`,
# so it is 4 only while `_GEMM_SPLIT_S` is 2 — and that const is tier-Literal and marked tunable. Under
# S=1 it becomes 8 and a `vt` of 5..8 would otherwise fall to the widest arm and compute 3 vector rows
# of up to 8, silently writing a short tile. A cold compare per row block is the right price for that.
@inline function _split_rowtile!(
        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha::T, beta::T, mre::Int, vt::Int,
        ::Val{MASK}, ::Val{TB}, ::Val{B0}
    ) where {T, MASK, TB, B0}
    if vt == _SMR
        _microkernel_unpacked_split!(
            Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta, mre,
            Val(_SMR), Val(_SNR), Val(_GEMM_SPLIT_S), Val(TB), Val(B0), Val(MASK)
        )
    elseif vt == 1
        _microkernel_unpacked_split!(
            Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta, mre,
            Val(1), Val(_SNR), Val(_GEMM_SPLIT_S), Val(TB), Val(B0), Val(MASK)
        )
    elseif vt == 2
        _microkernel_unpacked_split!(
            Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta, mre,
            Val(2), Val(_SNR), Val(_GEMM_SPLIT_S), Val(TB), Val(B0), Val(MASK)
        )
    elseif vt == 3
        _microkernel_unpacked_split!(
            Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta, mre,
            Val(3), Val(_SNR), Val(_GEMM_SPLIT_S), Val(TB), Val(B0), Val(MASK)
        )
    else
        _throw_split_rowtile(vt, _SMR)
    end
    return nothing
end
# `lazy"…"` keeps the interpolation out of the trim-verified call graph (see core.jl).
@noinline _throw_split_rowtile(vt::Int, smr::Int) =
    throw(ArgumentError(lazy"split row tile vt=$vt outside 1:$smr; _GEMM_SPLIT_S does not match this cascade"))

# Small-n split driver (wide AVX-512 only — caller gates on _SPLIT_OK). EVERY row block under a full
# column tile goes through the split kernel, W-aligned or not — the aligned ones unmasked, the ragged
# tail masked. Column remainder → edge strip.
#
# THE ROW BLOCKS MUST NOT DISAGREE ON KERNEL, and that is a correctness constraint before it is a
# performance one. A block's row count depends on the extent the CALLER holds, and the two carvings do
# not nest: `_trsm_rchunk` bands side-R rows in `_MR * W` while this driver tiles in `_SMR * W`, two
# different multipliers, so a band boundary can fall inside one of this driver's tiles. Worked at
# `_MR * W` = 16 and `_SMR * W` = 32: m=41 is 32+9 unsplit and 16, 25 banded, which places the same
# rows in an aligned block one way and a ragged block the other. BOTH PRODUCTS ARE HARDWARE-DERIVED
# and smaller on a narrower vector — at W = 2 they are 4 and 8 — so read them from the constants and
# treat the arithmetic above as one instance rather than the figures.
# Every block therefore takes THIS one kernel with `_GEMM_SPLIT_S` chains,
# masked when ragged; a kernel chosen per block from its own width sums k in an order that follows the
# worker count (req#11). No route token can reach that choice — the deciding extent is a block's own
# width inside an already-entered kernel.
function _gemm_unpacked_split!(
        ::Val{TB}, ::Val{B0}, m::Int, n::Int, k::Int,
        alpha::T, A, B, beta::T, C
    ) where {T <: BlasReal, TB, B0}
    W = _vwidth(T); mr = _SMR * W; nr = _SNR
    lda = stride(A, 2); ldb = stride(B, 2); ldc = stride(C, 2)
    parA = parent(A); parB = parent(B); parC = parent(C)
    GC.@preserve parA parB parC begin
        Ap = pointer(A); Bp = pointer(B); Cp = pointer(C)
        jr = 0
        while jr < n
            nre = min(nr, n - jr)
            ir = 0
            while ir < m
                mre = min(mr, m - ir)
                if nre == nr && rem(mre, W) == 0
                    # W-aligned rows: no lane arithmetic, which keeps this the code the split cap was
                    # measured with. `vr = mre/W` row-blocks preserves the split's B-reuse for a short
                    # block — mrows(NR=_SNR) would lose it.
                    _split_rowtile!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                        mre, div(mre, W), Val(false), Val(TB), Val(B0)
                    )
                elseif nre == nr
                    # RAGGED rows, same kernel as above with the last vector masked. `cld(mre, W)`, not
                    # `_SMR`: the tile must cover the live rows and no more, or a 4-live-row tail
                    # computes all _SMR·W = 32.
                    #
                    # AN "EXACT COVER" — whole vectors through this kernel plus a separate
                    # datapath-width tail call — is excluded by req#11, not merely by speed: a second
                    # tail kernel is a second k-summation order, which is the disagreement the note
                    # above this function exists to prevent.
                    _split_rowtile!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                        mre, cld(mre, W), Val(true), Val(TB), Val(B0)
                    )
                else
                    _microkernel_unpacked_edge!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                        mre, nre, TB, B0
                    )
                end
                ir += mr
            end
            jr += nr
        end
    end
    return C
end

# `nroute` IS THE WHOLE PROBLEM'S COLUMN COUNT, and the two predicates below are why it has to reach
# this far down. Both select an ALGORITHM, not a block size, so a caller holding a COLUMN BAND of a
# larger problem — a trsm worker, whose leaves call this — takes a different kernel from the one the
# unsplit call takes, and the two return different bits.
#
# Measured: threaded `trsm` inside `getrf` failed thread-count invariance at exactly the band widths
# that land on 64, which is `_gemm_split_max()`. Bands of 320 and 152 agreed; bands of 64 did not.
# `_gemm_core!` already carried the token for `_use_unpacked`; it stopped one layer above here.
function _gemm_unpacked!(
        ::Val{TB}, ::Val{B0}, m::Int, n::Int, k::Int,
        alpha::T, A, B, beta::T, C, rt::NTuple{3, Int} = _RT_NONE
    ) where {T <: BlasReal, TB, B0}
    # ALL THREE AXES, because the split predicate below reads two of them. A caller that divided a
    # dimension passes the undivided extents; `_RT_NONE` means its own are the whole problem.
    mrt = _rt_m(rt, m); nrt = _rt_n(rt, n); krt = _rt_k(rt, k)
    if iszero(alpha) || k == 0
        _scale_C!(C, m, n, beta)   # C := beta·C (or 0); no contraction to do
        return C
    end
    if max(m, nrt, k) <= _GEMM_MR1_MAX
        return _gemm_unpacked_mr1!(Val(TB), Val(B0), m, n, k, alpha, A, B, beta, C)
    end
    # Short-k split path: small-n window where the wide tile under-fills (needs ≥1 full tall row-tile so the
    # split kernel actually fires; else the NR=2 remainder loses B-reuse to the wide NR). Const-folds off on AVX2.
    # `_gemm_split_max()` (not the bare const) so the cap is runtime-forceable via
    # PUREBLAS_FORCE_gemm_split_max. Its own derivation note says "fleet-validate before trusting", and
    # that could not be done at all while the value was a load-time const: an env A/B ran three
    # identical builds and the witness printed 48 every time. The accessor reads one const-resolved Ref
    # (the GKH-owned shape, not a keyed lookup) and const-folds to the derived value when unforced.
    # BOTH TESTS READ THE TOKEN, not the local extents, and the `>=` one is why that matters: it is a
    # FLOOR on rows, so a row-split caller whose bands straddle `_SMR * _vwidth(T)` would admit the
    # split kernel for the wide band and decline it for the narrow one. Those two arms do not agree
    # bit for bit, so the call's result would depend on the worker count (req#11).
    if _SPLIT_OK && mrt >= _SMR * _vwidth(T) && max(mrt, nrt, krt) <= _gemm_split_max()
        return _gemm_unpacked_split!(Val(TB), Val(B0), m, n, k, alpha, A, B, beta, C)
    end
    W = _vwidth(T); mr = _MR * W; nr = _NR
    lda = stride(A, 2); ldb = stride(B, 2); ldc = stride(C, 2)
    parA = parent(A); parB = parent(B); parC = parent(C)   # preserve parents, not view wrappers (no box)
    GC.@preserve parA parB parC begin
        Ap = pointer(A); Bp = pointer(B); Cp = pointer(C)
        if B0 && n >= nr
            # β=0 path: walk full nr-column blocks; handle the column remainder by whichever is
            # cheaper. Large remainder (≥nr/2): OVERLAP — a full nr-block at n-nr overlapping inward
            # (≤nr/2 cols recomputed, overwrite is idempotent for β=0). Small remainder (<nr/2, e.g.
            # n mod nr == 1): the per-column edge (exact nre columns, no overlap waste). Rows use the
            # masked-row kernel throughout (no waste). β=0 only (overlap can't double-apply β).
            jr = 0
            while jr + nr <= n
                _unpacked_cols_full!(Cp, ldc, Ap, lda, Bp, ldb, m, jr, k, alpha, beta, mr, Val(TB), Val(B0))
                jr += nr
            end
            nre = n - jr
            if nre > 0
                if 2 * nre >= nr   # large remainder → overlap a full block at n-nr
                    _unpacked_cols_full!(Cp, ldc, Ap, lda, Bp, ldb, m, n - nr, k, alpha, beta, mr, Val(TB), Val(B0))
                else               # small remainder → exact per-column edge strip
                    ir = 0
                    while ir < m
                        mre = min(mr, m - ir)
                        _microkernel_unpacked_edge!(
                            Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                            mre, nre, TB, B0
                        )
                        ir += mr
                    end
                end
            end
        else
            # β≠0, or m<mr / n<nr: masked path (full / masked-rows / per-column edge).
            jr = 0
            while jr < n
                nre = min(nr, n - jr)
                ir = 0
                while ir < m
                    mre = min(mr, m - ir)
                    nv1 = cld(mre, W) == 1   # ≤1 live row-vector → concrete Val(1), else Val(_MR)
                    if mre == mr && nre == nr        # full tile — no masks
                        _microkernel_unpacked!(
                            Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                            Val(_MR), Val(_NR), Val(TB), Val(B0)
                        )
                    elseif nre == nr && rem(mre, W) == 0   # W-aligned partial rows → clean clipped kernel
                        # the unpacked kernel reads A directly, so a smaller Val(vr) reads exactly the mre
                        # live rows — no mask, no wasted vector (mirrors the packed clip; closes the same
                        # misaligned-m penalty on the n≤_GEMM_UNPACK_MAX path, e.g. trsm off-diagonals).
                        vr = div(mre, W)
                        if vr == 1
                            _microkernel_unpacked!(
                                Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                                Val(1), Val(_NR), Val(TB), Val(B0)
                            )
                        elseif vr == 2
                            _microkernel_unpacked!(
                                Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                                Val(2), Val(_NR), Val(TB), Val(B0)
                            )
                        else
                            _microkernel_unpacked_mrows!(
                                Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                                mre, Val(_MR), Val(_NR), Val(TB), Val(B0), Val(_vwidth(T))
                            )
                        end
                    elseif nre == nr                 # truly-partial rows (mre % W ≠ 0) → masked
                        if nv1
                            _mrows_tail!(
                                Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                                mre, Val(_NR), Val(TB), Val(B0)
                            )
                        else
                            _mrows_ragged!(
                                Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                                mre, Val(_NR), Val(TB), Val(B0)
                            )
                        end
                    else                             # partial-column strip
                        _microkernel_unpacked_edge!(
                            Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alpha, beta,
                            mre, nre, TB, B0
                        )
                    end
                    ir += mr
                end
                jr += nr
            end
        end
    end
    return C
end

# Generic GEMM (complex, Dual, non-contiguous C). Correct and AD-traceable; not blocked.
function _gemm_generic!(
        tA::Bool, tB::Bool, cA::Bool, cB::Bool, m::Int, n::Int, k::Int,
        alpha, A, B, beta, C
    )
    Tc = eltype(C)
    # `_exactzero`, not `iszero`: a dual α or β with zero value and a nonzero partial still carries a
    # derivative term (α_p·A·B, β_p·C), and `iszero` on a dual may compare the value alone.
    b0 = _exactzero(beta)
    @inbounds for j in 1:n, i in 1:m
        C[i, j] = b0 ? zero(Tc) : beta * C[i, j]
    end
    _exactzero(alpha) && return C
    @inbounds for j in 1:n
        for p in 1:k
            bpj = tB ? (cB ? conj(B[j, p]) : B[j, p]) : B[p, j]
            ab = alpha * bpj
            for i in 1:m
                aip = tA ? (cA ? conj(A[p, i]) : A[p, i]) : A[i, p]
                C[i, j] = muladd(aip, ab, C[i, j])
            end
        end
    end
    return C
end

# ── Complex blocked GEMM (split-pack SIMD) ───────────────────────────────────────────────────
# The complex path was scalar (routed to _gemm_generic!). This is the SIMD version, portable
# Vec{W,T} over the REAL type T (W = real lanes). Design (memory openblas-complex-simd-design):
#   * SPLIT pack: the packer de-interleaves op(A)/op(B) ONCE into a real panel + an imag panel
#     ([Ar…][Ai…]); the k-loop is then straight-line real FMA — no per-iter deinterleave shuffle.
#   * One complex MAC = 4 real FMAs on real accumulators Cr,Ci.
#   * conj(op) is compile-time SIGNS SA,SB ∈ {±1} (transX=='C' ⇒ −1) — ONE kernel, no data negate.
#   * alpha (complex) applied at store; C pre-scaled by beta once (kc-blocked accumulation).
# Complex is ~2× flops/byte of real → compute-bound; gating is FMA-port saturation, not bandwidth.
# 2 accumulators/tile ⇒ HALVE the real tile dims for register pressure (_CMR/_CNR, overridable).
# Register budget per tile: 2·CMR·CNR (Cr,Ci accs) + 2·CMR (ar,ai) + 2 (br,bi) ≤ (vector registers).
# W=8 AVX-512 (32 regs): 2×4 = 16 accs (Zen4/5). W=4 AVX2 (16 ymm): 1×6 = 12 accs + 2 + 2 = 16, an
# EXACT fit — Zen3-swept 2026-07-02 (CNR=6 beat 4 at large n: more independent chains saturate the
# FMA ports; CMR=2 or CNR=8 spill AVX2 and tank to ~0.5–0.67). Same 12-acc AVX2 lesson as real gemm.
# PDM: Derived — formula over detected consts: `_W64 == 4 ? 1 : 2`
const _CMR = @load_preference("cgemm_mr", _W64 == 4 ? 1 : 2)::Int
# PDM: Derived — formula over detected consts: `_W64 == 4 ? 6 : 4`
const _CNR = @load_preference("cgemm_nr", _W64 == 4 ? 6 : 4)::Int
# Narrower nr for mid-small n: nr=6 doesn't divide most n → the last column-panel wastes compute on
# masked (padded) columns. nr=4 divides 8,16,20,24,28,32,40,48,64 cleanly → no column masking; it trades
# ~2 accumulator chains (worse large-n) for no-waste (better mid-small). W=4/AVX2 only (Zen3-swept:
# nr=4 lifts n=20 0.71→0.79, n=32 0.78→0.86); on W=8 mid-small is the unpacked path's job → _CNR_SMALL
# == _CNR makes the size branch a no-op. Crossover ≈ n=64.
# PDM: Derived — formula over detected consts: `_W64 == 4 ? 4 : _CNR`
const _CNR_SMALL = @load_preference("cgemm_nr_small", _W64 == 4 ? 4 : _CNR)::Int
# PDM: Derived — formula over detected consts: `_W64 == 4 ? 64 : 0`
const _CGEMM_NRSMALL_MAX = @load_preference("cgemm_nrsmall_max", _W64 == 4 ? 64 : 0)::Int
# req#8: complex contraction block — the SPLIT of real _KC (BLIS stores kc per datatype). Complex B
# micropanel is kc·nr·sizeof(ComplexF64) ≤ ½·L1; key on max(_CNR,_CNR_SMALL) so the small-nr branch
# under-fills L1 (never overflows). Reproduces Zen4 256 (old _KC, complex path bit-identical); Zen3 168,
# Zen5 384. Used at the complex-packed sites (_gemm_cmplx_impl!, _trgemm_cmplx_packed*, _hemm_packed_L!).
# PDM: Derived — formula over detected consts: `_l1_block(_HW, ComplexF64, max(_CNR, _CNR_SMALL`
const _CKC = @load_preference("cgemm_kc", _l1_block(_HW, ComplexF64, max(_CNR, _CNR_SMALL)))::Int
# Small-n cutoff: below this the blocked machinery (pack + interleave-store) loses to the plain scalar
# triple loop. Width-adaptive default, Preferences-overridable (measured per machine).
# PDM: Literal — tiny-n bypass for complex gemm. | tune: candidate
const _CGEMM_TINY = @load_preference("cgemm_tiny", 6)::Int
@inline _fh_cgemm_tiny() = (f = _FKR_cgemm_tiny[]; f >= 0 ? f : _CGEMM_TINY)
# _CGEMM_TINY < max(m,n,k) ≤ this (and tA='N'): the UNPACKED tiny-n path. W=8: unpacked (skip pack,
# free MR) beats blocked broadly on Zen4/32-reg → 192. W=4/AVX2: unpacked's per-panel re-deinterleave
# loses to the vectorized-pack blocked path by n≈16, and the CNR=6 tile + deinterleave temp spill, so
# only the tiniest n win → 12. Above this, blocked (with vectorized packs). Zen3-swept 2026-07-02.
# AVX2: the unpacked direct-read complex kernel BEATS the blocked path through n≈40 (measured Zen3:
# n=16 1.20 vs 1.00, n=24 1.06 vs 0.94, n=32 0.99 vs 0.94, n=40 0.99 vs 0.97) — no pack/scratch overhead
# while A·B still fit L1. It collapses at n=48 (0.68, no cache blocking), but 3M (_CGEMM_3M_MIN=48) owns
# n≥48, so 40 is a clean handoff (41-47 → blocked ~0.97, ungated). Was 12 (far too conservative). This
# also lifts the small-n rank/hemm/symm ops that route through _gemm_core!. AVX-512 unchanged.
# PDM: Derived — formula over detected consts: `_W64 == 4 ? 40 : 192`
const _CGEMM_UNPACK_MAX = @load_preference("cgemm_unpack_max", _W64 == 4 ? 40 : 192)::Int

# Karatsuba 3M route for complex GEMM (see _gemm_3m!): 3 real gemms on split re/im, 25% fewer flops on
# the gating real kernel. BEATS OB at mid-n on AVX2 where the 4-FMA complex kernel is latency-bound
# (measured: 64×128×64 1.5×, 128³ 1.06×, 160³ 1.28×). Windowed to the range where 3M's split/combine
# overhead is amortized; below _CGEMM_3M_MIN the blocked/unpacked paths win.
#
# WIDTH-INDEPENDENT (req#8). This defaulted to `_W64 == 4` — a datapath-gated literal, i.e. an
# unconverted knob, and its own comment said AVX-512 was "untested", NOT falsified. The kb listed
# "3M on AVX512" under `## Next algorithmic levers (unbuilt)` and predicted the outcome:
# "likely wins there too via the flop cut, since AVX512 complex is throughput- not latency-bound"
# (kb/findings/pureblas-strassen-3m-gemm.md:22,62). It does.
#
# There is no residency or latency criterion that would make this width-dependent: the 25% flop cut is
# ALGEBRAIC, and the split/combine cost is O(n²) against O(n²·k) of product, which is exactly what the
# MIN/MAX/KMIN window already bounds. So the width test was an artefact of only ever having measured
# W=4, and removing it DELETES a datapath-gated literal rather than adding a knob.
# Measured on Zen4 (W=8, freq-locked, in-process ABBA, 3m/base — bench/probes/sk2_*.jl):
#     n        32*     64      128     256     512     1024    2048    4096*
#     zgemm    0.999   0.872   0.797   0.787   0.818   0.801   0.800   1.002
# (* = window-edge CONTROLS, outside MIN=48 / MAX=2048; both tie with relerr exactly 0, which is what
# proves the arm was live — 3M re-associates, so an engaged arm CANNOT be bit-identical.)
# Rank-k gains 15-23% on the same box (bench/probes/sk1_3m_avx512.jl); W=4 is unchanged — it already
# ran 3M, which makes Zen3 the control for this change.
# NOTE Zen5 is also W=8 and inherits this by formula, but is OFFLINE and therefore UNVALIDATED; the
# `_EXP12`/`_EXP11` arms below are kept INVERTED (set true to DISABLE) so the old path stays A/B-able
# in-process when it returns.
# PDM: Literal — lower edge of the 3M window on max(m,n,k). | tune: candidate
const _CGEMM_3M_MIN = @load_preference("cgemm_3m_min", 48)::Int    # max(m,n,k) ≥ this
@inline _fh_cgemm_3m_min() = (f = _FKR_cgemm_3m_min[]; f >= 0 ? f : _CGEMM_3M_MIN)
# PDM: Literal — upper edge of the 3M window; above it the extra passes cost more than the flop cut. | tune: candidate
const _CGEMM_3M_MAX = @load_preference("cgemm_3m_max", 2048)::Int  # max(m,n,k) ≤ this
@inline _fh_cgemm_3m_max() = (f = _FKR_cgemm_3m_max[]; f >= 0 ? f : _CGEMM_3M_MAX)
# PDM: Literal — 3M needs min(m,n,k) >= this or the Karatsuba overhead dominates a thin gemm. | tune: candidate
const _CGEMM_3M_KMIN = @load_preference("cgemm_3m_kmin", 16)::Int  # min(m,n,k) ≥ this (thin gemms: overhead dominates)
@inline _fh_cgemm_3m_kmin() = (f = _FKR_cgemm_3m_kmin[]; f >= 0 ? f : _CGEMM_3M_KMIN)

# Strassen-Winograd for REAL gemm (see _gemm_strassen!): recursive 2×2 blocking, 7 half-size products
# instead of 8 (~14% fewer flops/level, compounding), each running the gating classical kernel as base.
# Beats OB at large n where classical is at the FMA roofline (measured AVX2: 2-level 1.20× at n=2048,
# 1.26× at 4096). Split while min(m,n,k) ≥ _STRASSEN_MIN (base stays ≥ ~min/2), capped at _MAXDEPTH.
# NN + real α/β only (trans/complex fall back). Default ON for W=4/8 (real gemm is throughput-bound on
# both AVX2 and AVX-512 — Strassen's flop cut is ISA-independent); per-box threshold via Preferences.
# PDM: Derived — on exactly the detected vector widths (`_W64` 4 or 8) whose packing path implements Strassen; the flop cut itself is ISA-independent. | tune: n/a
const _STRASSEN = @load_preference("strassen", _W64 == 4 || _W64 == 8)::Bool
# GATE-VALIDATED 2026-08-22, and the candidate 512 was REJECTED. Controlled A/B, both arms forced (so
# neither could write the cache), back-to-back in one methodology, freq-locked, `arms=pb`:
#
#   n        512/1024 Zen4     512/1024 Zen3
#   512        1.0573            1.0064
#   1024       1.0107            0.9961
#   2048       1.0227            1.0026
#   4096       1.0067            1.0015
#   CONTROL    1.0218 (n=32)     1.0214 (n=8)   <- strassen_min CANNOT affect these sizes
#
# The control cell is the whole reading. `strassen_min` is not consulted at n=8/32 — Strassen is nowhere
# near enabled — so its ~2% "gain" IS the single-run noise floor. Against that floor only Zen4 n=512
# (+5.7%) survives, and that is exactly the one cell where lowering the threshold turns Strassen ON.
# Zen3 shows nothing anywhere. The gate aggregate moved 0.965->0.962 (Zen4) and 0.978->0.980 (Zen3):
# no change either way.
#
# REJECTED because the cost/benefit does not clear the bar: one µarch, one size, on an op with ZERO gate
# misses fleet-wide (so this buys margin, not a rescue), with Zen5 unmeasured — and [[152]] is the
# standing precedent that a 3M-family threshold INVERTED on AVX-512 and lost 21-29%. Shipping a
# Zen4-shaped default into an unmeasured Zen5 is how that regression happened.
# AND IT DOES NOT REPRODUCE. A second correctness-checked probe run on the SAME box (Zen4, same
# probe, same shapes, hours apart) read n=512 -> 1.0022 and n=1024/n=2048 -> best = SHIPPED (1.0000),
# against the first run's 1.0230 / 1.0235. Same silicon, opposite verdict: the "+2.3%" was run-to-run
# variation, not an effect. Two runs disagreeing on one box is worth more than either run alone, and it
# is why a single sweep must never move a default.
# Revisit only with a Zen5 arm AND a repeat that reproduces; if 512 wins there too, the honest form is a
# µarch-keyed derivation, not a flat literal.
# PDM: Literal — split while min(m,n,k) >= this; the base stays >= ~min/2. | tune: none
const _STRASSEN_MIN = @load_preference("strassen_min", _at_strassen_min(_HW))::Int      # split while min(m,n,k) ≥ this
@inline _fh_strassen_min() = (f = _FKR_strassen_min[]; f >= 0 ? f : _STRASSEN_MIN)
# THE SECOND HALF OF A TWO-SIDED CONSTRAINT, not a duplicate of `strassen_min` — and the reason it is
# not derivable was measured 2026-09-14, so this is no longer a bare literal.
#
# `_strassen_depth` splits while the PARENT is >= `strassen_min`, which bounds the base from below at
# ~min/2 but says nothing about how many LEVELS that takes. The two are independent because the measured
# optimum tracks BOTH and they disagree: at n=512 the fleet wants base 128 (two levels), at n=1024 it
# wants base 256 (also two levels). A single base-size floor cannot accept base 128 at one n and reject
# it at another, so "replace both knobs with one base-size rule" — which is what the design comment
# above reads as promising — is not expressible. Measured, forced depth, 2 runs averaged, locked:
#
#   preferred depth   512 -> 2      1024 -> 2     2048 -> 3     3072 -> 4     4096 -> 3/4 (flat)
#   base there        128           256           256           192           256
#   n=512  base 256 vs 128   Zen4 -0.8% (INSIDE its own 0.93% spread)   Zen3 +1.0% (spread 0.14%)
#   n=1024 base 256 vs 128   Zen4 -0.26%                               Zen3 -0.85%
#
# AND IT IS NOT PREDICTABLE FROM A DETECTED CONST. The residency candidate `B <= sqrt(L2/(3*sizeof(T)))`
# gives 209 on Zen4 and reproduces its n=2048/3072 optima — then FAILS on Zen5, which has the SAME 1 MB
# L2 and reads -0.0% where Zen4 reads +2.5%. A model that mispredicts a box we own is the PDM ladder's
# own tell for Measure, not Derive.
#
# VALUE NOT MOVED, deliberately. Raising to 4 is Zen4-positive (n=3072 -3.4%, reproduced 3x) and
# Zen3-negative (+0.79% at n=2048, +0.21% at 4096, on a box whose gemm@512 gates at 1.02) with Zen5
# unmeasured — the exact profile the `strassen_min = 512` candidate above was rejected on, and rejected
# correctly. n=2048 cannot adjudicate it either way: the same knob on the same code measured +2.4%,
# +2.6% and -3.07% in three sessions (see the noise note on `_STRASSEN_NOPAD` below, corrected there).
#
# WHY A DEPTH CAP EXISTS AT ALL, which the old "deeper trades flops for pack/add traffic" did not say:
# Winograd's error constant grows with LEVEL. Measured (`bench/probes/strassen_accuracy_depth.jl`,
# max relative error in units of eps(T), classical = depth 0):
#
#   depth        0      1      2      3      4
#   Float64   4.44   9.54  30.97  97.21 164.26   (n=2048)   ~3x per level
#   Float32   2.77  11.92  29.04  87.73 160.77   (n=2048)   the SAME, in eps(T) units
#
# Type-INDEPENDENT once expressed in eps(T), so the cap is correctly a flat number and must NOT be
# scaled by the mantissa — a plausible-sounding derivation that this table falsifies.
# VALUE 3 -> 4 (2026-09-14), and only because `_STRASSEN_BASE` below now governs the depth. With the
# base floor in place the cap is no longer what stops the recursion at any measured size EXCEPT n=3072
# and n=4096, where a cap of 3 blocks the base rule from reaching its own answer:
#
#   n=3072  base rule wants depth 4 (base 192); cap 3 forces base 384 -> Zen4 3.8% SLOWER, Zen3 0.3%
#   n=4096  base rule wants depth 4 (base 256); cap 3 forces base 512
#
# So 3 is not a cap on this knob's own criterion any more, it is an override of the other knob's. 4 is
# the largest depth the fleet table measured, and the cap is deliberately NOT raised further: depth 5
# first occurs at n >= 6144, which is outside the gate ladder and unmeasured. n=6144/8192 do move
# (base 768 -> 384, 1024 -> 512) in the direction every measured cell supports — smaller base wins down
# to 192 — but that is inference, not measurement, and it is why the cap stays at 4 rather than going.
#
# The accuracy budget still binds at 4, comfortably: ~3x error per level puts depth 4 at ~165-206 eps(T)
# relative (table above), against ~4 eps for classical. For a BLAS-3 op that is not a correctness
# concern, and the cap would have to reach ~7 before it became one.
# PDM: Literal — accuracy budget (~3x error per level, type-independent); the performance side is
# Measure and falsified above, so this bounds the BASE rule rather than competing with it.
# req8-ok: fleet tables above, two derivations falsified, raised to the largest MEASURED depth
const _STRASSEN_MAXDEPTH = @load_preference("strassen_maxdepth", 4)::Int
@inline _fh_strassen_maxdepth() = (f = _FKR_strassen_maxdepth[]; f >= 0 ? f : _STRASSEN_MAXDEPTH)
# Prefer spending LESS Strassen depth over PADDING an odd dimension — see `_gemm_strassen!` for the
# branch. Padding costs three extra O(n^2) DRAM passes (two `fill!`s, two operand copies, a copy-back)
# plus three scratch slots; reducing depth costs flops. Which wins is a shape question, and it was
# measured rather than argued.
#
# ⚠ STALE AS WRITTEN, corrected 2026-09-14: this described `_at_strassen_min` as
# `_datapath_bytes(hw) >= 64 ? 256 : 1024`, and that predicate no longer exists — it was falsified and
# replaced by `@inline _at_strassen_min(hw) = 256` (cpuinfo.jl:517), flat on the whole fleet. So
# `strassen_min` is 256 EVERYWHERE, including Zen4 and Zen3, and the "only reachable on native AVX-512"
# conclusion below does not follow from it. Verified on Zen4 (datapath 32): the running
# value is 256, not 1024. Whether the pad arm is actually reached off AVX-512 is now an open question,
# not a settled no-op — the gate table below was measured on Zen5 and still stands on its own terms.
#
# GATE-MEASURED on Zen5, freq-locked, ABBA, pb-vs-pb (reference arm cancels):
#     op    n=2100 t(nopad)/t(pad)   gate now -> projected
#     trmm      0.782                 0.841 -> 1.076   RED -> PASS
#     trsm      0.787                 0.871 -> 1.107   RED -> PASS
#     gemm      1.030                 1.186 -> 1.152   still passes (the one real cost)
# gemm at every OTHER size reads 0.999-1.009 — flat, because those sizes never pad. That flatness is
# the point: raising `strassen_min` to 1024 instead also bought the 2100 win, but cost gemm 6-9% at
# 512..2048 by cutting depth on sizes that were never padding in the first place.
#
# ⚠ trmm@2048 read 1.015 in the same run and that is NOISE, not a regression: n=2048 is divisible by 8,
# so every sub-gemm of the split (1024,2048,1024 / 512,2048,512 / 256,2048,256) is clean at every level
# and this knob cannot alter the code path. Enumerated, not assumed. It calibrates the n=2048 noise
# floor at >=1.5%, which also means trmm@2048 (gate 1.002) is not adjudicable in either direction.
# ⚠ THE >=1.5% FLOOR IS TOO OPTIMISTIC, corrected 2026-09-14. Forcing `strassen_maxdepth` 3 vs 4 at
# gemm n=2048 — same box, same code, freq-locked, Chairmarks median of 12 — read +2.4%, +2.6% and
# -3.07% across three sessions, and the depth-3 baseline itself moved 345.7 -> 362.1 ms. So n=2048's
# process-to-process floor is ~4%, not 1.5%, and NOTHING at that size is adjudicable below ~4% from
# single runs. The correct instrument there is `bench/adjudicate.sh` (K replications + sign test), not
# a pair of runs — two runs at n=2048 will happily hand you a confident wrong sign.
# PDM: Literal — prefer depth-reduction over an O(n^2) pad; fleet table above, no-op off native AVX-512. | tune: candidate
const _STRASSEN_NOPAD = @load_preference("strassen_nopad", 1)::Int   # req8-ok: gate-measured, table above
@inline _fh_strassen_nopad() = (f = _FKR_strassen_nopad[]; f >= 0 ? f : _STRASSEN_NOPAD)
# TWO DIFFERENT QUESTIONS, ONE PER LEVEL — this used to ask only the first one, for every level.
#
#   level 1     "is this problem big enough to Strassen at all?"   -> `strassen_min`, unchanged
#   level 2+    "does the BASE stay big enough to run at throughput?" -> `_STRASSEN_BASE`
#
# The old loop applied the level-1 test all the way down, so it halved while the PARENT was >= min and
# left the base anywhere in [min/2, min) = [128, 256). That band spans the measured optimum AND the
# measured worst case, which is why a depth cap had to be bolted on top to stop it — and why the cap
# then overshot in the other direction at large n (base 384 at n=3072, 512 at n=4096).
#
# MEASURED, paired in-process (ABKit ABBA, median of per-round ratios, A/A floor passed on every cell),
# freq-locked and verified after each run. Ratio is (deeper base) / (shallower base); < 1 means the
# DEEPER split won:
#
#   n      compare            Zen4 (2794 MHz)        Zen3 (3674 MHz)
#   512    base 128 vs 256    1.0208  256 wins 2.1%  0.9936  128 wins 0.6%
#   1024   base 128 vs 256    1.0264  256 wins 2.6%  1.0083  256 wins 0.8%
#   1536   base 192 vs 384    (A/A SUSPECT)          0.9987  192 wins 0.1%
#   2048   base 128 vs 256    1.0086  256 wins 0.9%  1.0044  256 wins 0.4%
#   3072   base 192 vs 384    0.9620  192 wins 3.8%  0.9970  192 wins 0.3%
#
# Base 192-256 wins every cell on both boxes except Zen3 at n=512 (-0.6%). 192 is the floor because it
# is the smallest base that won anywhere (n=1536, n=3072) while 128 lost at n=1024/2048 on both boxes.
#
# ── RAISED 192 -> 512 (2026-09-21): THE BASE IS ALSO THE THREADED LEAF WIDTH ───────────────────────
# A second criterion now binds this constant, and it is the one that decides the value. The leaf of
# the recursion is what gets threaded (`_strassen_leaf!` hands it to the classical column split), and
# a leaf is `n / 2^depth` wide, so the base IS the narrowest leaf the recursion will produce. Too
# narrow and the column split runs ragged: each of six workers gets `leaf/6` columns, and the measured
# efficiency falls off with the blocks-per-worker it leaves them.
#
# GATE-MEASURED on all three boxes, freq-locked, `arms=pb` against the cached reference arms, both
# arms forced so neither could write a cache. Gate ratios at the cells the base moves:
#
#            Zen4 (Zen4)      Zen3 (Zen3)         Zen5 (Zen5)
#   cell     192    512    1024     192   512   1024     192   512   1024
#   gemm@1000 0.998 0.973  0.973    1.046 1.059 1.057    1.085 1.023 1.026
#   gemm@2048 1.156 1.154  1.091    1.136 1.140 1.071    1.243 1.165 1.095
#   gemm@4096 1.251 1.258  1.189    1.279 1.279 1.196    1.387 1.309 1.229
#   symm@1024 1.011 0.985  0.980    1.012 1.018 1.016    1.121 1.042 1.046
#   symm@2048 1.084 1.082  1.024    1.120 1.122 1.052    1.217 1.137 1.073
#   symm@4096 1.239 1.207  1.135    1.261 1.266 1.191    1.384 1.299 1.222
#
# Threaded self-speedup in the same state (`bench/probes/strassen_serial_cost.jl`, 6 workers), which
# is what the value is chosen for:
#
#            Zen4                        Zen3
#   base     1024^3  2048^3  4096^3      1024^3  2048^3  4096^3    leaf
#   192       2.16x   1.94x   ~1.9x        —       —       —        256
#   512       3.26x   2.94x   2.89x      2.60x   3.07x   2.28x      512
#   1024      3.27x   3.95x   3.62x      2.91x   4.50x   3.40x     1024
#
# 1024 is worth 15-21% of threaded wall clock on Zen4 and 28-29% on Zen3 over 512, for 6% of serial.
# 512 was shipped first and was the wrong call: it protected gate margin that the fleet then showed
# did not need protecting, and forfeited most of the available threading.
#
# 2048 IS NOT BETTER AND WAS CHECKED. The base caps levels >= 2 only (`d == 0 ||` in the depth loop),
# so at n=2048 it gives the same depth 1, and at n=4096 it trades depth 2 for depth 1: serial 3012 vs
# 2695 ms with the threaded time about equal. 1024 is the optimum, not merely the largest tried.
#
# WHAT IT COSTS, stated because it is not free: depth falls from 2 to 1 at n≈1000-1024, and two Zen4
# cells that sat on the threshold cross it — `gemm@1000` 0.998 -> 0.973 and `symm@1024` 1.011 -> 0.980.
# ONLY Zen4: both cells IMPROVE on Zen3 and pass on Zen5, so this is a Zen4 cache behaviour at that
# size and a 2-3% classical-kernel gap, not a structural cost of the shallower depth. Open work.
#
# PDM: Measured — the criterion is the column split's efficiency at a given blocks-per-worker, a scheduling-and-bandwidth property no detected const predicts; `_gemm_mt_work()` decides only whether threading pays at all. | tune: none — orphaned; candidates _NR*2^j over 128..2048
# req8-ok: three-box gate table and a two-box threading table above; 2048 checked and rejected
const _STRASSEN_BASE = @load_preference("strassen_base", 1024)::Int
@inline _fh_strassen_base() = (f = _FKR_strassen_base[]; f >= 0 ? f : _STRASSEN_BASE)
# Will this call be served by the Strassen recursion? Asked by every site that would otherwise column-
# split above `_gemm_core!`, so that no such site has to spell the conditions itself — a split site
# with its own copy is how a threaded path silently starts running a different algorithm than the
# serial one.
#
# `tB` must mirror `_gemm_core!`'s recursion arm exactly: that arm takes a transposed B for Float64
# only (materializing Bᵀ and running the NN recursion), so a Float32 call with `tB` is classical.
# Claiming a call the core then runs classically is a hang, not a slowdown: `gemm!` skips the column
# split and hands its worker count to `_gemm_core!`, the classical route passes it to
# `_gemm_blocked!` as "worker 1 of nw", and that worker waits at the cooperative A-pack barrier for
# companions that were never dispatched.
# HOW A CALLER ASKS FOR THE RECURSION — three values, carried unchanged from the public entry down to
# every place the depth is re-asked (`_gemm_core!`, `_gemm_strassen!`), because a depth decided
# differently at two of those places is a thread-count-dependent answer (req#11: `gemm!` declines
# the column split by `_strassen_owns` and then re-asks inside `_gemm_core!`; the two must agree).
#
#   _STR_OFF    the classical route only. The chunk body and the lost-claim fallback pass this.
#   _STR_FLOOR  recursion, with level 1 held to the SAME leaf-width floor as every deeper level: the
#               call is claimed only if `min(m, n, k) >= 2 * _STRASSEN_BASE`. For a caller that HAS a
#               classical threaded route (`gemm!`, `_symm!` -> `_gemm_threaded!`): a claimed call is
#               never column-split, so a level-1 split with a leaf narrower than the base forfeits
#               that route for a ragged leaf split. Measured Zen4, six workers, threaded gate, both
#               arms on one toolchain: the exemption below costs gemm 0.600 / 0.931 / 0.768 / 0.915
#               at n = 256 / 512 / 1000 / 1024 against 0.980 / 1.051 / 0.953 / 1.022 without it;
#               n >= 2048 identical either way.
#   _STR_LVL1   recursion with the level-1 exemption: split while `min(m, n, k) >= strassen_min` at
#               level 1, the leaf floor from level 2 on. For a caller whose ONLY alternative to the
#               recursion is serial (`_trmm_split_L!`: its off-diagonal update threads inside the
#               recursion or not at all), a ragged leaf split at 2.8-3.7x still beats 1.0x. Measured
#               Zen4: holding trmm to the floor instead takes its 2048 / 2100 / 4096 threaded cells
#               from 0.482 / 0.515 / 0.620 to 0.170 / 0.170 / 0.279, at a self-speedup of exactly 1.00.
#
# The criterion, in one sentence: drop the level-1 exemption where a classical threaded route exists;
# keep it where the only alternative is serial. `2 * _STRASSEN_BASE` is the arithmetic of the first
# half, not a second tuning constant — it is the leaf floor the deeper levels already obey.
# Which depth rule a caller asks for. Labels only: nothing reads the underlying integer.
@enum _StrMode::UInt8 _STR_OFF _STR_FLOOR _STR_LVL1

@inline _strassen_owns(::Type{T}, m::Int, n::Int, k::Int, tA::Bool, tB::Bool, A, B, mode::_StrMode) where {T} =
    T <: BlasReal && _STRASSEN && !tA && (!tB || T === Float64) && _strided1(A) && _strided1(B) &&
    _strassen_depth(m, n, k, mode) > 0

@inline function _strassen_depth(m::Int, n::Int, k::Int, mode::_StrMode)
    d = 0; s = min(m, n, k)
    mode == _STR_OFF && return d
    # Under `_STR_LVL1`, `d == 0 ||` keeps level 1 on the `strassen_min` criterion alone, so every
    # n < 512 routes exactly as the fleet table above measured it. Under `_STR_FLOOR` the leaf-width
    # floor binds at level 1 too — see the three modes above.
    while s >= _fh_strassen_min() && ((d == 0 && mode == _STR_LVL1) || (s >> 1) >= _fh_strassen_base()) &&
            d < _fh_strassen_maxdepth()
        d += 1; s >>= 1
    end
    return d
end

# Split-pack op(A) into mr-row panels: real parts → ApR, imag → ApI (same panel layout as _pack_A!,
# so the microkernel indexes both identically). No alpha (folded at store), no conj (kernel sign).
function _pack_A_cmplx!(
        ApR::Vector{T}, ApI::Vector{T}, A, ic::Int, pc::Int, mce::Int, kce::Int,
        tA::Bool, mr::Int
    ) where {T}
    if !tA && _strided1(A)     # contiguous columns → vectorized deinterleave
        return _pack_A_cmplx_simd!(ApR, ApI, A, ic, pc, mce, kce, mr)
    elseif tA && _strided1(A) && mr % _vwidth(T) == 0   # transposed → W×W register-transpose pack
        return _pack_A_cmplx_simd_T!(ApR, ApI, A, ic, pc, mce, kce, mr)
    end
    np = cld(mce, mr)
    @inbounds for pi in 0:(np - 1)
        base = pi * mr * kce
        for p in 0:(kce - 1)
            for r in 0:(mr - 1)
                lr = pi * mr + r; idx = base + p * mr + r + 1
                if lr < mce
                    v = tA ? A[pc + p + 1, ic + lr + 1] : A[ic + lr + 1, pc + p + 1]
                    ApR[idx] = real(v); ApI[idx] = imag(v)
                else
                    ApR[idx] = zero(T); ApI[idx] = zero(T)
                end
            end
        end
    end
    return
end
# Full W×W block of complex elements: transpose `W` source columns (`src + r·lda2` reals apart), each holding
# `W` interleaved complex elements, into separate real and imaginary rows at `dR`/`dI + pp·mrstride`. The real and
# the imaginary parts are transposed one after the other so that only W vectors are live at a time.
@generated function _tblk_cmplx_full!(dR::Ptr{T}, dI::Ptr{T}, src::Ptr{T}, lda2::Int, mrstride::Int, ::Val{W}) where {T, W}
    sz = sizeof(T); V = Vec{W, T}; q = Int(round(log2(W)))
    body = quote
        $(Expr(:meta, :inline))
    end
    for (sel, dst) in ((:first, :dR), (:last, :dI))
        cur = [Symbol(sel, :_c_, r) for r in 0:(W - 1)]
        for r in 0:(W - 1)
            push!(body.args, :($(cur[r + 1]) = $sel(_deint_cmplx(vload(Vec{$(2W), $T}, src + $r * lda2 * $sz)))))
        end
        for stage in 0:(q - 1)
            s = 1 << stage; nxt = [Symbol(sel, :_s, stage, :_, i) for i in 0:(W - 1)]
            for i in 0:(W - 1)
                if (i & s) == 0
                    j = i | s
                    lo = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + w : W + blk * 2s + (w - s)), W)
                    hi = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + s + w : W + blk * 2s + s + (w - s)), W)
                    push!(body.args, :($(nxt[i + 1]) = shufflevector($(cur[i + 1]), $(cur[j + 1]), Val($lo))))
                    push!(body.args, :($(nxt[j + 1]) = shufflevector($(cur[i + 1]), $(cur[j + 1]), Val($hi))))
                end
            end
            cur = nxt
        end
        for pp in 0:(W - 1)
            push!(body.args, :(vstore($(cur[pp + 1]), $dst + $pp * mrstride * $sz)))
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Complex analogue of `_tblk_part!`: transpose `cn` source columns (`src + r·lda2` reals apart), each holding
# `kt` interleaved complex elements, into separate real and imaginary rows at `dR`/`dI + pp·mrstride`, `kt`
# rows, lanes `< cs` only. Columns `>= cn` read as exact zeros without being loaded.
@inline function _tblk_cmplx_part!(
        dR::Ptr{T}, dI::Ptr{T}, src::Ptr{T}, lda2::Int, mrstride::Int, kt::Int, cn::Int, cs::Int
    ) where {T}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    clane = Vec(ntuple(l -> (l + 1) >> 1, Val(2W)))
    cmask = clane <= kt
    # The real and the imaginary parts are transposed one after the other (the source is read twice) so
    # that only W vectors are live at a time.
    @inline function pass(sel, dst)
        cols = ntuple(
            r -> (r - 1) < cn ? sel(_deint_cmplx(vload(Vec{2W, T}, src + (r - 1) * lda2 * sz, cmask))) : zero(V),
            Val(W)
        )
        _vstore_rows!(_transpose_regs(cols), dst, mrstride, kt, cs)
        return nothing
    end
    pass(first, dR)
    pass(last, dI)
    return nothing
end

# One row of a complex op(B)=Bᵀ panel: split the `cn` contiguous complex elements at `src` into
# `dR`/`dI`, zero-padding both to `nr`.
@inline function _pack_B_cmplx_row_T!(dR::Ptr{T}, dI::Ptr{T}, src::Ptr{T}, nr::Int, cn::Int) where {T}
    W = _vwidth(T); sz = sizeof(T); clane = Vec(ntuple(l -> (l + 1) >> 1, Val(2W)))
    c = 0
    while c + W <= cn
        ar, ai = _deint_cmplx(vload(Vec{2W, T}, src + 2 * c * sz))
        vstore(ar, dR + c * sz); vstore(ai, dI + c * sz)
        c += W
    end
    while c < nr
        ar, ai = _deint_cmplx(vload(Vec{2W, T}, src + 2 * c * sz, clane <= (cn - c)))
        _vstore_r(ar, dR + c * sz, nr - c); _vstore_r(ai, dI + c * sz, nr - c)
        c += W
    end
    return nothing
end

# The op(B)=Bᵀ case of `_pack_B_cmplx_simd!` walked by `_skew_panel_pairs`; same rows, same result.
@inline function _pack_B_cmplx_skew!(
        BpR::Vector{T}, BpI::Vector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int, nr::Int
    ) where {T}
    sz = sizeof(T); ldb = stride(B, 2)
    GC.@preserve B BpR BpI begin
        Bptr = Ptr{T}(pointer(B)); PR = pointer(BpR); PI = pointer(BpI)
        _skew_panel_pairs(cld(nce, nr), kce) do ji, p
            @inline
            dst = (ji * nr * kce + p * nr) * sz
            _pack_B_cmplx_row_T!(PR + dst, PI + dst, Bptr + 2 * (jc + ji * nr + (pc + p) * ldb) * sz, nr, min(nr, nce - ji * nr))
        end
    end
    return
end

# Vector complex B-pack for a unit-row-stride `B`; the structure and the masking guarantees are those of
# `_pack_B_simd!`, with the real and imaginary parts split into `BpR` and `BpI`.
@inline function _pack_B_cmplx_simd!(
        BpR::Vector{T}, BpI::Vector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int, tB::Bool, nr::Int
    ) where {T}
    W = _vwidth(T); sz = sizeof(T); ldb = stride(B, 2); np = cld(nce, nr)
    kce > 0 || return   # nothing to pack; see `_pack_B_simd!`
    tB && iszero((2 * ldb * sz) % _L1_WAY_BYTES) && return _pack_B_cmplx_skew!(BpR, BpI, B, pc, jc, kce, nce, nr)
    GC.@preserve B BpR BpI begin
        Bptr = Ptr{T}(pointer(B)); PR = pointer(BpR); PI = pointer(BpI)
        for ji in 0:(np - 1)
            base = ji * nr * kce
            j0 = jc + ji * nr
            cn = min(nr, nce - ji * nr)
            if tB
                for p in 0:(kce - 1)
                    dst = (base + p * nr) * sz
                    _pack_B_cmplx_row_T!(PR + dst, PI + dst, Bptr + 2 * (j0 + (pc + p) * ldb) * sz, nr, cn)
                end
            else
                c0 = 0
                while c0 < nr
                    cnb = clamp(cn - c0, 0, W); csb = min(W, nr - c0)
                    p = 0
                    while p < kce
                        kt = min(W, kce - p)
                        src = Bptr + 2 * ((pc + p) + (j0 + c0) * ldb) * sz
                        if kt == W && cnb == W && csb == W
                            _tblk_cmplx_full!(PR + (base + p * nr + c0) * sz, PI + (base + p * nr + c0) * sz, src, 2 * ldb, nr, Val(W))
                        else
                            _tblk_cmplx_part!(PR + (base + p * nr + c0) * sz, PI + (base + p * nr + c0) * sz, src, 2 * ldb, nr, kt, cnb, csb)
                        end
                        p += W
                    end
                    c0 += W
                end
            end
        end
    end
    return
end
function _pack_B_cmplx!(
        BpR::Vector{T}, BpI::Vector{T}, B, pc::Int, jc::Int, kce::Int, nce::Int,
        tB::Bool, nr::Int
    ) where {T}
    (T <: BlasReal && eltype(B) === Complex{T} && _strided1(B)) && return _pack_B_cmplx_simd!(BpR, BpI, B, pc, jc, kce, nce, tB, nr)
    np = cld(nce, nr)
    @inbounds for ji in 0:(np - 1)
        base = ji * nr * kce
        if ji * nr + nr <= nce                   # full panel — branch-free; @simd ivdep vectorizes the
            j0 = jc + ji * nr                    # contiguous BpR/BpI stores (reads split re/im per elt)
            for p in 0:(kce - 1)
                gp = pc + p
                if tB
                    @simd ivdep for c in 0:(nr - 1)
                        v = B[j0 + c + 1, gp + 1]; BpR[base + p * nr + c + 1] = real(v); BpI[base + p * nr + c + 1] = imag(v)
                    end
                else
                    @simd ivdep for c in 0:(nr - 1)
                        v = B[gp + 1, j0 + c + 1]; BpR[base + p * nr + c + 1] = real(v); BpI[base + p * nr + c + 1] = imag(v)
                    end
                end
            end
            continue
        end
        for p in 0:(kce - 1)
            for c in 0:(nr - 1)
                lc = ji * nr + c; idx = base + p * nr + c + 1
                if lc < nce
                    v = tB ? B[jc + lc + 1, pc + p + 1] : B[pc + p + 1, jc + lc + 1]
                    BpR[idx] = real(v); BpI[idx] = imag(v)
                else
                    BpR[idx] = zero(T); BpI[idx] = zero(T)
                end
            end
        end
    end
    return
end

# The complex microkernel body (shared by full + masked). Emits the accumulator init, the 4-FMA
# k-loop, and the store expressions; `storefn(mi,j,q,cr,ci)` builds the per-cell store statement so
# the full (plain vstore) and masked (guarded, masked vstore) variants share everything else.
function _cmplx_kernel_body(T, W, MR, NR, SA, SB, storefn, A1 = false, AR = false)
    sz = sizeof(T); V = Vec{W, T}
    body = quote end
    # prefetch the C output tile (parity with the real microkernel) so the cold read-modify-write store
    # epilogue overlaps the k-loop — C column j base is at 2·(j-1)·ldc reals (interleaved complex).
    for j in 1:NR
        push!(body.args, :(_prefetch(C + $((j - 1) * 2) * ldc * $sz)))
    end
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:cr, mi, :_, j)) = zero($V)))
        push!(body.args, :($(Symbol(:ci, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:ar, mi)) = vload($V, ApR + (p * $MR + $(mi - 1)) * $(W * sz))))
        push!(inner.args, :($(Symbol(:ai, mi)) = vload($V, ApI + (p * $MR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:br, j)) = $V(unsafe_load(BpR + (p * $NR + $(j - 1)) * $sz))))
        push!(inner.args, :($(Symbol(:bi, j)) = $V(unsafe_load(BpI + (p * $NR + $(j - 1)) * $sz))))
        for mi in 1:MR
            cr = Symbol(:cr, mi, :_, j); ci = Symbol(:ci, mi, :_, j)
            ar = Symbol(:ar, mi); ai = Symbol(:ai, mi); br = Symbol(:br, j); bi = Symbol(:bi, j)
            # Cr += ar·br + s1·(ai·bi),  s1 = −SA·SB ;  Ci += SB·(ar·bi) + SA·(ai·br)
            push!(inner.args, :($cr = muladd($ar, $br, $cr)))
            aibi = SA * SB == 1 ? :(-$ai) : :($ai)   # s1 = −SA·SB
            push!(inner.args, :($cr = muladd($aibi, $bi, $cr)))
            arbi = SB == 1 ? :($ar) : :(-$ar)
            push!(inner.args, :($ci = muladd($arbi, $bi, $ci)))
            aibr = SA == 1 ? :($ai) : :(-$ai)
            push!(inner.args, :($ci = muladd($aibr, $br, $ci)))
        end
    end
    push!(
        body.args, quote
            @inbounds @simd ivdep for p in 0:(kc - 1)
                $inner
            end
        end
    )
    # store: res = alpha·(cr + i·ci); C += res. C is interleaved [r0 i0 r1 i1 …]; a complex add is an
    # elementwise real add of the interleaved reps, so we only interleave `res` once (no deinterleave
    # of old C) and add straight into C. beta already applied to C. ilv: (r0,i0,r1,i1,…) from [resr;resi].
    ilv = Expr(:tuple, (iseven(l) ? l ÷ 2 : W + l ÷ 2 for l in 0:(2W - 1))...)
    A1 || push!(body.args, :(avr = $V(alr); avi = $V(ali)))
    for j in 1:NR, mi in 1:MR
        cr = Symbol(:cr, mi, :_, j); ci = Symbol(:ci, mi, :_, j)
        q = :(C + ($(j - 1) * ldc * 2 + $((mi - 1) * 2W)) * $sz)
        # A1 (alpha==1): resv = interleave(cr,ci) directly — skip the complex-multiply-by-alpha entirely.
        # AR (alpha REAL, e.g. −1 for the ztrsm/hemm subtract): imag(α)=0 ⇒ the cross terms vanish, so just
        # scale by avr (2 muls/cell, no 4-mul+2-add). Full complex multiply only when α has an imag part.
        # Matters at short k where the store epilogue isn't amortized (the β=1 mid-n gap traced here).
        st = A1 ? :(resv = shufflevector($cr, $ci, Val($ilv))) :
            AR ? :(resv = shufflevector(avr * $cr, avr * $ci, Val($ilv))) :
            :(resv = shufflevector(avr * $cr - avi * $ci, avr * $ci + avi * $cr, Val($ilv)))
        push!(body.args, storefn(mi, j, q, st))
    end
    push!(body.args, :(return nothing))
    return body
end

# Full mr×nr complex tile. B0 ⇒ overwrite C (skip the read) — the first/only kc-block when beta=0.
@generated function _microkernel_cmplx!(
        C::Ptr{T}, ldc::Int, ApR::Ptr{T}, ApI::Ptr{T},
        BpR::Ptr{T}, BpI::Ptr{T}, kc::Int, alr::T, ali::T,
        ::Val{MR}, ::Val{NR}, ::Val{SA}, ::Val{SB}, ::Val{B0} = Val(false),
        ::Val{A1} = Val(false), ::Val{AR} = Val(false)
    ) where {T, MR, NR, SA, SB, B0, A1, AR}
    W = _vwidth(T)
    storefn = (mi, j, q, st) -> B0 ?
        quote
            let qq = $q
                $st; vstore(resv, qq)
        end
        end :
        quote
            let qq = $q
                $st; vstore(vload(Vec{$(2W), $T}, qq) + resv, qq)
        end
        end
    return _cmplx_kernel_body(T, W, MR, NR, SA, SB, storefn, A1, AR)
end

# Masked complex tile: mre valid complex rows (2·mre real lanes), nre valid columns (column guard).
# Packed panels are zero-padded so the full compute is correct; only the store is masked/guarded.
@generated function _microkernel_cmplx_masked!(
        C::Ptr{T}, ldc::Int, ApR::Ptr{T}, ApI::Ptr{T},
        BpR::Ptr{T}, BpI::Ptr{T}, kc::Int, alr::T, ali::T, mre::Int, nre::Int,
        ::Val{MR}, ::Val{NR}, ::Val{SA}, ::Val{SB}, ::Val{B0} = Val(false),
        ::Val{A1} = Val(false), ::Val{AR} = Val(false)
    ) where {T, MR, NR, SA, SB, B0, A1, AR}
    W = _vwidth(T)
    lanetuple = Expr(:tuple, (0:(2W - 1))...)
    # row mask: real lane l valid iff its complex row l÷2 is < the valid rows in THIS vector
    # (mre − (mi−1)·W). Column guard j<nre. B0 ⇒ masked overwrite (skip the C read).
    storefn = (mi, j, q, st) -> quote
        if $(j - 1) < nre
            let qq = $q, msk = (Vec{$(2W), Int}($lanetuple)) < 2 * (mre - $((mi - 1) * W))
                $st
                $(B0 ? :(vstore(resv, qq, msk)) : :(vstore(vload(Vec{$(2W), $T}, qq, msk) + resv, qq, msk)))
            end
        end
    end
    return _cmplx_kernel_body(T, W, MR, NR, SA, SB, storefn, A1, AR)
end

# Triangular-store complex tile for the single-pass packed syrk/herk path (parity with the real
# _microkernel_tri!): the straddling diagonal tile. Combines the interleaved ROW cap (mre complex
# rows) with a per-column diagonal threshold. Everything (mre, thr, d0, crow) is in COMPLEX-row
# units; the ×2 for interleaving lives only in the C address (built by the caller). Real lane
# l∈0:2W-1 of vector-block mi holds complex row r = l÷2 + (mi-1)·W — baked into a compile-time tuple
# (0,0,1,1,…) so lanes 2r,2r+1 share a mask bit (re/im store or skip together). No scalar loop.
@generated function _microkernel_cmplx_tri!(
        C::Ptr{T}, ldc::Int, ApR::Ptr{T}, ApI::Ptr{T},
        BpR::Ptr{T}, BpI::Ptr{T}, kc::Int, alr::T, ali::T, mre::Int, nre::Int,
        d0::Int, upper::Bool, ::Val{MR}, ::Val{NR}, ::Val{SA}, ::Val{SB},
        ::Val{B0} = Val(false), ::Val{A1} = Val(false), ::Val{AR} = Val(false)
    ) where {T, MR, NR, SA, SB, B0, A1, AR}
    W = _vwidth(T)
    crowtuple = Expr(:tuple, ((l ÷ 2) for l in 0:(2W - 1))...)   # (0,0,1,1,…,W−1,W−1)
    storefn = (mi, j, q, st) -> quote
        if $(j - 1) < nre
            let qq = $q, thr = d0 + $(j - 1),
                    crow = Vec{$(2W), Int}($crowtuple) + $((mi - 1) * W)
                mk = (crow < mre) & (upper ? (crow <= thr) : (crow >= thr))
                $st
                $(
                    B0 ? :(vstore(resv, qq, mk)) :
                        :(vstore(vload(Vec{$(2W), $T}, qq, mk) + resv, qq, mk))
                )
            end
        end
    end
    return _cmplx_kernel_body(T, W, MR, NR, SA, SB, storefn, A1, AR)
end

# ── Fused two-product complex microkernel (syr2k/her2k AVX2 mid-n lever) ─────────────────────
# C[tile] += Σₖ σA(a1)·σB(b1) + σA(a2)·σB(b2) — BOTH rank-k products accumulated into ONE register set
# with ONE RMW store (two _microkernel_cmplx! calls/tile = two prologues + two RMW epilogues, measured
# REGRESSION). No α args: the driver folds s = (SA==-1 ? conj(α) : α) into the X-pack, so the conj signs
# deliver product-1 coefficient σA(s)=α and product-2 σB(s)=ᾱ (her2k)/α (syr2k) — the store is then the
# cheap A1-style interleave+add. Budget (W=4,MR=1,NR=4): 8 accs + 4 A-vecs + 2 sequenced broadcasts =
# 14/16 ymm (separate per-product accs would be 16+6 → spill, the NR=6 lesson). Fable-designed 2026-07-06.
function _cmplx_kernel_body2(T, W, MR, NR, SA, SB, storefn)
    sz = sizeof(T); V = Vec{W, T}
    body = quote end
    for j in 1:NR
        push!(body.args, :(_prefetch(C + $((j - 1) * 2) * ldc * $sz)))
    end
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:cr, mi, :_, j)) = zero($V)))
        push!(body.args, :($(Symbol(:ci, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a1r, mi)) = vload($V, A1R + (p * $MR + $(mi - 1)) * $(W * sz))))
        push!(inner.args, :($(Symbol(:a1i, mi)) = vload($V, A1I + (p * $MR + $(mi - 1)) * $(W * sz))))
        push!(inner.args, :($(Symbol(:a2r, mi)) = vload($V, A2R + (p * $MR + $(mi - 1)) * $(W * sz))))
        push!(inner.args, :($(Symbol(:a2i, mi)) = vload($V, A2I + (p * $MR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        for (pn, BR, BI) in ((1, :B1R, :B1I), (2, :B2R, :B2I))   # b{pn} pair dies before the next loads
            br = Symbol(:b, pn, :r, j); bi = Symbol(:b, pn, :i, j)
            push!(inner.args, :($br = $V(unsafe_load($BR + (p * $NR + $(j - 1)) * $sz))))
            push!(inner.args, :($bi = $V(unsafe_load($BI + (p * $NR + $(j - 1)) * $sz))))
            for mi in 1:MR
                cr = Symbol(:cr, mi, :_, j); ci = Symbol(:ci, mi, :_, j)
                ar = Symbol(:a, pn, :r, mi); ai = Symbol(:a, pn, :i, mi)
                push!(inner.args, :($cr = muladd($ar, $br, $cr)))
                aibi = SA * SB == 1 ? :(-$ai) : :($ai)
                push!(inner.args, :($cr = muladd($aibi, $bi, $cr)))
                arbi = SB == 1 ? :($ar) : :(-$ar)
                push!(inner.args, :($ci = muladd($arbi, $bi, $ci)))
                aibr = SA == 1 ? :($ai) : :(-$ai)
                push!(inner.args, :($ci = muladd($aibr, $br, $ci)))
            end
        end
    end
    push!(
        body.args, quote
            @inbounds @simd ivdep for p in 0:(kc - 1)
                $inner
            end
        end
    )
    ilv = Expr(:tuple, (iseven(l) ? l ÷ 2 : W + l ÷ 2 for l in 0:(2W - 1))...)
    for j in 1:NR, mi in 1:MR
        cr = Symbol(:cr, mi, :_, j); ci = Symbol(:ci, mi, :_, j)
        q = :(C + ($(j - 1) * ldc * 2 + $((mi - 1) * 2W)) * $sz)
        st = :(resv = shufflevector($cr, $ci, Val($ilv)))       # α folded into the pack ⇒ no store-α
        push!(body.args, storefn(mi, j, q, st))
    end
    push!(body.args, :(return nothing))
    return body
end
@generated function _microkernel2_cmplx!(
        C::Ptr{T}, ldc::Int, A1R::Ptr{T}, A1I::Ptr{T},
        B1R::Ptr{T}, B1I::Ptr{T}, A2R::Ptr{T}, A2I::Ptr{T}, B2R::Ptr{T}, B2I::Ptr{T},
        kc::Int, ::Val{MR}, ::Val{NR}, ::Val{SA}, ::Val{SB},
        ::Val{B0} = Val(false)
    ) where {T, MR, NR, SA, SB, B0}
    W = _vwidth(T)
    storefn = (mi, j, q, st) -> B0 ?
        quote
            let qq = $q
                $st; vstore(resv, qq)
        end
        end :
        quote
            let qq = $q
                $st; vstore(vload(Vec{$(2W), $T}, qq) + resv, qq)
        end
        end
    return _cmplx_kernel_body2(T, W, MR, NR, SA, SB, storefn)
end
@generated function _microkernel2_cmplx_masked!(
        C::Ptr{T}, ldc::Int, A1R::Ptr{T}, A1I::Ptr{T},
        B1R::Ptr{T}, B1I::Ptr{T}, A2R::Ptr{T}, A2I::Ptr{T}, B2R::Ptr{T}, B2I::Ptr{T},
        kc::Int, mre::Int, nre::Int, ::Val{MR}, ::Val{NR}, ::Val{SA}, ::Val{SB},
        ::Val{B0} = Val(false)
    ) where {T, MR, NR, SA, SB, B0}
    W = _vwidth(T)
    lanetuple = Expr(:tuple, (0:(2W - 1))...)
    storefn = (mi, j, q, st) -> quote
        if $(j - 1) < nre
            let qq = $q, msk = (Vec{$(2W), Int}($lanetuple)) < 2 * (mre - $((mi - 1) * W))
                $st
                $(B0 ? :(vstore(resv, qq, msk)) : :(vstore(vload(Vec{$(2W), $T}, qq, msk) + resv, qq, msk)))
            end
        end
    end
    return _cmplx_kernel_body2(T, W, MR, NR, SA, SB, storefn)
end
@generated function _microkernel2_cmplx_tri!(
        C::Ptr{T}, ldc::Int, A1R::Ptr{T}, A1I::Ptr{T},
        B1R::Ptr{T}, B1I::Ptr{T}, A2R::Ptr{T}, A2I::Ptr{T}, B2R::Ptr{T}, B2I::Ptr{T},
        kc::Int, mre::Int, nre::Int, d0::Int, upper::Bool, ::Val{MR}, ::Val{NR},
        ::Val{SA}, ::Val{SB}, ::Val{B0} = Val(false)
    ) where {T, MR, NR, SA, SB, B0}
    W = _vwidth(T)
    crowtuple = Expr(:tuple, ((l ÷ 2) for l in 0:(2W - 1))...)
    storefn = (mi, j, q, st) -> quote
        if $(j - 1) < nre
            let qq = $q, thr = d0 + $(j - 1),
                    crow = Vec{$(2W), Int}($crowtuple) + $((mi - 1) * W)
                mk = (crow < mre) & (upper ? (crow <= thr) : (crow >= thr))
                $st
                $(
                    B0 ? :(vstore(resv, qq, mk)) :
                        :(vstore(vload(Vec{$(2W), $T}, qq, mk) + resv, qq, mk))
                )
            end
        end
    end
    return _cmplx_kernel_body2(T, W, MR, NR, SA, SB, storefn)
end
# Complex-scale a packed split panel in place: (PR,PI) ← s·(PR,PI). Folds α into the fused driver's
# X-pack (padded zeros scale to zero — the whole packed region is safe). Skipped when α==1.
function _scale_pack_cmplx!(PR::Vector{T}, PI::Vector{T}, len::Int, sr::T, si::T) where {T}
    @inbounds @simd ivdep for idx in 1:len
        r = PR[idx]; im = PI[idx]
        PR[idx] = muladd(sr, r, -(si * im))
        PI[idx] = muladd(sr, im, si * r)
    end
    return
end

# Complex split-pack buffers are the `cg` field of the per-THREAD `L3Workspace`;
# `_gemm_scratch_cmplx(T, lenA, lenB)` grows and returns them.
#
# PER-THREAD IS SOUND HERE BECAUSE THE CLAIM IS THE CHUNK'S, NOT THE DRIVER'S. `_gemm_threaded!` packs
# nothing before publishing: the only claim is in `_gemm_cmplx_impl!`, which every worker — and the
# driver for its own chunk — reaches through `_gemm_run_chunk` on its own thread, and which packs, runs
# the macrokernel and returns without a task-switch point. That is safe shape (b) of
# `test/perthread_lint.jl`, and `_L3WS_C64`/`_L3WS_C32` are baselined under it. The buffer is never
# live across the join, so it is NOT in the position of `_m3ws`/`_strws`/`_gpackws`, each of which is
# held by a driver or a recursion level that then makes a threaded call.
#
# ⚠ WHAT WOULD INVALIDATE THIS: a holder of these buffers calling a threaded public entry while the
# pack is live — a complex cooperative A-pack meeting at a barrier, say, the shape `_gpackws` has. Then
# the claim spans a join and per-thread stops being sound. `test/yield_lint.jl` fails on any new
# task-switch point in `src/`, which is the guard that keeps the statement above true.

# Complex blocked driver, specialized on conj signs SA,SB (resolved once at the boundary below).
function _gemm_cmplx_impl!(
        ::Val{SA}, ::Val{SB}, ::Val{NR}, ::Val{A1}, ::Val{AR}, tA::Bool, tB::Bool,
        m::Int, n::Int, k::Int, alpha, A, B, beta, C
    ) where {SA, SB, NR, A1, AR}
    (iszero(m) || iszero(n)) && return C   # no element of C exists
    Tc = eltype(C); T = real(Tc)
    b0 = iszero(beta)
    b0 || _scale_C!(C, m, n, convert(Tc, beta))   # beta=0 ⇒ first kc-block overwrites (no scale pass)
    if iszero(alpha) || k == 0
        b0 && _scale_C!(C, m, n, zero(Tc))
        return C
    end
    W = _vwidth(T); mr = _CMR * W; nr = NR
    kc = min(_CKC, k)
    mc = _at_mc_kc(_HW, eltype(C), kc, mr, cld(m, mr) * mr)
    nc = _gemm_nc(n, nr)
    ApR, ApI, BpR, BpI = _gemm_scratch_cmplx(T, cld(mc, mr) * mr * kc, cld(nc, nr) * nr * kc)
    a = convert(Tc, alpha); alr = real(a); ali = imag(a)
    ldc = stride(C, 2); sz = sizeof(T)
    GC.@preserve C ApR ApI BpR BpI begin
        Cp0 = Ptr{T}(pointer(C)); ARp = pointer(ApR); AIp = pointer(ApI)
        BRp = pointer(BpR); BIp = pointer(BpI)
        jc = 0
        while jc < n
            nce = min(nc, n - jc)
            pc = 0
            while pc < k
                kce = min(kc, k - pc)
                ov = b0 && pc == 0        # overwrite C on the first kc-block (beta=0); else accumulate
                _pack_B_cmplx!(BpR, BpI, B, pc, jc, kce, nce, tB, nr)
                ic = 0
                while ic < m
                    mce = min(mc, m - ic)
                    _pack_A_cmplx!(ApR, ApI, A, ic, pc, mce, kce, tA, mr)
                    jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr)
                        ir = 0
                        while ir < mce
                            mre = min(mr, mce - ir)
                            aoff = div(ir, mr) * mr * kce * sz
                            boff = div(jr, nr) * nr * kce * sz
                            Cblk = Cp0 + (2 * (ic + ir) + (jc + jr) * ldc * 2) * sz
                            aR = Ptr{T}(ARp + aoff); aI = Ptr{T}(AIp + aoff)
                            bR = Ptr{T}(BRp + boff); bI = Ptr{T}(BIp + boff)
                            if mre == mr && nre == nr
                                ov ? _microkernel_cmplx!(
                                        Ptr{T}(Cblk), ldc, aR, aI, bR, bI,
                                        kce, alr, ali, Val(_CMR), Val(NR), Val(SA), Val(SB), Val(true), Val(A1), Val(AR)
                                    ) :
                                    _microkernel_cmplx!(
                                        Ptr{T}(Cblk), ldc, aR, aI, bR, bI,
                                        kce, alr, ali, Val(_CMR), Val(NR), Val(SA), Val(SB), Val(false), Val(A1), Val(AR)
                                    )
                            else
                                ov ? _microkernel_cmplx_masked!(
                                        Ptr{T}(Cblk), ldc, aR, aI, bR, bI,
                                        kce, alr, ali, mre, nre, Val(_CMR), Val(NR), Val(SA), Val(SB), Val(true), Val(A1), Val(AR)
                                    ) :
                                    _microkernel_cmplx_masked!(
                                        Ptr{T}(Cblk), ldc, aR, aI, bR, bI,
                                        kce, alr, ali, mre, nre, Val(_CMR), Val(NR), Val(SA), Val(SB), Val(false), Val(A1), Val(AR)
                                    )
                            end
                            ir += mr
                        end
                        jr += nr
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end
# `nroute` IS THE WHOLE PROBLEM'S COLUMN COUNT, and the tile-width choice below is why it has to reach
# here. NOT a defaulted trailing argument: two of those on `_gemm_threaded!` put 112 bytes on every
# `gemm!` call, so both call sites pass it explicitly and there is no wrapper method to specialize.
function _gemm_cmplx_blocked!(
        tA::Bool, tB::Bool, cA::Bool, cB::Bool, m::Int, n::Int, k::Int,
        alpha, A, B, beta, C, nroute::Int
    )
    # Size-adaptive tile width: mid-small n use a narrower nr (fewer column-mask waste tiles, since nr=6
    # doesn't divide most n), large n use the wider register-optimal nr. No-op where _CNR_SMALL==_CNR
    # (W=8: small n is handled by the unpacked path, blocked only sees large n). Zen3-swept 2026-07-02.
    ac = convert(eltype(C), alpha)
    a1 = isone(ac)              # alpha==1 ⇒ pure interleave store (no multiply)
    ar = iszero(imag(ac))       # alpha REAL (incl. −1, the subtract) ⇒ scale-only store (2 muls, no cross)
    # FROM `nroute`, NOT `n`: this picks the microkernel's COLUMN TILE WIDTH, so a column band that
    # chose a different one would group its accumulators differently and compute different bits from
    # the undivided problem. The width is the same class of hazard as gemv-T's NC grouping.
    nrt = nroute < 0 ? n : nroute
    nr = (_CNR_SMALL != _CNR && max(m, nrt, k) <= _CGEMM_NRSMALL_MAX) ? Val(_CNR_SMALL) : Val(_CNR)
    return a1 ? _cmplx_blk_conj(nr, Val(true), Val(true), tA, tB, cA, cB, m, n, k, alpha, A, B, beta, C) :
        ar ? _cmplx_blk_conj(nr, Val(false), Val(true), tA, tB, cA, cB, m, n, k, alpha, A, B, beta, C) :
        _cmplx_blk_conj(nr, Val(false), Val(false), tA, tB, cA, cB, m, n, k, alpha, A, B, beta, C)
end
@inline function _cmplx_blk_conj(
        ::Val{NR}, ::Val{A1}, ::Val{AR}, tA::Bool, tB::Bool, cA::Bool, cB::Bool,
        m::Int, n::Int, k::Int, alpha, A, B, beta, C
    ) where {NR, A1, AR}
    return if cA
        cB ? _gemm_cmplx_impl!(Val(-1), Val(-1), Val(NR), Val(A1), Val(AR), tA, tB, m, n, k, alpha, A, B, beta, C) :
            _gemm_cmplx_impl!(Val(-1), Val(1), Val(NR), Val(A1), Val(AR), tA, tB, m, n, k, alpha, A, B, beta, C)
    else
        cB ? _gemm_cmplx_impl!(Val(1), Val(-1), Val(NR), Val(A1), Val(AR), tA, tB, m, n, k, alpha, A, B, beta, C) :
            _gemm_cmplx_impl!(Val(1), Val(1), Val(NR), Val(A1), Val(AR), tA, tB, m, n, k, alpha, A, B, beta, C)
    end
end

# ── Vectorized complex-pack helpers ──────────────────────────────────────────────────────────
# The blocked path's small-n loss was pack+scale overhead (MEASURED 40% of runtime at n=32 F64, 84%
# F32; only 3.3% at n=512). The packs are now vectorized: A's de-interleave is a contiguous Vec{2W}
# load + shuffle (`_pack_A_cmplx_simd!`, used by `_pack_A_cmplx!`), B's is an `@simd ivdep` split into
# the contiguous BpR/BpI panels. Structure stays blocked (pack B ONCE, reuse) — streaming B instead
# was tried and LOST (re-reads B per row-tile: ~0.45 on Zen3). Complex `_scale_C!` is vectorized too.

# Deinterleave a Vec{2W} [r i r i…] into (reals, imags) via one shuffle each (indices fold at compile).
@inline @generated function _deint_cmplx(av::Vec{N, T}) where {N, T}
    W = N ÷ 2
    ev = Expr(:tuple, (2 * (i - 1) for i in 1:W)...); od = Expr(:tuple, (2 * (i - 1) + 1 for i in 1:W)...)
    return :($(Expr(:meta, :inline)); (shufflevector(av, Val($ev)), shufflevector(av, Val($od))))
end

# Parity-preserving halving reduce: an interleaved [even,odd,even,odd,…] partial-product Vec{N}
# (N a power of 2 ≥ 2) → Vec{2} = [Σ even-lanes, Σ odd-lanes]. Each level halves-and-adds; every half
# has even length down to width 2, so even/odd lane parity is preserved at every step. Replaces
# `_deint_cmplx` + two full-width horizontal `sum`s in the complex dot / gemv-T epilogue: strictly
# fewer shuffles (the first fold of a multi-register Vec, e.g. Vec{16,F64}=2 zmm, is a bare add), and
# it dominates the reduction cost that swamps the tiny main loop at small m. Fable-designed 2026-07-14.
# CRITICAL — the `Expr(:meta, :inline)` in the RETURNED BODY is load-bearing, not decoration: on Julia
# 1.12 the surface `@inline` does NOT propagate into a @generated function's CodeInfo, so without it every
# call site emits a real out-of-line call that passes the `Vec` argument BY POINTER. That forces the
# caller's SIMD accumulators into stack slots, and LLVM hoists the slot stores into the LOOP HEADER — the
# complex gemv-T/C loop opened with ~1 KiB of `vmovupd [rsp+…], zmm` per iteration and ran at a flat
# ~17 GB/s (vs 55-63 GB/s cache-resident for OpenBLAS) at EVERY size. Adding the meta: 0.26-0.64 → 1.06-1.37
# vs OB. Any @generated helper taking/returning a Vec MUST carry it (Fable-diagnosed 2026-07-25).
@inline @generated function _fold2_cmplx(v::Vec{N, T}) where {N, T}
    body = :v; n = N
    while n > 2
        h = n ÷ 2
        lo = Expr(:tuple, (0:(h - 1))...); hi = Expr(:tuple, (h:(n - 1))...)
        body = :(shufflevector($body, Val($lo)) + shufflevector($body, Val($hi)))
        n = h
    end
    return :($(Expr(:meta, :inline)); $body)
end
# Inverse of _deint_cmplx: interleave separate re/im W-vectors back to a Vec{2W} (re,im,re,im,…).
@inline @generated function _intlv_cmplx(vr::Vec{W, T}, vi::Vec{W, T}) where {W, T}
    ilv = Expr(:tuple, (iseven(l) ? l ÷ 2 : W + l ÷ 2 for l in 0:(2W - 1))...)
    return :($(Expr(:meta, :inline)); shufflevector(vr, vi, Val($ilv)))
end

# Vectorized A-pack (tA='N', contiguous columns, mr a multiple of W): load Vec{2W} chunks of each
# column, deinterleave → real panel ApR / imag panel ApI. The partial last panel uses masked loads and is zero-padded.
function _pack_A_cmplx_simd!(
        ApR::Vector{T}, ApI::Vector{T}, A, ic::Int, pc::Int,
        mce::Int, kce::Int, mr::Int
    ) where {T}
    W = _vwidth(T); sz = sizeof(T); lda = stride(A, 2); np = cld(mce, mr)
    clane = Vec(ntuple(l -> (l + 1) >> 1, Val(2W)))      # 1,1,2,2,…: the complex row of each real/imag lane
    GC.@preserve A ApR ApI begin
        Aptr = Ptr{T}(pointer(A)); PR = pointer(ApR); PI = pointer(ApI)
        @inbounds for pi in 0:(np - 1)
            base = pi * mr * kce; r0 = ic + pi * mr
            if pi * mr + mr <= mce                       # full panel — vectorized deinterleave
                for p in 0:(kce - 1)
                    col = 2 * (r0 + (pc + p) * lda); dst = base + p * mr
                    o = 0
                    while o < mr
                        ar, ai = _deint_cmplx(vload(Vec{2W, T}, Aptr + (col + 2 * o) * sz))
                        vstore(ar, PR + (dst + o) * sz); vstore(ai, PI + (dst + o) * sz)
                        o += W
                    end
                end
            else                                         # partial panel — masked loads, zero-padded rows
                rem = mce - pi * mr                      # complex rows of A left in this panel (< mr)
                for p in 0:(kce - 1)
                    col = 2 * (r0 + (pc + p) * lda); dst = base + p * mr
                    o = 0
                    while o < mr
                        vm = clane <= (rem - o)          # real/imag lanes of the complex rows that exist
                        ar, ai = _deint_cmplx(vload(Vec{2W, T}, Aptr + (col + 2 * o) * sz, vm))
                        vstore(ar, PR + (dst + o) * sz); vstore(ai, PI + (dst + o) * sz)
                        o += W
                    end
                end
            end
        end
    end
    return
end
# _pack_A_cmplx_simd! with a complex scale s=(sr,si) FOLDED into the store (PR=ar·sr−ai·si, PI=ar·si+ai·sr)
# — one pass replaces pack + a separate _scale_pack_cmplx! pass for the fused two-product driver's α≠1
# (contiguous X only; the fused kernel bakes α into the X-pack since its 2-product microkernel can't apply
# it at the store). Saves a full re-read+re-write of the pack per kc-block. Deinterleave = _pack_A_cmplx_simd!.
function _pack_A_cmplx_simd_scaled!(
        ApR::Vector{T}, ApI::Vector{T}, A, ic::Int, pc::Int,
        mce::Int, kce::Int, mr::Int, sr::T, si::T
    ) where {T}
    W = _vwidth(T); sz = sizeof(T); lda = stride(A, 2); np = cld(mce, mr)
    svr = Vec{W, T}(sr); svi = Vec{W, T}(si)
    GC.@preserve A ApR ApI begin
        Aptr = Ptr{T}(pointer(A)); PR = pointer(ApR); PI = pointer(ApI)
        @inbounds for pi in 0:(np - 1)
            base = pi * mr * kce; r0 = ic + pi * mr
            if pi * mr + mr <= mce
                for p in 0:(kce - 1)
                    col = 2 * (r0 + (pc + p) * lda); dst = base + p * mr
                    o = 0
                    while o < mr
                        ar, ai = _deint_cmplx(vload(Vec{2W, T}, Aptr + (col + 2 * o) * sz))
                        nar = muladd(svr, ar, -(svi * ai)); nai = muladd(svr, ai, svi * ar)
                        vstore(nar, PR + (dst + o) * sz); vstore(nai, PI + (dst + o) * sz)
                        o += W
                    end
                end
            else
                for p in 0:(kce - 1), r in 0:(mr - 1)
                    lr = pi * mr + r; idx = base + p * mr + r + 1
                    if lr < mce
                        v = A[ic + lr + 1, pc + p + 1]; re = real(v); im = imag(v)
                        ApR[idx] = sr * re - si * im; ApI[idx] = sr * im + si * re
                    else
                        ApR[idx] = zero(T); ApI[idx] = zero(T)
                    end
                end
            end
        end
    end
    return
end

# One W×W COMPLEX transpose-pack block: load W interleaved Vec{2W} column-chunks of A (column r at
# +2r·lda reals), _deint_cmplx each → W real + W imag Vec{W}s, run the _tblk! shuffle butterfly on both
# sets, store transposed row pp at dstR/dstI + pp·mrstride. No α (scaled at store), no conj (kernel SA
# sign). lda in COMPLEX elements. Fable-designed 2026-07-06 (== scalar ref over 288 shape/offset cases).
@generated function _tblk_cmplx!(
        dstR::Ptr{T}, dstI::Ptr{T}, src::Ptr{T}, lda::Int,
        mrstride::Int, ::Val{W}
    ) where {T, W}
    sz = sizeof(T); q = Int(round(log2(W)))
    body = quote end
    curR = [Symbol(:r_, r) for r in 0:(W - 1)]
    curI = [Symbol(:i_, r) for r in 0:(W - 1)]
    for r in 0:(W - 1)
        push!(
            body.args, :(
                ($(curR[r + 1]), $(curI[r + 1])) =
                    _deint_cmplx(vload(Vec{$(2W), $T}, src + $(2r) * lda * $sz))
            )
        )
    end
    for stage in 0:(q - 1)
        s = 1 << stage
        nxtR = [Symbol(:sr, stage, :_, i) for i in 0:(W - 1)]
        nxtI = [Symbol(:si, stage, :_, i) for i in 0:(W - 1)]
        for i in 0:(W - 1)
            if (i & s) == 0
                j = i | s
                lo = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + w : W + blk * 2s + (w - s)), W)
                hi = ntuple(e0 -> (e = e0 - 1; blk = e ÷ (2s); w = e % (2s); w < s ? blk * 2s + s + w : W + blk * 2s + s + (w - s)), W)
                push!(body.args, :($(nxtR[i + 1]) = shufflevector($(curR[i + 1]), $(curR[j + 1]), Val($lo))))
                push!(body.args, :($(nxtR[j + 1]) = shufflevector($(curR[i + 1]), $(curR[j + 1]), Val($hi))))
                push!(body.args, :($(nxtI[i + 1]) = shufflevector($(curI[i + 1]), $(curI[j + 1]), Val($lo))))
                push!(body.args, :($(nxtI[j + 1]) = shufflevector($(curI[i + 1]), $(curI[j + 1]), Val($hi))))
            end
        end
        curR = nxtR; curI = nxtI
    end
    for pp in 0:(W - 1)
        push!(body.args, :(vstore($(curR[pp + 1]), dstR + $pp * mrstride * $sz)))
        push!(body.args, :(vstore($(curI[pp + 1]), dstI + $pp * mrstride * $sz)))
    end
    push!(body.args, :(return nothing))
    return body
end
# Vectorized split A-pack for tA (op(A)=Aᵀ/Aᴴ, contiguous columns, mr a multiple of W): op(A)[gi,gp] =
# A[gp,gi] would read A's rows (strided) — the old scalar fallback. Instead read W contiguous A-columns
# (op(A) rows), W contraction-rows at a time, deint+transpose the W×W block into ApR/ApI. Partial panels
# / contraction tail stay scalar (zero-padded). No α, no conj (both applied downstream).
@inline function _pack_A_cmplx_simd_T!(
        ApR::Vector{T}, ApI::Vector{T}, A, ic::Int, pc::Int,
        mce::Int, kce::Int, mr::Int
    ) where {T}
    W = _vwidth(T); sz = sizeof(T); lda = stride(A, 2)
    np = cld(mce, mr); kfull = (kce ÷ W) * W; sub = mr ÷ W
    GC.@preserve A ApR ApI begin
        Aptr = Ptr{T}(pointer(A)); PR = pointer(ApR); PI = pointer(ApI)
        @inbounds for pi in 0:(np - 1)
            base = pi * mr * kce
            if pi * mr + mr <= mce                       # full panel — W×W register transposes
                for ri in 0:(sub - 1)
                    r0 = pi * mr + ri * W                # op(A) row offset within the block
                    p = 0
                    while p < kfull
                        src = Aptr + 2 * ((ic + r0) * lda + (pc + p)) * sz   # A[pc+p, ic+r0]
                        doff = base + p * mr + ri * W
                        _tblk_cmplx!(PR + doff * sz, PI + doff * sz, src, lda, mr, Val(W))
                        p += W
                    end
                    while p < kce                        # contraction tail — scalar
                        for r in 0:(W - 1)
                            v = A[pc + p + 1, ic + r0 + r + 1]
                            idx = base + p * mr + ri * W + r + 1
                            ApR[idx] = real(v); ApI[idx] = imag(v)
                        end
                        p += 1
                    end
                end
            else                                         # partial panel — scalar, zero-padded
                for p in 0:(kce - 1), r in 0:(mr - 1)
                    lr = pi * mr + r; idx = base + p * mr + r + 1
                    if lr < mce
                        v = A[pc + p + 1, ic + lr + 1]; ApR[idx] = real(v); ApI[idx] = imag(v)
                    else
                        ApR[idx] = zero(T); ApI[idx] = zero(T)
                    end
                end
            end
        end
    end
    return
end

# One store epilogue of `_uker_cmplx!` for fixed switches (B0: β=0 overwrite; A1: α=1; AR: α real;
# TRI: triangle-masked store). Returns an expression over the generator's local names. Defined before
# the generator, which calls it.
function _uker_cmplx_epilogue(T, W, MR, NR, B0, A1, AR, TRI, FULL, swp, signt)
    sz = sizeof(T); V2W = Vec{2W, T}
    body = quote end
    (A1 && B0) || push!(body.args, :(avr = $V2W(alr)))                  # α_re broadcast (all but A1-overwrite)
    AR || push!(body.args, :(aialt = $V2W(ali) * $V2W($signt)))         # (−α_im,α_im,…): complex-α cross term
    for j in 1:NR
        stores = quote end
        TRI && push!(stores.args, :(thr = d0 + $(j - 1)))               # tri-store threshold for this column
        for mi in 1:MR
            # The accumulator is already interleaved, so the stores need no shuffle.
            cacc = Symbol(:c, mi, :_, j)
            mk = TRI ? :mkl : Symbol(:m2, mi)                           # TRI ⇒ per-tile edge∧triangle mask (mkl)
            q = :(cbase + $(j - 1) * ldc2 + $((mi - 1) * W * 2 * sz))
            vst(v) = FULL ? :(vstore($v, qq)) : :(vstore($v, qq, $mk))   # FULL ⇒ unmasked store/C-load
            cvl = FULL ? :(vload($V2W, qq)) : :(vload($V2W, qq, $mk))
            if B0 && A1                                                  # β=0, α=1: store the accumulator as-is
                st = vst(cacc)
            elseif B0                                                    # β=0: resv = α·z (real: 1 mul; complex: +cross)
                st = AR ? vst(:(avr * $cacc)) :
                    :(
                        let ziv = $cacc
                            $(vst(:(muladd(ziv, avr, shufflevector(ziv, Val($swp)) * aialt))))
                    end
                    )
            else                                                         # accumulate: resv = C + α·z; C folds into the FMA addend
                st = AR ? vst(:(muladd($cacc, avr, $cvl))) :
                    :(
                        let ziv = $cacc
                            $(vst(:(muladd(ziv, avr, muladd(shufflevector(ziv, Val($swp)), aialt, $cvl)))))
                    end
                    )
            end
            if TRI                                                       # edge mask ∧ triangle: upper keep row≤thr, lower row≥thr
                trik = :(
                    $(Symbol(:m2, mi)) & (
                        upper ? (lanes2 < 2 * (thr - $((mi - 1) * W) + 1)) :
                            (lanes2 >= 2 * (thr - $((mi - 1) * W)))
                    )
                )
                push!(
                    stores.args, :(
                        let qq = $q, mkl = $trik
                            $st
                        end
                    )
                )
            else
                push!(
                    stores.args, :(
                        let qq = $q
                            $st
                        end
                    )
                )
            end
        end
        push!(
            body.args, :(
                if $(j - 1) < nre
                    $stores
                end
            )
        )
    end
    return body
end

# ── Complex UNPACKED path for TINY n (tA='N') ────────────────────────────────────────────────
# For very small cache-resident complex GEMM the blocked machinery (pack + mr-tile masking) doesn't
# amortize: read A/B directly and de-interleave A's [r i r i…] columns IN the k-loop (2 shuffles per
# A-vector). Addressing via lda (not a packed panel) makes MR FREE → the row remainder uses a Val(1)
# single-vector tile (masking waste ≤ one W-vector, not a whole padded mr-tile — decisive for tiny F32
# where mr=32). Wins ONLY at tiny n (the per-panel re-deinterleave costs n/nr× — it loses to blocked by
# n≈16 on AVX2), so the cutoff is small (esp. W=4). tA='N' required (contiguous A columns for the load).
@generated function _uker_cmplx!(
        C::Ptr{T}, ldc::Int, A::Ptr{T}, lda::Int, ir::Int,
        B::Ptr{T}, ldb::Int, jr::Int, k::Int, alr::T, ali::T, mre::Int, nre::Int,
        ::Val{F}, d0::Int, upper::Bool, b0::Bool, a1::Bool, ar::Bool, tri::Bool
    ) where {T, F}
    # NOTE: no default args — they generate default-arg TRAMPOLINE methods that juliac's --trim verifier
    # cannot resolve through this @generated function (unresolved invoke ::Any → .so build fails). Every
    # call site MUST pass every argument explicitly. (Regression guard: bench/juliac build.)
    #
    # THE SIX COMPILE-TIME SWITCHES ARRIVE AS ONE TUPLE, `F = (MR, NR, TB, SA, SB, FULL)`, not as `::Val`
    # arguments: a generator marks its arguments `@nospecialize` but can record that only for the first
    # 32, and separate switches pushed this generator past it. They are the switches the k-loop depends
    # on. The store-only switches `b0` (β=0: overwrite C), `a1` (α=1), `ar` (α real) and `tri` (store
    # only the `upper`/lower triangle from diagonal offset `d0`) are runtime values: see the epilogue.
    MR, NR, TB, SA, SB, FULL = F
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}; V2W = Vec{2W, T}
    # (`ilv`, the split→interleaved shuffle, was removed with the split accumulators — see below.)
    swp = Expr(:tuple, (l ⊻ 1 for l in 0:(2W - 1))...)                       # (1,0,3,2,…): swap re/im pairs
    signt = Expr(:tuple, (iseven(l) ? :(-one($T)) : :(one($T)) for l in 0:(2W - 1))...)  # (−1,1,−1,1,…)
    lanetuple = Expr(:tuple, (0:(2W - 1))...)
    # NO `Expr(:meta, :inline)` here, DELIBERATELY — it was tried and measured NULL on this kernel
    # (2026-08-15), unlike the `_deint_cmplx`/`_intlv_cmplx` generators above where it is load-bearing.
    # The hypothesis came from a static opcode histogram showing 6 `pop` + 30 `mov` outside the k-loop,
    # read as "the microkernel is not inlined". That was an ARTIFACT: `code_native` compiles the function
    # STANDALONE, so it always emits a full register save/restore frame regardless of how it is inlined
    # at its real call sites. Adding the meta moved zgemm@32 by 0.2% (6.563 → 6.552 µs) and made n=24/40
    # slightly worse. Do not re-add it without a live A/B — and do not read a standalone disassembly as
    # evidence about the shipped call graph.
    body = quote end
    # FULL (all mr rows valid): unmasked loads/stores — drops a vmaskmov from the hot loop. Edge tiles mask.
    FULL || push!(body.args, :(lanes2 = Vec{$(2W), Int}($lanetuple)))
    FULL || for mi in 1:MR
        push!(body.args, :($(Symbol(:m2, mi)) = lanes2 < 2 * (mre - $((mi - 1) * W))))
    end
    # ── INTERLEAVED accumulators + SWAP-ADJACENT, not split accumulators + DEINTERLEAVE ──────────────
    # Was: two Vec{W} accumulators per cell (cr, ci), fed by `_deint_cmplx(av)` — TWO cross-lane
    # shufflevectors per A-load, inside the k-loop — and re-interleaved with a THIRD shuffle per cell in
    # the store epilogue. Now: one Vec{2W} accumulator per cell held in the interleaved [r i r i…]
    # domain, fed by ONE within-lane swap-adjacent shuffle, and stored with no interleave at all.
    #
    # WHY, measured (Zen3 2026-08-28). `kernel_report` on this kernel: 34 shuffle ops to 48 FP vector
    # ops (0.71), against 0.25 for the real `_microkernel!`. The comment further down attributed the
    # ~124 cycles/tile of excess to PER-TILE boundary setup; `bench/probes/zgemm32_k_scaling.jl`
    # falsifies that — holding the kernel fixed and varying only k, cost per useful flop is FLAT
    # (0.2018 -> 0.1987 ns/flop from k=32 to k=256, a 1.5% drop where a fixed per-tile cost would have
    # amortised ~28%). The excess scales with k, so it is IN-LOOP: the shuffles, not the boundary.
    #
    # Flop count is UNCHANGED: 2 FMAs on Vec{2W} == the 4 FMAs on Vec{W} they replace, and the register
    # footprint is the same (one Vec{2W} == two Vec{W}). The trade is 2 cross-lane shuffles -> 1
    # within-lane shuffle + at most 1 sign multiply, plus MR*NR epilogue interleaves -> 0.
    # This is the idiom `_scal_cmplx_simd!`/`_axpy_cmplx_simd!` already use (kb: "one shuffle vs 3 for
    # deinterleave"); the gemm tile simply never adopted it.
    #
    # ⚠ SUMMATION ORDER changes in the imaginary lane: it now accumulates ai·br before ar·bi (the split
    # form did the reverse). Same operations, same count, re-associated — so results can differ in the
    # last ulp. gemm carries no bit-identity invariant (unlike LU); the suite compares against OpenBLAS
    # with a tolerance. The REAL lane's order is unchanged.
    _sgn(v) = v == 1 ? :(one($T)) : :(-one($T))
    sgnA = Expr(:tuple, (iseven(l) ? :(one($T)) : _sgn(SA) for l in 0:(2W - 1))...)
    sgnB = Expr(:tuple, (iseven(l) ? _sgn(-SA * SB) : _sgn(SB) for l in 0:(2W - 1))...)
    needA = SA != 1                       # all-ones ⇒ skip the multiply entirely (the SA=1 common case)
    needB = !(-SA * SB == 1 && SB == 1)
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V2W)))
    end
    inner = quote end
    for mi in 1:MR
        aoff = :((2 * (ir + $((mi - 1) * W)) + p * lda * 2) * $sz)
        aload = FULL ? :(vload($V2W, A + $aoff)) : :(vload($V2W, A + $aoff, $(Symbol(:m2, mi))))
        push!(inner.args, :($(Symbol(:av, mi)) = $aload))
        push!(inner.args, :($(Symbol(:as, mi)) = shufflevector($(Symbol(:av, mi)), Val($swp))))
        # Conjugation signs fold into A (MR ops per k-step), NOT into the B broadcasts (NR ops). MR=1
        # and NR=4 in the shape that matters, so this is 4x fewer sign multiplies.
        needA && push!(inner.args, :($(Symbol(:aA, mi)) = $(Symbol(:av, mi)) * $V2W($sgnA)))
        needB && push!(inner.args, :($(Symbol(:aB, mi)) = $(Symbol(:as, mi)) * $V2W($sgnB)))
    end
    _asymA(mi) = needA ? Symbol(:aA, mi) : Symbol(:av, mi)
    _asymB(mi) = needB ? Symbol(:aB, mi) : Symbol(:as, mi)
    # OOB FIX (direct-read B has NO padding, unlike a packed panel): the k-loop must not read columns
    # past the last valid one on a PARTIAL tile (nre < NR). The store epilogue already masks `j-1 ≥ nre`,
    # so clamping the READ column is sufficient — those lanes are computed and then discarded. Without the
    # clamp this walks off the caller's array: harmless when it lands in mapped memory, a SEGFAULT when it
    # crosses an unmapped page (flaky; reproduced via complex gebrd's trailing gemm). Same bug class as the
    # real path's direct-read fix — see kb `directb-masked-oob-guardpage`. The clamped column base is
    # loop-invariant, so hoist it out of the k-loop and add only the k-step inside.
    # BOUNDARY LEAN (per-tile, not per-k). The clamped form costs one `min` AND one `imul` per column,
    # every tile. On the FULL-COLUMN case (nre == NR) the clamp never bites, so the bases are simply
    # consecutive columns — an arithmetic progression: ONE multiply, then adds. That case is the
    # overwhelming majority (at n=32, NR=4 there are 8 full column-blocks and 0 partial ones).
    # This matters because the per-tile boundary IS the tiny-n gap: on Zen3 at n=32 the shape is
    # mr=4 x NR=4 => 64 tiles/call, math 256 cycles/tile, measured 380 => ~124 cycles/tile of boundary,
    # ~33% of the hot call. AOCL's `bli_zgemmsup_rv_zen_asm_3x4m` runs ~15 cycles/tile with ZERO imul on
    # its per-tile path, and 64 x the difference accounts for essentially the whole 17.9% Zen3 miss.
    # NOT gated on `Val{FULL}`: FULL means all mr ROWS are valid (mre == mr) and says nothing about
    # COLUMNS. A runtime branch on `nre` keeps this off the Val axis — another Val would double the
    # kernel's compiled copies.
    let fastb = quote end, slowb = quote end
        for j in 1:NR
            if j == 1
                push!(
                    fastb.args, :(
                        $(Symbol(:bb, 1)) =
                            $(TB ? :(B + 2 * jr * $sz) : :(B + 2 * jr * ldb * $sz))
                    )
                )
            else
                push!(fastb.args, :($(Symbol(:bb, j)) = $(Symbol(:bb, 1)) + $(j - 1) * bstepc))
            end
            jcx = :(jr + min($(j - 1), nre - 1))
            push!(
                slowb.args, :(
                    $(Symbol(:bb, j)) =
                        $(TB ? :(B + 2 * $jcx * $sz) : :(B + 2 * $jcx * ldb * $sz))
                )
            )
        end
        push!(body.args, :(bstepc = $(TB ? :(2 * $sz) : :(2 * ldb * $sz))))
        push!(body.args, Expr(:if, :(nre >= $NR), fastb, slowb))
    end
    for j in 1:NR
        bstep = TB ? :(2 * p * ldb * $sz) : :(2 * p * $sz)
        push!(inner.args, :($(Symbol(:bp, j)) = $(Symbol(:bb, j)) + $bstep))
        push!(inner.args, :($(Symbol(:br, j)) = $V2W(unsafe_load($(Symbol(:bp, j))))))
        push!(inner.args, :($(Symbol(:bi, j)) = $V2W(unsafe_load($(Symbol(:bp, j)) + $sz))))
        for mi in 1:MR
            c = Symbol(:c, mi, :_, j); br = Symbol(:br, j); bi = Symbol(:bi, j)
            # even lane: ar·br − SA·SB·ai·bi   odd lane: SA·ai·br + SB·ar·bi   — the signs live in aA/aB
            push!(inner.args, :($c = muladd($(_asymA(mi)), $br, $c)))
            push!(inner.args, :($c = muladd($(_asymB(mi)), $bi, $c)))
        end
    end
    push!(
        body.args, quote                                # k-reduction: 4 FMA/cell (complex) → @simd ivdep
            @inbounds @simd ivdep for p in 0:(k - 1)          # lets LLVM software-pipeline (register accs, no
                $inner                                        # in-loop memory dep; stores are in the epilogue).
            end                                               # FMA-density win — helps complex, would regress
        end
    )                                                  # the 1-FMA/cell real _microkernel_unpacked! (kb).
    # Store epilogue (OB's structure): interleave the split acc → zi=[zr,zi,…], then fold α (and, when
    # accumulating, C) into an FMA chain in the INTERLEAVED domain. REAL α ⇒ one FMA `zi·αr (+C)` (no
    # swap); complex α ⇒ add the cross term via a swapped-lane FMA with alternating-sign αi. The C load is
    # the FMA's addend memory operand (β=1 costs 0 extra instructions — OB parity; not a separate load+add).
    # BOUNDARY LEAN, epilogue side: the C address was recomputed per (mi,j) as
    # `((jr + j-1)*ldc*2 + 2*(ir + (mi-1)*W)) * sz` — MR*NR multiplies by `ldc` per tile. Hoist the
    # tile base and the column stride so the per-cell offsets are compile-time constants times one
    # runtime stride, i.e. ONE multiply per tile instead of MR*NR. Bit-identical: the expression is
    # just the same sum re-associated with the loop-invariant part factored out.
    push!(body.args, :(cbase = C + ((jr * ldc + ir) * 2) * $sz))
    push!(body.args, :(ldc2 = ldc * 2 * $sz))
    # The epilogue switches are RUNTIME values, one branch per tile after the k-loop: each variant
    # below is generated once and the branch picks it. They change only the stores, so the k-loop is
    # the same code either way, and keeping them off the `Val` axis divides this kernel's compiled
    # copies by up to 16. TRI needs masked stores, so a FULL tile has no triangle variant.
    _epi(B0, A1, AR, TRI) = _uker_cmplx_epilogue(T, W, MR, NR, B0, A1, AR, TRI && !FULL, FULL, swp, signt)
    _sel(TRI) = quote
        if b0 & a1
            $(_epi(true, true, true, TRI))
        elseif b0 & ar
            $(_epi(true, false, true, TRI))
        elseif b0
            $(_epi(true, false, false, TRI))
        elseif ar
            $(_epi(false, false, true, TRI))
        else
            $(_epi(false, false, false, TRI))
        end
    end
    push!(body.args, FULL ? _sel(false) : Expr(:if, :tri, _sel(true), _sel(false)))
    push!(body.args, :(return nothing))
    return body
end
# NR for the unpacked complex kernel: the mid-n bases (ztrsm/ztrmm off-diagonal, small zherk) run ~100%
# of their flops here and are LATENCY-bound — NR=4 gives only 8 accumulator chains ≈ Zen3's lat×tput
# (zero slack). NR=6 → 12 chains (fits 16 ymm: 12 accs + ar/ai + br/bi) hides the FMA latency. Tiny-n
# keeps NR=4 (NR=6's column remainder wastes more than the extra chains buy). Cutoff is per-box.
# PDM: Derived — formula over detected consts: `_W64 == 4 ? 48 : typemax(Int`
# ⚠ UNREACHABLE THROUGH THE ROUTE ON EVERY FLEET BOX, so tuning it changes nothing by itself. The
# unpacked kernel is selected first, by `max(m, n, k) <= _CGEMM_UNPACK_MAX`, and only then does this
# cut pick the tile width — so the NR=6 arm needs `_CGEMM_UNPACK_MAX >= _CUKER_NR6_MIN`. Measured:
# AVX2 40 < 48, AVX-512 and NEON `typemax`. The arm is still reached by `_EXPINT[3]`, which forces
# the width 6, and by direct callers such as `src/verify.jl`. Raising it requires raising
# `_CGEMM_UNPACK_MAX` past it in the same change, or the knob is inert.
const _CUKER_NR6_MIN = @load_preference("cuker_nr6_min", _W64 == 4 ? 48 : typemax(Int))::Int
# TB/SA/SB are Val TYPE-PARAMS (not value args) so the trimmer union-splits _uker_sweep! into concrete
# methods — a value `tB ? Val(true) : Val(false)` reaching `_uker_cmplx!`'s flag tuple through an untyped
# arg is an "unresolved call" for --trim (the zgemm_64_/cgemm_64_ trim failure). Mirrors the real path.
@inline function _uker_sweep!(
        ::Val{NR}, Cp, ldc, Ap, lda, Bp, ldb, m::Int, n::Int, k::Int,
        alr, ali, W::Int, mr::Int, ::Val{TB}, ::Val{SA}, ::Val{SB},
        b0::Bool, a1::Bool, ar::Bool
    ) where {NR, TB, SA, SB}
    jr = 0
    # The kernel reads B one column block at a time, and a column of k entries is a run of a few cache
    # lines: too short for the hardware prefetcher, so with B out of cache each block would open with
    # misses that hold up every multiply-add. Each block therefore asks for the next block's columns.
    # One request per line is W/(8m) of the block's multiply-adds; below m = 4W that share is above
    # 1/32 and the requests are left out.
    pfB = !TB && m >= 4W
    cb = 2 * ldb * sizeof(eltype(Bp)); kb = 2 * k * sizeof(eltype(Bp))
    while jr < n
        nre = min(NR, n - jr)
        if pfB
            pb = Bp + (jr + NR) * cb; pe = Bp + min(jr + 2NR, n) * cb
            while pb < pe
                o = 0
                while o < kb
                    _prefetch(pb + o); o += 64
                end
                pb += cb
            end
        end
        ir = 0
        while ir < m
            mre = min(mr, m - ir)
            nrv = cld(mre, W)
            if nrv >= _CMR
                if mre == mr                                         # full-row interior tile → unmasked
                    _uker_cmplx!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alr, ali, mre, nre,
                        Val((_CMR, NR, TB, SA, SB, true)), 0, true, b0, a1, ar, false
                    )
                else
                    _uker_cmplx!(
                        Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alr, ali, mre, nre,
                        Val((_CMR, NR, TB, SA, SB, false)), 0, true, b0, a1, ar, false
                    )
                end
            else
                _uker_cmplx!(
                    Cp, ldc, Ap, lda, ir, Bp, ldb, jr, k, alr, ali, mre, nre,
                    Val((1, NR, TB, SA, SB, false)), 0, true, b0, a1, ar, false
                )
            end
            ir += nrv >= _CMR ? mr : W
        end
        jr += NR
    end
    return
end
# Trim-safe flag resolution: `tB` reaches `_uker_sweep!` as a CONCRETE Val through a 2-way branch, so
# each leaf call has fully-concrete Val args → resolved for --trim. REQUIRED for zgemm_64_/cgemm_64_ (LBT).
@inline _res_tb!(nr, Cp, ldc, Ap, lda, Bp, ldb, m, n, k, alr, ali, W, mr, tB::Bool, sa, sb, b0, a1, ar) =
    tB ? _uker_sweep!(nr, Cp, ldc, Ap, lda, Bp, ldb, m, n, k, alr, ali, W, mr, Val(true), sa, sb, b0, a1, ar) :
    _uker_sweep!(nr, Cp, ldc, Ap, lda, Bp, ldb, m, n, k, alr, ali, W, mr, Val(false), sa, sb, b0, a1, ar)
function _gemm_cmplx_unpacked!(
        ::Val{SA}, ::Val{SB}, tB::Bool, m::Int, n::Int, k::Int,
        alpha, A, B, beta, C, nroute::Int
    ) where {SA, SB}
    nrt = nroute < 0 ? n : nroute
    Tc = eltype(C); T = real(Tc)
    b0 = iszero(beta)
    a = convert(Tc, alpha); alr = real(a); ali = imag(a)
    b0 || _scale_C!(C, m, n, convert(Tc, beta))   # β=0 ⇒ kernel OVERWRITES; β≠0 ⇒ pre-scale then accumulate
    if iszero(alpha) || k == 0
        b0 && _scale_C!(C, m, n, zero(Tc))
        return C
    end
    a1 = isone(a); ar = iszero(ali)               # α=1 ⇒ pure interleave store; α real ⇒ single-FMA fold
    W = _vwidth(T); mr = _CMR * W
    lda = stride(A, 2); ldb = stride(B, 2); ldc = stride(C, 2)
    parA = parent(A); parB = parent(B); parC = parent(C)   # preserve parents, not view wrappers (no box)
    GC.@preserve parA parB parC begin
        Ap = Ptr{T}(pointer(A)); Bp = Ptr{T}(pointer(B)); Cp = Ptr{T}(pointer(C))
        # `_EXPINT[3]` — NR A/B arm: 0 = the route below, 6 = force the NR=6 tile (the only forced
        # width). On AVX-512 `_CNR`=4 and `_CUKER_NR6_MIN`=typemax, so the route never picks NR=6 there.
        # Branch into LITERAL Vals (trim-safe; `Val(_EXPINT[3])` would be a runtime Val — see the
        # pattern note at gemm.jl:707).
        nrsel = @inbounds _EXPINT[3]
        nrsel == 0 || nrsel == 6 || throw(ArgumentError("_EXPINT[3] must be 0 or 6"))
        if nrsel == 6
            _res_tb!(Val(6), Cp, ldc, Ap, lda, Bp, ldb, m, n, k, alr, ali, W, mr, tB, Val(SA), Val(SB), b0, a1, ar)
            # FROM `nrt`: this selects the microkernel's COLUMN TILE WIDTH, so a column band that picked a
            # different one would group its accumulators differently from the undivided problem. Live only
            # where `_CNR != _CNR_SMALL` (AVX2); on AVX-512 `_CUKER_NR6_MIN` is `typemax` and both arms are
            # the same width, which is why Zen4 cannot witness this one.
        elseif max(m, nrt, k) >= _CUKER_NR6_MIN   # full-tile mid-n: NR=6 (latency slack). tiny-n: NR=4.
            _res_tb!(Val(_CNR), Cp, ldc, Ap, lda, Bp, ldb, m, n, k, alr, ali, W, mr, tB, Val(SA), Val(SB), b0, a1, ar)
        else
            _res_tb!(Val(_CNR_SMALL), Cp, ldc, Ap, lda, Bp, ldb, m, n, k, alr, ali, W, mr, tB, Val(SA), Val(SB), b0, a1, ar)
        end
    end
    return C
end
# tA='N' ⇒ SA=1 (conj only rides transA='C', which sets tA); only cB matters.
function _gemm_cmplx_unpacked_go!(
        tB::Bool, cB::Bool, m::Int, n::Int, k::Int, alpha, A, B, beta, C,
        nroute::Int
    )
    return cB ? _gemm_cmplx_unpacked!(Val(1), Val(-1), tB, m, n, k, alpha, A, B, beta, C, nroute) :
        _gemm_cmplx_unpacked!(Val(1), Val(1), tB, m, n, k, alpha, A, B, beta, C, nroute)
end

# ── Karatsuba 3M complex GEMM ────────────────────────────────────────────────────────────────
# C := α·op(A)·op(B) + β·C via THREE real gemms on split re/im: P1=op(Ar)op(Br), P2=op(Ai)op(Bi),
# P3=op(Ar+Ai)op(Br+Bi); then Cᵣ=P1−P2, Cᵢ=P3−P1−P2. 25% fewer real flops than the 4-FMA complex
# kernel AND each pass runs the gating real microkernel (depth-1 FMA chains — the complex kernel is
# depth-2/latency-bound at mid-n). Measured to BEAT OB at mid-n (64×128×64 1.5×, 128³ 1.06×, 160³ 1.28×).
# Conj folds into the imag sign; the transpose rides the real sub-gemms. Error ~5e-16 vs the 4M oracle.
# Deinterleave M (r×c, any column stride) → Xr, Xi (Xi negated if conj), Xs = Xr+Xi (contiguous scratch).
# Write the top-left (r×c) block of the persistent X buffers (leading dim = stride(Xr,2), ≥ r).
function _split3!(Xr, Xi, Xs, M, conj::Bool, r::Int, c::Int)
    Tr = eltype(Xr); s = conj ? -one(Tr) : one(Tr)
    ldm = stride(M, 2); ldx = stride(Xr, 2)         # M col stride (complex, handles strided views); X col stride
    GC.@preserve M Xr Xi Xs begin
        pm = Ptr{Tr}(pointer(M)); pr = pointer(Xr); pi = pointer(Xi); ps = pointer(Xs)
        @inbounds for j in 1:c
            mb = (j - 1) * ldm * 2; xb = (j - 1) * ldx
            @simd for i in 1:r
                re = unsafe_load(pm, mb + 2i - 1); im = s * unsafe_load(pm, mb + 2i)
                unsafe_store!(pr, re, xb + i); unsafe_store!(pi, im, xb + i); unsafe_store!(ps, re + im, xb + i)
            end
        end
    end
    return
end
# Hermitian/symmetric split for 3M hemm/symm side-L: split A_herm (stored `up` triangle) into re/im/sum
# reading the triangle IN PLACE — no materialize, no n² complex scratch. Stored run reads A[i,j] direct
# (contiguous column, @simd); mirror run reads A[j,i] (row j, strided) with im negated for herm; herm
# diagonal → real (im=0). The 3M A-split IS the reflection — deletes the materialize pre-pass that
# dominated small/mid-n hemm/symm. herm=false ⇒ symm (mirror not conjugated).
function _split3_sym!(Xr, Xi, Xs, A, up::Bool, herm::Bool, n::Int)
    Tr = eltype(Xr); ms = herm ? -one(Tr) : one(Tr)
    lda = stride(A, 2); ldx = stride(Xr, 2)
    GC.@preserve A Xr Xi Xs begin
        pa = Ptr{Tr}(pointer(A)); pr = pointer(Xr); pii = pointer(Xi); ps = pointer(Xs)
        @inbounds for j in 1:n
            xb = (j - 1) * ldx; cj = (j - 1) * lda * 2                 # A column j (real offset)
            slo, shi = up ? (1, j) : (j, n)                            # stored rows: read A[i,j] direct
            @simd for i in slo:shi
                re = unsafe_load(pa, cj + 2i - 1); im = unsafe_load(pa, cj + 2i)
                unsafe_store!(pr, re, xb + i); unsafe_store!(pii, im, xb + i); unsafe_store!(ps, re + im, xb + i)
            end
            if herm                                                   # diagonal is real
                unsafe_store!(pii, zero(Tr), xb + j); unsafe_store!(ps, unsafe_load(pr, xb + j), xb + j)
            end
            mlo, mhi = up ? (j + 1, n) : (1, j - 1)                    # mirror rows: read A[j,i] (row j, strided)
            for i in mlo:mhi
                ci = (i - 1) * lda * 2
                re = unsafe_load(pa, ci + 2j - 1); im = ms * unsafe_load(pa, ci + 2j)
                unsafe_store!(pr, re, xb + i); unsafe_store!(pii, im, xb + i); unsafe_store!(ps, re + im, xb + i)
            end
        end
    end
    return
end
# C := α·(P1−P2 + i(P3−P1−P2)) + β·C.  β=0 ⇒ skip the C read (overwrite).
function _combine3!(C, P1, P2, P3, alpha::Tc, beta::Tc, m::Int, n::Int) where {Tc}
    Tr = real(Tc); ar = real(alpha); ai = imag(alpha); br = real(beta); bi = imag(beta); b0 = iszero(beta)
    ldc = stride(C, 2); ldp = stride(P1, 2)   # C col stride (complex); P col stride (real, ≥ m — top-left block)
    GC.@preserve C P1 P2 P3 begin
        pc = Ptr{Tr}(pointer(C)); p1 = pointer(P1); p2 = pointer(P2); p3 = pointer(P3)
        @inbounds for j in 1:n
            cb = (j - 1) * ldc * 2; pb = (j - 1) * ldp
            if b0                                                 # β=0: overwrite (no C read)
                @simd for i in 1:m
                    a = unsafe_load(p1, pb + i); b = unsafe_load(p2, pb + i)
                    zr = a - b; zi = unsafe_load(p3, pb + i) - a - b
                    unsafe_store!(pc, ar * zr - ai * zi, cb + 2i - 1); unsafe_store!(pc, ar * zi + ai * zr, cb + 2i)
                end
            else                                                  # C := α·z + β·C
                @simd for i in 1:m
                    a = unsafe_load(p1, pb + i); b = unsafe_load(p2, pb + i)
                    zr = a - b; zi = unsafe_load(p3, pb + i) - a - b
                    or = unsafe_load(pc, cb + 2i - 1); oi = unsafe_load(pc, cb + 2i)
                    unsafe_store!(pc, ar * zr - ai * zi + br * or - bi * oi, cb + 2i - 1)
                    unsafe_store!(pc, ar * zi + ai * zr + br * oi + bi * or, cb + 2i)
                end
            end
        end
    end
    return
end
# Real gemm on the top-left (m×n) block of persistent max-sized buffers: explicit logical (m,n,k) + the
# matrix's own leading dim, so no per-call wrapping/allocation. Mirrors _gemm_core!'s real dispatch.
# Normalizes too, and must: Strassen and 3M RE-ENTER the drivers from inside with freshly-built
# containers (`_strassen_lvl_scratch`/`_strassen_pad_scratch` hand back `Matrix{Tr}` from the pool, and
# `_gemm_3m!` builds `unsafe_wrap` Arrays), so converting only at `_gemm_core!` would leave
# Matrix×PtrMatrix combinations alive and collect roughly half the specialization collapse.
# `_strassen_rec!`'s broadcast combines (`@. TA = A21 + A22`) keep operating on plain `Matrix` — this
# converts only at the driver call, so that codegen and its large-n gate behaviour are untouched.
# `nroute` is the column count the route is chosen from, for a caller computing a slice of a wider
# problem; see the note on `_gemm_core!`. Default `-1` means "my own `n`", the ordinary case.
@inline function _gemm_real_dims!(
        tA::Bool, tB::Bool, m::Int, n::Int, k::Int, alpha::T, beta::T, A, B, C, nroute::Int = -1
    ) where {T}
    nrt = nroute < 0 ? n : nroute
    if _strided1(A) && _strided1(B) && _strided1(C)
        rA = _root(A); rB = _root(B); rC = _root(C)
        GC.@preserve rA rB rC begin
            if !tA && _use_unpacked(m, nrt, k)
                _gemm_unpacked!(
                    tB ? Val(true) : Val(false), iszero(beta) ? Val(true) : Val(false),
                    m, n, k, alpha, _pm(A), _pm(B), beta, _pm(C), (-1, nrt, -1)
                )
            else
                _gemm_blocked!(tA, tB, m, n, k, alpha, _pm(A), _pm(B), beta, _pm(C))
            end
        end
    elseif !tA && _use_unpacked(m, nrt, k)
        _gemm_unpacked!(
            tB ? Val(true) : Val(false), iszero(beta) ? Val(true) : Val(false),
            m, n, k, alpha, A, B, beta, C, (-1, nrt, -1)
        )
    else
        _gemm_blocked!(tA, tB, m, n, k, alpha, A, B, beta, C)   # blocked also covers the transpose case
    end
    return C
end
# `nroute` reaches the three plane products because each is a full real gemm with its own size-keyed
# routing: `_gemm_real_dims!` asks `_use_unpacked`, whose unpacked and blocked arms differ in alpha
# placement, beta handling and `kc` chunking. A caller computing a column band of a 3M product must
# route the planes from the undivided width or the band's planes are computed by different arithmetic
# than the whole product's. Explicit, not defaulted, for the reason given at `_gemm_cmplx_blocked!`.
function _gemm_3m!(
        tA::Bool, tB::Bool, cA::Bool, cB::Bool, m::Int, n::Int, k::Int, alpha, A, B, beta, C,
        nroute::Int
    )
    Tc = eltype(C); Tr = real(Tc)
    nrt = nroute < 0 ? n : nroute
    ra = size(A, 1); ca = size(A, 2); rb = size(B, 1); cb = size(B, 2)   # stored dims (trans folded by sub-gemm)
    t = _gemm_3m_scratch(Tr, ra * ca, rb * cb, m * n)   # grow-only flat buffers
    GC.@preserve t begin      # view the first r·c as a CONTIGUOUS r×c matrix (ld=r; no strided top-left)
        # `PtrMatrix`, NOT `unsafe_wrap(Array, …)`: an Array header is a heap object, so the old form
        # allocated ~112 B PER WRAP PER CALL in steady state — 9 wraps ≈ 1008 B, measured (zgemm 1056 B,
        # zherk 1008 B, zsyrk 672 B at 6 wraps; `bench/probes/sk8_3m_alloc.jl`). That broke the @noalloc
        # contract on every 3M call and was live on AVX2 from the day 3M shipped, despite the design note
        # calling this path zero-alloc; enabling 3M for W=8 carried it into AVX-512 and the .so, where
        # `juliac/build.jl` does NOT pin `cgemm_3m` (so the branch is no longer trimmed dead).
        # PtrMatrix is isbits ⇒ no header, and `_strided1(::PtrMatrix)` is true, so every consumer keeps
        # the identical fast path: `_split3!`/`_combine3!` only take `pointer`/`stride(·,2)`, and
        # `_gemm_real_dims!` normalizes through `_pm` regardless. The outer `GC.@preserve t` still roots
        # the pooled buffers — which is what needs rooting; the wrapper never did.
        w(i, r, c) = PtrMatrix(pointer(t[i]), r, c, r)
        Ar = w(1, ra, ca); Ai = w(2, ra, ca); As = w(3, ra, ca)
        Br = w(4, rb, cb); Bi = w(5, rb, cb); Bs = w(6, rb, cb)
        P1 = w(7, m, n); P2 = w(8, m, n); P3 = w(9, m, n)
        _split3!(Ar, Ai, As, A, cA, ra, ca); _split3!(Br, Bi, Bs, B, cB, rb, cb)
        o = one(Tr); z = zero(Tr)
        _gemm_real_dims!(tA, tB, m, n, k, o, z, Ar, Br, P1, nrt)
        _gemm_real_dims!(tA, tB, m, n, k, o, z, Ai, Bi, P2, nrt)
        _gemm_real_dims!(tA, tB, m, n, k, o, z, As, Bs, P3, nrt)
        _combine3!(C, P1, P2, P3, convert(Tc, alpha), convert(Tc, beta), m, n)
    end
    return C
end

# ── DUAL gemm: three real products on value/partial planes (docs/src/dual_l3.md) ────────────────────
# `Dual{Tag,V,1}` operands (ForwardDiff extension loaded; `_pairT`): C := α·A·B + β·C with
#     C_v = A_v·B_v          C_p = A_v·B_p + A_p·B_v          (A_p·B_p is ε² and is NEVER formed)
# — the same scaffold as Karatsuba 3M above, minus the sum plane and minus the cancellation, so there is no
# window: the planes come from the same grow-only pool (slots 1,2 / 4,5 / 7,8 of the nine), the products are the
# REAL gemm through `_gemm_core!` (so large n rides Strassen exactly as `A*B` on `Matrix{Float64}` does), and
# the combine applies the dual α, β elementwise over interleaved C. Peak scratch = 6 planes = the byte size of
# the three dual operands themselves (2n² reals each). Conjugation flags are dropped: conj is the identity on
# `Dual <: Real`, the same decision as dotc == dotu (dual.md). A dual α with zero value and a live partial is
# handled by the combine (both parts multiply), which is why this path never quick-returns on `iszero(α)`.
function _split2!(Xv, Xp, M, r::Int, c::Int)   # interleaved pairs → value / partial planes
    Tr = eltype(Xv); ldm = stride(M, 2); ldx = stride(Xv, 2)
    GC.@preserve M Xv Xp begin
        pm = Ptr{Tr}(pointer(M)); pv = pointer(Xv); pp = pointer(Xp)
        @inbounds for j in 1:c
            mb = (j - 1) * ldm * 2; xb = (j - 1) * ldx
            @simd for i in 1:r
                unsafe_store!(pv, unsafe_load(pm, mb + 2i - 1), xb + i)
                unsafe_store!(pp, unsafe_load(pm, mb + 2i), xb + i)
            end
        end
    end
    return
end
# C := α·(P1 + ε·P2) + β·C over interleaved C, α = αv + ε·αp, β = βv + ε·βp.  b0 ⇒ C is not read.
#     C_v = αv·P1 + βv·C_v            C_p = αv·P2 + αp·P1 + βv·C_p + βp·C_v(old)
function _combine_dual!(C, P1, P2, αv::Tr, αp::Tr, βv::Tr, βp::Tr, b0::Bool, m::Int, n::Int) where {Tr}
    ldc = stride(C, 2); ldp = stride(P1, 2)
    GC.@preserve C P1 P2 begin
        pc = Ptr{Tr}(pointer(C)); p1 = pointer(P1); p2 = pointer(P2)
        @inbounds for j in 1:n
            cb = (j - 1) * ldc * 2; pb = (j - 1) * ldp
            if b0
                @simd for i in 1:m
                    a = unsafe_load(p1, pb + i); b = unsafe_load(p2, pb + i)
                    unsafe_store!(pc, αv * a, cb + 2i - 1); unsafe_store!(pc, muladd(αv, b, αp * a), cb + 2i)
                end
            else
                @simd for i in 1:m
                    a = unsafe_load(p1, pb + i); b = unsafe_load(p2, pb + i)
                    ov = unsafe_load(pc, cb + 2i - 1); op = unsafe_load(pc, cb + 2i)
                    unsafe_store!(pc, muladd(αv, a, βv * ov), cb + 2i - 1)
                    unsafe_store!(pc, muladd(αv, b, muladd(αp, a, muladd(βv, op, βp * ov))), cb + 2i)
                end
            end
        end
    end
    return
end
function _gemm_dual3!(tA::Bool, tB::Bool, m::Int, n::Int, k::Int, alpha::P, A, B, beta::P, C) where {P}
    Tr = _pairvT(P)
    # α zero in value AND partial: C := β·C with A and B not referenced, as reference ?gemm has it
    # (they may hold NaN or Inf). The generic loop scales C and returns before it reads either.
    _exactzero(alpha) && return _gemm_generic!(tA, tB, false, false, m, n, k, alpha, A, B, beta, C)
    ra = size(A, 1); ca = size(A, 2); rb = size(B, 1); cb = size(B, 2)   # stored dims (trans folded by sub-gemm)
    t = _gemm_3m_scratch(Tr, ra * ca, rb * cb, m * n)
    GC.@preserve t begin
        w(i, r, c) = PtrMatrix(pointer(t[i]), r, c, r)
        Av = w(1, ra, ca); Ap = w(2, ra, ca); Bv = w(4, rb, cb); Bp = w(5, rb, cb); P1 = w(7, m, n); P2 = w(8, m, n)
        _split2!(Av, Ap, A, ra, ca); _split2!(Bv, Bp, B, rb, cb)
        o = one(Tr); z = zero(Tr)
        _gemm_core_out!(P1, Av, Bv, o, z, tA, tB, false, false)
        _gemm_core_out!(P2, Av, Bp, o, z, tA, tB, false, false)
        _gemm_core_out!(P2, Ap, Bv, o, o, tA, tB, false, false)
        αv, αp = _parts(alpha); βv, βp = _parts(beta)
        _combine_dual!(C, P1, P2, αv, αp, βv, βp, iszero(βv) && iszero(βp), m, n)   # both parts: β = 0 + ε·b reads C
    end
    return C
end

# The route to it, shared by `gemm!` and `_gemm_core!`. `_fh_cgemm_tiny` is reused as the floor below which
# three real sub-gemms plus the O(n²) split and combine lose to the generic loop; measured for dual numbers
# in bench/probes/dual_gemm_check.jl. The extents are those of the undivided problem.
@inline _gemm_pair_ok(C, A, B, m::Int, n::Int, k::Int) =
    _pairT(eltype(C)) && eltype(A) === eltype(C) && eltype(B) === eltype(C) &&
    _strided1(C) && _strided1(A) && _strided1(B) && max(m, n, k) > _fh_cgemm_tiny()
# A frame of its own: `_gemm_core!` is inlined into its callers.
@noinline function _gemm_pair!(tA::Bool, tB::Bool, m::Int, n::Int, k::Int, alpha::P, A, B, beta::P, C) where {P}
    rA = _root(A); rB = _root(B); rC = _root(C)
    GC.@preserve rA rB rC _gemm_dual3!(tA, tB, m, n, k, alpha, _pm(A), _pm(B), beta, _pm(C))
    return C
end

# ── DUAL syrk / trmm / trsm: compositions of the REAL routines on the planes (docs/src/dual_l3.md §2.2–2.4) ──
# Same pool, same split, same combine; the public real entries do the products (so every real fast path — packed
# syrk, the trsm bases, Strassen inside gemm — is inherited). trsm never divides by a dual: X_p = A_v⁻¹(B_p − A_p X_v).
# `_zero_diag!` makes A_p° for diag='U': the partial of an implicit unit diagonal is 0, and the A_p product is
# then a NON-unit trmm.
@inline function _zero_diag!(X, k::Int)
    @inbounds for j in 1:k
        X[j, j] = zero(eltype(X))
    end
    return
end
@inline function _copy_plane!(dst, src, len::Int)     # contiguous planes (ld == rows), so a flat copy
    GC.@preserve dst src unsafe_copyto!(pointer(dst), pointer(src), len)
    return
end
function _combine_dual_tri!(C, P1, P2, αv::Tr, αp::Tr, βv::Tr, βp::Tr, b0::Bool, up::Bool, n::Int) where {Tr}
    ldc = stride(C, 2); ldp = stride(P1, 2)          # the stored triangle only; the other one is never read
    GC.@preserve C P1 P2 begin
        pc = Ptr{Tr}(pointer(C)); p1 = pointer(P1); p2 = pointer(P2)
        @inbounds for j in 1:n
            cb = (j - 1) * ldc * 2; pb = (j - 1) * ldp; lo = up ? 1 : j; hi = up ? j : n
            if b0
                @simd for i in lo:hi
                    a = unsafe_load(p1, pb + i); b = unsafe_load(p2, pb + i)
                    unsafe_store!(pc, αv * a, cb + 2i - 1); unsafe_store!(pc, muladd(αv, b, αp * a), cb + 2i)
                end
            else
                @simd for i in lo:hi
                    a = unsafe_load(p1, pb + i); b = unsafe_load(p2, pb + i)
                    ov = unsafe_load(pc, cb + 2i - 1); op = unsafe_load(pc, cb + 2i)
                    unsafe_store!(pc, muladd(αv, a, βv * ov), cb + 2i - 1)
                    unsafe_store!(pc, muladd(αv, b, muladd(αp, a, muladd(βv, op, βp * ov))), cb + 2i)
                end
            end
        end
    end
    return
end
# C := α·op(A)·op(A)ᵀ + β·C:  value = syrk(A_v);  partial = syr2k(A_v, A_p)  (+ α_p·value through the combine)
function _syrk_dual!(up::Bool, tr::Bool, alpha::P, A, beta::P, C, n::Int) where {P}
    Tr = _pairvT(P); ra = size(A, 1); ca = size(A, 2)
    t = _gemm_3m_scratch(Tr, ra * ca, 0, n * n)
    GC.@preserve t begin
        w(i, r, c) = PtrMatrix(pointer(t[i]), r, c, r)
        Av = w(1, ra, ca); Ap = w(2, ra, ca); P1 = w(7, n, n); P2 = w(8, n, n)
        _split2!(Av, Ap, A, ra, ca)
        ul = up ? 'U' : 'L'; tc = tr ? 'T' : 'N'; o = one(Tr); z = zero(Tr)
        syrk!(P1, Av; uplo = ul, trans = tc, alpha = o, beta = z)
        syr2k!(P2, Av, Ap; uplo = ul, trans = tc, alpha = o, beta = z)
        αv, αp = _parts(alpha); βv, βp = _parts(beta)
        _combine_dual_tri!(C, P1, P2, αv, αp, βv, βp, iszero(βv) && iszero(βp), up, n)
    end
    return C
end
# B := α·op(A)·B (side L) / α·B·op(A) (side R):  B_p ← A_v·B_p + A_p°·B_v(old);  B_v ← A_v·B_v
function _trmm_dual!(sl::Bool, up::Bool, tr::Bool, unit::Bool, alpha::P, A, B) where {P}
    Tr = _pairvT(P); k = size(A, 1); m = size(B, 1); n = size(B, 2)
    t = _gemm_3m_scratch(Tr, k * k, m * n, m * n)
    GC.@preserve t begin
        w(i, r, c) = PtrMatrix(pointer(t[i]), r, c, r)
        Av = w(1, k, k); Ap = w(2, k, k); Bv = w(4, m, n); Bp = w(5, m, n); X = w(7, m, n)
        _split2!(Av, Ap, A, k, k); _split2!(Bv, Bp, B, m, n)
        unit && _zero_diag!(Ap, k)
        side = sl ? 'L' : 'R'; ul = up ? 'U' : 'L'; tc = tr ? 'T' : 'N'; dg = unit ? 'U' : 'N'
        _copy_plane!(X, Bv, m * n)
        trmm!(X, Ap; side, uplo = ul, transA = tc, diag = 'N')                 # A_p°·B_v(old)
        trmm!(Bp, Av; side, uplo = ul, transA = tc, diag = dg)                 # A_v·B_p
        trmm!(Bv, Av; side, uplo = ul, transA = tc, diag = dg)                 # A_v·B_v
        GC.@preserve X Bp _axpy_simd!(m * n, one(Tr), pointer(X), pointer(Bp))  # B_p' += A_p°·B_v(old)
        αv, αp = _parts(alpha)
        _combine_dual!(B, Bv, Bp, αv, αp, zero(Tr), zero(Tr), true, m, n)
    end
    return B
end
# op(A)·X = α·B (side L) / X·op(A) = α·B (side R):  X_v = A_v⁻¹B_v;  X_p = A_v⁻¹(B_p − A_p°·X_v)
function _trsm_dual!(sl::Bool, up::Bool, tr::Bool, unit::Bool, alpha::P, A, B) where {P}
    Tr = _pairvT(P); k = size(A, 1); m = size(B, 1); n = size(B, 2)
    t = _gemm_3m_scratch(Tr, k * k, m * n, m * n)
    GC.@preserve t begin
        w(i, r, c) = PtrMatrix(pointer(t[i]), r, c, r)
        Av = w(1, k, k); Ap = w(2, k, k); Bv = w(4, m, n); Bp = w(5, m, n); X = w(7, m, n)
        _split2!(Av, Ap, A, k, k); _split2!(Bv, Bp, B, m, n)
        unit && _zero_diag!(Ap, k)
        side = sl ? 'L' : 'R'; ul = up ? 'U' : 'L'; tc = tr ? 'T' : 'N'; dg = unit ? 'U' : 'N'; o = one(Tr)
        trsm!(Bv, Av; side, uplo = ul, transA = tc, diag = dg, alpha = o)      # X_v
        _copy_plane!(X, Bv, m * n)
        trmm!(X, Ap; side, uplo = ul, transA = tc, diag = 'N')                 # A_p°·X_v
        GC.@preserve X Bp _axpy_simd!(m * n, -o, pointer(X), pointer(Bp))       # R = B_p − A_p°·X_v
        trsm!(Bp, Av; side, uplo = ul, transA = tc, diag = dg, alpha = o)      # X_p
        αv, αp = _parts(alpha)
        _combine_dual!(B, Bv, Bp, αv, αp, zero(Tr), zero(Tr), true, m, n)
    end
    return B
end
# the pair-route predicate the L3 entries share: dual eltype, pointer-able operands of one element type
@inline _l3p_ok(X, A) = _pairT(eltype(X)) && eltype(A) === eltype(X) && _strided1(X) && _strided1(A)
# Karatsuba-3M complex hemm/symm side-L: C := α·A_herm·B + β·C, with A split from its stored triangle by
# _split3_sym! (no materialize, no n² complex scratch). Mirror of _gemm_3m! (tA=tB='N', k=n=size(A,1)).
# herm=false ⇒ symm. `_combine3!` applies α and β (β=0 overwrites), so no separate scaleC. This deletes
# the materialize pre-pass for complex hemm/symm in the 3M window — the 3M split already reads all of A.
function _hemm_3m_L!(up::Bool, herm::Bool, α, β, A, B, C)
    Tc = eltype(C); Tr = real(Tc); n = size(A, 1); m = size(B, 2)
    t = _gemm_3m_scratch(Tr, n * n, size(B, 1) * m, n * m)
    GC.@preserve t begin
        w(i, r, c) = PtrMatrix(pointer(t[i]), r, c, r)   # isbits — see the note in `_gemm_3m!` above
        Ar = w(1, n, n); Ai = w(2, n, n); As = w(3, n, n)
        Br = w(4, n, m); Bi = w(5, n, m); Bs = w(6, n, m)
        P1 = w(7, n, m); P2 = w(8, n, m); P3 = w(9, n, m)
        _split3_sym!(Ar, Ai, As, A, up, herm, n)
        _split3!(Br, Bi, Bs, B, false, n, m)
        o = one(Tr); z = zero(Tr)
        _gemm_real_dims!(false, false, n, m, n, o, z, Ar, Br, P1)
        _gemm_real_dims!(false, false, n, m, n, o, z, Ai, Bi, P2)
        _gemm_real_dims!(false, false, n, m, n, o, z, As, Bs, P3)
        _combine3!(C, P1, P2, P3, convert(Tc, α), convert(Tc, β), n, m)
    end
    return C
end

# ── Strassen-Winograd real GEMM ──────────────────────────────────────────────────────────────
# C := α·A·B + β·C, recursive 2×2 (Douglas-Heroux-Slishman-Smith form, 15 adds). Sub-products run with
# α=1,β=0; the top-level combine applies α,β. Buffers come from the per-level workspace pool; quadrants
# are views (tiny headers, negligible at Strassen's large n). Dims must be divisible by 2^depth (the
# entry pads odd/awkward sizes). Verified symbolically + numerically (~1e-14 vs the OB oracle).
#
# KEEP THE RECURSION MONOMORPHIC (req#10), AND IN ONE CONTAINER WORLD. Each world is closed under
# sub-viewing on its own — `Matrix` operands give `SubArray{…,Matrix}` quadrants that collapse back to
# themselves, `PtrMatrix` operands give `PtrMatrix` quadrants — but MIXING them multiplies the seven
# recursive call sites' signature combinations level by level until inference gives up and the recursion
# BOXES its own quadrant handles. Measured (`bench/probes/strassen_container_ab.jl`), same buffers, same
# n, only the handle type differing: matched 0 B, mixed 448 B at n=512 and 1792 B at n=1024 — ×3 plane
# products = exactly the 1344 B / 5376 B dual `gemm!` was leaking per call.
#
# `9b8e8463` fixed that by matching the scratch to whichever world the operands arrived in. This goes
# further and removes the second world: the entry below normalises A/B/C to `PtrMatrix` and
# `_strassen_lvl_scratch` now hands back `PtrMatrix` too, so there is exactly ONE signature at every
# level for every element type. It is a strictly smaller surface — no bridge function, no per-operand
# dispatch — and it is what lets the scratch pool become grow-only flat slots, which is in turn what
# makes `gemm!`'s no-allocation proof honest (see `_ws_grow!` in workspace.jl).
#
# The cost of putting the fifteen O(n²) Winograd combines on `PtrMatrix` was MEASURED first, because the
# note on `_gemm_real_dims!` above exists to protect exactly this codegen (Zen3,
# `bench/probes/ptrmat_broadcast_cost.jl`, PtrMatrix/Matrix): a plain `@. C = A + B` is 0.997–0.988 at
# n=256…2048, and the fused `@. C = α*(A+B+C)` shape the epilogue actually writes is 0.50–0.82, i.e.
# faster. It is not a tax.
# A Strassen LEAF, computed by the threaded classical path when there are workers to use.
#
# THIS IS WHERE THE RECURSION GETS ITS PARALLELISM, and the reason it is here rather than at the node
# is leaf SIZE. A leaf is `n / 2^depth` wide: at depth 4 and n=4096 that is 256, too narrow to split
# six ways, which is the 2.2x that leaf threading first measured. At depth 2 it is 1024, which the
# column split handles at full efficiency. Depth is a function of (m,n,k) alone, so which regime a
# call lands in does not depend on the worker count.
#
# REPRODUCIBLE BY THE PROPERTY ALREADY ESTABLISHED: the classical column split partitions n only and
# `kc = min(_KC, k)` does not depend on worker count, so a threaded leaf is bit-identical to a serial
# one. Every combine around it is elementwise. So the whole recursion returns the same bits at any
# thread count, including 1.
#
# Parallelising the NODES instead was built and measured and is worse: seven subtrees at once need
# seven private scratch pools, and the resulting working set saturates memory bandwidth at 2.3x with
# no improvement from four workers to seven. Here only one leaf is live at a time and the workers
# share its packed A panel.
# ── STRASSEN COMBINE PASSES ────────────────────────────────────────────────────────────────────────
# ONE BROADCAST FOR THREE CALLERS, and that is what makes req#11 hold here BY CONSTRUCTION rather than
# by argument: the serial recursion, a worker's chunk body and the lost-claim fallback all reach this
# same function, so "identical bits at every thread count" is a property of there being one
# implementation, not a property to be established by comparing two.
#
# Every combine in `_strassen_rec!` is an instance of `C = α·(A ± B ± L) + β·C`:
#   the eight operand sums and `U`   α = 1, β = 0, no L
#   `C11`                           α, β, no L
#   `C12` / `C21` / `C22`           α, β, with L
# In-place forms (`TA = TA - A11`, `TB = B22 - TB`) arrive as `C === A` or `C === B`, which is safe
# because every element is read and written at the same index.
#
# ⚠ β IS NOT MULTIPLIED IN WHEN IT IS ZERO, and that is CORRECTNESS, not a speed shortcut. The
# pre-combine targets are `undef` scratch on first touch and `0.0 * Inf` is NaN, so a uniform
# `α·(…) + β·C` would poison `TA`/`TB` on the first node of a fresh task. The serial code this
# replaces avoided it by not mentioning `C` at all in its β = 0 forms; this keeps that.
#
# The `isone(α)` arm exists for the same reason in reverse: it keeps the eight operand sums emitting
# exactly `A ± B`, so routing them through here changes none of their arithmetic. Multiplying by 1.0
# would in fact be exact for every IEEE value, but emitting the multiply at all would make the serial
# recursion pay two extra flops per element on a bandwidth-bound pass for no reason.
#
# The branches are on SCALARS and sit outside the loops, so none of this costs anything per element.
@inline function _elem_comb!(C, A, B, L, α::T, β::T, sB::T, sL::T, hasL::Bool) where {T}
    if hasL
        if iszero(β)
            @. C = α * ((A + sB * B) + sL * L)
        else
            @. C = α * ((A + sB * B) + sL * L) + β * C
        end
    elseif isone(α) && iszero(β)
        @. C = A + sB * B
    elseif iszero(β)
        @. C = α * (A + sB * B)
    else
        @. C = α * (A + sB * B) + β * C
    end
    return nothing
end

# Workers for ONE combine pass. Elementwise and bandwidth-bound, so the floor is the one BLAS-1 uses:
# a slice whose operands fit in the private L1 is a slice smaller than the cost of waking a core for
# it. Three blocks are touched (two read, one written), which is what `3 *` counts; the four-operand
# C-assembly touches four, so this floor is the conservative direction.
#
# `nw` is the LEAF's worker count and is passed through rather than recomputed, because the column
# geometry matching the leaf's is the point — see `_elem_run_chunk`. Capped by whole `_NR` column
# groups so a chunk is never a partial vector.
@inline function _elem_workers(m::Int, n::Int, nw::Int, ::Type{T}) where {T}
    nw > 1 || return 1
    (3 * m * n * sizeof(T) < _L1_MT_MIN) && return 1
    return max(1, min(nw, cld(n, _NR)))
end

# One combine pass, threaded or not. `sB`/`sL` are SIGNS as booleans (true meaning minus) rather than
# values, so they ride in the pool's existing `up`/`sym2` flags; `hasL` rides in `unit`. When `L` is
# absent the caller passes `A` in its place — the broadcast that mentions `L` is not the one that runs,
# so nothing dereferences a placeholder.
@inline function _comb!(C, A, B, L, α::T, β::T, sB::Bool, sL::Bool, hasL::Bool, nw::Int) where {T}
    ew = _elem_workers(size(C, 1), size(C, 2), nw, T)
    if ew > 1
        rC = _root(C); rA = _root(A); rB = _root(B); rL = _root(L)
        Lp = _pm(L)
        lup = hasL ? LuPanel{T}(Lp.ptr, Lp.ld, Lp.m, Lp.n, Ptr{Int}(0), 0, 0, -1) : _lupanel_none(T)
        GC.@preserve rC rA rB rL _gemm_threaded!(
            _pm(C), _pm(A), _pm(B), α, β, false, false, false, false, ew,
            _MT_KIND_ELEM, sB, sL, hasL, lup
        )
        return nothing
    end
    _elem_comb!(C, A, B, L, α, β, sB ? -one(T) : one(T), sL ? -one(T) : one(T), hasL)
    return nothing
end

@inline function _strassen_leaf!(C, A, Bm, alpha::T, beta::T, nw::Int) where {T}
    m = size(C, 1); n = size(C, 2); k = size(A, 2)
    if nw > 1 && _strided1(A) && _strided1(Bm) && _strided1(C) && _gemm_workers(m, n, k) > 1
        rA = _root(A); rB = _root(Bm); rC = _root(C)
        GC.@preserve rA rB rC _gemm_threaded!(
            _pm(C), _pm(A), _pm(Bm), alpha, beta, false, false, false, false,
            min(nw, _gemm_workers(m, n, k))
        )
        return C
    end
    return _gemm_real_dims!(false, false, m, n, k, alpha, beta, A, Bm, C)
end

function _strassen_rec!(C, A, Bm, depth::Int, level::Int, alpha::T, beta::T, nw::Int = 1) where {T}
    if depth == 0
        return _strassen_leaf!(C, A, Bm, alpha, beta, nw)
    end
    m = size(C, 1); n = size(C, 2); k = size(A, 2); mh = m ÷ 2; nh = n ÷ 2; kh = k ÷ 2
    A11 = @view A[1:mh, 1:kh]; A12 = @view A[1:mh, (kh + 1):k]; A21 = @view A[(mh + 1):m, 1:kh]; A22 = @view A[(mh + 1):m, (kh + 1):k]
    B11 = @view Bm[1:kh, 1:nh]; B12 = @view Bm[1:kh, (nh + 1):n]; B21 = @view Bm[(kh + 1):k, 1:nh]; B22 = @view Bm[(kh + 1):k, (nh + 1):n]
    C11 = @view C[1:mh, 1:nh]; C12 = @view C[1:mh, (nh + 1):n]; C21 = @view C[(mh + 1):m, 1:nh]; C22 = @view C[(mh + 1):m, (nh + 1):n]
    TA, TB, P1, P2, P3, P4, P5, P6, P7, U = _strassen_lvl_scratch(T, level, mh, nh, kh)
    o = one(T); z = zero(T); dm = depth - 1; lv = level + 1
    # EVERY COMBINE GOES THROUGH `_comb!`, which splits the pass across the pool when the block is
    # worth it and otherwise runs the identical broadcast inline. The `iszero(beta)` fork that used to
    # wrap the four C-assembly lines is gone: `_elem_comb!` makes that choice itself, for the same
    # reason the fork existed — β = 0 must not read an `undef` target.
    #
    # Argument order is the arithmetic order. `(A ± B) ± L` is evaluated left to right exactly as the
    # broadcasts it replaces were, and a negative sign is applied as a multiply by -1, which is an
    # exact IEEE negation — so `(U + P7) + (-1)·P4` is bit-for-bit `(U + P7) - P4`.
    _comb!(TA, A21, A22, A21, o, z, false, false, false, nw)         # S1
    _comb!(TB, B12, B11, B12, o, z, true, false, false, nw)          # T1
    _strassen_rec!(P5, TA, TB, dm, lv, o, z, nw)                     # S1,T1 → P5
    _comb!(TA, TA, A11, TA, o, z, true, false, false, nw)            # S2  (in place: C === A)
    _comb!(TB, B22, TB, B22, o, z, true, false, false, nw)           # T2  (in place: C === B)
    _strassen_rec!(P6, TA, TB, dm, lv, o, z, nw)                     # S2,T2 → P6
    _comb!(TB, TB, B21, TB, o, z, true, false, false, nw)            # T4
    _strassen_rec!(P4, A22, TB, dm, lv, o, z, nw)                    # T4 → P4
    _comb!(TA, A12, TA, A12, o, z, true, false, false, nw)           # S4
    _strassen_rec!(P3, TA, B22, dm, lv, o, z, nw)                    # S4 → P3
    _comb!(TA, A11, A21, A11, o, z, true, false, false, nw)          # S3
    _comb!(TB, B22, B12, B22, o, z, true, false, false, nw)          # T3
    _strassen_rec!(P7, TA, TB, dm, lv, o, z, nw)                     # S3,T3 → P7
    _strassen_rec!(P1, A11, B11, dm, lv, o, z, nw)
    _strassen_rec!(P2, A12, B21, dm, lv, o, z, nw)
    _comb!(U, P1, P6, P1, o, z, false, false, false, nw)             # U1
    _comb!(C11, P1, P2, P1, alpha, beta, false, false, false, nw)
    _comb!(C12, U, P5, P3, alpha, beta, false, false, true, nw)
    _comb!(C21, U, P7, P4, alpha, beta, false, true, true, nw)
    _comb!(C22, U, P7, P5, alpha, beta, false, false, true, nw)
    return C
end
# Entry: pick adaptive depth, pad m,n,k up to a multiple of 2^depth (odd-n) if needed, recurse.
function _gemm_strassen!(m::Int, n::Int, k::Int, alpha, A, B, beta, C, mode::_StrMode, nw::Int = 1)
    T = eltype(C); D = _strassen_depth(m, n, k, mode)
    # PAD-VS-DEPTH. When a dimension is not a multiple of 2^D the else-branch below pads: three scratch
    # slots, two `fill!`s, two operand copies and a copy-back — three extra O(n^2) DRAM passes. Spending
    # LESS Strassen instead (drop D until every dimension divides evenly, then take the in-place arm) is
    # cheaper wherever the padded call is not close to square. Default 1; the table and the fleet
    # measurement are on `_STRASSEN_NOPAD` above, including why this is a no-op off native AVX-512.
    # `PUREBLAS_FORCE_strassen_nopad=0` restores the unconditional pad arm for A/B.
    if _fh_strassen_nopad() == 1
        while D > 0 && !(m % (1 << D) == 0 && n % (1 << D) == 0 && k % (1 << D) == 0)
            D -= 1
        end
    end
    p = 1 << D
    mp = cld(m, p) * p; np = cld(n, p) * p; kp = cld(k, p) * p
    a = convert(T, alpha); b = convert(T, beta)
    # ONE CONTAINER WORLD for the whole recursion (see the note on `_strassen_rec!`). The operands are
    # already known strided here — the dispatch site in `_gemm_core!` tests `_strided1` on all three
    # before routing to Strassen at all — so `_pm` is exactly the normalisation `_gemm_real_dims!`
    # applies one level further down anyway. Roots come from `_root`, not the handles, which is why the
    # `GC.@preserve` names rA/rB/rC and not the `PtrMatrix`es.
    rA = _root(A); rB = _root(B); rC = _root(C)
    GC.@preserve rA rB rC begin
        pA = _pm(A); pB = _pm(B); pC = _pm(C)
        if mp == m && np == n && kp == k                   # already clean — recurse in place (β applied at top)
            _strassen_rec!(pC, pA, pB, D, 0, a, b, nw)
        else                                               # odd/awkward: pad to even^D with zeros, copy back
            Ap, Bp, Cp = _strassen_pad_scratch(T, mp, kp, np)
            fill!(Ap, zero(T)); @inbounds @views Ap[1:m, 1:k] .= pA
            fill!(Bp, zero(T)); @inbounds @views Bp[1:k, 1:n] .= pB
            _strassen_rec!(Cp, Ap, Bp, D, 0, one(T), zero(T), nw)
            Cv = @view Cp[1:m, 1:n]
            iszero(b) ? (@inbounds @. pC = a * Cv) : (@inbounds @. pC = a * Cv + b * pC)
        end
    end
    return C
end

"""
    gemm!(C, A, B; alpha=1, beta=0, transA='N', transB='N')

In-place GEMM: `C := alpha·op(A)·op(B) + beta·C`, with `op` set by `transA`/`transB`
(`'N'`/`'T'`/`'C'`). Real and complex dense (unit column stride) `C` use SIMD paths (real: blocked/
unpacked; complex: split-pack blocked, or an unpacked tiny-n path); AD element types and strided
`C` use the generic scalar path.
"""
# Dispatch core (no kwargs, no dim checks) — callers that already know shapes are valid (e.g. the trsm/trmm
# recursion's off-diagonal updates) call this directly to skip gemm!'s public-entry overhead. `@inline` so
# the branch cascade folds at the call site (the kb "call the inner kernel, skip the kwarg layer" fix).
# Direct tiny GEMM (max dim ≤ _GEMM_TINY): a plain register-accumulated triple loop. The masked 16×8
# unpacked micro-kernel costs ~100–135 ns on a 2×2..6×6 problem (mask setup + dead lanes) — more than
# OpenBLAS's entire ccall; the naive loop wins below W-sized problems.
# PDM: Literal — below this the naive loop beats the packed path. TUNABLE.
const _GEMM_TINY = 6
# !tA tiny path: each C column is ONE masked W-vector (m ≤ W). Per column: k masked A-column loads ×
# broadcast B scalars — FMA chains are per-column (ILP across the j loop), no 16-row mask machinery.
function _gemm_tiny_vec!(C, A, B, alpha::T, beta::T, tB::Bool, m::Int, n::Int, k::Int) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    lda = stride(A, 2); ldb = stride(B, 2); ldc = stride(C, 2)
    lanes = Vec{W, Int}(ntuple(i -> i - 1, Val(W))); mask = lanes < m
    av = V(alpha); b0 = iszero(beta)
    parA = parent(A); parB = parent(B); parC = parent(C)   # preserve parents, not view wrappers (no box)
    GC.@preserve parA parB parC begin
        pA = pointer(A); pB = pointer(B); pC = pointer(C)
        @inbounds for j in 0:(n - 1)
            acc = zero(V)
            for p in 0:(k - 1)
                bsc = tB ? unsafe_load(pB, j + p * ldb + 1) : unsafe_load(pB, p + j * ldb + 1)
                acc = muladd(vload(V, pA + p * lda * sz, mask), V(bsc), acc)
            end
            q = pC + j * ldc * sz
            res = av * acc
            b0 ? vstore(res, q, mask) : vstore(muladd(V(beta), vload(V, q, mask), res), q, mask)
        end
    end
    return C
end
function _gemm_tiny_v!(C, A, B, alpha::T, beta::T, ::Val{TA}, ::Val{TB}, m::Int, n::Int, k::Int) where {T, TA, TB}
    b0 = iszero(beta)
    @inbounds for j in 1:n, i in 1:m
        s = zero(T)
        for p in 1:k
            a = TA ? A[p, i] : A[i, p]
            b = TB ? B[j, p] : B[p, j]
            s = muladd(a, b, s)
        end
        C[i, j] = b0 ? alpha * s : muladd(beta, C[i, j], alpha * s)
    end
    return C
end
@inline function _gemm_tiny!(C, A, B, alpha::T, beta::T, tA::Bool, tB::Bool, m::Int, n::Int, k::Int) where {T}
    if !tA && T <: BlasReal && _strided1(A) && _strided1(B) && m <= _vwidth(T)
        return _gemm_tiny_vec!(C, A, B, alpha, beta, tB, m, n, k)
    end
    if tA
        tB ? _gemm_tiny_v!(C, A, B, alpha, beta, Val(true), Val(true), m, n, k) :
            _gemm_tiny_v!(C, A, B, alpha, beta, Val(true), Val(false), m, n, k)
    else
        tB ? _gemm_tiny_v!(C, A, B, alpha, beta, Val(false), Val(true), m, n, k) :
            _gemm_tiny_v!(C, A, B, alpha, beta, Val(false), Val(false), m, n, k)
    end
    return C
end
# Cold α==0 / k==0 exit, kept OUT of `_gemm_core!`'s inlined body. `_gemm_core!` is `@inline` and sits
# on every gemm call site in the library, so a `_scale_C!` loop nest inlined here grows the body and can
# shift callers' inlining decisions.
# HONEST MEASUREMENT STATUS (Zen4, freq-locked, gemm row vs AOCL): pre-guard 1.18 geomean (1 sample),
# guard inlined 1.16 (2 samples, identical), guard @noinline 1.17 (1 sample). The published geomean is
# rounded to 2 dp, so a ~1% effect is AT the resolution limit — this is suggestive, NOT established, and
# it is not the controlled interleaved A/B the methodology requires. `worst` is 0.97 in all three, i.e.
# gating is unaffected either way. Kept @noinline because it is the right shape for a cold path in an
# @inline function and is not worse; do NOT cite these numbers as proof the placement bought anything.
@noinline function _gemm_scale_only!(C, m::Int, n::Int, beta)
    _scale_C!(C, m, n, beta)
    return C
end

# `rt` — THE EXTENTS THE ROUTE IS CHOSEN FROM, which are not always the extents computed on. See
# `_RT_NONE` in core.jl for the token and `_gemm_core_body!` for the read, which resolves all three
# axes; a caller that divided one dimension leaves the others at `-1`.
#
# A worker computes a column slice of C, so its own `n` is the slice width. Every size-keyed predicate
# below reads `n`, so a narrow slice can take a different route than the whole problem: `_use_unpacked`
# is keyed on `max(m, n, k)`, and the unpacked and blocked routes do not agree bit for bit — one folds α
# into the pack and pre-scales C by β, the other stores `fma(β, C, α·acc)`, and the blocked route
# accumulates per `kc` block where the unpacked one keeps a single k-long chain. Measured, Strassen
# forced off, m=k=256 n=2048 against six workers: 486012 elements differ at α=2.5, 465613 at k=400,
# 14200 at β=-0.3, and 0 at α=1, β=0, k=256 — the one case where the two routes coincide.
#
# So a partitioned call passes the FULL problem's column count here and computes on its slice. The
# route is then a function of the whole problem and the worker count cannot change it.
#
# `strassen` — OFF BY DEFAULT, because a CHUNK must never take that route.
#
# The classical column split gives every element of C its whole k chain on one worker, in an order that
# `kc = min(_KC, k)` fixes independently of how many workers there are, so its result is bit-identical
# at any thread count. The Strassen recursion is the one construct that breaks that: it halves `n`, so a
# worker holding a column slice picks a different depth and computes something else entirely.
#
# The default is off so that the chunk body and the lost-claim fallback — the two paths a worker count
# can reach — cannot take it by omission. Whole-problem callers pass `true` explicitly, and the sites
# that do (`gemm!`, `_symm!`, `_trmm_split_L!`) all ask `_strassen_owns` first and decline to column-
# split when it answers yes, so a Strassen call runs serially at every thread count.
#
# Strassen is NOT optional for performance: forcing it off costs gemm@4096 1.297 -> 0.949, gemm@2048
# 1.192 -> 0.974 and symm@4096 1.211 -> 0.942, all measured against the cached reference arms.
# TWO ENTRIES, ONE BODY, SPLIT ON THE ELEMENT TYPE — and the split is a compile-budget fix, not style.
#
# The body below is the whole routing tree. Inlining it is right for the BLAS types: the tree const-
# folds to one route, and the call boundary is measurable at the smallest gate cell (gemm@8, measured
# 0.0537 us inlined against 0.0581 outlined — 8.2%, five rounds each, 0.0% round spread).
#
# For every other element type it is wrong. `ForwardDiff.Dual` has no gemm of its own: the dual planes
# decompose into REAL operands and call back through here, so a dual `gemm!` frame already contains
# this tree, Strassen, the worker pool and everything they reach. That frame sits at the optimiser's
# effort budget, and any function added anywhere it can reach tips it over — reported as
# `OptimizationFailureReport in _gemm_core!` and gated by `test/dual_tests.jl`'s `@test_typestable`.
# Measured: a single UNUSED parameter added to `_trsm!` was enough.
#
# Splitting on `T` rather than on a branch inside the body is what makes this work. A barrier placed
# on the body's generic branch is inert, because the dual path does not take that branch — it takes
# the real one. The outlined entry gives the whole tree its own frame instead.
@inline _gemm_core!(
    C, A, B, alpha::T, beta::T, tA::Bool, tB::Bool, cA::Bool, cB::Bool,
    rt::NTuple{3, Int} = _RT_NONE, strassen::_StrMode = _STR_OFF, nw::Int = 1, wi::Int = 1
) where {T} =
    _gemm_core_body!(C, A, B, alpha, beta, tA, tB, cA, cB, rt, strassen, nw, wi)

# THE SAME PRODUCT, IN ITS OWN FRAME. For a caller that issues SEVERAL `_gemm_core!` calls, inlining
# multiplies the routing tree by the number of calls in one frame, and `_gemm_dual3!` — three plane
# products — is large enough that the optimiser abandons it. Each such call is a whole gemm, so a
# call boundary is free at every size that reaches here; the inlined entry above is kept for the
# single-product callers, where it is worth 8.2% at the smallest gate cell (gemm@8).
@noinline _gemm_core_out!(
    C, A, B, alpha::T, beta::T, tA::Bool, tB::Bool, cA::Bool, cB::Bool,
    rt::NTuple{3, Int} = _RT_NONE, strassen::_StrMode = _STR_OFF, nw::Int = 1, wi::Int = 1
) where {T} =
    _gemm_core_body!(C, A, B, alpha, beta, tA, tB, cA, cB, rt, strassen, nw, wi)

# ⚠ NO Int-TAKING METHOD HERE, DELIBERATELY. One was tried: a second method widening a scalar `nroute`
# to `(-1, nroute, -1)`, so the then-13 call sites carrying a bare `n` route needed no edit. It is
# idiomatic dispatch and not the `Union{Int, NTuple{3, Int}}` the design rejected, and it cost one
# more unoptimised frame in the dual `gemm!` tree — 5 before it existed, 6 after, against the note
# above recording that one unused parameter on `_trsm!` was enough to tip that budget.
# `Base.@constprop :aggressive` on the forwarders made it WORSE, not better: 8 frames. So the call
# sites carry the tuple instead, and this frame stays as small as it was.

"""
    _gemm_trailing!(C, A, B, alpha, beta, tA, tB; nroute = -1) -> C

A blocked LAPACK driver's trailing update, threaded when the shape earns it.

WHY THIS EXISTS. A driver cannot reach the pool through `gemm!`: that entry gates on whether `C` is a
strided matrix, which a `PtrMatrix` is not, so a Mode-1 or `.so` caller would silently take the
generic kernel (`bunchkaufman.jl:499`, `banded_chol.jl:517` both record the trap). Calling
`_gemm_core!` directly avoids it and was what every driver did — but `_gemm_core!`'s `nw` declares
"I am worker `wi` of `nw`", it does not REQUEST workers, so those updates ran on one thread whatever
the pool held. `sytrf`, `geqp3`, `gelsy` and `gbtrf` all read a 1.00x self-speedup for that reason.

Reproducibility comes from the pair being the same computation, not from the split being avoided:
both arms decline Strassen, and the threaded arm routes every chunk from the whole column count
(`p.n`), so each element of C accumulates its entire `k` chain on one worker in an order fixed by
`kc = min(_KC, k)` — a function of the problem, never of the worker count.

`nroute` is for a caller that has already divided a LARGER update into several dispatches and needs
every piece to route from the undivided width; a caller whose `C` is the whole update leaves it at -1.
"""
@inline function _gemm_trailing!(
        C, A, B, alpha::T, beta::T, tA::Bool, tB::Bool, cB::Bool = false; nroute::Int = -1
    ) where {T}
    m = size(C, 1); n = size(C, 2); k = tA ? size(A, 1) : size(A, 2)
    # `T <: BlasReal` and `!cB`: THIS GUARD, not the pool, is what keeps the complex LAPACK trailing
    # updates serial — `_gemm_threaded!` admits complex and `_gemm_poolvec` holds complex pools. The
    # guard stands because no complex trailing update has a measured threaded figure, and req#9 makes
    # an unmeasured path a liability rather than a feature.
    nw = (T <: BlasReal && !cB) ? _gemm_workers(m, nroute < 0 ? n : nroute, k) : 1
    # A piece narrower than the update it belongs to has fewer `_NR` blocks than `nroute` suggests.
    nroute < 0 || (nw = min(nw, max(1, cld(n, _NR))))
    if nw > 1 && _strided1(C) && _strided1(A) && _strided1(B)
        rA = _root(A); rB = _root(B); rC = _root(C)
        # `nroute` rides in the panel descriptor's route slot, which the chunks read as the n-route
        # (`lanroute`); -1 there means the job's own column count, as it does here.
        GC.@preserve rA rB rC _gemm_threaded!(
            _pm(C), _pm(A), _pm(B), alpha, beta, tA, tB, false, false, nw,
            _MT_KIND_GEMM, false, false, false, LuPanel{T}(Ptr{T}(0), 1, 0, 0, Ptr{Int}(0), 0, 0, nroute)
        )
        return C
    end
    # `nroute` is this entry's scalar n-route; widen it at the boundary. The keyword stays `Int`
    # until a caller needs to route on `m` as well — the same reason the sub-functions below keep it.
    _gemm_core!(C, A, B, alpha, beta, tA, tB, false, cB, (-1, nroute, -1))
    return C
end

@inline function _gemm_core_body!(
        C, A, B, alpha::T, beta::T, tA::Bool, tB::Bool, cA::Bool, cB::Bool,
        rt::NTuple{3, Int}, strassen::_StrMode, nw::Int, wi::Int
    ) where {T}
    m = size(C, 1); n = size(C, 2); k = tA ? size(A, 1) : size(A, 2)
    # EVERY SIZE-KEYED PREDICATE BELOW ROUTES FROM THE TOKEN, not from the local extents. A caller
    # that divided a dimension passes the undivided extents, so a band picks the same arithmetic the
    # unsplit problem picks; `_RT_NONE` means the local extents ARE the whole problem.
    #
    # ALL THREE AXES, because the predicates differ in which they read. `_use_unpacked`, the
    # `_GEMM_TINY` cut and `_strassen_depth` reduce over all three, and the unpacked and blocked arms
    # do not agree bit-for-bit in general (see the note above `_gemm_unpacked!`), so a band that takes
    # one arm where the whole takes the other returns different bits. Side R routes on rows and side L
    # on columns, and reducing over the resolved triple is what makes one body serve both.
    mrt = _rt_m(rt, m); nrt = _rt_n(rt, n); krt = _rt_k(rt, k)
    # α==0 (or k==0) ⇒ C := βC, with A and B NOT referenced — reference ?gemm guarantees this, so a
    # caller may legally pass A/B holding Inf/NaN or uninitialised memory. The blocked routes each
    # quick-return already; the tiny, Strassen and 3M routes did NOT, and would compute the product
    # first and scale by zero, turning Inf·0 into NaN in C. Hoisting it here covers every route at
    # once and also skips a full O(n³) Strassen recursion for what is only a scale of C.
    # Restricted to BlasReal/BlasComplex ON PURPOSE: for a ForwardDiff `Dual` α with zero value but a
    # nonzero partial, `iszero` is true while the derivative is not, so quick-returning would silently
    # drop it. The AD path keeps computing the product. Every pre-existing α==0 guard here is likewise
    # inside a `T <: BlasReal` method — widening this to all T would have been the regression.
    if T <: Union{BlasReal, BlasComplex} && (iszero(alpha) || k == 0)
        return _gemm_scale_only!(C, m, n, beta)   # @noinline: keep `_gemm_core!`'s inlined body small
    end
    # `eltype(A) === T && eltype(B) === T` on both typed branches: their kernels read A and B through
    # `Ptr{T}`, so an operand of another element type (a `Float64` A into a `ComplexF64` C, a `Float32`
    # A into a `Float64` C) would be reinterpreted, not converted. Such a call takes the generic loop,
    # which promotes element by element. Both tests are compile-time constants.
    if T <: BlasReal && _strided1(C) && eltype(A) === T && eltype(B) === T
        if max(mrt, nrt, krt) <= _GEMM_TINY && !cA && !cB
            return _gemm_tiny!(C, A, B, alpha, beta, tA, tB, m, n, k)
        end
        # Apple SME, ahead of Strassen. Strassen trades a 7/8 flop cut per level for extra
        # additions; SME runs the flops on a coprocessor an order of magnitude faster than NEON,
        # so the recursion would only route work away from it.
        #
        # THIS BODY IS REACHED ONCE PER THREADED CHUNK, not once per call: `_gemm_threaded!`
        # arrives here through `_gemm_run_chunk`. `_sme_owns` at the threaded entry is what keeps
        # a split call off the coprocessor, because by this point the split has already happened.
        #
        # EVERY EXTENT IS ROUTED, and this is the one route predicate `max` absorption cannot
        # protect: `_sme_tile_ok` is `min(m, n) >= 2*_SME_MR` plus two moduli, so a chunk reading its
        # own extents judges the tile on different operands than the unsplit call and the two kernels
        # do not agree bit for bit — the SME path preloads C into ZA and accumulates on top, the
        # vector path sums from zero and stores `fma(beta, C, alpha*acc)`.
        #
        # The token says which dimension it repairs, which is what makes one reading correct on both
        # sides: side L passes `(-1, nroute, -1)`, so `mrt` is the local row count and a column split
        # leaves that equal to the undivided one; side R passes `(nroute, -1, -1)`, so `mrt` is the
        # undivided row count and `nrt` is the local column count, which a row split leaves whole.
        # `_sme_tile_ok(mrt, nrt)` is therefore the undivided pair either way.
        #
        # The predicate is a shape-and-crossover test, not a minimum a narrow band could violate: the
        # kernel pads any row count (`mpad = cld(mce, MR) * MR` in `_sme_gemm!`) and takes a partial
        # last tile. So reading the local row extent costs reproducibility and cannot buy correctness.
        #
        # IT DOES BUY SPEED, THOUGH, AND THAT COST LANDS ON THE WORKER COUNT. Routing the predicate
        # ADMITS bands the local read refused — measured on an M6, side-R solve at k=512 and twelve
        # workers, SME calls go from 0 to 180 at m=64, 128 and 256. Padding a 4-row band to `_SME_MR`
        # discards three quarters of the work, twelve deep on one shared coprocessor, and the solve
        # runs 2.18x slower at m=64, 1.39x at m=128, 1.17x at m=256. The remedy belongs in the
        # admission decision, not here: capping workers so every band reaches the kernel's tile turns
        # those three into 1.36x, 1.55x and 1.29x FASTER than an unrouted predicate manages.
        #
        # THE BASELINE FOR ALL SIX FIGURES IS THE UNROUTED PREDICATE. Against the ROUTED predicate
        # with no cap the same measurements read 2.96x, 2.16x and 1.51x — the products — so a ratio
        # quoted here without naming its baseline is ambiguous by about a factor of two.
        #
        # Those ratios are one SME implementation's, not a portable property: the padding waste follows
        # from `_SME_MR`, and a part with a different tile width moves every figure above.
        #
        # A residual sits at m=512, where the cap does not bind and this reading measures 4-5% slower.
        # THAT FIGURE IS NOT ADJUDICATED: the cross-tree timings behind it rest on one control shape at
        # m=2048 agreeing to 0.2%, and one control cannot separate two windows that matched from two
        # that both drifted. Settling it needs several controls straddling the routing change and
        # per-sample spread. The large ratios above sit far outside that uncertainty and the call
        # counts are not timings at all, so only this 4-5% is open.
        if _sme_eligible(T, mrt, nrt, krt, tA, tB, cA, cB, C, A, B)
            # ONE PREDICATE, TWO KERNELS. `_sme_eligible` has already decided which precision had
            # its feature gate, its tile floor and its published entry pointer satisfied, so all
            # that is left here is the compile-time type test that selects the matching driver.
            # Without it a Float32 call that passed the predicate would reach the Float64 kernel
            # and reinterpret its operands.
            if T === Float32
                return _gemm_sme_f32!(C, A, B, Float32(alpha), Float32(beta), m, n, k, tA, tB)
            end
            return _gemm_sme!(C, A, B, Float64(alpha), Float64(beta), m, n, k, tA, tB)
        end
        if strassen != _STR_OFF && _STRASSEN && !tA && _strided1(A) && _strided1(B) &&
                _strassen_depth(mrt, nrt, krt, strassen) > 0
            if !tB
                return _gemm_strassen!(m, n, k, alpha, A, B, beta, C, strassen, nw)   # large-n real: 7-mult recursion beats OB
            elseif T === Float64
                # transB route (recovered from branch `transb-strassen`, 2026-08-17). WHY IT MATTERS:
                # the triangular/symmetric ops cannot satisfy `!tA && !tB`, so none of them could ride
                # Strassen at all — `_rank_k` dispatches `(tr, !tr)`, i.e. ALWAYS one transposed, and
                # symm issues `(false, tr)`. That is the recorded cause of the symm/syr2k/trmm large-n
                # miss vs AOCL (kb pureblas-blas23-aocl-root-causes §6): gemm rides Strassen at
                # 1.24-1.29x there and the triangular ops are left on the classical kernel.
                #
                # Materializing Bᵀ costs one transpose and lets the SAME NN recursion run. Measured on
                # the original branch (Zen3/AVX2, n=2048/4096): 59.6/67.4 GFlops vs packed-transB
                # 54.3/54.9 and OB 50.6/50.7 — 1.18-1.33x vs OB, and the win survives the transpose
                # (~4% off the NN path).
                #
                # Float64 only, as measured. F32 is NOT assumed to follow: its Strassen base is a
                # different tile and the transpose is half the bytes per flop, so the trade differs —
                # extend only behind its own measurement.
                # Use the in-tree W×W SIMD block transpose, NOT LinearAlgebra's `transpose!` (which the
                # original branch imported). PureBLAS exists to replace LinearAlgebra's BLAS — taking a
                # dependency on it for a kernel is backwards, and `_transpose_dense!` is blocked rather
                # than naive, which matters at these sizes: a scalar transpose of k×n at n≥1024 is
                # cache-hostile in exactly the direction the recursion then reads.
                # SHAPES. With tB, op(B) is k×n, so B itself is stored n×k. `_transpose_dense!(At, A,
                # m, k)` is documented as A::(k×m) -> At::(m×k) column-major, so mapping A:=B gives
                # its k:=n and its m:=k — i.e. the call below. `Bt` is now a k×n `PtrMatrix` over a
                # grow-only flat slot at ld == k, so its storage IS that column-major layout and a
                # `PtrVector` over the same pointer aliases it with no copy. (`vec` would not: on a
                # non-`Array` it builds a `ReshapedArray` — a heap header per call, and off the fast
                # path — which is the whole reason this takes the pointer explicitly.)
                Bt = _strassen_bt(Float64, k, n)
                _transpose_dense!(PtrVector(pointer(Bt), k * n), B, k, n)
                return _gemm_strassen!(m, n, k, alpha, A, Bt, beta, C, strassen, nw)
            end
        end
        if _strided1(A) && _strided1(B) && _use_unpacked(mrt, nrt, krt)
            # NORMALIZE the container types here (see `_pm`/`_root` in ptrmat.jl). Every operand is
            # already known `_strided1` on this branch, so the conversion is information-preserving —
            # `_strided1(::PtrMatrix)` is `true` and nothing downstream consumes anything but
            # pointer/stride/dims. The preserve MUST root the real owners and MUST enclose the whole
            # call: the drivers' own `GC.@preserve parent(A)` becomes a no-op once they see a PtrMatrix.
            # `_gemm_core!` is `@inline`, so this lands in the caller's frame and covers the kernel's
            # entire lifetime.
            rA = _root(A); rB = _root(B); rC = _root(C)
            GC.@preserve rA rB rC begin
                if !tA
                    _gemm_unpacked!(
                        tB ? Val(true) : Val(false), iszero(beta) ? Val(true) : Val(false),
                        m, n, k, alpha, _pm(A), _pm(B), beta, _pm(C), rt
                    )
                else
                    At, _ = _gemm_scratch(T, m * k, 0)
                    _transpose_dense!(At, A, m, k)
                    # was `reshape(view(At, 1:(m*k)), m, k)` — that ReshapedArray-of-SubArray IS one of
                    # the twelve container types the census found reaching the microkernels.
                    GC.@preserve At begin
                        Am = PtrMatrix{T}(pointer(At), m, k, m)
                        _gemm_unpacked!(
                            tB ? Val(true) : Val(false), iszero(beta) ? Val(true) : Val(false),
                            m, n, k, alpha, Am, _pm(B), beta, _pm(C), rt
                        )
                    end
                end
            end
        else
            _gemm_blocked!(tA, tB, m, n, k, alpha, A, B, beta, C, nw, wi)
        end
        # ROUTING USES `nrt`, THE WHOLE PROBLEM'S n, exactly as the real branch above does — a chunk must
        # route as its parent did or it computes different arithmetic. All four predicates in this branch
        # read it: the tiny cut here, the two 3M bounds, and the unpacked cut. Keyed on the band's own `n`
        # instead, a column slice could enter 3M where the whole problem took the unpacked kernel, and
        # Karatsuba's three-product form rounds differently from a direct complex multiply — so the split
        # would not be bitwise reproducible across thread counts (req #11).
    elseif T <: BlasComplex && _strided1(C) && eltype(A) === T && eltype(B) === T &&
            max(m, nrt, k) > _fh_cgemm_tiny()
        # `_strided1(A)/(B)` is REQUIRED, not defensive: `_split3!` honours an arbitrary COLUMN stride via
        # `ldm` but hardcodes ROW stride 1 (`unsafe_load(pm, (j-1)*ldm*2 + 2i - 1)`). Its docstring says
        # "any column stride", which is exactly true and exactly why the row assumption reads as covered.
        # Without this, `@view P[1:2:end, :]` silently reads the wrong rows — plausible magnitudes, no
        # error. Both sibling branches (real Strassen, complex unpacked) and the 3M hemm caller already
        # guard; this one did not. Found 2026-08-01 by adversarial review.
        # Same container-type normalization as the real branch above, and the bigger half of the win:
        # `_gemm_cmplx_impl!` alone carried 432 specializations — the largest single offender in the
        # census — with `_uker_cmplx!` (224, already pointer-based: its count is the 2^8 Val-flag axis,
        # NOT container types), `_cmplx_blk_conj` (108) and `_gemm_cmplx_unpacked!` (72) behind it.
        if _strided1(A) && _strided1(B)
            rA = _root(A); rB = _root(B); rC = _root(C)
            GC.@preserve rA rB rC begin
                # `_EXPFLAG[_EXP12]` is INVERTED: 3M SHIPS ON, the flag DISABLES it, so the pre-3M
                # AVX-512 path stays A/B-able in-process on a fleet box (Zen5 is still unvalidated).
                # EXPERIMENT (`_EXPINT[7]` > 0 overrides _CGEMM_3M_MIN; 0 = ship default).
                # 3M AT n<48 IS UNTESTED, not falsified. The measured table above marks n=32 with `*` —
                # a window-edge CONTROL outside MIN=48 — so both arms ran the SAME path there and the
                # 0.999 tie says nothing about 3M engaged at that size. The overhead argument actually
                # favours trying it: split/combine is O(n²) against O(n²·k) of product, so at k=32 the
                # overhead share is ~1/k ≈ 3% against an ALGEBRAIC 25% multiply cut. This is the last
                # untested mechanism for the tiny-n complex cluster (routing, entry overhead and NR
                # width are all measured-dead — see the note below and zgemm32_nr_ab.jl).
                if !_EXPFLAG[_EXP12] &&
                        (@inbounds(_EXPINT[7]) > 0 ? @inbounds(_EXPINT[7]) : _fh_cgemm_3m_min()) <= max(m, nrt, k) <= _fh_cgemm_3m_max() &&
                        min(m, nrt, k) >= _fh_cgemm_3m_kmin()
                    _gemm_3m!(tA, tB, cA, cB, m, n, k, alpha, _pm(A), _pm(B), beta, _pm(C), nrt)
                    # `_CGEMM_UNPACK_MAX` is CORRECTLY placed for complex — do not re-chase it. Measured
                    # packed/unpacked on Zen4 (bench/probes/zg2_unpacked_vs_packed.jl): 2.698 at n=8,
                    # 1.483 / 1.662 / 1.237 / 1.336 at n=16/24/32/40, and 1.000 from 48 (where both arms
                    # take 3M). The packed path is WORSE across the whole tiny band, so `zgemm@32`'s miss
                    # vs AOCL (0.825 Zen3, 0.902 Zen4, matching OpenBLAS on both) is NOT a routing
                    # problem. Its fixed-cost share is 4.5% at the gate shape (zg1_tiny_decomp.jl), so it
                    # is not entry overhead either — the unpacked complex microkernel itself is the gap.
                elseif !tA && max(m, nrt, k) <= _CGEMM_UNPACK_MAX
                    _gemm_cmplx_unpacked_go!(tB, cB, m, n, k, alpha, _pm(A), _pm(B), beta, _pm(C), nrt)
                else
                    _gemm_cmplx_blocked!(tA, tB, cA, cB, m, n, k, alpha, _pm(A), _pm(B), beta, _pm(C), nrt)
                end
            end
        else
            _gemm_cmplx_blocked!(tA, tB, cA, cB, m, n, k, alpha, A, B, beta, C, nrt)
        end
    elseif _gemm_pair_ok(C, A, B, mrt, nrt, krt)
        _gemm_pair!(tA, tB, m, n, k, alpha, A, B, beta, C)
    else
        _gemm_generic!(tA, tB, cA, cB, m, n, k, alpha, A, B, beta, C)
    end
    return C
end
# `lazy"…"` + `@noinline` for the same reasons as the shared throw helpers in core.jl — see the block
# comment there for the root cause (≥4-arg `string(...)` despecialization under stock 1.13 inference,
# and why `juliac`'s own build was never affected). These three take a single `Int` and so stayed under
# the vararg threshold anyway, but they use `lazy"…"` too so the whole error surface is uniform and no
# future edit that adds one more interpolation silently re-opens the issue.
@noinline _throw_gemm_m(m::Int) = throw(DimensionMismatch(lazy"gemm!: op(A) rows ≠ size(C,1)=$m"))
@noinline _throw_gemm_n(n::Int) = throw(DimensionMismatch(lazy"gemm!: op(B) cols ≠ size(C,2)=$n"))
@noinline _throw_gemm_k(k::Int) =
    throw(DimensionMismatch(lazy"gemm!: inner dimensions disagree (k=$k)"))
@inline _gemm_trans_ok(c::Char) = (c == 'N') | (c == 'T') | (c == 'C')
@noinline _throw_gemm_trans(a::Char, b::Char) =
    throw(ArgumentError(lazy"gemm!: transA and transB must each be 'N', 'T' or 'C'; got '$a' and '$b'"))

# ══ M4: THREADED GEMM ═══════════════════════════════════════════════════════════════════════════════
# ONE split, in ONE place: the COLUMNS of C. Chunk `jr` is `C[:,jr] := α·op(A)·op(B)[:,jr] + β·C[:,jr]`,
# which is a complete gemm in its own right, so every route below (tiny, Strassen, unpacked, blocked)
# runs unchanged and none of them has to know it is running in parallel. `A` is read by every worker and
# written by none; `B` and `C` are partitioned by column; so the only shared state is read-only and the
# join is the only barrier.
#
# WHERE THE SPLIT SITS, AND WHY THAT IS SOUND. Scratch is owned per THREAD (`_l3ws`, `_arena`), and a
# kernel never yields (`test/yield_lint.jl`), so two tasks can only meet on one thread's scratch at a
# task-switch point. The DRIVER has two of those — the join below, and `notify`, whose ReentrantLock slow
# path yields — and at either one the scheduler may run a WORKER TASK ON THE DRIVER'S OWN THREAD, where
# it claims that thread's `_l3ws` pools (and, should a route ever borrow, that thread's arena).
#
# This is NOT "above every borrow", and an earlier version of this comment said it was. `gemm!` is
# routinely reached with a caller's claims LIVE: `getrf!` holds `_LU_PAD` across the trailing update
# (lu.jl, `_getrf_core!` and `_getf2_blocked!`), Float64 `geqrf!` holds `_qr_ws`, and every non-Float64
# `geqrf!` — Float32 included, a threaded type — calls `gemm!` from inside an arena `@scope` (qr.jl).
# Those are exactly the calls behind the measured LAPACK speedups. The design is sound for three
# reasons, each checked against the code it names:
#   (a) a chunk body is an ordinary `_gemm_core!` and yields nowhere, so a worker that lands on the
#       driver's thread RUNS TO COMPLETION before the driver resumes. Its use of that thread's scratch is
#       a properly nested interval inside the caller's, never an interleaving.
#   (b) the L3 roles a chunk can claim — `gpackA`/`gpackB`, `strbt`, the Strassen `str` slots — are the
#       roles the driver's OWN chunk claims on the same thread, i.e. the serial gemm's hazard set, which
#       `test/workspace_lint.jl`'s "no accessor reachable from inside a live claim of the same role"
#       already covers. `_LU_PAD` and `_qr_ws` are separate pools no gemm route touches.
#   (c) the arena is LIFO and growth never moves a live handle: `_arena_exit!` restores `cur`/`off`
#       ABSOLUTELY from the scope struct, `_arena_grow!` KEEPS every earlier slab, and coalescing runs
#       only at depth 0, which the caller's outermost scope owns. So a scope a worker opens on top of the
#       caller's live scope rewinds to exactly the caller's position and invalidates none of its borrows.
#       No gemm route opens a scope today; (c) is what keeps the design sound if one ever does.
# What (a) does NOT license is a task-switch point INSIDE a chunk body — two chunks would then interleave
# on one thread's pack buffers. `yield_lint` is the guard, and the split must stay above `_gemm_core!`.
#
# WHY A PARKED POOL AND NOT `Threads.@spawn`. Req#10 — a `!` entry must not allocate — is not advisory
# here: `gemm!` carries a static all-paths no-allocation proof (`test/strictmode_tests.jl`), and a task
# spawned per call allocates on a reachable path, which fails that proof at compile time whether or not
# threads are running. The pool allocates ONCE, at first use, behind `_gemm_pool_start!` — the same
# registered-barrier shape as `_ws_grow!`. Measured on Zen4 (bench/probes/threading_forkjoin_cost.jl,
# 4 workers): a pool wake is **616 ns** against **3058 ns** for `@spawn`+`fetch`.
#
# WHY THE POOL BLOCKS INSTEAD OF SPINNING. Same probe: a pool that spin-waits while IDLE made an
# unrelated `@spawn` workload in the same process **3.38x slower**. A library may not tax its host for
# doing nothing, so the workers wait on an event and are descheduled between calls.

# ── The amortisation floor, `gemm_mt_work` ──────────────────────────────────────────────────────────
# The criterion is AMORTISATION: a worker may only be woken when the call is at least `_MT_AMORTISE`
# times the fork-join cost, so the fixed price can never exceed 1/`_MT_AMORTISE` of the call. In flops:
#     work ≥ _MT_AMORTISE × (join time) × (flops a core retires per unit time)
# Neither host factor is predictable from a detected const, so both are MEASURED ON THE HOST, once,
# when `set_num_threads` creates the pool (`_mt_measure_host!`):
#   * the join time: a few cache-line round trips between driver and worker — a latency of the
#     coherence fabric that cache sizes, ISA and vendor do not give. Measured as the round trip of
#     the smallest threaded job there is: the driver and ONE worker, with no work in it (an empty
#     copy) and no other worker polling, through the pool's own publish and join. That is the least
#     a call pays for threading at all, which is what a floor that decides WHETHER to thread is
#     held against.
#
#     NOT the round trip across every worker the call will wake, although that is what the call
#     pays. It is two to five times longer (Zen3: about 400 ns for one worker, 930 for six
#     participants, 2200 for twelve; Zen4: 300 and 750 for six), and `_MT_AMORTISE` was chosen
#     against a join of the short kind, so the product with the long one refuses calls that gain
#     the most. Measured against the floor this one gives, six participants, µs per call: Zen4
#     gemm n=48 4.28 against 1.64 and trsm (side L) n=64 16.9 against 5.28; Zen3 gemm n=48 4.17
#     against 1.55, and at twelve participants gemm n=72 13.8 against 3.4.
#   * the flop rate: what one core retires in the unpacked SIMD product, the kernel a pooled chunk
#     near the floor runs, on operands that fill its L1. Measured rather than computed from an
#     FMA-pipe count and a clock, because Julia reports neither the clock a host runs at nor how
#     many FMA pipes a core has.
# The product is in flops and holds no unit of time, so the clock the host happens to run at cancels.
#
# NOTHING IS MEASURED WHEN THE PACKAGE IS PRECOMPILED: a precompile process has one thread, so it has
# no join to time, and a cache built on one machine is loaded on others.
#
# WITHOUT A POOL THERE IS NO FLOOR TO KNOW. A process that never asks for a second thread — and the
# trimmed library, which has none — leaves `_MT_NTHREADS` at 1, and every `*_workers` predicate
# returns before it reads the floor. `_MT_FLOOR` holds `typemax(Int)` until a pool exists, which says
# the same thing: no call is large enough to thread.
#
# THE STORE IS A PLAIN ATOMIC, set on the setup path and only read here. A `OncePerProcess` reachable
# from a kernel breaks the ALL-PATHS static no-allocation proof `gemm!` carries
# (test/strictmode_tests.jl); see `_gemm_poolvec`.
#
# `gemm_mt_work` pins the floor in flops, and a pinned build measures nothing for it.
# `calibrate_gemm_mt_work` (bench/calibrate.jl, reached by `tune!()`) is the calibrator that writes
# that pin; it times the same round trip with a pool of its own.

# PDM: Literal — a machine-INDEPENDENT ratio, in the same class as `_l1_block`'s ½ and `_at_gemm_mc`'s
# 3/10: it states how much of a call the fixed join cost may consume, which is a policy about
# acceptable overhead, not a property of any particular machine.
#
# WHAT THE NUMBER MEANS, which is the part that makes it checkable. At the floor a call costs `A`
# joins, so splitting it across `nw` workers yields `S = nw·A / (nw + A)`: the policy is a target
# speedup in disguise, and `A = 8` at six workers asks for `S = 3.43x`. The model runs ahead of the
# measurement by the split's own efficiency, so the number is set from the measured crossings below
# rather than from this expression — the expression is what makes the units and the direction checkable.
#
# MEASURED with the pool dispatched at an explicit worker count, so the predicate itself is bypassed
# and the gain is readable on both sides of it. Six workers, pinned 1:1, base-clock locked. The floor
# serves a PRODUCT and a TRIANGLE from one number, and the two shapes do not cross together — the flop
# count at which each first reaches a given gain:
#
#       target        gemm Zen4   syrk Zen4   gemm Zen3   syrk Zen3
#       1.5x              88390      171903           —       56345
#       2.0x             144971      358217       88304       91711
#       2.5x             199600     1219850      156823      364502
#
# A triangle's achieved parallelism is not a product's, and the penalty is not a property of the shape:
# Zen3's triangle crosses 2x with its product, Zen4's needs 2.5x the flops. `_tri_chunk` balances the
# triangle's flops by the sqrt rule, so the split is not the cause. **Zen4 syrk at 358k is therefore
# the binding cell**, and one scalar cannot target the same gain for both shapes.
#
# `A = 8` is the floor the fleet's weakest shape supports: about 220000 flops on Zen4, where the worst
# ADMITTED cell is Zen4 syrk at 266240 flops measuring 1.78x and every other admitted cell measures
# 2.18x or better. Raising it to 16 refuses four cells that each return more than 2.1x (Zen3 gemm 2.82x
# and syrk 2.22x at 221184, Zen3 syrk 2.18x at 266240, Zen4 gemm 2.66x at 221184), which costs more
# than admitting one cell at 1.78x. Lowering it to 4 admits Zen4 syrk at 112896 and 127500 flops, which
# measure 1.20x and 1.31x — real but far under the target, and 1.31x does not reach the 1.59x that size
# needs to match a threaded vendor, so admitting it buys neither the policy nor the cell.
#
# Zen5 has not been measured at this crossing.
const _MT_AMORTISE = 8   # req8-ok: overhead policy (target ~2x at six workers), same class as _l1_block's ½ — not a host property

# What the pool measured about its host. Written once, under `_MT_SETUP_LOCK`, before the first
# `_MT_NTHREADS > 1` is published. The two factors stay `NaN` in a build whose floor is pinned.
mutable struct MTHost
    measured::Bool
    join_ns::Float64         # fork-join round trip of an empty job: the driver and one worker
    flops_per_ns::Float64    # one core, the unpacked SIMD product, operands resident in L1
end
const _MT_HOST = MTHost(false, NaN, NaN)

# PDM: Measured — the join is an uncore latency and the flop rate needs a clock Julia does not report; both are measured on the host when the pool is created, and their product with `_MT_AMORTISE` is the floor. A pin replaces the measured floor. | tune: calibrate_gemm_mt_work measures the fork-join round trip and applies the same formula
const _GEMM_MT_WORK_PREF = @load_preference("gemm_mt_work", nothing)
# The floor in flops: the pin, or the measured product.
@inline _mt_floor() = @static isnothing(_GEMM_MT_WORK_PREF) ?
    ceil(Int, _MT_AMORTISE * _MT_HOST.join_ns * _MT_HOST.flops_per_ns) : _GEMM_MT_WORK_PREF::Int
# The floor in force. `set_num_threads` stores it before it publishes a thread count above one.
const _MT_FLOOR = Threads.Atomic{Int}(typemax(Int))
@inline _gemm_mt_work() = _MT_FLOOR[]

"""
    _gemm_workers(m, n, k) -> Int

Workers to split this gemm across; `1` means "run it serially on the calling thread". Capped three
ways: by the threads that exist, by the amortisation floor above, and by `n` — a worker that cannot be
given a whole `_NR`-wide column block is a worker whose microkernel runs ragged, which costs more than
the thread saves.
"""
# ── BLAS-1 THREADING: A DIFFERENT AMORTISATION UNIT, NOT A SMALLER NUMBER ───────────────────────────
# `_gemm_mt_work()` is a FLOP floor, because a gemm is compute-bound and its cost is flops over the FMA
# rate. BLAS-1 is BYTE-bound: an axpy at n=30000 does 60000 flops, two orders of magnitude below that
# floor, and a flop test would therefore refuse to thread the exact cells OpenBLAS threads for a
# measured 1.98x. The floor has to be in bytes.
#
# PDM: DERIVE — a residency criterion over a detected const, no new knob. The criterion: extra cores add
# usable bandwidth only once the data stops fitting in the private per-core cache. Inside L2 one core
# already streams at the cache's rate, so a second core adds a join and nothing else; beyond L2 the
# operands come from L3 or memory, where per-core bandwidth is a fraction of aggregate and cores do add.
#
# ⚠ RESIDENCY COUNTS EVERY LIVE STREAM, which `_axpy_simd!` learned the expensive way a few hundred
# lines below: axpy reads `x` and read-modify-writes `y`, so its working set is 2·n·sizeof(T). The
# caller passes the byte count; this const is the threshold it is compared against.
#
# MEASURED HEADROOM this is aimed at (OpenBLAS self-speedup 1→6 threads, Zen4, freq-locked):
#   axpy  n≤10000 1.00x (OB declines to thread) · 30000 1.98x · 100000 2.40x · 300000 1.80x · 1e6 1.82x
#   dot   n≤10000 1.00x                         · 30000 2.37x · 100000 3.27x · 300000 1.89x · 1e6 1.69x
# PureBLAS is at 0.99–1.08 of OpenBLAS SERIALLY at every one of those sizes, so the whole threaded
# deficit is the missing split rather than any kernel gap.
# TWO THRESHOLDS, BECAUSE THERE ARE TWO QUESTIONS, and conflating them was measured wrong: using one
# constant for both capped the worker count at `bytes ÷ floor`, which is 1 for a 1.6 MB call against a
# 1 MiB floor — so n=100000 admitted exactly one worker and gained 1.00x.
#
#   `_L1_MT_MIN`  — is this call worth splitting at all? At least two workers must each clear the
#                   per-worker floor, or the join is not amortised.
#   `_L1_MT_SLICE` — the per-worker floor: a slice whose operands fit in the PRIVATE L1 is a slice
#                   smaller than the cost of waking a core for it. That is the same physical statement
#                   `_MT_AMORTISE` makes for gemm, in the unit BLAS-1 is bound by: on this box the
#                   measured join is 568 ns and a core streams ~57 GB/s, so the break-even slice is
#                   ~32 KB, which is `_L1_BYTES`. Derived rather than fitted, and the agreement is the
#                   reason to trust the form rather than the number.
# THE MECHANISM IS THE FORK-JOIN AGAINST ONE CORE'S STREAM RATE: break-even bytes =
# T_forkjoin × BW_core × p/(p−1). On this box that is 568 ns × ~57 GB/s ≈ 32 KB at p = 2, which
# COINCIDES with `_L1_BYTES` and is written in terms of it as a PROXY, not as the physics.
#
# ⚠ `_L1_BYTES` IS NOT THE CAUSE, and the distinction is testable rather than pedantic: make the pool
# wake twice as fast and break-even halves while an L1-residency rationale does not move. Streaming
# operands are never reused, so L1 residency has no causal role in an axpy. The falsification: L1D is
# 32 KB on Zen3/Zen4, 48 KB on Zen5, 128 KB on Apple silicon — if `T_forkjoin × BW_core` does not track
# those to within ~30%, this proxy is a date in disguise and the constant must be written as the product.
# Neither term is a detected const, so this is NOT Derived however it is written. It was tagged Derived
# while this same paragraph said the honest tier was Measure — a contradiction inside one comment block,
# and the tag is what an audit reads. There is no on-host auto-tune either, so it is not Measure: it is a
# LITERAL, 32 KB, spelled `_L1_BYTES`, validated on one box and carrying the falsification test above.
#
# ⚠ THE FALSIFICATION TEST IS STILL UNRUN, and running it has a regime trap in it. `T_forkjoin × BW_core`
# needs the fork-join measured PER BOX (568 ns is Zen4's only) and the per-core stream rate AT THE
# SLICE SIZE IN QUESTION — a ~32 KB slice is L1-resident, where a core streams far faster than the
# ~57 GB/s figure the estimate above uses, which is a DRAM-regime rate. Measuring the rate at n = 3e5
# (74 / 49 / 99 GB/s on Zen4 / Zen5 / Zen3) and multiplying would compare two different
# regimes and "falsify" the proxy for the wrong reason. Get both terms in the slice's own regime, or the
# test says nothing.
#
# Kept as it is because the regret is bounded and named: the floor only decides admission between roughly
# n = 2000 and 10000, and every cell outside that band is governed by something else.
# PDM: Literal — break-even of the pool fork-join against one core's stream rate, neither of which is a detected const; 32 KB validated on one box and spelled as `_L1_BYTES`, which is a coincidence rather than the mechanism. Falsification test above, UNRUN.
const _L1_MT_SLICE = _L1_BYTES   # req8-ok: validated literal, mechanism and falsification test above
# ADMISSION CARRIES A 2× MARGIN OVER BREAK-EVEN, AND IT IS THERE FOR THE SINGLE-SHOT CALLER, not for the
# benchmark. Break-even admission is 2 × slice (two workers each paying the join out of a halved share).
#
# 568 ns is the BACK-TO-BACK fork-join. A call made after the pool has sat idle costs far more, because
# parked workers' cores drop into deep idle and a C-state exit is tens of microseconds — measured here:
#     back-to-back 0.72 µs · after 1 ms 63.7 µs (88×) · after 5 ms 78.8 µs (109×) · after 20 ms 79.4 µs
#
# A caller in a loop never sees that: consecutive calls keep the workers hot, and the published gate
# amortises it over `_L1REP` = 30…20000 back-to-back calls per sample, where threaded axpy measures
# 1.27×/2.11×/3.13×/1.75×/2.20× across n = 10⁴…10⁶ with nothing regressing. A caller making ONE axpy per
# millisecond — a Krylov iteration with a serial matvec between the vector ops — pays the full 79 µs
# every time, and at the bare break-even boundary loses: n = 4096 is a 64 KiB working set and measures
# 0.94× that way. The library cannot tell the two callers apart, so the floor protects the worse one at a
# cost of nothing at any gate size.
#
# ⚠ COUPLED TO THE SPIN-BEFORE-PARK DECISION (declined 2026-09-26; kb
# `pool-spin-before-park-declined-2026-09-26.md`). If workers ever spin before parking, the 79 µs goes
# away and this margin should come back down to 2×. The two move together.
# Tier follows `_L1_MT_SLICE`: a multiple of a validated literal is a validated literal, not a derivation.
# The 2× itself IS argued from a measurement — the parked-pool fork-join is up to 110× the back-to-back
# one, so the margin buys the single-shot caller a floor it cannot otherwise get — but the thing it
# multiplies is not derived from any detected const, so the product cannot be either.
# PDM: Literal — 2× margin over the 2-worker break-even of a literal floor, because the effective fork-join is up to 110× the back-to-back one once the pool has parked and the library cannot tell which caller it has.
const _L1_MT_MIN = 4 * _L1_MT_SLICE   # req8-ok: validated literal, see `_L1_MT_SLICE` above

"""
    _l1_workers(bytes, n, ::Type{T}) -> Int

Workers to split a BLAS-1 call across; `1` means "run it serially on the calling thread". `bytes` is the
call's whole working set across every live stream. Capped by the threads that exist, by the byte floor,
and by giving each worker at least one whole vector's worth of elements — a worker with a partial vector
is a worker running the scalar tail, which costs more than the thread saves.
"""
@inline function _l1_workers(bytes::Int, n::Int, ::Type{T}) where {T}
    nt = _MT_NTHREADS[]
    nt > 1 || return 1                       # the single atomic read that keeps the serial entry cheap
    # BLAS-1 threads for the two real types only: the blocked reduction grid and its fixed-order fold
    # (`_red_block`) are defined for them, and the complex reductions have no blocked form. The pool is
    # not the limit — `_gemm_poolvec` holds complex pools. This test const-folds, so a complex or Dual
    # entry never reaches the compare below.
    (T === Float64 || T === Float32) || return 1
    W = _vwidth(T)
    (bytes < _L1_MT_MIN || n < 2 * W) && return 1
    # ⚠ A `nw <= nthreads() - 1` CAP WAS TRIED HERE AND REVERTED — do not re-add it without a measurement
    # that reproduces. The argument for it is sound on paper: the pool holds `nthreads() - 1` workers and
    # the DRIVER runs the last chunk, so `nw == nthreads()` gives every thread a task and leaves the GC and
    # libuv threads nowhere, which a microsecond-scale call cannot amortise. Zen4 at `nw = 6` under
    # `-t 6` does read pathologically (469 µs at n=3e5 against 25.7 at nw=5, threads pinned, 16 rounds).
    #
    # It was reverted because the numbers do not reproduce. `nw = 5` is UNCHANGED by such a cap, and across
    # two runs of identical code on a quiet, verified-locked box it read 25.69 µs and then 172.50 µs — a 7x
    # move with nothing to attribute it to. So run-to-run variation at this cell exceeds the effect the cap
    # was meant to fix, and shipping it would have been a behavioural change resting on noise.
    #
    # Level 3 would have needed excluding anyway, and that part IS reproducible: `gemm` n=512 is BEST at
    # nw=6 (84.6 GFLOP/s, spread 1.17x, against 82.3 at nw=5) because a millisecond call amortises the
    # round-trip. See kb/findings/threaded-l1-arm-is-bimodal-above-four-workers.md.
    return max(1, min(nt, bytes ÷ _L1_MT_SLICE, n ÷ W))
end

"""
    _l1_chunk(n, nw, i, ::Type{T}) -> (i0, len)

Worker `i`'s contiguous element range, zero-based start. Boundaries are whole vector widths so every
chunk's SIMD body starts where a serial one would; the last chunk carries the ragged tail.

Elementwise BLAS-1 is bitwise invariant under ANY partition — each element's arithmetic depends only on
its own inputs — so unlike `_tri_chunk` this needs no flop balancing and unlike `_gemm_chunk` no route
alignment. What it must NOT do is overlap, which would be a write race.
"""
@inline function _l1_chunk(n::Int, nw::Int, i::Int, ::Type{T}) where {T}
    W = _vwidth(T)
    nv = n ÷ W                               # whole vectors to deal out; the remainder rides the last
    per = cld(nv, nw)
    i0 = (i - 1) * per * W
    i0 >= n && return (0, 0)
    len = i == nw ? n - i0 : min(per * W, n - i0)
    return (i0, max(0, len))
end

@inline function _gemm_workers(m::Int, n::Int, k::Int)
    nt = _MT_NTHREADS[]
    nt > 1 || return 1
    # Early-out BEFORE any division. This predicate sits on the entry of every gemm, including the ones
    # that take tens of nanoseconds, and an integer divide is ~20-40 cycles — so the small-call path
    # must reach a decision with multiplies and compares only. (On a single-threaded process the line
    # above already ends it, which is why the gate never sees this at all.)
    flops = 2 * m * n * k
    (flops < _gemm_mt_work() || n < _NR) && return 1
    # `_gemm_mt_work()` gates above; it must not also ration. The join decides WHETHER to thread, never
    # how many to wake — the bound is the splittable work, since a worker without a block of its own
    # only adds a join. The full pool is fastest at every size the gate admits.
    return max(1, min(nt, cld(n, _NR)))
end

# The job is a set of ISBITS fields on a pre-existing mutable struct, not a closure and not a tuple of
# containers: writing them allocates nothing, and pointers keep the struct concrete, so the pool does
# not need a type parameter per container combination. That is also why threading is restricted to the
# `_strided1` path — which is where every gemm big enough to be worth a thread already lives.
#
# THE GENERATION WORD CARRIES THE WORKER COUNT. `gen` is `counter << _MT_NW_SHIFT | nw`, read by a
# worker in ONE atomic load, and that packing is a correctness requirement, not a compaction. The
# earlier layout kept `nw` as a plain field next to `gen`, and a worker read them in two steps. A worker
# whose index is ≥ this job's `nw` is one the driver never waits for, so between those two loads the job
# could complete, the claim be released, and the NEXT job publish different fields with a larger `nw`. The
# surplus worker then read the new `nw`, found itself in range, ran a chunk of a job it was never
# dispatched for, bumped `done`, looped, saw the changed generation, and ran the SAME chunk again —
# driving `done` to its target while another worker was still writing C, so the driver returned and the
# caller's `GC.@preserve` ended with a worker holding `C.ptr`. Silent wrong results or a write into
# released memory. THE INVARIANT NOW: a worker never acts on a job description that is not the one its
# generation came from — `nw` arrives in the same load as the generation, and every other job field is
# read only after `i < nw` is established from that load, at which point the driver of THAT generation
# cannot return (it is waiting for this worker's `done`) and so cannot let the fields change.
const _MT_NW_SHIFT = 8 * sizeof(UInt16)      # low half-word holds nw; the counter has the other 48 bits
const _MT_NW_MASK = Int(typemax(UInt16))     # so `set_num_threads` clamps to what the word can carry
@inline _mt_gen_next(g::Int, nw::Int) = (((g >> _MT_NW_SHIFT) + 1) << _MT_NW_SHIFT) | nw
@inline _mt_gen_nw(g::Int) = g & _MT_NW_MASK
# Which body a chunk runs. Labels only: nothing reads the underlying integer, so the order of the
# members carries no meaning.
@enum _MTKind::UInt8 begin
    _MT_KIND_GEMM
    _MT_KIND_SYRK
    _MT_KIND_TRSM
    _MT_KIND_LUAHEAD
    _MT_KIND_TRSMR
    _MT_KIND_TRMMR
    # BLAS-1 elementwise: `y .+= a .* x` over a contiguous element range. `Cp` is y, `Ap` is x, `m` is
    # the WHOLE vector length (which is also the route width) and `n` is 1.
    _MT_KIND_AXPY
    # BLAS-1 REDUCTION over a fixed block grid: `Ap` is x, `Bp` is y, `m` is the whole length. Each
    # worker reduces a contiguous range of BLOCK INDICES and writes one partial per block; the driver
    # folds them in index order afterwards. The fold is the driver's, not a worker's, which is what
    # keeps the order fixed.
    _MT_KIND_DOT
    # Σ|xᵢ| over the same block grid. ONE operand: `Ap` is x, `Bp` is unused.
    _MT_KIND_ASUM
    # Σxᵢ² over the same block grid — `nrm2`'s fast path. `Ap` is x.
    #
    # THE OVERFLOW GUARD STILL WORKS, and blocking makes it fire LESS often rather than differently:
    # `_nrm2` takes the scaled `lassq` path when the sum is not finite or is zero. A fold of finite
    # block partials can still reach Inf, which the guard catches; and a block is smaller than the
    # whole vector, so a value that overflowed one long accumulator may now stay finite and take the
    # fast path. That is a more accurate answer, not a different contract. Crucially the grid is fixed,
    # so WHICH path runs cannot vary with the worker count, which is what req#11 asks of it.
    _MT_KIND_SUMSQ
    # x .*= a — elementwise, one operand. `Cp` is x, `alpha` is a.
    _MT_KIND_SCAL
    # y .= x — elementwise, no arithmetic at all. `Ap` is x, `Cp` is y.
    _MT_KIND_COPY
    # x, y = y, x — elementwise, no arithmetic. `Ap` is x, `Cp` is y; both are read and written.
    _MT_KIND_SWAP
    # iamax — an ARGMAX, not a reduction: the chunks write block INDICES to `_REDI` and the driver's
    # fold is a strict-`>` scan rather than a sum. `Ap` is x.
    _MT_KIND_IAMAX
    # ger — the first BLAS-2 kind. `Cp` is A, `Ap` is x, `Bp` is y. A column split, and the one op in
    # the library where the split needs no correctness argument at all: there is no accumulation
    # chain, each `A[i,j]` is written once, and both route arms fold α into `y[j]` identically.
    _MT_KIND_GER
    # gemv-N — a ROW-BAND split. The matrix goes in the `C` slot so that `m`, `n` and `ldc` land in
    # their natural fields; `Ap` is x (handed over whole) and `Bp` is y (offset per band). `C` is read,
    # not written, which is a slot convention and not a claim about the op.
    _MT_KIND_GEMVN
    # gemv-T — a COLUMN-BAND split, same slot convention as gemv-N: the matrix in `C`, x in `Ap`
    # (whole), y in `Bp` (offset per band). `up` carries `B0`.
    _MT_KIND_GEMVT
    # trmv, T forms — a COLUMN split of the output in `_trmvt_g()`-wide groups. The triangle is in
    # `C`, a copy of the original x in `Ap`, x itself in `Bp`; `up` is the stored triangle and `unit`
    # the implicit unit diagonal. Each column writes only its own x[j], so nothing is folded.
    _MT_KIND_TRMVT
    # trmv, N forms — a ROW split of the output in cache-line groups. Slot convention as `_MT_KIND_TRMVT`
    # (triangle in `C`, copy of the original x in `Ap`, x in `Bp`). Each row writes only its own x[i].
    _MT_KIND_TRMVN
    # symv — a COLUMN-BLOCK split with per-block private `y` ("notepads"). The matrix is in `C`, x in
    # `Ap`, y in `Bp`, and `up` is the stored triangle (its original meaning, unlike the gemv kinds
    # where it carries `B0`). The only kind whose chunks write to TWO different destinations: block 1
    # goes straight into `y`, blocks 2..nblk into their notepad slot, and the driver folds in block
    # order.
    _MT_KIND_SYMV
    # gbmv-N — a ROW-BAND split of the output, and the cheapest threaded kind in BLAS-2: a band of a
    # BANDED matrix needs only the columns within `kl + ku` of its own rows, so there is no partial,
    # no fold and no route token. `Cp` is the banded store AB, `Ap` is x, `Bp` is y, and the
    # half-widths ride in the `A` slot's own dimensions (`A.n`, `A.ld`). β is already applied — the
    # kernel accumulates.
    _MT_KIND_GBMVN
    # Strassen's combine passes: `C = α·(A ± B ± L) + β·C` over a block, elementwise. The one job kind
    # in this list that carries a FOURTH operand, and it needs no new field for it — `lap`/`lald` are
    # already on the pool for the getrf look-ahead panel, and a kind reinterpreting an existing slot is
    # the same thing `gbmvN` does when it carries `kl`/`ku` in the A slot's own dimensions.
    #
    # The two signs and the presence of `L` ride in `up`, `sym2` and `unit` respectively, which that
    # kind does not otherwise use. `α` and `β` are the pool's own.
    _MT_KIND_ELEM
    # Side-L trmm: a COLUMN band of B against the whole of A, run by `_trmm_left!`. Distinct from
    # `_MT_KIND_TRMMR`, which splits ROWS for side R and packs op(A) per band.
    _MT_KIND_TRMM
    # Side-L symm with a PER-WORKER expansion of the symmetric operand: each worker expands A into its
    # own buffer and then runs an ordinary product on its own column band of C, instead of the driver
    # expanding once into one buffer that every worker then reads.
    #
    # WHY A SEPARATE KIND RATHER THAN THE GEMM KIND. The gemm job takes a dense A that already exists;
    # here the expansion is part of the chunk, which is the entire point. Measured on Zen4, the
    # driver-expands form costs 1.88x the SUM of its two phases at n=100, and exactly 1.00x of that sum
    # at ONE worker — so the cost is not the expansion but the handoff of lines dirty in the driver's
    # cache to five readers. Six concurrent expansions cost about one expansion's wall-clock, so moving
    # it into the chunk removes the handoff without paying six times for the copy.
    _MT_KIND_SYMM
    # getrf's data movement, split by COLUMN BANDS: the row swaps a panel's pivots apply to the columns
    # beside it (`_laswp_run_chunk`) and the strided copy into and out of the de-aliasing pad
    # (`_copy2d_run_chunk`). Neither does arithmetic, so a band split cannot change a bit; what it
    # changes is that a quarter to a third of the threaded call stops running on one thread — measured
    # on Zen4 at three workers, n=1024: pad copy 1.3 ms, trailing swaps 0.9 ms, deferred left swaps
    # 1.2 ms, of a 9.6 ms call whose ideal is 6.0 ms. Both reuse `C`/`A` as (destination, source).
    # potrf's pad round-trip rides `_MT_KIND_COPY2D` as well, with `unit` set to move one triangle.
    _MT_KIND_LASWP
    _MT_KIND_COPY2D
    # One whole getrf panel step with the workers in two sets, so that a column band is swapped, solved
    # and updated by one worker and the data a step produces stays in the cache group that produced it
    # (`_lustep_run_chunk` in lu.jl).
    _MT_KIND_LUSTEP
    # gemm's few-row split (`_gemm_rows_split!`), by column bands on its own block grid. A kind of its
    # own rather than the GEMM kind: the GEMM chunk is also the chunk of LAPACK trailing updates and
    # Strassen leaves, whose serial twins run `_gemm_core!`, and this one must run the split's
    # dot-product tail instead. `lam` is the tail's row count and `lanb` the block width.
    _MT_KIND_ROWSPLIT
end
mutable struct GemmPool{T}
    @atomic gen::Int                 # `counter << _MT_NW_SHIFT | nw`; bumped to publish a job (see above)
    @atomic done::Int                # workers that have finished the current job
    @atomic failed::Bool             # a worker's chunk threw; the driver turns this into an error
    const evs::Vector{Threads.Event} # one wake per worker
    const tids::Vector{Int}          # the thread worker i is sticky to (see `_gemm_pool_start!`)
    # ── job ──
    Cp::Ptr{T}; Ap::Ptr{T}; Bp::Ptr{T}
    m::Int; n::Int; k::Int
    ldc::Int; lda::Int; ldb::Int
    alpha::T; beta::T
    tA::Bool; tB::Bool; cA::Bool; cB::Bool
    # ── which KIND of job, and the triangle it writes ──────────────────────────────────────────────
    # `kind` is an ORDINARY field, deliberately NOT packed into the generation word beside `nw`. That
    # packing exists for one reason — `nw` must arrive in the SAME atomic load as the generation, or a
    # surplus worker can act on a job it was never dispatched for (the bug that corrupted C earlier in
    # M4) — and the invariant recorded there already covers everything else: every other job field is
    # read only AFTER `i < nw` is established from that load, at which point the driver of THAT
    # generation is waiting on this worker's `done` and cannot let a field change. `kind` is exactly
    # such a field, so widening the word would add risk to the one thing that must not break, for no
    # safety we do not already have.
    kind::_MTKind                    # which body a chunk runs
    up::Bool                         # syrk/syr2k: which triangle of C is written; trsm: A's triangle
    sym2::Bool                       # syr2k/her2k: run BOTH rank-k passes in this chunk (see below)
    unit::Bool                       # trsm: A has an implicit unit diagonal
    # The worker bound to the DRIVER's thread, or 0. That worker bumps `done` without running a chunk
    # (it could only run when the driver yields, so the two would serialize), and the workers above it
    # shift down one chunk index. Read after `i < nw` like `kind`, under the same invariant.
    skip::Int
    # ── LOOK-AHEAD PANEL (getrf) ──────────────────────────────────────────────────────────────────
    # A heterogeneous job: worker 1 factors the NEXT panel while the others apply the CURRENT panel's
    # update to the trailing block. The two write disjoint memory — the panel writes its own columns
    # and `ipiv`, the update writes the block to the right of them — so one dispatch covers both and
    # the pool's publish/join stays exactly as it is.
    lap::Ptr{T}                      # panel base
    lald::Int                        # panel leading dimension
    lam::Int                         # panel rows
    lanb::Int                        # panel columns
    laipiv::Ptr{Int}                 # pivot vector base
    laroff::Int                      # row offset the panel's pivots are recorded against
    laioff::Int                      # offset into `ipiv`
    # The FULL trailing width, which is wider than this job's `n`: look-ahead splits the update into a
    # narrow part (the next panel's columns) and a wide remainder, and both must route from the whole
    # so the pair is bit-identical to the single update it replaces.
    lanroute::Int
    lainfo::Int                      # the look-ahead panel's `info`: the row of a zero pivot, or 0
    # ⛔ NO FIELDS FOR gbmv's BAND HALF-WIDTHS, AND NO EXTRA DRIVER ARGUMENTS FOR THEM. Two trailing
    # `bkl::Int = 0, bku::Int = 0` defaults on `_gemm_threaded!` were tried and REVERTED: they put 112
    # BYTES on every `gemm!` call, which is req#10 on the one op that must never allocate, and
    # `test/gemm_tests.jl` "threaded gemm: … and still 0 B" caught it. Bisected — the commit with
    # `symv` but without those two parameters allocates 0.
    # `gbmvN` carries `kl`/`ku` in the `A` SLOT's own dimensions instead; see `_gbmvn_threaded!`.
    # ── COOPERATIVE BARRIER ───────────────────────────────────────────────────────────────────────
    # A packed A block is a function of `(ic, pc)` and not of which columns of C a worker owns, so a
    # column-split gemm would have every worker pack the whole of A. Workers deal those blocks out
    # among themselves into one shared buffer and meet here before any of them reads it.
    #
    # `bar` counts arrivals for the WHOLE job and is never reset mid-job, so the same field serves
    # every barrier: a worker's arrival ordinal says which barrier it is in and what count releases
    # it. See `_pool_barrier` for why the resetting form deadlocks.
    @atomic bar::Int
end

# The reduction kinds, which share the driver's post-join fold. Named rather than tested as a range so
# adding an unrelated kind cannot silently join the set.
@inline _is_reduction(kind::_MTKind) =
    kind == _MT_KIND_DOT || kind == _MT_KIND_ASUM || kind == _MT_KIND_SUMSQ

# The argmax kinds, which have their OWN post-join fold. Separate from `_is_reduction` because the two
# folds share nothing: a sum accumulates every partial, an argmax selects one and must see the block
# order to break ties. Keeping them apart also keeps `_is_reduction`'s buffer contract intact — that
# one sizes `_red_partials`, this one sizes `_REDI`.
@inline _is_argmax(kind::_MTKind) = kind == _MT_KIND_IAMAX

# symv's fold is its own again: a block-ordered accumulate of private `y` vectors into the real one,
# over only the rows each block can reach. Named separately for the same reason as the two above —
# the three folds share no code and each sizes a different buffer.
@inline _is_symv(kind::_MTKind) = kind == _MT_KIND_SYMV

"""
    _syrk_workers(n, k) -> Int

Workers for a triangular rank-k update, or `1` for serial. Same amortisation floor as `_gemm_workers`
— the fork-join price is the same price — but the flop count is the TRIANGLE's, `n·(n+1)·k`, not the
full `2·n·n·k`. Using gemm's count would admit calls at half the real work and pay a join the work
cannot cover.

Capped by `cld(n, _NR)`, but note what that cap does and does not buy. For gemm's EQUAL-width split it
guarantees every worker gets a whole `_NR` block. For the flop-balanced triangular split it does NOT:
the chunks are deliberately unequal, so at `nw = cld(n, _NR)` a quarter of them come out zero-length
(measured exhaustively, n ∈ 1:1200 × nw ∈ 1:64). Zero-length chunks skip correctly, so the only cost
is an idle worker — and within the range this admission actually allows (`nw ≤ 6` here) it is 0.3% of
chunks, all at n < 50, below any `k` the flop floor lets through. Left as-is deliberately; tightening
the cap would trade a rare idle worker for narrower chunks everywhere.
"""
@inline function _syrk_workers(n::Int, k::Int)
    nt = _MT_NTHREADS[]
    nt > 1 || return 1
    flops = n * (n + 1) * k
    (flops < _gemm_mt_work() || n < _NR) && return 1
    # Gate, not ration — the argument is at `_gemm_workers`.
    return max(1, min(nt, cld(n, _NR)))
end

"""
    _ger_workers(m, n, ::Type{T}) -> Int

Worker count for a column-split `ger`. `A` is read AND written, so its traffic is 2 bytes per element
and that is what the admission floor should see — `x` and `y` are one vector each beside an m×n
matrix. Capped by the COLUMN block count rather than the element count: a worker owns whole columns
and `_gemm_chunk` hands them out in blocks `lcm(_NR, _ger_np())` wide — the panel granularity req#11
needs, see `_ger_run_chunk` — so asking for more workers than there are blocks leaves some of them
with nothing to do and the join waits for a round trip that bought nothing.
"""
@inline function _ger_workers(m::Int, n::Int, ::Type{T}) where {T}
    # THE EARLY-OUTS COME BEFORE THE DIVIDE, for the reason `_gemm_workers` records: this sits on the
    # entry of every `ger`, including the ones that take tens of nanoseconds, and `cld` is a ~20-40
    # cycle integer divide. One atomic read ends it on a single-threaded process, and `_l1_workers`
    # itself reaches a decision with multiplies and compares only.
    _MT_NTHREADS[] > 1 || return 1
    nw = _l1_workers(2 * m * n * sizeof(T), m * n, T)
    nw > 1 || return 1
    return max(1, min(nw, cld(n, lcm(_NR, _ger_np()))))
end

"""
    _gemvn_workers(m, n, ::Type{T}) -> Int

Worker count for a row-band `gemv-N`. A is read once and dominates the traffic — `x` is one vector of
`n` and `y` one of `m` beside an m×n matrix — so its byte count is the admission floor's input.

Capped by the number of whole ROW BLOCKS, because a band shorter than one `_GEMV_MR`-high block runs
entirely in the masked remainder kernel: the band would be all tail and no body, which is the shape
`_gemvn_rowblock_mr` exists to avoid. `min` with 0 is why the `max(1, …)` is there.
"""
@inline function _gemvn_workers(m::Int, n::Int, ::Type{T}) where {T}
    # Early-outs before the divide, and here it matters more than for `ger`: LAPACK panel loops call
    # `gemv` thousands of times on shapes far too small to thread, so the declining path must cost one
    # atomic read and a few multiplies. Same discipline as `_gemm_workers`.
    _MT_NTHREADS[] > 1 || return 1
    nw = _l1_workers(m * n * sizeof(T), m * n, T)
    nw > 1 || return 1
    return max(1, min(nw, m ÷ (_GEMV_MR * _vwidth(T))))
end

"""
    _gemvt_workers(m, n, ::Type{T}) -> Int

Worker count for a column-band `gemv-T`. Same traffic argument as `_gemvn_workers` — A dominates —
but capped by COLUMN blocks, because this is the transpose split: a worker owns whole columns of A
and the matching entries of y.
"""
@inline function _gemvt_workers(m::Int, n::Int, ::Type{T}) where {T}
    _MT_NTHREADS[] > 1 || return 1
    nw = _l1_workers(m * n * sizeof(T), m * n, T)
    nw > 1 || return 1
    return max(1, min(nw, cld(n, _GEMVT_BAND)))
end

"""
    _trmvt_workers(n, ::Type{T}) -> Int

Worker count for a T-form `trmv`. The stored triangle, `n^2 * sizeof(T) / 2`, is the traffic — the
same admission input as `_symv_workers`. Capped by the number of `_trmvt_g()` column groups, the
unit `_tri_chunk` hands out.
"""
@inline function _trmvt_workers(n::Int, ::Type{T}) where {T}
    _MT_NTHREADS[] > 1 || return 1
    nw = _l1_workers((n * n * sizeof(T)) >> 1, n, T)
    nw > 1 || return 1
    return max(1, min(nw, cld(n, _trmvt_g())))
end

"""
    _trmvn_workers(n, ::Type{T}) -> Int

Worker count for an N-form `trmv`, admitted on the stored triangle's bytes as `_trmvt_workers` is and
capped by the number of `_trmvn_g` row groups.
"""
@inline function _trmvn_workers(n::Int, ::Type{T}) where {T}
    _MT_NTHREADS[] > 1 || return 1
    nw = _l1_workers((n * n * sizeof(T)) >> 1, n, T)
    nw > 1 || return 1
    return max(1, min(nw, cld(n, _trmvn_g(T))))
end

# Row granularity of trmv-N's split: one cache line of x, so two workers' writes to x never share a
# line (given a line-aligned x). Not a req#11 parameter: a row's arithmetic does not depend on where a
# range starts (see `_trmv_fusedF!`).
@inline _trmvn_g(::Type{T}) where {T} = max(1, _CACHELINE ÷ sizeof(T))

# The column granularity of trmv-T's split, a req#11 parameter and not a tuning one. A boundary must
# sit on a multiple of `_GEMVT_BAND` measured from its `_TRI_NB` block's start, so that a block's
# gemv-T slices group columns as the whole block does (see `_trmv_tcols!`). `_GEMVT_BAND` from column 0
# satisfies that whenever it divides `_TRI_NB` (always, unpinned: `_TRI_NB` is rounded to 16 and the
# band is 16); otherwise whole blocks do.
@inline _trmvt_g() = _TRI_NB % _GEMVT_BAND == 0 ? _GEMVT_BAND : _TRI_NB

# The fixed cost of one trmv-T output column, in rows of streamed off-diagonal work, for
# `_tri_chunk`'s balance. Each column pays a separate short dot over its diagonal block (length below
# `_TRI_NB`) and a horizontal reduction, on top of the rows(j) it streams. Fitting t = a·cols + b·rows
# to chunk bodies timed alone (4 workers, 6 U/L cases per chip) gives a/b, and the offsets whose
# slowest chunk is within 3% of the best:
#            fitted a/b   c=64 in range   c=96 in range
#   Zen4       64-86         6 of 6          4 of 6
#   Zen5       53-87         6 of 6          5 of 6
#   Zen3       91-124        2 of 6          5 of 6
# 96 is in range in 15 of 18 cases; its misses cost 3.6-6% on the slowest chunk, 64's cost 3-8%.
# PDM: Literal — the per-chip optimum has no detected quantity it follows (`_TRI_NB` does not separate Zen3 from Zen4/5).
# req8-ok: fleet table above
@inline _trmvt_colcost() = 96

# One notepad's stride, rounded UP to a whole cache line so block `b`'s tail and block `b+1`'s head
# never share one. Unpadded it is only about two coherence misses per panel pass — measured
# negligible — but the rounding costs at most one line per block and removes the question.
@inline _symv_npad(n::Int, ::Type{T}) where {T} = cld(n * sizeof(T), _CACHELINE) * _CACHELINE ÷ sizeof(T)

"""
    _symv_workers(n, nblk, ::Type{T}) -> Int

Worker count for a column-block `symv`. Traffic is the stored triangle, `n^2 * sizeof(T) / 2`.

Capped by `nblk`, and that cap is the binding one: the grid is fixed by `(n, T)` so that the fold
order cannot move, which means there is no way to make more blocks for more workers. A worker past
`nblk` would get nothing and the join would still pay for it. Equal-width blocks of a triangle are
also unequal in work — the heaviest is `2/(nblk+1)` — so the realised speedup is well under `nblk`;
see `_SYMV_NBLK` for why eight is enough to cover six workers.
"""
@inline function _symv_workers(n::Int, nblk::Int, ::Type{T}) where {T}
    _MT_NTHREADS[] > 1 || return 1
    nw = _l1_workers((n * n * sizeof(T)) >> 1, n, T)
    nw > 1 || return 1
    return max(1, min(nw, nblk))
end

# Column range `[j0, j0+len)` (0-based start) for worker `i` of `nw`, rounded to whole `g`-column
# blocks (default `_NR`) so every worker but the last drives full-width microkernel tiles.
#
# `g` IS A req#11 PARAMETER, NOT A TUNING ONE. A kernel that sweeps its columns in fixed-width groups
# and sends the `n mod group` tail to a DIFFERENT kernel reproduces the undivided grouping only if
# every band boundary is a multiple of that group width — otherwise a column moves between the two
# kernels, which are different reduction trees, and the bits change. `_NR` is not always that width:
# `_at_gemm_nr` gives 4 for AVX2 Float64 while gemv-T's deep sweep groups 8, so a 4-rounded band
# regroups on every AVX2 box. Callers whose kernel groups pass their own `g`.
@inline function _gemm_chunk(n::Int, nw::Int, i::Int, g::Int)
    blocks = cld(n, g)
    b0 = ((i - 1) * blocks) ÷ nw
    b1 = (i * blocks) ÷ nw
    j0 = b0 * g
    return j0, min(n, b1 * g) - j0
end
@inline _gemm_chunk(n::Int, nw::Int, i::Int) = _gemm_chunk(n, nw, i, _NR)

# The worker count a chunk of an `nw`-way `_gemm_chunk(n, nw, i)` split passes to `_gemm_core!` as
# "one of this many workers sharing the A-pack": `nw` when all of them will take part, else 1, the
# private pack. The shared pack meets at `_pool_barrier`, which releases only when all `nw` arrive,
# and a chunk with no columns returns before its product and never arrives.
#
# Every chunk is nonempty exactly when `cld(n, _NR) >= nw`. With `blocks = cld(n, _NR)`, chunk `i`
# holds blocks `(i-1)*blocks ÷ nw` up to `i*blocks ÷ nw`; the two quotients are of numbers
# `blocks / nw >= 1` apart, so they differ by at least one, and the chunk starts below `n`.
# With `blocks < nw` there are more chunks than blocks and one is empty.
#
# A function of the job's `n` and `nw` alone, so all workers of a job get the same answer; packing
# is a copy, so the answer does not change a bit of C.
@inline _gemm_coop_nw(n::Int, nw::Int) = cld(n, _NR) >= nw ? nw : 1

# The band granularity gemv-T needs: a multiple of every column-group width its sweep can run, so
# that no band boundary moves a column between two groupings (req#11). The sweep takes one of
# `_GEMVT_NC_ARMS` and the deep arm always takes `_GEMVT_NC_DEEP`; their least common multiple covers
# the lot.
# ponytail: one constant for all arms; compute the exact NC in the driver if small-`n` gemv-T ever
# needs the finer split that this granularity denies it.
const _GEMVT_BAND = lcm(_GEMVT_NC_ARMS..., _GEMVT_NC_DEEP)

# ── FLOP-BALANCED COLUMN SPLIT FOR A TRIANGULAR OUTPUT (syrk / syr2k / herk / her2k) ────────────────
# `_gemm_chunk`'s equal-WIDTH split is wrong for a triangle. Column j of a lower-triangular C has n − j
# live rows, so equal widths hand the first worker ~2x the work of the last: at P=6 the measured ratio
# between the busiest and idlest chunk is 11:1 for the extreme pair, and the join waits for the slowest.
#
# THIS IS NOT A KNOB — it is the exact solution of the equal-area equation, so there is nothing to tune
# and no PDM tier applies. Work in columns [0, j) of a LOWER triangle is the trapezoid
#     w(j) = n·j − j²/2
# Setting w(j_i) = (i/P)·w(n) = (i/P)·n²/2 and solving the quadratic gives
#     j_i = n·(1 − sqrt(1 − i/P))
# For an UPPER triangle the heights increase instead (column j has j+1 live rows), so w(j) = j²/2 and
#     j_i = n·sqrt(i/P)
# Both are exact in the continuum; the only approximation is the rounding below.
#
# ROUNDING. Boundaries snap to `_NR`, the microkernel's column granularity — a chunk that is not a whole
# number of `_NR` blocks runs a ragged edge kernel, which costs more than the imbalance it fixes. After
# rounding, the worst-case imbalance is one `_NR` block per worker, which at n=1024 and _NR=8 is 0.8%.
#
# DEGENERATION, by construction rather than by special case:
#   * P = 1            → returns [0, n), the whole triangle.
#   * small n          → several boundaries round to the same multiple of `_NR`; those workers get
#                        zero-length chunks and skip, exactly as `_gemm_run_chunk` already does on
#                        `len == 0`. So the split silently uses fewer workers rather than making ragged
#                        ones, which is the right answer when there is not enough work to go round.
#   * monotonicity     → `max` against the previous boundary, so a rounding wobble can never emit a
#                        negative length or let two workers overlap. Overlap would be a WRITE RACE on C,
#                        not merely a slow chunk, so this is a correctness guard and not tidiness.
#
# `g` replaces `_NR` as the rounding unit for a caller whose kernel groups columns differently, and `c`
# adds a fixed per-column cost in units of rows: column j then weighs rows(j) + c, the area becomes
# n²/2 + c·n, and the same quadratic solved with that offset gives, for target area W = t·(n²/2 + c·n),
#     upper  j = sqrt(c² + 2W) − c          lower  j = (n + c) − sqrt((n + c)² − 2W)
# both reducing to the forms above at c = 0. trmv-T passes `_trmvt_g()` and `_trmvt_colcost()`.
@inline function _tri_chunk(n::Int, nw::Int, i::Int, up::Bool, g::Int, c::Int = 0)
    nw <= 1 && return 0, n
    tot = n * n / 2 + c * n
    f(t) = iszero(c) ? n * (up ? sqrt(t) : 1 - sqrt(1 - t)) :
        up ? sqrt(c^2 + 2t * tot) - c : (n + c) - sqrt(max(0.0, (n + c)^2 - 2t * tot))
    b(t) = min(n, g * round(Int, f(t) / g))
    j0 = b((i - 1) / nw)
    j1 = i == nw ? n : max(j0, b(i / nw))      # last worker always closes the triangle exactly
    return j0, j1 - j0
end
@inline _tri_chunk(n::Int, nw::Int, i::Int, up::Bool) = _tri_chunk(n, nw, i, up, _NR)

# op(B)'s column slice. With `tB`, B is stored n×k and op(B)[:,jr] is B[jr,:] — a ROW slice, which is
# the same leading dimension at an element offset, not a column offset. Both cases are one PtrMatrix.
@inline function _gemm_bchunk(p::GemmPool{T}, j0::Int, len::Int) where {T}
    return p.tB ? PtrMatrix{T}(p.Bp + j0 * sizeof(T), len, p.k, p.ldb) :
        PtrMatrix{T}(p.Bp + j0 * p.ldb * sizeof(T), p.k, len, p.ldb)
end

# `nw` is an ARGUMENT, decoded from the same atomic load as the generation (worker) or the driver's own
# local — never a field read, so the chunk geometry cannot come from a later job than the one dispatched.
@noinline _throw_pool_kind() = throw(ArgumentError("thread pool: job kind not implemented for this element type"))
# The kinds tested behind `T <: BlasReal` are published for real element types only; for a complex pool
# their bodies are not compiled. A kind no line takes is an error, not a gemm.
@inline function _gemm_run_chunk(p::GemmPool{T}, nw::Int, i::Int) where {T}
    T <: BlasReal && p.kind == _MT_KIND_SYRK && return _syrk_run_chunk(p, nw, i)
    # `_trsm_run_chunk` is defined in level3.jl, which is included after this file — the call resolves
    # when it first runs, by which time both exist.
    p.kind == _MT_KIND_TRSM && return _trsm_run_chunk(p, nw, i)
    p.kind == _MT_KIND_LUAHEAD && return _luahead_run_chunk(p, nw, i)
    p.kind == _MT_KIND_TRSMR && return _trsmr_run_chunk(p, nw, i)
    p.kind == _MT_KIND_TRMMR && return _trmmr_run_chunk(p, nw, i)
    p.kind == _MT_KIND_TRMM && return _trmm_run_chunk(p, nw, i)
    p.kind == _MT_KIND_SYMM && return _symm_run_chunk(p, nw, i)
    p.kind == _MT_KIND_LASWP && return _laswp_run_chunk(p, nw, i)
    p.kind == _MT_KIND_COPY2D && return _copy2d_run_chunk(p, nw, i)
    p.kind == _MT_KIND_LUSTEP && return _lustep_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_AXPY && return _axpy_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_DOT && return _dot_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_ASUM && return _asum_run_chunk(p, nw, i)
    p.kind == _MT_KIND_SUMSQ && return _sumsq_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_SCAL && return _scal_run_chunk(p, nw, i)
    p.kind == _MT_KIND_COPY && return _copy_run_chunk(p, nw, i)
    p.kind == _MT_KIND_SWAP && return _swap_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_IAMAX && return _iamax_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_GER && return _ger_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_GEMVN && return _gemvn_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_GEMVT && return _gemvt_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_TRMVT && return _trmvt_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_TRMVN && return _trmvn_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_SYMV && return _symv_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_GBMVN && return _gbmvn_run_chunk(p, nw, i)
    p.kind == _MT_KIND_ELEM && return _elem_run_chunk(p, nw, i)
    T <: BlasReal && p.kind == _MT_KIND_ROWSPLIT && return _rowsplit_run_chunk(p, nw, i)
    p.kind == _MT_KIND_GEMM || _throw_pool_kind()
    j0, len = _gemm_chunk(p.n, nw, _mt_band(nw, i))
    len > 0 || return nothing
    Cc = PtrMatrix{T}(p.Cp + j0 * p.ldc * sizeof(T), p.m, len, p.ldc)
    Ac = PtrMatrix{T}(p.Ap, p.tA ? p.k : p.m, p.tA ? p.m : p.k, p.lda)
    # ROUTE FROM THE WHOLE PROBLEM, COMPUTE ON THE SLICE. `p.n` is the full column count; `len` is this
    # worker's share. Passing `p.n` keeps every size-keyed predicate answering what it answers serially,
    # so the worker count cannot change which route runs and therefore cannot change the result. See the
    # `nroute` note on `_gemm_core!`. Strassen is declined here because its recursion halves the column
    # count and a slice is not a closed column group; a partitioned Strassen has to run the identical
    # recursion per worker, which this call cannot express.
    # `lanroute` overrides the route token when the caller is splitting a LARGER problem into several
    # dispatches — getrf's look-ahead issues the trailing update as a narrow call plus a wide one, and
    # both must route from the full trailing width or the pair is not the single update it replaces.
    _gemm_core!(
        Cc, Ac, _gemm_bchunk(p, j0, len), p.alpha, p.beta, p.tA, p.tB, p.cA, p.cB,
        (-1, p.lanroute >= 0 ? p.lanroute : p.n, -1), _STR_OFF, _gemm_coop_nw(p.n, nw), i
    )
    return nothing
end

# The next panel, as ONE isbits value. Seven separate parameters on `_gemm_threaded!` would be seven
# more entries in a signature whose size already matters: a single added parameter on `_trsm!` was
# enough to push the ForwardDiff `gemm!` frame past the optimiser's budget (see `_gemm_core_out!`).
struct LuPanel{T}
    ptr::Ptr{T}
    ld::Int
    m::Int
    nb::Int
    ipiv::Ptr{Int}
    roff::Int
    ioff::Int
    nroute::Int
end
@inline _lupanel_none(::Type{T}) where {T} = LuPanel{T}(Ptr{T}(0), 1, 0, 0, Ptr{Int}(0), 0, 0, -1)

# ── LOOK-AHEAD CHUNK (getrf) ───────────────────────────────────────────────────────────────────────
# Worker 1 factors the NEXT panel; workers 2..nw apply the CURRENT panel's update to the trailing
# block, split `nw - 1` ways. One dispatch, two different bodies, no barrier: the panel writes its own
# columns and `ipiv`, the update writes the block to their right, and the two never touch the same
# element. The driver takes the last chunk, which is an update chunk as usual.
#
# THE ARITHMETIC IS THE SERIAL ARITHMETIC. The next panel may be factored only after the current
# panel's update has reached ITS columns, which the caller guarantees by issuing that narrow update
# before this dispatch — the same precondition the un-overlapped loop enforces. Every trailing element
# still receives its rank-nb updates in panel order. The column split runs over `nw - 1` workers
# rather than `nw`, which is safe for the reason the split is safe at all: it partitions n only, never
# k, so an element's k chain has one order at any worker count.
#
# `_getf2!` dispatches to `_getf2_blocked!` for a wide panel, which calls `trsm!` and `gemm!`. The pool
# is already claimed here, so those lose the claim and run serially — which is what a panel wants. The
# lost-claim path is what makes that safe, and it is why adding a job kind means checking every path
# out of the driver rather than only the happy one.
@noinline function _luahead_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    c1 = _luahead_split(p.n, p.lanb, nw)
    Ac = PtrMatrix{T}(p.Ap, p.tA ? p.k : p.m, p.tA ? p.m : p.k, p.lda)
    if i == 1
        Ap = PtrMatrix{T}(p.lap, p.lam, p.lanb, p.lald)
        ipv = PtrVector{Int}(p.laipiv, p.laioff + p.lanb)
        p.lainfo = _getf2!(Ap, p.lam, p.lanb, p.laroff, ipv, p.laioff)
        # Then the first `c1` update columns, alone — a private A-pack rather than the others'
        # cooperative one, since they may be past that barrier. Packing is a copy, so the two forms
        # hold the same values and the column's arithmetic is the same either way.
        c1 > 0 || return nothing
        Cc = PtrMatrix{T}(p.Cp, p.m, c1, p.ldc)
        _gemm_core!(
            Cc, Ac, _gemm_bchunk(p, 0, c1), p.alpha, p.beta, p.tA, p.tB, p.cA, p.cB,
            (-1, p.lanroute, -1), _STR_OFF, 1, 1
        )
        return nothing
    end
    # `nw - 1` workers over the columns past `c1`. This worker's band among them is its band among
    # all `nw` less the one worker 1 holds — which is band 1 unless the driver is alone in its group.
    j0, len = _gemm_chunk(p.n - c1, nw - 1, (_MT_G0[] > 1 ? _mt_band(nw, i) : i) - 1)
    len > 0 || return nothing
    j0 += c1
    Cc = PtrMatrix{T}(p.Cp + j0 * p.ldc * sizeof(T), p.m, len, p.ldc)
    # `p.n` is the whole update's width: route from the problem, compute on the slice. The A-pack is
    # shared among the `nw - 1` update workers, whose split is of `p.n - c1` columns.
    _gemm_core!(
        Cc, Ac, _gemm_bchunk(p, j0, len), p.alpha, p.beta, p.tA, p.tB, p.cA, p.cB,
        (-1, p.lanroute, -1), _STR_OFF, _gemm_coop_nw(p.n - c1, nw - 1), i - 1
    )
    return nothing
end

# Worker 1's share of the update columns beside the panel it factors. Without one, the job takes
# max(panel, update/(nw-1)) and at the early steps the panel is the shorter side — measured on Zen4,
# n=1024, three workers: 0.48 ms of panel against 1.74 ms of update on the other two at the first
# step — so worker 1 idles for most of the job.
#
# PDM: DERIVE — weights from flop counts, no literal. An update column costs 2·m·pb flops and the
# panel m·pb², i.e. pb/2 columns' worth, so the job is `n + pb/2` column-equivalents, each worker's
# share is a 1/nw of that, and worker 1's columns are what remains of its share after the panel. The
# panel kernel runs below the gemm's rate (its base sweeps are store-bound), which this weighting
# ignores: it leaves worker 1 somewhat overloaded rather than idle, and it adapts by itself if the
# panel kernel gets faster. Snapped down to whole `_NR` blocks, the band granularity the chunking
# deals in. Zero whenever the panel alone exceeds a share, which is the late steps' shape.
@inline function _luahead_split(n::Int, pb::Int, nw::Int)
    share = (n + pb ÷ 2) ÷ nw - pb ÷ 2
    return share <= 0 ? 0 : min(n, (share ÷ _NR) * _NR)
end

# ── getrf DATA MOVEMENT (column bands) ──────────────────────────────────────────────────────────
# Row swaps over this worker's columns. `C` is the column range being swapped, `lup` carries the
# pivots: `ipiv[ioff+1 : ioff+nb]` name the rows swapped with rows `ioff+1 : ioff+nb` — the same
# fields and the same meaning the look-ahead panel gives them. Each column is swapped by one worker,
# so the bands are independent and the order across bands cannot matter. `_laswp!` lives in lu.jl,
# included after this file; the call resolves when it first runs, as `_trsm_run_chunk`'s does.
@noinline function _laswp_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    j0, len = _gemm_chunk(p.n, nw, _mt_band(nw, i))
    len > 0 || return nothing
    V = PtrMatrix{T}(p.Cp + j0 * p.ldc * sizeof(T), p.m, len, p.ldc)
    _laswp!(V, PtrVector{Int}(p.laipiv, p.laioff + p.lanb), p.laioff + 1, p.laioff + p.lanb, 1, len)
    return nothing
end

# `C[:, band] .= A[:, band]`, column by column, each column one contiguous run of `m` elements.
# With `p.unit` the block is square and only its `p.up` triangle moves (potrf's pad round-trip); the
# bands then come from `_tri_chunk`, which deals out equal areas where `_gemm_chunk` deals equal widths.
@noinline function _copy2d_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    if p.unit
        j0, len = _tri_chunk(p.n, nw, i, p.up)
        len > 0 && _tricopy!(p.Cp, p.ldc, p.Ap, p.lda, p.n, p.up, j0, j0 + len)
        return nothing
    end
    j0, len = _gemm_chunk(p.n, nw, _mt_band(nw, i))
    len > 0 || return nothing
    _copy2d!(p.Cp + j0 * p.ldc * sizeof(T), p.ldc, p.Ap + j0 * p.lda * sizeof(T), p.lda, p.m, len)
    return nothing
end
@inline function _copy2d!(dst::Ptr{T}, ldd::Int, src::Ptr{T}, lds::Int, m::Int, n::Int) where {T}
    for j in 0:(n - 1)
        unsafe_copyto!(dst + j * ldd * sizeof(T), src + j * lds * sizeof(T), m)
    end
    return nothing
end
# Columns `j0:j1-1` (zero-based) of one triangle of an n×n block, diagonal included: rows `j:n-1` of
# column `j` for the lower triangle, rows `0:j` for the upper. Each column is one contiguous run.
@inline function _tricopy!(
        dst::Ptr{T}, ldd::Int, src::Ptr{T}, lds::Int, n::Int, up::Bool, j0::Int, j1::Int
    ) where {T}
    sz = sizeof(T)
    for j in j0:(j1 - 1)
        o = up ? 0 : j
        unsafe_copyto!(dst + (j * ldd + o) * sz, src + (j * lds + o) * sz, up ? j + 1 : n - j)
    end
    return nothing
end

# Meet every other worker on this job. Returns `false` if the job has failed, so a caller unwinds
# instead of waiting for a worker that will never arrive.
#
# TWO WAYS THIS HANGS, both designed out rather than tested for. A worker that took a different path
# would arrive a different number of times: `_strassen_workers` caps the worker count at the number of
# whole `_NR` blocks of base indices, so no worker gets an empty range and every worker walks the
# identical recursion. And a worker that throws would leave the rest here forever: the wait watches
# `failed`, which the worker loop and the driver both set when their chunk throws.
@inline function _pool_barrier(p::GemmPool{T}, nw::Int) where {T}
    nw <= 1 && return true
    # A MONOTONIC COUNTER, NOT A COUNTER THAT RESETS. Resetting it and then flipping a sense is the
    # textbook shape and it deadlocks here: between the reset and the flip, a worker released from
    # THIS barrier can reach the NEXT one and increment, and the reset then erases that arrival, so
    # the next barrier never reaches its target. Measured as a hang on the first threaded run.
    #
    # Counting arrivals for the whole job instead has nothing to race. A worker's ordinal tells it
    # which barrier it is in and what count releases that one. No worker can lap another, because
    # none passes a barrier until every worker has arrived at it.
    c = @atomic p.bar += 1
    target = ((c - 1) ÷ nw + 1) * nw
    (@atomic p.bar) >= target && return true
    # SPIN BEFORE YIELDING, the same shape as the worker park loop. Yielding on the first miss hands
    # the thread to the scheduler at every barrier, and there are 2·nodes of them per call — 16 at
    # depth 2. Measured with the yield-first form: a 5.85 ms fixed per-worker cost remained after the
    # A-side combines were split, about 270 ns per barrier per worker more than the spin form.
    # The waits here are short by construction: every worker holds an equal row band, so the spread
    # across arrivals is the imbalance of one elementwise pass, not of a product.
    while (@atomic p.bar) < target
        (@atomic p.failed) && return false
        span = _mt_poll_span(); t0 = time_ns()
        while true
            (@atomic p.bar) >= target && return true
            Base.Threads.atomic_fence()
            time_ns() - t0 >= span && break
        end
        GC.safepoint(); Base.yield()
    end
    return true
end

# ── SYRK / SYR2K CHUNK ─────────────────────────────────────────────────────────────────────────────
# A column range of a triangular C, sized by `_tri_chunk` so the FLOPS are balanced rather than the
# widths. The body is the ordinary serial packed-triangular kernel restricted to `[j0, j0+len)`: column
# blocks of C are write-disjoint, and the triangle is resolved inside `_trgemm_tiles!` from the
# absolute indices, so a worker computes exactly the tiles it owns.
#
# `sym2` IS A CORRECTNESS REQUIREMENT, not an optimisation. syr2k is C := αABᵀ + αBAᵀ + βC, i.e. TWO
# rank-k passes over the SAME C. Splitting them across workers — one worker per pass — would have two
# workers writing one column range, a plain data race. Running both passes inside ONE chunk on ONE
# column range keeps every write owned: worker i writes columns [j0, j0+len) and nothing else, twice.
# The per-worker packing is unchanged; only the column bound differs from the serial call.
#
# Both operands come from the pool's `Ap`/`Bp`. For syrk they are the same array (X = Y = A), which is
# why `Bp` is set to `Ap` by the dispatcher rather than left null.
# The whole triangle on this thread, for a caller that LOST the pool claim. Same body the chunk runs,
# with the full column range — so a loser computes exactly what the serial entry would have.
@inline function _syrk_serial_fallback!(
        C::PtrMatrix{T}, A::PtrMatrix{T}, B::PtrMatrix{T}, alpha::T, beta::T, tA::Bool, up::Bool, sym2::Bool
    ) where {T}
    k = tA ? A.m : A.n
    # Matches THE CHUNK, not the serial entry — a lost-claim caller must compute what the threaded
    # path would have, or the same call returns different last bits depending on who won a race. See
    # the kernel-choice note in `_syrk_run_chunk` for why the chunk does not use the serial kernel.
    if sym2
        # C already carries its β scaling (the driver applied it and passes β=0), so this is a pure
        # accumulate over the whole matrix. The ROUTE is the serial entry's, asked of the one
        # predicate rather than re-spelled here.
        _syr2k_accumulate!(_syr2k_route(T, C.n), up, tA, alpha, A, B, C, k, 0, C.n, false)
        return nothing
    end
    # Same overwrite decision as the chunk: `beta` is zero exactly when the driver skipped the zero pass.
    iszero(beta) ?
        _trgemm_packed!(Val(_tri_mr(T)), Val(_NR), up, alpha, A, tA, A, !tA, C, k, Val(true)) :
        _trgemm_packed!(Val(_tri_mr(T)), Val(_NR), up, alpha, A, tA, A, !tA, C, k)
    return nothing
end

# `y .+= a .* x` over this worker's element range. Nothing is packed, nothing is shared and no barrier is
# taken: the ranges are disjoint and every element's result depends only on its own inputs.
#
# `p.m`, NOT `len`, is handed to the kernel as the route width. That is req#11: `_axpy_simd!` picks its
# arm from two size-keyed predicates whose arms are not bitwise equivalent, so a chunk routing from its
# own length would compute different last bits than the serial call. Compute on the slice, route from the
# whole.
# ── THE REDUCTION PARTIALS BUFFER ───────────────────────────────────────────────────────────────────
# A PROCESS GLOBAL IS SOUND for it, by the same argument `_GPKSH_F64` records: the pool admits one job at
# a time process-wide under `_MT_CLAIM`, the driver sizes this inside that claim, and each worker
# writes only the block indices it owns. Nothing here is held across a yield by a caller, so it needs no
# task ownership. The buffer is per element type, so it needs only the one-job-at-a-time property of
# its own pool.
#
# A bare `const` Vector rather than a `OncePerProcess`: an owner reachable from a kernel takes a `lock()`
# whose first call descends through `yield()`/`wait()` into Base's `OncePerThread{Task}` scheduler, which
# the optimiser cannot get through — see the note at `_gemm_poolvec`.
const _REDP_F64 = Float64[]
const _REDP_F32 = Float32[]
@inline _red_partials(::Type{Float64}) = _REDP_F64
@inline _red_partials(::Type{Float32}) = _REDP_F32

# The ARGMAX partials: one BLOCK INDEX per block, so a single `Int` buffer serves every element type.
# Soundness is the argument above verbatim — one job at a time under `_MT_CLAIM` (shared by every
# element type, which is what keeps a Float64 and a Float32 argmax off this one buffer together), the
# driver sizes it inside the claim, each worker writes only the block slots it owns, nothing is held
# across a yield. It is deliberately NOT a second `Vector{T}` with the index stored as a float: the
# chunk needs no float round-trip and the only conversion left is the driver's single return, which
# `_iamax_mt_nmax` bounds.
const _REDI = Int[]
@inline _redi_partials() = _REDI

# Grow the partials buffer before the job is published. CALLED FROM THE DRIVER, INSIDE THE CLAIM — never
# from a chunk body, which must not allocate: the driver and every idle worker are in spin/wait loops
# with nowhere for a GC to progress from, and the symptom is a swallowed worker exception or a silent
# hang depending on the interleaving. Same rule as `_gpack_prefit!`.
#
# GROWTH GOES THROUGH `_ws_grow!`, the one registered `@noinline` growth barrier, rather than a bare
# `resize!` — the same convention every other pool here follows, and it costs nothing: `_ws_grow!`'s body
# IS `length(v) < n && resize!(v, n)`.
#
# It is a convention, not a repair, and the difference was measured. `kind` is a runtime argument of a
# `@noinline` callee, so this branch looks live on a GEMM call and an unregistered `resize!` here ought to
# break `gemm!`'s all-paths allocation proof. It does not: that proof is barrier-exempted for `gemm!`
# either way, and StrictModeTest falls back to a steady-state IR scan for it. A/B'd against the bare
# `resize!` form, `test/strictmode_tests.jl`'s "statically allocation-free" item is byte-identical in
# verdict and in its exemption notice. So registering the site buys correctness IF that exemption is ever
# lifted, and nothing today — do not cite it as the reason the proof holds.
@inline function _red_prefit!(::Type{T}, nblk::Int) where {T}
    _ws_grow!(_red_partials(T), nblk)
    return nothing
end

# Same contract, same call site, for the argmax buffer. The slots are ZEROED here rather than in the
# chunks: a worker writes only the blocks it owns, and `_red_chunk` hands out every block, but a
# chunk that threw would leave a stale index from an earlier, longer job behind — which the fold
# would then read as a live candidate pointing outside this vector. The driver re-throws before it
# folds, so this is belt-and-braces; it costs one pass over at most a few hundred `Int`s.
@inline function _redi_prefit!(nblk::Int)
    v = _redi_partials()
    _ws_grow!(v, nblk)
    # A plain loop, not `fill!(view(v, 1:nblk), 0)`: the `SubArray` is a heap object unless the
    # optimiser elides it, and this runs on a path an all-paths allocation proof reaches.
    @inbounds for b in 1:nblk
        v[b] = 0
    end
    return nothing
end

# One worker's share of the BLOCK GRID — block indices, not elements. Contiguous so each worker streams,
# and it is the grid that the fold order follows, so this decides only WHO computes a partial.
@inline function _red_chunk(nblk::Int, nw::Int, i::Int)
    per = cld(nblk, nw)
    b0 = (i - 1) * per + 1
    b0 > nblk && return (1, 0)
    return (b0, min(per, nblk - b0 + 1))
end

@noinline function _dot_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    B = _red_block(T)
    nblk = cld(p.m, B)
    b0, cnt = _red_chunk(nblk, nw, i)
    cnt > 0 || return nothing
    prt = _red_partials(T)
    sz = sizeof(T)
    for b in b0:(b0 + cnt - 1)
        off = (b - 1) * B
        len = min(B, p.m - off)
        # The UNCHANGED kernel on this block. Its length is the block's, never the worker's share — a
        # block is the unit the fold order is defined over, so a worker computing several of them must
        # still reduce each one separately or the grouping changes with `nw`.
        prt[b] = _dot_simd(len, p.Ap + off * sz, p.Bp + off * sz, T)
    end
    return nothing
end

@noinline function _asum_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    B = _red_block(T)
    nblk = cld(p.m, B)
    b0, cnt = _red_chunk(nblk, nw, i)
    cnt > 0 || return nothing
    prt = _red_partials(T)
    sz = sizeof(T)
    for b in b0:(b0 + cnt - 1)
        off = (b - 1) * B
        len = min(B, p.m - off)
        prt[b] = _asum_simd(len, p.Ap + off * sz, T)
    end
    return nothing
end

@noinline function _sumsq_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    B = _red_block(T)
    nblk = cld(p.m, B)
    b0, cnt = _red_chunk(nblk, nw, i)
    cnt > 0 || return nothing
    prt = _red_partials(T)
    sz = sizeof(T)
    for b in b0:(b0 + cnt - 1)
        off = (b - 1) * B
        len = min(B, p.m - off)
        prt[b] = _sumsq_simd(len, p.Ap + off * sz, T)
    end
    return nothing
end

# iamax over this worker's share of the block grid. Writes a 1-based index into the WHOLE vector, or 0
# for "nothing in this block beat the seed"; the driver's fold selects among them.
#
# `g` is recomputed per worker rather than carried in a pool field. It is one scalar load of the same
# element for everybody, and every worker must agree on it — see `_iamax_blocked_serial` for why the
# shared seed is what preserves netlib's NaN and tie semantics across the grid.
#
# `p.m` is the route token, exactly as `_scal_run_chunk` passes it: compute on the block, route from
# the whole. `_iamax_route!`'s three arms are keyed on a working-set size, so routing from `len` would
# put every block on the mid-size tree form and lose the past-L2 arm the undivided size selects.
@noinline function _iamax_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    B = _red_block(T)
    nblk = cld(p.m, B)
    b0, cnt = _red_chunk(nblk, nw, i)
    cnt > 0 || return nothing
    idx = _redi_partials()
    sz = sizeof(T)
    g = abs(unsafe_load(p.Ap, 1))
    for b in b0:(b0 + cnt - 1)
        off = (b - 1) * B
        len = min(B, p.m - off)
        v = _iamax_route!(p.m, len, p.Ap + off * sz, g)
        idx[b] = iszero(v) ? 0 : off + v
    end
    return nothing
end

# ger over this worker's columns. `x` is handed over WHOLE — every column of the rank-1 update needs
# all of it — while `y` and `A` are offset to the worker's column range. `p.n` goes in as the route
# token so the arm matches the undivided problem's; see `_ger_simd!` for why the ARM choice is a
# performance concern rather than a correctness one.
#
# THE BAND GRANULARITY, HOWEVER, IS req#11. The panel arm's NP-column panels run unguarded `muladd`s
# while its `len mod NP` remainder goes to `_axpy_simd!`, a different sequence of operations. Rounding
# the bands to whole panels keeps every column on the side the undivided sweep put it on. `lcm` because the band must satisfy
# the microkernel width too; both are powers of two in practice, so this is a `max`.
@noinline function _ger_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    j0, len = _gemm_chunk(p.n, nw, i, lcm(_NR, _ger_np()))
    len > 0 || return nothing
    sz = sizeof(T)
    _ger_simd!(
        p.m, len, p.alpha, p.Ap, p.Bp + j0 * sz,
        PtrMatrix{T}(p.Cp + j0 * p.ldc * sz, p.m, len, p.ldc), p.n
    )
    return nothing
end

# gemv-N over this worker's ROW BAND. A row band of a column-major matrix is a pointer bump and
# nothing else — the leading dimension is unchanged — so the band is a `PtrMatrix` over the same
# storage. `x` is whole, because every row needs all of it; `y` is offset, and each `y[i]` keeps its
# entire n-chain on one worker, so there is no partial to fold and nothing to combine after the join.
#
# β IS THE BAND'S OWN, and that is safe without any extra care because both panel drivers pre-scale
# the y-block they are about to accumulate into, right where they start. Two workers therefore cannot
# double-scale: each one touches only its own rows.
#
# `p.m` is the route token, and `p.up` carries `B0` — see `_gemvn_threaded!` for why it is passed
# rather than re-derived from `β`.
@noinline function _gemvn_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _l1_chunk(p.m, nw, i, T)
    len > 0 || return nothing
    sz = sizeof(T)
    Ab = PtrMatrix{T}(p.Cp + i0 * sz, len, p.n, p.ldc)
    yb = p.Bp + i0 * sz
    if p.up
        _gemv_n_simd!(len, p.n, p.alpha, Ab, p.Ap, yb, p.beta, Val(true), p.m, UInt(p.Cp))
    else
        _gemv_n_simd!(len, p.n, p.alpha, Ab, p.Ap, yb, p.beta, Val(false), p.m, UInt(p.Cp))
    end
    return nothing
end

# gemv-T over this worker's COLUMN BAND. A column band is a pointer bump of `j0 * ldc`, and y is
# offset to match: each `y[j]` keeps its entire m-chain on one worker, so the bands are
# write-disjoint and nothing is folded after the join.
#
# `blk` is computed from `p.n` — the UNDIVIDED column count — not from `len`. That mirrors what the
# 8-argument `_gemv_t_simd!` does for an unsplit call, and it is the first half of the route token;
# `p.n` is passed again as `nroute` so `_gemvt_deep` reads it too. Deriving `blk` from `len` would
# let a band take the per-column kernel where the whole problem is NC-blocked, which is a different
# accumulation, not just a different speed.
@noinline function _gemvt_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    j0, len = _gemm_chunk(p.n, nw, i, _GEMVT_BAND)
    len > 0 || return nothing
    sz = sizeof(T)
    Ab = PtrMatrix{T}(p.Cp + j0 * p.ldc * sz, p.m, len, p.ldc)
    yb = p.Bp + j0 * sz
    # The DRIVER's choice, carried in the job. Recomputing it gives the same answer for the public
    # entry and the WRONG one for a caller that forced it (`_qp_gemv_t!`), whose bands would then
    # fold differently from its own serial arm.
    blk = p.unit
    if p.up
        _gemv_t_simd!(p.m, len, p.alpha, Ab, p.Ap, p.beta, yb, Val(true), blk, p.n)
    else
        _gemv_t_simd!(p.m, len, p.alpha, Ab, p.Ap, p.beta, yb, Val(false), blk, p.n)
    end
    return nothing
end

# trmv-T over this worker's flop-balanced column range. Column j of an upper triangle carries j rows
# of work and of a lower one n − j, which is `_tri_chunk`'s convention.
@noinline function _trmvt_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    j0, len = _tri_chunk(p.n, nw, i, p.up, _trmvt_g(), _trmvt_colcost())
    len > 0 || return nothing
    _trmv_tcols!(
        p.up, p.unit, p.n, PtrMatrix{T}(p.Cp, p.n, p.n, p.ldc),
        PtrVector{T}(p.Bp, p.n), PtrVector{T}(p.Ap, p.n), j0, len
    )
    return nothing
end

# trmv-N over this worker's flop-balanced row range. Row i of an upper triangle carries n − i columns of
# work and of a lower one i + 1 — `_tri_chunk`'s convention with the roles of `up` swapped.
@noinline function _trmvn_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    r0, len = _tri_chunk(p.n, nw, i, !p.up, _trmvn_g(T))
    len > 0 || return nothing
    _trmv_fused8!(
        p.up, p.unit, p.n, PtrMatrix{T}(p.Cp, p.n, p.n, p.ldc),
        PtrVector{T}(p.Bp, p.n), PtrVector{T}(p.Ap, p.n), r0, r0 + len
    )
    return nothing
end

# symv over this worker's share of the FIXED column-block grid. Two destinations, and which one is
# decided by the block index rather than by the worker: block 1 accumulates straight into `y` (nothing
# else writes `y` during compute, and the driver's fold runs after the join), every other block zeroes
# and fills its own notepad slot. A worker holding several blocks therefore does both.
#
# The zeroing lives HERE and not in the driver on purpose: it is per-block over exactly the rows
# `_symv_rows` allows, which is what makes this identical to `_symv_blocked!`'s serial loop. Doing it
# in the driver would sweep all of `n` per block and cost more than the fold.
@inline function _symv_run_block!(
        p::GemmPool{T}, b::Int, nblk::Int, n::Int, NB::Int,
        part, npad::Int, Am
    )::Nothing where {T}
    j0, j1 = _symv_cols(b, nblk, n, NB)
    j1 > j0 || return nothing
    if isone(b)
        _symv_simd_cols!(p.up, n, p.alpha, Am, p.Ap, p.Bp, j0, j1)
    else
        zp = pointer(part, (b - 1) * npad + 1)
        lo, hi = _symv_rows(p.up, n, j0, j1)
        @inbounds for k in lo:hi
            unsafe_store!(zp, zero(T), k)
        end
        _symv_simd_cols!(p.up, n, p.alpha, Am, p.Ap, zp, j0, j1)
    end
    return nothing
end

@noinline function _symv_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    n = p.m
    nblk = _symv_nblk(n, T)
    NB = min(_SYMV_NB, _vwidth(T))
    part = _red_partials(T)
    npad = _symv_npad(n, T)
    Am = PtrMatrix{T}(p.Cp, n, n, p.ldc)
    # MIRRORED PAIRS, not `_red_chunk`'s contiguous run. A column block's work tapers across the
    # triangle, so a contiguous share concentrates it on one worker. The pair `{l, nblk+1-l}` spans
    # the same total for every `l`, so the shares are equal by construction and not by tuning.
    # Measured self-speedup at six threads, n=512/1024/2048: 1.76/2.09/2.52 contiguous against
    # 2.80/3.04/3.82 paired, with the serial arm unchanged within 2%. `nblk` of 8 yields only four
    # pairs, so four workers is the ceiling here whatever the thread count — 3.82 is 95% of it, and
    # raising `_SYMV_NBLK` is what would use more.
    # `_red_chunk` is left alone for `dot`/`asum`/`scal`/`iamax`, whose blocks carry equal work and
    # whose comment makes contiguity deliberate. Which block a worker holds is all that moves: the
    # driver folds in block order either way, so req#11 is untouched.
    half = cld(nblk, 2)
    for l in i:nw:half
        _symv_run_block!(p, l, nblk, n, NB, part, npad, Am)
        hi = nblk + 1 - l
        hi > l && _symv_run_block!(p, hi, nblk, n, NB, part, npad, Am)
    end
    return nothing
end

# `x .*= a` over this worker's element range. Elementwise, so no accumulation crosses the partition —
# but `_scal_simd!` does carry an L1-residency branch, so `p.m` is handed over as the route width for the
# same reason axpy does it: compute on the slice, route from the whole.
# A worker's slice of one Strassen combine pass: the SAME columns the leaf chunk of the same index
# owned, which is deliberate. The combine reads the `P` blocks six cores have just written, and the
# in-situ cost of these passes measures about twice their cost in isolation (0.657 ms against 0.323 at
# n=512); the leading hypothesis is dirty remote lines, so giving assembly chunk `i` the columns leaf
# chunk `i` wrote is the arrangement that would avoid the traffic. UNVERIFIED as the cause — the
# geometry costs nothing either way, so it is chosen as the one that cannot be worse.
#
# `_gemm_chunk` groups on `_NR`, so a column band is whole vector-width multiples and every chunk
# broadcasts over a contiguous block. Nothing here grows a buffer: every slot was fit by
# `_strassen_lvl_scratch` before the level's first leaf ran, so a chunk body cannot allocate inside a
# published job.
@noinline function _elem_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    j0, len = _gemm_chunk(p.n, nw, i)
    len > 0 || return nothing
    sz = sizeof(T)
    Cc = PtrMatrix{T}(p.Cp + j0 * p.ldc * sz, p.m, len, p.ldc)
    Ac = PtrMatrix{T}(p.Ap + j0 * p.lda * sz, p.m, len, p.lda)
    Bc = PtrMatrix{T}(p.Bp + j0 * p.ldb * sz, p.m, len, p.ldb)
    # `L` is only read when `unit` says it is present; when it is not, the broadcast that mentions it
    # is not the one that runs, so `Ac` stands in rather than building a handle on a null pointer.
    Lc = p.unit ? PtrMatrix{T}(p.lap + j0 * p.lald * sz, p.m, len, p.lald) : Ac
    _elem_comb!(
        Cc, Ac, Bc, Lc, p.alpha, p.beta,
        p.up ? -one(T) : one(T), p.sym2 ? -one(T) : one(T), p.unit
    )
    return nothing
end

@noinline function _scal_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _l1_chunk(p.m, nw, i, T)
    len > 0 || return nothing
    _scal_simd!(len, p.alpha, p.Cp + i0 * sizeof(T), p.m)
    return nothing
end

@noinline function _axpy_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _l1_chunk(p.m, nw, i, T)
    len > 0 || return nothing
    off = i0 * sizeof(T)
    _axpy_simd!(len, p.alpha, p.Ap + off, p.Cp + off, 0, p.m)
    return nothing
end

# NO ROUTE TOKEN, and that is checked rather than assumed: `_copy_simd!` and `_swap_simd!` are a single
# unrolled loop plus a scalar tail with no size-keyed predicate — no `_L1_BYTES` cut, no unroll knob — so
# there is no branch for a worker's own length to steer. They also perform no arithmetic: copy moves
# bytes and swap exchanges them, so no partition can change a bit and req#11 holds trivially rather than
# by construction.
@noinline function _copy_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _l1_chunk(p.m, nw, i, T)
    len > 0 || return nothing
    off = i0 * sizeof(T)
    _copy_simd!(len, p.Ap + off, p.Cp + off)
    return nothing
end

@noinline function _swap_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _l1_chunk(p.m, nw, i, T)
    len > 0 || return nothing
    off = i0 * sizeof(T)
    _swap_simd!(len, p.Ap + off, p.Cp + off)
    return nothing
end

@inline function _syrk_run_chunk(p::GemmPool{T}, nw::Int, i::Int) where {T}
    j0, len = _tri_chunk(p.n, nw, i, p.up)
    len > 0 || return nothing
    # BOTH operands take their shape from `tA`. In syrk X and Y are the SAME array; in syr2k they are A
    # and B, which the BLAS requires to have the same orientation. What differs between the two passes
    # is the transpose FLAG handed to the kernel (`tA` then `!tA`), never the storage shape — reading
    # Y's shape from `tB` would transpose one operand's dimensions and silently read out of bounds.
    X = PtrMatrix{T}(p.Ap, p.tA ? p.k : p.n, p.tA ? p.n : p.k, p.lda)
    Y = PtrMatrix{T}(p.Bp, p.tA ? p.k : p.n, p.tA ? p.n : p.k, p.ldb)
    C = PtrMatrix{T}(p.Cp, p.n, p.n, p.ldc)
    # ── WHICH KERNEL, AND WHY IT IS DELIBERATELY NOT THE SERIAL ONE ───────────────────────────────
    # For syrk the serial entry picks `_trgemm_packed_u!` when `_syrk_use_unified` (true for Float64 on
    # AVX-512); this chunk picks `_trgemm_packed!` instead. That is a MEASURED choice, not an
    # oversight, and an earlier comment here wrongly claimed the two matched.
    #
    # The unified kernel packs A FULL-HEIGHT for every column block. Serially that is one pass and it
    # wins by 3-12%. Split six ways, each worker repacks the whole of A for each of its blocks, and the
    # redundancy swamps the gain. Both kernels measured on the same box, same operands, 6 threads:
    #
    #        n     serial    threaded multi-pack    threaded unified
    #     1024    6.99 ms            2.00 ms             2.76 ms
    #     2048   56.1  ms           14.19 ms            17.92 ms
    #     4096  444    ms           98.96 ms           112.01 ms
    #
    # So the kernel that is SLOWER serially is faster threaded, by 11-38%. Absolute time is what the
    # caller gets, so the chunk keeps the multi-pack kernel.
    #
    # Running a different kernel here does NOT change the result. Both kernels pack unscaled and
    # apply α at the store in the same form, so a chunk and the serial entry agree bit for bit at
    # every α — which requirement 11 requires and `test/gemm_tests.jl` asserts with `===`, not a
    # tolerance. Folding α into the pack instead computes Σ(α·a)·b against the store form's
    # Σ α·(a·b), and those differ for any α that is not ±2ʲ; that is why the pack here is unscaled
    # even though scaling A is the cheaper place to do it.
    #
    # If the pack redundancy is ever fixed (a shared cooperative pack — the gemm pool wants it too),
    # re-measure this table: the unified kernel would then win on both counts and this comment is the
    # trigger to switch.
    if p.sym2
        # ROUTE FROM THE WHOLE PROBLEM (`p.n`), not this chunk's width: `_syr2k_route` keys on n, so a
        # chunk asking with `len` would pick a different kernel than serial and than its siblings.
        # C already carries its β scaling — the driver applied it and passes β=0 — so this is a pure
        # accumulate and `β0` is false.
        _syr2k_accumulate!(
            _syr2k_route(T, p.n), p.up, p.tA, p.alpha, X, Y, C, p.k,
            j0, j0 + len, false
        )
        return nothing
    end
    # `p.beta` is zero when the driver skipped the zero pass and every chunk must OVERWRITE its first
    # k-block, and one when C is already scaled and the chunk accumulates. `_syrk_serial_fallback!`
    # reads the same field, so a lost claim computes the same bits.
    iszero(p.beta) ?
        _trgemm_packed!(
            Val(_tri_mr(T)), Val(_NR), p.up, p.alpha, X, p.tA, Y, !p.tA, C, p.k,
            Val(true), j0, j0 + len
        ) :
        _trgemm_packed!(
            Val(_tri_mr(T)), Val(_NR), p.up, p.alpha, X, p.tA, Y, !p.tA, C, p.k,
            Val(false), j0, j0 + len
        )
    return nothing
end

# POLL, THEN SLEEP — and the polling window is the whole design, not a detail. Measured (same probe, 4
# workers, Zen4): a pool that only spins wakes in 570 ns but makes an unrelated workload in the same
# process 3.11x slower while doing NOTHING; a pool that only sleeps costs ~4000 ns per wake, which is
# worse than `@spawn`. Back-to-back BLAS calls land while the workers still poll and pay the cheap
# price; an idle process falls through to the sleep and costs its host nothing.
#
# The protocol has one trap, and the PREDICATE LOOP in the worker is the answer to it (an earlier
# design used a `_SLEEPING` announce flag instead; it deadlocked and is gone — see the driver's notify
# comment). A worker that found its job by SPINNING must never mistake an event that was set for that
# same job for new work: the event stays set, `wait` returns at once, and the worker must not re-run
# the previous chunk. So the worker waits in a loop around the GENERATION, treats a wake as "look
# again" rather than "there is work", and the driver notifies unconditionally, so no wake can be lost.
#
# HOW LONG A WAITER POLLS BEFORE IT YIELDS. Every wait in the pool — an idle worker's, the
# driver's join, a barrier — polls an atomic word in a fenced loop and yields the Julia thread between
# spans of polling, so that a task queued on that thread is not held up. A poll sees a change within
# nanoseconds; a yield is blind for as long as it takes. The span is `_MT_AMORTISE` yields long, so
# that the blind time is at most 1/`_MT_AMORTISE` of the polling time, the share of fixed overhead
# the amortisation floor already allows. The yield is timed on the host when the pool is created
# (`_mt_yield_ns`).
#
# THE SPAN IS HELD BY THE CLOCK, NOT BY A COUNT OF POLLS. A count needs the cost of one poll, and
# that cost is not a constant of the host: on Apple silicon the same loop reads 0.58 ns a poll in
# one call and 9.7 ns in another, so a count sized on one made the blind share seventeen times too
# small or too large in the other. A waiter therefore reads the clock after every poll, which
# costs it about 20 ns between two looks at the word.
#
# TWO SPANS, BECAUSE A YIELD DOES NOT COST THE SAME ON EVERY THREAD. The thread that runs Julia's
# event loop pays for waking that loop on every yield; the others do not. One yield with nothing
# else to run, timed directly: 640 ns on the main thread and 70 ns on a task bound to another
# thread on Zen4, 10 µs and 36 ns on Apple silicon. The pool is usually created from the main
# thread, so `_MT_POLL_NS_HOME` is taken on the creating thread and serves a waiter on that thread,
# and `_MT_POLL_NS` is taken on a worker's thread and serves every other. Both are zero until the
# pool has been measured; its workers yield between single looks until then.
const _MT_POLL_NS = Threads.Atomic{UInt64}(0)
const _MT_POLL_NS_HOME = Threads.Atomic{UInt64}(0)
@inline _mt_poll_span() = Threads.threadid() == _MT_HOME[] ? _MT_POLL_NS_HOME[] : _MT_POLL_NS[]

# One `yield()` on the calling thread with nothing else to run, in ns. A median of settled medians:
# the first yields of a thread cost several times what later ones do, and one settled run of
# readings can be made of those alone.
function _mt_yield_ns(step::Int, deadline::UInt64)
    one = function ()
        yield()
        return nothing
    end
    b = _mt_batch(one, step, deadline)
    return _mt_settled(() -> _mt_settled(() -> _mt_time(one, b), deadline), deadline)
end

# KEEP THE CORE AWAKE, NOT JUST THE THREAD. A worker that sleeps on its event leaves its core idle, and
# after a few milliseconds of that the kernel's idle governor puts the core into its deepest state —
# on Zen3 that is C2/CC6, which power-gates the core and FLUSHES its L1, L2 and TLB. The exit itself is
# cheap (18 us on that box); the cost is that the next call starts on cold per-core state, and the
# threaded L3 kernels pay for it heavily because their packs gather across pages. Measured on Zen3,
# six workers, n=2048, the driver busy for a fixed time between calls with NO memory traffic:
#
#     driver idle        0-2 ms    3 ms    5 ms
#     syrk GF/s            290      222     196
#     trmm GF/s            296      296     180
#
# A light spin on each worker core's SMT sibling keeps the CORE out of deep idle while the pool threads
# still sleep exactly as before, and the 5 ms loss goes from -30.8% to -0.2% (syrk) and -40.0% to -0.3%
# (trmm) — so it is the core's idle state, not this pool's wake protocol. AOCL is unaffected because
# its OpenMP runtime keeps threads spinning for a long time between calls.
#
# So an idle worker keeps polling, and so keeps its core busy, until a deadline measured from when it
# went idle, and only then sleeps. It YIELDS between spans of polling: a spin that never yields holds
# the Julia thread, and an unrelated `Threads.@threads` job issued right after a BLAS call then waited
# the WHOLE window (+10 ms at a 10 ms window, measured on Zen4). Yielding keeps the core just as awake
# — with nothing else runnable `yield` returns at once — and hands the thread over the moment another
# task wants it. Same Zen3 box, a 5 ms driver gap, window swept:
#
#     window           none    1 ms    3 ms    10 ms    20 ms
#     syrk GF/s         211     283     284      287      286
#     trmm GF/s         181     218     298      298      298
#     unrelated job     +4%     +2%     +2%      +1%      +2%
#
# The core only drops into the damaging state after ~2-3 ms of CONTINUOUS idleness, so a window W
# covers gaps up to about W + 2 ms. 10 ms covers the serial panel phases a blocked factorization runs
# between threaded trailing updates. Back-to-back calls are unchanged at every window, so arriving work
# is not delayed, and after the window the worker sleeps and an idle process costs its host nothing.
#
# WHEN THE CORE SLEEPS IS A PROPERTY OF THE HOST — its idle states and the OS governor choosing them —
# and nothing PureBLAS detects predicts it. So `deps/build.jl`, which Pkg runs after installing or
# updating the package, measures the onset once per machine, and the window is the gap the Zen3 window
# covers minus that onset (`_mt_keepawake_window`, keepawake.jl). It is read when the pool is created;
# an unmeasured host, or a store written on other hardware, keeps `_MT_KEEPAWAKE_NS`. The read sits
# in `set_num_threads`, which no `@ccallable` reaches, so a trimmed library never compiles it and
# keeps the default.
#
# The window in force, ns. Set once when the pool is created, before any worker reads it.
const _MT_KEEPAWAKE_HOST = Threads.Atomic{Int}(_MT_KEEPAWAKE_NS)

@inline function _mt_keepawake_ns()
    o = @inbounds _EXPINT[16]
    return o > 0 ? o * 1000 : (o < 0 ? 0 : _MT_KEEPAWAKE_HOST[])
end

@noinline _throw_gemm_worker() = error("PureBLAS: a threaded gemm worker failed; C is undefined")

# Wait until all `nwk` woken workers have bumped `p.done`.
#
# `@noinline` IS REQUIRED. The caller runs this from a `finally`, and when the driver's chunk threw,
# that `finally` runs while the exception unwinds. Julia miscompiles a loop written directly in such a
# `finally`: a loop over a local never exits (1.12.7 and 1.13.4), and a loop reading a field segfaults
# (1.13.4). The same loop behind a call boundary runs correctly on both.
#
# The DRIVER spins; only idle WORKERS have to be polite. Two reasons this is not the same trade as the
# worker loop. It has nothing else to do — it is inside a blocking BLAS call — so spinning costs the
# host nothing it was going to get back. And `wait` on an event can allocate, which `gemm!` may not do
# (req#10, and test/strictmode_tests.jl's static proof). The yield after a span of polling is NOT
# optional: a driver can run on the thread a sticky worker is bound to (any task that is not the pool's
# creator may), and a bare spin here then waits on a worker that can never be scheduled — a deadlock,
# once seen at 399% CPU. With `skip` that worker only bumps `done`, and it still needs this thread to
# do it.
@noinline function _mt_driver_join!(p::GemmPool, nwk::Int)
    while (@atomic p.done) < nwk
        span = _mt_poll_span(); t0 = time_ns()
        while (@atomic p.done) < nwk
            Base.Threads.atomic_fence()
            time_ns() - t0 >= span && break
        end
        (@atomic p.done) < nwk && yield()
    end
    return nothing
end

# A worker lives for the process (see `set_num_threads`): there is no shutdown path, and the negative-
# generation "shutdown" branch an earlier version carried was dead code — nothing ever set it — so it
# is not carried here either. A generation word is never negative: the counter starts at 1.
function _gemm_pool_worker(p::GemmPool, i::Int)
    seen = 0
    while true
        idle0 = time_ns()            # this worker just went idle; the keep-awake deadline counts from here
        # WAIT IN A LOOP AROUND THE PREDICATE, not on the wake. An event set for a job this worker
        # already found by SPINNING is still set the next time it tries to sleep, so `wait` returns at
        # once and proves nothing. The GENERATION is what says there is work. Without this loop that
        # stale event makes the worker re-run the PREVIOUS chunk over live output — silently wrong
        # results, and a `done` count that runs ahead of the driver.
        while (@atomic p.gen) == seen
            # A worker above the `set_num_threads` count takes no job, so it sleeps at once instead of
            # spinning for the keep-awake window on what is usually the SMT sibling of a working core.
            # A later, larger count wakes it: the driver notifies every worker its job uses.
            if i >= _MT_NTHREADS[]
                wait(p.evs[i])
                continue
            end
            found = false
            span = _MT_POLL_NS[]; t0 = time_ns(); t = t0
            while true
                if (@atomic p.gen) != seen
                    found = true
                    break
                end
                Base.Threads.atomic_fence()
                t = time_ns()
                t - t0 >= span && break
            end
            found && break
            # Inside the keep-awake window the worker yields and polls again; past it, it sleeps.
            if t - idle0 < _mt_keepawake_ns()
                yield()
            else
                wait(p.evs[i])
            end
        end
        # ONE load gives both the generation and this job's worker count (see `GemmPool`). A pool holds
        # `nw_max` workers but a given call may want fewer; the surplus see they are out of range and go
        # back to waiting WITHOUT touching `done` and WITHOUT reading any job field — the fields may
        # already belong to a later job, and `nw` from this load is the only thing that is certainly ours.
        seen = @atomic p.gen
        nw = _mt_gen_nw(seen)
        if i < nw
            # The worker on the driver's own thread takes no chunk; it only counts itself done. It MUST
            # count: the driver returns once `done` reaches its target, and a worker that had not yet
            # read `skip` by then could read a LATER job's value and run a chunk of that job twice.
            j = p.skip
            if i == j
                @atomic p.done += 1
            else
                # `done` MUST be bumped even when the chunk throws. An unhandled exception in a `@spawn`ed
                # task is stored in the task and surfaces only on `fetch`, which nothing here calls — so a
                # worker that died would leave the driver waiting on a count that can never arrive. The
                # flag turns that silent hang into a loud error at the call site.
                try
                    _gemm_run_chunk(p, j > 0 ? nw - 1 : nw, j > 0 && i > j ? i - 1 : i)
                catch
                    @atomic p.failed = true
                finally
                    @atomic p.done += 1
                end
            end
        end
    end
    return
end

# One pool per element type, created on first threaded use. `@noinline` with a single call site so the
# allocation it does — the tasks, the events — is ONE registered barrier, exactly like `_ws_grow!`.
#
# EACH WORKER IS STICKY TO ITS OWN THREAD, the way `@threads :static` places its tasks. A worker that
# can migrate re-enters the shared run queue at every `yield()` of its wait loops, and Julia may wake an
# idle thread to take it; whenever Julia has more threads than the process has CPUs — `-t N` adds an
# interactive thread, and `-t auto` counts SMT siblings — that woken thread competes with the working
# ones for a core. Measured on Zen4, getrf n=1024, quartiles (q25/median/q75), floating vs sticky:
#   4 CPUs, `-t 4,1`                     17-504 ms        -> 7.3/7.4/7.5 ms
#   4 cores x 2 SMT, `-t auto` (8+1)     10/14-30/156-343  -> 7.3 ms
#   the same plus two busy processes     60/175/254        -> 8.0/10.3/11.8 ms
#   the fleet's `-t 6,0`, one CPU/core   6.15 ms            -> 6.15 ms (gemm 7.37 -> 7.39 ms)
# Workers skip the thread that creates the pool — the one that called `set_num_threads`, usually the
# main task's and so the usual driver — so a driver is not sharing its thread with a worker it waits on.
# A driver on any other thread (a `Threads.@spawn`ed caller) does share it, and `_gemm_threaded!` has
# that worker sit the job out (`GemmPool.skip`) rather than run after the driver's own chunk.
# A CALLABLE, NOT A CLOSURE: a task body with a nameable type can be compiled ahead of time (see the
# `precompile` directives in PureBLAS.jl), where a closure is compiled on the worker's thread when the
# pool starts.
struct PoolWorkerJob{T}
    p::GemmPool{T}
    i::Int
end
(w::PoolWorkerJob)() = _gemm_pool_worker(w.p, w.i)

@noinline function _gemm_pool_start!(p::GemmPool)
    for i in 1:length(p.evs)
        t = Task(PoolWorkerJob(p, i))
        t.sticky = true
        ok = ccall(:jl_set_task_tid, Cint, (Any, Cint), t, p.tids[i] - 1)
        isone(ok) || error("PureBLAS: could not bind pool worker $i to thread $(p.tids[i])")
        schedule(t)
    end
    return p
end

@inline function _gemm_pool_new(::Type{T}) where {T}
    nwmax = max(1, Threads.nthreads() - 1)
    # The default pool minus the creating thread has at least `nthreads() - 1` threads, so every worker
    # gets a thread of its own.
    # `_MT_TIDS` is that thread list as `_mt_group_order!` ordered it. `set_num_threads` fills it before
    # the first pool exists, so the four pools agree on which worker index is which thread.
    tids = _MT_TIDS
    length(tids) >= nwmax ||
        error("PureBLAS: $nwmax pool workers but only $(length(tids)) threads to bind them to: $tids")
    p = GemmPool{T}(
        0, 0, false, [Threads.Event(true) for _ in 1:nwmax], tids[1:nwmax],
        Ptr{T}(0), Ptr{T}(0), Ptr{T}(0), 0, 0, 0, 1, 1, 1,
        zero(T), zero(T), false, false, false, false,
        _MT_KIND_GEMM, false, false, false, 0,
        Ptr{T}(0), 1, 0, 0, Ptr{Int}(0), 0, 0, -1, 0,
        0
    )
    return _gemm_pool_start!(p)
end

# Process-wide, one per element type — NOT per thread. A pool IS the shared resource; a per-thread pool
# would give every caller its own set of workers and oversubscribe the machine immediately.
#
# A ONE-ELEMENT VECTOR, NOT `Base.OncePerProcess`, and the reason is recorded rather than guessed. A
# `OncePerProcess` reachable from a kernel takes a `lock()` on its first call, and that lock descends
# through `yield()`/`wait()` into Base's own `OncePerThread{Task}` scheduler, which JET reports as
# "failed to optimize due to recursion". `test/Project.toml` already documents this exact artifact for
# `gemvn_minner` — "Nothing in PureBLAS is unstable there; the fix is to stop compiling the resolver in
# at all" — and its remedy there is a pin, which is not available to a pool that must exist at runtime.
# So the pool is never created ON the gemm path: `set_num_threads` creates it, and `gemm!` only ever
# reads `_MT_NTHREADS`, one atomic integer. An empty vector means threading is off; a `const` empty
# `Vector` is precompile- and trim-safe, and reading element 1 of a concretely typed vector keeps every
# consumer type-stable with no union in sight.
const _GEMM_POOL_F64 = GemmPool{Float64}[]
const _GEMM_POOL_F32 = GemmPool{Float32}[]
const _GEMM_POOL_C64 = GemmPool{ComplexF64}[]
const _GEMM_POOL_C32 = GemmPool{ComplexF32}[]
@inline _gemm_poolvec(::Type{Float64}) = _GEMM_POOL_F64
@inline _gemm_poolvec(::Type{Float32}) = _GEMM_POOL_F32
@inline _gemm_poolvec(::Type{ComplexF64}) = _GEMM_POOL_C64
@inline _gemm_poolvec(::Type{ComplexF32}) = _GEMM_POOL_C32
@inline _gemm_pool(::Type{T}) where {T} = @inbounds _gemm_poolvec(T)[1]

# Workers a threaded call may use, 1 = off. One atomic integer so the gemm entry costs a single load.
const _MT_NTHREADS = Threads.Atomic{Int}(1)

# How many callers have LOST the pool claim and run the serial fallback. A test witness and nothing
# else: the fallback for each job kind must return the winner's bits, and a concurrency test that
# asserts only agreement passes vacuously when the scheduler serialises its tasks and no caller ever
# loses. Bumped on the lost path only, which already pays for a full serial computation.
const _MT_LOST = Threads.Atomic{Int}(0)

# THE ONE THREADED-JOB CLAIM, shared by the four per-type pools. A task holds it from the CAS in
# `_gemm_threaded!` until the join completes, or until the setup fails before anything was published.
# A forced unwind out of the join leaves it held for the rest of the process, so every later threaded
# call runs serially. See there for what relies on it.
const _MT_CLAIM = Threads.Atomic{Bool}(false)

# How many jobs were published with a worker sitting out because the driver was on its thread. A test
# witness, like `_MT_LOST`: a placement test that only compares bits passes when the driver happened
# to land on a free thread. Bumped once per such job, on a path that is about to run a whole chunk.
const _MT_SKIPPED = Threads.Atomic{Int}(0)

# ── CACHE GROUPS ───────────────────────────────────────────────────────────────────────────────────
# Cores that share a last-level cache hand each other a freshly written line cheaply; cores that do not
# pay several times more for it. Measured on Zen3 (two groups of six cores, 32 MiB L3 each), ns per
# byte for one thread reading a buffer another has just written: 0.013 own write, 0.015 a core in the
# same group, 0.048 a core in the other group. A blocked LU hands such data between workers at every
# step, so `getrf!` keeps the hand-offs inside a group where it can (`_lustep_try!` in lu.jl), and for
# that the pool has to know which workers share a group with the thread that drives it.
#
# THE GROUPS ARE MEASURED, NOT LOOKED UP: the thread that creates the pool writes a buffer, each
# worker thread in turn times a read of it against a read of a buffer it wrote itself. Both reads
# are on the SAME core, back to back, so a slower core or a lower clock cancels in their ratio, and
# the workers are split only when those ratios fall into two sets with a clear gap between them —
# they are compared with each other, never with a fixed cost (`_mt_cut`). When every worker is in
# another group than the creator there is no gap to see, and the pool stays ungrouped. The measurement asks nothing of the operating system or the CPU about caches, so it
# runs on any machine Julia does; it is measured on x86-64 only (Zen3, Zen4).
#
# IT IS RIGHT FOR EXACTLY AS LONG AS THE THREADS STAY WHERE THEY WERE, so it is taken only when the
# operating system says they must: every thread bound to a single CPU (`_mt_affinity_count`). A
# thread allowed more than one CPU may be moved at any time and is left ungrouped, as is every
# thread on an OS that cannot bind one (macOS). It is taken once, when the pool is created: threads
# pinned after that are not seen.
#
# `_MT_TIDS` lists the worker threads with the creator's group first. `_MT_G0` is how many
# participants of a job belong to that group when the driver is the creator — its workers plus the
# driver itself — or `typemax(Int)` when no split is known; a job with at most that many workers
# never leaves the group. `_MT_HOME` is the creator's thread, the only driver the count is true for.
const _MT_TIDS = Int[]
const _MT_G0 = Threads.Atomic{Int}(typemax(Int))
const _MT_HOME = Threads.Atomic{Int}(0)

# The band a chunk takes in a job that splits columns left to right. The driver runs chunk `nw` but
# sits in the first group, so when the workers span groups it takes the band beside that group's
# instead of the last one: each group then holds one contiguous run of columns, in the same place
# from job to job. Which worker computes a band never changes the band's arithmetic. Measured on
# Zen3, three workers in each of two groups, getrf n=2048: 26.99 ms with this order, 27.46 without;
# n=512 to 1024 are unchanged by it.
@inline function _mt_band(nw::Int, i::Int)
    g0 = _MT_G0[]
    nw > g0 || return i
    return i < g0 ? i : (i == nw ? g0 : i + 1)
end

# How many whole-step getrf jobs were published. A test witness, like `_MT_SKIPPED`: the bit
# comparison that covers the grouped step passes without it whenever the step is not taken.
const _MT_LUSTEPS = Threads.Atomic{Int}(0)

# One round on the calling thread: time a read of `shared`, which another thread has just written,
# against a read of `own`, written here first. The sum is returned so neither read can be dropped.
function _mt_xfer_ratio(shared::Vector{UInt64}, own::Vector{UInt64}, r::Int)
    t0 = time_ns()
    s = sum(shared)
    t1 = time_ns()
    fill!(own, r % UInt64)
    t2 = time_ns()
    s += sum(own)
    t3 = time_ns()
    return (t1 - t0) / max(1, t3 - t2), s
end

# A task bound to thread `tid`, the placement `_gemm_pool_start!` gives a worker.
function _mt_on_thread(f, tid::Int)
    t = Task(f)
    t.sticky = true
    isone(ccall(:jl_set_task_tid, Cint, (Any, Cint), t, tid - 1)) ||
        error("PureBLAS: could not bind a task to thread $tid")
    schedule(t)
    return t
end

# The two task bodies of the measurement, as callables for the reason `PoolWorkerJob` gives.
#
# A reader stays on its thread for the whole measurement and waits for its turn in a fenced loop
# rather than being started once per reading. A core left idle between readings drops into a sleep
# state, and its next reading then times the wake and a cold cache instead of the transfer: measured
# on Zen3, three workers in each of two groups, a pool created in a fresh process found the split in
# 2 of 5 processes with a task per reading. `turn` names the reader whose reading is due, 0 while the
# creating thread refills the buffer, and -1 when the measurement is over. The loop passes a GC
# safepoint on every look, because a thread that spins without one would stall a collection
# another thread asks for.
struct XferJob
    turn::Threads.Atomic{Int}
    w::Int
    out::Base.RefValue{Float64}
    shared::Vector{UInt64}
    own::Vector{UInt64}
end
function (j::XferJob)()
    r = 0
    while true
        t = j.turn[]
        t < 0 && return nothing
        if t == j.w
            j.out[] = _mt_xfer_ratio(j.shared, j.own, r += 1)[1]
            j.turn[] = 0
        end
        Base.Threads.atomic_fence()
        GC.safepoint()
    end
    return
end
struct AffinityJob
    cpu::Vector{Int}
    w::Int
end
(j::AffinityJob)() = (j.cpu[j.w] = _mt_bound_cpu(); nothing)
struct YieldJob
    out::Threads.Atomic{UInt64}          # 0 until the time is in
    step::Int
    deadline::UInt64
end
(j::YieldJob)() = (j.out[] = max(1, unsafe_trunc(UInt64, _mt_yield_ns(j.step, j.deadline))); nothing)

# The CPUs the calling thread may run on, one entry per CPU, nonzero where allowed; empty when the
# operating system does not say. libuv answers on Linux, FreeBSD and Windows and reports "not
# supported" on macOS, which has no thread affinity to report.
function _mt_affinity_mask()
    n = Int(ccall(:uv_cpumask_size, Cint, ()))
    n > 0 || return Cchar[]
    mask = zeros(Cchar, n)
    self = Ref(ccall(:uv_thread_self, UInt, ()))
    iszero(ccall(:uv_thread_getaffinity, Cint, (Ptr{UInt}, Ptr{Cchar}, Csize_t), self, mask, n)) || return Cchar[]
    return mask
end

# How many CPUs the calling thread may run on, or 0 when the operating system does not say.
_mt_affinity_count() = count(!iszero, _mt_affinity_mask())

# The one CPU the calling thread is bound to, numbered from 1 in libuv's mask, or 0 when it may run
# on more than one or the operating system does not say.
function _mt_bound_cpu()
    mask = _mt_affinity_mask()
    return isone(count(!iszero, mask)) ? findfirst(!iszero, mask) : 0
end

# The CPU each thread is bound to — the calling thread first, then `tids` in order — or empty unless
# every one of them is bound to exactly one CPU. The caller is asked first: a process that pins
# nothing — the usual one — is answered without waking a thread.
function _mt_bound_cpus(tids::Vector{Int})
    c = _mt_bound_cpu()
    iszero(c) && return Int[]
    cpu = zeros(Int, length(tids))
    foreach(wait, [_mt_on_thread(AffinityJob(cpu, w), tid) for (w, tid) in pairs(tids)])
    any(iszero, cpu) && return Int[]
    return pushfirst!(cpu, c)
end

# PDM: Literal — how far apart two sets of workers must read before they are called two groups: the
# lowest median of the far set over the highest of the near set. It separates two effects of
# different size, and the spread of the readings cannot place it: workers inside one group differ
# from each other by a few percent, steadily, so a margin taken from their noise splits a single
# group (measured: 18% of pools on six Zen3 cores of one group, with the margin set to each set's
# own interquartile width). Zen3, two groups: medians 1.36-1.48 near and 4.02-4.86 far, a gap of
# 2.7; six workers inside one group read 1.42-1.48, a widest gap of 1.04.
const _MT_GROUP_GAP = 2.0   # req8-ok: separation margin between two measured clusters (gap 2.7 against 1.04), not a perf tuning

# Cut the workers in two by their readings (`rd[w]` holds worker `w`'s) and return the far set, all
# false when there is none: the cut is at the widest gap between the workers' medians, and counts
# only when that gap reaches `_MT_GROUP_GAP`. The readings are compared with each other, never
# with a fixed cost, so a machine on which every worker reads alike has one group whatever that
# reading is.
function _mt_cut(rd::Vector{Vector{Float64}})
    far = falses(length(rd))
    med = [sort(x)[(length(x) + 1) ÷ 2] for x in rd]
    p = sortperm(med)
    gap, cut = findmax([med[p[j + 1]] / med[p[j]] for j in 1:(length(p) - 1)])
    gap >= _MT_GROUP_GAP && (far[p[(cut + 1):end]] .= true)
    return far
end

# Which of `tids` read the calling thread's fresh lines at a clearly higher cost than the rest; all
# false when there is no such set.
#
# Every round gives each worker one more reading. The first cut is taken once a worker has three,
# the fewest whose median a single reading taken across an interrupt cannot move, and the answer is
# accepted at the first round that repeats the one before it — the point where another round has
# stopped changing the outcome. No round count is fixed; a measurement still unsettled at
# `deadline` reports no split.
function _mt_group_split(tids::Vector{Int}, shared::Vector{UInt64}, deadline::UInt64)
    turn = Threads.Atomic{Int}(0)
    ratio = Ref(0.0)
    ts = [_mt_on_thread(XferJob(turn, w, ratio, shared, similar(shared)), tid) for (w, tid) in pairs(tids)]
    rd = [Float64[] for _ in tids]
    prev = nothing
    r = 0
    return try
        while true
            for w in eachindex(tids)
                fill!(shared, r % UInt64)
                turn[] = w
                while !iszero(turn[])
                    Base.Threads.atomic_fence()
                    GC.safepoint()
                end
                r > 0 && push!(rd[w], ratio[])           # round 0 compiles and warms; it is not kept
            end
            r += 1
            time_ns() >= deadline && return falses(length(tids))
            length(first(rd)) >= 3 || continue
            far = _mt_cut(rd)
            far == prev && return far
            prev = far
        end
    finally
        turn[] = -1
        foreach(wait, ts)
    end
end

# Fill `_MT_TIDS`, `_MT_G0` and `_MT_HOME`. Called once, by the thread creating the pools, under
# `_MT_SETUP_LOCK`; it allocates, like the rest of that setup path.
function _mt_group_order!(deadline::UInt64)
    tids = filter(!=(Threads.threadid()), Threads.threadpooltids(:default))
    empty!(_MT_TIDS); append!(_MT_TIDS, tids)
    _MT_G0[] = typemax(Int)
    _MT_HOME[] = Threads.threadid()
    (length(tids) >= 2 && !isempty(_mt_bound_cpus(tids))) || return nothing
    # Half an L2: more than an L1, so the read is long against the clock's resolution, and small
    # enough that the writer still holds every line in its own L2 when the reader asks for it.
    shared = Vector{UInt64}(undef, max(1, (_L2_BYTES ÷ 2) ÷ sizeof(UInt64)))
    far = _mt_group_split(tids, shared, deadline)
    any(far) || return nothing
    empty!(_MT_TIDS)
    append!(_MT_TIDS, tids[.!far]); append!(_MT_TIDS, tids[far])
    _MT_G0[] = count(!, far) + 1
    return nothing
end

# PDM: Literal — how long the pool may spend measuring its host when it is created. A limit on a
# one-off cost, stated rather than measured: no property of a machine places it. Every stopping
# rule below also stops at this deadline and uses the readings it has.
const _MT_MEASURE_NS = 10_000_000   # req8-ok: time limit on a one-off setup cost, not a tuning value

# The smallest step the clock shows between two consecutive readings: its resolution, or what
# reading it costs where that is larger (42 ns on Apple silicon, 20 ns on Linux x86-64). Steps are
# taken until one is no smaller than the smallest before it.
function _mt_clock_step()
    s = typemax(Int)
    while true
        t0 = time_ns()
        t = time_ns()
        while t == t0
            t = time_ns()
        end
        d = Int(t - t0)
        d >= s && return s
        s = d
    end
    return
end

# ns per call of `f`, timed over `b` consecutive calls.
function _mt_time(f, b::Int)
    t0 = time_ns()
    for _ in 1:b
        f()
    end
    return (time_ns() - t0) / b
end

# The number of consecutive calls of `f` to time as one reading: doubled until the reading spans
# `_MT_AMORTISE`² clock steps. A reading a few steps long moves by a whole step at a time — an
# empty fork-join on Apple silicon reads 4, 5 or 6 steps, ±20% — and the floor is built from 1/
# `_MT_AMORTISE` shares, so the clock is allowed 1/`_MT_AMORTISE` of one such share.
#
# Each size is judged on a SETTLED reading, not on one call: the first call of anything here is
# slow — a worker has to be woken, code and data are cold — and a single slow call looks long
# enough at a batch of one.
function _mt_batch(f, step::Int, deadline::UInt64)
    b = 1
    while time_ns() < deadline
        t = let b = b                        # a fresh binding: the closure must not capture the loop's own
            _mt_settled(() -> _mt_time(f, b), deadline)
        end
        t * b >= _MT_AMORTISE^2 * step && break
        b *= 2
    end
    return b
end

# The median of repeated readings of `f`, taken until one falls inside the range of those before
# it — the point where another reading has stopped saying anything new about the spread — or until
# `deadline`. No count is fixed: a quiet host settles in three readings, a noisy one takes more.
function _mt_settled(f, deadline::UInt64)
    xs = Float64[f(), f()]
    while true
        lo, hi = extrema(xs)
        x = f()
        push!(xs, x)
        (lo <= x <= hi || time_ns() >= deadline) && break
    end
    return sort!(xs)[(length(xs) + 1) ÷ 2]
end

# Flops per nanosecond one core retires in the kernel a pooled chunk near the floor runs: the
# unpacked SIMD product, on operands that together fill the L1 — the size of the calls the floor
# decides between. NOT the public `gemm!`: that entry may hand a call to a route no pooled chunk
# takes (Apple's SME kernel owns Float64 products and reads eight times the rate of the vector
# kernel the pool's chunks run there), and its rate would set a floor for work that never happens.
# A median of settled medians: the first products of a process run on cold code and cold pages,
# and one settled run of readings can be made of those alone.
function _mt_flop_rate(step::Int, deadline::UInt64)
    product = L1Product()
    b = _mt_batch(product, step, deadline)
    ns = _mt_settled(() -> _mt_settled(() -> _mt_time(product, b), deadline), deadline)
    return 2.0 * product.n^3 / ns
end

# One call of that product, on operands of its own.
struct L1Product
    n::Int
    A::Matrix{Float64}
    B::Matrix{Float64}
    C::Matrix{Float64}
end
function L1Product()
    n = max(_NR, min(isqrt(_L1_BYTES ÷ (3 * sizeof(Float64))), _GEMM_UNPACK_MAX))
    return L1Product(n, fill(0.5, n, n), fill(0.25, n, n), zeros(n, n))
end
function (p::L1Product)()
    GC.@preserve p _gemm_unpacked!(Val(false), Val(true), p.n, p.n, p.n, 1.0, _pm(p.A), _pm(p.B), 0.0, _pm(p.C))
    return nothing
end

# The round trip of the smallest threaded job there is — the driver and one worker, with nothing to
# do: an empty copy — in ns. This is the pool's own publish, wake and join. A reading during which
# some other caller held the pool ran no job; it is taken again. A median of settled medians, for
# the reason `_mt_flop_rate` gives.
function _mt_join_cost(step::Int, deadline::UInt64)
    z = PtrMatrix{Float64}(Ptr{Float64}(0), 0, 1, 1)
    trip = function ()
        _gemm_threaded!(z, z, z, 1.0, 0.0, false, false, false, false, 2, _MT_KIND_COPY)
        return nothing
    end
    b = _mt_batch(trip, step, deadline)
    reading = function ()
        while true
            lost = _MT_LOST[]
            ns = _mt_time(trip, b)
            _MT_LOST[] == lost && return ns
            yield()
        end
        return
    end
    return _mt_settled(() -> _mt_settled(reading, deadline), deadline)
end

# Measure the polling spans and what the amortisation floor is built from. Called once, under
# `_MT_SETUP_LOCK`, after the pools exist and before a thread count above one is published: the
# workers are all asleep, so a worker's thread is free to time its own yields. The creating thread
# polls for that time instead of blocking on the task, so that it is doing what a driver does
# while a worker idles: running, not asleep. A worker polls for a job only while it is inside the
# published count, so that count is raised to two for the join readings: one worker polls and the
# rest sleep. `_MT_FLOOR` still refuses every Level-3 call meanwhile, and a byte-floored call that
# takes the pool is seen through `_MT_LOST`. A pinned floor is not measured.
function _mt_measure_host!(deadline::UInt64)
    h = _MT_HOST
    step = _mt_clock_step()
    p = _gemm_pool(Float64)
    _MT_POLL_NS_HOME[] = unsafe_trunc(UInt64, _MT_AMORTISE * _mt_yield_ns(step, deadline))
    there = Threads.Atomic{UInt64}(0)
    _mt_on_thread(YieldJob(there, step, deadline), maximum(_MT_TIDS))
    while iszero(there[])
        Base.Threads.atomic_fence()
        GC.safepoint()
    end
    _MT_POLL_NS[] = _MT_AMORTISE * there[]
    @static if isnothing(_GEMM_MT_WORK_PREF)
        h.flops_per_ns = _mt_flop_rate(step, deadline)
        _MT_NTHREADS[] = 2
        h.join_ns = _mt_join_cost(step, deadline)
    end
    h.measured = true
    return nothing
end

# The participating worker (index below `nw`) bound to the calling thread, or 0. `tids` never changes
# after the pool starts, so this needs no claim.
@inline function _mt_self_worker(p::GemmPool, nw::Int)
    tid = Threads.threadid()
    for i in 1:(nw - 1)
        p.tids[i] == tid && return i
    end
    return 0
end

"""
    set_num_threads(n::Integer) -> Int

Use at most `n` threads inside PureBLAS's threaded kernels, and return the value actually set. `1`
turns threading off. Capped at `Threads.nthreads()`, because the workers are Julia tasks and there is
nothing to run them on beyond that, and at the number of physical cores the process may run on: a
second worker on an SMT sibling adds no arithmetic and makes the pool's hand-offs fragile under load.
When every thread is bound to a single CPU (ThreadPinning.jl, or any other pinning made before the
first call asking for more than one thread), the cores among those CPUs are measured on that call,
in a few milliseconds, by timing whether threads slow each other down; elsewhere the count comes
from the process's CPU count and the machine's threads per core. On a part with a slower
Efficiency tier (Apple silicon) only the cores outside that tier count: the pool splits a job into
equal chunks, so one chunk on an Efficiency core sets the time of the job. Setting the environment
variable `PUREBLAS_MT_ALL_THREADS=1` (exactly `"1"`) lifts the core cap; it is read on every call.

Threading is **off until you call this**. That is deliberate: a BLAS that silently takes every thread
in the process is a surprise to whatever else the process is doing, and the shape matches
`openblas_set_num_threads`, which is what a host expects to find. While [`activate`](@ref) is in
effect, `LinearAlgebra.BLAS.set_num_threads(n)` calls this as well.

The call that creates the pool also measures the host, once, in a few milliseconds: what waking the
pool and joining it costs and how fast one core multiplies, which together set the size below which a
call stays on one thread; how long a waiting thread polls between yields; and, when every thread is
bound to a single CPU, which worker threads share a last-level cache with the calling thread, so that
`getrf!` can keep a panel step's data inside one cache group on a machine that has several. That last
measurement describes the threads where they are at that moment: pin them first. Threads that are not
pinned, and machines with a single group, are left ungrouped.

The worker pool is created on the first call that asks for more than one thread, and lives for the rest
of the process — upstream reports that adopted threads which come and go leak their thread storage and
heap, so a pool is created once and never retired. Later calls only change how many of those workers a
call may use; they do not create or destroy threads.
"""
# Pool creation is under a lock. Without one, two concurrent first calls both see an empty vector and
# both `push!` a pool: two sets of workers, and a `Vector` mutated from two threads at once. This is the
# cold, allocating setup path and never `gemm!`'s, so the lock costs the kernel nothing and stays out
# of its static no-allocation proof. The clamp also bounds `nw` to what the packed generation word can
# carry (`_MT_NW_MASK`, see `GemmPool`); no fleet box comes near it, but the invariant must not depend
# on that.
const _MT_SETUP_LOCK = ReentrantLock()

# ONE WORKER PER PHYSICAL CORE. Two workers on SMT siblings share one core's FMA units, so the second
# adds no arithmetic, and every hand-off in the pool then waits on more runnable threads than there are
# cores. Measured on Zen4 restricted to 4 cores x 2 SMT, n=1024, `-t auto` (8 Julia threads):
#   no other load       8 workers: gemm 18.0 ms, getrf 14-19 ms    capped to 4: gemm 10.7 ms, getrf 12-13 ms
#   two busy processes  8 workers: gemm 5321-18091 ms, getrf 185-12768 ms    capped: gemm 22 ms, getrf 29-36 ms
# `-t 4` on the same CPUs, for reference: gemm 10.7 / 21.4 ms, getrf 7.7-11.8 / 9.7-10.6 ms. These were
# taken with floating workers; the remaining cost of the surplus Julia threads is what the sticky
# placement in `_gemm_pool_start!` removes.
#
# The count is over the CPUs this process may run on (`taskset`, cgroups), not the whole machine.
#
# JULIA-ONLY, SO IT IS THE SAME CODE ON EVERY OS: the CPUs this process may use (`Sys.EFFECTIVE_CPU_THREADS`,
# libuv's count, which honours affinity and on Linux a cgroup CPU quota) divided by the machine's threads
# per core (`Sys.CPU_THREADS` over CPUSummary's core count). Both are read once at startup, so threads a
# host pins afterwards (ThreadPinning.jl, bench/plots.jl's `_pin_threads!`) do not move it.
#
# Where it is exact: any CPU set made of whole cores — the whole machine, a container or `taskset` of
# whole cores — and any machine without SMT (Apple silicon, most arm64). Where it is not, both measured:
#   * one logical CPU taken from each core of an SMT machine (`taskset -c 0,2,4,…`, how the benchmark
#     fleet runs): it halves the count — Zen4, 6 such CPUs, 3 instead of 6;
#   * a virtual machine whose CPUID reports every vCPU as a core: it counts SMT siblings as cores —
#     GitHub's Linux runners, 4 vCPUs on 2 cores, report 4.
# Julia exposes no core-sibling topology. When every thread is bound to one CPU, the cores among
# those CPUs are measured instead (`_mt_pinned_cores!`), which corrects the first case; the second,
# and every process whose threads are not all bound, keeps this count.
function _mt_physical_cores()
    c = _MT_PINNED_CORES[]
    c > 0 && return c
    cores = max(1, Int(num_cores()))
    tpc = max(1, Sys.CPU_THREADS ÷ cores)
    return clamp(cld(Sys.EFFECTIVE_CPU_THREADS, tpc), 1, cores)
end

# CORES AMONG PINNED CPUS, MEASURED. Two threads on SMT siblings share one core's FMA units and its
# L1, so a product that fills both from one thread (`L1Product`) runs about half as fast on each when
# both run it at once; on two cores neither slows. That slowdown is what is read, and nothing about
# the CPU's numbering or topology is asked of the OS, so it runs wherever libuv reports thread
# affinity (Linux, FreeBSD, Windows; not macOS, which has none and keeps the formula above).
#
# `_MT_PINNED_CORES` is the count once measured, 0 when it could not be (threads not all bound,
# readings unclear, or out of time), and -1 before the first call that asks for more than one
# thread. Taken once, like the cache groups: threads pinned after it are not seen.
const _MT_PINNED_CORES = Threads.Atomic{Int}(-1)

# PDM: Literal — where a slowdown reading (the product's time on a thread while other threads run
# it, over its time while they wait) stops reading as "no shared core" and starts reading as "shared
# core". The first outcome is 1 by construction: every thread is in the same state in both readings
# except the loaded ones, none of which shares the core. The second is at most 2, the two threads
# splitting the core's units, and less by what the waiting sibling already cost the reference: its
# pause loop slows the product 1.20x on Zen3 and 1.09x on Zen5. Measured with every thread bound,
# -t 6, 12 and 24 on Zen3 and -t 6 and 12 on Zen5: no shared core 0.98-1.02 on both (over a hundred
# readings); shared core 1.55-1.59 on Zen3 (12 readings), 1.77-1.85 on Zen5 (27). The count, one
# fresh process each, one CPU per core and both siblings of some or all cores: right in 75 of 75 on
# Zen3 and 50 of 50 on Zen5. A reading below 2^(1/4) counts as no shared core, above
# 2^(1/2) as shared, and between them as neither, which reports the count unknown. No property of a
# machine places these margins.
const _MT_SMT_LO = 2.0^(1 / 4)   # req8-ok: margin between the 1x and shared-core outcomes, measured above, not a perf tuning
const _MT_SMT_HI = 2.0^(1 / 2)   # req8-ok: margin between the 1x and shared-core outcomes, measured above, not a perf tuning

# EVERY THREAD WAITS ON A PAUSE LOOP FOR THE WHOLE COUNT. A waiting sibling is not idle to the core,
# and what it costs depends on how it waits. Measured on Zen3, the product beside a sibling: asleep
# in the OS 1830 ns, waiting on `jl_cpu_pause` 2200 ns (1.20x), spinning in Julia's scheduler — as a
# thread does for a while after its task ends — 2320 ns (1.27x). Left to the scheduler, which threads
# still spin depends on which ran last, so one reading of a pair is inflated and not the other: the
# count came out unknown, siblings reading 1.45-1.50 and distinct cores up to 1.27. Held by one job
# each from start to end, waiting on `jl_cpu_pause` when it has no part in a reading, a thread's
# sibling does the same in both of its readings unless it is loaded, and distinct cores read 1.00
# (see `_MT_SMT_LO`). Waiting in the OS instead (a short `Libc.systemsleep` per poll) was also
# measured and is worse on both counts: each poll wakes the sibling, distinct cores read 0.91-1.09,
# and -t 24 on Zen3 took 6.8-9.3 ms of the setup budget against 1.8-1.9 ms here.
#
# One reading: the worker `role` says what each does for this generation of `go` (-1 ends the
# count) — 0 nothing, 1 load: run the product until `done`, counted in `up` once warm, 2 probe: wait
# for every load to be up, time the product — a median of settled medians, for the reason
# `_mt_flop_rate` gives — into `out`, then set `done`. Each worker counts itself in `fin` when its
# part is over. Worker 1 is the calling thread, which runs its part inline.
struct SmtState
    go::Threads.Atomic{Int}
    role::Vector{Int}
    up::Threads.Atomic{Int}
    done::Threads.Atomic{Bool}
    fin::Threads.Atomic{Int}
    out::Base.RefValue{Float64}
    b::Int
    deadline::UInt64
end
SmtState(n::Int, b::Int, deadline::UInt64) = SmtState(
    Threads.Atomic{Int}(0), zeros(Int, n), Threads.Atomic{Int}(0), Threads.Atomic{Bool}(false),
    Threads.Atomic{Int}(0), Ref(NaN), b, deadline
)

# A wait that costs the SMT sibling the same in every reading, and lets a collection through.
_mt_pause() = (ccall(:jl_cpu_pause, Cvoid, ()); GC.safepoint())

function _mt_smt_part(s::SmtState, w::Int, p::L1Product)
    r = s.role[w]
    if isone(r)
        p()
        Threads.atomic_add!(s.up, 1)
        while !s.done[] && time_ns() < s.deadline
            p()
            GC.safepoint()
        end
    elseif r == 2
        try
            nload = count(isone, s.role)
            while s.up[] < nload
                time_ns() < s.deadline || return nothing
                _mt_pause()
            end
            s.out[] = _mt_settled(() -> _mt_settled(() -> _mt_time(p, s.b), s.deadline), s.deadline)
        finally
            s.done[] = true
        end
    end
    return nothing
end

# The task body of workers 2 and up, a callable for the reason `PoolWorkerJob` gives.
struct SmtJob
    s::SmtState
    w::Int
end
function (j::SmtJob)()
    s = j.s
    p = L1Product()
    seen = 0
    while true
        g = s.go[]
        g < 0 && return nothing
        if g != seen
            seen = g
            _mt_smt_part(s, j.w, p)
            Threads.atomic_add!(s.fin, 1)
        end
        _mt_pause()
    end
    return
end

# ns per `s.b` products on worker `w` while every worker of `load` runs the product too; NaN when the
# reading did not finish by the deadline. `p` is the calling thread's product.
function _mt_smt_reading(s::SmtState, p::L1Product, w::Int, load::Vector{Int})
    fill!(s.role, 0)
    s.role[load] .= 1
    s.role[w] = 2
    s.up[] = 0
    s.done[] = false
    s.fin[] = 0
    s.out[] = NaN
    Threads.atomic_add!(s.go, 1)
    _mt_smt_part(s, 1, p)
    Threads.atomic_add!(s.fin, 1)
    while s.fin[] < length(s.role)
        time_ns() < s.deadline || return NaN
        _mt_pause()
    end
    return s.out[]
end

# The number of distinct cores among the CPUs `cpu[w]` that worker `w` is bound to, or 0 when the
# readings do not say. Workers are taken in order and one is kept when its slowdown —
# `slowdown(w, keep)`, its time with the workers kept so far loaded over its time alone — reads as
# no shared core; a worker on a CPU already seen shares that core without a reading. The kept
# workers are then one per core, so their number is the count. Every reading is between a worker's
# own two times, so a core slower than another, or clocked lower, cancels.
function _mt_core_count(cpu::Vector{Int}, slowdown)
    keep = Int[]
    for (w, c) in pairs(cpu)
        c in view(cpu, 1:(w - 1)) && continue
        if !isempty(keep)
            s = slowdown(w, keep)
            (s < _MT_SMT_LO || s > _MT_SMT_HI) || return 0      # unclear, or NaN
            s > _MT_SMT_HI && continue
        end
        push!(keep, w)
    end
    return length(keep)
end

# Fill `_MT_PINNED_CORES`. Called once, under `_MT_SETUP_LOCK`, before the pools exist, by the thread
# that will create them.
#
# k distinct CPUs on a machine of `cores` cores with `tpc` threads each lie on at least cld(k, tpc)
# and at most min(k, cores) cores. Where the two agree — every CPU of the machine bound, for one —
# that is the count and nothing is measured; the cache groups (`_mt_group_order!`) then keep the
# whole budget, which they need at -t 24 on Zen3 (7.6-8.4 ms of the 10). Elsewhere a count outside
# them is readings that do not agree with the machine, and is reported unknown.
function _mt_pinned_cores!(deadline::UInt64)
    tids = filter(!=(Threads.threadid()), Threads.threadpooltids(:default))
    cpu = _mt_bound_cpus(tids)
    cores = max(1, Int(num_cores()))
    tpc = max(1, Sys.CPU_THREADS ÷ cores)
    k = length(unique(cpu))
    lo, hi = cld(k, tpc), min(k, cores)
    c = 0
    if !isempty(cpu) && lo == hi
        c = hi
    elseif !isempty(cpu)
        p = L1Product()
        s = SmtState(length(cpu), _mt_batch(p, _mt_clock_step(), deadline), deadline)
        ts = [_mt_on_thread(SmtJob(s, w + 1), tid) for (w, tid) in pairs(tids)]
        try
            slowdown = (w, keep) -> _mt_smt_reading(s, p, w, keep) / _mt_smt_reading(s, p, w, Int[])
            c = _mt_core_count(cpu, slowdown)
        finally
            s.go[] = -1
            foreach(wait, ts)
        end
        (time_ns() < deadline && lo <= c <= hi) || (c = 0)
    end
    _MT_PINNED_CORES[] = c
    return nothing
end

# The core cap: physical cores, and of those only the ones outside a slower Efficiency tier where the
# part has one (`_FAST_CORES`, see cpuinfo.jl; 0 elsewhere).
_mt_core_cap() = _FAST_CORES > 0 ? min(_mt_physical_cores(), _FAST_CORES) : _mt_physical_cores()

# `PUREBLAS_MT_ALL_THREADS=1` lifts the core cap so every Julia thread can be a worker. The test suite
# sets it: req#11's bit-identity items must run more workers than a small CI runner has cores.
function set_num_threads(n::Integer)
    capped = get(ENV, "PUREBLAS_MT_ALL_THREADS", "") != "1"
    nt = clamp(Int(n), 1, min(Threads.nthreads(), _MT_NW_MASK))
    if nt > 1
        @lock _MT_SETUP_LOCK begin
            isempty(_GEMM_POOL_F64) &&
                (_MT_KEEPAWAKE_HOST[] = _mt_keepawake_read(_mt_keepawake_file(), _mt_host_fingerprint()))
            deadline = time_ns() + UInt64(_MT_MEASURE_NS)
            capped && _MT_PINNED_CORES[] < 0 && _mt_pinned_cores!(deadline)
            capped && (nt = min(nt, _mt_core_cap()))
            if nt > 1
                isempty(_GEMM_POOL_F64) && _mt_group_order!(deadline)
                isempty(_GEMM_POOL_F64) && push!(_GEMM_POOL_F64, _gemm_pool_new(Float64))
                isempty(_GEMM_POOL_F32) && push!(_GEMM_POOL_F32, _gemm_pool_new(Float32))
                isempty(_GEMM_POOL_C64) && push!(_GEMM_POOL_C64, _gemm_pool_new(ComplexF64))
                isempty(_GEMM_POOL_C32) && push!(_GEMM_POOL_C32, _gemm_pool_new(ComplexF32))
                _MT_HOST.measured || _mt_measure_host!(deadline)
                _MT_FLOOR[] = _mt_floor()
            end
        end
    end
    # The atomic store below is what publishes the pool: a reader that sees `nt > 1` here sees the
    # `push!` that happened before it.
    _MT_NTHREADS[] = nt
    return nt
end

"""
    get_num_threads() -> Int

Threads PureBLAS's threaded kernels may use; `1` means threading is off. See [`set_num_threads`](@ref).
"""
get_num_threads() = _MT_NTHREADS[]

"""
    _gemm_threaded!(C, A, B, alpha, beta, tA, tB, cA, cB, nw, kind) -> T

Run one job across `nw` workers by splitting the columns of `C`. Falls back to the serial path, with the
same result, whenever the pool is already in use — see the claim below.

Returns `zero(T)` for the in-place kinds, whose result is in `C`, and the folded scalar for the
reduction kinds (`dot`, `asum`, `sumsq`), which have nowhere else to put it. The return type is `T` on
every path, never a union: a union here propagates into every caller's inference.
"""
# EVERY OTHER ELEMENT TYPE LANDS HERE, and this method exists for inference, not for callers. Each of
# the six call sites decides `nw` from a VALUE (`_gemm_workers` returns 1 when the type guard fails),
# so inference cannot prove the call unreachable for a `ForwardDiff.Dual` even though the guard makes
# it so at run time. With no applicable method the call becomes a MethodError node and the whole
# enclosing frame is reported as a runtime dispatch — `test/dual_tests.jl`'s `@test_typestable`
# dogfood fails on exactly that. Throwing keeps the diagnosis a caller wants: a type guard widened to
# admit a type the pool has no registry for fails immediately, with a message, and BEFORE the claim.
@noinline function _gemm_threaded!(::PtrMatrix{T}, args...) where {T}
    throw(
        ArgumentError(
            "threaded Level-3 supports Float32, Float64, ComplexF32 and ComplexF64 " *
                "only, got $T. `_gemm_poolvec` has no pool registry entry for any other type; see the " *
                "bounded method below."
        )
    )
end

# THE BOUND IS A REQUIREMENT OF THE BODY, NOT A CONVENIENCE: it names exactly the types
# `_gemm_poolvec` has a registry entry for. Declaring `where {T}` and relying on callers to check
# would put the first unsupported call inside the pool claim before it failed; stating the bound here
# makes widening a caller's type guard a dispatch error at the call site instead.
#
# WHAT A COMPLEX JOB DOES DIFFERENTLY, and there are only two things. `_gpack_prefit!` sizes the
# shared A-pack that the real blocked kernel's workers cooperate over; no complex route packs A that
# way, so the prefit is guarded on `T <: BlasReal` below rather than widened. And the route
# discipline: every size-keyed predicate the complex branch of `_gemm_core_body!` reads comes from
# `nrt`, the undivided width — the branch-entry tiny cut, both 3M bounds, the unpacked cut, the
# unpacked tile width, the blocked tile width, and the 3M planes' own `_use_unpacked` — so a column
# band takes its parent's route and arithmetic. Measured on AVX-512 under the existing `_NR` chunk
# grouping: every complex route is bit-identical at nw = 1..6
# (`bench/probes/cl3_split_groups.jl`).
#
# The operands are NORMALIZED to `PtrMatrix` by the caller, and the signature says so on purpose. It
# gives the whole threaded path exactly ONE specialization per element type instead of one per
# container combination — the same reason the unpacked route normalizes (see `_pm`/`_root` above, and
# the specialization census that motivated it). It is not only compile time: leaving this generic made
# the inference graph reachable from a dual `trmm!` large enough that two calls in it fell back to
# runtime dispatch, and `test/dual_tests.jl`'s `@test_typestable` dogfood caught it.
@noinline function _gemm_threaded!(
        C::PtrMatrix{T}, A::PtrMatrix{T}, B::PtrMatrix{T},
        alpha::T, beta::T, tA::Bool, tB::Bool, cA::Bool, cB::Bool, nw::Int,
        kind::_MTKind = _MT_KIND_GEMM, up::Bool = false, sym2::Bool = false, unit::Bool = false,
        lup::LuPanel{T} = _lupanel_none(T)
    ) where {T <: Union{BlasReal, BlasComplex}}
    p = _gemm_pool(T)
    # THE DRIVER MAY BE ON A PARTICIPATING WORKER'S THREAD — any task but the pool's creator can be, a
    # `Threads.@spawn`ed caller for one. That worker is sticky to this thread, so it would run only when
    # the driver yields in its join, after the driver's own chunk: the two serialize and the threaded
    # part of the call doubles (measured on Zen4, 3 threads one per core, n=1024, against the same
    # task on the creator's thread: gemm 1.97x, potrf 1.73x, getrf 1.35x on the panel worker's thread
    # and 1.71x on an update worker's). So that worker sits the job out — it bumps `done` without
    # running — and its chunk goes to the first worker beyond the job's count when the pool has one
    # (`-t auto` under the core cap leaves several), else the job is cut one chunk narrower. Both chunk
    # counts are ones `set_num_threads` produces, so req#11 needs no new argument: the count decides
    # who computes a chunk, never what. `nwk` workers are woken (the skipping one counted) and `nc`
    # chunks run — the running workers plus the driver, which takes chunk `nc`. A pool with one worker
    # whose thread this is has nowhere to move the chunk; that job keeps the serialized shape.
    skip = _mt_self_worker(p, nw)
    nwk = skip > 0 ? min(nw, length(p.evs)) : nw - 1
    skip > 0 && nwk < 2 && (skip = 0; nwk = nw - 1)
    nc = skip > 0 ? nwk : nw
    # ONE claim FOR THE WHOLE PROCESS, and a serial fallback if it fails. This is what keeps threading
    # composable: a host that runs `Threads.@threads` over many `mul!` calls has one caller win and every
    # other caller run serially on its own thread, which is the right answer anyway — the machine is
    # already busy. The claim is shared by the four per-type pools, not held per pool, because two
    # things that cross element types rely on "one threaded job at a time": the per-thread arena and the
    # argmax index buffer `_REDI`. (The partials and pack buffers are per element type.) While a
    # task holds the claim, every threaded call of every element type and job kind loses it, takes the
    # serial path below and publishes nothing; at most one task in the process is therefore suspended
    # between claim and release (at the join or a `_pool_barrier`).
    # ponytail: a single global claim, not a work-stealing scheduler. Per-caller pools would break the
    # premises of arena.jl (part (c)) and of `_REDI`; upgrade to them only if a
    # measurement shows nested callers starving, and make the arena per-task in the same change.
    won = !Threads.atomic_cas!(_MT_CLAIM, false, true)
    # `_gemm_core!` returns different things on different routes, so its value is discarded and every path
    # here returns a `T` instead — `zero(T)` where the result is in `C`, the fold for a reduction. What
    # matters is that the type is the SAME on both paths: a union return propagates into every caller's
    # inference (it failed trmm!'s type-stability dogfood exactly that way).
    if !won
        # WITNESS THAT THE CLAIM WAS ACTUALLY LOST. A concurrency test that only asserts "both answers
        # agree" passes when the scheduler happens to serialise its tasks, every caller wins, and this
        # branch never runs — so the branch where a wrong-kind fallback hides (see below) is certified
        # by a test that could not have executed it. One relaxed increment, on a path that is about to
        # do a whole serial computation.
        Threads.atomic_add!(_MT_LOST, 1)
        # THE FALLBACK MUST MATCH THE JOB KIND. This ran `_gemm_core!` unconditionally, which is right
        # for a gemm and CATASTROPHIC for a syrk: it computes a full rectangular A·Bᵀ over the whole
        # matrix instead of a triangular rank-k update — wrong triangle, wrong values, and β already
        # consumed by the caller's `_syrk_scaleC!`. Measured when syrk was first routed here: 87 of 96
        # concurrent callers wrong, while gemm under the identical harness was 0 of 96, because only
        # the losers took this branch.
        #
        # The lesson, recorded because it generalises to the next job kind: adding a kind means
        # following EVERY path out of this driver, not only the happy one. The claim is lost often —
        # with 24 concurrent callers it is the common case, not the rare one.
        if kind == _MT_KIND_SYRK
            _syrk_serial_fallback!(C, A, B, alpha, beta, tA, up, sym2)
        elseif kind == _MT_KIND_ELEM
            # A loser does the WHOLE block through the same `_elem_comb!` the winner's workers call,
            # so it is the one arm in this dispatch where the two paths are the identical broadcast
            # rather than two implementations that have to be shown to agree. `L` stands in as `A`
            # when absent, exactly as the chunk body does.
            _elem_comb!(
                C, A, B,
                unit ? PtrMatrix{T}(lup.ptr, C.m, C.n, lup.ld) : A,
                alpha, beta, up ? -one(T) : one(T), sym2 ? -one(T) : one(T), unit
            )
        elseif kind == _MT_KIND_LUAHEAD
            # Both halves, serially, in this order. They write disjoint memory so the order cannot
            # change the bits; doing the panel first matches the worker numbering, which is what a
            # reader comparing the two paths will expect. The panel's `info` comes back in the return
            # value: the pool's `lainfo` belongs to whichever job holds the claim.
            pinfo = _getf2!(
                PtrMatrix{T}(lup.ptr, lup.m, lup.nb, lup.ld), lup.m, lup.nb, lup.roff,
                PtrVector{Int}(lup.ipiv, lup.ioff + lup.nb), lup.ioff
            )
            # Route from the whole trailing width, as the chunks do (`lanroute`): this job is one half of
            # a split update, and its own width is not the width that chose the route.
            _gemm_core!(C, A, B, alpha, beta, tA, tB, cA, cB, (-1, lup.nroute, -1))
            return T(pinfo)
        elseif kind == _MT_KIND_LASWP
            # A loser swaps the whole column range itself; pure data movement, so the band split it
            # did not get changes nothing but who does the work.
            _laswp!(C, PtrVector{Int}(lup.ipiv, lup.ioff + lup.nb), lup.ioff + 1, lup.ioff + lup.nb, 1, C.n)
        elseif kind == _MT_KIND_COPY2D
            # `unit` marks the triangle form; a loser moves the same elements its bands would have.
            unit ? _tricopy!(C.ptr, C.ld, A.ptr, A.ld, C.n, up, 0, C.n) :
                _copy2d!(C.ptr, C.ld, A.ptr, A.ld, C.m, C.n)
        elseif kind == _MT_KIND_LUSTEP
            # A loser runs the whole step itself, band by band in the serial order, and hands the
            # next panel's `info` back in the return value: the pool's `lainfo` is the winner's.
            return T(_lustep_serial!(_lustep(C, A.n, lup)))
        elseif kind == _MT_KIND_TRSM
            # `nroute` stays -1 for the same reason as gemm's: a loser solves the whole of B, so its
            # own column count IS the routing width. `C` and `B` are the same matrix here.
            _trsm!(true, up, tA, cA, unit, alpha, A, C)
        elseif kind == _MT_KIND_TRSMR
            _trsm!(false, up, tA, cA, unit, alpha, A, C)
        elseif kind == _MT_KIND_DOT
            # A loser reduces the WHOLE vector LOCALLY and returns it, touching no shared state. The
            # blocked form uses the same grid and the same index-order fold the winner's workers and
            # driver would have, so the two agree bit-for-bit.
            #
            # IT MUST NOT USE THE PARTIALS BUFFER. That buffer is the pool's, shared, and sized only
            # under the claim — a loser writing it would race the winner's workers, and with 24
            # concurrent callers losing is the common case, not the rare one.
            return _dot_blocked_serial(A.m, A.ptr, B.ptr, T)
        elseif kind == _MT_KIND_ASUM
            return _asum_blocked_serial(A.m, A.ptr, T)   # same reasoning as the dot branch above
        elseif kind == _MT_KIND_SUMSQ
            return _sumsq_blocked_serial(A.m, A.ptr, T)
        elseif kind == _MT_KIND_IAMAX
            # A loser scans the WHOLE vector locally, over the same grid, seeded the same way, folded
            # in the same block order — so it returns the same index the winner would have. It must
            # not touch `_REDI` for the reason stated in the dot branch. The index leaves as `T`
            # because that is this function's return type; `_iamax_mt_nmax` bounds the conversion.
            return T(_iamax_blocked_serial(A.m, A.ptr))
        elseif kind == _MT_KIND_GER
            # A loser does the whole rank-1 update itself. Its own column count IS the route width,
            # so it reaches the same arm the winner's chunks reach — they route from `p.n`, which is
            # this `C.n`.
            _ger_simd!(C.m, C.n, alpha, A.ptr, B.ptr, C, C.n)
        elseif kind == _MT_KIND_GEMVN
            # A loser does the whole gemv-N itself, so its own row count IS the route width and it
            # reaches the arm the winner's chunks reach — they route from `p.m`, which is this `C.m`.
            # `C` is the matrix for this kind, hence its appearance in the operand position, and `up`
            # is `B0`, read here from the argument rather than the pool because nothing was published.
            up ?
                _gemv_n_simd!(C.m, C.n, alpha, C, A.ptr, B.ptr, beta, Val(true), C.m, UInt(C.ptr)) :
                _gemv_n_simd!(C.m, C.n, alpha, C, A.ptr, B.ptr, beta, Val(false), C.m, UInt(C.ptr))
        elseif kind == _MT_KIND_GEMVT
            # As above, transposed: the loser's own column count IS the route width, and `blk` comes
            # from it for the same reason the chunks take theirs from `p.n`.
            # `blk` from the CALLER, not from `_gemvt_perscan`. This is the second defect the
            # fallback audit finds, and it is the opposite of the missing branch above: the branch
            # exists and its recompute is wrong. A caller that FORCES the blocked arm would fold one
            # way when it wins the claim and the other way when it loses — bits depending on which
            # caller won a race, invisible to every single-threaded test, because the recompute is
            # only correct while the route is a pure function of the dimensions.
            blk = unit
            up ?
                _gemv_t_simd!(C.m, C.n, alpha, C, A.ptr, beta, B.ptr, Val(true), blk, C.n) :
                _gemv_t_simd!(C.m, C.n, alpha, C, A.ptr, beta, B.ptr, Val(false), blk, C.n)
        elseif kind == _MT_KIND_TRMVT
            # A loser runs every column itself, reading the caller's copy of x, through the same body
            # the winner's chunks run; each column's arithmetic is fixed by its block, not its range.
            _trmv_tcols!(up, unit, C.n, C, PtrVector{T}(B.ptr, C.n), PtrVector{T}(A.ptr, C.n), 0, C.n)
        elseif kind == _MT_KIND_TRMVN
            # A loser runs every row itself, reading the caller's copy of x, through the same body the
            # winner's chunks run; each row's arithmetic is fixed by the panel grid, not its range.
            _trmv_fused8!(up, unit, C.n, C, PtrVector{T}(B.ptr, C.n), PtrVector{T}(A.ptr, C.n), 0, C.n)
        elseif kind == _MT_KIND_SYMV
            # A loser runs the blocked form over the WHOLE grid with its OWN arena notepad, which is
            # the one case where the fallback must not reuse the pool buffer and also must not skip
            # the blocking: `_symv_blocked!` folds in the same block order the driver above does, so
            # the two return the same bits. It opens its own `@scope`, so the scratch is a nested
            # arena interval on this thread that exits before returning — `_gemm_threaded!` itself
            # still holds none.
            _symv_blocked!(up, C.m, alpha, C, A.ptr, B.ptr, _symv_nblk(C.m, T))
        elseif kind == _MT_KIND_GBMVN
            # A loser does the whole output. Its band IS `[0, m)`, which is what the unsplit kernel
            # already runs, so there is nothing to route.
            #
            # ⚠ IT DOES, HOWEVER, TAKE A DIFFERENT ARM FROM THE WINNER'S WORKERS once the band exceeds
            # `_GBMV_CONV_MAX`: `[0, m)` is not a row band, so this runs the per-column axpy where they
            # run convolution. That is permissible because the two arms are BITWISE IDENTICAL — both
            # accumulate each `y[i]` over columns in ascending `j` — which is measured over 1260 shapes
            # and gated by a test rather than argued. It is a speed difference for the loser only, and
            # req#11 asks for identical bits, not an identical instruction stream.
            #
            # THE BANDED STORE IS REBUILT AT ITS OWN HEIGHT, exactly as `_gbmvn_run_chunk` does. `C.m`
            # is the OUTPUT ROW COUNT, so handing `C` over unchanged describes a store `m` tall where
            # it is `kl+ku+1` tall, and `_seg_check` bounds the wide arm's stores against `C.m`. With
            # `kl+ku+1 > m` that raises a BoundsError on an access that is in range (m=300, n=64,
            # kl=0, ku=399), and with `kl+ku+1 < m` it silently stops checking.
            _gbmv_n_simd!(
                C.m, C.n, A.n, A.ld, alpha,
                PtrMatrix{T}(C.ptr, A.n + A.ld + 1, C.n, C.ld), A.ptr, B.ptr, 0, C.m
            )
        elseif kind == _MT_KIND_SCAL
            # A loser scales the whole vector. Elementwise, so no route token and no grouping to preserve.
            _scal_simd!(C.m, alpha, C.ptr)
        elseif kind == _MT_KIND_AXPY
            # A loser does the whole vector, so its own length IS the route width — `nroute` stays -1,
            # the same reasoning as gemm's and trsm's fallbacks. This reaches the identical kernel arm
            # the winner's chunks reach, because they route from `p.m` which equals this `m`.
            _axpy_simd!(C.m, alpha, A.ptr, C.ptr)
        elseif kind == _MT_KIND_TRMMR
            # A loser multiplies the whole of B. `_trmm_right!` routes on `size(A, 1)`, which the row
            # split leaves alone, so this reaches the kernel the winner's bands do — with `wi = 0`, the
            # serial buffer, because a loser is not one of the published job's workers. α is applied
            # after the product, as `trmm!` applies it.
            _trmm_right!(up, tA, cA, unit, A, C)
            isone(alpha) || _scal_all!(C, alpha)
        elseif kind == _MT_KIND_TRMM
            # SIDE L, AND THIS BRANCH IS NOT OPTIONAL. Without it the kind falls through to the
            # `_gemm_core!` at the bottom, which is a FULL matrix product: it reads A's unreferenced
            # triangle as data and cannot honour an implicit unit diagonal. A caller that merely lost
            # the claim would then get a WRONG ANSWER rather than a slow one, and only concurrency
            # reaches it — with one caller the claim always succeeds.
            #
            # `_trmm_left_band!` routes on `size(A, 1)`, which a COLUMN split leaves alone, so the
            # default `nroute = -1` — this loser's own `n`, the whole of B — reaches the arm the
            # winner's bands reach, with `wi = 0`: a loser is not one of the job's workers.
            _trmm_left_band!(up, tA, unit, alpha, A, C, -1, 0)
        elseif T <: BlasReal && kind == _MT_KIND_ROWSPLIT
            # The whole split, serially: the same blocks the bands run.
            _rows_split_serial!(C, A, B, alpha, beta, false, lup.m, A.n, lup.nb, 2)
        elseif kind == _MT_KIND_COPY
            # Pure data movement over the whole vector, as the chunks do over their slices.
            _copy_simd!(C.m, A.ptr, C.ptr)
        elseif kind == _MT_KIND_SWAP
            _swap_simd!(C.m, A.ptr, C.ptr)
        elseif kind == _MT_KIND_SYMM
            # Side L, real: expand A into this task's own twin and multiply the whole of B, with the
            # undivided extents and the Strassen mode `_symm_run_chunk` passes, so a loser runs the
            # arithmetic each band runs.
            Ad = view(_symm_scr_mt(T, C.m), 1:C.m, 1:C.m)
            _symm_materialize!(Ad, up, false, A, C.m)
            _gemm_core!(C, Ad, B, alpha, beta, false, false, false, false, (C.m, C.n, C.m), _STR_FLOOR, 1)
        elseif kind == _MT_KIND_GEMM
            # A loser computes the whole of C. Its own `n` is the routing width unless the caller is one
            # half of a split update (getrf's look-ahead), which passes the whole width as `nroute`.
            _gemm_core!(C, A, B, alpha, beta, tA, tB, cA, cB, lup.nroute >= 0 ? (-1, lup.nroute, -1) : _RT_NONE)
        else
            # Every kind needs its own branch above: running another kind's serial path computes a
            # different operation. `test/gemm_tests.jl` checks that each kind is named in this block.
            throw(ArgumentError("_gemm_threaded!: the lost-claim fallback has no branch for this job kind"))
        end
        return zero(T)
    end
    # SIZE THE SHARED BUFFER HERE — AFTER THE CLAIM, NOT BEFORE IT. The pool grows by
    # `push!`/`resize!`, and doing that before winning the claim lets two large callers race on the same
    # vector: they collide exactly at a new high-water mark, which is when two large calls arrive
    # together, and a loser's `resize!` can move storage the winner's workers already hold pointers
    # into. Inside the claim only one caller is ever here, so the workers that follow do nothing but
    # read the outer vector.
    # SIGNALS ARE DEFERRED FOR THE WHOLE THREADED BODY. The join below is the `finally` of the chunk,
    # and its `yield()` is a safepoint where a Ctrl-C on the main thread lands as an InterruptException.
    # Unwinding from there would abandon the join, release the claim, return to the caller, and end its
    # `GC.@preserve` while workers are still writing C. `sigatomic_begin`/`end` is the ccall pair Base's
    # own `disable_sigint` uses: a SIGINT that arrives inside the region is held and delivered at
    # `sigatomic_end`, and the defer count follows this TASK across a yield (Julia saves it per task on
    # a switch) — both checked empirically on this box before this was written: 2·10⁶ yields survived a
    # self-sent SIGINT that was then thrown exactly at `sigatomic_end`, and a task holding the region
    # migrated across five threads without error. What it does NOT stop: a FORCED interrupt (repeated
    # Ctrl-C) or a `throwto` into this task — those still unwind, and the poison rule below is for them.
    #
    # PIN THIS TASK TO ITS THREAD FOR THE JOIN. The `yield()` in the join is the one task-switch point
    # that can sit inside a live arena scope (arena.jl, threading note, parts (a)-(c)), and a yielded
    # task normally resumes on a DIFFERENT thread — measured 78% of yields. With `_ARENA` per-thread
    # that would leave the caller's live borrows on the thread it left. `Task.sticky` makes Base's
    # `enq_work` requeue this task on its own thread instead (measured on the join's shape by
    # bench/probes/sticky_across_join.jl, 6 threads: 0 of 200000 yields migrated pinned, 151919
    # unpinned; and bench/probes/arena_pin_control.jl FORCED the unpinned failure — the driver's scope
    # exit ran on another thread and the next borrow on its old thread overlapped a live one, 131064
    # elements — while the pinned arm could not exit under the occupying task at all). Restored in the
    # `finally` so a `@spawn`ed caller goes back to migrating once the join is over; a caller that was
    # already sticky (the main task, an `@async`) stays sticky. This is what let the
    # `iszero(_arena().depth)` admission guard go, and with it the 16 routines it serialised.
    # `_symm!` has no join of its own — it calls this function — so the pin covers it too.
    #
    # WHAT THE PIN CHANGES ABOUT THE YIELD BELOW, stated because it bit a probe: a sticky task that
    # yields is pushed onto its OWN thread's queue, and the scheduler pops that queue BEFORE the
    # multiqueue, so this task is re-picked at once unless another sticky task is already queued on
    # this thread. A `@spawn`ed task — a worker, a host task — can therefore no longer take this
    # thread mid-join; it runs on any other thread whose sticky queue is empty, which the pool's
    # `nw <= nthreads` cap leaves available. The yield keeps its anti-deadlock role for sticky
    # tasks queued here (an `@async`, a `@threads :static` iteration). A host that spins WITHOUT
    # yielding on every other thread while waiting for this call would now starve the workers where
    # it did not before; that host is already hostile to the scheduler, and it is noted, not solved.
    # It is also why the per-thread ROLE owners (`_LU_PAD`, the symm twin, `_m3ws`) stay per-task:
    # a sticky interloper on this thread during the join still claims the same role.
    ct = current_task()
    was_sticky = ct.sticky
    ct.sticky = true
    Base.sigatomic_begin()
    joined = false
    red = zero(T)                # a reduction kind folds into this inside the claim; see the join below
    # TWO FLAGS, BECAUSE THE CLAIM HAS TWO RELEASE CONDITIONS. `joined` says the join finished, so no
    # worker holds `C.ptr` any more. `published` says a job generation was stored, which is the instant
    # a worker can start: before it, the pool holds nobody and the claim is safe to hand back; after
    # it, an unwound driver must leave the pool claimed (see the `finally`). Without the second flag
    # every throw between the claim and the join poisons the pool for the life of the process, and the
    # region below allocates, so that is not a hypothetical path.
    published = false
    try
        # SIZE THE SHARED BUFFER UNDER THE CLAIM, and before the job is published. The pool grows by
        # `push!`/`resize!`, and doing that outside the claim lets two large callers race on the same
        # vector: they collide exactly at a new high-water mark, and a loser's `resize!` can move
        # storage the winner's workers already hold pointers into.
        # `T <: BlasReal`: the shared A-pack is the real blocked kernel's, and no complex route packs A
        # cooperatively, so there is no complex slot to size. `_gpack_prefit!` is real-only and this
        # guard is what keeps the widened bound from reaching it.
        #
        # ⚠ A COMPLEX CHUNK THEREFORE GROWS ITS OWN PACK SCRATCH INSIDE THE PUBLISHED JOB.
        # `_gemm_scratch_cmplx` grows four buffers and `_gemm_3m_scratch` nine. `_m3ws` is
        # `OncePerTask`, so the driver cannot touch a worker task's copy at all; the complex
        # split-pack is the per-THREAD `cg` field, claimed inside this chunk body and so per-chunk in
        # practice (see the note above `_gemm_scratch_cmplx`). Either way there is no
        # prefit to write without first moving them to a worker-indexed process-wide pool, the shape
        # `_gpack_shared`/`_trmmr_prefit!` use. That is a real exposure and it is stated rather than
        # implied: the rule elsewhere in this driver is that a chunk body which grows a buffer
        # allocates inside a published job, and the driver spins instead of yielding, so it never
        # reaches a GC safepoint.
        #
        # It ships because the exposure is not new and was measured, not assumed. The REAL path already
        # carries a narrower form of it: `_gemm_blocked!` takes `Ap` from the prefit shared pool when
        # cooperating but still grows `Bp` from the per-task owner whenever `db` is false. Measured on
        # the complex path (`bench/probes/cl3_growth_stress.jl`, 6 threads): 16 iterations at sizes no
        # earlier call had reached, so a worker grows mid-job every time, 24 concurrent callers per
        # iteration of which 21-23 lose the claim, 768 results across both complex types — all
        # bit-identical to serial, no hang. Steady-state allocation is zero on the warm call
        # (`cl3_worker_growth.jl`); the first call at a new high-water mark allocates, which req#10
        # permits.
        #
        # Nondeterministic by nature, so that is evidence and not a proof. Converting the two owners to
        # worker-indexed slots and prefitting them here is the change that would make it one.
        T <: BlasReal && (kind == _MT_KIND_GEMM || kind == _MT_KIND_LUAHEAD) &&
            _gpack_prefit!(T, tA ? A.n : A.m, tA ? A.m : A.n)
        # One partial per BLOCK, sized here for the same reason: a worker that grew it would allocate
        # inside a published job, and a loser that grew it could move storage a winner is writing.
        _is_reduction(kind) && _red_prefit!(T, cld(A.m, _red_block(T)))
        _is_argmax(kind) && _redi_prefit!(cld(A.m, _red_block(T)))
        # symv's notepads: `nblk` padded slots of length `n`, in the SAME process-global the
        # reductions use (rung 2 — one buffer, one soundness argument: sized by the driver inside the
        # claim, each worker writes only its own block's slots). Slot 1 is never written — block 1
        # goes straight into `y` — and is left in the count so the index arithmetic is `b - 1` with no
        # special case. NOT zeroed here: the chunks zero their own rows, which is what keeps them
        # identical to `_symv_blocked!`.
        _is_symv(kind) && _red_prefit!(T, _symv_nblk(C.m, T) * _symv_npad(C.m, T))
        # Side-R trmm packs op(A) per worker, and the size is a function of `k` alone, so every band
        # needs exactly what the unsplit problem does. Sized HERE for the same reason as the line above
        # and with more at stake: a worker that grew its own slot would allocate inside the published
        # job, and the driver and idle workers are then in spin/wait loops with nowhere for a GC to
        # progress from. That failed as a swallowed worker exception or a silent hang, by interleaving.
        kind == _MT_KIND_TRMMR && _trmmr_prefit!(T, A.n, nw)
        # Side-L trmm above `_TRMM_PACK_MIN` packs per worker too; below it each band runs the
        # `_trmm_left!` recursion, whose bases borrow from the arena, and nothing is sized here.
        kind == _MT_KIND_TRMM && _trmml_prefit!(T, C.m, C.n, nw)
        T <: BlasReal && kind == _MT_KIND_ROWSPLIT && _rowsplit_prefit!(T, lup.m * A.n, nw)
        p.Cp = C.ptr; p.ldc = C.ld
        p.Ap = A.ptr; p.lda = A.ld
        p.Bp = B.ptr; p.ldb = B.ld
        p.m = C.m; p.n = C.n; p.k = tA ? A.m : A.n
        p.alpha = alpha; p.beta = beta
        p.tA = tA; p.tB = tB; p.cA = cA; p.cB = cB
        p.kind = kind; p.up = up; p.sym2 = sym2; p.unit = unit; p.skip = skip
        p.lap = lup.ptr; p.lald = lup.ld; p.lam = lup.m; p.lanb = lup.nb
        p.laipiv = lup.ipiv; p.laroff = lup.roff; p.laioff = lup.ioff; p.lanroute = lup.nroute
        p.lainfo = 0
        # A job that failed inside a barrier leaves arrivals counted. Clearing here rather than on the
        # way out keeps the next job from releasing its first barrier early on a stale count.
        @atomic p.bar = 0
        @atomic p.done = 0
        @atomic p.failed = false
        # ONE atomic store publishes the worker count together with the generation (see `GemmPool`)
        # and, being sequentially consistent, every plain field written above. Only the driver writes
        # `gen`, and only under the claim, so read-modify-write here needs no CAS.
        # Set BEFORE the store, not after: the conservative direction is to poison when unsure, and a
        # throw between the two lines would otherwise release a pool whose workers had been released.
        published = true
        skip > 0 && Threads.atomic_add!(_MT_SKIPPED, 1)
        # The word carries the number of workers in range, which is the woken count plus one.
        @atomic p.gen = _mt_gen_next((@atomic p.gen), nwk + 1)
        # Notify UNCONDITIONALLY. The earlier version had each worker announce a `sleeping` flag and woke
        # only those that had announced, to save a notify on the hot path. It deadlocked: with 4 workers
        # and n=96 it stalled at `gen=524 done=0 sleeping=[1,1,1,1]` — the worker asleep, the wake never
        # sent. An announce-then-sleep flag has a window no cheap ordering closes, and a lost wake here
        # hangs the caller forever. An unconditional notify cannot lose one: the event may be left set
        # spuriously, and the worker's predicate loop above treats a wake as "look again", not as "there
        # is work", so a stale set costs one extra check and nothing else.
        for i in 1:nwk
            notify(p.evs[i])
        end
        # The driver takes the last chunk itself. The join below is in a `finally` because it must
        # happen even when THIS chunk throws: the workers hold raw pointers into C, and the caller's
        # `GC.@preserve` ends the moment this function returns. Unwinding past a live worker would let
        # it write into memory the caller is free to release.
        #
        # A throw from THIS chunk must also set `failed`, or a worker waiting for the driver in
        # `_pool_barrier` never leaves it and the join below never completes.
        ran = false
        try
            _gemm_run_chunk(p, nc, nc)
            ran = true
        finally
            ran || (@atomic p.failed = true)
            _mt_driver_join!(p, nwk)
            joined = true
        end
        (@atomic p.failed) && _throw_gemm_worker()
        # The next panel's `info`, read inside the claim for the reason the folds below are: once
        # the claim is released the next job's publish clears the field.
        (kind == _MT_KIND_LUSTEP || kind == _MT_KIND_LUAHEAD) && (red = T(p.lainfo))
        # FOLD A REDUCTION HERE, INSIDE THE CLAIM. It cannot wait until after the `finally` below: that
        # releases the claim, and the next caller's driver resizes and rewrites the very slots this fold
        # reads. Here the job is joined (no worker is writing) and the claim is still held (no other
        # caller can be), which is the only window where both are true.
        #
        # The fold is the DRIVER's, over block INDEX, sequentially — never a worker's. That is what makes
        # the worker count decide who computes a partial and never how the partials combine, which is the
        # whole of req#11 for a reduction.
        # `A.m` is the element count `_red_prefit!` sized the buffer from, and the chunks block over
        # `p.m`. The two agree because every reduction entry passes ONE n×1 `PtrMatrix` as both `C` and
        # `A`, and `p.m = C.m`. The loop is bounds-CHECKED so that a future path where they diverge
        # raises here instead of reading past the partials — a caught error, not a wrong reduction.
        if _is_reduction(kind)
            blk = _red_block(T)                 # NOT `B` — that is this function's third argument
            nblk = cld(A.m, blk)
            prt = _red_partials(T)
            s = zero(T)
            for b in 1:nblk
                s += prt[b]
            end
            red = s
        end
        # THE ARGMAX FOLD, in the same window and for the same reasons: joined, so no worker is
        # writing `_REDI`, and still claimed, so no other caller can resize it.
        #
        # A strict `>` scan in BLOCK ORDER. That is what makes the worker count decide only who
        # computed a candidate: a later block must beat the running maximum outright to displace an
        # earlier one, so ties go to the lower index at any `nw`, matching the sequential kernel.
        # Re-loading `|x[idx]|` here is exact — it is the same element the chunk already compared —
        # and it is why no second float buffer is needed.
        if _is_argmax(kind)
            nblk = cld(A.m, _red_block(T))
            idx = _redi_partials()
            bi = 1
            best = abs(unsafe_load(A.ptr, 1))
            for b in 1:nblk
                j = idx[b]
                iszero(j) && continue
                a = abs(unsafe_load(A.ptr, j))
                a > best && (best = a; bi = j)
            end
            # The index leaves as a `T`; `_iamax_mt_nmax` is the admission cap that keeps this exact.
            red = T(bi)
        end
        # THE symv FOLD, in the same window and for the same two reasons. Block order, starting from
        # whatever block 1 already put in `y`, over only the rows each block can reach — the exact
        # sequence `_symv_blocked!` performs serially, which is what makes the two agree bit for bit
        # and what makes the worker count decide only WHO filled a notepad.
        if _is_symv(kind)
            n = C.m
            nblk = _symv_nblk(n, T)
            NB = min(_SYMV_NB, _vwidth(T))
            part = _red_partials(T)
            npad = _symv_npad(n, T)
            yp = B.ptr
            for b in 2:nblk
                j0, j1 = _symv_cols(b, nblk, n, NB)
                j1 > j0 || continue
                lo, hi = _symv_rows(up, n, j0, j1)
                zoff = (b - 1) * npad
                @inbounds for k in lo:hi
                    unsafe_store!(yp, unsafe_load(yp, k) + part[zoff + k], k)
                end
            end
        end
    finally
        # RELEASE THE POOL UNLESS A WORKER MIGHT STILL BE RUNNING. That is the question, and the two
        # flags answer it between them.
        #
        # `joined` is set on the line after the join loop, so it is false on one path: something
        # unwound OUT of that loop — which, with signals deferred, is a forced interrupt or a
        # `throwto`, never a plain Ctrl-C. There workers may still hold `C.ptr`, and releasing the claim
        # would let the NEXT call publish a job over a pool with live workers. So the claim stays
        # held for the life of the process ("poisoned"): every later threaded call of every element
        # type loses the `atomic_cas!` above and runs serially, which is correct and merely slower.
        #
        # `!published` covers the opposite case: nothing unwound out of a join because no job was ever
        # published, so no worker can have started and the claim is safe to hand back. The setup above
        # allocates, so a throw there is reachable, and without this term it would poison the pool
        # silently and permanently — killing threading for the process while every call still returns
        # a correct answer, which is the hardest kind of failure to notice.
        #
        # A chunk that THROWS is neither path: its join still runs to completion, `joined` is true, and
        # the pool is released before the error propagates.
        (joined || !published) && (_MT_CLAIM[] = false)
        ct.sticky = was_sticky
        Base.sigatomic_end()   # last: a deferred SIGINT is thrown from here, after the pool is released
    end
    return red
end

# ── THREADED BLAS-1 ENTRY ───────────────────────────────────────────────────────────────────────────
# A vector rides the pool as an n×1 `PtrMatrix`: `Cp` is y, `Ap` is x, `m` is the whole length. The job
# struct needs no new field, and `m` doubles as the route width because an element range is described by
# a length alone.
#
# `@noinline` and OUT OF LINE on purpose. `_axpy!` is `@inline` and that is a measured gate lever worth
# 28.7 ns at n=1e4 (see its own note); the serial path must pay one atomic read and one compare for this,
# never a second body to inline.
#
# TWO METHODS PER ENTRY. The pointer method does the work. The other takes every carrier `_simd1` and
# `_simd2` admit (`_RealArg`: a raw pointer, a `PtrVector`, a dense array), in any mix, and reduces
# each to its pointer. `GC.@preserve` roots a dense array for the call; a `Ptr` or a `PtrVector` owns
# nothing, and its caller holds the root.
@noinline function _axpy_threaded!(n::Int, a::T, x::Ptr{T}, y::Ptr{T}, nw::Int) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(y, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n),
        a, zero(T), false, false, false, false, nw, _MT_KIND_AXPY
    )
    return y
end
@noinline function _axpy_threaded!(n::Int, a::T, x::_RealArg{T}, y::_RealArg{T}, nw::Int) where {T <: BlasReal}
    GC.@preserve x y _axpy_threaded!(n, a, _ptr(x), _ptr(y), nw)
    return y
end

# THREADED REDUCTION. The driver returns the fold, computed inside the claim — see the note at the join
# for why it cannot be done by the caller after the driver returns. Both operands ride as n×1
# `PtrMatrix`; `A` is x and `B` is y, and `A.m` is the length the block grid is cut from.
@noinline function _dot_threaded(n::Int, x::Ptr{T}, y::Ptr{T}, nw::Int) where {T <: BlasReal}
    return _gemm_threaded!(
        PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(y, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_DOT
    )
end
@noinline function _dot_threaded(n::Int, x::_RealArg{T}, y::_RealArg{T}, nw::Int) where {T <: BlasReal}
    return GC.@preserve x y _dot_threaded(n, _ptr(x), _ptr(y), nw)
end

# `asum` takes ONE operand. It still rides as two `PtrMatrix` because the job struct has two pointers and
# the chunk body reads only `Ap`; passing x twice is cheaper than a second struct shape.
@noinline function _asum_threaded(n::Int, x::Ptr{T}, nw::Int) where {T <: BlasReal}
    return _gemm_threaded!(
        PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_ASUM
    )
end
@noinline function _asum_threaded(n::Int, x::_RealArg{T}, nw::Int) where {T <: BlasReal}
    return GC.@preserve x _asum_threaded(n, _ptr(x), nw)
end

@noinline function _sumsq_threaded(n::Int, x::Ptr{T}, nw::Int) where {T <: BlasReal}
    return _gemm_threaded!(
        PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_SUMSQ
    )
end
@noinline function _sumsq_threaded(n::Int, x::_RealArg{T}, nw::Int) where {T <: BlasReal}
    return GC.@preserve x _sumsq_threaded(n, _ptr(x), nw)
end

# iamax rides the same one-operand shape as asum. The pool's return type is `T`, so the winning index
# comes home as a float and is converted once here; `_iamax_blocked` declines the pool past
# `_iamax_mt_nmax(T)` so that conversion is always exact.
@noinline function _iamax_threaded(n::Int, x::Ptr{T}, nw::Int) where {T <: BlasReal}
    v = _gemm_threaded!(
        PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_IAMAX
    )
    return Int(v)
end
@noinline function _iamax_threaded(n::Int, x::_RealArg{T}, nw::Int) where {T <: BlasReal}
    return GC.@preserve x _iamax_threaded(n, _ptr(x), nw)
end

# ger: `C` is the m×n matrix the chunks write, `A` is x and `B` is y. The caller holds the
# `GC.@preserve`, so this takes bare pointers and never a container.
@noinline function _ger_threaded!(
        m::Int, n::Int, α::T, xp::Ptr{T}, yp::Ptr{T}, Ap::Ptr{T}, lda::Int, nw::Int
    ) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(Ap, m, n, lda), PtrMatrix{T}(xp, m, 1, m), PtrMatrix{T}(yp, n, 1, n),
        α, zero(T), false, false, false, false, nw, _MT_KIND_GER
    )
    return nothing
end

# gemv-N: `C` is the m×n matrix, `A` is x (length n) and `B` is y (length m).
#
# `B0` RIDES IN THE `up` FIELD rather than being re-derived from `β`. At the public entry B0 is always
# `iszero(β)`, so a chunk could infer it — but that is an invariant held by one caller rather than by
# the data, and `up` is already an unused Bool for this kind. Carrying it explicitly means a future
# caller that pairs `Val(true)` with a nonzero β gets the same answer threaded as serially instead of
# a silently different one.
@noinline function _gemvn_threaded!(
        m::Int, n::Int, α::T, Ap::Ptr{T}, lda::Int, xp::Ptr{T}, yp::Ptr{T}, β::T, b0::Bool, nw::Int
    ) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(Ap, m, n, lda), PtrMatrix{T}(xp, n, 1, n), PtrMatrix{T}(yp, m, 1, m),
        α, β, false, false, false, false, nw, _MT_KIND_GEMVN, b0
    )
    return nothing
end

# gemv-T: `C` is the m×n matrix, `A` is x (length m) and `B` is y (length n) — the transpose of
# gemv-N's operand lengths, same slots.
# `blk` — the COLUMN-BLOCKING choice — travels WITH the job rather than being recomputed by each
# consumer, and that is a req#11 requirement rather than tidiness. It changes arithmetic: the blocked
# arm folds NC columns of accumulators where the per-column arm runs an independent dot. Recomputing
# it works only while every consumer derives the same answer, which stops being true the moment a
# caller FORCES it — `_qp_gemv_t!` forces `true`, worth 1.34x at n=2048 and recorded in laqps.jl.
# Carried here, the chunks, the lost-claim fallback and the caller's own serial arm read one value.
#
# It rides in the pool's `unit` field, which no gemv-T job uses otherwise. `sym2` is passed
# explicitly because `unit` sits behind it in `_gemm_threaded!`'s positional list.
@noinline function _gemvt_threaded!(
        m::Int, n::Int, α::T, Ap::Ptr{T}, lda::Int, xp::Ptr{T}, yp::Ptr{T}, β::T, b0::Bool, nw::Int,
        blk::Bool
    ) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(Ap, m, n, lda), PtrMatrix{T}(xp, m, 1, m), PtrMatrix{T}(yp, n, 1, n),
        α, β, false, false, false, false, nw, _MT_KIND_GEMVT, b0, false, blk
    )
    return nothing
end

# trmv, T forms: the n×n triangle in `C`, the caller's copy of the original x in `A`, x in `B`.
# `x0p` must stay valid until this returns; the chunks read it and write only x.
@noinline function _trmvt_threaded!(
        n::Int, Ap::Ptr{T}, lda::Int, x0p::Ptr{T}, xp::Ptr{T}, up::Bool, unit::Bool, nw::Int
    ) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(Ap, n, n, lda), PtrMatrix{T}(x0p, n, 1, n), PtrMatrix{T}(xp, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_TRMVT, up, false, unit
    )
    return nothing
end

# trmv, N forms: slots as `_trmvt_threaded!`.
@noinline function _trmvn_threaded!(
        n::Int, Ap::Ptr{T}, lda::Int, x0p::Ptr{T}, xp::Ptr{T}, up::Bool, unit::Bool, nw::Int
    ) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(Ap, n, n, lda), PtrMatrix{T}(x0p, n, 1, n), PtrMatrix{T}(xp, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_TRMVN, up, false, unit
    )
    return nothing
end

# symv: `C` is the n×n matrix, `A` is x and `B` is y. β is NOT passed — `_symv!` has already applied
# it with `_scale_y!` before any of this, and the kernel is pure accumulate, which is what lets the
# notepads start at zero. `up` keeps its original meaning here: the stored triangle.
"""
    _gbmvn_workers(m, n, kl, ku, ::Type{T}) -> Int

Worker count for a row-band `gbmv-N`. The traffic is the banded store, `n * (kl+ku+1) * sizeof(T)`,
not `m*n` — a band holds a vanishing fraction of the dense shape and admitting on `m*n` would thread
calls that have almost no work in them.

Capped by whole output row blocks of `_vwidth(T)`, because `_gbmv_conv!` accumulates one W-row block
at a time and a band shorter than one block would be all masked tail.

ONLY THE CONVOLUTION ARM IS THREADED, and a row-band call takes it whatever the band — so admission
turns on `_GBMV_MT_BAND_MAX`, NOT on the serial cut `_GBMV_CONV_MAX`. The two answer different
questions: the serial cut is where the per-column axpy overtakes convolution on one core, while this
asks whether convolution is still worth taking when a split is available. Keying admission on the
serial cut declined the pool on AVX2 at the gate's band of 33, leaving the op single-threaded against
a vendor that threads its own. A row band does very different things to the two arms:

| band arm | threaded speedup over its own serial path |
|---|---|
| convolution (AVX-512, cut 48) | 2.82x / 2.82x / 2.96x / 3.01x / 3.72x at n = 1000…4096 |
| per-column axpy (AVX2, cut 20) | **0.31x / 0.33x / 0.33x / 0.34x / 0.35x** at the same sizes |

The axpy arm's column loop runs over all `n` in every worker and keeps the small slice of each column
that falls inside its row band, so each worker pays the whole sweep's column overhead for a fraction
of the writes; why that is worth 3x rather than the ~1.5x that accounting predicts is not established.

So a split call never takes that arm. The resolution is not to decline the pool but to take the arm
that splits: `_gbmv_n_simd!` routes any row-band call to convolution regardless of the band, which is
permissible ONLY because the two arms are bitwise identical — both walk columns in ascending `j`, so
every `y[i]` sees its terms in the same order. That is measured over 1260 shapes and gated by a test,
because req#11 now rests on it: the lost-claim path runs the unsplit entry and therefore the other
arm from the winner's workers.

The band bound is then about COST rather than correctness, and `_GBMV_MT_BAND_MAX` carries the
measured penalty curve it comes from.
"""
@inline function _gbmvn_workers(m::Int, n::Int, kl::Int, ku::Int, ::Type{T}) where {T}
    _MT_NTHREADS[] > 1 || return 1
    # THE THREADED CUT, NOT THE SERIAL ONE. This used to read `_GBMV_CONV_MAX`, the band at which the
    # per-column axpy overtakes the convolution arm ON ONE CORE — which is the wrong question here,
    # because only convolution can be split and a split call takes it whatever the band. Keying
    # admission on the serial cut therefore declined the pool on AVX2 at the gate's band of 33 and left
    # the op single-threaded against a vendor that threads its own. See `_GBMV_MT_BAND_MAX` for the
    # penalty curve this bound comes from.
    (kl + ku + 1) <= _GBMV_MT_BAND_MAX || return 1
    nw = _l1_workers(n * (kl + ku + 1) * sizeof(T), m, T)
    nw > 1 || return 1
    return max(1, min(nw, m ÷ _vwidth(T)))
end

# gbmv-N over this worker's OUTPUT ROW BAND. `_l1_chunk` hands out whole-vector-width extents, which
# is what `_gbmv_conv!` wants: its W-row blocks then line up with the unsplit sweep's. `m` and `n`
# stay whole because the masks and column extents are expressed against them.
@noinline function _gbmvn_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _l1_chunk(p.m, nw, i, T)
    len > 0 || return nothing
    # `kl` AND `ku` RIDE IN THE `A` SLOT'S DIMENSIONS — `p.k` is `A.n` and `p.lda` is `A.ld`, both
    # published for every kind. `_gbmvn_threaded!` encodes them there precisely so this kind needs no
    # pool field and no extra driver parameter; two such parameters cost 112 bytes on every `gemm!`
    # call and were reverted. `A.ptr` is still x, which is all the kernel reads from that slot.
    kl = p.k; ku = p.lda
    ABm = PtrMatrix{T}(p.Cp, kl + ku + 1, p.n, p.ldc)
    _gbmv_n_simd!(p.m, p.n, kl, ku, p.alpha, ABm, p.Ap, p.Bp, i0, i0 + len)
    return nothing
end

# gbmv-N: `C` carries the banded store's POINTER and leading dimension, `A` is x and `B` is y. β is
# NOT passed — the caller has pre-scaled `y` and this kernel accumulates, which is also what makes the
# row bands write-disjoint with nothing to fold.
#
# ⚠ TWO DELIBERATE SLOT CHOICES, BOTH SIGNED BECAUSE THEY READ WRONG OTHERWISE.
#
# `C`'s `m` is the OUTPUT ROW COUNT, not AB's `kl+ku+1`. The driver publishes `p.m = C.m` and `m` is
# what the chunks split; AB's own height is rebuilt from the half-widths.
#
# `kl` AND `ku` RIDE IN THE `A` SLOT'S DIMENSIONS — `A.n` and `A.ld` — because `p.k = A.n` and
# `p.lda = A.ld` are published for every kind, so this needs no pool field and no extra driver
# parameter. That is not tidiness: two trailing `bkl`/`bku` defaults on `_gemm_threaded!` were tried
# and put 112 BYTES on every `gemm!` call, breaking req#10 on the one op that must never allocate
# (`test/gemm_tests.jl` "threaded gemm: … and still 0 B"; bisected against the commit before them).
# Only `A.ptr` is read as x, so `A.m` is free and `A.n`/`A.ld` carry the band.
@noinline function _gbmvn_threaded!(
        m::Int, n::Int, kl::Int, ku::Int, α::T, ABp::Ptr{T}, ldb::Int,
        xp::Ptr{T}, yp::Ptr{T}, nw::Int
    ) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(ABp, m, n, ldb), PtrMatrix{T}(xp, n, kl, ku), PtrMatrix{T}(yp, m, 1, m),
        α, zero(T), false, false, false, false, nw, _MT_KIND_GBMVN
    )
    return nothing
end

@noinline function _symv_threaded!(
        up::Bool, n::Int, α::T, Ap::Ptr{T}, lda::Int, xp::Ptr{T}, yp::Ptr{T}, nblk::Int, nw::Int
    ) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(Ap, n, n, lda), PtrMatrix{T}(xp, n, 1, n), PtrMatrix{T}(yp, n, 1, n),
        α, zero(T), false, false, false, false, nw, _MT_KIND_SYMV, up
    )
    return nothing
end

# `x .*= a`. `C` is the operand the chunk writes, so x goes in the C slot.
@noinline function _scal_threaded!(n::Int, a::T, x::Ptr{T}, nw::Int) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n),
        a, zero(T), false, false, false, false, nw, _MT_KIND_SCAL
    )
    return x
end
@noinline function _scal_threaded!(n::Int, a::T, x::_RealArg{T}, nw::Int) where {T <: BlasReal}
    GC.@preserve x _scal_threaded!(n, a, _ptr(x), nw)
    return x
end

# `y .= x` and `x, y = y, x`. Both take two operands and write elementwise, so `A` is the source-ish one
# and `C` the destination-ish one; swap reads and writes both, which the chunk body handles by passing the
# two pointers straight to the kernel. `alpha` is unused by either and is set to one for the pool's sake.
@noinline function _copy_threaded!(n::Int, x::Ptr{T}, y::Ptr{T}, nw::Int) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(y, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_COPY
    )
    return y
end
@noinline function _copy_threaded!(n::Int, x::_RealArg{T}, y::_RealArg{T}, nw::Int) where {T <: BlasReal}
    GC.@preserve x y _copy_threaded!(n, _ptr(x), _ptr(y), nw)
    return y
end

@noinline function _swap_threaded!(n::Int, x::Ptr{T}, y::Ptr{T}, nw::Int) where {T <: BlasReal}
    _gemm_threaded!(
        PtrMatrix{T}(y, n, 1, n), PtrMatrix{T}(x, n, 1, n), PtrMatrix{T}(x, n, 1, n),
        one(T), zero(T), false, false, false, false, nw, _MT_KIND_SWAP
    )
    return nothing
end
@noinline function _swap_threaded!(n::Int, x::_RealArg{T}, y::_RealArg{T}, nw::Int) where {T <: BlasReal}
    GC.@preserve x y _swap_threaded!(n, _ptr(x), _ptr(y), nw)
    return nothing
end

# A gemm with one row or one column of C is a gemv: every element of C is one dot product over k, and
# the gemm route packs all of op(B) (or op(A)) to compute it. Measured on Zen4, one thread, through
# `activate()`: 1x553x988 ran 528 us against OpenBLAS's 57 us, which forwards these shapes to gemv.
# Real types only, where 'C' is 'T'; a complex conjugate without a transpose has no gemv form. Only
# unit-stride vectors of C's own element type, the case `_gemv!` takes its SIMD kernels for. The
# choice reads the shape and nothing else, so it is the same at every thread count, and `_gemv!` is
# reproducible across thread counts on its own.
# Returns whether it computed C.
@inline function _gemm_as_gemv!(C, A, B, α::T, β::T, tA::Bool, tB::Bool, m::Int, n::Int, k::Int) where {T}
    T <: BlasReal && k > 0 && (isone(m) || isone(n)) && eltype(A) === T && eltype(B) === T &&
        _strided1(A) && _strided1(B) || return false
    Cp = _pm(C); Ap = _pm(A); Bp = _pm(B)
    if isone(m)
        # Cᵀ = op(B)ᵀ·x with x the one row of op(A).
        incx = tA ? 1 : Ap.ld
        isone(incx) && (isone(n) || isone(Cp.ld)) || return false
        rA = _root(A); rB = _root(B); rC = _root(C)
        GC.@preserve rA rB rC _gemv!(!tB, false, size(Bp, 1), size(Bp, 2), α, Bp, Ap.ptr, 1, β, Cp.ptr, 1)
    else
        # C = op(A)·x with x the one column of op(B).
        incx = tB ? Bp.ld : 1
        isone(incx) || return false
        rA = _root(A); rB = _root(B); rC = _root(C)
        GC.@preserve rA rB rC _gemv!(tA, false, size(Ap, 1), size(Ap, 2), α, Ap, Bp.ptr, 1, β, Cp.ptr, 1)
    end
    return true
end

# C (m×n) = op(A)·B for a few rows m, B not transposed: C[i,j] is the dot product of row i of op(A)
# with column j of B, and both are contiguous once the rows of op(A) are. The kernel vectorizes
# along k, reads each column of B once for all R rows, and keeps R·NC accumulators, so B is traversed
# once however many rows C has. The unpacked gemm kernel vectorizes along m, so with m below a vector
# it fills only m lanes of each FMA. Each C[i,j] is one accumulator chain in an order set by k and the
# lane count alone, so the bits do not depend on R, on NC, or on which columns a call covers.
@generated function _rows_dot_block!(
        C::Ptr{T}, ldc::Int, X::Ptr{T}, ldx::Int, B::Ptr{T}, ldb::Int, j0::Int, k::Int,
        alpha::T, beta::T, ::Val{R}, ::Val{NC}, ::Val{B0}
    ) where {T, R, NC, B0}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    lanetuple = Expr(:tuple, (0:(W - 1))...)
    body = quote end
    for i in 1:R, j in 1:NC
        push!(body.args, :($(Symbol(:c, i, :_, j)) = zero($V)))
    end
    function step(masked)
        st = quote end
        for i in 1:R
            xi = Symbol(:x, i)
            push!(
                st.args, masked ? :($xi = vload($V, X + (p + $(i - 1) * ldx) * $sz, mk)) :
                    :($xi = vload($V, X + (p + $(i - 1) * ldx) * $sz))
            )
        end
        for j in 1:NC
            bj = Symbol(:b, j)
            addr = :(B + (p + (j0 + $(j - 1)) * ldb) * $sz)
            push!(st.args, masked ? :($bj = vload($V, $addr, mk)) : :($bj = vload($V, $addr)))
            for i in 1:R
                c = Symbol(:c, i, :_, j)
                push!(st.args, :($c = muladd($(Symbol(:x, i)), $bj, $c)))
            end
        end
        return st
    end
    push!(body.args, :(p = 0))
    push!(
        body.args, :(
            while p + $W <= k
                $(step(false))
                p += $W
            end
        )
    )
    push!(
        body.args, :(
            if p < k
                mk = Vec{$W, Int}($lanetuple) < (k - p)
                $(step(true))
            end
        )
    )
    for j in 1:NC, i in 1:R
        c = Symbol(:c, i, :_, j)
        q = :(C + ($(i - 1) + (j0 + $(j - 1)) * ldc) * $sz)
        push!(
            body.args, B0 ? :(unsafe_store!(Ptr{T}($q), alpha * sum($c))) :
                :(unsafe_store!(Ptr{T}($q), muladd(beta, unsafe_load(Ptr{T}($q)), alpha * sum($c))))
        )
    end
    push!(body.args, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), body)
end

# Columns per block: half the register file holds the R·NC accumulators.
@inline _rows_dot_nc(::Type{T}, R::Int) where {T} = max(1, (_NVREG ÷ 2) ÷ R)

# `R` rows of C (rows `i0+1 … i0+R`), all n columns.
@inline function _rows_dot_cols!(C, ldc, X, ldx, B, ldb, n, k, α, β, ::Val{R}, ::Val{B0}) where {R, B0}
    T = eltype(C)
    nc = _rows_dot_nc(T, R)
    j = 0
    while j + nc <= n
        _rows_dot_block!(C, ldc, X, ldx, B, ldb, j, k, α, β, Val(R), Val(_rows_dot_nc(T, R)), Val(B0))
        j += nc
    end
    while j < n
        _rows_dot_block!(C, ldc, X, ldx, B, ldb, j, k, α, β, Val(R), Val(1), Val(B0))
        j += 1
    end
    return nothing
end

# One call per row count, so `R` is a compile-time constant of the kernel. The caller guarantees
# 1 <= m <= MMAX; the last arm serves m == MMAX.
@generated function _rows_dot_dispatch!(
        C::Ptr{T}, ldc, X::Ptr{T}, ldx, B::Ptr{T}, ldb, m, n, k, α, β, ::Val{MMAX}, ::Val{B0}
    ) where {T, MMAX, B0}
    ex = :(return _rows_dot_cols!(C, ldc, X, ldx, B, ldb, n, k, α, β, Val($MMAX), Val(B0)))
    for r in (MMAX - 1):-1:1
        ex = :(
            if m == $r
                return _rows_dot_cols!(C, ldc, X, ldx, B, ldb, n, k, α, β, Val($r), Val(B0))
            else
                $ex
            end
        )
    end
    return ex
end

# Rows served: fewer than the datapath's lanes, where the unpacked kernel issues a full vector for m
# live rows (measured equal at m = lanes on Zen4, slower below). Depth: each C element pays one
# horizontal sum, so the dot form needs about m + 1 vector chunks of k to repay it.
@inline _rows_dot_max(::Type{T}) where {T} = _at_tail_vw(_HW, T) - 1
@inline _rows_dot_kmin(::Type{T}, m::Int) where {T} = (m + 1) * _vwidth(T)

@inline function _gemm_rows_dot!(C, A, B, α::T, β::T, tA::Bool, tB::Bool, m::Int, n::Int, k::Int) where {T}
    T <: BlasReal && !tB && n > 1 && 1 < m <= _rows_dot_max(T) && k >= _rows_dot_kmin(T, m) &&
        eltype(A) === T && eltype(B) === T && _strided1(A) && _strided1(B) && _strided1(C) || return false
    if iszero(α)
        _scale_C!(C, m, n, β); return true
    end
    _rows_dot_run!(C, A, B, α, β, tA, m, n, k)
    return true
end

# The dot-product kernel on `1 <= m <= _rows_dot_max(T)` rows, B not transposed, α ≠ 0.
@inline function _rows_dot_run!(C, A, B, α::T, β::T, tA::Bool, m::Int, n::Int, k::Int) where {T}
    Cp = _pm(C); Ap = _pm(A); Bp = _pm(B)
    rA = _root(A); rB = _root(B); rC = _root(C)
    # Rows of op(A) must be contiguous: copy them out of a non-transposed A into the packing scratch.
    Xs, _ = _gemm_scratch(T, tA ? 0 : m * k, 0)
    GC.@preserve rA rB rC Xs begin
        if tA
            Xp = Ap.ptr; ldx = Ap.ld
        else
            Xp = pointer(Xs); ldx = k
            for i in 1:m, l in 1:k
                unsafe_store!(Xp, unsafe_load(Ap.ptr, (i - 1) + (l - 1) * Ap.ld + 1), l + (i - 1) * k)
            end
        end
        if iszero(β)
            _rows_dot_dispatch!(Cp.ptr, Cp.ld, Xp, ldx, Bp.ptr, Bp.ld, m, n, k, α, β, Val(_rows_dot_max(T)), Val(true))
        else
            _rows_dot_dispatch!(Cp.ptr, Cp.ld, Xp, ldx, Bp.ptr, Bp.ld, m, n, k, α, β, Val(_rows_dot_max(T)), Val(false))
        end
    end
    return nothing
end

# C (m×n) = op(A)·Bᵀ for a few rows m, with B stored n×k: column l of B holds row l of op(B), so it
# is contiguous along n. The kernel vectorizes along n: R·NV accumulators hold R rows by NV vectors
# of columns, each step loads NV vectors of B[:, l] and broadcasts op(A)[i, l]. Each C element is
# then written by scalar stores at stride `ldc`, once per element against k multiply-adds. Element
# (i, l) of op(A) is at `X + i·xi + l·xl`. MASK serves a final partial vector of `nlive` columns.
# Each C[i,j] is one chain `c = muladd(a, b, c)` over l = 0…k-1 followed by `α·c` (and `β·C + α·c`),
# the same operations in the same order as the unpacked kernel, so the bits match that route.
@generated function _rows_bt_block!(
        C::Ptr{T}, ldc::Int, X::Ptr{T}, xi::Int, xl::Int, B::Ptr{T}, ldb::Int, j0::Int, k::Int,
        alpha::T, beta::T, nlive::Int, ::Val{R}, ::Val{NV}, ::Val{B0}, ::Val{MASK}
    ) where {T, R, NV, B0, MASK}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    body = quote end
    if MASK
        lanetuple = Expr(:tuple, (0:(W - 1))...)
        push!(body.args, :(mk = Vec{$W, Int}($lanetuple) < nlive))
    end
    for i in 1:R, v in 1:NV
        push!(body.args, :($(Symbol(:c, i, :_, v)) = zero($V)))
    end
    st = quote end
    for v in 1:NV
        addr = :(B + (j0 + $((v - 1) * W) + l * ldb) * $sz)
        push!(st.args, :($(Symbol(:b, v)) = $(MASK ? :(vload($V, $addr, mk)) : :(vload($V, $addr)))))
    end
    for i in 1:R
        ai = Symbol(:a, i)
        push!(st.args, :($ai = $V(unsafe_load(X + ($(i - 1) * xi + l * xl) * $sz))))
        for v in 1:NV
            c = Symbol(:c, i, :_, v)
            push!(st.args, :($c = muladd($ai, $(Symbol(:b, v)), $c)))
        end
    end
    push!(
        body.args, :(
            for l in 0:(k - 1)
                $st
            end
        )
    )
    for i in 1:R, v in 1:NV
        c = Symbol(:c, i, :_, v)
        push!(body.args, :($c = $V(alpha) * $c))
        for t in 1:W
            q = :(Ptr{T}(C + ($(i - 1) + (j0 + $((v - 1) * W + t - 1)) * ldc) * $sz))
            s = B0 ? :(unsafe_store!($q, $c[$t])) : :(unsafe_store!($q, muladd(beta, unsafe_load($q), $c[$t])))
            push!(body.args, MASK ? :($t <= nlive && $s) : s)
        end
    end
    push!(body.args, :(return nothing))
    return Expr(:block, Expr(:meta, :inline), body)
end

# `R` rows of C, all n columns: blocks of `_rows_dot_nc` vectors, then single vectors, then one
# masked vector.
@inline function _rows_bt_cols!(C, ldc, X, xi, xl, B, ldb, n, k, α, β, ::Val{R}, ::Val{B0}) where {R, B0}
    T = eltype(C); W = _vwidth(T)
    nc = _rows_dot_nc(T, R) * W
    j = 0
    while j + nc <= n
        _rows_bt_block!(C, ldc, X, xi, xl, B, ldb, j, k, α, β, W, Val(R), Val(_rows_dot_nc(T, R)), Val(B0), Val(false))
        j += nc
    end
    while j + W <= n
        _rows_bt_block!(C, ldc, X, xi, xl, B, ldb, j, k, α, β, W, Val(R), Val(1), Val(B0), Val(false))
        j += W
    end
    j < n && _rows_bt_block!(C, ldc, X, xi, xl, B, ldb, j, k, α, β, n - j, Val(R), Val(1), Val(B0), Val(true))
    return nothing
end

@generated function _rows_bt_dispatch!(
        C::Ptr{T}, ldc, X::Ptr{T}, xi, xl, B::Ptr{T}, ldb, m, n, k, α, β, ::Val{MMAX}, ::Val{B0}
    ) where {T, MMAX, B0}
    ex = :(return _rows_bt_cols!(C, ldc, X, xi, xl, B, ldb, n, k, α, β, Val($MMAX), Val(B0)))
    for r in (MMAX - 1):-1:1
        ex = :(
            if m == $r
                return _rows_bt_cols!(C, ldc, X, xi, xl, B, ldb, n, k, α, β, Val($r), Val(B0))
            else
                $ex
            end
        )
    end
    return ex
end

# C (m×n) = op(A)·op(B) for m within one datapath vector (`_at_tail_vw`), through the unpacked row-tail
# kernel with `_rows_tail_nr` columns per tile instead of `_NR`. That kernel holds one vector per
# column, so its column count is its number of independent FMA chains: `_ILP_TARGET` of them, as many
# as the register file holds beside the A vector and one broadcast. On Zen4 `_NR` is 8, which is
# FMA latency × ports with no margin (m = 4, k = 100, n = 553: 10.5 µs at 8 columns, 10.0 at 16).
# The per-element arithmetic is the kernel's own (one chain over k, α at the store), so the bits
# match the unpacked route.
@inline _rows_tail_nr() = min(_ILP_TARGET, _NVREG - 2)
@inline function _gemm_rows_tail!(C, A, B, α::T, β::T, tA::Bool, tB::Bool, m::Int, n::Int, k::Int) where {T}
    T <: BlasReal && 1 < m <= _at_tail_vw(_HW, T) && k > 1 &&
        eltype(A) === T && eltype(B) === T && _strided1(A) && _strided1(B) && _strided1(C) || return false
    if iszero(α)
        _scale_C!(C, m, n, β); return true
    end
    Cp = _pm(C); Ap = _pm(A); Bp = _pm(B)
    rA = _root(A); rB = _root(B); rC = _root(C)
    Xs, _ = _gemm_scratch(T, tA ? m * k : 0, 0)
    GC.@preserve rA rB rC Xs begin
        if tA
            Xp = pointer(Xs); ldx = m
            _transpose_dense!(Xs, A, m, k)
        else
            Xp = Ap.ptr; ldx = Ap.ld
        end
        if iszero(β)
            tB ? _rows_tail_cols!(Cp.ptr, Cp.ld, Xp, ldx, Bp.ptr, Bp.ld, m, n, k, α, β, Val(true), Val(true)) :
                _rows_tail_cols!(Cp.ptr, Cp.ld, Xp, ldx, Bp.ptr, Bp.ld, m, n, k, α, β, Val(false), Val(true))
        else
            tB ? _rows_tail_cols!(Cp.ptr, Cp.ld, Xp, ldx, Bp.ptr, Bp.ld, m, n, k, α, β, Val(true), Val(false)) :
                _rows_tail_cols!(Cp.ptr, Cp.ld, Xp, ldx, Bp.ptr, Bp.ld, m, n, k, α, β, Val(false), Val(false))
        end
    end
    return true
end

@inline function _rows_tail_cols!(C::Ptr{T}, ldc, X::Ptr{T}, ldx, B::Ptr{T}, ldb, m, n, k, α::T, β::T, ::Val{TB}, ::Val{B0}) where {T, TB, B0}
    VW = _at_tail_vw(_HW, T)
    jr = 0
    while jr + _rows_tail_nr() <= n
        _microkernel_unpacked_mrows!(C, ldc, X, ldx, 0, B, ldb, jr, k, α, β, m, Val(1), Val(_rows_tail_nr()), Val(TB), Val(B0), Val(VW))
        jr += _rows_tail_nr()
    end
    while jr + _NR <= n
        _microkernel_unpacked_mrows!(C, ldc, X, ldx, 0, B, ldb, jr, k, α, β, m, Val(1), Val(_NR), Val(TB), Val(B0), Val(VW))
        jr += _NR
    end
    jr < n && _microkernel_unpacked_edge!(C, ldc, X, ldx, 0, B, ldb, jr, k, α, β, m, n - jr, TB, B0)
    return nothing
end

# C = α·x·yᵀ (+ β·C) for k = 1: x is the one column of op(A) (contiguous, M elements), y the one row
# of op(B) (element j at `y + j·incy`). x is held in registers as pieces of one width w, the widest
# power of two within both M and the datapath (`_at_tail_vw`): the cost is one store per piece per
# column, and a register wider than the datapath stores as two halves (measured on Zen4, one 512-bit
# store per column 3.0 cycles, one 256-bit 1.2). The last piece is shifted back to end at row M, so
# it overlaps the one before it instead of needing narrower pieces or a mask; with β ≠ 0 every piece
# of a column is read before any is stored, so the overlap reads original C. Every element is
# `α·muladd(x_i, y_j, 0)` (then `muladd(β, C, ·)`), the operations of the unpacked kernel at k = 1,
# and elementwise, so the bits do not depend on how the rows or columns are covered and an
# overlapped element is written twice with the same value.
@generated function _rank1_cols!(
        C::Ptr{T}, ldc::Int, x::Ptr{T}, y::Ptr{T}, incy::Int, n::Int, alpha::T, beta::T,
        ::Val{M}, ::Val{B0}
    ) where {T, M, B0}
    sz = sizeof(T)
    w = 1
    while 2w <= min(M, _at_tail_vw(_HW, T))
        w *= 2
    end
    offs = [min(p * w, M - w) for p in 0:(cld(M, w) - 1)]
    body = quote end
    for (p, o) in enumerate(offs)
        push!(body.args, :($(Symbol(:x, p)) = vload(Vec{$w, T}, x + $(o * sz))))
    end
    V = Vec{w, T}
    col = quote
        yj = unsafe_load(y, j * incy + 1)
        q = C + j * ldc * $sz
    end
    if !B0
        for (p, o) in enumerate(offs)
            push!(col.args, :($(Symbol(:o, p)) = vload($V, q + $(o * sz))))
        end
    end
    for (p, o) in enumerate(offs)
        c = Symbol(:c, p)
        push!(col.args, :($c = $V(alpha) * muladd($(Symbol(:x, p)), $V(yj), zero($V))))
        push!(
            col.args, B0 ? :(vstore($c, q + $(o * sz))) :
                :(vstore(muladd($V(beta), $(Symbol(:o, p)), $c), q + $(o * sz)))
        )
    end
    push!(
        body.args, :(
            for j in 0:(n - 1)
                $col
            end
        )
    )
    push!(body.args, :(return nothing))
    return body
end

@generated function _rank1_dispatch!(
        C::Ptr{T}, ldc, x::Ptr{T}, y::Ptr{T}, incy, m, n, α, β, ::Val{MMAX}, ::Val{B0}
    ) where {T, MMAX, B0}
    ex = :(return _rank1_cols!(C, ldc, x, y, incy, n, α, β, Val($MMAX), Val(B0)))
    for r in (MMAX - 1):-1:2
        ex = :(
            if m == $r
                return _rank1_cols!(C, ldc, x, y, incy, n, α, β, Val($r), Val(B0))
            else
                $ex
            end
        )
    end
    return ex
end

@inline function _gemm_rank1!(C, A, B, α::T, β::T, tA::Bool, tB::Bool, m::Int, n::Int, k::Int) where {T}
    T <: BlasReal && isone(k) && 1 < m <= _GEMM_MR1_MAX && eltype(A) === T && eltype(B) === T &&
        _strided1(A) && _strided1(B) && _strided1(C) || return false
    Cp = _pm(C); Ap = _pm(A); Bp = _pm(B)
    tA && !isone(Ap.ld) && return false
    if iszero(α)
        _scale_C!(C, m, n, β); return true
    end
    incy = tB ? 1 : Bp.ld
    rA = _root(A); rB = _root(B); rC = _root(C)
    GC.@preserve rA rB rC begin
        if iszero(β)
            _rank1_dispatch!(Cp.ptr, Cp.ld, Ap.ptr, Bp.ptr, incy, m, n, α, β, Val(_GEMM_MR1_MAX), Val(true))
        else
            _rank1_dispatch!(Cp.ptr, Cp.ld, Ap.ptr, Bp.ptr, incy, m, n, α, β, Val(_GEMM_MR1_MAX), Val(false))
        end
    end
    return true
end

# Rows served: fewer than a register's lanes, where the unpacked kernel (vectorized along m) leaves
# lanes empty. Below the datapath width (`_at_tail_vw`) it does at any depth; from there up to the
# register width its lanes are fuller and the scalar stores here must be repaid by depth, by the same
# `(m + 1)` vector chunks of k as the dot-product route. Measured on Zen4 against the route each shape
# otherwise takes (k = 1 is the rank-1 route): m = 2 and 3 faster at every k from 8; m = 4 slower
# than the row-tail route at k = 8 and 32, faster at 100; m = 6 slower at 8, faster from 32 (the
# rule sends k = 32 to the unpacked kernel, 0.96 of OpenBLAS against 1.06 here); m = 7 faster from 100.
@inline function _gemm_rows_bt!(C, A, B, α::T, β::T, tA::Bool, tB::Bool, m::Int, n::Int, k::Int) where {T}
    T <: BlasReal && tB && 1 < m < _vwidth(T) && k > 0 &&
        (m < _at_tail_vw(_HW, T) || k >= _rows_dot_kmin(T, m)) &&
        eltype(A) === T && eltype(B) === T && _strided1(A) && _strided1(B) && _strided1(C) || return false
    if iszero(α)
        _scale_C!(C, m, n, β); return true
    end
    _rows_bt_run!(C, A, B, α, β, tA, m, n, k)
    return true
end

# The transposed-B kernel on `1 <= m < _vwidth(T)` rows, α ≠ 0.
@inline function _rows_bt_run!(C, A, B, α::T, β::T, tA::Bool, m::Int, n::Int, k::Int) where {T}
    Cp = _pm(C); Ap = _pm(A); Bp = _pm(B)
    rA = _root(A); rB = _root(B); rC = _root(C)
    xi = tA ? Ap.ld : 1; xl = tA ? 1 : Ap.ld
    GC.@preserve rA rB rC begin
        if iszero(β)
            _rows_bt_dispatch!(Cp.ptr, Cp.ld, Ap.ptr, xi, xl, Bp.ptr, Bp.ld, m, n, k, α, β, Val(_vwidth(T) - 1), Val(true))
        else
            _rows_bt_dispatch!(Cp.ptr, Cp.ld, Ap.ptr, xi, xl, Bp.ptr, Bp.ld, m, n, k, α, β, Val(_vwidth(T) - 1), Val(false))
        end
    end
    return nothing
end

# C with q = W·⌊m/W⌋ full vectors of rows plus r = m mod W more, up to `_GEMM_MR1_MAX` rows. The q rows
# run the unpacked kernel unmasked; the r rows would cost a whole masked register per column and k
# step, so they go to a kernel that vectorizes along k (B not transposed) or along n (B transposed)
# and spends r/W of a register instead: the transposed-B tail under the rule `_gemm_rows_bt!` uses,
# the dot-product tail under `_rows_dot_tail_ok` and the dot route's depth rule. OpenBLAS's small-matrix kernels for this part do the same: a dot-product form for a tail of at
# most 4 rows with B not transposed and k >= 16, and an n-vectorized form with scatter stores for a
# tail of 1 to 5 rows with B transposed.
#
# The transposed-B tail has the unpacked kernel's bits, so it may yield to the pool. The dot-product
# tail does not, so it OWNS its shapes: whether it runs is decided from `(T, m, k)` and build
# constants alone, never from the pool's flop floor, which is `typemax(Int)` until a pool exists and a
# measured value afterwards. The floor decides only `nw`, i.e. whether the call threads. A threaded
# call splits the columns into bands (`_MT_KIND_ROWSPLIT`) and each band runs this same split, which
# gives each element of C the bits the serial call gives it: the dot-product tail computes every
# column on its own, and the unpacked kernel takes its route from the block width `nb`, not from the
# width of the piece it is handed.
@inline function _gemm_rows_split!(C, A, B, α::T, β::T, tA::Bool, tB::Bool, m::Int, n::Int, k::Int, nw::Int) where {T}
    W = _vwidth(T)
    T <: BlasReal && !tA && W < m <= _GEMM_MR1_MAX && n > 1 && k > 1 &&
        eltype(A) === T && eltype(B) === T && _strided1(A) && _strided1(B) && _strided1(C) || return false
    r = m % W; q = m - r
    iszero(r) && return false
    # Tail kernel: 1 = n-vectorized (B transposed, bit-identical to the unpacked kernel, so only
    # when the pool declines the call), 2 = dot product (B not transposed, whatever the pool holds).
    # Otherwise the unpacked driver's own ragged handling is as fast (measured on Zen4).
    if tB
        nw == 1 && (r < _at_tail_vw(_HW, T) || k >= _rows_dot_kmin(T, r)) || return false
        tk = 1
    else
        _rows_dot_tail_ok(T, r) && k >= _rows_dot_kmin(T, r) || return false
        tk = 2
    end
    if iszero(α)
        _scale_C!(C, m, n, β); return true
    end
    Cp = _pm(C); Ap = _pm(A); Bp = _pm(B)
    rA = _root(A); rB = _root(B); rC = _root(C)
    nb = _rows_split_nb(T, k, r, tk)
    nwc = tk == 2 ? nw : 1
    GC.@preserve rA rB rC begin
        if nwc > 1
            # `LuPanel` carries the tail's row count (`m`) and the block width (`nb`).
            _gemm_threaded!(
                Cp, Ap, Bp, α, β, false, false, false, false, nwc, _MT_KIND_ROWSPLIT, false, false, false,
                LuPanel{T}(Ptr{T}(0), k, r, nb, Ptr{Int}(0), 0, 0, -1)
            )
        else
            _rows_split_serial!(Cp, Ap, Bp, α, β, tB, r, k, nb, tk)
        end
    end
    return true
end

# The dot-product tail reads its rows of A contiguous along k: rows `q+1 … q+r` of A into `Xp`, row i
# at `Xp + (i-1)·k`. Element for element a copy, so the dot tail sees the same values.
# OUT OF LINE: the dispatcher holds one unrolled transpose pack per row count (15 for Float32 at
# AVX-512), so it is compiled once per element type instead of into every caller: inlined, the
# `--check-bounds=yes` precompile on Zen4 needs more than 18 GB, against 17.7 GB out of line. One
# call per pack.
@generated function _rows_split_pack!(Xp::Ptr{T}, Ap::PtrMatrix{T}, r::Int, k::Int) where {T}
    ex = :(return _rows_split_pack!(Xp, Ap, Val($(_vwidth(T) - 1)), k))
    for R in (_vwidth(T) - 2):-1:1
        ex = :(r == $R ? (return _rows_split_pack!(Xp, Ap, Val($R), k)) : $ex)
    end
    return Expr(:block, Expr(:meta, :noinline), ex)
end

# TW columns at a time: each column's rows in one masked load, the TW×TW register transpose
# (`_transpose_regs`), and the row stores of the block's columns (`_vstore_rows!`, which never stores
# through a mask). The row count is a type parameter so the transpose computes only the rows it stores,
# and TW is the smallest power of two holding them, since a wider block costs more shuffles per element.
# A transpose holds TW source vectors and TW results at once, so rows go in passes of at most
# `_NVREG ÷ 4` (`_rows_pack_tw`): at `_NVREG ÷ 2` it spills (StrictMode `spill_report`: TW = 16 with 32
# registers, TW = 8 with 16).
# PDM: Derived for two or more rows (row count, register count); one row is a strided copy with no shape
# to derive from, and its block width is a literal (req8-ok) measured on Zen4, ns per element against
# the scalar copy:
#   width        2      4      8      16     scalar   (k = 100 / 300)
#   Float32    0.67   0.52   0.49   0.59     0.53
#              0.49   0.41   0.40   0.47     0.39
#   Float64    0.60   0.52   0.49     -      0.50
#              0.49   0.48   0.38     -      0.42
@inline _rows_pack_rows(::Type{T}, r::Int) where {T} = min(r, _vwidth(T), _NVREG ÷ 4)
@inline _rows_pack_tw(::Type{T}, c::Int) where {T} = min(isone(c) ? 8 : nextpow(2, c), _vwidth(T))   # req8-ok: one-row width, table above
@inline function _rows_split_pack!(Xp::Ptr{T}, Ap::PtrMatrix{T}, ::Val{R}, k::Int) where {T, R}
    _rows_pack_pass!(Xp, Ap.ptr + (Ap.m - R) * sizeof(T), Ap.ld, Val(R), k)
    return nothing
end
@inline function _rows_pack_pass!(Xp::Ptr{T}, src::Ptr{T}, ld::Int, ::Val{R}, k::Int) where {T, R}
    C = _rows_pack_rows(T, R)
    _rows_pack_block!(Xp, src, ld, Val(C), k)
    C < R && _rows_pack_pass!(Xp + C * k * sizeof(T), src + C * sizeof(T), ld, Val(R - C), k)
    return nothing
end
@inline function _rows_pack_block!(Xp::Ptr{T}, src::Ptr{T}, ld::Int, ::Val{C}, k::Int) where {T, C}
    TW = _rows_pack_tw(T, C); sz = sizeof(T)
    rmsk = Vec(ntuple(i -> i - 1, Val(TW))) < C
    p = 0
    while p < k
        # Fresh bindings per block: the closure below must not capture the reassigned `p`, which
        # would box it.
        cn = min(TW, k - p); blk = src + p * ld * sz
        cols = ntuple(c -> (c - 1) < cn ? vload(Vec{TW, T}, blk + (c - 1) * ld * sz, rmsk) : zero(Vec{TW, T}), Val(TW))
        _vstore_rows!(_transpose_regs(cols), Xp + p * sz, k, C, cn)
        p += TW
    end
    return nothing
end

# The whole split on the calling task, from its own scratch.
@inline function _rows_split_serial!(
        Cp::PtrMatrix{T}, Ap::PtrMatrix{T}, Bp::PtrMatrix{T}, α::T, β::T, tB::Bool, r::Int, k::Int, nb::Int, tk::Int
    ) where {T}
    Xs, _ = _gemm_scratch(T, tk == 2 ? r * k : 0, 0)
    GC.@preserve Xs begin
        tk == 2 && _rows_split_pack!(pointer(Xs), Ap, r, k)
        _rows_split_cols!(Cp, Ap, pointer(Xs), Bp, α, β, tB, r, k, nb, tk, 0, Cp.n)
    end
    return nothing
end

# Grow every band's tail slot before the job is published (driver, inside the claim): a chunk body
# must not allocate. The slots are `_trmmr_pack`'s, which no other job holds while this one runs.
@inline function _rowsplit_prefit!(::Type{T}, len::Int, nw::Int) where {T}
    for wi in 1:nw
        _trmmr_pack(T, wi, len)
    end
    return nothing
end

# Columns `[j0, j1)` of the split, walked in blocks of `nb` from `j0`.
@inline function _rows_split_cols!(
        Cp::PtrMatrix{T}, Ap::PtrMatrix{T}, Xp::Ptr{T}, Bp::PtrMatrix{T}, α::T, β::T, tB::Bool,
        r::Int, k::Int, nb::Int, tk::Int, j0::Int, j1::Int
    ) where {T}
    q = Cp.m - r
    Atop = PtrMatrix(Ap.ptr, q, k, Ap.ld); Atl = PtrMatrix(Ap.ptr + q * sizeof(T), r, k, Ap.ld)
    if iszero(β)
        tB ? _rows_split_blocks!(Cp, Atop, Atl, Xp, Bp, α, β, q, r, j0, j1, k, nb, tk, Val(true), Val(true)) :
            _rows_split_blocks!(Cp, Atop, Atl, Xp, Bp, α, β, q, r, j0, j1, k, nb, tk, Val(false), Val(true))
    else
        tB ? _rows_split_blocks!(Cp, Atop, Atl, Xp, Bp, α, β, q, r, j0, j1, k, nb, tk, Val(true), Val(false)) :
            _rows_split_blocks!(Cp, Atop, Atl, Xp, Bp, α, β, q, r, j0, j1, k, nb, tk, Val(false), Val(false))
    end
    return nothing
end

# One band of a threaded split, cut on `_NR` columns as the gemm column split cuts them. B is not
# transposed (only the dot-product tail threads). Each band packs the tail into its own slot: a pack
# written by the driver and read by every worker costs a cache-line handoff per worker that the pack
# itself does not.
@inline function _rowsplit_run_chunk(p::GemmPool{T}, nw::Int, i::Int) where {T}
    j0, len = _gemm_chunk(p.n, nw, _mt_band(nw, i))
    len > 0 || return nothing
    Ac = PtrMatrix{T}(p.Ap, p.m, p.k, p.lda)
    Xs = _trmmr_pack(T, i, p.lam * p.k)
    GC.@preserve Xs begin
        _rows_split_pack!(pointer(Xs), Ac, p.lam, p.k)
        _rows_split_cols!(
            PtrMatrix{T}(p.Cp, p.m, p.n, p.ldc), Ac, pointer(Xs), PtrMatrix{T}(p.Bp, p.k, p.n, p.ldb),
            p.alpha, p.beta, false, p.lam, p.k, p.lanb, 2, j0, j0 + len
        )
    end
    return nothing
end

@inline function _rows_split_blocks!(
        Cp::PtrMatrix{T}, Atop, Atl, Xp, Bp, α::T, β::T, q, r, j0, j1, k, nb, tk, ::Val{TB}, ::Val{B0}
    ) where {T, TB, B0}
    sz = sizeof(T)
    j = j0
    while j < j1
        w = min(nb, j1 - j)
        Bb = TB ? PtrMatrix(Bp.ptr + j * sz, w, k, Bp.ld) : PtrMatrix(Bp.ptr + j * Bp.ld * sz, k, w, Bp.ld)
        Cb = Cp.ptr + j * Cp.ld * sz
        # Routed as a block of `nb` columns whatever its width, so a band that ends mid-block, or a
        # last block, computes its columns as the full blocks of the serial walk do.
        _gemm_unpacked!(Val(TB), Val(B0), q, w, k, α, Atop, Bb, β, PtrMatrix(Cb, q, w, Cp.ld), (-1, nb, -1))
        if tk == 1
            _rows_bt_dispatch!(Cb + q * sz, Cp.ld, Atl.ptr, 1, Atl.ld, Bb.ptr, Bp.ld, r, w, k, α, β, Val(_vwidth(T) - 1), Val(B0))
        else
            _rows_dot_dispatch!(Cb + q * sz, Cp.ld, Xp, k, Bb.ptr, Bp.ld, r, w, k, α, β, Val(_vwidth(T) - 1), Val(B0))
        end
        j += w
    end
    return nothing
end

# Columns per block of the split: both passes over a block of B find it in L1 when the block fills at
# most half of L1 (`_L1_BYTES`), and a block is at least one column tile of the tail kernel and of the
# unpacked kernel (`_NR`), so neither runs a narrower tile than it would unblocked.
# A dot-product tail of r rows, against the unpacked driver's one vector for them: that vector is the
# datapath width for r up to it and the register width above, so it leaves `lanes - r` lanes idle.
# The dot form pays a horizontal sum per element, and it wins only where the vector wastes at least a
# quarter of its lanes. The lane count derives from detected widths; the quarter does not: it is the
# measured break-even on Zen4, a literal with its table (req8-ok), unvalidated on other parts:
#   r   1     2     3     4     5     6     7      (k = 100, n = 553, against max(OpenBLAS, AOCL))
#       1.02  1.00  1.03  0.92  1.07  0.98  0.91   dot tail
#       0.78  0.85  0.99  0.99  0.96  0.96  0.96   vector tail
@inline function _rows_dot_tail_ok(::Type{T}, r::Int) where {T}
    lanes = r <= _at_tail_vw(_HW, T) ? _at_tail_vw(_HW, T) : _vwidth(T)
    return 4 * (lanes - r) >= lanes
end


@inline function _rows_split_nb(::Type{T}, k::Int, r::Int, tk::Int) where {T}
    tile = tk == 1 ? _rows_dot_nc(T, r) * _vwidth(T) : _rows_dot_nc(T, r)
    return max(tile, _NR, ((_L1_BYTES ÷ 2) ÷ (k * sizeof(T)) ÷ _NR) * _NR)
end

# `gemm!`'s route for a strided operand of a BLAS element type, shared with the `?gemm_64_` C-ABI entries
# so that `A * B` after `activate()` runs the same algorithm as the native call: the column split when
# `nw > 1` and neither Strassen nor SME owns the shape, else the serial core, whose Strassen recursion
# threads its own leaves. `gemm!` explains why the two forms are chosen this way.
@inline function _gemm_strided!(
        C, A, B, α::T, β::T, tA::Bool, tB::Bool, cA::Bool, cB::Bool, m::Int, n::Int, k::Int, nw::Int
    ) where {T}
    (iszero(m) || iszero(n)) && return C   # reference ?gemm quick return: C has no element
    _gemm_as_gemv!(C, A, B, α, β, tA, tB, m, n, k) && return C
    _gemm_rows_dot!(C, A, B, α, β, tA, tB, m, n, k) && return C
    _gemm_rows_split!(C, A, B, α, β, tA, tB, m, n, k, nw) && return C
    # The rank-1, transposed-B and row-tail routes compute every element by the unpacked kernel's
    # operations, so they agree bit for bit with the column split, which runs that kernel on each
    # slice. They take only the calls the pool declines and leave large calls to it.
    if nw == 1
        _gemm_rank1!(C, A, B, α, β, tA, tB, m, n, k) && return C
        _gemm_rows_bt!(C, A, B, α, β, tA, tB, m, n, k) && return C
        _gemm_rows_tail!(C, A, B, α, β, tA, tB, m, n, k) && return C
    end
    if nw > 1 && !_strassen_owns(T, m, n, k, tA, tB, A, B, _STR_FLOOR) && !_sme_owns(T, m, n, k, tA, tB, cA, cB, C, A, B)
        rA = _root(A); rB = _root(B); rC = _root(C)
        GC.@preserve rA rB rC _gemm_threaded!(_pm(C), _pm(A), _pm(B), α, β, tA, tB, cA, cB, nw)
    else
        _gemm_core!(C, A, B, α, β, tA, tB, cA, cB, _RT_NONE, _STR_FLOOR, nw)
    end
    return C
end

@gated function gemm!(
        C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix;
        alpha = one(eltype(C)), beta = zero(eltype(C)), transA::Char = 'N', transB::Char = 'N'
    )
    Base.require_one_based_indexing(C, A, B)
    # Every test below is `!= 'N'` or `== 'C'`, so any other character would select the transpose.
    transA = _upper_ascii(transA); transB = _upper_ascii(transB)
    (_gemm_trans_ok(transA) && _gemm_trans_ok(transB)) || _throw_gemm_trans(transA, transB)
    # Fold a lazy `A'` / `transpose(A)` operand into the trans char. gemm accepts 'N'/'T'/'C', so every
    # wrapper is expressible here (unlike syrk/herk -- see `_lazyop`). Only when the caller's own flag
    # is 'N': composing a wrapper with an explicit flag is left alone rather than guessed at.
    #
    # Recurse with the unwrapped operand instead of reassigning `A`, which would widen it to a Union
    # and cost inference in a hot entry. `_lazyop` is a per-type constant, so for a plain matrix the
    # branch const-folds away entirely; `parent` of a wrapper is never a wrapper, so this bottoms out.
    if transA == 'N' && _lazyop(A) != 'N'
        return gemm!(C, parent(A), B; alpha, beta, transA = _lazyop(A), transB)
    elseif transB == 'N' && _lazyop(B) != 'N'
        return gemm!(C, A, parent(B); alpha, beta, transA, transB = _lazyop(B))
    end
    T = eltype(C)
    tA = transA != 'N'; tB = transB != 'N'
    m = size(C, 1); n = size(C, 2)
    k = tA ? size(A, 1) : size(A, 2)
    (tA ? size(A, 2) : size(A, 1)) == m || _throw_gemm_m(m)
    (tB ? size(B, 1) : size(B, 2)) == n || _throw_gemm_n(n)
    (tB ? size(B, 2) : size(B, 1)) == k || _throw_gemm_k(k)
    (iszero(m) || iszero(n)) && return C   # reference ?gemm quick return: C has no element
    # `_strided1(C)`, NOT `C isa StridedMatrix && stride(C,1)==1`. The two agree for every argument the
    # closed StridedMatrix Union covers (`_strided1` adds only `isbitstype(eltype)`, which `T<:BlasFloat`
    # already implies here), and they differ on exactly one thing: `PtrMatrix`, which is not in that Union
    # and so used to fall SILENTLY to the generic scalar triple loop. That trap was worked around twice by
    # hand — gbtrf.jl and bunchkaufman.jl both call `_gemm_core!` directly and say why — and the stage-3
    # arena conversion walked straight into it a third time in `ormhr!`/`unmhr!`, where an arena-borrowed
    # `tmp` is gemm!'s C. Fixing the gate is the one-line root cause; the hand workarounds stay valid.
    if T <: BlasFloat && _strided1(C)
        # M4: split the columns across a parked pool when the call is big enough to pay for the join.
        # Restricted to the real strided path because the pool carries POINTERS (see `GemmPool`), and
        # that is where every gemm large enough to want a thread already lives.
        # ── THREADING INSIDE A LIVE ARENA SCOPE IS ALLOWED ──────────────────────────────────────────
        # This predicate used to carry `iszero(_arena().depth)`: the join yields, a yielded task usually
        # resumes on a DIFFERENT thread (39863 of 48000 yields on this box), and a driver holding thread
        # t1's borrows would finish on t3 while t1's arena was free for another task — measured before
        # the guard: concurrent `getrf!` 20/96 wrong (some NaN), `geqrf!` 17/96. The guard cured that by
        # refusing to thread inside any scope, and in doing so silently serialised the 16 routines whose
        # `gemm!` sits inside their own `@scope` (getri!, trtri!, potri!, gels!, …). `_gemm_threaded!`
        # now PINS the driver to its thread for the join instead, and arena.jl's threading note gives the
        # full argument for why a pinned driver plus the process-wide claim keeps the bump stack LIFO.
        #
        # Owners that are NOT arena scopes but ARE handed to workers as operands (`_LU_PAD`, `_QR_WS`,
        # the SVD/eigen pools, the symm twin) are per-TASK and stay so; see their definitions.
        # `eltype(A) === T === eltype(B)` for the same reason the dual branch below tests it: `T` is C's
        # element type, and `_gemm_threaded!` takes three `PtrMatrix{T}`. A mixed-type call (`Float32` A
        # into a `Float64` C, which `_gemm_core!` promotes happily) would hand it a `PtrMatrix{Float32}`
        # and raise a MethodError where the serial path computed an answer.
        # THE AMORTISATION FLOOR IS COUNTED IN COMPLEX CELLS, NOT REAL FLOPS. `_gemm_workers` divides
        # `2*m*n*k` by `_gemm_mt_work()`, and one complex cell is three or four real products depending
        # on the route, so a complex call carries several times the work the floor was calibrated on
        # and declines the pool later than it needs to. Conservative in the safe direction — it never
        # threads a call too small to pay the join — and a complex floor is a tuning question that
        # needs its own measurement, not a guess here.
        nw = (T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32) &&
            eltype(A) === T && eltype(B) === T && _strided1(A) && _strided1(B) ?
            _gemm_workers(m, n, k) : 1
        # A STRASSEN CALL IS NOT COLUMN-SPLIT, AND THAT IS WHAT KEEPS gemm REPRODUCIBLE.
        #
        # The classical split partitions n only, with `kc = min(_KC, k)` independent of worker count,
        # so every element of C accumulates its k chain in one order at any thread count. Strassen
        # cannot be split that way: the recursion halves n, so a worker holding a slice would choose a
        # different depth and run a different algorithm than a serial call. Splitting it anyway — which
        # is what passing `strassen = false` to the workers amounts to — makes the SAME call return
        # different bits at 1 thread and at 6.
        #
        # So a Strassen-eligible call runs the recursion, serially, whatever the pool holds. The
        # recursion's depth is a function of `(m, n, k)` alone, so the bits are the same at every
        # thread count by construction.
        #
        # THE PRICE IS THREADED SCALING AT LARGE n, NOT THE GATE. The gate is single-threaded, and
        # serially this is the same code that ran before. Dropping Strassen to keep the column split
        # was measured instead and is far worse: gemm@4096 1.297 -> 0.949, gemm@2048 1.192 -> 0.974,
        # symm@4096 1.211 -> 0.942.
        # WHICH PARALLEL FORM, NOT WHETHER TO HAVE ONE. Both branches thread; the shape picks between
        # them and the worker count never does, which is what keeps the result thread-count invariant.
        #
        # A Strassen-eligible call cannot be column-split — the recursion halves n, so a worker with a
        # slice would choose a different depth and compute something else. It threads INSIDE instead:
        # the recursion runs once, and each of its leaves is a classical product handed to the column
        # split (`_strassen_leaf!`). A leaf is bit-identical threaded or serial, so the whole recursion
        # is too.
        _gemm_strided!(C, A, B, T(alpha), T(beta), tA, tB, transA == 'C', transB == 'C', m, n, k, nw)
    elseif _gemm_pair_ok(C, A, B, m, n, k)
        _gemm_pair!(tA, tB, m, n, k, convert(T, alpha), A, B, convert(T, beta), C)
    else
        _gemm_generic!(tA, tB, transA == 'C', transB == 'C', m, n, k, alpha, A, B, beta, C)
    end
    return C
end

"""
    gemm(A, B; transA='N', transB='N') -> C

Allocating GEMM: returns `op(A)·op(B)`.
"""
function gemm(A::AbstractMatrix, B::AbstractMatrix; transA::Char = 'N', transB::Char = 'N')
    Base.require_one_based_indexing(A, B)
    T = promote_type(eltype(A), eltype(B))
    transA = _upper_ascii(transA); transB = _upper_ascii(transB)   # C is sized from the letters
    m = transA != 'N' ? size(A, 2) : size(A, 1)
    n = transB != 'N' ? size(B, 1) : size(B, 2)
    C = zeros(T, m, n)
    return gemm!(C, A, B; alpha = one(T), beta = zero(T), transA, transB)
end
