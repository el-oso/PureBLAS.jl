# The addresses of the SME kernels.
#
# This file follows `blas3/sme_kernel.jl` and `blas1/sme_l1.jl` because it reads the whole kernel
# table (`_SME_KIR`), and both of those add to it.
#
# `_sme_kaddr64_cabi` and `_sme_kaddr32_cabi` are the only Julia functions that hold kernel code:
# each stores the address of every kernel of its precision into the table it is handed. A kernel's
# address is taken inside its own LLVM module, by a function appended to the IR, so nothing stands
# between a caller's branch and the kernel.
#
# These two must be compiled on the host and never for a generic image CPU, so `_sme_init!` reaches
# them through a `@cfunction` pointer, once per load. Which form of `@cfunction` depends on the
# compiling process's target (`_SME_STATIC`):
#
#   * the target lacks `+sme` (an ordinary session): `inferencebarrier` forces the callee to `Any`,
#     so inference never walks into the kernels and precompilation emits none of their code.
#     `getfield(@__MODULE__, :name)` is not opaque enough: module and symbol are constants and
#     inference folds the call back to the concrete function.
#   * the target names `+sme` (the `juliac --trim` build): the constant form, because
#     `--trim=safe` resolves a `:cfunction` from the inferred type of its target and rejects the
#     barrier. The kernels are then compiled into the artifact.
#
# Off SME hardware the builders name nothing: a top-level definition is still inferred, and
# inferring the barrier form drags the kernels' callers in behind it.
const _SME_GETADDR = "\ndefine ptr @getaddr() {\n  ret ptr @entry\n}\n"

# The statements that store the address of every kernel of one precision at its place in `tab`.
_sme_kaddr_stores(f32::Bool) = Expr(
    :block, (
        :(unsafe_store!(tab, Base.llvmcall(($(_SME_KIR[i] * _SME_GETADDR), "getaddr"), Ptr{Cvoid}, Tuple{}), $i))
            for i in eachindex(_SME_KIR) if _SME_KF32[i] == f32
    )...
)

@static if _SME_F64 || _SME_F32
    @eval function _sme_kaddr64_cabi(tab::Ptr{Ptr{Cvoid}})
        $(_sme_kaddr_stores(false))
        return nothing
    end
    @eval function _sme_kaddr32_cabi(tab::Ptr{Ptr{Cvoid}})
        $(_sme_kaddr_stores(true))
        return nothing
    end
end

@static if !_SME_F64 && !_SME_F32
    _sme_kaddr64_cf() = throw(AssertionError("SME kernels requested without SME"))
    _sme_kaddr32_cf() = throw(AssertionError("SME kernels requested without SME"))
elseif _SME_STATIC
    _sme_kaddr64_cf() = @cfunction(_sme_kaddr64_cabi, Cvoid, (Ptr{Ptr{Cvoid}},))
    _sme_kaddr32_cf() = @cfunction(_sme_kaddr32_cabi, Cvoid, (Ptr{Ptr{Cvoid}},))
else
    function _sme_kaddr64_cf()
        f = Base.inferencebarrier(_sme_kaddr64_cabi)
        return @cfunction($f, Cvoid, (Ptr{Ptr{Cvoid}},))
    end
    function _sme_kaddr32_cf()
        f32 = Base.inferencebarrier(_sme_kaddr32_cabi)
        return @cfunction($f32, Cvoid, (Ptr{Ptr{Cvoid}},))
    end
end
