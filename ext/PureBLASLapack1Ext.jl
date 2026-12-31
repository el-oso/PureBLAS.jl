# Machine code of the first part of the LAPACK C entries that `PureBLAS.activate()` registers. Its
# trigger is a dependency of PureBLAS, so it loads whenever PureBLAS does. It is an extension only to be
# compiled in a process of its own: a process that writes a package image needs memory in proportion to
# the code in it.
module PureBLASLapack1Ext

using PureBLAS: PureBLAS

PureBLAS._compile_entries(PureBLAS._CABI_LAPACK[begin:PureBLAS._CABI_LAPACK_PART])

end
