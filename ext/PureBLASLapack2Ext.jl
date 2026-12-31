# Machine code of the second part of the LAPACK C entries; see PureBLASLapack1Ext. Its triggers are that
# extension's and one more: Julia then compiles this one after the other, not beside it, and loads the
# other here, so code that both parts need is compiled once.
module PureBLASLapack2Ext

using PureBLAS: PureBLAS

PureBLAS._compile_entries(PureBLAS._CABI_LAPACK[(PureBLAS._CABI_LAPACK_PART + 1):end])

end
