# Machine code of the second part of the LAPACK C entries; see PureBLASLapack1Ext. Its triggers include that
# extension's, so Julia compiles and loads it afterwards, and code both parts need is in the first.
module PureBLASLapack2Ext

using PureBLAS: PureBLAS
using StrictMode: @strict_function

const ENTRIES = PureBLAS._CABI_LAPACK[(PureBLAS._CABI_LAPACK_PART + 1):end]
include("lapack_entries.jl")

end
