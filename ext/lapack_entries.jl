# Included by the PureBLASLapack*Ext modules: puts the native code of the LAPACK entries in `ENTRIES`,
# and of everything they call that no loaded package image holds yet, into this extension's package
# image, and checks each entry with StrictMode as src/verify.jl checks the BLAS entries: a concrete
# inferred return type (gates) and no trim-hostile construct (reports). A report is recorded in
# `_LOADTIME_WARNINGS`, which test/loadtime_warnings_tests.jl compares against its baseline.
PureBLAS._one_image_thread!()
const _LOADTIME_WARNINGS = String[]
Base.CoreLogging.with_logger(PureBLAS._WarnRecorder(Base.CoreLogging.current_logger(), _LOADTIME_WARNINGS)) do
    for (name, types) in ENTRIES
        precompile(getglobal(PureBLAS, name), types) || error("$name has no method for $types")
        @eval @strict_function guarantees = (:typestable, :trim_compatible) signatures = [$types] PureBLAS.$name
    end
end
