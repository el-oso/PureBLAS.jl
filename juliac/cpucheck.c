/* Processor check for libpureblas, linked into the library by juliac/driver.jl.
 *
 * The Julia code in the library is compiled for one processor target and uses its instruction-set
 * extensions without testing for them, so on a processor that lacks one the first kernel would stop
 * the program with an "illegal instruction" signal. This file runs before any of that code: it is a
 * constructor, so it runs when the library is loaded, and it is compiled with the C compiler's
 * default (baseline) target, never with the library's target. Do not add -march/-mcpu to its flags.
 *
 * juliac/driver.jl passes one -DPB_REQ_<FEATURE> for each feature the library's target has. If the
 * running processor lacks one, the constructor prints one line to stderr and calls abort(). abort()
 * is used because BLAS and LAPACK entry points have no way to return this error, and continuing
 * would end in the illegal-instruction signal anyway, without a message.
 *
 * Only instruction-set features are compared. A different cache size or processor model is not an
 * error. On a platform or compiler this file does not know, nothing is checked.
 *
 * PUREBLAS_CPUCHECK_SIMULATE_MISSING=<name> in the environment makes the check fail as if <name>
 * were missing. It exists for test/juliac_build_test.jl.
 */
#include <stdio.h>
#include <stdlib.h>

#if defined(__aarch64__) && defined(__APPLE__)
#  include <stdint.h>
#  include <sys/types.h>
#  include <sys/sysctl.h>
#elif defined(__aarch64__) && defined(__linux__)
#  include <sys/auxv.h>
#  include <asm/hwcap.h>
#endif

static void pb_cpucheck_fail(const char *feature) {
    fprintf(stderr,
            "libpureblas: this processor does not support %s, which this library was built to use. "
            "The library was built for another processor; rebuild it on this machine with "
            "`julia juliac/build.jl`.\n",
            feature);
    fflush(stderr);
    abort();
}

#if defined(__aarch64__) && defined(__APPLE__)
/* A feature key must exist and read 1; a missing key means the feature is absent. */
static int pb_sysctl_set(const char *name) {
    int64_t v = 0;
    size_t len = sizeof v;
    return sysctlbyname(name, &v, &len, NULL, 0) == 0 && v == 1;
}
#endif

#if defined(__GNUC__) || defined(__clang__)
/* Priority 101 is the first one open to user code, so this runs before the library's other
 * constructors. */
__attribute__((constructor(101)))
static void pb_cpucheck(void) {
    const char *fake = getenv("PUREBLAS_CPUCHECK_SIMULATE_MISSING");
    if (fake && fake[0]) pb_cpucheck_fail(fake);

#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();   /* required before __builtin_cpu_supports in a constructor */
#  ifdef PB_REQ_POPCNT
    if (!__builtin_cpu_supports("popcnt")) pb_cpucheck_fail("POPCNT");
#  endif
#  ifdef PB_REQ_SSE3
    if (!__builtin_cpu_supports("sse3")) pb_cpucheck_fail("SSE3");
#  endif
#  ifdef PB_REQ_SSSE3
    if (!__builtin_cpu_supports("ssse3")) pb_cpucheck_fail("SSSE3");
#  endif
#  ifdef PB_REQ_SSE4_1
    if (!__builtin_cpu_supports("sse4.1")) pb_cpucheck_fail("SSE4.1");
#  endif
#  ifdef PB_REQ_SSE4_2
    if (!__builtin_cpu_supports("sse4.2")) pb_cpucheck_fail("SSE4.2");
#  endif
#  ifdef PB_REQ_AVX
    if (!__builtin_cpu_supports("avx")) pb_cpucheck_fail("AVX");
#  endif
#  ifdef PB_REQ_AVX2
    if (!__builtin_cpu_supports("avx2")) pb_cpucheck_fail("AVX2");
#  endif
#  ifdef PB_REQ_FMA
    if (!__builtin_cpu_supports("fma")) pb_cpucheck_fail("FMA");
#  endif
#  ifdef PB_REQ_BMI
    if (!__builtin_cpu_supports("bmi")) pb_cpucheck_fail("BMI");
#  endif
#  ifdef PB_REQ_BMI2
    if (!__builtin_cpu_supports("bmi2")) pb_cpucheck_fail("BMI2");
#  endif
#  ifdef PB_REQ_AVX512F
    if (!__builtin_cpu_supports("avx512f")) pb_cpucheck_fail("AVX-512F");
#  endif
#  ifdef PB_REQ_AVX512DQ
    if (!__builtin_cpu_supports("avx512dq")) pb_cpucheck_fail("AVX-512DQ");
#  endif
#  ifdef PB_REQ_AVX512CD
    if (!__builtin_cpu_supports("avx512cd")) pb_cpucheck_fail("AVX-512CD");
#  endif
#  ifdef PB_REQ_AVX512BW
    if (!__builtin_cpu_supports("avx512bw")) pb_cpucheck_fail("AVX-512BW");
#  endif
#  ifdef PB_REQ_AVX512VL
    if (!__builtin_cpu_supports("avx512vl")) pb_cpucheck_fail("AVX-512VL");
#  endif

#elif defined(__aarch64__) && defined(__APPLE__)
    /* NEON is part of every AArch64 processor, so it needs no check. */
#  ifdef PB_REQ_SME
    if (!pb_sysctl_set("hw.optional.arm.FEAT_SME")) pb_cpucheck_fail("SME");
#  endif
#  ifdef PB_REQ_SME2
    if (!pb_sysctl_set("hw.optional.arm.FEAT_SME2")) pb_cpucheck_fail("SME2");
#  endif

#elif defined(__aarch64__) && defined(__linux__)
    /* A feature whose HWCAP macro this system's headers do not define is not checked. */
#  if defined(PB_REQ_SVE) && defined(HWCAP_SVE)
    if (!(getauxval(AT_HWCAP) & HWCAP_SVE)) pb_cpucheck_fail("SVE");
#  endif
#  if defined(PB_REQ_SME) && defined(HWCAP2_SME)
    if (!(getauxval(AT_HWCAP2) & HWCAP2_SME)) pb_cpucheck_fail("SME");
#  endif
#  if defined(PB_REQ_SME2) && defined(HWCAP2_SME2)
    if (!(getauxval(AT_HWCAP2) & HWCAP2_SME2)) pb_cpucheck_fail("SME2");
#  endif
#endif
}
#endif
