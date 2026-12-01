PB / Accelerate speed ratio, median (worst cell) per op per µarch. Provenance: [`bench/provenance.md`](provenance.md).

### Real

| op | ARM · NEON |
|---|---|
| `axpy` | 1.18 (0.71) |
| `dot` | 1.18 (1.02) |
| `nrm2` | 2.32 (2.01) |
| `asum` | 1.01 (0.55) |
| `scal` | 0.97 (0.41) |
| `iamax` | 1.22 (1.00) |
| `blascopy` | – |
| `swap` | – |
| `gemvN` | 0.90 (0.50) |
| `gemvT` | 1.03 (0.35) |
| `ger` | 0.96 (0.66) |
| `symv` | 1.61 (0.94) |
| `trmv` | 0.75 (0.39) |
| `trsv` | 1.08 (0.74) |
| `trsvLN` | 1.30 (0.84) |
| `trsvLT` | 1.73 (0.85) |
| `spmv` | 1.05 (0.68) |
| `gbmvN` | 0.77 (0.65) |
| `sbmv` | 0.77 (0.68) |
| `gemvNrect` | – |
| `gemvTrect` | – |
| `gemm` | 1.05 (0.88) |
| `symm` | 0.79 (0.40) |
| `syrk` | 0.59 (0.17) |
| `syr2k` | 0.78 (0.38) |
| `trmm` | 0.42 (0.21) |
| `trmmR` | 0.47 (0.18) |
| `trsm` | 0.58 (0.36) |
| `trsmR` | 0.75 (0.49) |
| `trsmRrect` | – |
| `trsmRband` | – |
| `potrf` | 0.61 (0.42) |
| `getrf` | 1.45 (0.74) |
| `geqrf` | 1.09 (0.29) |
| `gesvd` | 1.38 (0.93) |
| `potrfU` | – |
| `getrs` | – |
| `potrsL` | – |
| `potrsU` | – |
| `trtrs` | – |
| `sytrf` | – |
| `sytrs` | – |
| `potri` | – |
| `trtri` | – |
| `getri` | – |
| `sytri` | – |
| `gelsy` | – |
| `gelsd` | – |
| `geev` | – |
| `gbtrf` | – |
| `geqp3` | – |
| `gels` | – |
| `pstrf` | – |
| `pstrfU` | – |
| `syev` | – |
| `syevN` | – |
| `gtsv` | – |
| `gttrf` | – |
| `gttrs` | – |
| `pttrf` | – |
| `pttrs` | – |
| `ptsv` | – |
| `pbtrfL` | – |
| `pbtrfU` | – |
| `pptrfL` | – |
| `pptrfU` | – |


### Complex

| op | ARM · NEON |
|---|---|
| `zaxpy` | – |
| `zdotc` | – |
| `zscal` | – |
| `zscalc` | – |
| `dznrm2` | – |
| `dzasum` | – |
| `zdotu` | – |
| `izamax` | – |
| `zgemvN` | – |
| `zgemvT` | – |
| `zgemvC` | – |
| `zgeru` | – |
| `zhemv` | – |
| `ztrmv` | – |
| `ztrsv` | – |
| `zhpmv` | – |
| `zgbmvN` | – |
| `zhbmv` | – |
| `zgemm` | – |
| `zhemm` | – |
| `zsymm` | – |
| `zsyrk` | – |
| `zherk` | – |
| `zher2k` | – |
| `zsyr2k` | – |
| `ztrmm` | – |
| `ztrsm` | – |
| `ztrmmR` | – |
| `ztrsmR` | – |
| `zpotrf` | – |
| `zpotrfU` | – |
| `zgeqrf` | – |
| `zgetrf` | – |
| `zgesvd` | – |
| `zheev` | – |
| `zheevN` | – |


### Dual (ForwardDiff, N=1) — reference is LinearAlgebra generic, NOT a vendor BLAS

| op | ARM · NEON |
|---|---|
| `daxpy1` | 1.31 (1.30) |
| `dscal1` | 1.37 (1.34) |
| `ddot1` | 2.49 (2.08) |
| `dnrm21` | 28.16 (21.56) |
| `dasum1` | 1.01 (1.00) |
| `diamax1` | 3.00 (2.99) |
| `dgemvN1` | 2.52 (2.03) |
| `dgemvT1` | 3.09 (2.48) |
| `dger1` | 1.44 (1.25) |
| `dtrmv1` | 2.51 (1.25) |
| `dtrsv1` | 2.07 (1.38) |
| `dgemm1` | 16.79 (1.46) |
| `dsyrk1` | 12.53 (0.79) |
| `dtrmm1` | 8.15 (0.42) |
| `dtrsm1` | 5.71 (1.01) |
| `dpotrf1` | 1.78 (1.11) |
| `dgetrf1` | 1.25 (1.13) |
| `dgeqrf1` | 2.13 (1.48) |
| `dtrtri1` | 4.98 (3.72) |
| `dpotri1` | 4.85 (3.28) |
| `dsyev1` | 1.77 (1.67) |

