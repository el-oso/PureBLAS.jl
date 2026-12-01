PB / OpenBLAS speed ratio, median (worst cell) per op per µarch. Provenance: [`bench/provenance.md`](provenance.md).

### Real

| op | ARM · NEON |
|---|---|
| `axpy` | 1.10 (1.00) |
| `dot` | 1.18 (1.00) |
| `nrm2` | 10.00 (9.78) |
| `asum` | 1.18 (1.00) |
| `scal` | 1.03 (1.00) |
| `iamax` | 0.66 (0.57) |
| `blascopy` | – |
| `swap` | – |
| `gemvN` | 7.49 (1.93) |
| `gemvT` | 2.16 (1.80) |
| `ger` | 2.54 (1.03) |
| `symv` | 1.27 (0.74) |
| `trmv` | 2.25 (1.65) |
| `trsv` | 1.79 (1.49) |
| `trsvLN` | 1.92 (1.43) |
| `trsvLT` | 2.66 (1.46) |
| `spmv` | 1.59 (1.05) |
| `gbmvN` | 0.80 (0.77) |
| `sbmv` | 3.07 (3.02) |
| `gemvNrect` | – |
| `gemvTrect` | – |
| `gemm` | 7.44 (2.39) |
| `symm` | 5.01 (1.17) |
| `syrk` | 3.90 (0.97) |
| `syr2k` | 5.04 (1.45) |
| `trmm` | 1.91 (0.69) |
| `trmmR` | 3.00 (0.63) |
| `trsm` | 2.33 (1.21) |
| `trsmR` | 3.05 (1.44) |
| `trsmRrect` | – |
| `trsmRband` | – |
| `potrf` | 2.22 (1.71) |
| `getrf` | 2.10 (1.16) |
| `geqrf` | 1.35 (1.18) |
| `gesvd` | 1.98 (1.07) |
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

