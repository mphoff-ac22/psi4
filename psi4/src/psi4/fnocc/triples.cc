/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#include <cinttypes>
#include <algorithm>
#include <array>
#include <cstring>
#include <ctime>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef USING_LAPACK_MKL
#include <mkl.h>
#endif

#include "psi4/libmints/wavefunction.h"
#include "psi4/libqt/qt.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/liboptions/liboptions.h"

#include "blas.h"
#include "ccsd.h"

namespace psi {
namespace fnocc {

PsiReturnType CoupledCluster::triples() {
    auto *name = new char[10];
    auto *space = new char[10];
    double fac;
    if (ccmethod == 0) {
        sprintf(name, "CCSD");
        sprintf(space, " ");
        fac = 1.0;
    } else if (ccmethod == 1) {
        sprintf(name, "QCISD");
        sprintf(space, "  ");
        fac = 2.0;
    } else {
        sprintf(name, "MP4");
        sprintf(space, " ");
        fac = 0.0;
    }

    outfile->Printf("\n");
    outfile->Printf("        *******************************************************\n");
    outfile->Printf("        *                                                     *\n");
    outfile->Printf("        *                  %8s(T)                        *\n", name);
    outfile->Printf("        *                                                     *\n");
    outfile->Printf("        *******************************************************\n");
    outfile->Printf("\n");

    int64_t o = ndoccact;
    int64_t v = nvirt_no;

    int64_t oo = o * o;
    int64_t vo = v * o;
    int64_t vv = v * v;
    int64_t voo = v * o * o;
    int64_t vvo = v * v * o;
    int64_t vvv = v * v * v;
    int64_t vooo = v * o * o * o;
    int64_t vvoo = v * v * o * o;

    double *F = eps;
    double *E2ijak, **E2abci;
    E2ijak = (double *)malloc(vooo * sizeof(double));
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    int64_t memory = Process::environment.get_memory();
    // TODO: MEMORY was owned by build-in ADC
    // if (options_["MEMORY"].has_changed()) {
    //     memory = options_.get_int("MEMORY");
    //     memory *= (int64_t)1024 * 1024;
    // }
    // CDS // memory -= 8L*(2L*o*o*v*v+o*o*o*v+o*v+3L*nthreads*v*v*v);
    int64_t memory_reqd = 8L * (2L * vvoo + vooo + vo + 3L * nthreads * vvv);

    outfile->Printf("        num_threads:              %9i\n", nthreads);
    outfile->Printf("        available memory:      %9.2lf mb\n", (double)memory / 1024. / 1024.);
    outfile->Printf("        memory requirements:   %9.2lf mb\n", (double)memory_reqd / 1024. / 1024.);
    outfile->Printf("\n");

    int64_t nijk = 0;
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = 0; j <= i; j++) {
            for (int64_t k = 0; k <= j; k++) {
                nijk++;
            }
        }
    }
    int64_t **ijk = (int64_t **)malloc(nijk * sizeof(int64_t *));
    nijk = 0;
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = 0; j <= i; j++) {
            for (int64_t k = 0; k <= j; k++) {
                ijk[nijk] = (int64_t *)malloc(3 * sizeof(int64_t));
                ijk[nijk][0] = i;
                ijk[nijk][1] = j;
                ijk[nijk][2] = k;
                nijk++;
            }
        }
    }
    outfile->Printf("        Number of ijk combinations: %" PRId64 "\n", nijk);
    outfile->Printf("\n");

    E2abci = (double **)malloc(nthreads * sizeof(double *));
    // some v^3 intermediates
    double **Z = (double **)malloc(nthreads * sizeof(double *));
    double **Z2 = (double **)malloc(nthreads * sizeof(double *));

    for (int i = 0; i < nthreads; i++) {
        E2abci[i] = (double *)malloc(vvv * sizeof(double));
        Z[i] = (double *)malloc(vvv * sizeof(double));
        Z2[i] = (double *)malloc(vvv * sizeof(double));
    }

    auto psio = std::make_shared<PSIO>();

    psio->open(PSIF_DCC_IJAK, PSIO_OPEN_OLD);
    psio->read_entry(PSIF_DCC_IJAK, "E2ijak", (char *)&E2ijak[0], vooo * sizeof(double));
    psio->close(PSIF_DCC_IJAK, 1);

    double *tempt = (double *)malloc(vvoo * sizeof(double));

    // first-order amplitudes for mp4
    if (ccmethod == 2) {
        psio->open(PSIF_DCC_T2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_T2, "first", (char *)&tb[0], vvoo * sizeof(double));
        psio->close(PSIF_DCC_T2, 1);
    }

    for (int64_t a = 0; a < vv; a++) {
        C_DCOPY(oo, tb + a * oo, 1, tempt + a, vv);
    }

    // might as well use t2's memory
    double *E2klcd = tb;
    psio->open(PSIF_DCC_IAJB, PSIO_OPEN_OLD);
    psio->read_entry(PSIF_DCC_IAJB, "E2iajb", (char *)&E2klcd[0], vvoo * sizeof(double));
    psio->close(PSIF_DCC_IAJB, 1);

    double *etrip = (double *)malloc(nthreads * sizeof(double));
    for (int i = 0; i < nthreads; i++) etrip[i] = 0.0;
    outfile->Printf("        Computing (T) correction...\n");
    outfile->Printf("\n");
    outfile->Printf("        %% complete  total time\n");

    std::time_t stop, start = std::time(nullptr);
    int pct10, pct20, pct30, pct40, pct50, pct60, pct70, pct80, pct90;
    pct10 = pct20 = pct30 = pct40 = pct50 = pct60 = pct70 = pct80 = pct90 = 0;

/**
  *  if there is enough memory to explicitly thread, do so (pin BLAS to 1 thread!)
  */
    {
    ScopedBlasSingleThread blas_guard;
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
    for (int64_t ind = 0; ind < nijk; ind++) {
        int64_t i = ijk[ind][0];
        int64_t j = ijk[ind][1];
        int64_t k = ijk[ind][2];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        auto mypsio = std::make_shared<PSIO>();
        mypsio->open(PSIF_DCC_ABCI, PSIO_OPEN_OLD);

        psio_address addr = psio_get_address(PSIO_ZERO, k * vvv * sizeof(double));
        mypsio->read(PSIF_DCC_ABCI, "E2abci", (char *)&E2abci[thread][0], vvv * sizeof(double), addr, &addr);
        F_DGEMM('t', 't', vv, v, v, 1.0, E2abci[thread], v, tempt + j * vvo + i * vv, v, 0.0, Z[thread], v * v);
        F_DGEMM('n', 't', v, vv, o, -1.0, E2ijak + j * o * o * v + k * o * v, v, tempt + i * vvo, vv, 1.0, Z[thread],
                v);

        //(ab)(ij)
        F_DGEMM('t', 't', vv, v, v, 1.0, E2abci[thread], v, tempt + i * vvo + j * vv, v, 0.0, Z2[thread], v * v);
        F_DGEMM('n', 't', v, vv, o, -1.0, E2ijak + i * o * o * v + k * o * v, v, tempt + j * vvo, vv, 1.0, Z2[thread],
                v);
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                C_DAXPY(v, 1.0, Z2[thread] + b * vv + a * v, 1, Z[thread] + a * vv + b * v, 1);
            }
        }

        //(bc)(jk)
        addr = psio_get_address(PSIO_ZERO, (int64_t)j * vvv * sizeof(double));
        mypsio->read(PSIF_DCC_ABCI, "E2abci", (char *)&E2abci[thread][0], vvv * sizeof(double), addr, &addr);
        F_DGEMM('t', 't', vv, v, v, 1.0, E2abci[thread], v, tempt + k * v * v * o + i * v * v, v, 0.0, Z2[thread],
                v * v);
        F_DGEMM('n', 't', v, vv, o, -1.0, E2ijak + k * voo + j * vo, v, tempt + i * vvo, vv, 1.0, Z2[thread], v);
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                C_DAXPY(v, 1.0, Z2[thread] + a * vv + b, v, Z[thread] + a * vv + b * v, 1);
            }
        }

        //(ikj)(acb)
        F_DGEMM('t', 't', vv, v, v, 1.0, E2abci[thread], v, tempt + i * vvo + k * vv, v, 0.0, Z2[thread], vv);
        F_DGEMM('n', 't', v, vv, o, -1.0, E2ijak + i * voo + j * vo, v, tempt + k * vvo, vv, 1.0, Z2[thread], v);
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                C_DAXPY(v, 1.0, Z2[thread] + a * v + b, vv, Z[thread] + a * vv + b * v, 1);
            }
        }

        //(ac)(ik)
        addr = psio_get_address(PSIO_ZERO, i * vvv * sizeof(double));
        mypsio->read(PSIF_DCC_ABCI, "E2abci", (char *)&E2abci[thread][0], vvv * sizeof(double), addr, &addr);
        F_DGEMM('t', 't', vv, v, v, 1.0, E2abci[thread], v, tempt + j * vvo + k * vv, v, 0.0, Z2[thread], vv);
        F_DGEMM('n', 't', v, vv, o, -1.0, E2ijak + j * voo + i * vo, v, tempt + k * vvo, vv, 1.0, Z2[thread], v);
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                C_DAXPY(v, 1.0, Z2[thread] + b * v + a, vv, Z[thread] + a * vv + b * v, 1);
            }
        }

        //(ijk)(abc)
        F_DGEMM('t', 't', vv, v, v, 1.0, E2abci[thread], v, tempt + k * vvo + j * vv, v, 0.0, Z2[thread], vv);
        F_DGEMM('n', 't', v, vv, o, -1.0, E2ijak + k * voo + i * vo, v, tempt + j * vvo, vv, 1.0, Z2[thread], v);
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                C_DAXPY(v, 1.0, Z2[thread] + b * vv + a, v, Z[thread] + a * vv + b * v, 1);
            }
        }

        C_DCOPY(vvv, Z[thread], 1, Z2[thread], 1);
        for (int64_t a = 0; a < v; a++) {
            double tai = t1[a * o + i];
            for (int64_t b = 0; b < v; b++) {
                int64_t ab = 1 + (a == b);
                double tbj = t1[b * o + j];
                double E2iajb = E2klcd[i * vvo + a * vo + j * v + b];
                for (int64_t c = 0; c < v; c++) {
                    Z2[thread][a * vv + b * v + c] +=
                        fac * (tai * E2klcd[j * vvo + b * vo + k * v + c] + tbj * E2klcd[i * vvo + a * vo + k * v + c] +
                               t1[c * o + k] * E2iajb);
                    Z2[thread][a * vv + b * v + c] /= (ab + (b == c) + (a == c));
                }
            }
        }

        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                for (int64_t c = 0; c < v; c++) {
                    int64_t abc = a * vv + b * v + c;
                    int64_t bac = b * vv + a * v + c;
                    int64_t acb = a * vv + c * v + b;
                    int64_t cba = c * vv + b * v + a;

                    E2abci[thread][abc] = Z2[thread][acb] + Z2[thread][bac] + Z2[thread][cba];
                }
            }
        }
        double dijk = F[i] + F[j] + F[k];
        int64_t ijkfac = (2 - ((i == j) + (j == k) + (i == k)));
        // separate out these bits to save v^3 storage
        double tripval = 0.0;
        for (int64_t a = 0; a < v; a++) {
            double dijka = dijk - F[a + o];
            for (int64_t b = 0; b <= a; b++) {
                double dijkab = dijka - F[b + o];
                for (int64_t c = 0; c <= b; c++) {
                    int64_t abc = a * vv + b * v + c;
                    int64_t bca = b * vv + c * v + a;
                    int64_t cab = c * vv + a * v + b;
                    int64_t acb = a * vv + c * v + b;
                    int64_t bac = b * vv + a * v + c;
                    int64_t cba = c * vv + b * v + a;
                    double dum = Z[thread][abc] * Z2[thread][abc] + Z[thread][acb] * Z2[thread][acb] +
                                 Z[thread][bac] * Z2[thread][bac] + Z[thread][bca] * Z2[thread][bca] +
                                 Z[thread][cab] * Z2[thread][cab] + Z[thread][cba] * Z2[thread][cba];

                    dum = (E2abci[thread][abc]) * ((Z[thread][abc] + Z[thread][bca] + Z[thread][cab]) * -2.0 +
                                                   (Z[thread][acb] + Z[thread][bac] + Z[thread][cba])) +
                          3.0 * dum;
                    double denom = dijkab - F[c + o];
                    tripval += dum / denom;
                }
            }
        }
        etrip[thread] += tripval * ijkfac;
        // the second bit
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                for (int64_t c = 0; c < v; c++) {
                    int64_t abc = a * vv + b * v + c;
                    int64_t bca = b * vv + c * v + a;
                    int64_t cab = c * vv + a * v + b;

                    E2abci[thread][abc] = Z2[thread][abc] + Z2[thread][bca] + Z2[thread][cab];
                }
            }
        }
        tripval = 0.0;
        for (int64_t a = 0; a < v; a++) {
            double dijka = dijk - F[a + o];
            for (int64_t b = 0; b <= a; b++) {
                double dijkab = dijka - F[b + o];
                for (int64_t c = 0; c <= b; c++) {
                    int64_t abc = a * vv + b * v + c;
                    int64_t bca = b * vv + c * v + a;
                    int64_t cab = c * vv + a * v + b;
                    int64_t acb = a * vv + c * v + b;
                    int64_t bac = b * vv + a * v + c;
                    int64_t cba = c * vv + b * v + a;

                    double dum = (E2abci[thread][abc]) * (Z[thread][abc] + Z[thread][bca] + Z[thread][cab] +
                                                          (Z[thread][acb] + Z[thread][bac] + Z[thread][cba]) * -2.0);

                    double denom = dijkab - F[c + o];
                    tripval += dum / denom;
                }
            }
        }
        etrip[thread] += tripval * ijkfac;
        // print out update
        if (thread == 0) {
            int print = 0;
            stop = std::time(nullptr);
            if ((double)ind / nijk >= 0.1 && !pct10) {
                pct10 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.2 && !pct20) {
                pct20 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.3 && !pct30) {
                pct30 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.4 && !pct40) {
                pct40 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.5 && !pct50) {
                pct50 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.6 && !pct60) {
                pct60 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.7 && !pct70) {
                pct70 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.8 && !pct80) {
                pct80 = 1;
                print = 1;
            } else if ((double)ind / nijk >= 0.9 && !pct90) {
                pct90 = 1;
                print = 1;
            }
            if (print) {
                outfile->Printf("              %3.1lf  %8d s\n", 100.0 * ind / nijk, (int)stop - (int)start);
            }
        }
        mypsio->close(PSIF_DCC_ABCI, 1);
        mypsio.reset();
    }
    }

    double myet = 0.0;
    for (int i = 0; i < nthreads; i++) myet += etrip[i];

    // ccsd(t) or qcisd(t)
    if (ccmethod <= 1) {
        et = myet;
        outfile->Printf("\n");
        outfile->Printf("        (T) energy   %s                   %20.12lf\n", space, et);
        outfile->Printf("\n");
        outfile->Printf("        %s(T) correlation energy       %20.12lf\n", name, eccsd + et);
        outfile->Printf("      * %s(T) total energy             %20.12lf\n", name, eccsd + et + escf);
        outfile->Printf("\n");
    } else {
        emp4_t = myet;
        outfile->Printf("\n");
        outfile->Printf("        MP4(T) correlation energy:         %20.12lf\n", emp4_t);
        outfile->Printf("\n");
        outfile->Printf("        MP4(SDTQ) correlation energy:      %20.12lf\n",
                        emp2 + emp3 + emp4_sd + emp4_q + emp4_t);
        outfile->Printf("      * MP4(SDTQ) total energy:            %20.12lf\n",
                        emp2 + emp3 + emp4_sd + emp4_q + emp4_t + escf);
        outfile->Printf("\n");
    }

    // free memory:
    free(E2ijak);
    free(tempt);
    for (int i = 0; i < nthreads; i++) {
        free(E2abci[i]);
        free(Z[i]);
        free(Z2[i]);
    }
    free(Z);
    free(Z2);
    free(E2abci);
    free(etrip);
    delete[] name;
    delete[] space;

    return Success;
}

/*===================================================================
  Disk-free, virtual-tiled, L2-cache-resident exact DF-CCSD(T)
===================================================================*/
PsiReturnType DFCoupledCluster::df_triples() {
    outfile->Printf("\n");
    outfile->Printf("        *******************************************************\n");
    outfile->Printf("        *                                                     *\n");
    outfile->Printf("        *                   CCSD(T) (tiled)                   *\n");
    outfile->Printf("        *                                                     *\n");
    outfile->Printf("        *******************************************************\n");
    outfile->Printf("\n");

    const long int o = ndoccact;
    const long int v = nvirt_no;
    const long int oo = o * o;
    const long int ov = o * v;
    const long int vv = v * v;
    const long int vtri = v * (v + 1) / 2;

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    // 1. Virtual tiling setup (default Bv = 24, overrideable via -DPSI4_TRIPLES_BV=<N> for AVX-512/Zen4/ARM64 tuning)
#ifndef PSI4_TRIPLES_BV
#define PSI4_TRIPLES_BV 24
#endif
    const long int Bv = std::min<long int>(v, static_cast<long int>(PSI4_TRIPLES_BV));
    std::vector<long int> blk_off;
    for (long int a = 0; a < v; a += Bv) blk_off.push_back(a);
    blk_off.push_back(v);
    const long int nblk = static_cast<long int>(blk_off.size()) - 1;

    std::vector<size_t> panel_off(static_cast<size_t>(nblk) * nblk);
    {
        size_t cur = 0;
        for (long int X = 0; X < nblk; ++X) {
            const long int bX = blk_off[X + 1] - blk_off[X];
            for (long int Y = 0; Y < nblk; ++Y) {
                const long int bY = blk_off[Y + 1] - blk_off[Y];
                panel_off[X * nblk + Y] = cur;
                cur += static_cast<size_t>(bX) * bY;
            }
        }
    }

    // 2. Prepare T2 layouts:
    //    T2_ijab[(i*o + j)*vv + a*v + b] = t_{ij}^{ab}
    //    T_occ_blk[(i*vv + panel_off[X*nblk+Y])*o + (xl*bY + yl)*o + m] = t_{im}^{xy}
    std::vector<double> T2_ijab(static_cast<size_t>(oo) * vv);
    std::vector<double> T_occ_blk(static_cast<size_t>(oo) * vv);
#pragma omp parallel for schedule(static)
    for (long int i = 0; i < o; ++i) {
        for (long int j = 0; j < o; ++j) {
            double *dst = T2_ijab.data() + (i * o + j) * vv;
            for (long int a = 0; a < v; ++a) {
                for (long int b = 0; b < v; ++b) {
                    dst[a * v + b] = tb[(a * v + b) * oo + i * o + j];
                }
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (long int i = 0; i < o; ++i) {
        for (long int X = 0; X < nblk; ++X) {
            const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
            for (long int Y = 0; Y < nblk; ++Y) {
                const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                double *dst = T_occ_blk.data() + (static_cast<size_t>(i) * vv + panel_off[X * nblk + Y]) * o;
                for (long int xl = 0; xl < bX; ++xl) {
                    for (long int yl = 0; yl < bY; ++yl) {
                        const double *src = tb + ((x0 + xl) * v + (y0 + yl)) * oo + i * o;
                        std::memcpy(dst + (xl * bY + yl) * o, src, o * sizeof(double));
                    }
                }
            }
        }
    }

    // 3. Build I_jk[j, k, m, z] = (jm | kz) directly from B0_oo_ and Qov (zero disk I/O)
    std::vector<double> I_jk(static_cast<size_t>(oo) * ov);
    {
        std::vector<double> tmp_ooov(static_cast<size_t>(oo) * ov, 0.0);
        C_DGEMM('t', 'n', oo, ov, nQ, 1.0, B0_oo_.data(), oo, Qov, ov, 0.0, tmp_ooov.data(), ov);
#pragma omp parallel for schedule(static)
        for (long int j = 0; j < o; ++j) {
            for (long int k = 0; k < o; ++k) {
                double *dst = I_jk.data() + (j * o + k) * ov;
                for (long int m = 0; m < o; ++m) {
                    std::memcpy(dst + m * v, tmp_ooov.data() + (j * o + m) * ov + k * v, v * sizeof(double));
                }
            }
        }
    }

    // 4. Pre-sort (ia|jb) into J_ijab[(i*o + j)*vv + a*v + b] and t1 into t1_ov[i*v + a]
    //    so every lookup in the innermost c-loop is 100% unit-stride contiguous!
    std::vector<double> J_ijab(static_cast<size_t>(oo) * vv);
    {
        std::vector<double> iajb_local;
        const double *iajb_ptr = nullptr;
        if (e2iajb_in_core_ && !E2iajb_buf_.empty()) {
            iajb_ptr = E2iajb_buf_.data();
        } else {
            iajb_local.assign(static_cast<size_t>(ov) * ov, 0.0);
            C_DSYRK('U', 'T', ov, nQ, 1.0, Qov, ov, 0.0, iajb_local.data(), ov);
#pragma omp parallel for schedule(static)
            for (long int p = 0; p < ov; ++p) {
                for (long int q = p + 1; q < ov; ++q) {
                    iajb_local[q * ov + p] = iajb_local[p * ov + q];
                }
            }
            iajb_ptr = iajb_local.data();
        }
#pragma omp parallel for schedule(static)
        for (long int i = 0; i < o; ++i) {
            for (long int j = 0; j < o; ++j) {
                double *dst = J_ijab.data() + (i * o + j) * vv;
                for (long int a = 0; a < v; ++a) {
                    std::memcpy(dst + a * v, iajb_ptr + (i * v + a) * ov + j * v, v * sizeof(double));
                }
            }
        }
    }
    std::vector<double> t1_ov(static_cast<size_t>(o) * v);
    for (long int i = 0; i < o; ++i) {
        for (long int a = 0; a < v; ++a) {
            t1_ov[i * v + a] = t1[a * o + i];
        }
    }

    // 5. Pack symmetric B0_vv_sym(nQ, vtri) once for 2x faster J_i formation
    std::vector<double> B0_vv_sym(static_cast<size_t>(nQ) * vtri);
#pragma omp parallel for schedule(static)
    for (long int q = 0; q < nQ; ++q) {
        const double *src = B0_vv_.data() + static_cast<size_t>(q) * vv;
        double *dst = B0_vv_sym.data() + static_cast<size_t>(q) * vtri;
        for (long int b = 0; b < v; ++b) {
            std::memcpy(dst + b * (b + 1) / 2, src + b * v, (b + 1) * sizeof(double));
        }
    }

    // Pre-extract B_ov_i[i](v, nQ) for fast J_i GEMM
    std::vector<double> B_ov_i(static_cast<size_t>(o) * v * nQ);
#pragma omp parallel for schedule(static)
    for (long int i = 0; i < o; ++i) {
        double *dst_i = B_ov_i.data() + static_cast<size_t>(i) * v * nQ;
        for (long int a = 0; a < v; ++a) {
            double *dst_ia = dst_i + a * nQ;
            for (long int q = 0; q < nQ; ++q) {
                dst_ia[q] = Qov[(static_cast<size_t>(q) * o + i) * v + a];
            }
        }
    }

    // Helper: build J_i in block-panel layout directly into dst (size v^3)
    std::vector<double> Jt_buf(static_cast<size_t>(v) * vtri);
    auto build_J_slice = [&](long int i, double *dst) {
        // Jt_buf(a, b>=d) = sum_q B_ov_i[i](a, q) * B0_vv_sym(q, b>=d)
        C_DGEMM('n', 'n', v, vtri, nQ, 1.0, B_ov_i.data() + static_cast<size_t>(i) * v * nQ, nQ, B0_vv_sym.data(), vtri,
                0.0, Jt_buf.data(), vtri);
#pragma omp parallel for schedule(static)
        for (long int X = 0; X < nblk; ++X) {
            const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
            for (long int Y = 0; Y < nblk; ++Y) {
                const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                double *pan = dst + panel_off[X * nblk + Y] * v;
                for (long int xl = 0; xl < bX; ++xl) {
                    const double *jt_row = Jt_buf.data() + (x0 + xl) * vtri;
                    for (long int yl = 0; yl < bY; ++yl) {
                        const long int y = y0 + yl;
                        double *row_out = pan + (xl * bY + yl) * v;
                        // d <= y: contiguous copy from jt_row + y*(y+1)/2
                        std::memcpy(row_out, jt_row + y * (y + 1) / 2, (y + 1) * sizeof(double));
                        // d > y: jt_row[d*(d+1)/2 + y]
                        for (long int d = y + 1; d < v; ++d) {
                            row_out[d] = jt_row[d * (d + 1) / 2 + y];
                        }
                    }
                }
            }
        }
    };

    // 6. Decide shared J cache size (in-core all o slices vs super-blocked occupied batches)
    const size_t slice_bytes = static_cast<size_t>(vv) * v * sizeof(double);
    const size_t fixed_bytes =
        (3UL * static_cast<size_t>(oo) * vv + static_cast<size_t>(oo) * ov + static_cast<size_t>(nQ) * (vtri + ov + vv) +
         static_cast<size_t>(v) * vtri) *
        sizeof(double);
    const size_t avail_bytes =
        (static_cast<size_t>(memory) > fixed_bytes) ? (static_cast<size_t>(memory) - fixed_bytes) : (4UL * slice_bytes);
    long int max_cached_slices = static_cast<long int>((0.70 * static_cast<double>(avail_bytes)) / std::max<size_t>(1UL, slice_bytes));
    max_cached_slices = std::max<long int>(std::min<long int>(o, 3L), std::min<long int>(o, max_cached_slices));
    const bool all_J_incore = (max_cached_slices >= o);
    const long int Bo = all_J_incore ? o : std::max<long int>(1L, max_cached_slices / 3L);

    outfile->Printf("        num_threads:              %9i\n", nthreads);
    outfile->Printf("        virtual tile size:        %9li (%li blocks)\n", Bv, nblk);
    outfile->Printf("        J(ia|bc) mode:            %s (Bo = %li / %li, %.2lf GiB)\n",
                    all_J_incore ? "in-core shared" : "super-blocked on-the-fly", Bo, o,
                    static_cast<double>((all_J_incore ? o : std::min<long int>(o, 3L * Bo)) * slice_bytes) /
                        (1024.0 * 1024.0 * 1024.0));
    outfile->Printf("\n");

    // Precompute virtual block orbits A >= B >= C
    struct VOrbit {
        long int A, B, C;
    };
    std::vector<VOrbit> vorbits;
    for (long int A = 0; A < nblk; ++A) {
        for (long int B = 0; B <= A; ++B) {
            for (long int C = 0; C <= B; ++C) {
                vorbits.push_back({A, B, C});
            }
        }
    }
    const long int nvorb = static_cast<long int>(vorbits.size());

    // Thread-local scratch allocated INSIDE #pragma omp parallel for NUMA locality
    const size_t blk3 = static_cast<size_t>(Bv) * Bv * Bv;
    const double *F = eps;
    const long int vvv = vv * v;

    // Build block W_{ijk}(X, Y, Z) directly from block-panel J_i, J_j, J_k and T2
    auto compute_W_block = [&](long int i, long int j, long int k, const double *Ji, const double *Jj, const double *Jk,
                               long int X, long int Y, long int Z, double *Wout, double *Ptmp) {
        const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
        const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
        const long int z0 = blk_off[Z], bZ = blk_off[Z + 1] - z0;

        const double *Ti_occ = T_occ_blk.data() + static_cast<size_t>(i) * vv * o;
        const double *Tj_occ = T_occ_blk.data() + static_cast<size_t>(j) * vv * o;
        const double *Tk_occ = T_occ_blk.data() + static_cast<size_t>(k) * vv * o;

        const double *T_ij = T2_ijab.data() + (i * o + j) * vv;
        const double *T_ji = T2_ijab.data() + (j * o + i) * vv;
        const double *T_ik = T2_ijab.data() + (i * o + k) * vv;
        const double *T_ki = T2_ijab.data() + (k * o + i) * vv;
        const double *T_jk = T2_ijab.data() + (j * o + k) * vv;
        const double *T_kj = T2_ijab.data() + (k * o + j) * vv;

        const double *I_ij = I_jk.data() + (i * o + j) * ov;
        const double *I_ji = I_jk.data() + (j * o + i) * ov;
        const double *I_ik = I_jk.data() + (i * o + k) * ov;
        const double *I_ki = I_jk.data() + (k * o + i) * ov;
        const double *I_jk_p = I_jk.data() + (j * o + k) * ov;
        const double *I_kj = I_jk.data() + (k * o + j) * ov;

        // P1(x, y, z) = J_i(X, Y, :) * T_kj(Z, :)^T - T_i(X, Y, :) * I_jk(:, Z) -> direct into Wout
        C_DGEMM('n', 't', bX * bY, bZ, v, 1.0, const_cast<double *>(Ji + panel_off[X * nblk + Y] * v), v,
                const_cast<double *>(T_kj + z0 * v), v, 0.0, Wout, bZ);
        C_DGEMM('n', 'n', bX * bY, bZ, o, -1.0, const_cast<double *>(Ti_occ + panel_off[X * nblk + Y] * o), o,
                const_cast<double *>(I_jk_p + z0), v, 1.0, Wout, bZ);

        // P2(x, z, y) = J_i(X, Z, :) * T_jk(Y, :)^T - T_i(X, Z, :) * I_kj(:, Y)
        C_DGEMM('n', 't', bX * bZ, bY, v, 1.0, const_cast<double *>(Ji + panel_off[X * nblk + Z] * v), v,
                const_cast<double *>(T_jk + y0 * v), v, 0.0, Ptmp, bY);
        C_DGEMM('n', 'n', bX * bZ, bY, o, -1.0, const_cast<double *>(Ti_occ + panel_off[X * nblk + Z] * o), o,
                const_cast<double *>(I_kj + y0), v, 1.0, Ptmp, bY);
        for (long int xl = 0; xl < bX; ++xl) {
            double *w_x = Wout + xl * bY * bZ;
            const double *p_x = Ptmp + xl * bZ * bY;
            for (long int yl = 0; yl < bY; ++yl) {
                double *w_xy = w_x + yl * bZ;
                for (long int zl = 0; zl < bZ; ++zl) {
                    w_xy[zl] += p_x[zl * bY + yl];
                }
            }
        }

        // P3(y, x, z) = J_j(Y, X, :) * T_ki(Z, :)^T - T_j(Y, X, :) * I_ik(:, Z)
        C_DGEMM('n', 't', bY * bX, bZ, v, 1.0, const_cast<double *>(Jj + panel_off[Y * nblk + X] * v), v,
                const_cast<double *>(T_ki + z0 * v), v, 0.0, Ptmp, bZ);
        C_DGEMM('n', 'n', bY * bX, bZ, o, -1.0, const_cast<double *>(Tj_occ + panel_off[Y * nblk + X] * o), o,
                const_cast<double *>(I_ik + z0), v, 1.0, Ptmp, bZ);
        for (long int xl = 0; xl < bX; ++xl) {
            double *w_x = Wout + xl * bY * bZ;
            for (long int yl = 0; yl < bY; ++yl) {
                double *w_xy = w_x + yl * bZ;
                const double *p_yx = Ptmp + (yl * bX + xl) * bZ;
                for (long int zl = 0; zl < bZ; ++zl) {
                    w_xy[zl] += p_yx[zl];
                }
            }
        }

        // P4(y, z, x) = J_j(Y, Z, :) * T_ik(X, :)^T - T_j(Y, Z, :) * I_ki(:, X)
        C_DGEMM('n', 't', bY * bZ, bX, v, 1.0, const_cast<double *>(Jj + panel_off[Y * nblk + Z] * v), v,
                const_cast<double *>(T_ik + x0 * v), v, 0.0, Ptmp, bX);
        C_DGEMM('n', 'n', bY * bZ, bX, o, -1.0, const_cast<double *>(Tj_occ + panel_off[Y * nblk + Z] * o), o,
                const_cast<double *>(I_ki + x0), v, 1.0, Ptmp, bX);
        for (long int yl = 0; yl < bY; ++yl) {
            const double *p_y = Ptmp + yl * bZ * bX;
            for (long int zl = 0; zl < bZ; ++zl) {
                const double *p_yz = p_y + zl * bX;
                for (long int xl = 0; xl < bX; ++xl) {
                    Wout[(xl * bY + yl) * bZ + zl] += p_yz[xl];
                }
            }
        }

        // P5(z, x, y) = J_k(Z, X, :) * T_ji(Y, :)^T - T_k(Z, X, :) * I_ij(:, Y)
        C_DGEMM('n', 't', bZ * bX, bY, v, 1.0, const_cast<double *>(Jk + panel_off[Z * nblk + X] * v), v,
                const_cast<double *>(T_ji + y0 * v), v, 0.0, Ptmp, bY);
        C_DGEMM('n', 'n', bZ * bX, bY, o, -1.0, const_cast<double *>(Tk_occ + panel_off[Z * nblk + X] * o), o,
                const_cast<double *>(I_ij + y0), v, 1.0, Ptmp, bY);
        for (long int zl = 0; zl < bZ; ++zl) {
            const double *p_z = Ptmp + zl * bX * bY;
            for (long int xl = 0; xl < bX; ++xl) {
                double *w_x = Wout + xl * bY * bZ + zl;
                const double *p_zx = p_z + xl * bY;
                for (long int yl = 0; yl < bY; ++yl) {
                    w_x[yl * bZ] += p_zx[yl];
                }
            }
        }

        // P6(z, y, x) = J_k(Z, Y, :) * T_ij(X, :)^T - T_k(Z, Y, :) * I_ji(:, X)
        C_DGEMM('n', 't', bZ * bY, bX, v, 1.0, const_cast<double *>(Jk + panel_off[Z * nblk + Y] * v), v,
                const_cast<double *>(T_ij + x0 * v), v, 0.0, Ptmp, bX);
        C_DGEMM('n', 'n', bZ * bY, bX, o, -1.0, const_cast<double *>(Tk_occ + panel_off[Z * nblk + Y] * o), o,
                const_cast<double *>(I_ji + x0), v, 1.0, Ptmp, bX);
        for (long int zl = 0; zl < bZ; ++zl) {
            const double *p_z = Ptmp + zl * bY * bX;
            for (long int yl = 0; yl < bY; ++yl) {
                const double *p_zy = p_z + yl * bX;
                for (long int xl = 0; xl < bX; ++xl) {
                    Wout[(xl * bY + yl) * bZ + zl] += p_zy[xl];
                }
            }
        }
    };

    // Fused 6-block W_{ijk} builder for A > B > C, i > j > k: reads each J_m(U, V) panel ONCE
    // with a 2*bW-wide DGEMM (2x less DRAM traffic & 2x wider N = 48 AVX2 kernel!)
    auto compute_W6_fused = [&](long int i, long int j, long int k, const double *Ji, const double *Jj,
                                const double *Jk, long int A, long int B, long int C, double *W0, double *W1,
                                double *W2, double *W3, double *W4, double *W5, double *Tpack, double *Ipack,
                                double *Ppair) {
        const long int bA = blk_off[A + 1] - blk_off[A];
        const long int bB = blk_off[B + 1] - blk_off[B];
        const long int bC = blk_off[C + 1] - blk_off[C];
        const size_t n3 = static_cast<size_t>(bA) * bB * bC;
        std::memset(W0, 0, n3 * sizeof(double));
        std::memset(W1, 0, n3 * sizeof(double));
        std::memset(W2, 0, n3 * sizeof(double));
        std::memset(W3, 0, n3 * sizeof(double));
        std::memset(W4, 0, n3 * sizeof(double));
        std::memset(W5, 0, n3 * sizeof(double));

        const double *Ti_occ = T_occ_blk.data() + static_cast<size_t>(i) * vv * o;
        const double *Tj_occ = T_occ_blk.data() + static_cast<size_t>(j) * vv * o;
        const double *Tk_occ = T_occ_blk.data() + static_cast<size_t>(k) * vv * o;

        const double *T_ij = T2_ijab.data() + (i * o + j) * vv;
        const double *T_ji = T2_ijab.data() + (j * o + i) * vv;
        const double *T_ik = T2_ijab.data() + (i * o + k) * vv;
        const double *T_ki = T2_ijab.data() + (k * o + i) * vv;
        const double *T_jk = T2_ijab.data() + (j * o + k) * vv;
        const double *T_kj = T2_ijab.data() + (k * o + j) * vv;

        const double *I_ij = I_jk.data() + (i * o + j) * ov;
        const double *I_ji = I_jk.data() + (j * o + i) * ov;
        const double *I_ik = I_jk.data() + (i * o + k) * ov;
        const double *I_ki = I_jk.data() + (k * o + i) * ov;
        const double *I_jk_p = I_jk.data() + (j * o + k) * ov;
        const double *I_kj = I_jk.data() + (k * o + j) * ov;

        auto do_pair = [&](const double *Jm, const double *Tm, long int U, long int V, long int W, const double *T0,
                           const double *T1, const double *I0, const double *I1, double *Wa, double *Wb, int grp) {
            const long int bU = blk_off[U + 1] - blk_off[U];
            const long int bV = blk_off[V + 1] - blk_off[V];
            const long int w0 = blk_off[W], bW = blk_off[W + 1] - w0;
            const long int twoW = 2 * bW;
            std::memcpy(Tpack, T0 + w0 * v, static_cast<size_t>(bW) * v * sizeof(double));
            std::memcpy(Tpack + static_cast<size_t>(bW) * v, T1 + w0 * v, static_cast<size_t>(bW) * v * sizeof(double));
            for (long int m = 0; m < o; ++m) {
                std::memcpy(Ipack + m * twoW, I0 + m * v + w0, bW * sizeof(double));
                std::memcpy(Ipack + m * twoW + bW, I1 + m * v + w0, bW * sizeof(double));
            }
            const size_t pan = panel_off[U * nblk + V];
            C_DGEMM('n', 't', bU * bV, twoW, v, 1.0, const_cast<double *>(Jm + pan * v), v, Tpack, v, 0.0, Ppair, twoW);
            C_DGEMM('n', 'n', bU * bV, twoW, o, -1.0, const_cast<double *>(Tm + pan * o), o, Ipack, twoW, 1.0, Ppair,
                    twoW);

            if (grp == 0) {
                // Half 0: (u,v,w)->Wa[u,v,w]; Half 1: (u,v,w)->Wb[u,w,v]
                for (long int ul = 0; ul < bU; ++ul) {
                    double *wa_u = Wa + ul * bV * bW;
                    double *wb_u = Wb + ul * bW * bV;
                    for (long int vl = 0; vl < bV; ++vl) {
                        const double *p0 = Ppair + (ul * bV + vl) * twoW;
                        const double *p1 = p0 + bW;
                        double *wa_uv = wa_u + vl * bW;
                        for (long int wl = 0; wl < bW; ++wl) {
                            wa_uv[wl] += p0[wl];
                            wb_u[wl * bV + vl] += p1[wl];
                        }
                    }
                }
            } else if (grp == 1) {
                // Half 0: (u,v,w)->Wa[v,u,w]; Half 1: (u,v,w)->Wb[w,u,v]
                for (long int ul = 0; ul < bU; ++ul) {
                    for (long int vl = 0; vl < bV; ++vl) {
                        const double *p0 = Ppair + (ul * bV + vl) * twoW;
                        const double *p1 = p0 + bW;
                        double *wa_vu = Wa + (vl * bU + ul) * bW;
                        for (long int wl = 0; wl < bW; ++wl) {
                            wa_vu[wl] += p0[wl];
                            Wb[(wl * bU + ul) * bV + vl] += p1[wl];
                        }
                    }
                }
            } else {
                // Half 0: (u,v,w)->Wa[v,w,u]; Half 1: (u,v,w)->Wb[w,v,u]
                for (long int ul = 0; ul < bU; ++ul) {
                    for (long int vl = 0; vl < bV; ++vl) {
                        const double *p0 = Ppair + (ul * bV + vl) * twoW;
                        const double *p1 = p0 + bW;
                        double *wa_vu = Wa + vl * bW * bU + ul;
                        for (long int wl = 0; wl < bW; ++wl) {
                            wa_vu[wl * bU] += p0[wl];
                            Wb[(wl * bV + vl) * bU + ul] += p1[wl];
                        }
                    }
                }
            }
        };

        // Group 0: Ji
        do_pair(Ji, Ti_occ, A, B, C, T_kj, T_jk, I_jk_p, I_kj, W0, W3, 0);
        do_pair(Ji, Ti_occ, A, C, B, T_kj, T_jk, I_jk_p, I_kj, W3, W0, 0);
        do_pair(Ji, Ti_occ, B, C, A, T_kj, T_jk, I_jk_p, I_kj, W1, W4, 0);
        do_pair(Ji, Ti_occ, B, A, C, T_kj, T_jk, I_jk_p, I_kj, W4, W1, 0);
        do_pair(Ji, Ti_occ, C, A, B, T_kj, T_jk, I_jk_p, I_kj, W2, W5, 0);
        do_pair(Ji, Ti_occ, C, B, A, T_kj, T_jk, I_jk_p, I_kj, W5, W2, 0);
        // Group 1: Jj
        do_pair(Jj, Tj_occ, A, B, C, T_ki, T_ik, I_ik, I_ki, W4, W2, 1);
        do_pair(Jj, Tj_occ, A, C, B, T_ki, T_ik, I_ik, I_ki, W2, W4, 1);
        do_pair(Jj, Tj_occ, B, A, C, T_ki, T_ik, I_ik, I_ki, W0, W5, 1);
        do_pair(Jj, Tj_occ, B, C, A, T_ki, T_ik, I_ik, I_ki, W5, W0, 1);
        do_pair(Jj, Tj_occ, C, A, B, T_ki, T_ik, I_ik, I_ki, W3, W1, 1);
        do_pair(Jj, Tj_occ, C, B, A, T_ki, T_ik, I_ik, I_ki, W1, W3, 1);
        // Group 2: Jk
        do_pair(Jk, Tk_occ, A, B, C, T_ji, T_ij, I_ij, I_ji, W1, W5, 2);
        do_pair(Jk, Tk_occ, A, C, B, T_ji, T_ij, I_ij, I_ji, W5, W1, 2);
        do_pair(Jk, Tk_occ, B, A, C, T_ji, T_ij, I_ij, I_ji, W3, W2, 2);
        do_pair(Jk, Tk_occ, B, C, A, T_ji, T_ij, I_ij, I_ji, W2, W3, 2);
        do_pair(Jk, Tk_occ, C, A, B, T_ji, T_ij, I_ij, I_ji, W0, W4, 2);
        do_pair(Jk, Tk_occ, C, B, A, T_ji, T_ij, I_ij, I_ji, W4, W0, 2);
    };

    // Scatter a pair of P blocks (p0 -> Wa, p1 -> Wb) from (U, V, W) layout into canonical contiguous (al, bl, cl) layout.
    // perm_id: 0=(A,B,C), 1=(B,A,C), 2=(A,C,B), 3=(C,A,B), 4=(B,C,A), 5=(C,B,A)
    auto scatter_pair_canon = [&](const double *Pmat, long int ldP, long int off_r, long int bA, long int bB,
                                  long int bC, int perm_id, double *Wa, double *Wb, bool overwrite) {
        if (perm_id == 0) {
            for (long int al = 0; al < bA; ++al) {
                for (long int bl = 0; bl < bB; ++bl) {
                    const double *p0 = Pmat + (al * bB + bl) * ldP + off_r;
                    const double *p1 = p0 + bC;
                    double *wa = Wa + (al * bB + bl) * bC;
                    double *wb = Wb + (al * bB + bl) * bC;
                    if (overwrite) {
#pragma omp simd
                        for (long int cl = 0; cl < bC; ++cl) {
                            wa[cl] = p0[cl];
                            wb[cl] = p1[cl];
                        }
                    } else {
#pragma omp simd
                        for (long int cl = 0; cl < bC; ++cl) {
                            wa[cl] += p0[cl];
                            wb[cl] += p1[cl];
                        }
                    }
                }
            }
        } else if (perm_id == 1) {
            for (long int bl = 0; bl < bB; ++bl) {
                for (long int al = 0; al < bA; ++al) {
                    const double *p0 = Pmat + (bl * bA + al) * ldP + off_r;
                    const double *p1 = p0 + bC;
                    double *wa = Wa + (al * bB + bl) * bC;
                    double *wb = Wb + (al * bB + bl) * bC;
                    if (overwrite) {
#pragma omp simd
                        for (long int cl = 0; cl < bC; ++cl) {
                            wa[cl] = p0[cl];
                            wb[cl] = p1[cl];
                        }
                    } else {
#pragma omp simd
                        for (long int cl = 0; cl < bC; ++cl) {
                            wa[cl] += p0[cl];
                            wb[cl] += p1[cl];
                        }
                    }
                }
            }
        } else if (perm_id == 2) {
            for (long int al = 0; al < bA; ++al) {
                const double *Pa = Pmat + al * bC * ldP + off_r;
                double *wa_a = Wa + al * bB * bC;
                double *wb_a = Wb + al * bB * bC;
                for (long int bl0 = 0; bl0 < bB; bl0 += 8) {
                    const long int bl1 = std::min<long int>(bB, bl0 + 8);
                    for (long int cl0 = 0; cl0 < bC; cl0 += 8) {
                        const long int cl1 = std::min<long int>(bC, cl0 + 8);
                        for (long int bl = bl0; bl < bl1; ++bl) {
                            double *wa_ab = wa_a + bl * bC;
                            double *wb_ab = wb_a + bl * bC;
                            if (overwrite) {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pa + cl * ldP;
                                    wa_ab[cl] = p0[bl];
                                    wb_ab[cl] = p0[bB + bl];
                                }
                            } else {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pa + cl * ldP;
                                    wa_ab[cl] += p0[bl];
                                    wb_ab[cl] += p0[bB + bl];
                                }
                            }
                        }
                    }
                }
            }
        } else if (perm_id == 3) {
            const long int stride_c = bA * ldP;
            for (long int al = 0; al < bA; ++al) {
                const double *Pa = Pmat + al * ldP + off_r;
                double *wa_a = Wa + al * bB * bC;
                double *wb_a = Wb + al * bB * bC;
                for (long int bl0 = 0; bl0 < bB; bl0 += 8) {
                    const long int bl1 = std::min<long int>(bB, bl0 + 8);
                    for (long int cl0 = 0; cl0 < bC; cl0 += 8) {
                        const long int cl1 = std::min<long int>(bC, cl0 + 8);
                        for (long int bl = bl0; bl < bl1; ++bl) {
                            double *wa_ab = wa_a + bl * bC;
                            double *wb_ab = wb_a + bl * bC;
                            if (overwrite) {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pa + cl * stride_c;
                                    wa_ab[cl] = p0[bl];
                                    wb_ab[cl] = p0[bB + bl];
                                }
                            } else {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pa + cl * stride_c;
                                    wa_ab[cl] += p0[bl];
                                    wb_ab[cl] += p0[bB + bl];
                                }
                            }
                        }
                    }
                }
            }
        } else if (perm_id == 4) {
            for (long int bl = 0; bl < bB; ++bl) {
                const double *Pb = Pmat + bl * bC * ldP + off_r;
                for (long int al0 = 0; al0 < bA; al0 += 8) {
                    const long int al1 = std::min<long int>(bA, al0 + 8);
                    for (long int cl0 = 0; cl0 < bC; cl0 += 8) {
                        const long int cl1 = std::min<long int>(bC, cl0 + 8);
                        for (long int al = al0; al < al1; ++al) {
                            double *wa_ab = Wa + (al * bB + bl) * bC;
                            double *wb_ab = Wb + (al * bB + bl) * bC;
                            if (overwrite) {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pb + cl * ldP;
                                    wa_ab[cl] = p0[al];
                                    wb_ab[cl] = p0[bA + al];
                                }
                            } else {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pb + cl * ldP;
                                    wa_ab[cl] += p0[al];
                                    wb_ab[cl] += p0[bA + al];
                                }
                            }
                        }
                    }
                }
            }
        } else {
            const long int stride_c = bB * ldP;
            for (long int bl = 0; bl < bB; ++bl) {
                const double *Pb = Pmat + bl * ldP + off_r;
                for (long int al0 = 0; al0 < bA; al0 += 8) {
                    const long int al1 = std::min<long int>(bA, al0 + 8);
                    for (long int cl0 = 0; cl0 < bC; cl0 += 8) {
                        const long int cl1 = std::min<long int>(bC, cl0 + 8);
                        for (long int al = al0; al < al1; ++al) {
                            double *wa_ab = Wa + (al * bB + bl) * bC;
                            double *wb_ab = Wb + (al * bB + bl) * bC;
                            if (overwrite) {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pb + cl * stride_c;
                                    wa_ab[cl] = p0[al];
                                    wb_ab[cl] = p0[bA + al];
                                }
                            } else {
                                for (long int cl = cl0; cl < cl1; ++cl) {
                                    const double *p0 = Pb + cl * stride_c;
                                    wa_ab[cl] += p0[al];
                                    wb_ab[cl] += p0[bA + al];
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    // 1x3 k-batched canonical-(al,bl,cl) W_{ijk} builder for vcase 0:(A>B>C), 1:(A==B>C), 2:(A>B==C)
    auto compute_W6_kbatch = [&](long int i, long int j, const long int *ks, int nk, const double *Ji, const double *Jj,
                                 const std::vector<const double *> &J_ptrs, long int A, long int B, long int C,
                                 int vcase, double *W_kb[4][6], double *Tpack_k, double *Ipack_k, double *Ppair_k) {
        const long int bA = blk_off[A + 1] - blk_off[A];
        const long int bB = blk_off[B + 1] - blk_off[B];
        const long int bC = blk_off[C + 1] - blk_off[C];

        const double *Ti_occ = T_occ_blk.data() + static_cast<size_t>(i) * vv * o;
        const double *Tj_occ = T_occ_blk.data() + static_cast<size_t>(j) * vv * o;
        const double *T_ij = T2_ijab.data() + (i * o + j) * vv;
        const double *T_ji = T2_ijab.data() + (j * o + i) * vv;
        const double *I_ij = I_jk.data() + (i * o + j) * ov;
        const double *I_ji = I_jk.data() + (j * o + i) * ov;

        auto pack_shared_W = [&](long int other_occ, long int W) {
            const long int w0 = blk_off[W], bW = blk_off[W + 1] - w0;
            const long int totW = 2 * nk * bW;
            for (int r = 0; r < nk; ++r) {
                const long int kr = ks[r];
                const double *T0 = T2_ijab.data() + (kr * o + other_occ) * vv;
                const double *T1 = T2_ijab.data() + (other_occ * o + kr) * vv;
                const double *I0 = I_jk.data() + (other_occ * o + kr) * ov;
                const double *I1 = I_jk.data() + (kr * o + other_occ) * ov;
                std::memcpy(Tpack_k + static_cast<size_t>(2 * r) * bW * v, T0 + w0 * v,
                            static_cast<size_t>(bW) * v * sizeof(double));
                std::memcpy(Tpack_k + static_cast<size_t>(2 * r + 1) * bW * v, T1 + w0 * v,
                            static_cast<size_t>(bW) * v * sizeof(double));
                for (long int m = 0; m < o; ++m) {
                    std::memcpy(Ipack_k + m * totW + (2 * r) * bW, I0 + m * v + w0, bW * sizeof(double));
                    std::memcpy(Ipack_k + m * totW + (2 * r + 1) * bW, I1 + m * v + w0, bW * sizeof(double));
                }
            }
        };
        auto gemm_shared = [&](const double *Jm, const double *Tm, long int U, long int V, long int W) -> long int {
            const long int bU = blk_off[U + 1] - blk_off[U];
            const long int bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W];
            const long int totW = 2 * nk * bW;
            const size_t pan = panel_off[U * nblk + V];
            C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jm + pan * v), v, Tpack_k, v, 0.0, Ppair_k,
                    totW);
            C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tm + pan * o), o, Ipack_k, totW, 1.0,
                    Ppair_k, totW);
            return totW;
        };
        auto scat_k = [&](long int totW, long int bW, int wa, int wb, int perm, bool ovw) {
            for (int r = 0; r < nk; ++r) {
                scatter_pair_canon(Ppair_k, totW, 2 * r * bW, bA, bB, bC, perm, W_kb[r][wa], W_kb[r][wb], ovw);
            }
        };

        auto pack_jk_W = [&](long int W) {
            const long int w0 = blk_off[W], bW = blk_off[W + 1] - w0;
            const long int twoW = 2 * bW;
            std::memcpy(Tpack_k, T_ji + w0 * v, static_cast<size_t>(bW) * v * sizeof(double));
            std::memcpy(Tpack_k + static_cast<size_t>(bW) * v, T_ij + w0 * v,
                        static_cast<size_t>(bW) * v * sizeof(double));
            for (long int m = 0; m < o; ++m) {
                std::memcpy(Ipack_k + m * twoW, I_ij + m * v + w0, bW * sizeof(double));
                std::memcpy(Ipack_k + m * twoW + bW, I_ji + m * v + w0, bW * sizeof(double));
            }
        };
        auto run_jk1 = [&](long int U, long int V, long int W, int wa, int wb, int perm) {
            const long int bU = blk_off[U + 1] - blk_off[U], bV = blk_off[V + 1] - blk_off[V];
            const long int twoW = 2 * (blk_off[W + 1] - blk_off[W]);
            const size_t pan = panel_off[U * nblk + V];
            for (int r = 0; r < nk; ++r) {
                const long int kr = ks[r];
                C_DGEMM('n', 't', bU * bV, twoW, v, 1.0, const_cast<double *>(J_ptrs[kr] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, twoW);
                C_DGEMM('n', 'n', bU * bV, twoW, o, -1.0,
                        const_cast<double *>(T_occ_blk.data() + (static_cast<size_t>(kr) * vv + pan) * o), o, Ipack_k,
                        twoW, 1.0, Ppair_k, twoW);
                scatter_pair_canon(Ppair_k, twoW, 0, bA, bB, bC, perm, W_kb[r][wa], W_kb[r][wb], false);
            }
        };
        auto run_jk2 = [&](long int U, long int V, long int W, int wa1, int wb1, int p1, int wa2, int wb2, int p2) {
            const long int bU = blk_off[U + 1] - blk_off[U], bV = blk_off[V + 1] - blk_off[V];
            const long int twoW = 2 * (blk_off[W + 1] - blk_off[W]);
            const size_t pan = panel_off[U * nblk + V];
            for (int r = 0; r < nk; ++r) {
                const long int kr = ks[r];
                C_DGEMM('n', 't', bU * bV, twoW, v, 1.0, const_cast<double *>(J_ptrs[kr] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, twoW);
                C_DGEMM('n', 'n', bU * bV, twoW, o, -1.0,
                        const_cast<double *>(T_occ_blk.data() + (static_cast<size_t>(kr) * vv + pan) * o), o, Ipack_k,
                        twoW, 1.0, Ppair_k, twoW);
                scatter_pair_canon(Ppair_k, twoW, 0, bA, bB, bC, p1, W_kb[r][wa1], W_kb[r][wb1], false);
                scatter_pair_canon(Ppair_k, twoW, 0, bA, bB, bC, p2, W_kb[r][wa2], W_kb[r][wb2], false);
            }
        };

        if (vcase == 0) {
            pack_shared_W(j, C);
            long int tW = gemm_shared(Ji, Ti_occ, A, B, C); scat_k(tW, bC, 0, 3, 0, true);
            tW = gemm_shared(Ji, Ti_occ, B, A, C); scat_k(tW, bC, 4, 1, 1, true);
            pack_shared_W(j, B);
            tW = gemm_shared(Ji, Ti_occ, C, A, B); scat_k(tW, bB, 2, 5, 3, true);
            tW = gemm_shared(Ji, Ti_occ, A, C, B); scat_k(tW, bB, 3, 0, 2, false);
            pack_shared_W(j, A);
            tW = gemm_shared(Ji, Ti_occ, B, C, A); scat_k(tW, bA, 1, 4, 4, false);
            tW = gemm_shared(Ji, Ti_occ, C, B, A); scat_k(tW, bA, 5, 2, 5, false);

            pack_shared_W(i, C);
            tW = gemm_shared(Jj, Tj_occ, A, B, C); scat_k(tW, bC, 4, 2, 0, false);
            tW = gemm_shared(Jj, Tj_occ, B, A, C); scat_k(tW, bC, 0, 5, 1, false);
            pack_shared_W(i, B);
            tW = gemm_shared(Jj, Tj_occ, A, C, B); scat_k(tW, bB, 2, 4, 2, false);
            tW = gemm_shared(Jj, Tj_occ, C, A, B); scat_k(tW, bB, 3, 1, 3, false);
            pack_shared_W(i, A);
            tW = gemm_shared(Jj, Tj_occ, B, C, A); scat_k(tW, bA, 5, 0, 4, false);
            tW = gemm_shared(Jj, Tj_occ, C, B, A); scat_k(tW, bA, 1, 3, 5, false);

            pack_jk_W(C); run_jk1(A, B, C, 1, 5, 0); run_jk1(B, A, C, 3, 2, 1);
            pack_jk_W(B); run_jk1(A, C, B, 5, 1, 2); run_jk1(C, A, B, 0, 4, 3);
            pack_jk_W(A); run_jk1(B, C, A, 2, 3, 4); run_jk1(C, B, A, 4, 0, 5);
        } else if (vcase == 1) {
            pack_shared_W(j, C);
            long int tW = gemm_shared(Ji, Ti_occ, A, A, C);
            scat_k(tW, bC, 0, 3, 0, true); scat_k(tW, bC, 4, 1, 1, true);
            pack_shared_W(j, A);
            tW = gemm_shared(Ji, Ti_occ, C, A, A);
            scat_k(tW, bA, 2, 5, 3, true); scat_k(tW, bA, 5, 2, 5, false);
            tW = gemm_shared(Ji, Ti_occ, A, C, A);
            scat_k(tW, bA, 3, 0, 2, false); scat_k(tW, bA, 1, 4, 4, false);

            pack_shared_W(i, C);
            tW = gemm_shared(Jj, Tj_occ, A, A, C);
            scat_k(tW, bC, 4, 2, 0, false); scat_k(tW, bC, 0, 5, 1, false);
            pack_shared_W(i, A);
            tW = gemm_shared(Jj, Tj_occ, A, C, A);
            scat_k(tW, bA, 2, 4, 2, false); scat_k(tW, bA, 5, 0, 4, false);
            tW = gemm_shared(Jj, Tj_occ, C, A, A);
            scat_k(tW, bA, 3, 1, 3, false); scat_k(tW, bA, 1, 3, 5, false);

            pack_jk_W(C); run_jk2(A, A, C, 1, 5, 0, 3, 2, 1);
            pack_jk_W(A); run_jk2(A, C, A, 5, 1, 2, 2, 3, 4); run_jk2(C, A, A, 0, 4, 3, 4, 0, 5);
        } else {
            pack_shared_W(j, B);
            long int tW = gemm_shared(Ji, Ti_occ, A, B, B);
            scat_k(tW, bB, 0, 3, 0, true); scat_k(tW, bB, 3, 0, 2, false);
            tW = gemm_shared(Ji, Ti_occ, B, A, B);
            scat_k(tW, bB, 4, 1, 1, true); scat_k(tW, bB, 2, 5, 3, true);
            pack_shared_W(j, A);
            tW = gemm_shared(Ji, Ti_occ, B, B, A);
            scat_k(tW, bA, 1, 4, 4, false); scat_k(tW, bA, 5, 2, 5, false);

            pack_shared_W(i, B);
            tW = gemm_shared(Jj, Tj_occ, A, B, B);
            scat_k(tW, bB, 4, 2, 0, false); scat_k(tW, bB, 2, 4, 2, false);
            tW = gemm_shared(Jj, Tj_occ, B, A, B);
            scat_k(tW, bB, 0, 5, 1, false); scat_k(tW, bB, 3, 1, 3, false);
            pack_shared_W(i, A);
            tW = gemm_shared(Jj, Tj_occ, B, B, A);
            scat_k(tW, bA, 5, 0, 4, false); scat_k(tW, bA, 1, 3, 5, false);

            pack_jk_W(B); run_jk2(A, B, B, 1, 5, 0, 5, 1, 2); run_jk2(B, A, B, 3, 2, 1, 0, 4, 3);
            pack_jk_W(A); run_jk2(B, B, A, 2, 3, 4, 4, 0, 5);
        }
    };

    // 2x2 (j,k)-batched canonical-(al,bl,cl) W_{ijk} builder for vcase 0:(A>B>C), 1:(A==B>C), 2:(A>B==C)
    auto compute_W6_jk2x2 = [&](long int i, const long int js[2], const long int ks[2], const double *Ji,
                                const std::vector<const double *> &J_ptrs, long int A, long int B, long int C,
                                int vcase, double *W_kb[4][6], double *Tpack_k, double *Ipack_k, double *Ppair_k) {
        const long int bA = blk_off[A + 1] - blk_off[A];
        const long int bB = blk_off[B + 1] - blk_off[B];
        const long int bC = blk_off[C + 1] - blk_off[C];

        const double *Ti_occ = T_occ_blk.data() + static_cast<size_t>(i) * vv * o;
        const double *Jj[2] = {J_ptrs[js[0]], J_ptrs[js[1]]};
        const double *Tj_occ[2] = {T_occ_blk.data() + static_cast<size_t>(js[0]) * vv * o,
                                   T_occ_blk.data() + static_cast<size_t>(js[1]) * vv * o};
        const double *Jk[2] = {J_ptrs[ks[0]], J_ptrs[ks[1]]};
        const double *Tk_occ[2] = {T_occ_blk.data() + static_cast<size_t>(ks[0]) * vv * o,
                                   T_occ_blk.data() + static_cast<size_t>(ks[1]) * vv * o};

        auto pack_ji_W = [&](long int W) {
            const long int w0 = blk_off[W], bW = blk_off[W + 1] - w0;
            const long int totW = 8 * bW;
            for (int rj = 0; rj < 2; ++rj) {
                const long int jr = js[rj];
                for (int rk = 0; rk < 2; ++rk) {
                    const int slot = rj * 2 + rk;
                    const long int kr = ks[rk];
                    const double *T0 = T2_ijab.data() + (kr * o + jr) * vv;
                    const double *T1 = T2_ijab.data() + (jr * o + kr) * vv;
                    const double *I0 = I_jk.data() + (jr * o + kr) * ov;
                    const double *I1 = I_jk.data() + (kr * o + jr) * ov;
                    std::memcpy(Tpack_k + static_cast<size_t>(2 * slot) * bW * v, T0 + w0 * v,
                                static_cast<size_t>(bW) * v * sizeof(double));
                    std::memcpy(Tpack_k + static_cast<size_t>(2 * slot + 1) * bW * v, T1 + w0 * v,
                                static_cast<size_t>(bW) * v * sizeof(double));
                    for (long int m = 0; m < o; ++m) {
                        std::memcpy(Ipack_k + m * totW + (2 * slot) * bW, I0 + m * v + w0, bW * sizeof(double));
                        std::memcpy(Ipack_k + m * totW + (2 * slot + 1) * bW, I1 + m * v + w0, bW * sizeof(double));
                    }
                }
            }
        };
        auto gemm_ji = [&](long int U, long int V, long int W) -> long int {
            const long int bU = blk_off[U + 1] - blk_off[U], bV = blk_off[V + 1] - blk_off[V];
            const long int totW = 8 * (blk_off[W + 1] - blk_off[W]);
            const size_t pan = panel_off[U * nblk + V];
            C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Ji + pan * v), v, Tpack_k, v, 0.0, Ppair_k,
                    totW);
            C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Ti_occ + pan * o), o, Ipack_k, totW, 1.0,
                    Ppair_k, totW);
            return totW;
        };
        auto scat_ji = [&](long int totW, long int bW, int wa, int wb, int perm, bool ovw) {
            for (int slot = 0; slot < 4; ++slot) {
                scatter_pair_canon(Ppair_k, totW, 2 * slot * bW, bA, bB, bC, perm, W_kb[slot][wa], W_kb[slot][wb], ovw);
            }
        };

        auto pack_jj_W = [&](long int W) {
            const long int w0 = blk_off[W], bW = blk_off[W + 1] - w0;
            const long int totW = 4 * bW;
            for (int rk = 0; rk < 2; ++rk) {
                const long int kr = ks[rk];
                const double *T0 = T2_ijab.data() + (kr * o + i) * vv;
                const double *T1 = T2_ijab.data() + (i * o + kr) * vv;
                const double *I0 = I_jk.data() + (i * o + kr) * ov;
                const double *I1 = I_jk.data() + (kr * o + i) * ov;
                std::memcpy(Tpack_k + static_cast<size_t>(2 * rk) * bW * v, T0 + w0 * v,
                            static_cast<size_t>(bW) * v * sizeof(double));
                std::memcpy(Tpack_k + static_cast<size_t>(2 * rk + 1) * bW * v, T1 + w0 * v,
                            static_cast<size_t>(bW) * v * sizeof(double));
                for (long int m = 0; m < o; ++m) {
                    std::memcpy(Ipack_k + m * totW + (2 * rk) * bW, I0 + m * v + w0, bW * sizeof(double));
                    std::memcpy(Ipack_k + m * totW + (2 * rk + 1) * bW, I1 + m * v + w0, bW * sizeof(double));
                }
            }
        };
        auto run_jj1 = [&](long int U, long int V, long int W, int wa, int wb, int perm) {
            const long int bU = blk_off[U + 1] - blk_off[U], bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W], totW = 4 * bW;
            const size_t pan = panel_off[U * nblk + V];
            for (int rj = 0; rj < 2; ++rj) {
                C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jj[rj] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, totW);
                C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tj_occ[rj] + pan * o), o, Ipack_k, totW,
                        1.0, Ppair_k, totW);
                for (int rk = 0; rk < 2; ++rk) {
                    scatter_pair_canon(Ppair_k, totW, 2 * rk * bW, bA, bB, bC, perm, W_kb[rj * 2 + rk][wa],
                                       W_kb[rj * 2 + rk][wb], false);
                }
            }
        };
        auto run_jj2 = [&](long int U, long int V, long int W, int wa1, int wb1, int p1, int wa2, int wb2, int p2) {
            const long int bU = blk_off[U + 1] - blk_off[U], bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W], totW = 4 * bW;
            const size_t pan = panel_off[U * nblk + V];
            for (int rj = 0; rj < 2; ++rj) {
                C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jj[rj] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, totW);
                C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tj_occ[rj] + pan * o), o, Ipack_k, totW,
                        1.0, Ppair_k, totW);
                for (int rk = 0; rk < 2; ++rk) {
                    scatter_pair_canon(Ppair_k, totW, 2 * rk * bW, bA, bB, bC, p1, W_kb[rj * 2 + rk][wa1],
                                       W_kb[rj * 2 + rk][wb1], false);
                    scatter_pair_canon(Ppair_k, totW, 2 * rk * bW, bA, bB, bC, p2, W_kb[rj * 2 + rk][wa2],
                                       W_kb[rj * 2 + rk][wb2], false);
                }
            }
        };

        auto pack_jk_W = [&](long int W) {
            const long int w0 = blk_off[W], bW = blk_off[W + 1] - w0;
            const long int totW = 4 * bW;
            for (int rj = 0; rj < 2; ++rj) {
                const long int jr = js[rj];
                const double *T0 = T2_ijab.data() + (jr * o + i) * vv;
                const double *T1 = T2_ijab.data() + (i * o + jr) * vv;
                const double *I0 = I_jk.data() + (i * o + jr) * ov;
                const double *I1 = I_jk.data() + (jr * o + i) * ov;
                std::memcpy(Tpack_k + static_cast<size_t>(2 * rj) * bW * v, T0 + w0 * v,
                            static_cast<size_t>(bW) * v * sizeof(double));
                std::memcpy(Tpack_k + static_cast<size_t>(2 * rj + 1) * bW * v, T1 + w0 * v,
                            static_cast<size_t>(bW) * v * sizeof(double));
                for (long int m = 0; m < o; ++m) {
                    std::memcpy(Ipack_k + m * totW + (2 * rj) * bW, I0 + m * v + w0, bW * sizeof(double));
                    std::memcpy(Ipack_k + m * totW + (2 * rj + 1) * bW, I1 + m * v + w0, bW * sizeof(double));
                }
            }
        };
        auto run_jk1 = [&](long int U, long int V, long int W, int wa, int wb, int perm) {
            const long int bU = blk_off[U + 1] - blk_off[U], bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W], totW = 4 * bW;
            const size_t pan = panel_off[U * nblk + V];
            for (int rk = 0; rk < 2; ++rk) {
                C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jk[rk] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, totW);
                C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tk_occ[rk] + pan * o), o, Ipack_k, totW,
                        1.0, Ppair_k, totW);
                for (int rj = 0; rj < 2; ++rj) {
                    scatter_pair_canon(Ppair_k, totW, 2 * rj * bW, bA, bB, bC, perm, W_kb[rj * 2 + rk][wa],
                                       W_kb[rj * 2 + rk][wb], false);
                }
            }
        };
        auto run_jk2 = [&](long int U, long int V, long int W, int wa1, int wb1, int p1, int wa2, int wb2, int p2) {
            const long int bU = blk_off[U + 1] - blk_off[U], bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W], totW = 4 * bW;
            const size_t pan = panel_off[U * nblk + V];
            for (int rk = 0; rk < 2; ++rk) {
                C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jk[rk] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, totW);
                C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tk_occ[rk] + pan * o), o, Ipack_k, totW,
                        1.0, Ppair_k, totW);
                for (int rj = 0; rj < 2; ++rj) {
                    scatter_pair_canon(Ppair_k, totW, 2 * rj * bW, bA, bB, bC, p1, W_kb[rj * 2 + rk][wa1],
                                       W_kb[rj * 2 + rk][wb1], false);
                    scatter_pair_canon(Ppair_k, totW, 2 * rj * bW, bA, bB, bC, p2, W_kb[rj * 2 + rk][wa2],
                                       W_kb[rj * 2 + rk][wb2], false);
                }
            }
        };

        if (vcase == 0) {
            pack_ji_W(C);
            long int tW = gemm_ji(A, B, C); scat_ji(tW, bC, 0, 3, 0, true);
            tW = gemm_ji(B, A, C); scat_ji(tW, bC, 4, 1, 1, true);
            pack_ji_W(B);
            tW = gemm_ji(C, A, B); scat_ji(tW, bB, 2, 5, 3, true);
            tW = gemm_ji(A, C, B); scat_ji(tW, bB, 3, 0, 2, false);
            pack_ji_W(A);
            tW = gemm_ji(B, C, A); scat_ji(tW, bA, 1, 4, 4, false);
            tW = gemm_ji(C, B, A); scat_ji(tW, bA, 5, 2, 5, false);

            pack_jj_W(C); run_jj1(A, B, C, 4, 2, 0); run_jj1(B, A, C, 0, 5, 1);
            pack_jj_W(B); run_jj1(A, C, B, 2, 4, 2); run_jj1(C, A, B, 3, 1, 3);
            pack_jj_W(A); run_jj1(B, C, A, 5, 0, 4); run_jj1(C, B, A, 1, 3, 5);

            pack_jk_W(C); run_jk1(A, B, C, 1, 5, 0); run_jk1(B, A, C, 3, 2, 1);
            pack_jk_W(B); run_jk1(A, C, B, 5, 1, 2); run_jk1(C, A, B, 0, 4, 3);
            pack_jk_W(A); run_jk1(B, C, A, 2, 3, 4); run_jk1(C, B, A, 4, 0, 5);
        } else if (vcase == 1) {
            pack_ji_W(C);
            long int tW = gemm_ji(A, A, C);
            scat_ji(tW, bC, 0, 3, 0, true); scat_ji(tW, bC, 4, 1, 1, true);
            pack_ji_W(A);
            tW = gemm_ji(C, A, A);
            scat_ji(tW, bA, 2, 5, 3, true); scat_ji(tW, bA, 5, 2, 5, false);
            tW = gemm_ji(A, C, A);
            scat_ji(tW, bA, 3, 0, 2, false); scat_ji(tW, bA, 1, 4, 4, false);

            pack_jj_W(C); run_jj2(A, A, C, 4, 2, 0, 0, 5, 1);
            pack_jj_W(A); run_jj2(A, C, A, 2, 4, 2, 5, 0, 4); run_jj2(C, A, A, 3, 1, 3, 1, 3, 5);

            pack_jk_W(C); run_jk2(A, A, C, 1, 5, 0, 3, 2, 1);
            pack_jk_W(A); run_jk2(A, C, A, 5, 1, 2, 2, 3, 4); run_jk2(C, A, A, 0, 4, 3, 4, 0, 5);
        } else {
            pack_ji_W(B);
            long int tW = gemm_ji(A, B, B);
            scat_ji(tW, bB, 0, 3, 0, true); scat_ji(tW, bB, 3, 0, 2, false);
            tW = gemm_ji(B, A, B);
            scat_ji(tW, bB, 4, 1, 1, true); scat_ji(tW, bB, 2, 5, 3, true);
            pack_ji_W(A);
            tW = gemm_ji(B, B, A);
            scat_ji(tW, bA, 1, 4, 4, false); scat_ji(tW, bA, 5, 2, 5, false);

            pack_jj_W(B); run_jj2(A, B, B, 4, 2, 0, 2, 4, 2); run_jj2(B, A, B, 0, 5, 1, 3, 1, 3);
            pack_jj_W(A); run_jj2(B, B, A, 5, 0, 4, 1, 3, 5);

            pack_jk_W(B); run_jk2(A, B, B, 1, 5, 0, 5, 1, 2); run_jk2(B, A, B, 3, 2, 1, 0, 4, 3);
            pack_jk_W(A); run_jk2(B, B, A, 2, 3, 4, 4, 0, 5);
        }
    };

    // Process a list of (i, j, k) triples using pointers to cached J slices
    auto process_triples_batch = [&](const std::vector<std::array<long int, 3>> &ijk_list,
                                     const std::vector<const double *> &J_ptrs) -> double {
        struct OccBatch {
            long int i;
            int nj, nk;
            long int js[2];
            long int ks[3];
        };
        std::vector<OccBatch> batches;
        std::vector<std::vector<std::pair<long int, std::vector<long int>>>> strict_by_i(o);
        for (const auto &t : ijk_list) {
            const long int i = t[0], j = t[1], k = t[2];
            if (i > j && j > k) {
                auto &vec = strict_by_i[i];
                if (vec.empty() || vec.back().first != j) vec.push_back({j, {}});
                vec.back().second.push_back(k);
            } else {
                batches.push_back(OccBatch{i, 1, 1, {j, 0}, {k, 0, 0}});
            }
        }
        for (long int i = 0; i < o; ++i) {
            auto &jlist = strict_by_i[i];
            size_t jp = 0;
            while (jp + 1 < jlist.size()) {
                const long int j0 = jlist[jp].first;
                const long int j1 = jlist[jp + 1].first;
                const auto &k0v = jlist[jp].second;
                const auto &k1v = jlist[jp + 1].second;
                std::vector<long int> common, rem0, rem1;
                size_t p0 = 0, p1 = 0;
                while (p0 < k0v.size() && p1 < k1v.size()) {
                    if (k0v[p0] == k1v[p1]) {
                        common.push_back(k0v[p0]);
                        ++p0;
                        ++p1;
                    } else if (k0v[p0] < k1v[p1]) {
                        rem0.push_back(k0v[p0++]);
                    } else {
                        rem1.push_back(k1v[p1++]);
                    }
                }
                while (p0 < k0v.size()) rem0.push_back(k0v[p0++]);
                while (p1 < k1v.size()) rem1.push_back(k1v[p1++]);
                if (common.size() >= 2) {
                    size_t cp = 0;
                    for (; cp + 1 < common.size(); cp += 2) {
                        batches.push_back(OccBatch{i, 2, 2, {j0, j1}, {common[cp], common[cp + 1], 0}});
                    }
                    if (cp < common.size()) {
                        rem0.push_back(common[cp]);
                        rem1.push_back(common[cp]);
                    }
                    for (size_t r = 0; r < rem0.size(); r += 3) {
                        OccBatch b{i, 1, 0, {j0, 0}, {0, 0, 0}};
                        for (size_t c = 0; c < 3 && r + c < rem0.size(); ++c) b.ks[b.nk++] = rem0[r + c];
                        batches.push_back(b);
                    }
                    for (size_t r = 0; r < rem1.size(); r += 3) {
                        OccBatch b{i, 1, 0, {j1, 0}, {0, 0, 0}};
                        for (size_t c = 0; c < 3 && r + c < rem1.size(); ++c) b.ks[b.nk++] = rem1[r + c];
                        batches.push_back(b);
                    }
                    jp += 2;
                } else {
                    for (size_t r = 0; r < k0v.size(); r += 3) {
                        OccBatch b{i, 1, 0, {j0, 0}, {0, 0, 0}};
                        for (size_t c = 0; c < 3 && r + c < k0v.size(); ++c) b.ks[b.nk++] = k0v[r + c];
                        batches.push_back(b);
                    }
                    jp += 1;
                }
            }
            if (jp < jlist.size()) {
                const long int j0 = jlist[jp].first;
                const auto &k0v = jlist[jp].second;
                for (size_t r = 0; r < k0v.size(); r += 3) {
                    OccBatch b{i, 1, 0, {j0, 0}, {0, 0, 0}};
                    for (size_t c = 0; c < 3 && r + c < k0v.size(); ++c) b.ks[b.nk++] = k0v[r + c];
                    batches.push_back(b);
                }
            }
        }
        std::stable_sort(batches.begin(), batches.end(),
                         [](const OccBatch &a, const OccBatch &b) { return (a.nj * a.nk) > (b.nj * b.nk); });
        const long int nkb = static_cast<long int>(batches.size());
        const long int ntasks = nkb * nvorb;
        double batch_et = 0.0;

        {
        ScopedBlasSingleThread blas_guard;
#pragma omp parallel num_threads(nthreads) reduction(+ : batch_et)
        {
#ifdef USING_LAPACK_MKL
            mkl_set_num_threads_local(1);
#endif
            std::vector<double> W_storage(static_cast<size_t>(4 * 6) * blk3);
            double *W_kb[4][6];
            for (int r = 0; r < 4; ++r) {
                for (int s = 0; s < 6; ++s) W_kb[r][s] = W_storage.data() + static_cast<size_t>(r * 6 + s) * blk3;
            }
            std::vector<double> Ptmp_buf(blk3);
            std::vector<double> Tpack_buf(static_cast<size_t>(8 * Bv) * v);
            std::vector<double> Ipack_buf(static_cast<size_t>(o) * 8 * Bv);
            std::vector<double> Ppair_buf(8 * blk3);
            double *W0 = W_kb[0][0];
            double *W1 = W_kb[0][1];
            double *W2 = W_kb[0][2];
            double *W3 = W_kb[0][3];
            double *W4 = W_kb[0][4];
            double *W5 = W_kb[0][5];
            double *Ptmp = Ptmp_buf.data();

#pragma omp for schedule(guided)
            for (long int tidx = 0; tidx < ntasks; ++tidx) {
                const long int kb_id = tidx / nvorb;
                const long int orb_id = tidx % nvorb;
                const OccBatch &kb = batches[kb_id];
                const long int i = kb.i;
                const long int A = vorbits[orb_id].A;
                const long int B = vorbits[orb_id].B;
                const long int C = vorbits[orb_id].C;

                const double *Ji = J_ptrs[i];
                const long int a0 = blk_off[A], bA = blk_off[A + 1] - a0;
                const long int b0 = blk_off[B], bB = blk_off[B + 1] - b0;
                const long int c0 = blk_off[C], bC = blk_off[C + 1] - c0;
                const double *t1i = t1_ov.data() + i * v;
                const double *Fc = F + o + c0;

                const int vcase = (A > B && B > C) ? 0 : ((A == B && B > C) ? 1 : ((A > B && B == C) ? 2 : 3));
                if (vcase <= 2 && (kb.nj > 1 || kb.nk > 1)) {
                    int nslots = 0;
                    long int slot_j[4], slot_k[4];
                    if (kb.nj == 2) {
                        compute_W6_jk2x2(i, kb.js, kb.ks, Ji, J_ptrs, A, B, C, vcase, W_kb, Tpack_buf.data(),
                                         Ipack_buf.data(), Ppair_buf.data());
                        nslots = 4;
                        slot_j[0] = kb.js[0]; slot_k[0] = kb.ks[0];
                        slot_j[1] = kb.js[0]; slot_k[1] = kb.ks[1];
                        slot_j[2] = kb.js[1]; slot_k[2] = kb.ks[0];
                        slot_j[3] = kb.js[1]; slot_k[3] = kb.ks[1];
                    } else {
                        compute_W6_kbatch(i, kb.js[0], kb.ks, kb.nk, Ji, J_ptrs[kb.js[0]], J_ptrs, A, B, C, vcase, W_kb,
                                          Tpack_buf.data(), Ipack_buf.data(), Ppair_buf.data());
                        nslots = kb.nk;
                        for (int r = 0; r < kb.nk; ++r) {
                            slot_j[r] = kb.js[0];
                            slot_k[r] = kb.ks[r];
                        }
                    }
                    const double *t1i_c = t1i + c0;
                    for (int r = 0; r < nslots; ++r) {
                        const long int j = slot_j[r];
                        const long int k = slot_k[r];
                        const double dijk = F[i] + F[j] + F[k];
                        const double *t1j = t1_ov.data() + j * v;
                        const double *t1k = t1_ov.data() + k * v;
                        const double *Jij = J_ijab.data() + (i * o + j) * vv;
                        const double *Jji = J_ijab.data() + (j * o + i) * vv;
                        const double *Jik = J_ijab.data() + (i * o + k) * vv;
                        const double *Jki = J_ijab.data() + (k * o + i) * vv;
                        const double *Jjk = J_ijab.data() + (j * o + k) * vv;
                        const double *Jkj = J_ijab.data() + (k * o + j) * vv;
                        const double *t1j_c = t1j + c0, *t1k_c = t1k + c0;
                        const double *W0r = W_kb[r][0], *W1r = W_kb[r][1], *W2r = W_kb[r][2];
                        const double *W3r = W_kb[r][3], *W4r = W_kb[r][4], *W5r = W_kb[r][5];
                        double loc_e = 0.0;
                        for (long int al = 0; al < bA; ++al) {
                            const long int a = a0 + al;
                            const double dijka = dijk - F[a + o];
                            const double tai = t1i[a], taj = t1j[a], tak = t1k[a];
                            const double *jjk_a = Jjk + a * v + c0, *jkj_a = Jkj + a * v + c0;
                            const double *jik_a = Jik + a * v + c0, *jki_a = Jki + a * v + c0;
                            const double *jij_a = Jij + a * v + c0, *jji_a = Jji + a * v + c0;
                            const long int b_end = (vcase == 1) ? (al + 1) : bB;
                            for (long int bl = 0; bl < b_end; ++bl) {
                                const long int b = b0 + bl;
                                const double dijkab = dijka - F[b + o];
                                const double w_ab = (vcase == 1 && al == bl) ? 0.5 : 1.0;
                                const double tbi = t1i[b], tbj = t1j[b], tbk = t1k[b];
                                const double Jij_ab = Jij[a * v + b], Jij_ba = Jij[b * v + a];
                                const double Jik_ab = Jik[a * v + b], Jik_ba = Jik[b * v + a];
                                const double Jjk_ab = Jjk[a * v + b], Jjk_ba = Jjk[b * v + a];
                                const double *jjk_b = Jjk + b * v + c0, *jkj_b = Jkj + b * v + c0;
                                const double *jik_b = Jik + b * v + c0, *jki_b = Jki + b * v + c0;
                                const double *jij_b = Jij + b * v + c0, *jji_b = Jji + b * v + c0;
                                const long int ab_off = (al * bB + bl) * bC;
                                const double *w0_ab = W0r + ab_off;
                                const double *w1_ab = W1r + ab_off;
                                const double *w2_ab = W2r + ab_off;
                                const double *w3_ab = W3r + ab_off;
                                const double *w4_ab = W4r + ab_off;
                                const double *w5_ab = W5r + ab_off;
                                const long int c_end = (vcase == 2) ? (bl + 1) : bC;
                                double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                                for (long int cl = 0; cl < c_end; ++cl) {
                                    const double tci = t1i_c[cl], tcj = t1j_c[cl], tck = t1k_c[cl];
                                    const double w1 = w0_ab[cl], w2 = w1_ab[cl], w3 = w2_ab[cl];
                                    const double w4 = w3_ab[cl], w5 = w4_ab[cl], w6 = w5_ab[cl];
                                    const double v1 = w1 + tai * jjk_b[cl] + tbj * jik_a[cl] + tck * Jij_ab;
                                    const double v2 = w2 + tbi * jkj_a[cl] + tcj * Jik_ba + tak * jij_b[cl];
                                    const double v3 = w3 + tci * Jjk_ab + taj * jki_b[cl] + tbk * jji_a[cl];
                                    const double v4 = w4 + tai * jkj_b[cl] + tcj * Jik_ab + tbk * jij_a[cl];
                                    const double v5 = w5 + tbi * jjk_a[cl] + taj * jik_b[cl] + tck * Jij_ba;
                                    const double v6 = w6 + tci * Jjk_ba + tbj * jki_a[cl] + tak * jji_b[cl];
                                    const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                                    const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                                    const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                                    const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                                    const double w_bc = (vcase == 2 && cl == bl) ? 0.5 : 1.0;
                                    row_e += w_bc * (num / (dijkab - Fc[cl]));
                                }
                                loc_e += w_ab * row_e;
                            }
                        }
                        batch_et += loc_e * 2.0;
                    }
                    continue;
                }

                for (int r_j = 0; r_j < kb.nj; ++r_j) {
                    const long int j = kb.js[r_j];
                    const double *Jj = J_ptrs[j];
                    const double *t1j = t1_ov.data() + j * v;
                    const double *Jij = J_ijab.data() + (i * o + j) * vv;
                    const double *Jji = J_ijab.data() + (j * o + i) * vv;
                for (int r_k = 0; r_k < kb.nk; ++r_k) {
                    const long int k = kb.ks[r_k];
                    const double *Jk = J_ptrs[k];
                    const double dijk = F[i] + F[j] + F[k];
                    const double ijk_fac = (i == j || j == k) ? 1.0 : 2.0;
                    const double *t1k = t1_ov.data() + k * v;
                    const double *Jik = J_ijab.data() + (i * o + k) * vv;
                    const double *Jki = J_ijab.data() + (k * o + i) * vv;
                    const double *Jjk = J_ijab.data() + (j * o + k) * vv;
                    const double *Jkj = J_ijab.data() + (k * o + j) * vv;
                    double loc_e = 0.0;

            if (A > B && B > C) {
                if (i == j) {
                    compute_W_block(i, j, k, Ji, Jj, Jk, A, B, C, W0, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, A, C, B, W3, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, B, C, A, W1, Ptmp);
                    const double *t1i_c = t1i + c0;
                    const double *t1k_c = t1k + c0;
                    for (long int al = 0; al < bA; ++al) {
                        const long int a = a0 + al;
                        const double dijka = dijk - F[a + o];
                        const double tai = t1i[a], tak = t1k[a];
                        const double *jik_a = Jik + a * v + c0;
                        const double *jki_a = Jki + a * v + c0;
                        const double *jij_a = Jij + a * v + c0;
                        for (long int bl = 0; bl < bB; ++bl) {
                            const long int b = b0 + bl;
                            const double dijkab = dijka - F[b + o];
                            const double tbi = t1i[b], tbk = t1k[b];
                            const double Jij_ab = Jij[a * v + b];
                            const double *jjk_b = Jjk + b * v + c0;
                            const double *jkj_b = Jkj + b * v + c0;
                            const double *jij_b = Jij + b * v + c0;
                            const double *w0_ab = W0 + (al * bB + bl) * bC;
                            const double *w3_a = W3 + al * bC * bB + bl;
                            const double *w1_b = W1 + bl * bC * bA + al;
                            for (long int cl = 0; cl < bC; ++cl) {
                                const double tci = t1i_c[cl], tck = t1k_c[cl];
                                const double w1 = w0_ab[cl];
                                const double w4 = w3_a[cl * bB];
                                const double w2 = w1_b[cl * bA];
                                const double v1 = w1 + tai * jjk_b[cl] + tbi * jik_a[cl] + tck * Jij_ab;
                                const double v4 = w4 + tai * jkj_b[cl] + tci * Jik[a * v + b] + tbk * jij_a[cl];
                                const double v2 = w2 + tbi * jki_a[cl] + tci * Jik[b * v + a] + tak * jij_b[cl];
                                const double num = 6.0 * (w1 * v1 + w2 * v2 + w4 * v4) -
                                                   2.0 * (w1 + w2 + w4) * (v1 + v2 + v4);
                                loc_e += num / (dijkab - Fc[cl]);
                            }
                        }
                    }
                } else if (j == k) {
                    compute_W_block(i, j, k, Ji, Jj, Jk, A, B, C, W0, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, B, A, C, W4, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, C, A, B, W2, Ptmp);
                    const double *t1i_c = t1i + c0;
                    const double *t1j_c = t1j + c0;
                    for (long int al = 0; al < bA; ++al) {
                        const long int a = a0 + al;
                        const double dijka = dijk - F[a + o];
                        const double tai = t1i[a], taj = t1j[a];
                        const double *jik_a = Jik + a * v + c0;
                        const double *jjk_a = Jjk + a * v + c0;
                        for (long int bl = 0; bl < bB; ++bl) {
                            const long int b = b0 + bl;
                            const double dijkab = dijka - F[b + o];
                            const double tbi = t1i[b], tbj = t1j[b];
                            const double Jij_ab = Jij[a * v + b];
                            const double Jij_ba = Jij[b * v + a];
                            const double Jjk_ab = Jjk[a * v + b];
                            const double *jjk_b = Jjk + b * v + c0;
                            const double *jik_b = Jik + b * v + c0;
                            const double *jki_b = Jki + b * v + c0;
                            const double *jji_a = Jji + a * v + c0;
                            const double *w0_ab = W0 + (al * bB + bl) * bC;
                            const double *w4_ba = W4 + (bl * bA + al) * bC;
                            const double *w2_ab = W2 + al * bB + bl;
                            for (long int cl = 0; cl < bC; ++cl) {
                                const double tci = t1i_c[cl], tcj = t1j_c[cl];
                                const double w1 = w0_ab[cl];
                                const double w5 = w4_ba[cl];
                                const double w3 = w2_ab[cl * bA * bB];
                                const double v1 = w1 + tai * jjk_b[cl] + tbj * jik_a[cl] + tcj * Jij_ab;
                                const double v5 = w5 + tbi * jjk_a[cl] + taj * jik_b[cl] + tcj * Jij_ba;
                                const double v3 = w3 + tci * Jjk_ab + taj * jki_b[cl] + tbj * jji_a[cl];
                                const double num = 6.0 * (w1 * v1 + w5 * v5 + w3 * v3) -
                                                   2.0 * (w1 + w5 + w3) * (v1 + v5 + v3);
                                loc_e += num / (dijkab - Fc[cl]);
                            }
                        }
                    }
                } else {
                    // General i > j > k, A > B > C: fused 6-block build (reads each J panel ONCE!)
                    compute_W6_fused(i, j, k, Ji, Jj, Jk, A, B, C, W0, W1, W2, W3, W4, W5, Tpack_buf.data(),
                                     Ipack_buf.data(), Ppair_buf.data());
                    const double *t1i_c = t1i + c0;
                    const double *t1j_c = t1j + c0;
                    const double *t1k_c = t1k + c0;
                    for (long int al = 0; al < bA; ++al) {
                        const long int a = a0 + al;
                        const double dijka = dijk - F[a + o];
                        const double tai = t1i[a], taj = t1j[a], tak = t1k[a];
                        const double *jjk_a = Jjk + a * v + c0;
                        const double *jkj_a = Jkj + a * v + c0;
                        const double *jik_a = Jik + a * v + c0;
                        const double *jki_a = Jki + a * v + c0;
                        const double *jij_a = Jij + a * v + c0;
                        const double *jji_a = Jji + a * v + c0;
                        for (long int bl = 0; bl < bB; ++bl) {
                            const long int b = b0 + bl;
                            const double dijkab = dijka - F[b + o];
                            const double tbi = t1i[b], tbj = t1j[b], tbk = t1k[b];
                            const double Jij_ab = Jij[a * v + b], Jij_ba = Jij[b * v + a];
                            const double Jik_ab = Jik[a * v + b], Jik_ba = Jik[b * v + a];
                            const double Jjk_ab = Jjk[a * v + b], Jjk_ba = Jjk[b * v + a];
                            const double *jjk_b = Jjk + b * v + c0;
                            const double *jkj_b = Jkj + b * v + c0;
                            const double *jik_b = Jik + b * v + c0;
                            const double *jki_b = Jki + b * v + c0;
                            const double *jij_b = Jij + b * v + c0;
                            const double *jji_b = Jji + b * v + c0;
                            const double *w0_ab = W0 + (al * bB + bl) * bC;
                            const double *w4_ba = W4 + (bl * bA + al) * bC;
                            const double *w1_b = W1 + bl * bC * bA + al;
                            const double *w2_ab = W2 + al * bB + bl;
                            const double *w3_a = W3 + al * bC * bB + bl;
                            const double *w5_ba = W5 + bl * bA + al;
                            for (long int cl = 0; cl < bC; ++cl) {
                                const double tci = t1i_c[cl], tcj = t1j_c[cl], tck = t1k_c[cl];
                                const double w1 = w0_ab[cl];
                                const double w2 = w1_b[cl * bA];
                                const double w3 = w2_ab[cl * bA * bB];
                                const double w4 = w3_a[cl * bB];
                                const double w5 = w4_ba[cl];
                                const double w6 = w5_ba[cl * bB * bA];

                                const double v1 = w1 + tai * jjk_b[cl] + tbj * jik_a[cl] + tck * Jij_ab;
                                const double v2 = w2 + tbi * jkj_a[cl] + tcj * Jik_ba + tak * jij_b[cl];
                                const double v3 = w3 + tci * Jjk_ab + taj * jki_b[cl] + tbk * jji_a[cl];
                                const double v4 = w4 + tai * jkj_b[cl] + tcj * Jik_ab + tbk * jij_a[cl];
                                const double v5 = w5 + tbi * jjk_a[cl] + taj * jik_b[cl] + tck * Jij_ba;
                                const double v6 = w6 + tci * Jjk_ba + tbj * jki_a[cl] + tak * jji_b[cl];

                                const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                                const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                                const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                                const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                                loc_e += num / (dijkab - Fc[cl]);
                            }
                        }
                    }
                }
            } else if (A == B && B > C) {
                compute_W_block(i, j, k, Ji, Jj, Jk, A, A, C, W0, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, A, C, A, W1, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, C, A, A, W2, Ptmp);
                const double *t1i_c = t1i + c0;
                const double *t1j_c = t1j + c0;
                const double *t1k_c = t1k + c0;
                for (long int al = 0; al < bA; ++al) {
                    const long int a = a0 + al;
                    const double dijka = dijk - F[a + o];
                    const double tai = t1i[a], taj = t1j[a], tak = t1k[a];
                    const double *jjk_a = Jjk + a * v + c0;
                    const double *jkj_a = Jkj + a * v + c0;
                    const double *jik_a = Jik + a * v + c0;
                    const double *jki_a = Jki + a * v + c0;
                    const double *jij_a = Jij + a * v + c0;
                    const double *jji_a = Jji + a * v + c0;
                    for (long int bl = 0; bl <= al; ++bl) {
                        const long int b = b0 + bl;
                        const double dijkab = dijka - F[b + o];
                        const double w_ab = (al == bl) ? 0.5 : 1.0;
                        const double tbi = t1i[b], tbj = t1j[b], tbk = t1k[b];
                        const double Jij_ab = Jij[a * v + b], Jij_ba = Jij[b * v + a];
                        const double Jik_ab = Jik[a * v + b], Jik_ba = Jik[b * v + a];
                        const double Jjk_ab = Jjk[a * v + b], Jjk_ba = Jjk[b * v + a];
                        const double *jjk_b = Jjk + b * v + c0;
                        const double *jkj_b = Jkj + b * v + c0;
                        const double *jik_b = Jik + b * v + c0;
                        const double *jki_b = Jki + b * v + c0;
                        const double *jij_b = Jij + b * v + c0;
                        const double *jji_b = Jji + b * v + c0;
                        const double *w0_ab = W0 + (al * bA + bl) * bC;
                        const double *w0_ba = W0 + (bl * bA + al) * bC;
                        for (long int cl = 0; cl < bC; ++cl) {
                            const double tci = t1i_c[cl], tcj = t1j_c[cl], tck = t1k_c[cl];
                            const double w1 = w0_ab[cl];
                            const double w2 = W1[(bl * bC + cl) * bA + al];
                            const double w3 = W2[(cl * bA + al) * bA + bl];
                            const double w4 = W1[(al * bC + cl) * bA + bl];
                            const double w5 = w0_ba[cl];
                            const double w6 = W2[(cl * bA + bl) * bA + al];

                            const double v1 = w1 + tai * jjk_b[cl] + tbj * jik_a[cl] + tck * Jij_ab;
                            const double v2 = w2 + tbi * jkj_a[cl] + tcj * Jik_ba + tak * jij_b[cl];
                            const double v3 = w3 + tci * Jjk_ab + taj * jki_b[cl] + tbk * jji_a[cl];
                            const double v4 = w4 + tai * jkj_b[cl] + tcj * Jik_ab + tbk * jij_a[cl];
                            const double v5 = w5 + tbi * jjk_a[cl] + taj * jik_b[cl] + tck * Jij_ba;
                            const double v6 = w6 + tci * Jjk_ba + tbj * jki_a[cl] + tak * jji_b[cl];

                            const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                            const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                            const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                            const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                            loc_e += w_ab * num / (dijkab - Fc[cl]);
                        }
                    }
                }
            } else if (A > B && B == C) {
                compute_W_block(i, j, k, Ji, Jj, Jk, A, B, B, W0, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, B, A, B, W1, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, B, B, A, W2, Ptmp);
                const double *t1i_c = t1i + c0;
                const double *t1j_c = t1j + c0;
                const double *t1k_c = t1k + c0;
                for (long int al = 0; al < bA; ++al) {
                    const long int a = a0 + al;
                    const double dijka = dijk - F[a + o];
                    const double tai = t1i[a], taj = t1j[a], tak = t1k[a];
                    const double *jjk_a = Jjk + a * v + c0;
                    const double *jkj_a = Jkj + a * v + c0;
                    const double *jik_a = Jik + a * v + c0;
                    const double *jki_a = Jki + a * v + c0;
                    const double *jij_a = Jij + a * v + c0;
                    const double *jji_a = Jji + a * v + c0;
                    for (long int bl = 0; bl < bB; ++bl) {
                        const long int b = b0 + bl;
                        const double dijkab = dijka - F[b + o];
                        const double tbi = t1i[b], tbj = t1j[b], tbk = t1k[b];
                        const double Jij_ab = Jij[a * v + b], Jij_ba = Jij[b * v + a];
                        const double Jik_ab = Jik[a * v + b], Jik_ba = Jik[b * v + a];
                        const double Jjk_ab = Jjk[a * v + b], Jjk_ba = Jjk[b * v + a];
                        const double *jjk_b = Jjk + b * v + c0;
                        const double *jkj_b = Jkj + b * v + c0;
                        const double *jik_b = Jik + b * v + c0;
                        const double *jki_b = Jki + b * v + c0;
                        const double *jij_b = Jij + b * v + c0;
                        const double *jji_b = Jji + b * v + c0;
                        const double *w0_ab = W0 + (al * bB + bl) * bB;
                        const double *w1_ba = W1 + (bl * bA + al) * bB;
                        for (long int cl = 0; cl <= bl; ++cl) {
                            const double w_bc = (bl == cl) ? 0.5 : 1.0;
                            const double tci = t1i_c[cl], tcj = t1j_c[cl], tck = t1k_c[cl];
                            const double w1 = w0_ab[cl];
                            const double w2 = W2[(bl * bB + cl) * bA + al];
                            const double w3 = W1[(cl * bA + al) * bB + bl];
                            const double w4 = W0[(al * bB + cl) * bB + bl];
                            const double w5 = w1_ba[cl];
                            const double w6 = W2[(cl * bB + bl) * bA + al];

                            const double v1 = w1 + tai * jjk_b[cl] + tbj * jik_a[cl] + tck * Jij_ab;
                            const double v2 = w2 + tbi * jkj_a[cl] + tcj * Jik_ba + tak * jij_b[cl];
                            const double v3 = w3 + tci * Jjk_ab + taj * jki_b[cl] + tbk * jji_a[cl];
                            const double v4 = w4 + tai * jkj_b[cl] + tcj * Jik_ab + tbk * jij_a[cl];
                            const double v5 = w5 + tbi * jjk_a[cl] + taj * jik_b[cl] + tck * Jij_ba;
                            const double v6 = w6 + tci * Jjk_ba + tbj * jki_a[cl] + tak * jji_b[cl];

                            const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                            const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                            const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                            const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                            loc_e += w_bc * num / (dijkab - Fc[cl]);
                        }
                    }
                }
            } else {
                compute_W_block(i, j, k, Ji, Jj, Jk, A, A, A, W0, Ptmp);
                const double *t1i_c = t1i + c0;
                const double *t1j_c = t1j + c0;
                const double *t1k_c = t1k + c0;
                for (long int al = 0; al < bA; ++al) {
                    const long int a = a0 + al;
                    const double dijka = dijk - F[a + o];
                    const double tai = t1i[a], taj = t1j[a], tak = t1k[a];
                    const double *jjk_a = Jjk + a * v + c0;
                    const double *jkj_a = Jkj + a * v + c0;
                    const double *jik_a = Jik + a * v + c0;
                    const double *jki_a = Jki + a * v + c0;
                    const double *jij_a = Jij + a * v + c0;
                    const double *jji_a = Jji + a * v + c0;
                    for (long int bl = 0; bl <= al; ++bl) {
                        const long int b = b0 + bl;
                        const double dijkab = dijka - F[b + o];
                        const double tbi = t1i[b], tbj = t1j[b], tbk = t1k[b];
                        const double Jij_ab = Jij[a * v + b], Jij_ba = Jij[b * v + a];
                        const double Jik_ab = Jik[a * v + b], Jik_ba = Jik[b * v + a];
                        const double Jjk_ab = Jjk[a * v + b], Jjk_ba = Jjk[b * v + a];
                        const double *jjk_b = Jjk + b * v + c0;
                        const double *jkj_b = Jkj + b * v + c0;
                        const double *jik_b = Jik + b * v + c0;
                        const double *jki_b = Jki + b * v + c0;
                        const double *jij_b = Jij + b * v + c0;
                        const double *jji_b = Jji + b * v + c0;
                        const double *w0_ab = W0 + (al * bA + bl) * bA;
                        const double *w0_ba = W0 + (bl * bA + al) * bA;
                        for (long int cl = 0; cl <= bl; ++cl) {
                            if (al == bl && bl == cl) continue;
                            const double w_abc = (al == bl || bl == cl) ? 0.5 : 1.0;
                            const double tci = t1i_c[cl], tcj = t1j_c[cl], tck = t1k_c[cl];
                            const double w1 = w0_ab[cl];
                            const double w2 = W0[(bl * bA + cl) * bA + al];
                            const double w3 = W0[(cl * bA + al) * bA + bl];
                            const double w4 = W0[(al * bA + cl) * bA + bl];
                            const double w5 = w0_ba[cl];
                            const double w6 = W0[(cl * bA + bl) * bA + al];

                            const double v1 = w1 + tai * jjk_b[cl] + tbj * jik_a[cl] + tck * Jij_ab;
                            const double v2 = w2 + tbi * jkj_a[cl] + tcj * Jik_ba + tak * jij_b[cl];
                            const double v3 = w3 + tci * Jjk_ab + taj * jki_b[cl] + tbk * jji_a[cl];
                            const double v4 = w4 + tai * jkj_b[cl] + tcj * Jik_ab + tbk * jij_a[cl];
                            const double v5 = w5 + tbi * jjk_a[cl] + taj * jik_b[cl] + tck * Jij_ba;
                            const double v6 = w6 + tci * Jjk_ba + tbj * jki_a[cl] + tak * jji_b[cl];

                            const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                            const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                            const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                            const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                            loc_e += w_abc * num / (dijkab - Fc[cl]);
                        }
                    }
                }
            }

                    batch_et += loc_e * ijk_fac;
                }  // r_k
                }  // r_j
            }      // tidx
#ifdef USING_LAPACK_MKL
            mkl_set_num_threads_local(0);
#endif
        }
        }
        return batch_et;
    };

    double myet = 0.0;
    if (all_J_incore) {
        const size_t j_total = static_cast<size_t>(o) * vvv;
        std::unique_ptr<double[]> J_all(new double[j_total]);
#pragma omp parallel for schedule(static, 262144)
        for (size_t idx = 0; idx < j_total; ++idx) J_all[idx] = 0.0;
        std::vector<const double *> J_ptrs(o);
        for (long int i = 0; i < o; ++i) {
            J_ptrs[i] = J_all.get() + static_cast<size_t>(i) * vvv;
            build_J_slice(i, J_all.get() + static_cast<size_t>(i) * vvv);
        }
        std::vector<std::array<long int, 3>> ijk_list;
        for (long int i = 0; i < o; ++i) {
            for (long int j = 0; j <= i; ++j) {
                for (long int k = 0; k <= j; ++k) {
                    if (i == j && j == k) continue;
                    ijk_list.push_back({i, j, k});
                }
            }
        }
        myet = process_triples_batch(ijk_list, J_ptrs);
    } else {
        // Super-blocked occupied batches (zero disk I/O even when o*v^3 > RAM)
        std::vector<long int> oblk_off;
        for (long int i = 0; i < o; i += Bo) oblk_off.push_back(i);
        oblk_off.push_back(o);
        const long int noblk = static_cast<long int>(oblk_off.size()) - 1;

        std::vector<double> J_I(static_cast<size_t>(Bo) * vvv);
        std::vector<double> J_J(static_cast<size_t>(Bo) * vvv);
        std::vector<double> J_K(static_cast<size_t>(Bo) * vvv);
        std::vector<const double *> J_ptrs(o, nullptr);

        for (long int Ib = 0; Ib < noblk; ++Ib) {
            const long int i0 = oblk_off[Ib], i1 = oblk_off[Ib + 1];
            for (long int i = i0; i < i1; ++i) {
                double *dst = J_I.data() + static_cast<size_t>(i - i0) * vvv;
                build_J_slice(i, dst);
                J_ptrs[i] = dst;
            }
            for (long int Jb = 0; Jb <= Ib; ++Jb) {
                const long int j0 = oblk_off[Jb], j1 = oblk_off[Jb + 1];
                if (Jb != Ib) {
                    for (long int j = j0; j < j1; ++j) {
                        double *dst = J_J.data() + static_cast<size_t>(j - j0) * vvv;
                        build_J_slice(j, dst);
                        J_ptrs[j] = dst;
                    }
                }
                for (long int Kb = 0; Kb <= Jb; ++Kb) {
                    const long int k0 = oblk_off[Kb], k1 = oblk_off[Kb + 1];
                    if (Kb != Ib && Kb != Jb) {
                        for (long int k = k0; k < k1; ++k) {
                            double *dst = J_K.data() + static_cast<size_t>(k - k0) * vvv;
                            build_J_slice(k, dst);
                            J_ptrs[k] = dst;
                        }
                    }
                    std::vector<std::array<long int, 3>> ijk_list;
                    for (long int i = i0; i < i1; ++i) {
                        const long int jmax = (Jb == Ib) ? i : (j1 - 1);
                        for (long int j = j0; j <= jmax; ++j) {
                            const long int kmax = (Kb == Jb) ? j : (k1 - 1);
                            for (long int k = k0; k <= kmax; ++k) {
                                if (i == j && j == k) continue;
                                ijk_list.push_back({i, j, k});
                            }
                        }
                    }
                    myet += process_triples_batch(ijk_list, J_ptrs);
                }
            }
        }
    }

    et = myet;
    outfile->Printf("\n");
    outfile->Printf("        (T) energy                        %20.12lf\n", et);
    outfile->Printf("\n");
    outfile->Printf("        CCSD(T) correlation energy        %20.12lf\n", eccsd + et);
    outfile->Printf("      * CCSD(T) total energy              %20.12lf\n", eccsd + et + escf);
    outfile->Printf("\n");

    return Success;
}
}
}  // end of namespaces
