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

#include <cstring>
#include <vector>

#include "blas.h"
#include "ccsd.h"

#include "psi4/psi4-dec.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libmints/vector.h"
#include "psi4/libmints/wavefunction.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libqt/qt.h"
#include "psi4/libmints/basisset.h"
#include "psi4/lib3index/3index.h"

#include "psi4/libciomr/libciomr.h"
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_wtime() 0.0
#endif
#ifdef USING_LAPACK_MKL
#include <mkl.h>
#endif

using namespace psi;

namespace psi {
namespace fnocc {

namespace {
using ScopedMKLSingleThreadRes = ScopedBlasSingleThread;
}  // namespace

void DFCoupledCluster::CCResidual() {
    const bool timer = options_.get_bool("CC_TIMINGS");
    const long int o = ndoccact;
    const long int v = nvirt;
    const long int oo = o * o;
    const long int ov = o * v;
    const long int vv = v * v;
    const long int oov = oo * v;
    const long int ovv = o * vv;
    const long int oovv = oo * vv;

    double start = 0.0;
    auto psio = std::make_shared<PSIO>();

    // Ensure (ia|jb) pointer is ready without redundant DGEMMs
    double* iajb_ptr = nullptr;
    std::vector<double> iajb_tmp;
    if (e2iajb_in_core_) {
        iajb_ptr = E2iajb_buf_.data();
    } else {
        iajb_tmp.resize(static_cast<size_t>(oovv));
        C_DSYRK('U', 'T', ov, nQ, 1.0, Qov, ov, 0.0, iajb_tmp.data(), ov);
#pragma omp parallel for schedule(static)
        for (long int p = 0; p < ov; ++p) {
            for (long int q = p + 1; q < ov; ++q) {
                iajb_tmp[q * ov + p] = iajb_tmp[p * ov + q];
            }
        }
        iajb_ptr = iajb_tmp.data();
    }

    // Load t2 once if on disk
    std::vector<double> t2_disk_buf;
    if (t2_on_disk) {
        t2_disk_buf.resize(static_cast<size_t>(oovv));
        psio->open(PSIF_DCC_T2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_T2, "t2", reinterpret_cast<char*>(t2_disk_buf.data()), oovv * sizeof(double));
        psio->close(PSIF_DCC_T2, 1);
        tb = t2_disk_buf.data();
    }

    // Ensure R2_buf_ is allocated for zero-I/O accumulation
    if (r2_in_core_) {
        if (R2_buf_.size() != static_cast<size_t>(oovv)) {
            R2_buf_.resize(static_cast<size_t>(oovv));
        }
    }

    // Compute (ac|ki) = Qvv * Qoo^T ONCE into persistent NUMA-interleaved buffer and share between C2 and D2
    if (timer) start = omp_get_wtime();
    if (oovv_int_buf_size_ != static_cast<size_t>(oovv)) {
        oovv_int_buf_.reset(new double[static_cast<size_t>(oovv)]);
        oovv_int_buf_size_ = static_cast<size_t>(oovv);
        double* p = oovv_int_buf_.get();
#pragma omp parallel for schedule(static, 262144)
        for (size_t idx = 0; idx < oovv_int_buf_size_; ++idx) p[idx] = 0.0;
    }
    double* oovv_int = oovv_int_buf_.get();
    F_DGEMM('n', 't', vv, oo, nQ, 1.0, Qvv, vv, Qoo, oo, 0.0, oovv_int, vv);

    // C2 = -1/2 t(bc,kj) [ (ki|ac) - 1/2 t(ad,li) (kd|lc) ]
    //      +    t(bc,ki) [ (kj|ac) - 1/2 t(ad,lj) (kd|lc) ]
#pragma omp parallel for collapse(2) schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int i = 0; i < o; ++i) {
            double* dst_ai = tempt + (a * o + i) * ov;
            for (long int l = 0; l < o; ++l) {
                double* dst_ail = dst_ai + l * v;
                const long int base = a * oov + l * o + i;
                for (long int d = 0; d < v; ++d) {
                    dst_ail[d] = tb[base + d * oo];
                }
            }
        }
    }
#pragma omp parallel for collapse(2) schedule(static)
    for (long int l = 0; l < o; ++l) {
        for (long int d = 0; d < v; ++d) {
            double* dst_ld = tempv + (l * v + d) * ov;
            for (long int k = 0; k < o; ++k) {
                const double* src_kd = iajb_ptr + (k * v + d) * ov + l * v;
                std::memcpy(dst_ld + k * v, src_kd, v * sizeof(double));
            }
        }
    }
    F_DGEMM('n', 'n', ov, ov, ov, -0.5, tempv, ov, tempt, ov, 0.0, integrals, ov);
#pragma omp parallel for collapse(2) schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int i = 0; i < o; ++i) {
            double* dst_ai = integrals + (a * o + i) * ov;
            for (long int k = 0; k < o; ++k) {
                const double* src_kia = oovv_int + (k * o + i) * vv + a * v;
                double* dst_aik = dst_ai + k * v;
                for (long int c = 0; c < v; ++c) {
                    dst_aik[c] += src_kia[c];
                }
            }
        }
    }
    // Note: tempt already holds tb[b, c, k, j] sorted as (b, j, k, c) from above!
    F_DGEMM('t', 'n', ov, ov, ov, -1.0, integrals, ov, tempt, ov, 0.0, tempv, ov);
    double* r2_dst = r2_in_core_ ? R2_buf_.data() : tempt;
#pragma omp parallel for collapse(2) schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int b = 0; b < v; ++b) {
            double* dst_ab = r2_dst + (a * v + b) * oo;
            const double* src_b = tempv + b * oov;
            for (long int i = 0; i < o; ++i) {
                const double* src_bi_a = src_b + i * ov + a * o;
                for (long int j = 0; j < o; ++j) {
                    dst_ab[i * o + j] = 0.5 * src_b[j * ov + a * o + i] + src_bi_a[j];
                }
            }
        }
    }
    if (!r2_in_core_) {
        psio->open(PSIF_DCC_R2, PSIO_OPEN_NEW);
        psio->write_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(tempt), oovv * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
    }
    if (timer) {
        outfile->Printf("\n");
        outfile->Printf("        C2 = -1/2 t(b,c,k,j) [ (ki|ac) - 1/2 t(a,d,l,i) (kd|lc) ]\n");
        outfile->Printf("                + t(b,c,k,i) [ (kj|ac) - 1/2 t(a,d,l,j) (kd|lc) ]       %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    // D2: 1/2 U(b,c,j,k) [ L(a,i,k,c) + 1/2 U(a,d,i,l) L(l,d,k,c) ]
    // Tile (d, c) per (l, k) so both iajb[l,d,k,c] and iajb[l,c,k,d] stay L1-resident!
#pragma omp parallel for collapse(2) schedule(static)
    for (long int l = 0; l < o; ++l) {
        for (long int k = 0; k < o; ++k) {
            for (long int d0 = 0; d0 < v; d0 += 32) {
                const long int d1 = std::min<long int>(v, d0 + 32);
                for (long int c0 = 0; c0 < v; c0 += 32) {
                    const long int c1 = std::min<long int>(v, c0 + 32);
                    for (long int d = d0; d < d1; ++d) {
                        double* dst_ldk = tempv + (l * v + d) * ov + k * v;
                        const double* src1 = iajb_ptr + (l * v + d) * ov + k * v;
                        for (long int c = c0; c < c1; ++c) {
                            dst_ldk[c] = src1[c] - 0.5 * iajb_ptr[(l * v + c) * ov + k * v + d];
                        }
                    }
                }
            }
        }
    }
#pragma omp parallel for collapse(2) schedule(static)
    for (long int l = 0; l < o; ++l) {
        for (long int d = 0; d < v; ++d) {
            double* dst = tempt + (l * v + d) * ov;
            for (long int a = 0; a < v; ++a) {
                const double* t_ad = tb + (a * v + d) * oo;
                double* dst_a = dst + a * o;
                for (long int i = 0; i < o; ++i) {
                    dst_a[i] = 2.0 * t_ad[i * o + l] - t_ad[l * o + i];
                }
            }
        }
    }
    F_DGEMM('n', 't', ov, ov, ov, 1.0, tempv, ov, tempt, ov, 0.0, integrals, ov);
    // Add 2 * Qov * qvo^T using in-core qvo_buf_ (zero disk read!)
    double* qvo_ptr = qvo_buf_.data();
    if (!qvo_in_core_) {
        psio->open(PSIF_DCC_QSO, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_QSO, "qvo", reinterpret_cast<char*>(tempv), nQ * ov * sizeof(double));
        psio->close(PSIF_DCC_QSO, 1);
        qvo_ptr = tempv;
    }
    F_DGEMM('n', 't', ov, ov, nQ, 2.0, Qov, ov, qvo_ptr, ov, 1.0, integrals, ov);
    // Subtract (ki|ac) reusing oovv_int already computed in C2!
#pragma omp parallel for collapse(2) schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int i = 0; i < o; ++i) {
            double* dst_ai = integrals + (a * o + i) * ov;
            for (long int k = 0; k < o; ++k) {
                const double* src_kia = oovv_int + (k * o + i) * vv + a * v;
                double* dst_aik = dst_ai + k * v;
                for (long int c = 0; c < v; ++c) {
                    dst_aik[c] -= src_kia[c];
                }
            }
        }
    }

    // Note: tempt already holds U(k,c,b,j) = 2*tb[b,c,j,k] - tb[b,c,k,j] from lines above!
    F_DGEMM('n', 'n', ov, ov, ov, 0.5, tempt, ov, integrals, ov, 0.0, tempv, ov);
    if (r2_in_core_) {
#pragma omp parallel for collapse(2) schedule(static)
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b < v; ++b) {
                double* dst_ab = R2_buf_.data() + (a * v + b) * oo;
                for (long int i = 0; i < o; ++i) {
                    const double* src_aib = tempv + (a * o + i) * ov + b * o;
                    double* dst_abi = dst_ab + i * o;
                    for (long int j = 0; j < o; ++j) {
                        dst_abi[j] += src_aib[j];
                    }
                }
            }
        }
    } else {
        psio->open(PSIF_DCC_R2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(integrals), oovv * sizeof(double));
#pragma omp parallel for collapse(2) schedule(static)
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b < v; ++b) {
                double* dst_ab = integrals + (a * v + b) * oo;
                for (long int i = 0; i < o; ++i) {
                    const double* src_aib = tempv + (a * o + i) * ov + b * o;
                    double* dst_abi = dst_ab + i * o;
                    for (long int j = 0; j < o; ++j) {
                        dst_abi[j] += src_aib[j];
                    }
                }
            }
        }
        psio->write_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(integrals), oovv * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
    }
    if (timer) {
        outfile->Printf("        D2 =  1/2 U(b,c,j,k) [ L(a,i,k,c) + 1/2 U(a,d,i,l) L(l,d,k,c) ] %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    // Compute 3-index intermediate Y(q, d, i) = sum_{k,c} U(c, d, k, i) * Qov(q, k, c) ONCE
    if (Y_Qdi_buf_.size() != static_cast<size_t>(nQ) * ov) Y_Qdi_buf_.resize(static_cast<size_t>(nQ) * ov);
    auto& Y_Qdi = Y_Qdi_buf_;
    C_DGEMM('n', 'n', nQ, ov, ov, 1.0, Qov, ov, tempt, ov, 0.0, Y_Qdi.data(), ov);

    // E2a: Fab_eff(b, c) = Fab(b, c) - sum_{q, k} Y_Qdi(q, b, k) * Qov(q, k, c)
    {
        if (Y_pack_buf_.size() != static_cast<size_t>(v) * nQ * o) Y_pack_buf_.resize(static_cast<size_t>(v) * nQ * o);
        auto& Y_pack = Y_pack_buf_;
#pragma omp parallel for schedule(static)
        for (long int b = 0; b < v; ++b) {
            double* dst = Y_pack.data() + b * (nQ * o);
            for (long int q = 0; q < nQ; ++q) {
                std::memcpy(dst + q * o, Y_Qdi.data() + (static_cast<size_t>(q) * v + b) * o, o * sizeof(double));
            }
        }
        C_DGEMM('n', 'n', v, v, nQ * o, -1.0, Y_pack.data(), nQ * o, Qov, v, 1.0, Fab, v);
    }

    // Apply E2a directly to R2 without transposing tb: R2[a, b, ij] += sum_c Fab[b, c] * tb[a, c, ij]
    if (r2_in_core_) {
        ScopedMKLSingleThreadRes mkl_guard;
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            C_DGEMM('n', 'n', v, oo, v, 1.0, Fab, v, tb + a * oov, oo, 1.0, R2_buf_.data() + a * oov, oo);
        }
    } else {
        psio->open(PSIF_DCC_R2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(tempt), oovv * sizeof(double));
        {
            ScopedMKLSingleThreadRes mkl_guard;
#pragma omp parallel for schedule(static)
            for (long int a = 0; a < v; ++a) {
                C_DGEMM('n', 'n', v, oo, v, 1.0, Fab, v, tb + a * oov, oo, 1.0, tempt + a * oov, oo);
            }
        }
        psio->write_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(tempt), oovv * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
    }
    if (timer) {
        outfile->Printf("        E2 =      t(a,c,i,j) [ F(b,c) - U(b,d,k,l) (ld|kc) ]            %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    // E2b: Fij_eff(k, j) = Fij(k, j) + sum_{q, d} Qov(q, k, d) * Y_Qdi(q, d, j)
    {
        if (Qov_pack_buf_.size() != static_cast<size_t>(o) * nQ * v) Qov_pack_buf_.resize(static_cast<size_t>(o) * nQ * v);
        auto& Qov_pack = Qov_pack_buf_;
#pragma omp parallel for schedule(static)
        for (long int k = 0; k < o; ++k) {
            double* dst = Qov_pack.data() + k * (nQ * v);
            for (long int q = 0; q < nQ; ++q) {
                std::memcpy(dst + q * v, Qov + (static_cast<size_t>(q) * o + k) * v, v * sizeof(double));
            }
        }
        C_DGEMM('n', 'n', o, o, nQ * v, 1.0, Qov_pack.data(), nQ * v, Y_Qdi.data(), o, 1.0, Fij, o);
    }

    // Apply E2b: R2[a, b, i, j] -= sum_k Fij[k, j] * tb[a, b, i, k], then symmetrize R2 = R2 + P(ia,jb) R2
    if (r2_in_core_) {
        F_DGEMM('n', 'n', o, ovv, o, -1.0, Fij, o, tb, o, 1.0, R2_buf_.data(), o);
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            // Diagonal a == b
            double* r_aa = R2_buf_.data() + (a * v + a) * oo;
            for (long int i = 0; i < o; ++i) {
                r_aa[i * o + i] *= 2.0;
                for (long int j = i + 1; j < o; ++j) {
                    double s = r_aa[i * o + j] + r_aa[j * o + i];
                    r_aa[i * o + j] = s;
                    r_aa[j * o + i] = s;
                }
            }
            // Off-diagonal b > a
            for (long int b = a + 1; b < v; ++b) {
                double* r_ab = R2_buf_.data() + (a * v + b) * oo;
                double* r_ba = R2_buf_.data() + (b * v + a) * oo;
                for (long int i = 0; i < o; ++i) {
                    for (long int j = 0; j < o; ++j) {
                        double s = r_ab[i * o + j] + r_ba[j * o + i];
                        r_ab[i * o + j] = s;
                        r_ba[j * o + i] = s;
                    }
                }
            }
        }
    } else {
        psio->open(PSIF_DCC_R2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(tempt), oovv * sizeof(double));
        F_DGEMM('n', 'n', o, ovv, o, -1.0, Fij, o, tb, o, 1.0, tempt, o);
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b < v; ++b) {
                for (long int i = 0; i < o; ++i) {
                    for (long int j = 0; j < o; ++j) {
                        integrals[a * oov + b * oo + i * o + j] =
                            tempt[a * oov + b * oo + i * o + j] + tempt[b * oov + a * oo + j * o + i];
                    }
                }
            }
        }
        psio->write_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(integrals), oovv * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
    }
    if (timer) {
        outfile->Printf("                - t(a,b,i,k) [ F(k,j) - U(c,d,l,j) (kd|lc) ]            %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    // B2 = t(ab,kl) [ (ki|lj) + t(cd,ij) (kc|ld) ]
    // Also save W_mnij_buf_[k,l,i,j] = sum_{cd} t(cd,ij) (kc|ld) for Vabcd1 t1 dressing!
#pragma omp parallel for schedule(static)
    for (long int k = 0; k < o; ++k) {
        for (long int l = 0; l < o; ++l) {
            double* dst = tempv + (k * o + l) * vv;
            for (long int c = 0; c < v; ++c) {
                std::memcpy(dst + c * v, iajb_ptr + (k * v + c) * ov + l * v, v * sizeof(double));
            }
        }
    }
    W_mnij_buf_.assign(static_cast<size_t>(oo) * oo, 0.0);
    F_DGEMM('n', 'n', oo, oo, vv, 1.0, tb, oo, tempv, vv, 0.0, W_mnij_buf_.data(), oo);

    F_DGEMM('n', 't', oo, oo, nQ, 1.0, Qoo, oo, Qoo, oo, 0.0, integrals, oo);
#pragma omp parallel for schedule(static)
    for (long int k = 0; k < o; ++k) {
        for (long int l = 0; l < o; ++l) {
            double* dst = tempt + (k * o + l) * oo;
            const double* wkl = W_mnij_buf_.data() + (k * o + l) * oo;
            for (long int i = 0; i < o; ++i) {
                for (long int j = 0; j < o; ++j) {
                    dst[i * o + j] = integrals[k * o * oo + i * oo + l * o + j] + wkl[i * o + j];
                }
            }
        }
    }
    if (r2_in_core_) {
        F_DGEMM('n', 'n', oo, vv, oo, 1.0, tempt, oo, tb, oo, 1.0, R2_buf_.data(), oo);
    } else {
        F_DGEMM('n', 'n', oo, vv, oo, 1.0, tempt, oo, tb, oo, 0.0, integrals, oo);
        psio->open(PSIF_DCC_R2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(tempt), oovv * sizeof(double));
        C_DAXPY(oovv, 1.0, tempt, 1, integrals, 1);
        psio->write_entry(PSIF_DCC_R2, "residual", reinterpret_cast<char*>(integrals), oovv * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
    }
    if (timer) {
        outfile->Printf("        B2 =      t(a,b,k,l) [ (ki|lj) + t(c,d,i,j) (kc|ld) ]           %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    // Singles residual:
    // D1: F(ai)
    std::memcpy(w1, Fai, ov * sizeof(double));

    // A1: w1[a, i] += sum_{q, d} Qvv(q, a, d) * Y_Qdi(q, d, i)  (zero Qvv transpose!)
    {
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = Process::environment.get_n_threads();
#endif
        std::vector<std::vector<double>> w1_thr(nthreads, std::vector<double>(ov, 0.0));
        {
            ScopedMKLSingleThreadRes mkl_guard;
#pragma omp parallel for schedule(static) num_threads(nthreads)
            for (long int q = 0; q < nQ; ++q) {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                C_DGEMM('n', 'n', v, o, v, 1.0, Qvv + static_cast<size_t>(q) * vv, v,
                        Y_Qdi.data() + static_cast<size_t>(q) * ov, o, 1.0, w1_thr[tid].data(), o);
            }
        }
        for (int tid = 0; tid < nthreads; ++tid) {
            C_DAXPY(ov, 1.0, w1_thr[tid].data(), 1, w1, 1);
        }
    }

    if (timer) {
        outfile->Printf("        A1 =      U(c,d,k,l) (ad|kc)                                    %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    // B1: -U(a,c,k,l) (ki|lc)
    F_DGEMM('n', 't', ov, oo, nQ, 1.0, Qov, ov, Qoo, oo, 0.0, integrals, ov);
#pragma omp parallel for schedule(static)
    for (long int i = 0; i < o; ++i) {
        for (long int c = 0; c < v; ++c) {
            double* dst = tempv + (i * v + c) * oo;
            for (long int k = 0; k < o; ++k) {
                const double* src_ki = integrals + (k * o + i) * ov;
                for (long int l = 0; l < o; ++l) {
                    dst[k * o + l] = src_ki[l * v + c];
                }
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int c = 0; c < v; ++c) {
            const double* src = tb + (a * v + c) * oo;
            double* dst = tempt + (a * v + c) * oo;
            for (long int k = 0; k < o; ++k) {
                for (long int l = 0; l < o; ++l) {
                    dst[k * o + l] = src[k * o + l] - 0.5 * src[l * o + k];
                }
            }
        }
    }
    F_DGEMM('t', 'n', o, v, oov, -2.0, tempv, oov, tempt, oov, 1.0, w1, o);

    if (timer) {
        outfile->Printf("        B1 =    - U(a,c,k,l) (ki|lc)                                    %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    // C1: w1[a, i] += sum_{k,c} Fia[k, c] * (2*t[a,c,i,k] - t[a,c,k,i])
#pragma omp parallel for schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int i = 0; i < o; ++i) {
            double dum = 0.0;
            for (long int c = 0; c < v; ++c) {
                const double* t_ac = tb + (a * v + c) * oo;
                const double* t_aci = t_ac + i * o;
                for (long int k = 0; k < o; ++k) {
                    dum += Fia[k * v + c] * (2.0 * t_aci[k] - t_ac[k * o + i]);
                }
            }
            w1[a * o + i] += dum;
        }
    }

    if (timer) {
        outfile->Printf("        C1 =      F(k,c) U(a,c,i,k)                                     %6.2lf\n",
                        omp_get_wtime() - start);
        start = omp_get_wtime();
    }

    timer_on("FNOCC: Vabcd1");
    Vabcd1();
    timer_off("FNOCC: Vabcd1");
    if (timer) {
        outfile->Printf("        A2 =      t(c,d,i,j) (ac|bd)                                    %6.2lf\n",
                        omp_get_wtime() - start);
    }
}
}  // namespace fnocc
}  // namespace psi
