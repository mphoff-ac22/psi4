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

#include <algorithm>
#include <cstring>
#include <vector>

#include "psi4/psi4-dec.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libmints/vector.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/wavefunction.h"
#include "psi4/libqt/qt.h"
#include "psi4/libciomr/libciomr.h"
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_wtime() 0.0
#endif
#ifdef USING_LAPACK_MKL
#include <mkl.h>
#endif

#include "blas.h"
#include "ccsd.h"
#include "psi4/libmints/basisset.h"
#include "psi4/lib3index/3index.h"

using namespace psi;

namespace psi {
namespace fnocc {

namespace {
using ScopedMKLSingleThread = ScopedBlasSingleThread;
}  // namespace

void DFCoupledCluster::InitBareIntegrals() {
    if (bare_ints_ready_) return;

    const long int o = ndoccact;
    const long int v = nvirt;
    const long int full = o + v + nfzc + nfzv;
    const long int nmo_act = o + v;

    // Extract contiguous MO coefficient blocks (row-major: nso x cols)
    std::vector<double> C_occ(nso * ndocc);
    std::vector<double> C_act(nso * nmo_act);
    std::vector<double> C_o(nso * o);
    std::vector<double> C_v(nso * v);

    for (long int mu = 0; mu < nso; ++mu) {
        std::memcpy(C_occ.data() + mu * ndocc, Ca[mu], ndocc * sizeof(double));
        std::memcpy(C_act.data() + mu * nmo_act, Ca[mu] + nfzc, nmo_act * sizeof(double));
        std::memcpy(C_o.data() + mu * o, Ca[mu] + nfzc, o * sizeof(double));
        std::memcpy(C_v.data() + mu * v, Ca[mu] + ndocc, v * sizeof(double));
    }

    // 1. Bare one-electron Hamiltonian in active MO basis: h0 = C_act^T * H * C_act
    std::vector<double> h_half(nmo_act * nso, 0.0);
    std::vector<double> h0(nmo_act * nmo_act, 0.0);
    double** hp = H->pointer();
    C_DGEMM('t', 'n', nmo_act, nso, nso, 1.0, C_act.data(), nmo_act, hp[0], nso, 0.0, h_half.data(), nso);
    C_DGEMM('n', 'n', nmo_act, nmo_act, nso, 1.0, h_half.data(), nso, C_act.data(), nmo_act, 0.0, h0.data(), nmo_act);
    h_half.clear();
    h_half.shrink_to_fit();

    // Decide whether Bscf_vv fits comfortably in memory (<= 15% of total memory)
    const size_t scf_bvv_bytes = static_cast<size_t>(nQ_scf) * static_cast<size_t>(v) * static_cast<size_t>(v) * sizeof(double);
    scf_bvv_incore_ = (scf_bvv_bytes <= static_cast<size_t>(0.15 * static_cast<double>(memory)));

    Bscf_oo_.assign(static_cast<size_t>(nQ_scf) * o * o, 0.0);
    Bscf_ov_.assign(static_cast<size_t>(nQ_scf) * o * v, 0.0);
    if (scf_bvv_incore_) {
        Bscf_vv_.assign(static_cast<size_t>(nQ_scf) * v * v, 0.0);
    }

    F0_oo_.assign(o * o, 0.0);
    F0_ov_.assign(o * v, 0.0);
    F0_vv_.assign(v * v, 0.0);

    auto psio = std::make_shared<PSIO>();
    psio->open(PSIF_DCC_QSO, PSIO_OPEN_OLD);

    // 2. Single streaming pass over "Qso SCF" -> bare F0 + Bscf_{oo,ov,vv}
    {
        const long int max_batch_bytes = 256L * 1024L * 1024L;
        long int batch_q = std::max<long int>(1L, max_batch_bytes / std::max<long int>(1L, nso * nso * (long int)sizeof(double)));
        batch_q = std::min<long int>(batch_q, nQ_scf);

        std::vector<double> qso_buf(static_cast<size_t>(batch_q) * nso * nso);
        std::vector<double> bvv_batch;
        if (!scf_bvv_incore_) {
            bvv_batch.resize(static_cast<size_t>(batch_q) * v * v);
        }

        std::vector<double> G_act(nmo_act * nmo_act, 0.0);
        psio_address addr_in = PSIO_ZERO;
        psio_address addr_bvv = PSIO_ZERO;

        int nthreads = 1;
#ifdef _OPENMP
        nthreads = Process::environment.get_n_threads();
#endif
        std::vector<std::vector<double>> G_thr(nthreads, std::vector<double>(nmo_act * nmo_act, 0.0));
        std::vector<std::vector<double>> half_occ_thr(nthreads, std::vector<double>(nso * ndocc));
        std::vector<std::vector<double>> half_v_thr(nthreads, std::vector<double>(nso * v));
        std::vector<std::vector<double>> boo_full_thr(nthreads, std::vector<double>(ndocc * ndocc));
        std::vector<std::vector<double>> bact_occ_thr(nthreads, std::vector<double>(nmo_act * ndocc));
        std::vector<std::vector<double>> bvv_tmp_thr(nthreads, std::vector<double>(v * v));

        for (long int q0 = 0; q0 < nQ_scf; q0 += batch_q) {
            const long int nq = std::min<long int>(batch_q, nQ_scf - q0);
            psio->read(PSIF_DCC_QSO, "Qso SCF", reinterpret_cast<char*>(qso_buf.data()),
                       static_cast<size_t>(nq) * nso * nso * sizeof(double), addr_in, &addr_in);

            {
                ScopedMKLSingleThread mkl_guard;
#pragma omp parallel for schedule(static) num_threads(nthreads)
                for (long int ql = 0; ql < nq; ++ql) {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    const long int q = q0 + ql;
                    double* Qq = qso_buf.data() + static_cast<size_t>(ql) * nso * nso;
                    double* half_occ = half_occ_thr[tid].data();
                    double* half_v = half_v_thr[tid].data();
                    double* boo_full = boo_full_thr[tid].data();
                    double* bact_occ = bact_occ_thr[tid].data();
                    double* bvv_dst = scf_bvv_incore_
                                          ? (Bscf_vv_.data() + static_cast<size_t>(q) * v * v)
                                          : (bvv_batch.data() + static_cast<size_t>(ql) * v * v);
                    double* G_loc = G_thr[tid].data();

                    // half_occ(nso, ndocc) = Qq(nso, nso) * C_occ(nso, ndocc)
                    C_DGEMM('n', 'n', nso, ndocc, nso, 1.0, Qq, nso, C_occ.data(), ndocc, 0.0, half_occ, ndocc);
                    // boo_full(ndocc, ndocc) = C_occ^T * half_occ
                    C_DGEMM('t', 'n', ndocc, ndocc, nso, 1.0, C_occ.data(), ndocc, half_occ, ndocc, 0.0, boo_full, ndocc);
                    double tr_occ = 0.0;
                    for (long int k = 0; k < ndocc; ++k) tr_occ += boo_full[k * ndocc + k];
                    const double jfac = 2.0 * tr_occ;

                    // bact_occ(nmo_act, ndocc) = C_act^T * half_occ
                    C_DGEMM('t', 'n', nmo_act, ndocc, nso, 1.0, C_act.data(), nmo_act, half_occ, ndocc, 0.0, bact_occ, ndocc);

                    // Extract active Bscf_oo(q, i, j) and Bscf_ov(q, i, a)
                    double* boo_dst = Bscf_oo_.data() + static_cast<size_t>(q) * o * o;
                    double* bov_dst = Bscf_ov_.data() + static_cast<size_t>(q) * o * v;
                    for (long int i = 0; i < o; ++i) {
                        const double* row_i = bact_occ + i * ndocc + nfzc;
                        std::memcpy(boo_dst + i * o, row_i, o * sizeof(double));
                    }
                    for (long int a = 0; a < v; ++a) {
                        const double* row_a = bact_occ + (o + a) * ndocc + nfzc;
                        for (long int i = 0; i < o; ++i) {
                            bov_dst[i * v + a] = row_a[i];
                        }
                    }

                    // Bscf_vv(q, a, b) = C_v^T * Qq * C_v
                    C_DGEMM('n', 'n', nso, v, nso, 1.0, Qq, nso, C_v.data(), v, 0.0, half_v, v);
                    C_DGEMM('t', 'n', v, v, nso, 1.0, C_v.data(), v, half_v, v, 0.0, bvv_dst, v);

                    // Exchange: G_loc(nmo_act, nmo_act) -= bact_occ * bact_occ^T
                    C_DGEMM('n', 't', nmo_act, nmo_act, ndocc, -1.0, bact_occ, ndocc, bact_occ, ndocc, 1.0, G_loc, nmo_act);

                    // Coulomb: G_loc += 2 * tr_occ * B_act_act
                    for (long int i = 0; i < o; ++i) {
                        double* g_row = G_loc + i * nmo_act;
                        const double* b_oo = boo_dst + i * o;
                        const double* b_ov = bov_dst + i * v;
                        for (long int j = 0; j < o; ++j) g_row[j] += jfac * b_oo[j];
                        for (long int a = 0; a < v; ++a) g_row[o + a] += jfac * b_ov[a];
                    }
                    for (long int a = 0; a < v; ++a) {
                        double* g_row = G_loc + (o + a) * nmo_act;
                        const double* b_vv = bvv_dst + a * v;
                        for (long int i = 0; i < o; ++i) g_row[i] += jfac * bov_dst[i * v + a];
                        for (long int b = 0; b < v; ++b) g_row[o + b] += jfac * b_vv[b];
                    }
                }
            }

            if (!scf_bvv_incore_) {
                psio->write(PSIF_DCC_QSO, "Bscf vv", reinterpret_cast<char*>(bvv_batch.data()),
                            static_cast<size_t>(nq) * v * v * sizeof(double), addr_bvv, &addr_bvv);
            }
        }

        for (int tid = 0; tid < nthreads; ++tid) {
            C_DAXPY(nmo_act * nmo_act, 1.0, G_thr[tid].data(), 1, G_act.data(), 1);
        }
        for (long int i = 0; i < o; ++i) {
            for (long int j = 0; j < o; ++j) {
                F0_oo_[i * o + j] = h0[i * nmo_act + j] + G_act[i * nmo_act + j];
            }
            for (long int a = 0; a < v; ++a) {
                F0_ov_[i * v + a] = h0[i * nmo_act + (o + a)] + G_act[i * nmo_act + (o + a)];
            }
        }
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b < v; ++b) {
                F0_vv_[a * v + b] = h0[(o + a) * nmo_act + (o + b)] + G_act[(o + a) * nmo_act + (o + b)];
            }
        }
    }

    // 3. Single streaming pass over "Qso CC" -> bare B0_oo_, Qov (=B0_ov), B0_vv_
    B0_oo_.assign(static_cast<size_t>(nQ) * o * o, 0.0);
    B0_vv_.assign(static_cast<size_t>(nQ) * v * v, 0.0);
    {
        const long int max_batch_bytes = 256L * 1024L * 1024L;
        long int batch_q = std::max<long int>(1L, max_batch_bytes / std::max<long int>(1L, nso * nso * (long int)sizeof(double)));
        batch_q = std::min<long int>(batch_q, nQ);

        std::vector<double> qso_buf(static_cast<size_t>(batch_q) * nso * nso);
        psio_address addr_in = PSIO_ZERO;

        int nthreads = 1;
#ifdef _OPENMP
        nthreads = Process::environment.get_n_threads();
#endif
        std::vector<std::vector<double>> half_o_thr(nthreads, std::vector<double>(nso * o));
        std::vector<std::vector<double>> half_v_thr(nthreads, std::vector<double>(nso * v));

        for (long int q0 = 0; q0 < nQ; q0 += batch_q) {
            const long int nq = std::min<long int>(batch_q, nQ - q0);
            psio->read(PSIF_DCC_QSO, "Qso CC", reinterpret_cast<char*>(qso_buf.data()),
                       static_cast<size_t>(nq) * nso * nso * sizeof(double), addr_in, &addr_in);

            {
                ScopedMKLSingleThread mkl_guard;
#pragma omp parallel for schedule(static) num_threads(nthreads)
                for (long int ql = 0; ql < nq; ++ql) {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    const long int q = q0 + ql;
                    double* Qq = qso_buf.data() + static_cast<size_t>(ql) * nso * nso;
                    double* half_o = half_o_thr[tid].data();
                    double* half_v = half_v_thr[tid].data();

                    double* boo = B0_oo_.data() + static_cast<size_t>(q) * o * o;
                    double* bov = Qov + static_cast<size_t>(q) * o * v;
                    double* bvv = B0_vv_.data() + static_cast<size_t>(q) * v * v;

                    // half_o(nso, o) = Qq * C_o
                    C_DGEMM('n', 'n', nso, o, nso, 1.0, Qq, nso, C_o.data(), o, 0.0, half_o, o);
                    C_DGEMM('t', 'n', o, o, nso, 1.0, C_o.data(), o, half_o, o, 0.0, boo, o);
                    // bov(o, v) = half_o^T * C_v
                    C_DGEMM('t', 'n', o, v, nso, 1.0, half_o, o, C_v.data(), v, 0.0, bov, v);

                    // bvv(v, v) = C_v^T * Qq * C_v
                    C_DGEMM('n', 'n', nso, v, nso, 1.0, Qq, nso, C_v.data(), v, 0.0, half_v, v);
                    C_DGEMM('t', 'n', v, v, nso, 1.0, C_v.data(), v, half_v, v, 0.0, bvv, v);
                }
            }
        }
    }

    psio->close(PSIF_DCC_QSO, 1);

    // 4. Build constant (ia|jb) ONCE via C_DSYRK
    if (e2iajb_in_core_) {
        const long int ov = o * v;
        E2iajb_buf_.assign(static_cast<size_t>(ov) * ov, 0.0);
        C_DSYRK('U', 'T', ov, nQ, 1.0, Qov, ov, 0.0, E2iajb_buf_.data(), ov);
#pragma omp parallel for schedule(static)
        for (long int p = 0; p < ov; ++p) {
            for (long int q = p + 1; q < ov; ++q) {
                E2iajb_buf_[q * ov + p] = E2iajb_buf_[p * ov + q];
            }
        }
    }

    // 5. Build static packed Vpm_abef_ (upper = Vp, strictly lower = Vm) ONCE via blocked GEMMs if memory permits
    const long int vtri = v * (v + 1) / 2;
    const size_t v_bare_bytes = static_cast<size_t>(vtri) * static_cast<size_t>(vtri) * sizeof(double);
    const size_t current_used =
        (static_cast<size_t>(nQ) * (2 * o * o + 2 * o * v + 2 * v * v) +
         static_cast<size_t>(nQ_scf) * (o * o + o * v + (scf_bvv_incore_ ? v * v : 0)) +
         6UL * static_cast<size_t>(o) * o * v * v) *
        sizeof(double);
    const size_t avail_for_vbare = (static_cast<size_t>(memory) > current_used) ? (static_cast<size_t>(memory) - current_used) : 0;

    if (v_bare_bytes > 0 && v_bare_bytes <= static_cast<size_t>(0.55 * static_cast<double>(avail_for_vbare))) {
        // Pre-transpose B0_vv_ (nQ, v, v) -> tmp_bvv_t (v, v, nQ) for cache-friendly blocked Vpm build
        std::vector<double> tmp_bvv_t(static_cast<size_t>(v) * v * nQ);
#pragma omp parallel for schedule(static)
        for (long int ab = 0; ab < v * v; ++ab) {
            double* dst = tmp_bvv_t.data() + ab * nQ;
            for (long int q = 0; q < nQ; ++q) {
                dst[q] = B0_vv_[static_cast<size_t>(q) * v * v + ab];
            }
        }

        Vpm_abef_size_ = static_cast<size_t>(vtri) * vtri;
        Vpm_abef_.reset(new double[Vpm_abef_size_]);
#pragma omp parallel for schedule(static, 262144)
        for (size_t idx = 0; idx < Vpm_abef_size_; ++idx) {
            Vpm_abef_[idx] = 0.0;
        }
        Vp_diag_.assign(static_cast<size_t>(vtri), 0.0);
        Vm_diag_.assign(static_cast<size_t>(vtri), 0.0);

        const long int Bv = std::min<long int>(v, 48L);
        std::vector<long int> blk_off;
        for (long int a = 0; a < v; a += Bv) blk_off.push_back(a);
        blk_off.push_back(v);
        const long int nblk = static_cast<long int>(blk_off.size()) - 1;

        struct PairBlk {
            long int A, B;
        };
        std::vector<PairBlk> pblks;
        for (long int A = 0; A < nblk; ++A) {
            for (long int B = 0; B <= A; ++B) {
                pblks.push_back({A, B});
            }
        }
        const long int npblks = static_cast<long int>(pblks.size());

        const long int max_b2 = Bv * Bv;
        std::vector<double> B_AC(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> B_BD(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> B_AD(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> B_BC(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> M1(static_cast<size_t>(max_b2) * max_b2);
        std::vector<double> M2(static_cast<size_t>(max_b2) * max_b2);

        auto pack_B = [&](long int X, long int Y, std::vector<double>& dst) {
            const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
            const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
#pragma omp parallel for schedule(static)
            for (long int xl = 0; xl < bX; ++xl) {
                std::memcpy(dst.data() + xl * bY * nQ, tmp_bvv_t.data() + ((x0 + xl) * v + y0) * nQ,
                            static_cast<size_t>(bY) * nQ * sizeof(double));
            }
        };

        for (long int pid = 0; pid < npblks; ++pid) {
            const long int A = pblks[pid].A, B = pblks[pid].B;
            const long int a0 = blk_off[A], bA = blk_off[A + 1] - a0;
            const long int b0 = blk_off[B], bB = blk_off[B + 1] - b0;

            for (long int qid = 0; qid <= pid; ++qid) {
                const long int C = pblks[qid].A, D = pblks[qid].B;
                const long int c0 = blk_off[C], bC = blk_off[C + 1] - c0;
                const long int d0 = blk_off[D], bD = blk_off[D + 1] - d0;

                pack_B(A, C, B_AC);
                pack_B(B, D, B_BD);
                C_DGEMM('n', 't', bA * bC, bB * bD, nQ, 1.0, B_AC.data(), nQ, B_BD.data(), nQ, 0.0, M1.data(), bB * bD);

                pack_B(A, D, B_AD);
                pack_B(B, C, B_BC);
                C_DGEMM('n', 't', bA * bD, bB * bC, nQ, 1.0, B_AD.data(), nQ, B_BC.data(), nQ, 0.0, M2.data(), bB * bC);

                const bool same_blk = (pid == qid);
#pragma omp parallel for schedule(static)
                for (long int al = 0; al < bA; ++al) {
                    const long int a = a0 + al;
                    const long int bl_max = (A == B) ? (al + 1) : bB;
                    for (long int bl = 0; bl < bl_max; ++bl) {
                        const long int b = b0 + bl;
                        const long int p = a * (a + 1) / 2 + b;
                        for (long int cl = 0; cl < bC; ++cl) {
                            const long int c = c0 + cl;
                            const long int dl_max = (C == D) ? (cl + 1) : bD;
                            const double* m1_row = M1.data() + (al * bC + cl) * (bB * bD) + bl * bD;
                            for (long int dl = 0; dl < dl_max; ++dl) {
                                const long int d = d0 + dl;
                                const long int q = c * (c + 1) / 2 + d;
                                if (same_blk && q > p) continue;
                                const double x1 = m1_row[dl];
                                const double x2 = M2[(al * bD + dl) * (bB * bC) + bl * bC + cl];
                                const double vp = 0.5 * (x1 + x2);
                                const double vm = 0.5 * (x1 - x2);
                                if (p == q) {
                                    Vp_diag_[p] = vp;
                                    Vm_diag_[p] = vm;
                                } else if (p < q) {
                                    Vpm_abef_[static_cast<size_t>(p) * vtri + q] = vp;
                                    Vpm_abef_[static_cast<size_t>(q) * vtri + p] = vm;
                                } else {
                                    Vpm_abef_[static_cast<size_t>(q) * vtri + p] = vp;
                                    Vpm_abef_[static_cast<size_t>(p) * vtri + q] = vm;
                                }
                            }
                        }
                    }
                }
            }
        }
        have_v_bare_abef_ = true;
    } else {
        have_v_bare_abef_ = false;
        // For out-of-core Regime 3 (when o*(o+1) >= 0.45*v), pre-transpose B0_vv_ -> B0_vv_t_ (v, v, nQ) once
        if (o * (o + 1) >= static_cast<long int>(0.45 * v)) {
            B0_vv_t_.assign(static_cast<size_t>(v) * v * nQ, 0.0);
#pragma omp parallel for schedule(static)
            for (long int ab = 0; ab < v * v; ++ab) {
                double* dst = B0_vv_t_.data() + ab * nQ;
                for (long int q = 0; q < nQ; ++q) {
                    dst[q] = B0_vv_[static_cast<size_t>(q) * v * v + ab];
                }
            }
        }
    }

    bare_ints_ready_ = true;
}

// Exact MO-basis T1-transformed Fock matrix: F_tilde = (I - t1^T) [F^(0) + G^SCF(t1)] (I + t1)
void DFCoupledCluster::T1Fock() {
    if (!bare_ints_ready_) InitBareIntegrals();

    const long int o = ndoccact;
    const long int v = nvirt;

    const double t1_nrm = C_DNRM2(o * v, t1, 1);
    if (t1_nrm == 0.0) {
        std::memcpy(Fij, F0_oo_.data(), o * o * sizeof(double));
        std::memcpy(Fia, F0_ov_.data(), o * v * sizeof(double));
        for (long int a = 0; a < v; ++a) {
            for (long int i = 0; i < o; ++i) {
                Fai[a * o + i] = F0_ov_[i * v + a];
            }
        }
        std::memcpy(Fab, F0_vv_.data(), v * v * sizeof(double));
        for (long int i = 0; i < o; ++i) eps[i] = Fij[i * o + i];
        for (long int a = 0; a < v; ++a) eps[a + o] = Fab[a * v + a];
        return;
    }

    // t1_ov(i, a) = t1[a * o + i]
    std::vector<double> t1_ov(o * v);
    for (long int i = 0; i < o; ++i) {
        for (long int a = 0; a < v; ++a) {
            t1_ov[i * v + a] = t1[a * o + i];
        }
    }

    // v_Q(q) = 2 * sum_{k,e} Bscf_ov(q, k, e) * t1_ov(k, e)
    std::vector<double> v_Q(nQ_scf, 0.0);
    C_DGEMV('n', nQ_scf, o * v, 2.0, Bscf_ov_.data(), o * v, t1_ov.data(), 1, 0.0, v_Q.data(), 1);

    std::vector<double> M_oo(F0_oo_);
    std::vector<double> M_ov(F0_ov_);
    std::vector<double> M_vo(v * o);
    for (long int a = 0; a < v; ++a) {
        for (long int i = 0; i < o; ++i) {
            M_vo[a * o + i] = F0_ov_[i * v + a];
        }
    }
    std::vector<double> M_vv(F0_vv_);

    // Coulomb contributions
    C_DGEMV('t', nQ_scf, o * o, 1.0, Bscf_oo_.data(), o * o, v_Q.data(), 1, 1.0, M_oo.data(), 1);
    std::vector<double> J_ov(o * v, 0.0);
    C_DGEMV('t', nQ_scf, o * v, 1.0, Bscf_ov_.data(), o * v, v_Q.data(), 1, 0.0, J_ov.data(), 1);
    C_DAXPY(o * v, 1.0, J_ov.data(), 1, M_ov.data(), 1);
    for (long int a = 0; a < v; ++a) {
        for (long int i = 0; i < o; ++i) {
            M_vo[a * o + i] += J_ov[i * v + a];
        }
    }

    // Exchange for M_oo and M_ov: X_oo(Q, i, k) = sum_e Bscf_ov(Q, i, e) * t1(e, k)
    std::vector<double> X_oo(static_cast<size_t>(nQ_scf) * o * o, 0.0);
    C_DGEMM('n', 'n', nQ_scf * o, o, v, 1.0, Bscf_ov_.data(), v, t1, o, 0.0, X_oo.data(), o);

    // Pack X_oo into (o, nQ_scf * o) so M_oo and M_ov are two single BLAS-3 DGEMMs
    std::vector<double> X_oo_pack(static_cast<size_t>(o) * nQ_scf * o);
#pragma omp parallel for schedule(static)
    for (long int i = 0; i < o; ++i) {
        double* dst = X_oo_pack.data() + i * (nQ_scf * o);
        for (long int q = 0; q < nQ_scf; ++q) {
            std::memcpy(dst + q * o, X_oo.data() + (static_cast<size_t>(q) * o + i) * o, o * sizeof(double));
        }
    }
    X_oo.clear();
    X_oo.shrink_to_fit();
    C_DGEMM('n', 'n', o, o, nQ_scf * o, -1.0, X_oo_pack.data(), nQ_scf * o, Bscf_oo_.data(), o, 1.0, M_oo.data(), o);
    C_DGEMM('n', 'n', o, v, nQ_scf * o, -1.0, X_oo_pack.data(), nQ_scf * o, Bscf_ov_.data(), v, 1.0, M_ov.data(), v);
    X_oo_pack.clear();
    X_oo_pack.shrink_to_fit();

    // Coulomb + Exchange for M_vv and M_vo in Q-batches (works both in-core and out-of-core)
    const long int bq = std::min<long int>(nQ_scf, std::max<long int>(32L, (128L * 1024L * 1024L) / std::max<long int>(1L, v * o * (long int)sizeof(double))));
    std::vector<double> X_vo_tmp(static_cast<size_t>(bq) * v * o);
    std::vector<double> X_vo_pack(static_cast<size_t>(v) * bq * o);
    std::vector<double> bvv_disk_buf;
    std::shared_ptr<PSIO> psio;
    psio_address addr_bvv = PSIO_ZERO;
    if (!scf_bvv_incore_) {
        bvv_disk_buf.resize(static_cast<size_t>(bq) * v * v);
        psio = std::make_shared<PSIO>();
        psio->open(PSIF_DCC_QSO, PSIO_OPEN_OLD);
    }

    for (long int q0 = 0; q0 < nQ_scf; q0 += bq) {
        const long int nq = std::min<long int>(bq, nQ_scf - q0);
        const double* bvv_ptr = nullptr;
        if (scf_bvv_incore_) {
            bvv_ptr = Bscf_vv_.data() + static_cast<size_t>(q0) * v * v;
        } else {
            psio->read(PSIF_DCC_QSO, "Bscf vv", reinterpret_cast<char*>(bvv_disk_buf.data()),
                       static_cast<size_t>(nq) * v * v * sizeof(double), addr_bvv, &addr_bvv);
            bvv_ptr = bvv_disk_buf.data();
        }

        // Coulomb for M_vv
        C_DGEMV('t', nq, v * v, 1.0, const_cast<double*>(bvv_ptr), v * v, v_Q.data() + q0, 1, 1.0, M_vv.data(), 1);

        // X_vo_tmp(ql, a, k) = sum_e Bscf_vv(q, a, e) * t1(e, k)
        {
            ScopedMKLSingleThread mkl_guard;
#pragma omp parallel for schedule(static)
            for (long int ql = 0; ql < nq; ++ql) {
                C_DGEMM('n', 'n', v, o, v, 1.0, const_cast<double*>(bvv_ptr + static_cast<size_t>(ql) * v * v), v, t1,
                        o, 0.0, X_vo_tmp.data() + static_cast<size_t>(ql) * v * o, o);
            }
        }
        // Pack X_vo_tmp(nq, v, o) -> X_vo_pack(v, nq * o)
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            double* dst = X_vo_pack.data() + a * (nq * o);
            for (long int ql = 0; ql < nq; ++ql) {
                std::memcpy(dst + ql * o, X_vo_tmp.data() + (static_cast<size_t>(ql) * v + a) * o, o * sizeof(double));
            }
        }

        // M_vo(v, o) -= X_vo_pack(v, nq*o) * Bscf_oo(nq*o, o)
        C_DGEMM('n', 'n', v, o, nq * o, -1.0, X_vo_pack.data(), nq * o, Bscf_oo_.data() + static_cast<size_t>(q0) * o * o, o,
                1.0, M_vo.data(), o);
        // M_vv(v, v) -= X_vo_pack(v, nq*o) * Bscf_ov(nq*o, v)
        C_DGEMM('n', 'n', v, v, nq * o, -1.0, X_vo_pack.data(), nq * o, Bscf_ov_.data() + static_cast<size_t>(q0) * o * v, v,
                1.0, M_vv.data(), v);
    }

    if (!scf_bvv_incore_) {
        psio->close(PSIF_DCC_QSO, 1);
    }

    // Similarity transformation: F_tilde = (I - t1^T) M (I + t1)
    // Fij = M_oo + M_ov * t1
    std::memcpy(Fij, M_oo.data(), o * o * sizeof(double));
    C_DGEMM('n', 'n', o, o, v, 1.0, M_ov.data(), v, t1, o, 1.0, Fij, o);

    // Fia = M_ov
    std::memcpy(Fia, M_ov.data(), o * v * sizeof(double));

    // Fab = M_vv - t1 * M_ov   (note t1 is stored (v, o))
    std::memcpy(Fab, M_vv.data(), v * v * sizeof(double));
    C_DGEMM('n', 'n', v, v, o, -1.0, t1, o, M_ov.data(), v, 1.0, Fab, v);

    // Fai = M_vo - t1 * M_oo + Fab * t1
    std::memcpy(Fai, M_vo.data(), v * o * sizeof(double));
    C_DGEMM('n', 'n', v, o, o, -1.0, t1, o, M_oo.data(), o, 1.0, Fai, o);
    C_DGEMM('n', 'n', v, o, v, 1.0, Fab, v, t1, o, 1.0, Fai, o);

    // Update orbital energies
    for (long int i = 0; i < o; ++i) eps[i] = Fij[i * o + i];
    for (long int a = 0; a < v; ++a) eps[a + o] = Fab[a * v + a];
}

// Exact MO-basis T1-transformed 3-index integrals (zero AO disk I/O)
void DFCoupledCluster::T1Integrals() {
    if (!bare_ints_ready_) InitBareIntegrals();

    const long int o = ndoccact;
    const long int v = nvirt;

    if (qvo_buf_.size() != static_cast<size_t>(nQ) * o * v) {
        qvo_buf_.resize(static_cast<size_t>(nQ) * o * v);
    }
    qvo_in_core_ = true;

    const double t1_nrm = C_DNRM2(o * v, t1, 1);
    if (t1_nrm == 0.0) {
        std::memcpy(Qoo, B0_oo_.data(), static_cast<size_t>(nQ) * o * o * sizeof(double));
        std::memcpy(Qvv, B0_vv_.data(), static_cast<size_t>(nQ) * v * v * sizeof(double));
#pragma omp parallel for schedule(static)
        for (long int q = 0; q < nQ; ++q) {
            const double* bov = Qov + static_cast<size_t>(q) * o * v;
            double* bvo = qvo_buf_.data() + static_cast<size_t>(q) * o * v;
            for (long int a = 0; a < v; ++a) {
                for (long int i = 0; i < o; ++i) {
                    bvo[a * o + i] = bov[i * v + a];
                }
            }
        }
        return;
    }

    // Qoo(q, i, j) = B0_oo(q, i, j) + sum_e Qov(q, i, e) * t1(e, j)
    std::memcpy(Qoo, B0_oo_.data(), static_cast<size_t>(nQ) * o * o * sizeof(double));
    C_DGEMM('n', 'n', nQ * o, o, v, 1.0, Qov, v, t1, o, 1.0, Qoo, o);

    // Qvv(q, a, b) = B0_vv(q, a, b) - sum_m t1(a, m) * Qov(q, m, b)
    // qvo(q, a, i) = Qov(q, i, a) - sum_m t1(a, m) * B0_oo(q, m, i) + sum_e Qvv(q, a, e) * t1(e, i)
    {
        ScopedMKLSingleThread mkl_guard;
#pragma omp parallel for schedule(static)
        for (long int q = 0; q < nQ; ++q) {
            const double* b0_oo = B0_oo_.data() + static_cast<size_t>(q) * o * o;
            const double* b0_ov = Qov + static_cast<size_t>(q) * o * v;
            const double* b0_vv = B0_vv_.data() + static_cast<size_t>(q) * v * v;
            double* qvv_q = Qvv + static_cast<size_t>(q) * v * v;
            double* qvo_q = qvo_buf_.data() + static_cast<size_t>(q) * o * v;

            std::memcpy(qvv_q, b0_vv, static_cast<size_t>(v) * v * sizeof(double));
            C_DGEMM('n', 'n', v, v, o, -1.0, t1, o, const_cast<double*>(b0_ov), v, 1.0, qvv_q, v);

            for (long int a = 0; a < v; ++a) {
                for (long int i = 0; i < o; ++i) {
                    qvo_q[a * o + i] = b0_ov[i * v + a];
                }
            }
            C_DGEMM('n', 'n', v, o, o, -1.0, t1, o, const_cast<double*>(b0_oo), o, 1.0, qvo_q, o);
            C_DGEMM('n', 'n', v, o, v, 1.0, qvv_q, v, t1, o, 1.0, qvo_q, o);
        }
    }
}

}  // namespace fnocc
}  // namespace psi
