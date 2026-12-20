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
#include <cmath>
#include <vector>
#include "psi4/libqt/qt.h"
#include "defines.h"
#include "dfocc.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libdiis/diismanager.h"

namespace psi {
namespace dfoccwave {

void DFOCC::FastInCoreDiis::init(int mv, size_t nt2, size_t nt1) {
    clear();
    if (mv <= 0) return;
    enabled = true;
    max_vecs = mv;
    n_vecs = 0;
    n_t2 = nt2;
    n_t1 = nt1;
    vecs.resize(max_vecs);
    errs.resize(max_vecs);
    B.assign(static_cast<size_t>(max_vecs) * max_vecs, 0.0);
}

int DFOCC::FastInCoreDiis::prepare_slot(double **v_t2, double **v_t1, double **e_t2, double **e_t1) {
    int slot = 0;
    if (n_vecs < max_vecs) {
        slot = n_vecs++;
        const size_t total = n_t2 + n_t1;
        vecs[slot].reset(new double[total]);
        errs[slot].reset(new double[total]);
        double *vp = vecs[slot].get();
        double *ep = errs[slot].get();
#pragma omp parallel for schedule(static, 65536)
        for (size_t k = 0; k < total; ++k) {
            vp[k] = 0.0;
            ep[k] = 0.0;
        }
    } else {
        double max_err = -1.0;
        for (int s = 0; s < max_vecs; ++s) {
            const double e2 = B[static_cast<size_t>(s) * max_vecs + s];
            if (e2 > max_err) {
                max_err = e2;
                slot = s;
            }
        }
    }
    *v_t2 = vecs[slot].get();
    *v_t1 = vecs[slot].get() + n_t2;
    *e_t2 = errs[slot].get();
    *e_t1 = errs[slot].get() + n_t2;
    return slot;
}

void DFOCC::FastInCoreDiis::update_and_extrapolate(int slot, int min_vecs, double *t2_ptr, double *t1_ptr) {
    const size_t total = n_t2 + n_t1;
    const double *e_slot = errs[slot].get();
    for (int j = 0; j < n_vecs; ++j) {
        const double *ej = errs[j].get();
        double dot = 0.0;
#pragma omp parallel for schedule(static, 65536) reduction(+ : dot)
        for (size_t k = 0; k < total; ++k) dot += e_slot[k] * ej[k];
        B[static_cast<size_t>(slot) * max_vecs + j] = dot;
        B[static_cast<size_t>(j) * max_vecs + slot] = dot;
    }
    if (n_vecs < min_vecs) return;

    const int m = n_vecs;
    const int n = m + 1;
    double max_diag = 0.0;
    for (int i = 0; i < m; ++i) max_diag = std::max(max_diag, std::fabs(B[static_cast<size_t>(i) * max_vecs + i]));
    const double scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;

    std::vector<double> A(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> rhs(n, 0.0);
    std::vector<int> ipiv(n, 0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) A[static_cast<size_t>(i) * n + j] = B[static_cast<size_t>(i) * max_vecs + j] * scale;
        A[static_cast<size_t>(i) * n + m] = -1.0;
        A[static_cast<size_t>(m) * n + i] = -1.0;
    }
    rhs[m] = -1.0;
    int info = C_DGESV(n, 1, A.data(), n, ipiv.data(), rhs.data(), n);
    if (info != 0) return;

    std::vector<const double *> vptrs(m);
    for (int j = 0; j < m; ++j) vptrs[j] = vecs[j].get();

#pragma omp parallel for schedule(static, 65536)
    for (size_t k = 0; k < n_t2; ++k) {
        double acc = 0.0;
        for (int j = 0; j < m; ++j) acc += rhs[j] * vptrs[j][k];
        t2_ptr[k] = acc;
    }
    for (size_t k = 0; k < n_t1; ++k) {
        double acc = 0.0;
        for (int j = 0; j < m; ++j) acc += rhs[j] * vptrs[j][n_t2 + k];
        t1_ptr[k] = acc;
    }
}

void DFOCC::FastInCoreDiis::clear() {
    enabled = false;
    max_vecs = 0;
    n_vecs = 0;
    n_t2 = 0;
    n_t1 = 0;
    vecs.clear();
    vecs.shrink_to_fit();
    errs.clear();
    errs.shrink_to_fit();
    B.clear();
    B.shrink_to_fit();
}

void DFOCC::ccsd_t2_amps() {

    // RHF
    if (reference_ == "RESTRICTED") {
        // defs
        SharedTensor2d K, I, T, Tnew, U, Tau, W, X, Y;

        // t_ij^ab <= X(ia,jb) + X(jb,a) = 2Xt(ia,jb)
        // X(ia,jb) = \sum_{e} t_ij^ae Ft_be = \sum_{e} T(ia,je) Ft_be
        X = std::make_shared<Tensor2d>("X (IA|JB)", naoccA, navirA, naoccA, navirA);
        X->contract(false, true, naoccA * navirA * naoccA, navirA, navirA, t2, FtabA, 1.0, 0.0);

        // t_ij^ab <= X(ia,jb) + X(jb,a) = 2Xt(ia,jb)
        // X(ia,jb) = -\sum_{m} t_mj^ab Ft_mi = -\sum_{m} Ft(m,i) T(ma,jb)
        X->contract(true, false, naoccA, naoccA * navirA * navirA, naoccA, FtijA, t2, -1.0, 1.0);

        // t_ij^ab <= X(ia,jb) + X(jb,a) = 2Xt(ia,jb)
        // X(ia,jb) = \sum_{Q} t'_ia^Q b_jb^Q
        T = std::make_shared<Tensor2d>("T1p (Q|IA)", nQ, naoccA, navirA);
        T->read(psio_, PSIF_DFOCC_AMPS);
        X->gemm(true, false, T, bQiaA, 1.0, 1.0);
        T.reset();

        // t_ij^ab <= X(ia,jb) + X(jb,a) = 2Xt(ia,jb)
        // X(ia,jb) = -\sum_{Q} t_ai^Q t_jb^Q
        U = std::make_shared<Tensor2d>("T1 (Q|AI)", nQ, navirA, naoccA);
        U->read(psio_, PSIF_DFOCC_AMPS);
        K = std::make_shared<Tensor2d>("Temp (Q|IA)", nQ, naoccA, navirA);
        K->swap_3index_col(U);
        U.reset();
        T = std::make_shared<Tensor2d>("T1 (Q|IA)", nQ, naoccA, navirA);
        T->read(psio_, PSIF_DFOCC_AMPS);
        X->gemm(true, false, K, T, -1.0, 1.0);
        T.reset();
        X->symmetrize();

        // t_ij^ab <= <ij|ab> (reuse cached (IA|JB)!)
        Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
        if (J_iajb_cache_) {
            Tnew->copy(J_iajb_cache_);
        } else {
            Tnew->gemm(true, false, bQiaA, bQiaA, 1.0, 0.0);
        }

        // Contributions of X
        Tnew->axpy(X, 2.0);
        X.reset();

        // Write and close
        Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
        Tnew.reset();

        // WmnijT2
        ccsd_WmnijT2();

        // WmbejT2
        ccsd_WmbejT2();

        // WijamT2
        // if (itr_occ > 1) ccsd_WijamT2();

        // WabefT2
        if (Wabef_type_ == "AUTO") {
            if (!do_ppl_hm)
                ccsd_Wabef2T2();
            else {
                ccsd_WijamT2_high_mem();
                ccsd_WabefT2_high_mem();
            }
        } else if (Wabef_type_ == "LOW_MEM")
            ccsd_Wabef2T2();
        else if (Wabef_type_ == "HIGH_MEM") {
            ccsd_WijamT2_high_mem();
            ccsd_WabefT2_high_mem();
        } else if (Wabef_type_ == "CD") {
            ccsd_WijamT2();
            ccsd_WabefT2_cd();
        }

        // Denom + RMS + T1/T2 update + DIIS (zero Matrix mmap/copies when in-core!)
        Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
        Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);

        if (do_diis_ == 1 && ccsd_fast_diis_.enabled) {
            const int o = naoccA, v = navirA;
            const size_t ov = static_cast<size_t>(o) * v;
            std::vector<double> eo(o), ev(v);
            for (int i = 0; i < o; ++i) eo[i] = FockA->get(i + nfrzc, i + nfrzc);
            for (int a = 0; a < v; ++a) ev[a] = FockA->get(a + noccA, a + noccA);

            double *v_t2 = nullptr, *v_t1 = nullptr, *e_t2 = nullptr, *e_t1 = nullptr;
            const int slot = ccsd_fast_diis_.prepare_slot(&v_t2, &v_t1, &e_t2, &e_t1);

            // T1 RMS + update + store in DIIS slot
            double *t1_d = t1A->data();
            const double *t1n_d = t1newA->data();
            double ssq1 = 0.0;
            for (size_t k = 0; k < ov; ++k) {
                const double val = t1n_d[k];
                const double diff = val - t1_d[k];
                ssq1 += diff * diff;
                e_t1[k] = diff;
                v_t1[k] = val;
                t1_d[k] = val;
            }
            rms_t1 = std::sqrt(ssq1 / static_cast<double>(ov));

            // Fused denom + T2 RMS + T2 update + store in DIIS slot (1 single DRAM pass!)
            double *t2_d = t2->data();
            const double *tn_d = Tnew->data();
            double ssq2 = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : ssq2)
            for (int i = 0; i < o; ++i) {
                for (int a = 0; a < v; ++a) {
                    const double dia = eo[i] - ev[a];
                    const size_t row_off = static_cast<size_t>(i * v + a) * ov;
                    const double *tn_r = tn_d + row_off;
                    double *t2_r = t2_d + row_off;
                    double *vt_r = v_t2 + row_off;
                    double *et_r = e_t2 + row_off;
                    for (int j = 0; j < o; ++j) {
                        const double diaj = dia + eo[j];
                        const size_t jv = static_cast<size_t>(j) * v;
                        for (int b = 0; b < v; ++b) {
                            const size_t col = jv + b;
                            const double val = tn_r[col] / (diaj - ev[b]);
                            const double diff = val - t2_r[col];
                            ssq2 += diff * diff;
                            et_r[col] = diff;
                            vt_r[col] = val;
                            t2_r[col] = val;
                        }
                    }
                }
            }
            rms_t2 = std::sqrt(ssq2 / (static_cast<double>(ov) * static_cast<double>(ov)));
            Tnew.reset();

            ccsd_fast_diis_.update_and_extrapolate(slot, cc_mindiis_, t2_d, t1_d);
        } else {
            Tnew->apply_denom_chem(nfrzc, noccA, FockA);

            // Reset T1
            rms_t1 = t1newA->rms(t1A);
            SharedTensor2d Rt1A = std::make_shared<Tensor2d>("RT1 <I|A>", naoccA, navirA);
            Rt1A->copy(t1newA);
            Rt1A->subtract(t1A);
            t1A->copy(t1newA);

            // Reset T2
            rms_t2 = Tnew->rms(t2);
            // Error vector
            Tau = std::make_shared<Tensor2d>("RT2 (IA|JB)", naoccA, navirA, naoccA, navirA);
            Tau->copy(Tnew);
            Tau->subtract(t2);
            t2->copy(Tnew);
            Tnew.reset();

            // DIIS (OnDisk fallback)
            if (do_diis_ == 1) {
                auto RT2 = std::make_shared<Matrix>("RT2", naoccA * navirA, naoccA * navirA);
                Tau->to_matrix(RT2);
                Tau.reset();
                auto T2 = std::make_shared<Matrix>("T2", naoccA * navirA, naoccA * navirA);
                t2->to_matrix(T2);
                auto RT1 = std::make_shared<Matrix>("RT1", naoccA, navirA);
                Rt1A->to_matrix(RT1);
                Rt1A.reset();
                auto T1 = std::make_shared<Matrix>("T1", naoccA, navirA);
                t1A->to_matrix(T1);

                ccsdDiisManager->add_entry(RT2.get(), RT1.get(), T2.get(), T1.get());
                RT2.reset();
                RT1.reset();
                if (ccsdDiisManager->subspace_size() >= cc_mindiis_) ccsdDiisManager->extrapolate(T2.get(), T1.get());
                t2->set2(T2);
                t1A->set2(T1);
                T1.reset();
                T2.reset();
            } else {
                Tau.reset();
                Rt1A.reset();
            }
        }

        // Fused Energy: Ecorr = sum_{i,a,j,b} (2*Tau(ia,jb) - Tau(ib,ja)) * (ia|jb) (zero Tau/U allocation!)
        if (J_iajb_cache_) {
            const int o = naoccA, v = navirA;
            const size_t ov = static_cast<size_t>(o) * v;
            const double *t2_d = t2->data();
            const double *t1_d = t1A->data();
            const double *j_d = J_iajb_cache_->data();
            double ecorr = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : ecorr)
            for (int i = 0; i < o; ++i) {
                for (int j = 0; j < o; ++j) {
                    const double *t1i = t1_d + static_cast<size_t>(i) * v;
                    const double *t1j = t1_d + static_cast<size_t>(j) * v;
                    double loc = 0.0;
                    for (int a0 = 0; a0 < v; a0 += 32) {
                        const int a1 = std::min(v, a0 + 32);
                        for (int b0 = 0; b0 < v; b0 += 32) {
                            const int b1 = std::min(v, b0 + 32);
                            for (int a = a0; a < a1; ++a) {
                                const double t1_ia = t1i[a];
                                const double t1_ja = t1j[a];
                                const size_t row_ia = static_cast<size_t>(i * v + a) * ov + static_cast<size_t>(j) * v;
                                const double *t2_ia_j = t2_d + row_ia;
                                const double *j_ia_j = j_d + row_ia;
                                for (int b = b0; b < b1; ++b) {
                                    const double tau_iajb = t2_ia_j[b] + t1_ia * t1j[b];
                                    const double tau_ibja =
                                        t2_d[static_cast<size_t>(i * v + b) * ov + static_cast<size_t>(j) * v + a] +
                                        t1i[b] * t1_ja;
                                    loc += (2.0 * tau_iajb - tau_ibja) * j_ia_j[b];
                                }
                            }
                        }
                    }
                    ecorr += loc;
                }
            }
            Ecorr = ecorr;
        } else {
            Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
            ccsd_tau_amps(Tau, t2);
            U = std::make_shared<Tensor2d>("2*Tau(ia,jb) - Tau(ib,ja)", naoccA, navirA, naoccA, navirA);
            U->sort(1432, Tau, 1.0, 0.0);
            U->scale(-1.0);
            U->axpy(Tau, 2.0);
            Tau.reset();
            K = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IA|JB)", naoccA, navirA, naoccA, navirA);
            K->gemm(true, false, bQiaA, bQiaA, 1.0, 0.0);
            Ecorr = U->vector_dot(K);
        }
        Eccsd = Escf + Ecorr;

    }  // if (reference_ == "RESTRICTED")

    // UHF
    else if (reference_ == "UNRESTRICTED") {
        uccsd_t2AA_amps();
        uccsd_t2BB_amps();
        uccsd_t2AB_amps();
        uccsd_energy();
    }  // else if (reference_ == "UNRESTRICTED")

}  // end ccsd_t2_amps

//======================================================================
//    CCSD: u_ij^ab = 2*t_ij^ab - t_ji^ab; T(ia,jb)
//======================================================================
void DFOCC::ccsd_u2_amps(SharedTensor2d &U, SharedTensor2d &T) {
    U->sort(1432, T, 1.0, 0.0);
    U->scale(-1.0);
    U->axpy(T, 2.0);
}  // end ccsd_u2_amps

//======================================================================
//    CCSD: u_ij^ab = 2*t_ij^ab - t_ji^ab; T(ij,ab)
//======================================================================
void DFOCC::ccsd_u2_amps2(SharedTensor2d &U, SharedTensor2d &T) {
    U->sort(2134, T, 1.0, 0.0);
    U->scale(-1.0);
    U->axpy(T, 2.0);
}  // end ccsd_u2_amps2

//======================================================================
//    CCSD: T'(ib,ja) = t_ij^ab = T(ia,jb)
//======================================================================
void DFOCC::ccsd_t2_prime_amps(SharedTensor2d &U, SharedTensor2d &T) {
    U->sort(1432, T, 1.0, 0.0);
}  // end ccsd_t2_prime_amps

//======================================================================
//    CCSD: T'(ib,ja) = t_ij^ab = T(ij,ab)
//======================================================================
void DFOCC::ccsd_t2_prime_amps2(SharedTensor2d &U, SharedTensor2d &T) {
    U->sort(1423, T, 1.0, 0.0);
}  // end ccsd_t2_prime_amps2

//======================================================================
//    CCSD: Tau_ij^ab = t_ij^ab + t_i^a t_j^b
//======================================================================
void DFOCC::ccsd_tau_amps(SharedTensor2d &U, SharedTensor2d &T) {
    U->dirprd224(t1A, t1A);
    U->add(T);
}  // end ccsd_tau_amps

//======================================================================
//    CCSD: \tilde{Tau}_ij^ab = t_ij^ab + 1/2 t_i^a t_j^b
//======================================================================
void DFOCC::ccsd_tau_tilde_amps(SharedTensor2d &U, SharedTensor2d &T) {
    U->dirprd224(t1A, t1A, 0.5, 0.0);
    U->add(T);
}  // end ccsd_tau_tilde_amps

}  // namespace dfoccwave
}  // namespace psi
