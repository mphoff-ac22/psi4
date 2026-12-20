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
#include <cstring>
#include <utility>
#include <vector>

#include "psi4/libqt/qt.h"
#include "defines.h"
#include "dfocc.h"

using namespace psi;

namespace psi {
namespace dfoccwave {

void DFOCC::ccsd_WmnijT2() {
    // defs
    SharedTensor2d K, T, Tnew, U, Tau, W, X;
    SharedTensor2d M, L, I, Y, S, A;
    SharedTensor2d V, Vs, Va, Ts, Ta;

    timer_on("WmnijT2");

    // W_mnij = <mn|ij>
    W = std::make_shared<Tensor2d>("W <MN|IJ>", naoccA, naoccA, naoccA, naoccA);
    K = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IJ|KL)", naoccA, naoccA, naoccA, naoccA);
    K->gemm(true, false, bQijA, bQijA, 1.0, 0.0);
    W->sort(1324, K, 1.0, 0.0);
    K.reset();

    // W_mnij += X(im,jn) + X(jn,im) += 2Xt(im,jn)
    // X_imjn = \sum_{Q} t_im^Q b_jn^Q
    X = std::make_shared<Tensor2d>("X <MN|IJ>", naoccA, naoccA, naoccA, naoccA);
    T = std::make_shared<Tensor2d>("T1 (Q|IJ)", nQ, naoccA, naoccA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    X->gemm(true, false, T, bQijA, 1.0, 0.0);
    T.reset();
    X->symmetrize();
    W->sort(2413, X, 2.0, 1.0);
    X.reset();

    // W_mnij = \sum_{ef} Tau_ij^ef <mn|ef>
    // (+)Tau(ij, ab) = 1/2 (Tau_ij^ab + Tau_ji^ab) * (2 - \delta_{ab})
    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    U = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->sort(1324, Tau, 1.0, 0.0);
    Tau.reset();
    Ts = std::make_shared<Tensor2d>("(+)tTau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    Ta = std::make_shared<Tensor2d>("(-)tTau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    Ts->symm_col_packed4(U);
    Ta->antisymm_col_packed4(U);
    U.reset();
    // Form <mn|ef> (reuse cached (IA|JB)!)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints <IJ|AB>", naoccA, naoccA, navirA, navirA);
    if (J_iajb_cache_) {
        K->sort(1324, J_iajb_cache_, 1.0, 0.0);
    } else {
        L = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IA|JB)", naoccA, navirA, naoccA, navirA);
        L->gemm(true, false, bQiaA, bQiaA, 1.0, 0.0);
        K->sort(1324, L, 1.0, 0.0);
        L.reset();
    }
    Vs = std::make_shared<Tensor2d>("(+)V [M>=N|E>=F]", ntri_ijAA, ntri_abAA);
    Va = std::make_shared<Tensor2d>("(-)V [M>=N|E>=F]", ntri_ijAA, ntri_abAA);
    Vs->symm4(K);
    Va->antisymm4(K);
    K.reset();
    // Form S/A
    S = std::make_shared<Tensor2d>("S [M>=N|I>=J]", ntri_ijAA, ntri_ijAA);
    A = std::make_shared<Tensor2d>("A [M>=N|I>=J]", ntri_ijAA, ntri_ijAA);
    S->gemm(false, true, Vs, Ts, 1.0, 0.0);
    A->gemm(false, true, Va, Ta, 1.0, 0.0);
    Vs.reset();
    Va.reset();
// add to W(mn,ij)
#pragma omp parallel for
    for (int m = 0; m < naoccA; ++m) {
        for (int n = 0; n < naoccA; ++n) {
            int mn = index2(m, n);
            int mn2 = ij_idxAA->get(m, n);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j < naoccA; ++j) {
                    int ij = index2(i, j);
                    int ij2 = ij_idxAA->get(i, j);
                    int perm1 = (i > j) ? 1 : -1;
                    int perm2 = (m > n) ? 1 : -1;
                    double value = S->get(mn, ij) + (perm1 * perm2 * A->get(mn, ij));
                    W->add(mn2, ij2, value);
                }
            }
        }
    }
    S.reset();
    A.reset();

    // t_ij^ab <= \sum_{m,n} Tau_mn^ab Wmnij
    // (+)Tau(ij, ab) = 1/2 (Tau_ij^ab + Tau_ji^ab) * (2 - \delta_{ij})
    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ij})
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    U = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->sort(1324, Tau, 1.0, 0.0);
    Tau.reset();
    Ts->symm_row_packed4(U);
    Ta->antisymm_row_packed4(U);
    U.reset();

    // Form (+/-)W(m>=n, i>=j)
    Vs = std::make_shared<Tensor2d>("(+)W [M>=N|I>=J]", ntri_ijAA, ntri_ijAA);
    Va = std::make_shared<Tensor2d>("(-)W [M>=N|I>=J]", ntri_ijAA, ntri_ijAA);
    Vs->symm4(W);
    Va->antisymm4(W);
    W.reset();

    // Symmetric & Anti-symmetric contributions
    S = std::make_shared<Tensor2d>("S (I>=J, A>=B)", ntri_ijAA, ntri_abAA);
    A = std::make_shared<Tensor2d>("A (I>=J, A>=B)", ntri_ijAA, ntri_abAA);
    S->gemm(true, false, Vs, Ts, 1.0, 0.0);
    A->gemm(true, false, Va, Ta, 1.0, 0.0);
    Ts.reset();
    Ta.reset();
    Vs.reset();
    Va.reset();

    // T(ia,jb) <-- S(a>=b,i>=j) + A(a>=b,i>=j)
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
#pragma omp parallel for
    for (int a = 0; a < navirA; ++a) {
        for (int b = 0; b < navirA; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                int ia = ia_idxAA->get(i, a);
                for (int j = 0; j < naoccA; ++j) {
                    int jb = ia_idxAA->get(j, b);
                    int ij = index2(i, j);
                    int perm1 = (i > j) ? 1 : -1;
                    int perm2 = (a > b) ? 1 : -1;
                    double value = S->get(ij, ab) + (perm1 * perm2 * A->get(ij, ab));
                    Tnew->add(ia, jb, value);
                }
            }
        }
    }
    S.reset();
    A.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    timer_off("WmnijT2");

}  // end ccsd_WmnijT2

//======================================================================
//    WmbejT2
//======================================================================
void DFOCC::ccsd_WmbejT2() {
    // defs
    SharedTensor2d K, L, T, T1, Tnew, U, Tau, W, W2, X, Y;

    timer_on("WmbejT2");

    // W_mbej = W(me,jb)
    // W(me,jb) <= (me|jb) (reuse cached (IA|JB)!)
    W = std::make_shared<Tensor2d>("W (ME|JB)", naoccA, navirA, naoccA, navirA);
    if (J_iajb_cache_) {
        W->copy(J_iajb_cache_);
    } else {
        W->gemm(true, false, bQiaA, bQiaA, 1.0, 0.0);
    }

    // W(me,jb) <= \sum_{Q} (t_jb^Q' + 1/2 T_jb^Q) b_me^Q
    T1 = std::make_shared<Tensor2d>("T1p (Q|IA)", nQ, naoccA, navirA);
    T1->read(psio_, PSIF_DFOCC_AMPS);
    T = std::make_shared<Tensor2d>("T2 (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    U = std::make_shared<Tensor2d>("T1 + T2/2 (Q|IA)", nQ, naoccA, navirA);
    U->copy(T);
    T.reset();
    U->scale(0.5);
    U->add(T1);
    T1.reset();
    W->gemm(true, false, bQiaA, U, 1.0, 1.0);
    U.reset();

    // W(me,jb) <= -1/2 \sum_{nf} t_jn^bf X(me,nf)
    // (mf|ne) = X(me,nf) (sort: 1432) — compute X once and reuse for W' too!
    X = std::make_shared<Tensor2d>("X (IA|JB)", naoccA, navirA, naoccA, navirA);
    if (J_iajb_cache_) {
        X->sort(1432, J_iajb_cache_, 1.0, 0.0);
    } else {
        K = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IA|JB)", naoccA, navirA, naoccA, navirA);
        K->gemm(true, false, bQiaA, bQiaA, 1.0, 0.0);
        X->sort(1432, K, 1.0, 0.0);
        K.reset();
    }
    W->gemm(false, false, X, t2, -0.5, 1.0);
    // Keep W in RAM as W2 (zero disk write/read!)
    W2 = W;
    W.reset();

    // W_mbje = W'(me,jb)
    // W'(me,jb) <= <me|jb>
    W = std::make_shared<Tensor2d>("Wp (ME|JB)", naoccA, navirA, naoccA, navirA);
    L = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IJ|AB)", naoccA, naoccA, navirA, navirA);
    L->gemm(true, false, bQijA, bQabA, 1.0, 0.0);
    W->sort(1324, L, 1.0, 0.0);
    L.reset();

    // X_tmp(jm,be) <= -\sum_{Q} t_be^Q ( t_jm^Q + b_jm^Q ) + \sum_{Q} t_jm^Q b_be^Q
    T = std::make_shared<Tensor2d>("T1 (Q|IJ)", nQ, naoccA, naoccA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IJ)", nQ, naoccA, naoccA);
    K->copy(bQijA);
    K->add(T);
    SharedTensor2d T_ab = std::make_shared<Tensor2d>("T1 (Q|AB)", nQ, navirA, navirA);
    T_ab->read(psio_, PSIF_DFOCC_AMPS);
    SharedTensor2d X_ijab = std::make_shared<Tensor2d>("X (IJ|AB)", naoccA, naoccA, navirA, navirA);
    X_ijab->gemm(true, false, K, T_ab, -1.0, 0.0);
    T_ab.reset();
    K.reset();
    X_ijab->gemm(true, false, T, bQabA, 1.0, 1.0);
    T.reset();
    W->sort(2413, X_ijab, 1.0, 1.0);
    X_ijab.reset();

    // W'(me,jb) <= -1/2 \sum_{nf} t_nj^bf X(me,nf) (reusing X already sorted above!)
    T = std::make_shared<Tensor2d>("T2p (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_t2_prime_amps(T, t2);
    W->gemm(false, false, X, T, -0.5, 1.0);
    X.reset();

    // t_ij^ab <= Ct(ia,jb) + 2*Ct(ib,ja), reusing T = T2p!
    Y = std::make_shared<Tensor2d>("C2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Y->gemm(false, false, T, W, -1.0, 0.0);
    T.reset();
    X = std::make_shared<Tensor2d>("C2+D2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    X->sort(1432, Y, 1.0, 0.0);
    X->axpy(Y, 0.5);
    Y.reset();

    // t_ij^ab <= D(ia,jb) + D(jb,ia)
    // D_ij^ab = 1/2 \sum_{me} u_im^ae [2*W(me,jb) - W'(me,jb)]
    Y = std::make_shared<Tensor2d>("2*W-W' (ME|JB)", naoccA, navirA, naoccA, navirA);
    Y->axpy(W, -1.0);
    W.reset();
    Y->axpy(W2, 2.0);
    W2.reset();
    U = std::make_shared<Tensor2d>("U2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_u2_amps(U, t2);
    X->gemm(false, false, U, Y, 0.5, 1.0);
    U.reset();
    Y.reset();
    X->symmetrize();
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew->axpy(X, 2.0);
    X.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    timer_off("WmbejT2");

}  // end ccsd_WmbejT2

//======================================================================
//    WijamT2
//======================================================================
void DFOCC::ccsd_WijamT2() {
    // defs
    SharedTensor2d K, M, L, I, T, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta;

    timer_on("WijamT2");

    // W_ijam = W(ij,am)
    W = std::make_shared<Tensor2d>("W (IJ|AM)", naoccA, naoccA, navirA, naoccA);

    // W_ijam = \sum_{ef} Tau_ij^ef <am|ef>
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    // (+)Tau(ij, ab) = 1/2 (Tau_ij^ab + Tau_ji^ab) * (2 - \delta_{ab})
    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    U = std::make_shared<Tensor2d>("(+)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
#pragma omp parallel for
    for (int i = 0; i < naoccA; ++i) {
        for (int j = 0; j <= i; ++j) {
            int ij = index2(i, j);
            for (int a = 0; a < navirA; ++a) {
                int ia = ia_idxAA->get(i, a);
                int ja = ia_idxAA->get(j, a);
                for (int b = 0; b <= a; ++b) {
                    double perm = (a == b ? 1.0 : 2.0);
                    int ab = index2(a, b);
                    int jb = ia_idxAA->get(j, b);
                    int ib = ia_idxAA->get(i, b);
                    double value1 = 0.5 * perm * (Tau->get(ia, jb) + Tau->get(ja, ib));
                    double value2 = 0.5 * perm * (Tau->get(ia, jb) - Tau->get(ja, ib));
                    U->set(ij, ab, value1);
                    T->set(ij, ab, value2);
                }
            }
        }
    }
    Tau.reset();

    // Read B(Q,ab)
    L = std::make_shared<Tensor2d>("DF_BASIS_CC B (IA|Q)", naoccA * navirA, nQ);
    L = bQiaA->transpose();
    I = std::make_shared<Tensor2d>("I[M] <AE|F>", navirA * navirA, navirA);

    // Symmetric & Anti-symmetric contributions
    Vs = std::make_shared<Tensor2d>("(+)V[M] (A, E>=F)", navirA, ntri_abAA);
    Va = std::make_shared<Tensor2d>("(-)V[M] (A, E>=F)", navirA, ntri_abAA);
    S = std::make_shared<Tensor2d>("S (AM, I>=J)", navirA, ntri_ijAA);
    A = std::make_shared<Tensor2d>("A (AM, I>=J)", navirA, ntri_ijAA);
    // Main loop
    for (int m = 0; m < naoccA; ++m) {
        // Form V[m](ae,f) = \sum_{Q} b(Q,ae) B(mfQ)
        I->contract(true, true, navirA * navirA, navirA, nQ, bQabA, L, 0, m * navirA * nQ, 1.0, 0.0);

// Form (+)V[m](a, e>=f)
#pragma omp parallel for
        for (int a = 0; a < navirA; ++a) {
            for (int e = 0; e < navirA; ++e) {
                int ae = ab_idxAA->get(a, e);
                for (int f = 0; f <= e; ++f) {
                    int af = ab_idxAA->get(a, f);
                    int ef = index2(e, f);
                    double value1 = 0.5 * (I->get(ae, f) + I->get(af, e));
                    double value2 = 0.5 * (I->get(ae, f) - I->get(af, e));
                    Vs->set(a, ef, value1);
                    Va->set(a, ef, value2);
                }
            }
        }

        // Form S[m](a, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V[m](a, e>=f)
        S->gemm(false, true, Vs, U, 1.0, 0.0);
        A->gemm(false, true, Va, T, 1.0, 0.0);

// Form S(am,ij) & A(ab,ij)-->W(ijam)
#pragma omp parallel for
        for (int a = 0; a < navirA; ++a) {
            int am = ai_idxAA->get(a, m);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j < naoccA; ++j) {
                    int ij = ij_idxAA->get(i, j);
                    int ij2 = index2(i, j);
                    int perm = (i > j) ? 1 : -1;
                    double value = S->get(a, ij2) + (perm * A->get(a, ij2));
                    W->set(ij, am, value);
                }
            }
        }
    }
    I.reset();
    Vs.reset();
    Va.reset();
    U.reset();
    T.reset();
    S.reset();
    A.reset();
    L.reset();

    // Y(ij,ab) <= -\sum_{m} t_m^b Wijam
    // X(ia,jb) = Y(ij,ab)
    // t_ij^ab <= X(ia,jb) + X(jb,ia)
    Y = std::make_shared<Tensor2d>("Y <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Y->contract(false, false, naoccA * naoccA * navirA, navirA, naoccA, W, t1A, -1.0, 0.0);
    W.reset();
    X = std::make_shared<Tensor2d>("X (IA|JB)", naoccA, navirA, naoccA, navirA);
    X->sort(1324, Y, 1.0, 0.0);
    Y.reset();
    X->symmetrize();
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew->axpy(X, 2.0);
    X.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    timer_off("WijamT2");

}  // end ccsd_WijamT2

//======================================================================
//    WijamT2: HIGH MEMORY
//======================================================================
void DFOCC::ccsd_WijamT2_high_mem() {
    // defs
    SharedTensor2d K, T, Tnew, U, Tau, W, X, Y, S, A, J;

    timer_on("WijamT2");

    const long int o = naoccA;
    const long int v = navirA;
    const long int ov = o * v;
    const long int otri = ntri_ijAA;
    const long int vtri = ntri_abAA;

    // Early exit if t1A is identically zero (e.g., canonical RHF iter 1)
    const double *t1_d = t1A->data();
    double t1_max = 0.0;
    for (long int idx = 0; idx < ov; ++idx) {
        const double av = std::fabs(t1_d[idx]);
        if (av > t1_max) t1_max = av;
    }
    if (t1_max == 0.0) {
        timer_off("WijamT2");
        return;
    }

    // W_ijam = \sum_{ef} Tau_ij^ef <am|ef>
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    // (+)Tau(ij, ab) = 1/2 (Tau_ij^ab + Tau_ji^ab) * (2 - \delta_{ab})
    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    U = std::make_shared<Tensor2d>("(+)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    const double *tau_d = Tau->data();
    double *u_d = U->data();
    double *t_d = T->data();
#pragma omp parallel for collapse(2) schedule(static)
    for (long int i = 0; i < o; ++i) {
        for (long int a = 0; a < v; ++a) {
            const long int ia = i * v + a;
            const double *tau_ia = tau_d + ia * ov;
            const long int ab_off = a * (a + 1) / 2;
            for (long int j = 0; j <= i; ++j) {
                const long int ij = i * (i + 1) / 2 + j;
                const long int ja = j * v + a;
                const double *tau_ja = tau_d + ja * ov;
                const double *tau_ia_j = tau_ia + j * v;
                const double *tau_ja_i = tau_ja + i * v;
                double *u_row = u_d + ij * vtri + ab_off;
                double *t_row = t_d + ij * vtri + ab_off;
                for (long int b = 0; b < a; ++b) {
                    const double v1 = tau_ia_j[b];
                    const double v2 = tau_ja_i[b];
                    u_row[b] = v1 + v2;
                    t_row[b] = v1 - v2;
                }
                const double vd = tau_ia_j[a];
                u_row[a] = vd;
                t_row[a] = 0.0;
            }
        }
    }
    Tau.reset();

    // Helper: pack K(nQ, vtri) directly from in-memory bQabA without ever resetting/reloading bQabA from disk
    auto get_bQab_tri = [&]() -> SharedTensor2d {
        SharedTensor2d Ktri = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
        if (bQabA) {
            const double *bsrc = bQabA->data();
            double *kdst = Ktri->data();
            const long int vv = v * v;
#pragma omp parallel for schedule(static)
            for (long int Q = 0; Q < nQ; ++Q) {
                const double *bq = bsrc + static_cast<size_t>(Q) * vv;
                double *kq = kdst + static_cast<size_t>(Q) * vtri;
                for (long int e = 0; e < v; ++e) {
                    std::memcpy(kq + e * (e + 1) / 2, bq + e * v, static_cast<size_t>(e + 1) * sizeof(double));
                }
            }
        } else {
            Ktri->read(psio_, PSIF_DFOCC_INTS);
        }
        return Ktri;
    };

    // Build constant NUMA-interleaved Vs_amef_cache_ & Va_amef_cache_ ONCE if <= 15% RAM (zero per-iter rebuild/I/O!)
    if (!wijam_cache_tried_) {
        wijam_cache_tried_ = true;
        const size_t n_one = static_cast<size_t>(ov) * static_cast<size_t>(vtri);
        const size_t bytes_both = 2UL * n_one * sizeof(double);
        const size_t budget = static_cast<size_t>(0.15 * static_cast<double>(memory));
        if (bytes_both <= budget) {
            K = get_bQab_tri();
            J = std::make_shared<Tensor2d>("J (MF, A>=E)", naoccA * navirA, ntri_abAA);
            J->gemm(true, false, bQiaA, K, 1.0, 0.0);
            K.reset();

            Vs_amef_cache_.reset(new double[n_one]);
            Va_amef_cache_.reset(new double[n_one]);
            Vs_amef_cache_size_ = n_one;
            double *vs_p = Vs_amef_cache_.get();
            double *va_p = Va_amef_cache_.get();
#pragma omp parallel for schedule(static, 262144)
            for (size_t idx = 0; idx < n_one; ++idx) {
                vs_p[idx] = 0.0;
                va_p[idx] = 0.0;
            }
            const double *j_d = J->data();
#pragma omp parallel for collapse(2) schedule(static)
            for (long int a = 0; a < v; ++a) {
                for (long int m = 0; m < o; ++m) {
                    const long int am = a * o + m;
                    double *vs_row = vs_p + static_cast<size_t>(am) * vtri;
                    double *va_row = va_p + static_cast<size_t>(am) * vtri;
                    const double *jm_base = j_d + static_cast<size_t>(m * v) * vtri;
                    for (long int e = 0; e < v; ++e) {
                        const long int ae = (a >= e) ? (a * (a + 1) / 2 + e) : (e * (e + 1) / 2 + a);
                        const double *jme = jm_base + static_cast<size_t>(e) * vtri;
                        const long int ef_off = e * (e + 1) / 2;
                        for (long int f = 0; f <= e; ++f) {
                            const long int af = (a >= f) ? (a * (a + 1) / 2 + f) : (f * (f + 1) / 2 + a);
                            const double v_ef = jm_base[static_cast<size_t>(f) * vtri + ae];
                            const double v_fe = jme[af];
                            vs_row[ef_off + f] = 0.5 * (v_ef + v_fe);
                            va_row[ef_off + f] = 0.5 * (v_ef - v_fe);
                        }
                    }
                }
            }
            J.reset();
        }
    }

    // Form S(am, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V(am, e>=f)
    S = std::make_shared<Tensor2d>("S (AM, I>=J)", navirA * naoccA, ntri_ijAA);
    A = std::make_shared<Tensor2d>("A (AM, I>=J)", navirA * naoccA, ntri_ijAA);

    if (Vs_amef_cache_ && Va_amef_cache_) {
        C_DGEMM('n', 't', ov, otri, vtri, 1.0, Vs_amef_cache_.get(), vtri, u_d, vtri, 0.0, S->data(), otri);
        C_DGEMM('n', 't', ov, otri, vtri, 1.0, Va_amef_cache_.get(), vtri, t_d, vtri, 0.0, A->data(), otri);
    } else {
        // Scalable memory-bounded fallback: stream a-blocks in RAM without allocating O(o*v^4) or reloading bQabA!
        K = get_bQab_tri();
        J = std::make_shared<Tensor2d>("J (MF, A>=E)", naoccA * navirA, ntri_abAA);
        J->gemm(true, false, bQiaA, K, 1.0, 0.0);
        K.reset();
        const double *j_d = J->data();
        const long int max_chunk_rows =
            std::max<long int>(1L, static_cast<long int>((256UL * 1024UL * 1024UL) /
                                                         (2UL * static_cast<size_t>(vtri) * sizeof(double))));
        const long int Ba = std::max<long int>(1L, std::min<long int>(v, max_chunk_rows / std::max<long int>(1L, o)));
        std::vector<double> vs_blk(static_cast<size_t>(Ba * o) * vtri);
        std::vector<double> va_blk(static_cast<size_t>(Ba * o) * vtri);
        for (long int a0 = 0; a0 < v; a0 += Ba) {
            const long int na = std::min<long int>(Ba, v - a0);
#pragma omp parallel for collapse(2) schedule(static)
            for (long int al = 0; al < na; ++al) {
                for (long int m = 0; m < o; ++m) {
                    const long int a = a0 + al;
                    const long int row = al * o + m;
                    double *vs_row = vs_blk.data() + static_cast<size_t>(row) * vtri;
                    double *va_row = va_blk.data() + static_cast<size_t>(row) * vtri;
                    const double *jm_base = j_d + static_cast<size_t>(m * v) * vtri;
                    for (long int e = 0; e < v; ++e) {
                        const long int ae = (a >= e) ? (a * (a + 1) / 2 + e) : (e * (e + 1) / 2 + a);
                        const double *jme = jm_base + static_cast<size_t>(e) * vtri;
                        const long int ef_off = e * (e + 1) / 2;
                        for (long int f = 0; f <= e; ++f) {
                            const long int af = (a >= f) ? (a * (a + 1) / 2 + f) : (f * (f + 1) / 2 + a);
                            const double v_ef = jm_base[static_cast<size_t>(f) * vtri + ae];
                            const double v_fe = jme[af];
                            vs_row[ef_off + f] = 0.5 * (v_ef + v_fe);
                            va_row[ef_off + f] = 0.5 * (v_ef - v_fe);
                        }
                    }
                }
            }
            C_DGEMM('n', 't', na * o, otri, vtri, 1.0, vs_blk.data(), vtri, u_d, vtri, 0.0,
                    S->data() + static_cast<size_t>(a0 * o) * otri, otri);
            C_DGEMM('n', 't', na * o, otri, vtri, 1.0, va_blk.data(), vtri, t_d, vtri, 0.0,
                    A->data() + static_cast<size_t>(a0 * o) * otri, otri);
        }
        J.reset();
    }
    U.reset();
    T.reset();

    // Form S(am,ij) & A(am,ij)-->W(ij,am)
    W = std::make_shared<Tensor2d>("W (IJ|AM)", naoccA, naoccA, navirA, naoccA);
    const double *s_d = S->data();
    const double *a_d = A->data();
    double *w_d = W->data();
#pragma omp parallel for collapse(2) schedule(static)
    for (long int i = 0; i < o; ++i) {
        for (long int j = 0; j < o; ++j) {
            const long int ij = i * o + j;
            const long int ij2 = (i >= j) ? (i * (i + 1) / 2 + j) : (j * (j + 1) / 2 + i);
            const double perm = (i > j) ? 1.0 : -1.0;
            double *w_row = w_d + static_cast<size_t>(ij) * ov;
            for (long int am = 0; am < ov; ++am) {
                w_row[am] = s_d[am * otri + ij2] + perm * a_d[am * otri + ij2];
            }
        }
    }
    S.reset();
    A.reset();

    // Y(ij,ab) <= -\sum_{m} t_m^b Wijam
    // X(ia,jb) = Y(ij,ab)
    // t_ij^ab <= X(ia,jb) + X(jb,ia)
    Y = std::make_shared<Tensor2d>("Y <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Y->contract(false, false, naoccA * naoccA * navirA, navirA, naoccA, W, t1A, -1.0, 0.0);
    W.reset();
    X = std::make_shared<Tensor2d>("X (IA|JB)", naoccA, navirA, naoccA, navirA);
    X->sort(1324, Y, 1.0, 0.0);
    Y.reset();
    X->symmetrize();
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew->axpy(X, 2.0);
    X.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    timer_off("WijamT2");

}  // end ccsd_WijamT2_high_mem

//======================================================================
//    WabefT2
//======================================================================
void DFOCC::ccsd_WabefT2() {
    // defs
    SharedTensor2d K, M, L, I, T, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta;

    timer_on("WabefT2");

    // t_ij^ab <= \sum_{ef} Tau_ij^ef <ab|ef>
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    // (+)Tau(ij, ab) = 1/2 (Tau_ij^ab + Tau_ji^ab) * (2 - \delta_{ab})
    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    U = std::make_shared<Tensor2d>("(+)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
#pragma omp parallel for
    for (int i = 0; i < naoccA; ++i) {
        for (int j = 0; j <= i; ++j) {
            int ij = index2(i, j);
            for (int a = 0; a < navirA; ++a) {
                int ia = ia_idxAA->get(i, a);
                int ja = ia_idxAA->get(j, a);
                for (int b = 0; b <= a; ++b) {
                    double perm = (a == b ? 1.0 : 2.0);
                    int ab = index2(a, b);
                    int jb = ia_idxAA->get(j, b);
                    int ib = ia_idxAA->get(i, b);
                    double value1 = 0.5 * perm * (Tau->get(ia, jb) + Tau->get(ja, ib));
                    double value2 = 0.5 * perm * (Tau->get(ia, jb) - Tau->get(ja, ib));
                    U->set(ij, ab, value1);
                    T->set(ij, ab, value2);
                }
            }
        }
    }
    Tau.reset();

    // Read B(Q,ab)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (AB|Q)", navirA * navirA, nQ);
    K = bQabA->transpose();
    bQabA.reset();

    // malloc
    I = std::make_shared<Tensor2d>("I[A] <BF|E>", navirA * navirA, navirA);
    Vs = std::make_shared<Tensor2d>("(+)V[A] (B, E>=F)", navirA, ntri_abAA);
    Va = std::make_shared<Tensor2d>("(-)V[A] (B, E>=F)", navirA, ntri_abAA);
    Ts = std::make_shared<Tensor2d>("(+)T[A] (B, I>=J)", navirA, ntri_ijAA);
    Ta = std::make_shared<Tensor2d>("(-)T[B] (B, I>=J)", navirA, ntri_ijAA);

    // Symmetric & Anti-symmetric contributions
    S = std::make_shared<Tensor2d>("S (A>=B, I>=J)", ntri_abAA, ntri_ijAA);
    A = std::make_shared<Tensor2d>("A (A>=B, I>=J)", ntri_abAA, ntri_ijAA);
    // Main loop
    for (int a = 0; a < navirA; ++a) {
        int nb = a + 1;

        // Form V[a](bf,e) = \sum_{Q} B(bfQ)*B(aeQ) cost = V^4N/2
        I->contract(false, true, navirA * nb, navirA, nQ, K, K, 0, a * navirA * nQ, 1.0, 0.0);

// Form (+)V[a](b, e>=f)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            for (int e = 0; e < navirA; ++e) {
                int be = e + (b * navirA);
                for (int f = 0; f <= e; ++f) {
                    int ef = index2(e, f);
                    int bf = f + (b * navirA);
                    double value1 = 0.5 * (I->get(bf, e) + I->get(be, f));
                    double value2 = 0.5 * (I->get(bf, e) - I->get(be, f));
                    Vs->set(b, ef, value1);
                    Va->set(b, ef, value2);
                }
            }
        }

        // Form T[a](b, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V[a](b, e>=f)
        Ts->contract(false, true, nb, ntri_ijAA, ntri_abAA, Vs, U, 1.0, 0.0);
        Ta->contract(false, true, nb, ntri_ijAA, ntri_abAA, Va, T, 1.0, 0.0);

// Form S(ij,ab) & A(ij,ab)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j <= i; ++j) {
                    int ij = index2(i, j);
                    S->add(ab, ij, Ts->get(b, ij));
                    A->add(ab, ij, Ta->get(b, ij));
                }
            }
        }
    }
    K.reset();
    I.reset();
    Vs.reset();
    Va.reset();
    Ts.reset();
    Ta.reset();
    U.reset();
    T.reset();

    // T(ia,jb) <-- S(a>=b,i>=j) + A(a>=b,i>=j)
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
#pragma omp parallel for
    for (int a = 0; a < navirA; ++a) {
        for (int b = 0; b < navirA; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                int ia = ia_idxAA->get(i, a);
                for (int j = 0; j < naoccA; ++j) {
                    int jb = ia_idxAA->get(j, b);
                    int ij = index2(i, j);
                    int perm1 = (i > j) ? 1 : -1;
                    int perm2 = (a > b) ? 1 : -1;
                    double value = S->get(ab, ij) + (perm1 * perm2 * A->get(ab, ij));
                    Tnew->add(ia, jb, value);
                }
            }
        }
    }
    S.reset();
    A.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    // Read B(Q,ab)
    bQabA = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, navirA, navirA);
    bQabA->read(psio_, PSIF_DFOCC_INTS, true, true);

    timer_off("WabefT2");

}  // end ccsd_WabefT2

//======================================================================
//    WabefT2: 2nd version, consistent with Scuseria & Schaefer
//======================================================================
void DFOCC::ccsd_Wabef2T2() {
    // defs
    SharedTensor2d K, M, L, I, T, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta, J, T1;

    timer_on("WabefT2");

    // t_ij^ab <= \sum_{ef} Tau_ij^ef W_abef
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    // (+)Tau(ij, ab) = 1/2 (Tau_ij^ab + Tau_ji^ab) * (2 - \delta_{ab})
    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    U = std::make_shared<Tensor2d>("(+)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
#pragma omp parallel for
    for (int i = 0; i < naoccA; ++i) {
        for (int j = 0; j <= i; ++j) {
            int ij = index2(i, j);
            for (int a = 0; a < navirA; ++a) {
                int ia = ia_idxAA->get(i, a);
                int ja = ia_idxAA->get(j, a);
                for (int b = 0; b <= a; ++b) {
                    double perm = (a == b ? 1.0 : 2.0);
                    int ab = index2(a, b);
                    int jb = ia_idxAA->get(j, b);
                    int ib = ia_idxAA->get(i, b);
                    double value1 = 0.5 * perm * (Tau->get(ia, jb) + Tau->get(ja, ib));
                    double value2 = 0.5 * perm * (Tau->get(ia, jb) - Tau->get(ja, ib));
                    U->set(ij, ab, value1);
                    T->set(ij, ab, value2);
                }
            }
        }
    }
    Tau.reset();

    // Read B(Q,ab) and B(Q,ia)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (AB|Q)", navirA * navirA, nQ);
    K = bQabA->transpose();
    // bQabA.reset();
    // T1Q
    X = std::make_shared<Tensor2d>("T1 (Q|AB)", nQ, navirA, navirA);
    X->read(psio_, PSIF_DFOCC_AMPS);
    Y = std::make_shared<Tensor2d>("T1 (AB|Q)", navirA * navirA, nQ);
    Y = X->transpose();
    X.reset();
    X = std::make_shared<Tensor2d>("B-T1 (AB|Q)", navirA * navirA, nQ);
    X->copy(K);
    X->subtract(Y);
    Y.reset();
    // B(iaQ) — reuse in-core bQiaA if available!
    if (bQiaA) {
        L = bQiaA->transpose();
    } else {
        M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
        M->read(psio_, PSIF_DFOCC_INTS);
        L = M->transpose();
        M.reset();
    }
    // T(a,i)
    T1 = std::make_shared<Tensor2d>("T1 (A|I)", navirA, naoccA);
    T1 = t1A->transpose();

    // malloc
    I = std::make_shared<Tensor2d>("I[A] <BF|E>", navirA * navirA, navirA);
    J = std::make_shared<Tensor2d>("J[A] <MF|E>", naoccA * navirA, navirA);
    Vs = std::make_shared<Tensor2d>("(+)V[A] (B, E>=F)", navirA, ntri_abAA);
    Va = std::make_shared<Tensor2d>("(-)V[A] (B, E>=F)", navirA, ntri_abAA);
    Ts = std::make_shared<Tensor2d>("(+)T[A] (B, I>=J)", navirA, ntri_ijAA);
    Ta = std::make_shared<Tensor2d>("(-)T[B] (B, I>=J)", navirA, ntri_ijAA);

    // Symmetric & Anti-symmetric contributions
    S = std::make_shared<Tensor2d>("S (A>=B, I>=J)", ntri_abAA, ntri_ijAA);
    A = std::make_shared<Tensor2d>("A (A>=B, I>=J)", ntri_abAA, ntri_ijAA);
    // Main loop
    for (int a = 0; a < navirA; ++a) {
        int nb = a + 1;

        // Form J[a](bf,e) = \sum_{Q} B(bfQ)*[B(aeQ)-T(aeQ)] cost = V^4N/2
        I->contract(false, true, navirA * nb, navirA, nQ, K, X, 0, a * navirA * nQ, 1.0, 0.0);

        // Form J[a](mf,e) = \sum_{Q} B(mfQ)*B(aeQ) cost = OV^3N
        J->contract(false, true, navirA * naoccA, navirA, nQ, L, K, 0, a * navirA * nQ, 1.0, 0.0);

        // J[a](b,fe) -= \sum_{m} t(b,m) * J[a](m,fe)
        I->contract(false, false, nb, navirA * navirA, naoccA, T1, J, -1.0, 1.0);

// Form (+)V[a](b, e>=f)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            for (int e = 0; e < navirA; ++e) {
                int be = e + (b * navirA);
                for (int f = 0; f <= e; ++f) {
                    int ef = index2(e, f);
                    int bf = f + (b * navirA);
                    double value1 = 0.5 * (I->get(bf, e) + I->get(be, f));
                    double value2 = 0.5 * (I->get(bf, e) - I->get(be, f));
                    Vs->set(b, ef, value1);
                    Va->set(b, ef, value2);
                }
            }
        }

        // Form T[a](b, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V[a](b, e>=f)
        Ts->contract(false, true, nb, ntri_ijAA, ntri_abAA, Vs, U, 1.0, 0.0);
        Ta->contract(false, true, nb, ntri_ijAA, ntri_abAA, Va, T, 1.0, 0.0);

// Form S(ij,ab) & A(ij,ab)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j <= i; ++j) {
                    int ij = index2(i, j);
                    S->add(ab, ij, Ts->get(b, ij));
                    A->add(ab, ij, Ta->get(b, ij));
                }
            }
        }
    }
    K.reset();
    I.reset();
    X.reset();
    Vs.reset();
    Va.reset();
    Ts.reset();
    Ta.reset();
    U.reset();
    T.reset();
    J.reset();
    L.reset();
    T1.reset();

    // T(ia,jb) <-- S(a>=b,i>=j) + A(a>=b,i>=j)
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
#pragma omp parallel for
    for (int a = 0; a < navirA; ++a) {
        for (int b = 0; b < navirA; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                int ia = ia_idxAA->get(i, a);
                for (int j = 0; j < naoccA; ++j) {
                    int jb = ia_idxAA->get(j, b);
                    int ij = index2(i, j);
                    int perm1 = (i > j) ? 1 : -1;
                    int perm2 = (a > b) ? 1 : -1;
                    double value = S->get(ab, ij) + (perm1 * perm2 * A->get(ab, ij));
                    Tnew->add(ia, jb, value);
                }
            }
        }
    }
    S.reset();
    A.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    // Read B(Q,ab)
    // bQabA = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, navirA, navirA);
    // bQabA->read(psio_, PSIF_DFOCC_INTS, true, true);

    timer_off("WabefT2");

}  // end ccsd_Wabef2T2

//======================================================================
//    Build static packed Vpm_abef_cache_ (upper = Vp, strictly lower = Vm)
//    ONCE via blocked GEMMs; reused by CCSD and CCSDL!
//======================================================================
void DFOCC::build_vpm_abef_cache() {
    if (Vpm_abef_cache_) return;

    const long int v = navirA;
    const long int vtri = ntri_abAA;

    // Form B(v, v, nQ) from in-core bQabA or disk B (Q|A>=B)
    std::vector<double> bvv_t(static_cast<size_t>(v) * v * nQ);
    if (df_ints_incore && bQabA) {
        const double *bsrc = bQabA->data();
#pragma omp parallel for schedule(static)
        for (long int ab = 0; ab < v * v; ++ab) {
            double *dst = bvv_t.data() + ab * nQ;
            for (long int q = 0; q < nQ; ++q) {
                dst[q] = bsrc[static_cast<size_t>(q) * v * v + ab];
            }
        }
    } else {
        SharedTensor2d K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
        K->read(psio_, PSIF_DFOCC_INTS);
        const double *kd = K->data();
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b <= a; ++b) {
                const long int ab = a * (a + 1) / 2 + b;
                double *dst_ab = bvv_t.data() + (a * v + b) * nQ;
                double *dst_ba = bvv_t.data() + (b * v + a) * nQ;
                for (long int q = 0; q < nQ; ++q) {
                    const double val = kd[static_cast<size_t>(q) * vtri + ab];
                    dst_ab[q] = val;
                    if (a != b) dst_ba[q] = val;
                }
            }
        }
    }

    Vpm_abef_cache_size_ = static_cast<size_t>(vtri) * vtri;
    Vpm_abef_cache_.reset(new double[Vpm_abef_cache_size_]);
#pragma omp parallel for schedule(static, 262144)
    for (size_t idx = 0; idx < Vpm_abef_cache_size_; ++idx) {
        Vpm_abef_cache_[idx] = 0.0;
    }
    Vp_abef_diag_.assign(static_cast<size_t>(vtri), 0.0);
    Vm_abef_diag_.assign(static_cast<size_t>(vtri), 0.0);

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

    auto pack_B = [&](long int X, long int Y, std::vector<double> &dst) {
        const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
        const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
#pragma omp parallel for schedule(static)
        for (long int xl = 0; xl < bX; ++xl) {
            std::memcpy(dst.data() + xl * bY * nQ, bvv_t.data() + ((x0 + xl) * v + y0) * nQ,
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
                        const double *m1_row = M1.data() + (al * bC + cl) * (bB * bD) + bl * bD;
                        for (long int dl = 0; dl < dl_max; ++dl) {
                            const long int d = d0 + dl;
                            const long int q = c * (c + 1) / 2 + d;
                            if (same_blk && q > p) continue;
                            const double x1 = m1_row[dl];
                            const double x2 = M2[(al * bD + dl) * (bB * bC) + bl * bC + cl];
                            const double vp = 0.5 * (x1 + x2);
                            const double vm = 0.5 * (x1 - x2);
                            if (p == q) {
                                Vp_abef_diag_[p] = vp;
                                Vm_abef_diag_[p] = vm;
                            } else if (p < q) {
                                Vpm_abef_cache_[static_cast<size_t>(p) * vtri + q] = vp;
                                Vpm_abef_cache_[static_cast<size_t>(q) * vtri + p] = vm;
                            } else {
                                Vpm_abef_cache_[static_cast<size_t>(q) * vtri + p] = vp;
                                Vpm_abef_cache_[static_cast<size_t>(p) * vtri + q] = vm;
                            }
                        }
                    }
                }
            }
        }
    }
}

void DFOCC::contract_vpm_abef(const double *amp_d, double *res_d) {
    const long int o = naoccA;
    const long int v = navirA;
    const long int ov = o * v;
    const long int otri = ntri_ijAA;
    const long int vtri = ntri_abAA;

    const size_t n_vpm_ws = static_cast<size_t>(vtri) * otri;
    if (vpm_tp_buf_.size() != n_vpm_ws) {
        vpm_tp_buf_.resize(n_vpm_ws);
        vpm_tm_buf_.resize(n_vpm_ws);
        vpm_s_buf_.resize(n_vpm_ws);
        vpm_a_buf_.resize(n_vpm_ws);
    }
    auto &Tp = vpm_tp_buf_;
    auto &Tm = vpm_tm_buf_;
    auto &S_all = vpm_s_buf_;
    auto &A_all = vpm_a_buf_;

#pragma omp parallel for schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int b = 0; b <= a; ++b) {
            const long int ab = a * (a + 1) / 2 + b;
            const double perm = (a == b ? 0.5 : 1.0);
            double *tp_row = Tp.data() + ab * otri;
            double *tm_row = Tm.data() + ab * otri;
            long int ij = 0;
            for (long int i = 0; i < o; ++i) {
                for (long int j = 0; j <= i; ++j, ++ij) {
                    const double v1 = amp_d[(i * v + a) * ov + j * v + b];
                    const double v2 = amp_d[(j * v + a) * ov + i * v + b];
                    tp_row[ij] = perm * (v1 + v2);
                    tm_row[ij] = (a == b) ? 0.0 : (v1 - v2);
                }
            }
        }
    }

    build_vpm_abef_cache();

    // Blocked symmetric-panel C_DGEMM (B = 16384): replaces ~95% of C_DSYMM FLOPs with faster C_DGEMM at zero extra RAM
    auto symm_blocked_gemm = [&](char uplo, double *Vmat, const double *Xmat, double *Ymat) {
        constexpr long int B = 16384L;
        if (vtri <= B) {
            C_DSYMM('L', uplo, vtri, otri, 1.0, Vmat, vtri, const_cast<double *>(Xmat), otri, 0.0, Ymat, otri);
            return;
        }
        const size_t ny = static_cast<size_t>(vtri) * otri;
#pragma omp parallel for schedule(static, 65536)
        for (size_t idx = 0; idx < ny; ++idx) Ymat[idx] = 0.0;
        if (uplo == 'U') {
            for (long int i0 = 0; i0 < vtri; i0 += B) {
                const long int bI = std::min<long int>(B, vtri - i0);
                const long int i1 = i0 + bI;
                C_DSYMM('L', 'U', bI, otri, 1.0, Vmat + static_cast<size_t>(i0) * vtri + i0, vtri,
                        const_cast<double *>(Xmat + i0 * otri), otri, 1.0, Ymat + i0 * otri, otri);
                if (i1 < vtri) {
                    const long int rem = vtri - i1;
                    double *Vpanel = Vmat + static_cast<size_t>(i0) * vtri + i1;
                    C_DGEMM('n', 'n', bI, otri, rem, 1.0, Vpanel, vtri, const_cast<double *>(Xmat + i1 * otri), otri,
                            1.0, Ymat + i0 * otri, otri);
                    C_DGEMM('t', 'n', rem, otri, bI, 1.0, Vpanel, vtri, const_cast<double *>(Xmat + i0 * otri), otri,
                            1.0, Ymat + i1 * otri, otri);
                }
            }
        } else {
            for (long int i0 = 0; i0 < vtri; i0 += B) {
                const long int bI = std::min<long int>(B, vtri - i0);
                C_DSYMM('L', 'L', bI, otri, 1.0, Vmat + static_cast<size_t>(i0) * vtri + i0, vtri,
                        const_cast<double *>(Xmat + i0 * otri), otri, 1.0, Ymat + i0 * otri, otri);
                if (i0 > 0) {
                    double *Vpanel = Vmat + static_cast<size_t>(i0) * vtri;
                    C_DGEMM('n', 'n', bI, otri, i0, 1.0, Vpanel, vtri, const_cast<double *>(Xmat), otri, 1.0,
                            Ymat + i0 * otri, otri);
                    C_DGEMM('t', 'n', i0, otri, bI, 1.0, Vpanel, vtri, const_cast<double *>(Xmat + i0 * otri), otri,
                            1.0, Ymat, otri);
                }
            }
        }
    };

#pragma omp parallel for schedule(static)
    for (long int p = 0; p < vtri; ++p) {
        Vpm_abef_cache_[static_cast<size_t>(p) * vtri + p] = Vp_abef_diag_[p];
    }
    symm_blocked_gemm('U', Vpm_abef_cache_.get(), Tp.data(), S_all.data());

#pragma omp parallel for schedule(static)
    for (long int p = 0; p < vtri; ++p) {
        Vpm_abef_cache_[static_cast<size_t>(p) * vtri + p] = Vm_abef_diag_[p];
    }
    symm_blocked_gemm('L', Vpm_abef_cache_.get(), Tm.data(), A_all.data());

#pragma omp parallel for schedule(static)
    for (long int a = 0; a < v; ++a) {
        for (long int b = 0; b <= a; ++b) {
            const long int ab = a * (a + 1) / 2 + b;
            const double *s_row = S_all.data() + ab * otri;
            const double *a_row = A_all.data() + ab * otri;
            long int ij = 0;
            for (long int i = 0; i < o; ++i) {
                for (long int j = 0; j <= i; ++j, ++ij) {
                    const double sp = s_row[ij] + a_row[ij];
                    const double sm = s_row[ij] - a_row[ij];
                    res_d[(i * v + a) * ov + j * v + b] += sp;
                    if (i != j) res_d[(j * v + a) * ov + i * v + b] += sm;
                    if (a != b) {
                        res_d[(i * v + b) * ov + j * v + a] += sm;
                        if (i != j) res_d[(j * v + b) * ov + i * v + a] += sp;
                    }
                }
            }
        }
    }
}

//======================================================================
//    WabefT2: High memory version (static packed Vpm + 2x C_DSYMM)
//======================================================================
void DFOCC::ccsd_WabefT2_high_mem() {
    timer_on("WabefT2");

    // t_ij^ab <= \sum_{ef} Tau_ij^ef W_abef
    SharedTensor2d Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    SharedTensor2d Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
    contract_vpm_abef(Tau->data(), Tnew->data());
    Tau.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    timer_off("WabefT2");

}  // end ccsd_WabefT2_high_mem

//======================================================================
//    CD-WabefT2:
//======================================================================
void DFOCC::ccsd_WabefT2_cd() {
    timer_on("WabefT2");

    // defs
    SharedTensor2d K, M, L, I, T, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta, bQ;

    // t_ij^ab <= \sum_{ef} Tau_ij^ef <ab|ef>
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    // (+)Tau(ij, ab) = 1/2 (Tau_ij^ab + Tau_ji^ab) * (2 - \delta_{ab})
    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    U = std::make_shared<Tensor2d>("(+)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
#pragma omp parallel for
    for (int i = 0; i < naoccA; ++i) {
        for (int j = 0; j <= i; ++j) {
            int ij = index2(i, j);
            for (int a = 0; a < navirA; ++a) {
                int ia = ia_idxAA->get(i, a);
                int ja = ia_idxAA->get(j, a);
                for (int b = 0; b <= a; ++b) {
                    double perm = (a == b ? 1.0 : 2.0);
                    int ab = index2(a, b);
                    int jb = ia_idxAA->get(j, b);
                    int ib = ia_idxAA->get(i, b);
                    double value1 = 0.5 * perm * (Tau->get(ia, jb) + Tau->get(ja, ib));
                    double value2 = 0.5 * perm * (Tau->get(ia, jb) - Tau->get(ja, ib));
                    U->set(ij, ab, value1);
                    T->set(ij, ab, value2);
                }
            }
        }
    }
    Tau.reset();

    // Read B(Q,ab)
    bQ = std::make_shared<Tensor2d>("L <Q|AB>", nQ_cd, navirA, navirA);
    bQ->read(psio_, PSIF_DFOCC_INTS, true, true);
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (AB|Q)", navirA * navirA, nQ_cd);
    K = bQ->transpose();
    bQ.reset();

    // malloc
    I = std::make_shared<Tensor2d>("I[A] <BF|E>", navirA * navirA, navirA);
    Vs = std::make_shared<Tensor2d>("(+)V[A] (B, E>=F)", navirA, ntri_abAA);
    Va = std::make_shared<Tensor2d>("(-)V[A] (B, E>=F)", navirA, ntri_abAA);
    Ts = std::make_shared<Tensor2d>("(+)T[A] (B, I>=J)", navirA, ntri_ijAA);
    Ta = std::make_shared<Tensor2d>("(-)T[B] (B, I>=J)", navirA, ntri_ijAA);

    // Symmetric & Anti-symmetric contributions
    S = std::make_shared<Tensor2d>("S (A>=B, I>=J)", ntri_abAA, ntri_ijAA);
    A = std::make_shared<Tensor2d>("A (A>=B, I>=J)", ntri_abAA, ntri_ijAA);
    // Main loop
    for (int a = 0; a < navirA; ++a) {
        int nb = a + 1;

        // Form V[a](bf,e) = \sum_{Q} B(bfQ)*B(aeQ) cost = V^4N/2
        I->contract(false, true, navirA * nb, navirA, nQ_cd, K, K, 0, a * navirA * nQ_cd, 1.0, 0.0);

// Form (+)V[a](b, e>=f)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            for (int e = 0; e < navirA; ++e) {
                int be = e + (b * navirA);
                for (int f = 0; f <= e; ++f) {
                    int ef = index2(e, f);
                    int bf = f + (b * navirA);
                    double value1 = 0.5 * (I->get(bf, e) + I->get(be, f));
                    double value2 = 0.5 * (I->get(bf, e) - I->get(be, f));
                    Vs->set(b, ef, value1);
                    Va->set(b, ef, value2);
                }
            }
        }

        // Form T[a](b, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V[a](b, e>=f)
        Ts->contract(false, true, nb, ntri_ijAA, ntri_abAA, Vs, U, 1.0, 0.0);
        Ta->contract(false, true, nb, ntri_ijAA, ntri_abAA, Va, T, 1.0, 0.0);

// Form S(ij,ab) & A(ij,ab)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j <= i; ++j) {
                    int ij = index2(i, j);
                    S->add(ab, ij, Ts->get(b, ij));
                    A->add(ab, ij, Ta->get(b, ij));
                }
            }
        }
    }
    K.reset();
    I.reset();
    Vs.reset();
    Va.reset();
    Ts.reset();
    Ta.reset();
    U.reset();
    T.reset();

    // T(ia,jb) <-- S(a>=b,i>=j) + A(a>=b,i>=j)
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
#pragma omp parallel for
    for (int a = 0; a < navirA; ++a) {
        for (int b = 0; b < navirA; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                int ia = ia_idxAA->get(i, a);
                for (int j = 0; j < naoccA; ++j) {
                    int jb = ia_idxAA->get(j, b);
                    int ij = index2(i, j);
                    int perm1 = (i > j) ? 1 : -1;
                    int perm2 = (a > b) ? 1 : -1;
                    double value = S->get(ab, ij) + (perm1 * perm2 * A->get(ab, ij));
                    Tnew->add(ia, jb, value);
                }
            }
        }
    }
    S.reset();
    A.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    timer_off("WabefT2");

}  // end ccsd_WabefT2_cd

//======================================================================
//    LDL-WabefT2
//======================================================================
void DFOCC::ccsd_WabefT2_ldl() {
    // defs
    SharedTensor2d L, T, Tnew, U, Tau, X;

    timer_on("WabefT2");

    // t_ij^ab <= \sum_{ef} Tau_ij^ef K_abef
    T = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(T, t2);
    Tau = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Tau->sort(1324, T, 1.0, 1.0);
    T.reset();

    // X(ij,Q) = \sum(ef) Tau(ij,ef) * U(Q,ef)
    U = std::make_shared<Tensor2d>("U <Q|CD>", nQ_cd, navirA * navirA);
    U->read(psio_, PSIF_DFOCC_INTS);
    X = std::make_shared<Tensor2d>("X <IJ|Q>", naoccA * naoccA, nQ_cd);
    X->gemm(false, true, Tau, U, 1.0, 0.0);
    Tau.reset();
    U.reset();

    // t_ij^ab <= \sum_{Q} X(ij,Q) L(ab,Q)
    L = std::make_shared<Tensor2d>("L <AB|Q>", navirA * navirA, nQ_cd);
    L->read(psio_, PSIF_DFOCC_INTS);
    T = std::make_shared<Tensor2d>("T2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    T->gemm(false, true, X, L, 1.0, 0.0);
    L.reset();
    X.reset();

    // T(IJ,AB) --> T(IA,JB)
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew->sort(1324, T, 1.0, 1.0);
    T.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    timer_off("WabefT2");

}  // end ccsd_WabefT2_ldl

//======================================================================
//    Wabef2T2AA: 2nd version, consistent with Scuseria & Schaefer
//======================================================================
void DFOCC::ccsd_Wabef2T2AA() {
    // defs
    SharedTensor2d K, M, L, I, T, T2, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta, J, T1;

    timer_on("WabefT2");

    // t_ij^ab <= \sum_{ef} Tau_ij^ef W_abef
    T2 = std::make_shared<Tensor2d>("T2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    T2->read_anti_symm(psio_, PSIF_DFOCC_AMPS);
    Tau = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    uccsd_tau_amps(naoccA, naoccA, navirA, navirA, Tau, T2, t1A, t1A);
    T2.reset();

    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
#pragma omp parallel for
    for (int i = 0; i < naoccA; ++i) {
        for (int j = 0; j <= i; ++j) {
            int ij2 = index2(i, j);
            int ij = ij_idxAA->get(i, j);
            int ji = ij_idxAA->get(j, i);
            for (int a = 0; a < navirA; ++a) {
                //int ia = ia_idxAA->get(i, a);
                //int ja = ia_idxAA->get(j, a);
                for (int b = 0; b <= a; ++b) {
                    double perm = (a == b ? 1.0 : 2.0);
                    int ab2 = index2(a, b);
                    int ab = ab_idxAA->get(a, b);
                    double value2 = 0.5 * perm * (Tau->get(ij, ab) - Tau->get(ji, ab));
                    T->set(ij2, ab2, value2);
                }
            }
        }
    }
    Tau.reset();

    // Read B(Q,ab) and B(Q,ia)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (AB|Q)", navirA * navirA, nQ);
    K = bQabA->transpose();
    // bQabA.reset();
    // T1Q
    X = std::make_shared<Tensor2d>("T1 (Q|AB)", nQ, navirA, navirA);
    X->read(psio_, PSIF_DFOCC_AMPS);
    Y = std::make_shared<Tensor2d>("T1 (AB|Q)", navirA * navirA, nQ);
    Y = X->transpose();
    X.reset();
    X = std::make_shared<Tensor2d>("B-T1 (AB|Q)", navirA * navirA, nQ);
    X->copy(K);
    X->subtract(Y);
    Y.reset();
    // B(iaQ) — reuse in-core bQiaA if available!
    if (bQiaA) {
        L = bQiaA->transpose();
    } else {
        M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
        M->read(psio_, PSIF_DFOCC_INTS);
        L = M->transpose();
        M.reset();
    }
    // T(a,i)
    T1 = std::make_shared<Tensor2d>("T1 (A|I)", navirA, naoccA);
    T1 = t1A->transpose();

    // malloc
    I = std::make_shared<Tensor2d>("I[A] <BF|E>", navirA * navirA, navirA);
    J = std::make_shared<Tensor2d>("J[A] <MF|E>", naoccA * navirA, navirA);
    Va = std::make_shared<Tensor2d>("(-)V[A] (B, E>=F)", navirA, ntri_abAA);
    Ta = std::make_shared<Tensor2d>("(-)T[B] (B, I>=J)", navirA, ntri_ijAA);

    // Symmetric & Anti-symmetric contributions
    A = std::make_shared<Tensor2d>("A (A>=B, I>=J)", ntri_abAA, ntri_ijAA);
    // Main loop
    for (int a = 0; a < navirA; ++a) {
        int nb = a + 1;

        // Form J[a](bf,e) = \sum_{Q} B(bfQ)*[B(aeQ)-T(aeQ)] cost = V^4N/2
        I->contract(false, true, navirA * nb, navirA, nQ, K, X, 0, a * navirA * nQ, 1.0, 0.0);

        // Form J[a](mf,e) = \sum_{Q} B(mfQ)*B(aeQ) cost = OV^3N
        J->contract(false, true, navirA * naoccA, navirA, nQ, L, K, 0, a * navirA * nQ, 1.0, 0.0);

        // J[a](b,fe) -= \sum_{m} t(b,m) * J[a](m,fe)
        I->contract(false, false, nb, navirA * navirA, naoccA, T1, J, -1.0, 1.0);

// Form (+)V[a](b, e>=f)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            for (int e = 0; e < navirA; ++e) {
                int be = e + (b * navirA);
                for (int f = 0; f <= e; ++f) {
                    int ef = index2(e, f);
                    int bf = f + (b * navirA);
                    double value2 = 0.5 * (I->get(bf, e) - I->get(be, f));
                    Va->set(b, ef, value2);
                }
            }
        }

        // Form T[a](b, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V[a](b, e>=f)
        Ta->contract(false, true, nb, ntri_ijAA, ntri_abAA, Va, T, 1.0, 0.0);

// Form S(ij,ab) & A(ij,ab)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j <= i; ++j) {
                    int ij = index2(i, j);
                    A->add(ab, ij, Ta->get(b, ij));
                }
            }
        }
    }
    K.reset();
    I.reset();
    X.reset();
    Va.reset();
    Ta.reset();
    U.reset();
    T.reset();
    J.reset();
    L.reset();
    T1.reset();

    // T(ia,jb) <-- S(a>=b,i>=j) + A(a>=b,i>=j)
    Tnew = std::make_shared<Tensor2d>("New T2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Tnew->read_anti_symm(psio_, PSIF_DFOCC_AMPS);
#pragma omp parallel for
    for (int a = 0; a < navirA; ++a) {
        for (int b = 0; b < navirA; ++b) {
            int ab2 = index2(a, b);
            int ab = ab_idxAA->get(a, b);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j < naoccA; ++j) {
                    int ij2 = index2(i, j);
                    int ij = ij_idxAA->get(i, j);
                    int perm1 = (i > j) ? 1 : -1;
                    int perm2 = (a > b) ? 1 : -1;
                    double value = perm1 * perm2 * A->get(ab2, ij2);
                    Tnew->add(ij, ab, value);
                }
            }
        }
    }
    A.reset();
    Tnew->write_anti_symm(psio_, PSIF_DFOCC_AMPS);

    timer_off("WabefT2");

}  // end ccsd_Wabef2T2AA

//======================================================================
//    Wabef2T2BB: 2nd version, consistent with Scuseria & Schaefer
//======================================================================
void DFOCC::ccsd_Wabef2T2BB() {
    // defs
    SharedTensor2d K, M, L, I, T, T2, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta, J, T1;

    timer_on("WabefT2");

    // t_ij^ab <= \sum_{ef} Tau_ij^ef W_abef
    T2 = std::make_shared<Tensor2d>("T2 <ij|ab>", naoccB, naoccB, navirB, navirB);
    T2->read_anti_symm(psio_, PSIF_DFOCC_AMPS);
    Tau = std::make_shared<Tensor2d>("Tau <ij|ab>", naoccB, naoccB, navirB, navirB);
    uccsd_tau_amps(naoccB, naoccB, navirB, navirB, Tau, T2, t1B, t1B);
    T2.reset();

    // (-)Tau(ij, ab) = 1/2 (Tau_ij^ab - Tau_ji^ab) * (2 - \delta_{ab})
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|A>=B]", ntri_ijBB, ntri_abBB);
#pragma omp parallel for
    for (int i = 0; i < naoccB; ++i) {
        for (int j = 0; j <= i; ++j) {
            int ij2 = index2(i, j);
            int ij = ij_idxBB->get(i, j);
            int ji = ij_idxBB->get(j, i);
            for (int a = 0; a < navirB; ++a) {
                int ia = ia_idxBB->get(i, a);
                int ja = ia_idxBB->get(j, a);
                for (int b = 0; b <= a; ++b) {
                    double perm = (a == b ? 1.0 : 2.0);
                    int ab2 = index2(a, b);
                    int ab = ab_idxBB->get(a, b);
                    double value2 = 0.5 * perm * (Tau->get(ij, ab) - Tau->get(ji, ab));
                    T->set(ij2, ab2, value2);
                }
            }
        }
    }
    Tau.reset();

    // Read B(Q,ab) and B(Q,ia)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (ab|Q)", navirB * navirB, nQ);
    K = bQabB->transpose();

    // T1Q
    X = std::make_shared<Tensor2d>("T1 (Q|ab)", nQ, navirB, navirB);
    X->read(psio_, PSIF_DFOCC_AMPS);
    Y = std::make_shared<Tensor2d>("T1 (ab|Q)", navirB * navirB, nQ);
    Y = X->transpose();
    X.reset();
    X = std::make_shared<Tensor2d>("B-T1 (ab|Q)", navirB * navirB, nQ);
    X->copy(K);
    X->subtract(Y);
    Y.reset();

    // B(iaQ) — reuse in-core bQiaB if available!
    if (bQiaB) {
        L = bQiaB->transpose();
    } else {
        M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|ia)", nQ, naoccB, navirB);
        M->read(psio_, PSIF_DFOCC_INTS);
        L = M->transpose();
        M.reset();
    }

    // T(a,i)
    T1 = std::make_shared<Tensor2d>("T1 (a|i)", navirB, naoccB);
    T1 = t1B->transpose();

    // malloc
    I = std::make_shared<Tensor2d>("I[A] <BF|E>", navirB * navirB, navirB);
    J = std::make_shared<Tensor2d>("J[A] <MF|E>", naoccB * navirB, navirB);
    Va = std::make_shared<Tensor2d>("(-)V[A] (B, E>=F)", navirB, ntri_abBB);
    Ta = std::make_shared<Tensor2d>("(-)T[B] (B, I>=J)", navirB, ntri_ijBB);

    // Symmetric & Anti-symmetric contributions
    A = std::make_shared<Tensor2d>("A (A>=B, I>=J)", ntri_abBB, ntri_ijBB);
    // Main loop
    for (int a = 0; a < navirB; ++a) {
        int nb = a + 1;

        // Form J[a](bf,e) = \sum_{Q} B(bfQ)*[B(aeQ)-T(aeQ)] cost = V^4N/2
        I->contract(false, true, navirB * nb, navirB, nQ, K, X, 0, a * navirB * nQ, 1.0, 0.0);

        // Form J[a](mf,e) = \sum_{Q} B(mfQ)*B(aeQ) cost = OV^3N
        J->contract(false, true, navirB * naoccB, navirB, nQ, L, K, 0, a * navirB * nQ, 1.0, 0.0);

        // J[a](b,fe) -= \sum_{m} t(b,m) * J[a](m,fe)
        I->contract(false, false, nb, navirB * navirB, naoccB, T1, J, -1.0, 1.0);

// Form (+)V[a](b, e>=f)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            for (int e = 0; e < navirB; ++e) {
                int be = e + (b * navirB);
                for (int f = 0; f <= e; ++f) {
                    int ef = index2(e, f);
                    int bf = f + (b * navirB);
                    double value2 = 0.5 * (I->get(bf, e) - I->get(be, f));
                    Va->set(b, ef, value2);
                }
            }
        }

        // Form T[a](b, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V[a](b, e>=f)
        Ta->contract(false, true, nb, ntri_ijBB, ntri_abBB, Va, T, 1.0, 0.0);

// Form S(ij,ab) & A(ij,ab)
#pragma omp parallel for
        for (int b = 0; b <= a; ++b) {
            int ab = index2(a, b);
            for (int i = 0; i < naoccB; ++i) {
                for (int j = 0; j <= i; ++j) {
                    int ij = index2(i, j);
                    A->add(ab, ij, Ta->get(b, ij));
                }
            }
        }
    }
    K.reset();
    I.reset();
    X.reset();
    Va.reset();
    Ta.reset();
    U.reset();
    T.reset();
    J.reset();
    L.reset();
    T1.reset();

    // T(ia,jb) <-- S(a>=b,i>=j) + A(a>=b,i>=j)
    Tnew = std::make_shared<Tensor2d>("New T2 <ij|ab>", naoccB, naoccB, navirB, navirB);
    Tnew->read_anti_symm(psio_, PSIF_DFOCC_AMPS);
#pragma omp parallel for
    for (int a = 0; a < navirB; ++a) {
        for (int b = 0; b < navirB; ++b) {
            int ab2 = index2(a, b);
            int ab = ab_idxBB->get(a, b);
            for (int i = 0; i < naoccB; ++i) {
                for (int j = 0; j < naoccB; ++j) {
                    int ij2 = index2(i, j);
                    int ij = ij_idxBB->get(i, j);
                    int perm1 = (i > j) ? 1 : -1;
                    int perm2 = (a > b) ? 1 : -1;
                    double value = perm1 * perm2 * A->get(ab2, ij2);
                    Tnew->add(ij, ab, value);
                }
            }
        }
    }
    A.reset();
    Tnew->write_anti_symm(psio_, PSIF_DFOCC_AMPS);

    timer_off("WabefT2");

}  // end ccsd_Wabef2T2BB

//======================================================================
//    WabefT2AB: 2nd version, consistent with Scuseria & Schaefer
//======================================================================
void DFOCC::ccsd_Wabef2T2AB() {
    // defs
    SharedTensor2d K, M, L, I, T, T2, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta, J, T1, J1, J2, J3;

    timer_on("WabefT2");

    // Pack bQabB (Q|b>=f) directly in RAM (avoid freeing & re-reading bQabB from disk!)
    SharedTensor2d bQabB_tri = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|b>=f)", nQ, ntri_abBB);
    {
        const double *src = bQabB->data();
        double *dst = bQabB_tri->data();
#pragma omp parallel for schedule(static)
        for (long int q = 0; q < nQ; ++q) {
            const double *sq = src + static_cast<size_t>(q) * navirB * navirB;
            double *dq = dst + static_cast<size_t>(q) * ntri_abBB;
            for (long int b = 0; b < navirB; ++b) {
                std::memcpy(dq + b * (b + 1) / 2, sq + b * navirB, (b + 1) * sizeof(double));
            }
        }
    }

    // t_ij^ab <= \sum_{ef} Tau_ij^ef W_abef
    T2 = std::make_shared<Tensor2d>("T2 <Ij|Ab>", naoccA, naoccB, navirA, navirB);
    T2->read(psio_, PSIF_DFOCC_AMPS);
    Tau = std::make_shared<Tensor2d>("Tau <Ij|Ab>", naoccA, naoccB, navirA, navirB);
    uccsd_tau_amps_OS(naoccA, naoccB, navirA, navirB, Tau, T2, t1A, t1B);
    T2.reset();

    // B-T1 (Q|AB)
    X = std::make_shared<Tensor2d>("T1 (Q|AB)", nQ, navirA, navirA);
    X->read(psio_, PSIF_DFOCC_AMPS);
    X->scale(-1.0);
    X->axpy(bQabA, 1.0);

    // malloc
    T = std::make_shared<Tensor2d>("T[A] <b|Ij>", navirB, naoccA * naoccB);
    K = std::make_shared<Tensor2d>("B[A] <E|Q>", navirA, nQ);
    //J = std::make_shared<Tensor2d>("J[A] <E|bf>", navirA, navirB * navirB);
    J = std::make_shared<Tensor2d>("J[A] <E|b>=f>", navirA, ntri_abBB);
    I = std::make_shared<Tensor2d>("I[A] <b|Ef>", navirB, navirA * navirB);
    J2 = std::make_shared<Tensor2d>("J[A] <E|mf>", navirA, naoccB * navirB);
    J3 = std::make_shared<Tensor2d>("J[A] <m|Ef>", naoccB, navirA * navirB);

    // Symmetric & Anti-symmetric contributions
    Tnew = std::make_shared<Tensor2d>("New T2 <Ij|Ab>", naoccA, naoccB, navirA, navirB);
    Tnew->read(psio_, PSIF_DFOCC_AMPS);

    // Main loop
    for (int a = 0; a < navirA; ++a) {

        // Form B-T [A](E,Q)
        #pragma omp parallel for
        for (int Q = 0; Q < nQ; ++Q) {
            for (int e = 0; e < navirA; ++e) {
                int ae = ab_idxAA->get(a, e);
                K->set(e, Q, X->get(Q, ae));
            }
        }

        // Form J[A](E,bf) = \sum_{Q} (B-T)[A](E,Q) * B(Q,bf)
        // new: Form J[A](E,b>=f) = \sum_{Q} (B-T)[A](E,Q) * B(Q,b>=f)
        J->gemm(false, false, K, bQabB_tri, 1.0, 0.0);

        // Form I[A](b,Ef)
        #pragma omp parallel for
        for (int b = 0; b < navirB; ++b) {
            for (int e = 0; e < navirA; ++e) {
                for (int f = 0; f < navirB; ++f) {
                    //int bf = f + (b * navirB);
                    int bf = index2(b,f);
                    int ef = ab_idxAB->get(e, f);
                    I->set(b, ef, J->get(e, bf));
                }
            }
        }

        // Form B [A](E,Q)
        #pragma omp parallel for
        for (int Q = 0; Q < nQ; ++Q) {
            for (int e = 0; e < navirA; ++e) {
                int ae = ab_idxAA->get(a, e);
                K->set(e, Q, bQabA->get(Q, ae));
            }
        }

        // Form J[A](E,mf) = \sum_{Q} B(mf,Q)*B[A](E,Q) cost = OV^3N
        J2->gemm(false, false, K, bQiaB, 1.0, 0.0);

        // Form J[A](m,Ef)
        #pragma omp parallel for
        for (int m = 0; m < naoccB; ++m) {
            for (int e = 0; e < navirA; ++e) {
                for (int f = 0; f < navirB; ++f) {
                    int mf = (m * navirB) + f;
                    int ef = ab_idxAB->get(e, f);
                    J3->set(m, ef, J2->get(e, mf));
                }
            }
        }

        // I[A](b,Ef) -= \sum_{m} t(b,m) * J[A](m,Ef)
        I->gemm(true, false, t1B, J3, -1.0, 1.0);

        // Form T[A](b,Ij) = \sum_{Ef} I[A](b, Ef) T(Ij,Ef)
        T->gemm(false, true, I, Tau, 1.0, 0.0);

        #pragma omp parallel for
        for (int b = 0; b < navirB; ++b) {
            int ab = ab_idxAB->get(a, b);
            for (int i = 0; i < naoccA; ++i) {
                for (int j = 0; j < naoccB; ++j) {
                    int ij = ij_idxAB->get(i, j);
                    Tnew->add(ij, ab, T->get(b, ij));
                }
            }
        }

    }//a
    Tau.reset();
    K.reset();
    I.reset();
    X.reset();
    T.reset();
    J.reset();
    J2.reset();
    J3.reset();

    Tnew->write(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();
    bQabB_tri.reset();

    timer_off("WabefT2");

}  // end ccsd_Wabef2T2AB

//======================================================================
//    WabefT2: AO Basis: EXPERIMENTAL & NOT FINISHED
//======================================================================
/*
void DFOCC::ccsd_WabefT2_ao_basis()
{

    // defs
    SharedTensor2d K, M, L, I, T, Tnew, U, Tau, W, X, Y, S, A;
    SharedTensor2d V, Vs, Ts, Va, Ta, G, D, Tt, J;

    timer_on("WabefT2");

    // Read SO integrals
    bQso = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|mn)", nQ, nso_, nso_);
    bQso->read(psio_, PSIF_DFOCC_INTS, true, true);
    G = std::make_shared<Tensor2d>("DF_BASIS_CC J (mn|mn)", nso_, nso_);

    #pragma omp parallel for
    for(int m = 0 ; m < nso_; ++m){
        for(int n = 0 ; n < nso_; ++n){
            int mn = n + (m * nso_);
            double sum = 0.0;
            for(int Q = 0 ; Q < nQ; ++Q){
                sum += bQso->get(Q,mn) * bQso->get(Q,mn);
            }
            double value = sqrt(sum);
            G->set(m, n, value);
        }
    }
    //bQso.reset();

    // Transpose B
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (mn|Q)", nso_*nso_, nQ);
    K->trans(bQso);
    bQso.reset();

    // Tau_ij^es = \sum(f) Tau_ij^ef C_sf
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau,t2);
    U = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->sort(1324, Tau, 1.0, 0.0);
    Tau.reset();
    Tau = std::make_shared<Tensor2d>("Tau <IJ|ES>", naoccA, naoccA, navirA, nso_);
    Tau->contract(false, true, naoccA*naoccA*navirA, nso_, navirA, U, CavirA, 1.0, 0.0);
    U.reset();

    // Tau_ij^ls = \sum(e) Tau_ij^es C_le
    U = std::make_shared<Tensor2d>("Tau <IJ|SE>", naoccA, naoccA, nso_, navirA);
    U->sort(1243, Tau, 1.0, 0.0);
    Tau.reset();
    X = std::make_shared<Tensor2d>("Tau <IJ|SL>", naoccA, naoccA, nso_, nso_);
    X->contract(false, true, naoccA*naoccA*nso_, nso_, navirA, U, CavirA, 1.0, 0.0);
    U.reset();
    Tau = std::make_shared<Tensor2d>("Tau <IJ|LS>", naoccA, naoccA, nso_, nso_);
    Tau->sort(1243, X, 1.0, 0.0);
    X.reset();
    //U->cont424("IJLS", "IJES", "LE", false, Tau, CavirA, 1.0, 0.0);// do not work!

    // tTau_ij^mn <= \sum_{ls} Tau_ij^ls <mn|ls>
    // (+)Tau(ij, ls) = 1/2 (Tau_ij^ls + Tau_ij^sl) * (2 - \delta_{ls})
    // (-)Tau(ij, ls) = 1/2 (Tau_ij^ls - Tau_ij^sl) * (2 - \delta_{ls})
    U = std::make_shared<Tensor2d>("(+)Tau [I>=J|L>=S]", ntri_ijAA, ntri_so);
    T = std::make_shared<Tensor2d>("(-)Tau [I>=J|L>=S]", ntri_ijAA, ntri_so);
    U->symm_col_packed4(Tau);
    T->antisymm_col_packed4(Tau);
    D = std::make_shared<Tensor2d>("Tau[LS] (IJ)", naoccA, naoccA);
    //Tau.reset();
    //Tau->print();

    // malloc
    I = std::make_shared<Tensor2d>("I[m] <ns|l>", nso_ * nso_, nso_);
    Vs = std::make_shared<Tensor2d>("(+)V[m] (n, l>=s)", nso_, ntri_so);
    Va = std::make_shared<Tensor2d>("(-)V[m] (n, l>=s)", nso_, ntri_so);
    Ts = std::make_shared<Tensor2d>("(+)T[m] (n, I>=J)", nso_, ntri_ijAA);
    Ta = std::make_shared<Tensor2d>("(-)T[m] (n, I>=J)", nso_, ntri_ijAA);

    // Symmetric & Anti-symmetric contributions
    S = std::make_shared<Tensor2d>("S (m>=n, I>=J)", ntri_so, ntri_ijAA);
    A = std::make_shared<Tensor2d>("A (m>=n, I>=J)", ntri_so, ntri_ijAA);
    J = std::make_shared<Tensor2d>("J <ML|NS>", 1, 1);
    // Main loop
    // Here: a = mu, b = nu, e = lambda, f = sigma
    ndf_nz = 0;
    double tau_max = Tau->get_max_element();
    #pragma omp parallel for
    for(int a = 0 ; a < nso_; ++a){
            int nb = a+1;

            // Form V[a](bf,e)
            #pragma omp parallel for
            for(int b = 0 ; b <= a; ++b){
                for(int e = 0 ; e < nso_; ++e){
                    int ae = e + (a * nso_);
                    for(int f = 0 ; f < nso_; ++f){
                        int bf = f + (b * nso_);

                        // prescreening
                        double Gaebf = tau_max * G->get(a,e) * G->get(b,f);
                        if (std::fabs(Gaebf) > int_cutoff_) {
                              ndf_nz++;
                              J->contract(false, true, 1, 1, nQ, K, K, ae*nQ, bf*nQ, 1.0, 0.0);
                              I->set(bf, e, J->get(0,0));
                        }// end if
                        else I->set(bf, e, 0.0);

                    }
                }
            }

            // Form (+)V[a](b, e>=f)
            #pragma omp parallel for
            for(int b = 0 ; b <= a; ++b){
                for(int e = 0 ; e < nso_; ++e){
                    int be = e + (b * nso_);
                    for(int f = 0 ; f <= e; ++f){
                        int ef = index2(e,f);
                        int bf = f + (b * nso_);
                        double value1 = 0.5 * ( I->get(bf, e) + I->get(be, f) );
                        double value2 = 0.5 * ( I->get(bf, e) - I->get(be, f) );
                        Vs->set(b, ef, value1);
                        Va->set(b, ef, value2);
                    }
                }
            }

            // Form T[a](b, i>=j) = \sum_{e>=f} Tau(i>=j,e>=f) V[a](b, e>=f)
            //#pragma omp single
            Ts->contract(false, true, nb, ntri_ijAA, ntri_so, Vs, U, 1.0, 0.0);
            Ta->contract(false, true, nb, ntri_ijAA, ntri_so, Va, T, 1.0, 0.0);

            // Form S(ij,ab) & A(ij,ab)
            #pragma omp parallel for
            for(int b = 0 ; b <=a; ++b){
                int ab = index2(a,b);
                for(int i = 0 ; i < naoccA; ++i){
                    for(int j = 0 ; j <= i; ++j){
                        int ij = index2(i,j);
                        S->add(ab, ij, Ts->get(b,ij));
                        A->add(ab, ij, Ta->get(b,ij));
                    }
                }
            }

    }
    K.reset();
    I.reset();
    Vs.reset();
    Va.reset();
    Ts.reset();
    Ta.reset();
    U.reset();
    T.reset();
    Tau.reset();
    D.reset();
    J.reset();
    outfile->Printf("\tNumber of prescreened integrals in Wabef    : %3d\n", ndf_nz);

    // Tt(ij,mn) <-- S(m>=n,i>=j) + A(m>=n,i>=j)
    Tau = std::make_shared<Tensor2d>("Tau <IJ|MN>", naoccA, naoccA, nso_, nso_);
    // Here: a = mu, b = nu, e = lambda, f = sigma
    #pragma omp parallel for
    for(int a = 0 ; a < nso_; ++a){
        for(int b = 0 ; b < nso_; ++b){
            int ab = index2(a,b);
            int ab2 = b + (a*nso_);
            for(int i = 0 ; i < naoccA; ++i){
                for(int j = 0 ; j < naoccA; ++j){
                    int ij2 = ij_idxAA->get(i,j);
                    int ij = index2(i,j);
                    int perm1 = ( i > j ) ? 1 : -1;
                    int perm2 = ( a > b ) ? 1 : -1;
                    double value = S->get(ab,ij) + (perm1 * perm2 * A->get(ab,ij));
                    Tau->set(ij2, ab2, value);
                }
            }
        }
    }
    S.reset();
    A.reset();

    // Taut_ij^mb = \sum(n) Taut_ij^mn C(n,b)
    T = std::make_shared<Tensor2d>("Tau <IJ|MB>", naoccA, naoccA, nso_, navirA);
    T->contract(false, false, naoccA*naoccA*nso_, navirA, nso_, Tau, CavirA, 1.0, 0.0);
    Tau.reset();


    // T_ij^ab = \sum(m) Taut_ij^mb C(m,a)
    U = std::make_shared<Tensor2d>("Tau <IJ|BM>", naoccA, naoccA, navirA, nso_);
    U->sort(1243, T, 1.0, 0.0);
    T.reset();
    T = std::make_shared<Tensor2d>("New T2 <IJ|BA>", naoccA, naoccA, navirA, navirA);
    T->contract(false, false, naoccA*naoccA*navirA, navirA, nso_, U, CavirA, 1.0, 0.0);
    U.reset();
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew->sort(1423, T, 1.0, 1.0);
    T.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    // Read B(Q,ab)
    bQabA = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, navirA, navirA);
    bQabA->read(psio_, PSIF_DFOCC_INTS, true, true);

    // 2nd version
    // Read SO integrals
    bQso = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|mn)", nQ, nso_, nso_);
    bQso->read(psio_, PSIF_DFOCC_INTS, true, true);
    G = std::make_shared<Tensor2d>("DF_BASIS_CC J (mn|mn)", nso_, nso_);

    #pragma omp parallel for
    for(int m = 0 ; m < nso_; ++m){
        for(int n = 0 ; n < nso_; ++n){
            int mn = n + (m * nso_);
            double sum = 0.0;
            for(int Q = 0 ; Q < nQ; ++Q){
                sum += bQso->get(Q,mn) * bQso->get(Q,mn);
            }
            double value = sqrt(sum);
            G->set(m, n, value);
        }
    }
    bQso.reset();

    // Transpose B
    bQso = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|mn)", nQ, ntri_so);
    bQso->read(psio_, PSIF_DFOCC_INTS);
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (m>=n|Q)", ntri_so, nQ);
    K->trans(bQso);
    bQso.reset();

    // Tau_ij^es = \sum(f) Tau_ij^ef C_sf
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau,t2);
    U = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->sort(1324, Tau, 1.0, 0.0);
    Tau.reset();
    Tau = std::make_shared<Tensor2d>("Tau <IJ|ES>", naoccA, naoccA, navirA, nso_);
    Tau->contract(false, true, naoccA*naoccA*navirA, nso_, navirA, U, CavirA, 1.0, 0.0);
    U.reset();

    // Tau_ij^ls = \sum(e) Tau_ij^es C_le
    U = std::make_shared<Tensor2d>("Tau <IJ|SE>", naoccA, naoccA, nso_, navirA);
    U->sort(1243, Tau, 1.0, 0.0);
    Tau.reset();
    X = std::make_shared<Tensor2d>("Tau <IJ|SL>", naoccA, naoccA, nso_, nso_);
    X->contract(false, true, naoccA*naoccA*nso_, nso_, navirA, U, CavirA, 1.0, 0.0);
    U.reset();
    Tau = std::make_shared<Tensor2d>("Tau <IJ|LS>", naoccA, naoccA, nso_, nso_);
    Tau->sort(1243, X, 1.0, 0.0);
    X.reset();

    // tTau_ij^mn <= \sum_{ls} Tau_ij^ls <mn|ls>
    // tTau_ij^mn <= \sum_{ls} Tau_ij^ls (ml|ns)
    Tt = std::make_shared<Tensor2d>("Tau <IJ|MN>", naoccA, naoccA, nso_, nso_);
    SharedTensor2i nz_ints = SharedTensor2i(new Tensor2i("nz_ints", naoccA, naoccA));
    double Jmlns = 0.0;
    J = std::make_shared<Tensor2d>("J <ML|NS>", 1, 1);
    ndf_nz = 0;
    double tau_max = Tau->get_max_element();
    outfile->Printf("\tTau_max: %12.10f \n", tau_max);
    #pragma omp parallel for
    for(int m = 0 ; m < nso_; ++m){
        for(int l = 0 ; l <=m; ++l){
            int ml = index2(m,l);
            for(int n = 0 ; n < nso_; ++n){
                for(int s = 0 ; s <=n; ++s){
                    int ns = index2(n,s);

                    if (ml >= ns) {

                        // prescreening
                        double Gmlns = tau_max * G->get(m,l) * G->get(n,s);
                        //double Gmlns = Sso->get(m,l) * Sso->get(n,s) / tau_max;
                        if (std::fabs(Gmlns) > int_cutoff_) {
                            ndf_nz++;
                            J->contract(false, true, 1, 1, nQ, K, K, ml*nQ, ns*nQ, 1.0, 0.0);
                            Jmlns = J->get(0,0);

                            // adressing
                            int ls = s + (l * nso_);
                            int ms = s + (m * nso_);
                            int mn = n + (m * nso_);
                            int ln = n + (l * nso_);
                            //int ls = s + (l * nso_);
                            //int ms = s + (m * nso_);
                            //int sl = l + (s * nso_);
                            //int sm = m + (s * nso_);
                            //int nl = l + (n * nso_);
                            //int nm = m + (n * nso_);

                            for(int i = 0 ; i < naoccA; ++i){
                                for(int j = 0 ; j < naoccA; ++j){
                                    int ij = j + (i * naoccA);

                                    // tTau_ij^mn <= Tau_ij^ls * (ml|ns) (1)
                                    Tt->add(ij, mn, Tau->get(ij,ls) * Jmlns);

                                    // tTau_ij^ln <= Tau_ij^ms * (ml|ns) (2)
                                    Tt->add(ij, ln, Tau->get(ij,ms) * Jmlns);

                                    // we have 6 more terms!

                                }//j
                            }// i

                        }// end if cutoff


                    }// end if ml >= ns



                }// s
            }// n
        }// l
    }// m
    Tau.reset();
    K.reset();
    J.reset();
    outfile->Printf("\tNumber of prescreened integrals in Wabef    : %3d\n", ndf_nz);

    // Taut_ij^mb = \sum(n) Taut_ij^mn C(n,b)
    T = std::make_shared<Tensor2d>("Tau <IJ|MB>", naoccA, naoccA, nso_, navirA);
    T->contract(false, false, naoccA*naoccA*nso_, navirA, nso_, Tt, CavirA, 1.0, 0.0);
    Tt.reset();

    // T_ij^ab = \sum(m) Taut_ij^mb C(m,a)
    U = std::make_shared<Tensor2d>("Tau <IJ|BM>", naoccA, naoccA, navirA, nso_);
    U->sort(1243, T, 1.0, 0.0);
    T.reset();
    T = std::make_shared<Tensor2d>("New T2 <IJ|BA>", naoccA, naoccA, navirA, navirA);
    T->contract(false, false, naoccA*naoccA*navirA, navirA, nso_, U, CavirA, 1.0, 0.0);
    U.reset();
    Tnew = std::make_shared<Tensor2d>("New T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    Tnew->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew->sort(1423, T, 1.0, 1.0);
    T.reset();
    Tnew->write_symm(psio_, PSIF_DFOCC_AMPS);
    Tnew.reset();

    // Read B(Q,ab)
    bQabA = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, navirA, navirA);
    bQabA->read(psio_, PSIF_DFOCC_INTS, true, true);

    timer_off("WabefT2");

}// end ccsd_WabefT2_basis
*/

}  // namespace dfoccwave
}  // namespace psi
