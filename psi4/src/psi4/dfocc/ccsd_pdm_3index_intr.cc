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
#include <vector>
#include "psi4/libqt/qt.h"
#include "defines.h"
#include "dfocc.h"

using namespace psi;

namespace psi {
namespace dfoccwave {

void DFOCC::ccsd_pdm_3index_intr() {
    // defs
    SharedTensor2d K, L, T, U, Tau, V, V2, Vij, Vai, Vab, X, Y, Z;
    SharedTensor2d Vijka, Vijak;
    SharedTensor2d Vs, Va, Ts, Ta, S, A;

    // Tau(Q,ia) = \sum_{jb} b_jb^Q Ubar_ij^ab = \sum_{jb} b(Q,jb) Ubar(jb,ia)
    U = std::make_shared<Tensor2d>("2*Tau(ia,jb) - Tau(ib,ja)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);
    T = std::make_shared<Tensor2d>("Tau (Q|IA)", nQ, naoccA, navirA);
    T->gemm(false, false, bQiaA, U, 1.0, 0.0);
    U.reset();
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // l(Q) = 2\sum_{me} l_m^e b_me^Q
    L1c->gemv(false, bQiaA, l1A, 2.0, 0.0);

    // L(Q,ia) = \sum_{jb} b_jb^Q Ut_ij^ab = \sum_{jb} b(Q,jb) Ut(jb,ia)
    U = std::make_shared<Tensor2d>("Ut2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_u2_amps(U, l2);
    T = std::make_shared<Tensor2d>("L2 (Q|IA)", nQ, naoccA, navirA);
    T->gemm(false, false, bQiaA, U, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // l(Q,ia) = \sum_{e} l_i^e b_ea^Q
    T = std::make_shared<Tensor2d>("L1 (Q|IA)", nQ, naoccA, navirA);
    T->contract233(false, false, naoccA, navirA, l1A, bQabA, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // l(Q,ai) = \sum_{m} l_m^a b_mi^Q
    T = std::make_shared<Tensor2d>("L1 (Q|AI)", nQ, navirA, naoccA);
    T->contract233(true, false, navirA, naoccA, l1A, bQijA, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // Build G_mi and G_ae
    // G_mi = \sum_{n,e,f} U_mn^ef L_in^ef = U(mn,ef) L(in,ef)
    U = std::make_shared<Tensor2d>("U2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);
    T = std::make_shared<Tensor2d>("T2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    T->sort(1324, U, 1.0, 0.0);
    U.reset();
    L = std::make_shared<Tensor2d>("L2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    L->sort(1324, l2, 1.0, 0.0);
    GijA->contract(false, true, naoccA, naoccA, naoccA * navirA * navirA, T, L, 1.0, 0.0);

    // G_ae = -\sum_{m,n,f} U_mn^ef L_mn^af = L(mn,fa) U(mn,fe)
    GabA->contract(true, false, navirA, navirA, naoccA * naoccA * navirA, L, T, -1.0, 0.0);
    T.reset();
    L.reset();

    // Build Gt_mi and Gt_ae
    // Gt_mi = G_mi + \sum_{e} t_m^e l_i^e
    GtijA->copy(GijA);
    GtijA->gemm(false, true, t1A, l1A, 1.0, 1.0);

    // Gt_ae = G_ae - \sum_{m} t_m^e l_m^a
    GtabA->copy(GabA);
    GtabA->gemm(true, false, l1A, t1A, -1.0, 1.0);

    // G_Q = 2\sum_{ef} G_ef b_ef^Q
    gQ->gemv(false, bQabA, GabA, 2.0, 0.0);

    // Gt_Q = 2\sum_{mn} G_mn b_mn^Q
    gQt->gemv(false, bQijA, GijA, 2.0, 0.0);

    // G(Q,ij) = \sum_{m} G_im b_mj^Q
    T = std::make_shared<Tensor2d>("G (Q|IJ)", nQ, naoccA, naoccA);
    T->contract233(false, false, naoccA, naoccA, GijA, bQijA, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // G(Q,ai) = \sum_{e} G_ae b_ie^Q
    T = std::make_shared<Tensor2d>("G (Q|AI)", nQ, navirA, naoccA);
    T->contract233(false, true, navirA, naoccA, GabA, bQiaA, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // Gt(Q,ia) = \sum_{m} Gt_mi b_ma^Q
    T = std::make_shared<Tensor2d>("Gt (Q|IA)", nQ, naoccA, navirA);
    T->contract233(true, false, naoccA, navirA, GtijA, bQiaA, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // Gt(Q,ai) = \sum_{e} Gt_ae b_ie^Q
    T = std::make_shared<Tensor2d>("Gt (Q|AI)", nQ, navirA, naoccA);
    T->contract233(false, true, navirA, naoccA, GtabA, bQiaA, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // Build V_ijkl
    // V_ijkl = \sum_{ef} Tau_ij^ef L_kl^ef
    t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tau = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_tau_amps(Tau, t2);
    // t2.reset();
    U = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->sort(1324, Tau, 1.0, 0.0);
    Tau.reset();
    L = std::make_shared<Tensor2d>("L2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    L->sort(1324, l2, 1.0, 0.0);
    V = std::make_shared<Tensor2d>("V <IJ|KL>", naoccA, naoccA, naoccA, naoccA);
    V->gemm(false, true, U, L, 1.0, 0.0);
    L.reset();

    // Y_ijab = \sum(mn) Tau_mn^ab V_ijmn
    Y = std::make_shared<Tensor2d>("Y <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Y->gemm(false, false, V, U, 1.0, 0.0);
    U.reset();
    Y->write(psio_, PSIF_DFOCC_AMPS);
    Y.reset();

    // V_ij^Q = \sum_{mn} (2*V_imjn - V_imnj) b_mn^Q = B(Q,mn) Y(mn,ij)
    X = std::make_shared<Tensor2d>("X <IJ|KL>", naoccA, naoccA, naoccA, naoccA);
    // X_imjn = 2*V_imjn - V_imnj
    X->tei_cs1_anti_symm(V, V);
    V.reset();
    // Y_mnij = X_imjn
    Y = std::make_shared<Tensor2d>("Y <IJ|KL>", naoccA, naoccA, naoccA, naoccA);
    Y->sort(2413, X, 1.0, 0.0);
    X.reset();
    T = std::make_shared<Tensor2d>("V (Q|IJ)", nQ, naoccA, naoccA);
    T->gemm(false, false, bQijA, Y, 1.0, 0.0);
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();
    // Vt_ij^Q = \sum_{mn} (2*V_imjn - V_imnj) t_nm^Q
    T = std::make_shared<Tensor2d>("Vt (Q|IJ)", nQ, naoccA, naoccA);
    U = std::make_shared<Tensor2d>("T1 (Q|IJ)", nQ, naoccA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    L = std::make_shared<Tensor2d>("T1 (Q|JI)", nQ, naoccA, naoccA);
    L->swap_3index_col(U);
    U.reset();
    T->gemm(false, false, L, Y, 1.0, 0.0);
    L.reset();
    Y.reset();
    T->write(psio_, PSIF_DFOCC_AMPS);
    T.reset();

    // Build V_iajb
    // V_iajb = 1/2 \sum_{me} T'(ib,me) L'(me,ja)
    T = std::make_shared<Tensor2d>("T2p (IB|JA)", naoccA, navirA, naoccA, navirA);
    ccsd_t2_prime_amps(T, t2);
    t2.reset();
    L = std::make_shared<Tensor2d>("L2p (IB|JA)", naoccA, navirA, naoccA, navirA);
    ccsd_t2_prime_amps(L, l2);
    X = std::make_shared<Tensor2d>("X (IB|JA)", naoccA, navirA, naoccA, navirA);
    X->gemm(false, false, T, L, 0.5, 0.0);
    T.reset();
    L.reset();
    V = std::make_shared<Tensor2d>("V (IA|JB)", naoccA, navirA, naoccA, navirA);
    V->sort(1432, X, 1.0, 0.0);
    X.reset();
    V->write(psio_, PSIF_DFOCC_AMPS);

    // Build V_ijka
    // V_ijka = \sum_{e} t_j^e V_ieka
    // Xeika = Vieka
    X = std::make_shared<Tensor2d>("X (EI|KA)", navirA, naoccA, naoccA, navirA);
    X->sort(2134, V, 1.0, 0.0);
    Y = std::make_shared<Tensor2d>("V (JI|KA)", naoccA, naoccA, naoccA, navirA);
    Y->contract(false, false, naoccA, naoccA * naoccA * navirA, navirA, t1A, X, 1.0, 0.0);
    X.reset();
    Vijka = std::make_shared<Tensor2d>("V (IJ|KA)", naoccA, naoccA, naoccA, navirA);
    Vijka->sort(2134, Y, 1.0, 0.0);
    Y.reset();

    // V_ij^Q' <= 2\sum_{ef} V_iejf b_ef^Q
    Vij = std::make_shared<Tensor2d>("Vp (Q|IJ)", nQ, naoccA, naoccA);
    X = std::make_shared<Tensor2d>("X (AB|IJ)", navirA, navirA, naoccA, naoccA);
    X->sort(2413, V, 1.0, 0.0);
    Vij->gemm(false, false, bQabA, X, 2.0, 0.0);
    X.reset();

    // V_ai^Q <= \sum_{me} V_maie b_me^Q
    Vai = std::make_shared<Tensor2d>("V (Q|AI)", nQ, navirA, naoccA);
    X = std::make_shared<Tensor2d>("X (IB|AJ)", naoccA, navirA, navirA, naoccA);
    X->sort(1423, V, 1.0, 0.0);
    Vai->gemm(false, false, bQiaA, X, 1.0, 0.0);
    X.reset();

    // V_ab^Q = 2\sum_{mn} V_manb b_mn^Q
    X = std::make_shared<Tensor2d>("X (MN|AB)", naoccA, naoccA, navirA, navirA);
    X->sort(1324, V, 1.0, 0.0);
    V.reset();
    Vab = std::make_shared<Tensor2d>("V (Q|AB)", nQ, navirA, navirA);
    Vab->gemm(false, false, bQijA, X, 2.0, 0.0);
    Vab->write(psio_, PSIF_DFOCC_AMPS);
    Vab.reset();

    // Vt_ab^Q = 2\sum_{mn} V_manb t_nm^Q
    Vab = std::make_shared<Tensor2d>("Vt (Q|AB)", nQ, navirA, navirA);
    U = std::make_shared<Tensor2d>("T1 (Q|IJ)", nQ, naoccA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    L = std::make_shared<Tensor2d>("T1 (Q|JI)", nQ, naoccA, naoccA);
    L->swap_3index_col(U);
    U.reset();
    Vab->gemm(false, false, L, X, 2.0, 0.0);
    X.reset();
    L.reset();
    Vab->write(psio_, PSIF_DFOCC_AMPS);
    Vab.reset();

    // Build V_iabj
    // V_iabj = -1/2 \sum_{me} U(ib,me) L(me,ja)
    U = std::make_shared<Tensor2d>("U2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);
    X = std::make_shared<Tensor2d>("X (IB|JA)", naoccA, navirA, naoccA, navirA);
    X->gemm(false, false, U, l2, -0.5, 0.0);
    U.reset();
    // V_iabj += 1/2 \sum_{me} T(ib,me) L'(me,ja)
    t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    L = std::make_shared<Tensor2d>("L2p (IB|JA)", naoccA, navirA, naoccA, navirA);
    ccsd_t2_prime_amps(L, l2);
    X->gemm(false, false, t2, L, 0.5, 1.0);
    t2.reset();
    L.reset();
    V = std::make_shared<Tensor2d>("V (IA|BJ)", naoccA, navirA, navirA, naoccA);
    V->sort(1423, X, 1.0, 0.0);
    V->write(psio_, PSIF_DFOCC_AMPS);
    X.reset();

    // Build V_ijak
    // V_ijak = \sum_{e} t_j^e V_ieak
    // Xeiak = Vieak
    X = std::make_shared<Tensor2d>("X (EI|AK)", navirA, naoccA, navirA, naoccA);
    X->sort(2134, V, 1.0, 0.0);
    Y = std::make_shared<Tensor2d>("V (JI|AK)", naoccA, naoccA, navirA, naoccA);
    Y->contract(false, false, naoccA, naoccA * naoccA * navirA, navirA, t1A, X, 1.0, 0.0);
    X.reset();
    Vijak = std::make_shared<Tensor2d>("V (IJ|AK)", naoccA, naoccA, navirA, naoccA);
    Vijak->sort(2134, Y, 1.0, 0.0);
    Y.reset();

    // V_ij^Q' -= \sum_{ef} V_iefj b_ef^Q
    X = std::make_shared<Tensor2d>("X (AB|IJ)", navirA, navirA, naoccA, naoccA);
    X->sort(2314, V, 1.0, 0.0);
    Vij->gemm(false, false, bQabA, X, -1.0, 1.0);
    X.reset();
    Vij->write(psio_, PSIF_DFOCC_AMPS);
    Vij.reset();

    // V_ai^Q -= 2\sum_{me} V_maei b_me^Q
    X = std::make_shared<Tensor2d>("X (IB|AJ)", naoccA, navirA, navirA, naoccA);
    X->sort(1324, V, 1.0, 0.0);
    Vai->gemm(false, false, bQiaA, X, -2.0, 1.0);
    X.reset();
    Vai->write(psio_, PSIF_DFOCC_AMPS);
    Vai.reset();

    // V_ab^Q -= \sum_{mn} V_mabn b_mn^Q
    X = std::make_shared<Tensor2d>("X (MN|AB)", naoccA, naoccA, navirA, navirA);
    X->sort(1423, V, 1.0, 0.0);
    V.reset();
    Vab = std::make_shared<Tensor2d>("V (Q|AB)", nQ, navirA, navirA);
    Vab->read(psio_, PSIF_DFOCC_AMPS);
    Vab->gemm(false, false, bQijA, X, -1.0, 1.0);
    Vab->write(psio_, PSIF_DFOCC_AMPS);
    Vab.reset();

    // Vt_ab^Q -= \sum_{mn} V_mabn t_nm^Q
    Vab = std::make_shared<Tensor2d>("Vt (Q|AB)", nQ, navirA, navirA);
    Vab->read(psio_, PSIF_DFOCC_AMPS);
    U = std::make_shared<Tensor2d>("T1 (Q|IJ)", nQ, naoccA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    L = std::make_shared<Tensor2d>("T1 (Q|JI)", nQ, naoccA, naoccA);
    L->swap_3index_col(U);
    U.reset();
    Vab->gemm(false, false, L, X, -1.0, 1.0);
    X.reset();
    L.reset();
    Vab->write(psio_, PSIF_DFOCC_AMPS);
    Vab.reset();

    // cal{V}_ij^Q = \sum_{me} (2V_imje - V_imej) b_me^Q
    X = std::make_shared<Tensor2d>("X (IM|JE)", naoccA, naoccA, naoccA, navirA);
    X->tei_cs1_anti_symm(Vijka, Vijak);
    Vijka.reset();
    Vijak.reset();
    Y = std::make_shared<Tensor2d>("Y (ME|IJ)", naoccA, navirA, naoccA, naoccA);
    Y->sort(2413, X, 1.0, 0.0);
    X.reset();
    Vij = std::make_shared<Tensor2d>("calV (Q|IJ)", nQ, naoccA, naoccA);
    Vij->gemm(false, false, bQiaA, Y, 1.0, 0.0);
    Y.reset();
    Vij->write(psio_, PSIF_DFOCC_AMPS);
    Vij.reset();

    // Build L_ijka
    // L_ijka = \sum{e} L(ja,ie) T(k,e)
    X = std::make_shared<Tensor2d>("X <JA|IK>", naoccA, navirA, naoccA, naoccA);
    X->contract(false, true, naoccA * navirA * naoccA, naoccA, navirA, l2, t1A, 1.0, 0.0);
    L = std::make_shared<Tensor2d>("L <IJ|KA>", naoccA, naoccA, naoccA, navirA);
    L->sort(3142, X, 1.0, 0.0);
    X.reset();
    // L->write(psio_, PSIF_DFOCC_AMPS);

    /*
    // Build tEta_ia^Q = \sum(ef) L'_ieaf b_ef^Q
    // Build L'_ieaf = 2*Lt_ieaf - Lt_iefa
    // Build L'_ieaf = \sum(m,n) (2*Tau_mn^af - Tau_mn^fa)  L_mnie
    Tau = std::make_shared<Tensor2d>("2*Tau(ia,jb) - Tau(ib,ja)", naoccA, navirA, naoccA, navirA);
    Tau->read_symm(psio_, PSIF_DFOCC_AMPS);
    U = std::make_shared<Tensor2d>("2*Tau(ij,ab) - Tau(ji,ab)", naoccA, naoccA, navirA, navirA);
    U->sort(1324, Tau, 1.0, 0.0);
    Tau.reset();
    X = std::make_shared<Tensor2d>("Lambda <IE|AF>", naoccA, navirA, navirA, navirA);
    X->gemm(true, false, L, U, 1.0, 0.0);
    U.reset();
    Y = std::make_shared<Tensor2d>("Temp <EF|IA>", navirA, navirA, naoccA, navirA);
    Y->sort(2413, X, 1.0, 0.0);
    Z = std::make_shared<Tensor2d>("Eta2 (Q|IA)", nQ, naoccA, navirA);
    Z->gemm(false, false, bQabA, Y, 1.0, 0.0);
    Y.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

    // Build tEta_ab^Q = \sum(me) L'_maeb b_me^Q
    Y = std::make_shared<Tensor2d>("Temp <ME|AB>", naoccA, navirA, navirA, navirA);
    Y->sort(1324, X, 1.0, 0.0);
    X.reset();
    Z = std::make_shared<Tensor2d>("Eta2 (Q|AB)", nQ, navirA, navirA);
    Z->gemm(false, false, bQiaA, Y, 1.0, 0.0);
    Y.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();
    */

    // Build tEta_ia^Q = \sum(ef) L'_ieaf b_ef^Q
    // Build L'_ieaf = 2*Lt_ieaf - Lt_iefa
    // Build L'_ieaf = \sum(m,n) (2*Tau_mn^af - Tau_mn^fa)  L_mnie
    // (+)U(ij, ab) = 1/2 (U'_ij^ab + U'_ji^ab) * (2 - \delta_{ij})
    // (-)U(ij, ab) = 1/2 (U'_ij^ab - U'_ji^ab) * (2 - \delta_{ij})
    Tau = std::make_shared<Tensor2d>("2*Tau(ia,jb) - Tau(ib,ja)", naoccA, navirA, naoccA, navirA);
    Tau->read_symm(psio_, PSIF_DFOCC_AMPS);
    U = std::make_shared<Tensor2d>("2*Tau(ij,ab) - Tau(ji,ab)", naoccA, naoccA, navirA, navirA);
    U->sort(1324, Tau, 1.0, 0.0);
    Tau.reset();
    Ts = std::make_shared<Tensor2d>("(+)U' [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    Ta = std::make_shared<Tensor2d>("(-)U' [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    Ts->symm_row_packed4(U);
    Ta->antisymm_row_packed4(U);
    U.reset();

    // Batched & symmetric-packed tEta_ia^Q (2x fewer FLOPs + Bi x fewer bQab reads!)
    Z = std::make_shared<Tensor2d>("Eta2 (Q|IA)", nQ, naoccA, navirA);
    {
        const long int o = naoccA, v = navirA;
        const long int otri = ntri_ijAA, vtri = ntri_abAA;
        const long int ov = o * v, vv = v * v;
        const double *l_d = L->data();
        const double *ts_d = Ts->data();
        const double *ta_d = Ta->data();
        const double *b_d = bQabA->data();
        double *z_d = Z->data();

        // Pack symmetric bQab_tri(nQ, vtri) once from in-core bQabA(nQ, v*v) (NUMA parallel first-touch!)
        std::unique_ptr<double[]> b_tri(new double[static_cast<size_t>(nQ) * vtri]);
#pragma omp parallel for schedule(static)
        for (int Q = 0; Q < nQ; ++Q) {
            const double *bq = b_d + static_cast<size_t>(Q) * vv;
            double *dq = b_tri.get() + static_cast<size_t>(Q) * vtri;
            for (long int e = 0; e < v; ++e) {
                const long int off = e * (e + 1) / 2;
                const double *bqe = bq + e * v;
                for (long int f = 0; f <= e; ++f) dq[off + f] = bqe[f];
            }
        }

        const size_t per_i_bytes = static_cast<size_t>(3 * v * vtri + 2 * v * otri + nQ * v) * sizeof(double);
        const size_t budget = std::min<size_t>(512UL * 1024UL * 1024UL, static_cast<size_t>(0.10 * static_cast<double>(memory)));
        const long int Bi = std::max<long int>(1L, std::min<long int>(4L, std::min<long int>(o, static_cast<long int>(budget / std::max<size_t>(1UL, per_i_bytes)))));

        std::unique_ptr<double[]> Vs_buf(new double[static_cast<size_t>(Bi * v) * otri]);
        std::unique_ptr<double[]> Va_buf(new double[static_cast<size_t>(Bi * v) * otri]);
        std::unique_ptr<double[]> S_buf(new double[static_cast<size_t>(Bi * v) * vtri]);
        std::unique_ptr<double[]> A_buf(new double[static_cast<size_t>(Bi * v) * vtri]);
        std::unique_ptr<double[]> Xsym_buf(new double[static_cast<size_t>(Bi * v) * vtri]);
        std::unique_ptr<double[]> Y_buf(new double[static_cast<size_t>(nQ) * Bi * v]);

        for (long int i0 = 0; i0 < o; i0 += Bi) {
            const long int ni = std::min<long int>(Bi, o - i0);
            const long int niv = ni * v;
#pragma omp parallel for collapse(2) schedule(static)
            for (long int il = 0; il < ni; ++il) {
                for (long int e = 0; e < v; ++e) {
                    const long int ie = (i0 + il) * v + e;
                    double *vs_r = Vs_buf.get() + (il * v + e) * otri;
                    double *va_r = Va_buf.get() + (il * v + e) * otri;
                    long int mn2 = 0;
                    for (long int m = 0; m < o; ++m) {
                        for (long int n = 0; n <= m; ++n, ++mn2) {
                            const double v1 = l_d[(m * o + n) * ov + ie];
                            const double v2 = l_d[(n * o + m) * ov + ie];
                            vs_r[mn2] = 0.5 * (v1 + v2);
                            va_r[mn2] = 0.5 * (v1 - v2);
                        }
                    }
                }
            }
            C_DGEMM('n', 'n', niv, vtri, otri, 1.0, Vs_buf.get(), otri, const_cast<double *>(ts_d), vtri, 0.0,
                    S_buf.get(), vtri);
            C_DGEMM('n', 'n', niv, vtri, otri, 1.0, Va_buf.get(), otri, const_cast<double *>(ta_d), vtri, 0.0,
                    A_buf.get(), vtri);

#pragma omp parallel for collapse(2) schedule(static)
            for (long int il = 0; il < ni; ++il) {
                for (long int a = 0; a < v; ++a) {
                    const double *si = S_buf.get() + il * v * vtri;
                    const double *ai = A_buf.get() + il * v * vtri;
                    double *xrow = Xsym_buf.get() + (il * v + a) * vtri;
                    for (long int e = 0; e < v; ++e) {
                        const long int ae = (a >= e) ? (a * (a + 1) / 2 + e) : (e * (e + 1) / 2 + a);
                        const double p_ae = (a > e) ? 1.0 : -1.0;
                        const double *si_e = si + e * vtri;
                        const double *ai_e = ai + e * vtri;
                        const long int ef_off = e * (e + 1) / 2;
                        for (long int f = 0; f < e; ++f) {
                            const long int af = (a >= f) ? (a * (a + 1) / 2 + f) : (f * (f + 1) / 2 + a);
                            const double p_af = (a > f) ? 1.0 : -1.0;
                            const double x_ef = si_e[af] + p_af * ai_e[af];
                            const double x_fe = si[f * vtri + ae] + p_ae * ai[f * vtri + ae];
                            xrow[ef_off + f] = x_ef + x_fe;
                        }
                        xrow[ef_off + e] = si_e[ae] + p_ae * ai_e[ae];
                    }
                }
            }
            C_DGEMM('n', 't', nQ, niv, vtri, 1.0, b_tri.get(), vtri, Xsym_buf.get(), vtri, 0.0, Y_buf.get(), niv);
#pragma omp parallel for schedule(static)
            for (int Q = 0; Q < nQ; ++Q) {
                double *zq = z_d + static_cast<size_t>(Q) * ov + static_cast<size_t>(i0) * v;
                const double *yq = Y_buf.get() + static_cast<size_t>(Q) * niv;
                for (long int k = 0; k < niv; ++k) zq[k] = yq[k];
            }
        }
    }
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

    // Batched tEta_ab^Q = \sum(me) L'_maeb b_me^Q (Ba <= 24 -> collapses 370 tiny GEMMs into ~16 big GEMMs!)
    Z = std::make_shared<Tensor2d>("Eta2 (Q|AB)", nQ, navirA, navirA);
    {
        const long int o = naoccA, v = navirA;
        const long int otri = ntri_ijAA, vtri = ntri_abAA;
        const long int ov = o * v, vv = v * v;
        const double *l_d = L->data();
        const double *ts_d = Ts->data();
        const double *ta_d = Ta->data();
        const double *bia_d = bQiaA->data();
        double *z_d = Z->data();

        const size_t per_a_bytes = static_cast<size_t>(v * ov + 2 * o * vtri + 2 * o * otri + nQ * v) * sizeof(double);
        const size_t budget = std::min<size_t>(256UL * 1024UL * 1024UL, static_cast<size_t>(0.10 * static_cast<double>(memory)));
        const long int Ba = std::max<long int>(1L, std::min<long int>(6L, std::min<long int>(v, static_cast<long int>(budget / std::max<size_t>(1UL, per_a_bytes)))));

        std::unique_ptr<double[]> Vs_buf(new double[static_cast<size_t>(Ba * o) * otri]);
        std::unique_ptr<double[]> Va_buf(new double[static_cast<size_t>(Ba * o) * otri]);
        std::unique_ptr<double[]> S_buf(new double[static_cast<size_t>(Ba * o) * vtri]);
        std::unique_ptr<double[]> A_buf(new double[static_cast<size_t>(Ba * o) * vtri]);
        std::unique_ptr<double[]> X_buf(new double[static_cast<size_t>(Ba * v) * ov]);
        std::unique_ptr<double[]> Y_buf(new double[static_cast<size_t>(nQ) * Ba * v]);

        for (long int a0 = 0; a0 < v; a0 += Ba) {
            const long int na = std::min<long int>(Ba, v - a0);
            const long int nao = na * o;
            const long int nav = na * v;
#pragma omp parallel for collapse(2) schedule(static)
            for (long int al = 0; al < na; ++al) {
                for (long int m = 0; m < o; ++m) {
                    const long int ma = m * v + (a0 + al);
                    double *vs_r = Vs_buf.get() + (al * o + m) * otri;
                    double *va_r = Va_buf.get() + (al * o + m) * otri;
                    long int kn2 = 0;
                    for (long int k = 0; k < o; ++k) {
                        for (long int n = 0; n <= k; ++n, ++kn2) {
                            const double v1 = l_d[(k * o + n) * ov + ma];
                            const double v2 = l_d[(n * o + k) * ov + ma];
                            vs_r[kn2] = 0.5 * (v1 + v2);
                            va_r[kn2] = 0.5 * (v1 - v2);
                        }
                    }
                }
            }
            C_DGEMM('n', 'n', nao, vtri, otri, 1.0, Vs_buf.get(), otri, const_cast<double *>(ts_d), vtri, 0.0,
                    S_buf.get(), vtri);
            C_DGEMM('n', 'n', nao, vtri, otri, 1.0, Va_buf.get(), otri, const_cast<double *>(ta_d), vtri, 0.0,
                    A_buf.get(), vtri);

#pragma omp parallel for collapse(2) schedule(static)
            for (long int al = 0; al < na; ++al) {
                for (long int b = 0; b < v; ++b) {
                    const double *sa = S_buf.get() + al * o * vtri;
                    const double *aa = A_buf.get() + al * o * vtri;
                    double *xrow = X_buf.get() + (al * v + b) * ov;
                    for (long int m = 0; m < o; ++m) {
                        const double *sam = sa + m * vtri;
                        const double *aam = aa + m * vtri;
                        double *xrm = xrow + m * v;
                        for (long int e = 0; e < b; ++e) {
                            const long int eb = b * (b + 1) / 2 + e;
                            xrm[e] = sam[eb] - aam[eb];
                        }
                        {
                            const long int bb = b * (b + 1) / 2 + b;
                            xrm[b] = sam[bb] - aam[bb];
                        }
                        for (long int e = b + 1; e < v; ++e) {
                            const long int eb = e * (e + 1) / 2 + b;
                            xrm[e] = sam[eb] + aam[eb];
                        }
                    }
                }
            }
            C_DGEMM('n', 't', nQ, nav, ov, 1.0, const_cast<double *>(bia_d), ov, X_buf.get(), ov, 0.0, Y_buf.get(),
                    nav);
#pragma omp parallel for schedule(static)
            for (int Q = 0; Q < nQ; ++Q) {
                double *zq = z_d + static_cast<size_t>(Q) * vv + static_cast<size_t>(a0) * v;
                const double *yq = Y_buf.get() + static_cast<size_t>(Q) * nav;
                for (long int k = 0; k < nav; ++k) zq[k] = yq[k];
            }
        }
    }
    Ts.reset();
    Ta.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

    // Z_ij^Q = \sum_{me} (2*L_imje - L_mije) t_me^Q
    X = std::make_shared<Tensor2d>("X <IM|JE>", naoccA, naoccA, naoccA, navirA);
    X->tei_cs2_anti_symm(L, L);
    L.reset();
    // Y_meij = X_imje
    Y = std::make_shared<Tensor2d>("Y <ME|IJ>", naoccA, navirA, naoccA, naoccA);
    Y->sort(2413, X, 1.0, 0.0);
    // Build Z_ij^Q
    T = std::make_shared<Tensor2d>("T1 (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    Z = std::make_shared<Tensor2d>("Zeta (Q|IJ)", nQ, naoccA, naoccA);
    Z->gemm(false, false, T, Y, 1.0, 0.0);
    T.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

    // n_ij^Q = \sum_{me} (2*L_imje - L_mije) b_me^Q
    Z = std::make_shared<Tensor2d>("Eta (Q|IJ)", nQ, naoccA, naoccA);
    Z->gemm(false, false, bQiaA, Y, 1.0, 0.0);
    Y.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

    // Z_ia^Q = -\sum_{mn} (2*L_mina - L_imna) t_mn^Q
    // Y_mnia = X_mina
    Y = std::make_shared<Tensor2d>("Y <MN|IA>", naoccA, naoccA, naoccA, navirA);
    Y->sort(1324, X, 1.0, 0.0);
    X.reset();
    // Build Z_ia^Q
    T = std::make_shared<Tensor2d>("T1 (Q|IJ)", nQ, naoccA, naoccA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    Z = std::make_shared<Tensor2d>("Zeta (Q|IA)", nQ, naoccA, navirA);
    Z->gemm(false, false, T, Y, -1.0, 0.0);
    T.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

    // n_ia^Q = -\sum_{mn} (2*L_mina - L_imna) b_mn^Q
    Z = std::make_shared<Tensor2d>("Eta (Q|IA)", nQ, naoccA, navirA);
    Z->gemm(false, false, bQijA, Y, -1.0, 0.0);
    Y.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

    // outfile->Printf("\t3indices done.\n");

}  // end ccsd_pdm_3index_intr

//======================================================================
//    Build y_ia^Q
//======================================================================
void DFOCC::ccsd_pdm_yQia() {
    // defs
    SharedTensor2d K, L, T, U, Tau, V, V2, X, Y, Y2, Z;
    SharedTensor2d Yt, Yp;

    // Read Viajb
    V = std::make_shared<Tensor2d>("V (IA|JB)", naoccA, navirA, naoccA, navirA);
    V->read(psio_, PSIF_DFOCC_AMPS);

    // Read T2
    t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    t2->read_symm(psio_, PSIF_DFOCC_AMPS);

    // Y_iajb = -\sum(me) T(ia,me) X(me,jb)
    // X(me,jb) = V(je,mb)
    X = std::make_shared<Tensor2d>("X (ME|JB)", naoccA, navirA, naoccA, navirA);
    X->sort(3214, V, 1.0, 0.0);
    Y = std::make_shared<Tensor2d>("Y (IA|JB)", naoccA, navirA, naoccA, navirA);
    Y->gemm(false, false, t2, X, -1.0, 0.0);
    X.reset();

    // build T_mi^ae + 2 * T_m^a * T_i^e
    T = std::make_shared<Tensor2d>("T2p (IA|JB)", naoccA, navirA, naoccA, navirA);
    ccsd_t2_prime_amps(T, t2);
    t2.reset();
    {
        const long int o = naoccA, v = navirA, ov = o * v;
        double *t_d = T->data();
        const double *t1_d = t1A->data();
#pragma omp parallel for collapse(2) schedule(static)
        for (long int i = 0; i < o; ++i) {
            for (long int a = 0; a < v; ++a) {
                double *t_ia = t_d + (i * v + a) * ov;
                const double *t1i = t1_d + i * v;
                for (long int j = 0; j < o; ++j) {
                    const double c = 2.0 * t1_d[j * v + a];
                    double *t_iaj = t_ia + j * v;
                    for (long int b = 0; b < v; ++b) t_iaj[b] += c * t1i[b];
                }
            }
        }
    }

    // Y_iabj = -\sum(me) T'(ia,me) X(me,bj)
    // X(me,bj) = V(je,mb)
    X = std::make_shared<Tensor2d>("X (ME|BJ)", naoccA, navirA, navirA, naoccA);
    X->sort(3241, V, 1.0, 0.0);
    V.reset();
    Y2 = std::make_shared<Tensor2d>("Y (IA|BJ)", naoccA, navirA, navirA, naoccA);
    Y2->gemm(false, false, T, X, -1.0, 0.0);
    T.reset();
    X.reset();
    Y2->write(psio_, PSIF_DFOCC_AMPS);
    Y2.reset();

    // Read Viabj
    V = std::make_shared<Tensor2d>("V (IA|BJ)", naoccA, navirA, navirA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);

    // Read U2
    U = std::make_shared<Tensor2d>("U2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);

// Build Vt_iabj = V_iabj - T_i^b * L_j^a
// build U_im^ae - 2 * T_m^a * T_i^e
    {
        const long int o = naoccA, v = navirA, ov = o * v;
        double *u_d = U->data();
        double *v_d = V->data();
        const double *t1_d = t1A->data();
        const double *l1_d = l1A->data();
#pragma omp parallel for collapse(2) schedule(static)
        for (long int i = 0; i < o; ++i) {
            for (long int a = 0; a < v; ++a) {
                double *u_ia = u_d + (i * v + a) * ov;
                double *v_ia = v_d + (i * v + a) * ov;
                const double *t1i = t1_d + i * v;
                for (long int j = 0; j < o; ++j) {
                    const double c_u = 2.0 * t1_d[j * v + a];
                    const double c_v = l1_d[j * v + a];
                    double *u_iaj = u_ia + j * v;
                    for (long int b = 0; b < v; ++b) {
                        u_iaj[b] -= c_u * t1i[b];
                        v_ia[b * o + j] -= t1i[b] * c_v;
                    }
                }
            }
        }
    }

    // Y_iajb += \sum(me) [U(ia,me) + 2 * T_m^a * T_i^e] X(me,jb)
    // X(me,jb) = Vt_(je,bm)
    X = std::make_shared<Tensor2d>("X (ME|JB)", naoccA, navirA, naoccA, navirA);
    X->sort(4213, V, 1.0, 0.0);
    V.reset();
    Y->gemm(false, false, U, X, 1.0, 1.0);
    U.reset();
    X.reset();

    //===================================
    // Build Yt_ijab
    //===================================

    // Yt_ijab = -1/2 (Y_iajb + Y_jbia)
    Yt = std::make_shared<Tensor2d>("Y2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Yt->sort(1324, Y, -0.5, 0.0);
    Yt->sort(3142, Y, -0.5, 1.0);
    Y.reset();

    // Yt_ijab += 1/2 Y_ijab
    U = std::make_shared<Tensor2d>("Y <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    Yt->axpy(U, 0.5);
    U.reset();

    // Yt_ijab -= 1/2 (Y_jabi + Y_ibaj)
    Y = std::make_shared<Tensor2d>("Y (IA|BJ)", naoccA, navirA, navirA, naoccA);
    Y->read(psio_, PSIF_DFOCC_AMPS);
    Yt->sort(4123, Y, -0.5, 1.0);
    Yt->sort(1432, Y, -0.5, 1.0);
    Y.reset();

    // Build S_i^a = \sum(m) T_m^a \sum(e) T_i^e * L_m^e
    SharedTensor2d Sij = std::make_shared<Tensor2d>("S <I|J>", naoccA, naoccA);
    SharedTensor2d s1 = std::make_shared<Tensor2d>("S <I|A>", naoccA, navirA);
    Sij->gemm(false, true, t1A, l1A, 1.0, 0.0);
    s1->gemm(false, false, Sij, t1A, 1.0, 0.0);
    Sij.reset();

// Yt_ijab += 3/2 (t_i^a * s_j^b + t_j^b * t_i^a)
    {
        const long int o = naoccA, v = navirA, vv = v * v;
        double *yt_d = Yt->data();
        const double *t1_d = t1A->data();
        const double *s1_d = s1->data();
#pragma omp parallel for collapse(2) schedule(static)
        for (long int i = 0; i < o; ++i) {
            for (long int j = 0; j < o; ++j) {
                double *yt_ij = yt_d + (i * o + j) * vv;
                const double *t1i = t1_d + i * v;
                const double *t1j = t1_d + j * v;
                const double *s1i = s1_d + i * v;
                const double *s1j = s1_d + j * v;
                for (long int a = 0; a < v; ++a) {
                    const double c1 = 1.5 * t1i[a];
                    const double c2 = 1.5 * s1i[a];
                    double *yt_ija = yt_ij + a * v;
                    for (long int b = 0; b < v; ++b) {
                        yt_ija[b] += c1 * s1j[b] + c2 * t1j[b];
                    }
                }
            }
        }
    }
    s1.reset();

    // Yt_ijab -= V_jabi + V_ibaj
    V = std::make_shared<Tensor2d>("V (IA|BJ)", naoccA, navirA, navirA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    Yt->sort(4123, V, -1.0, 1.0);
    Yt->sort(1432, V, -1.0, 1.0);

    //===================================
    // Build Y'_ijab
    //===================================

    // Y'_ijab = Yt_ijab + V_jabi + V_ibaj
    Yp = std::make_shared<Tensor2d>("Y2p <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Yp->copy(Yt);
    Yp->sort(4123, V, 1.0, 1.0);
    Yp->sort(1432, V, 1.0, 1.0);
    V.reset();

    // Y'_ijab -= V_iajb + V_jbia
    V = std::make_shared<Tensor2d>("V (IA|JB)", naoccA, navirA, naoccA, navirA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    Yp->sort(1324, V, -1.0, 1.0);
    Yp->sort(3142, V, -1.0, 1.0);
    V.reset();

    //===================================
    // Build y_ia^Q
    //===================================

    // X_imae = 2*Yt_imae - Yp_imea
    X = std::make_shared<Tensor2d>("X <IM|AE>", naoccA, naoccA, navirA, navirA);
    X->tei_cs1_anti_symm(Yt, Yp);
    Yt.reset();
    Yp.reset();
    // Y(me,ia) = X(im,ae)
    Y = std::make_shared<Tensor2d>("Y (ME|IA)", naoccA, navirA, naoccA, navirA);
    Y->sort(2413, X, 1.0, 0.0);
    X.reset();
    // y_ia^Q = \sum(me) b(Q,me) * Y(me,ia)
    Z = std::make_shared<Tensor2d>("Y (Q|IA)", nQ, naoccA, navirA);
    Z->gemm(false, false, bQiaA, Y, 1.0, 0.0);
    Y.reset();
    Z->write(psio_, PSIF_DFOCC_AMPS);
    Z.reset();

}  // end ccsd_pdm_yQia

}  // namespace dfoccwave
}  // namespace psi
