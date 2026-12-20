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

/** Standard library includes */
#include <algorithm>
#include <cstring>
#include <vector>
#include "psi4/libqt/qt.h"
#include "defines.h"
#include "dfocc.h"

using namespace psi;

namespace psi {
namespace dfoccwave {

void DFOCC::ccsd_tpdm() {
    timer_on("tpdm");
    SharedTensor2d T, U, Tau, G, G2, V, X, Y, Z;
    SharedTensor2d Ts, Ta, Vs, Va, S, A, K;
    SharedTensor2d bQab_tri;  // Loaded ONCE as (nQ, ntri_abAA) and shared by OV and VV blocks
    SharedTensor2d bQia_loc = bQiaA;  // Reuse in-core bQiaA if present, else load ONCE for OO/OV/VV blocks
    if (!bQia_loc && wfn_type_ == "DF-CCSD(T)") {
        bQia_loc = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
        bQia_loc->read(psio_, PSIF_DFOCC_INTS);
    }

    // if (reference_ == "RESTRICTED") {

    //============================
    // OO-Block Correlation TPDM
    //============================

    // G_ij^Q = P+(ij) 2*\cal(V)_ij^Q
    G = std::make_shared<Tensor2d>("Correlation 3-Index TPDM (Q|IJ)", nQ, naoccA, naoccA);
    V = std::make_shared<Tensor2d>("calV (Q|IJ)", nQ, naoccA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, 2.0);
    V.reset();
    // G_ij^Q += P+(ij) V_ij^Q
    V = std::make_shared<Tensor2d>("V (Q|IJ)", nQ, naoccA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, 1.0);
    V.reset();
    // G_ij^Q += P+(ij) Vt_ij^Q
    V = std::make_shared<Tensor2d>("Vt (Q|IJ)", nQ, naoccA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, 1.0);
    V.reset();
    // G_ij^Q -= P+(ij) 2*V'_ij^Q
    V = std::make_shared<Tensor2d>("Vp (Q|IJ)", nQ, naoccA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, -2.0);
    V.reset();
    // G_ij^Q -= P+(ij) Z_ij^Q
    V = std::make_shared<Tensor2d>("Zeta (Q|IJ)", nQ, naoccA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, -1.0);
    V.reset();
    // G_ij^Q -= P+(ij) G_ij t_Q
    G->dirprd123(T1c, GijA, -1.0, 1.0);

    // G_ij^Q += P+(ij) \sum(m) G_mj t_im^Q
    T = std::make_shared<Tensor2d>("T1 (Q|IJ)", nQ, naoccA, naoccA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->contract(false, false, nQ * naoccA, naoccA, naoccA, T, GijA, 1.0, 1.0);
    T.reset();

    // G_ij^Q -= P+(ij) \sum(e) l_j^e (t_ie^Q + Tau_ie^Q)
    T = std::make_shared<Tensor2d>("T1 (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    U = std::make_shared<Tensor2d>("Tau (Q|IA)", nQ, naoccA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 1.0);
    U.reset();
    G->contract(false, true, nQ * naoccA, naoccA, navirA, T, l1A, -1.0, 1.0);
    T.reset();

    // G_ij^Q -= P+(ij) \sum(e) t_j^e (L_ie^Q + 2*V_ei^Q)
    V = std::make_shared<Tensor2d>("V (Q|AI)", nQ, navirA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    T = std::make_shared<Tensor2d>("Temp (Q|IA)", nQ, naoccA, navirA);
    T->swap_3index_col(V);
    V.reset();
    T->scale(2.0);
    U = std::make_shared<Tensor2d>("L2 (Q|IA)", nQ, naoccA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->add(U);
    U.reset();
    G->contract(false, true, nQ * naoccA, naoccA, navirA, T, t1A, -1.0, 1.0);
    T.reset();

    // T3 contribution
    if (wfn_type_ == "DF-CCSD(T)") {
        // G_im^Q += P+(im) \sum(ja) b_ja^Q M_ijam
        T = std::make_shared<Tensor2d>("M <IJ|AM>", naoccA, naoccA, navirA, naoccA);
        T->read(psio_, PSIF_DFOCC_DENS);
        U = std::make_shared<Tensor2d>("M <JA|IM>", naoccA, navirA, naoccA, naoccA);
        U->sort(2314, T, 1.0, 0.0);
        T.reset();
        G->gemm(false, false, bQia_loc, U, 1.0, 1.0);
        U.reset();
    }

    // symmetrize
    G->symmetrize3(G);
    G->scale(2.0);
    G2 = std::make_shared<Tensor2d>("Correlation 3-Index TPDM (Q|OO)", nQ, noccA, noccA);
    G2->set3_act_oo(nfrzc, G);
    G.reset();
    G2->write(psio_, PSIF_DFOCC_DENS);
    if (print_ > 3) G2->print();
    G2.reset();

    //============================
    // OV-Block Correlation TPDM
    //============================

    // G_ia^Q = Tau_ia^Q
    G = std::make_shared<Tensor2d>("Correlation 3-Index TPDM (Q|IA)", nQ, naoccA, navirA);
    T = std::make_shared<Tensor2d>("Tau (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(T, 1.0);
    T.reset();
    // G_ia^Q += L_ia^Q
    T = std::make_shared<Tensor2d>("L2 (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(T, 1.0);
    T.reset();
    // G_ia^Q += Z_ia^Q
    T = std::make_shared<Tensor2d>("Zeta (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(T, 1.0);
    T.reset();
    // G_ia^Q += 2*y_ia^Q
    T = std::make_shared<Tensor2d>("Y (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(T, 2.0);
    T.reset();
    // G_ia^Q -= tEta_ia^Q
    T = std::make_shared<Tensor2d>("Eta2 (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(T, -1.0);
    T.reset();
    // G_ia^Q += l_i^a t_Q
    G->dirprd123(T1c, l1A, 1.0, 1.0);
    // G_ia^Q += t_i^a (l_Q - G_Q - Gt_Q)
    SharedTensor1d Tt = std::make_shared<Tensor1d>("TEMP", nQ);
    Tt->copy(L1c);
    Tt->axpy(gQ, -1.0);
    Tt->axpy(gQt, -1.0);
    G->dirprd123(Tt, t1A, 1.0, 1.0);
    Tt.reset();

    // G_ia^Q += \sum(m) t_m^a (G_im^Q + V_im^Q - 2*Vp_im^Q - n_mi^Q)
    T = std::make_shared<Tensor2d>("Temp (Q|IJ)", nQ, naoccA, naoccA);
    U = std::make_shared<Tensor2d>("Eta (Q|IJ)", nQ, naoccA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->swap_3index_col(U);
    U.reset();
    T->scale(-1.0);
    U = std::make_shared<Tensor2d>("G (Q|IJ)", nQ, naoccA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 1.0);
    U.reset();
    U = std::make_shared<Tensor2d>("V (Q|IJ)", nQ, naoccA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 1.0);
    U.reset();
    U = std::make_shared<Tensor2d>("Vp (Q|IJ)", nQ, naoccA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, -2.0);
    U.reset();
    G->contract(false, false, nQ * naoccA, navirA, naoccA, T, t1A, 1.0, 1.0);
    T.reset();

    // G_ia^Q -= \sum(m) Tau_ma^Q Gt_im
    T = std::make_shared<Tensor2d>("Tau (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->contract233(false, false, naoccA, navirA, GtijA, T, -1.0, 1.0);

    // G_ia^Q += \sum(e) Tau_ie^Q Gt_ea
    G->contract(false, false, nQ * naoccA, navirA, navirA, T, GtabA, 1.0, 1.0);
    T.reset();

    // G_ia^Q += 2\sum(e) t_i^e V_ea^Q
    T = std::make_shared<Tensor2d>("V (Q|AB)", nQ, navirA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->contract233(false, false, naoccA, navirA, t1A, T, 2.0, 1.0);
    T.reset();

    // G_ia^Q += \sum(e) t_ie^Q G_ea
    T = std::make_shared<Tensor2d>("T1 (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    G->contract(false, false, nQ * naoccA, navirA, navirA, T, GabA, 1.0, 1.0);
    T.reset();

    // G_ia^Q += \sum(me) { Ut(ia,me) - 2*X(ia,me) } (t_me^Q - t_em^Q)
    // X(ia,me) = Y(ie,am)
    // Y(ie,am) = 2*V_ieam - V_iema
    T = std::make_shared<Tensor2d>("Temp (Q|IA)", nQ, naoccA, navirA);
    U = std::make_shared<Tensor2d>("T1 (Q|AI)", nQ, navirA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->swap_3index_col(U);
    U.reset();
    T->scale(-1.0);
    U = std::make_shared<Tensor2d>("T1 (Q|IA)", nQ, naoccA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 1.0);
    U.reset();
    Y = std::make_shared<Tensor2d>("Ytemp (IA|BJ)", naoccA, navirA, navirA, naoccA);
    V = std::make_shared<Tensor2d>("V (IA|BJ)", naoccA, navirA, navirA, naoccA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    Y->axpy(V, 2.0);
    V.reset();
    V = std::make_shared<Tensor2d>("V (IA|JB)", naoccA, navirA, naoccA, navirA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    Y->sort(1243, V, -1.0, 1.0);
    V.reset();
    X = std::make_shared<Tensor2d>("X (IA|ME)", naoccA, navirA, naoccA, navirA);
    X->sort(1342, Y, 1.0, 0.0);
    Y.reset();
    U = std::make_shared<Tensor2d>("Ut2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);
    U->axpy(X, -2.0);
    X.reset();
    G->gemm(false, true, T, U, 1.0, 1.0);
    U.reset();
    T.reset();

    // G_ia^Q += \sum(me) Ubar(ia,me) (Gt_em^Q - Gt_me^Q + l_me^Q - l_em^Q)
    U = std::make_shared<Tensor2d>("Gt (Q|AI)", nQ, navirA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    X = std::make_shared<Tensor2d>("L1 (Q|AI)", nQ, navirA, naoccA);
    X->read(psio_, PSIF_DFOCC_AMPS);
    U->axpy(X, -1.0);
    X.reset();
    T = std::make_shared<Tensor2d>("Temp (Q|IA)", nQ, naoccA, navirA);
    T->swap_3index_col(U);
    U.reset();
    U = std::make_shared<Tensor2d>("Gt (Q|IA)", nQ, naoccA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, -1.0);
    U.reset();
    U = std::make_shared<Tensor2d>("L1 (Q|IA)", nQ, naoccA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 1.0);
    U.reset();
    U = std::make_shared<Tensor2d>("2*Tau(ia,jb) - Tau(ib,ja)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);
    G->gemm(false, true, T, U, 1.0, 1.0);
    U.reset();
    T.reset();

    // T3 contribution
    if (wfn_type_ == "DF-CCSD(T)") {
        // G_ia^Q += \sum(jm) b_jm^Q M_jiam
        T = std::make_shared<Tensor2d>("M <IJ|AM>", naoccA, naoccA, navirA, naoccA);
        T->read(psio_, PSIF_DFOCC_DENS);
        U = std::make_shared<Tensor2d>("M <JM|IA>", naoccA, naoccA, naoccA, navirA);
        U->sort(1423, T, 1.0, 0.0);
        T.reset();
        K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IJ)", nQ, naoccA, naoccA);
        K->read(psio_, PSIF_DFOCC_INTS);
        G->gemm(false, false, K, U, 1.0, 1.0);
        U.reset();
        K.reset();

        // G_ia^Q += \sum(jb) b_jb^Q M_ijab
        T = std::make_shared<Tensor2d>("M <IJ|AB>", naoccA, naoccA, navirA, navirA);
        T->read(psio_, PSIF_DFOCC_DENS);
        U = std::make_shared<Tensor2d>("M (JB|IA)", naoccA, navirA, naoccA, navirA);
        U->sort(2413, T, 1.0, 0.0);
        T.reset();
        G->gemm(false, false, bQia_loc, U, 1.0, 1.0);
        U.reset();

        // G_ia^Q += \sum(bd) b_bd^Q M_iabd = \sum(b>=d) b_tri(Q,bd) * (M_iabd + (b!=d)*M_iadb)
        // Batched across Bi <= 4 occupied slices -> Bi x fewer DRAM reads of bQab_tri!
        const long int o = naoccA;
        const long int v = navirA;
        const long int vtri = ntri_abAA;
        const size_t vvv = static_cast<size_t>(v) * v * v;
        if (!bQab_tri) {
            bQab_tri = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
            bQab_tri->read(psio_, PSIF_DFOCC_INTS);
        }
        const size_t per_i_b = static_cast<size_t>(v * vtri + nQ * v) * sizeof(double);
        const size_t b_lim = std::min<size_t>(512UL * 1024UL * 1024UL, static_cast<size_t>(0.10 * static_cast<double>(memory)));
        const long int Bi = Miabd_cache_ ? std::max<long int>(1L, std::min<long int>(4L, std::min<long int>(o, static_cast<long int>(b_lim / std::max<size_t>(1UL, per_i_b))))) : 1L;
        if (!Miabd_cache_) {
            U = std::make_shared<Tensor2d>("M[I] <A|BD>", navirA, navirA * navirA);
        }
        std::unique_ptr<double[]> M_sym_p(new double[static_cast<size_t>(Bi * v) * vtri]);
        std::unique_ptr<double[]> G2_buf_p(new double[static_cast<size_t>(nQ) * Bi * v]);
        double *M_sym_d = M_sym_p.get();
        double *G2_buf_d = G2_buf_p.get();
        double *g_d = G->data();
        const long int ov = o * v;
        for (long int i0 = 0; i0 < o; i0 += Bi) {
            const long int ni = std::min<long int>(Bi, o - i0);
            const long int niv = ni * v;
            for (long int il = 0; il < ni; ++il) {
                const long int i = i0 + il;
                const double *mi_ptr = nullptr;
                if (Miabd_cache_) {
                    mi_ptr = Miabd_cache_.get() + static_cast<size_t>(i) * vvv;
                } else {
                    U->myread(psio_, PSIF_DFOCC_MIABC, static_cast<size_t>(i) * vvv * sizeof(double));
                    mi_ptr = U->data();
                }
#pragma omp parallel for schedule(static)
                for (long int a = 0; a < v; ++a) {
                    const double *ma = mi_ptr + a * v * v;
                    double *dst = M_sym_d + (il * v + a) * vtri;
                    for (long int b = 0; b < v; ++b) {
                        const long int row_off = b * (b + 1) / 2;
                        for (long int d = 0; d < b; ++d) {
                            dst[row_off + d] = ma[b * v + d] + ma[d * v + b];
                        }
                        dst[row_off + b] = ma[b * v + b];
                    }
                }
            }
            C_DGEMM('n', 't', nQ, niv, vtri, 1.0, bQab_tri->data(), vtri, M_sym_d, vtri, 0.0, G2_buf_d, niv);
#pragma omp parallel for schedule(static)
            for (int Q = 0; Q < nQ; Q++) {
                double *gq = g_d + static_cast<size_t>(Q) * ov + static_cast<size_t>(i0) * v;
                const double *g2q = G2_buf_d + static_cast<size_t>(Q) * niv;
                for (long int k = 0; k < niv; k++) gq[k] += g2q[k];
            }
        }
        U.reset();
    }

    // Form overall OV Block
    G2 = std::make_shared<Tensor2d>("Correlation 3-Index TPDM (Q|OV)", nQ, noccA, nvirA);
    G2->set3_act_ov(nfrzc, naoccA, navirA, nvirA, G);
    G.reset();
    G2->write(psio_, PSIF_DFOCC_DENS);
    if (print_ > 3) G2->print();

    // Form G_vo^Q
    G = std::make_shared<Tensor2d>("Correlation 3-Index TPDM (Q|VO)", nQ, nvirA, noccA);
    G->swap_3index_col(G2);
    G2.reset();
    G->write(psio_, PSIF_DFOCC_DENS);
    if (print_ > 3) G->print();
    G.reset();

    //============================
    // VV-Block Correlation TPDM
    //============================

    // G_ab^Q -= P+(ab) 2*V_ab^Q
    G = std::make_shared<Tensor2d>("Correlation 3-Index TPDM (Q|AB)", nQ, navirA, navirA);
    V = std::make_shared<Tensor2d>("V (Q|AB)", nQ, navirA, navirA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, -2.0);
    V.reset();
    // G_ab^Q -= P+(ab) 2*Vt_ab^Q
    V = std::make_shared<Tensor2d>("Vt (Q|AB)", nQ, navirA, navirA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, -2.0);
    V.reset();
    // G_ab^Q -= P+(ab) tEta_ab^Q
    V = std::make_shared<Tensor2d>("Eta2 (Q|AB)", nQ, navirA, navirA);
    V->read(psio_, PSIF_DFOCC_AMPS);
    G->axpy(V, -1.0);
    V.reset();
    // G_ab^Q -= P+(ab) G_ab t_Q
    G->dirprd123(T1c, GabA, -1.0, 1.0);

    // G_ab^Q -= P+(ab) \sum(m) (t_am^Q - Tau_ma^Q) l_m^b
    T = std::make_shared<Tensor2d>("Temp (Q|AI)", nQ, navirA, naoccA);
    U = std::make_shared<Tensor2d>("Tau (Q|IA)", nQ, naoccA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->swap_3index_col(U);
    U.reset();
    T->scale(-1.0);
    U = std::make_shared<Tensor2d>("T1 (Q|AI)", nQ, navirA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 1.0);
    U.reset();
    G->contract(false, false, nQ * navirA, navirA, naoccA, T, l1A, -1.0, 1.0);
    T.reset();

    // G_ab^Q += P+(ab) \sum(m) (Eta_ma^Q + G_am^Q + L_ma^Q + 2*V_am^Q) t_m^b
    U = std::make_shared<Tensor2d>("Eta (Q|IA)", nQ, naoccA, navirA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T = std::make_shared<Tensor2d>("L2 (Q|IA)", nQ, naoccA, navirA);
    T->read(psio_, PSIF_DFOCC_AMPS);
    U->add(T);
    T.reset();
    T = std::make_shared<Tensor2d>("Temp (Q|AI)", nQ, navirA, naoccA);
    T->swap_3index_col(U);
    U.reset();
    U = std::make_shared<Tensor2d>("G (Q|AI)", nQ, navirA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 1.0);
    U.reset();
    U = std::make_shared<Tensor2d>("V (Q|AI)", nQ, navirA, naoccA);
    U->read(psio_, PSIF_DFOCC_AMPS);
    T->axpy(U, 2.0);
    U.reset();
    G->contract(false, false, nQ * navirA, navirA, naoccA, T, t1A, 1.0, 1.0);
    T.reset();

    // G_ab^Q += P+(ab) \sum(ef) Vt_aebf b_ef^Q
    // Exploits b(Q, e, f) == b(Q, f, e) (2x fewer FLOPs) and b-batching (Bb x fewer DRAM reads of bQab_tri)!
    if (!bQab_tri) {
        bQab_tri = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
        bQab_tri->read(psio_, PSIF_DFOCC_INTS);
    }

    // (+)Ut(mn, ae) = 1/2 (Ut_mn^ae + Ut_nm^ae) * (2 - \delta_{mn})
    // (-)Ut(mn, ae) = 1/2 (Ut_mn^ae - Ut_nm^ae) * (2 - \delta_{mn})
    T = std::make_shared<Tensor2d>("Ut2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    T->read_symm(psio_, PSIF_DFOCC_AMPS);
    U = std::make_shared<Tensor2d>("Ut2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->sort(1324, T, 1.0, 0.0);
    T.reset();
    Ts = std::make_shared<Tensor2d>("(+)Ut [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    Ta = std::make_shared<Tensor2d>("(-)Ut [I>=J|A>=B]", ntri_ijAA, ntri_abAA);
    Ts->symm_row_packed4(U);
    Ta->antisymm_row_packed4(U);
    U.reset();

    // Symmetric & Anti-symmetric contributions
    U = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tau = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Tau->sort(1324, U, 1.0, 0.0);
    U.reset();
    {
        const long int o = naoccA;
        const long int v = navirA;
        const long int otri = ntri_ijAA;
        const long int vtri = ntri_abAA;
        const size_t bb_budget = std::min<size_t>(2048UL * 1024UL * 1024UL, static_cast<size_t>(0.12 * static_cast<double>(memory)));
        const long int max_bb = std::max<long int>(
            1L, std::min<long int>(16L, static_cast<long int>(bb_budget / std::max<size_t>(1UL, static_cast<size_t>(3 * v * vtri) * sizeof(double)))));
        const long int Bb = std::min<long int>(v, max_bb);

        std::unique_ptr<double[]> Vs_buf(new double[static_cast<size_t>(Bb * v) * otri]);
        std::unique_ptr<double[]> Va_buf(new double[static_cast<size_t>(Bb * v) * otri]);
        std::unique_ptr<double[]> S_buf(new double[static_cast<size_t>(Bb * v) * vtri]);
        std::unique_ptr<double[]> A_buf(new double[static_cast<size_t>(Bb * v) * vtri]);
        std::unique_ptr<double[]> Vsym_buf(new double[static_cast<size_t>(Bb * v) * vtri]);
        std::unique_ptr<double[]> X_buf(new double[static_cast<size_t>(nQ) * Bb * v]);

        const double *tau_d = Tau->data();
        const double *ts_d = Ts->data();
        const double *ta_d = Ta->data();
        double *g_d = G->data();
        const long int vv = v * v;

        for (long int b0 = 0; b0 < v; b0 += Bb) {
            const long int nb = std::min<long int>(Bb, v - b0);
            const long int nbv = nb * v;

            // Pack Vs_buf[bl*v + f, m>=n] and Va_buf[bl*v + f, m>=n]
#pragma omp parallel for collapse(2) schedule(static)
            for (long int bl = 0; bl < nb; ++bl) {
                for (long int f = 0; f < v; ++f) {
                    const long int bf = (b0 + bl) * v + f;
                    double *vs_row = Vs_buf.get() + (bl * v + f) * otri;
                    double *va_row = Va_buf.get() + (bl * v + f) * otri;
                    long int mn2 = 0;
                    for (long int m = 0; m < o; ++m) {
                        for (long int n = 0; n <= m; ++n, ++mn2) {
                            const double t1 = tau_d[(m * o + n) * vv + bf];
                            const double t2 = tau_d[(n * o + m) * vv + bf];
                            vs_row[mn2] = 0.5 * (t1 + t2);
                            va_row[mn2] = 0.5 * (t1 - t2);
                        }
                    }
                }
            }

            // Batched S_buf(nb*v, vtri) = Vs_buf(nb*v, otri) * Ts(otri, vtri)
            C_DGEMM('n', 'n', nbv, vtri, otri, 1.0, Vs_buf.get(), otri, const_cast<double *>(ts_d), vtri, 0.0,
                    S_buf.get(), vtri);
            C_DGEMM('n', 'n', nbv, vtri, otri, 1.0, Va_buf.get(), otri, const_cast<double *>(ta_d), vtri, 0.0,
                    A_buf.get(), vtri);

            // Pack symmetric Vsym_buf[bl*v + a, e>=f] = V[b](a, e, f) + (e != f) * V[b](a, f, e)
#pragma omp parallel for collapse(2) schedule(static)
            for (long int bl = 0; bl < nb; ++bl) {
                for (long int a = 0; a < v; ++a) {
                    const double *sb = S_buf.get() + bl * v * vtri;
                    const double *ab = A_buf.get() + bl * v * vtri;
                    double *vrow = Vsym_buf.get() + (bl * v + a) * vtri;
                    for (long int e = 0; e < v; ++e) {
                        const long int ae = (a >= e) ? (a * (a + 1) / 2 + e) : (e * (e + 1) / 2 + a);
                        const double p_ae = (a > e) ? 1.0 : -1.0;
                        const double *sb_e = sb + e * vtri;
                        const double *ab_e = ab + e * vtri;
                        const long int ef_off = e * (e + 1) / 2;
                        for (long int f = 0; f < e; ++f) {
                            const long int af = (a >= f) ? (a * (a + 1) / 2 + f) : (f * (f + 1) / 2 + a);
                            const double p_af = (a > f) ? 1.0 : -1.0;
                            const double v_ef = sb[f * vtri + ae] + p_ae * ab[f * vtri + ae];
                            const double v_fe = sb_e[af] + p_af * ab_e[af];
                            vrow[ef_off + f] = v_ef + v_fe;
                        }
                        vrow[ef_off + e] = sb_e[ae] + p_ae * ab_e[ae];
                    }
                }
            }

            // X_buf(nQ, nb*v) = bQab_tri(nQ, vtri) * Vsym_buf(nb*v, vtri)^T  (2x fewer FLOPs + Bb x fewer DRAM reads!)
            C_DGEMM('n', 't', nQ, nbv, vtri, 1.0, bQab_tri->data(), vtri, Vsym_buf.get(), vtri, 0.0, X_buf.get(),
                    nbv);

#pragma omp parallel for schedule(static)
            for (int Q = 0; Q < nQ; ++Q) {
                double *gq = g_d + static_cast<size_t>(Q) * vv;
                const double *xq = X_buf.get() + static_cast<size_t>(Q) * nbv;
                for (long int bl = 0; bl < nb; ++bl) {
                    const long int b = b0 + bl;
                    const double *xqb = xq + bl * v;
                    for (long int a = 0; a < v; ++a) {
                        gq[a * v + b] += xqb[a];
                    }
                }
            }
        }
    }
    Tau.reset();
    Ts.reset();
    Ta.reset();
    bQab_tri.reset();

    /*
    // Read Tau
    U = std::make_shared<Tensor2d>("Tau (IA|JB)", naoccA, navirA, naoccA, navirA);
    U->read_symm(psio_, PSIF_DFOCC_AMPS);
    Tau = std::make_shared<Tensor2d>("Tau <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Tau->sort(1324, U, 1.0, 0.0);
    U.reset();
    // Read Ut
    T = std::make_shared<Tensor2d>("Ut2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    T->read_symm(psio_, PSIF_DFOCC_AMPS);
    U = std::make_shared<Tensor2d>("Ut2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    U->sort(1324, T, 1.0, 0.0);
    T.reset();
    // Vt_(ab,cd) = \sum(mn) Ut(mn,ab) Tau(mn,cd)
    V = std::make_shared<Tensor2d>("V <AB|CD>", navirA, navirA, navirA, navirA);
    V->gemm(true, false, U, Tau, 1.0, 0.0);
    Tau.reset();
    U.reset();
    X = std::make_shared<Tensor2d>("X <BD|AC>", navirA, navirA, navirA, navirA);
    X->sort(2413, V, 1.0, 0.0);
    V.reset();
    // Read b_ef^Q
    bQabA = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, navirA, navirA);
    bQabA->read(psio_, PSIF_DFOCC_INTS, true, true);
    // G_ab^Q += P+(ab) \sum(ef) Vt_aebf b_ef^Q
    G->gemm(false, false, bQabA, X, 1.0, 1.0);
    X.reset();
    bQabA.reset();
    */

    // T3 contribution
    if (wfn_type_ == "DF-CCSD(T)") {
        // G_ab^Q += P+(ab) \sum(ic) b_ic^Q M_icab
        const long int v = navirA;
        const size_t vv = static_cast<size_t>(v) * v;
        const size_t vvv = vv * v;
        if (Miabd_cache_) {
            // Single big C_DGEMM across ALL i*c at once: G(nQ, v^2) += bQia(nQ, o*v) * Miabd_cache_(o*v, v^2)!
            C_DGEMM('n', 'n', nQ, static_cast<long int>(vv), static_cast<long int>(naoccA) * v, 1.0, bQia_loc->data(),
                    static_cast<long int>(naoccA) * v, Miabd_cache_.get(), static_cast<long int>(vv), 1.0, G->data(),
                    static_cast<long int>(vv));
        } else {
            U = std::make_shared<Tensor2d>("M[I] <A|BD>", navirA, navirA * navirA);
            T = std::make_shared<Tensor2d>("B[I] (Q|A)", nQ, navirA);
            const double *k_d = bQia_loc->data();
            double *t_d = T->data();
            const long int ov = static_cast<long int>(naoccA) * v;
            for (int i = 0; i < naoccA; i++) {
                U->myread(psio_, PSIF_DFOCC_MIABC, static_cast<size_t>(i) * vvv * sizeof(double));
#pragma omp parallel for schedule(static)
                for (int Q = 0; Q < nQ; Q++) {
                    std::memcpy(t_d + static_cast<size_t>(Q) * v,
                                k_d + static_cast<size_t>(Q) * ov + static_cast<size_t>(i) * v,
                                static_cast<size_t>(v) * sizeof(double));
                }
                C_DGEMM('n', 'n', nQ, static_cast<long int>(vv), v, 1.0, t_d, v, U->data(), static_cast<long int>(vv),
                        1.0, G->data(), static_cast<long int>(vv));
            }
            U.reset();
            T.reset();
        }
        bQia_loc.reset();
    }
    // Release Miabd_cache_ or delete disk file
    if (Miabd_cache_) {
        Miabd_cache_.reset();
        Miabd_cache_size_ = 0;
    } else {
        remove_binary_file(PSIF_DFOCC_MIABC);
    }

    // symmetrize
    // G->print();
    G->symmetrize3(G);
    G->scale(2.0);
    G2 = std::make_shared<Tensor2d>("Correlation 3-Index TPDM (Q|VV)", nQ, nvirA, nvirA);
    G2->set3_act_vv(G);
    G.reset();
    G2->write(psio_, PSIF_DFOCC_DENS, true, true);
    if (print_ > 3) G2->print();
    G2.reset();

    //}// end if (reference_ == "RESTRICTED")
    // else if (reference_ == "UNRESTRICTED") {
    //}// else if (reference_ == "UNRESTRICTED")
    timer_off("tpdm");
}  // end ccsd_tpdm

}  // namespace dfoccwave
}  // namespace psi
