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
#include <array>
#include <cmath>
#include <cstring>
#include <ctime>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef USING_LAPACK_MKL
#include <mkl.h>
#endif

#include "psi4/libpsi4util/process.h"
#include "psi4/libqt/qt.h"

#include "defines.h"
#include "dfocc.h"

namespace psi {
namespace dfoccwave {

/*======================================================================
  Optimized exact UHF DF-CCSD(T) (AAA, BBB, AAB, ABB):
   - Zero per-triple disk I/O (in-core shared <I||BC> / <I|Bc> when RAM permits,
     else clean on-the-fly generation from B(Q|IA) + B(Q|AB) without open/close storms)
   - Zero per-triple Tensor2d heap allocations or inside-loop G_ijab/K_IjAb disk reads
   - Adaptive outer-loop OpenMP (with MKL pinned to 1 thread) for large Nijk vs
     full multi-threaded MKL + OpenMP raw-pointer transpose/energy kernels for small Nijk
   - Pure raw-pointer inner loops (zero ->get()/->set()/ab_idx indirection)
======================================================================*/
void DFOCC::uccsd_triples_hm() {
    pair_index();

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    const long int oA = naoccA, oB = naoccB;
    const long int vA = navirA, vB = navirB;
    const long int vA2 = vA * vA, vB2 = vB * vB;
    const long int vA3 = vA2 * vA, vB3 = vB2 * vB;
    const long int vAB = vA * vB;

    const size_t total_mem = Process::environment.get_memory();

    // Extract Fock diagonals, Fock ov blocks, and T1 into flat contiguous arrays
    std::vector<double> FoA(oA), FvA(vA), FovA(oA * vA), t1A_raw(oA * vA);
    std::vector<double> FoB(oB), FvB(vB), FovB(oB * vB), t1B_raw(oB * vB);
    for (long int i = 0; i < oA; ++i) {
        FoA[i] = FockA->get(i + nfrzc, i + nfrzc);
        for (long int a = 0; a < vA; ++a) {
            FovA[i * vA + a] = FockA->get(i + nfrzc, a + noccA);
            t1A_raw[i * vA + a] = t1A->get(i, a);
        }
    }
    for (long int a = 0; a < vA; ++a) FvA[a] = FockA->get(a + noccA, a + noccA);
    for (long int i = 0; i < oB; ++i) {
        FoB[i] = FockB->get(i + nfrzc, i + nfrzc);
        for (long int a = 0; a < vB; ++a) {
            FovB[i * vB + a] = FockB->get(i + nfrzc, a + noccB);
            t1B_raw[i * vB + a] = t1B->get(i, a);
        }
    }
    for (long int a = 0; a < vB; ++a) FvB[a] = FockB->get(a + noccB, a + noccB);

    // Read packed B(Q|A>=B) and B(Q|a>=b) and transpose B(Q|IA) / B(Q|ia) once
    SharedTensor2d bQabA_c = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
    bQabA_c->read(psio_, PSIF_DFOCC_INTS);
    SharedTensor2d bQabB_c = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|ab)", nQ, ntri_abBB);
    bQabB_c->read(psio_, PSIF_DFOCC_INTS);
    SharedTensor2d biaQA = std::make_shared<Tensor2d>("B (IA|Q)", naoccA * navirA, nQ);
    biaQA->trans(bQiaA);
    SharedTensor2d biaQB = std::make_shared<Tensor2d>("B (ia|Q)", naoccB * navirB, nQ);
    biaQB->trans(bQiaB);

    const double *biaQA_d = biaQA->data();
    const double *biaQB_d = biaQB->data();
    const double *bQabA_d = bQabA_c->data();
    const double *bQabB_d = bQabB_c->data();

    // Helper: build one slice G[i](a, b*v + c) = <ia||bc> = (ib|ac) - (ic|ba) for AAA or BBB
    auto build_G_same = [&](long int i, long int v, long int vtri, const double *biaQ, const double *bQab,
                            double *Jc_tmp, double *dst) {
        C_DGEMM('n', 'n', v, vtri, nQ, 1.0, const_cast<double *>(biaQ + i * v * nQ), nQ,
                const_cast<double *>(bQab), vtri, 0.0, Jc_tmp, vtri);
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            double *dst_a = dst + a * v * v;
            for (long int b = 0; b < v; ++b) {
                const double *jc_b = Jc_tmp + b * vtri;
                const long int ba_idx = index2(b, a);
                double *dst_ab = dst_a + b * v;
                for (long int c = 0; c < v; ++c) {
                    dst_ab[c] = jc_b[index2(a, c)] - Jc_tmp[c * vtri + ba_idx];
                }
            }
        }
    };

    // Helper: build one slice K[i](b, a*v2 + c) = (ia|bc) for K_i_AbC (BABA) or K_I_aBc (ABAB)
    auto build_K_mixed = [&](long int i, long int v1, long int v2, long int v2tri, const double *biaQ1,
                             const double *bQab2, double *Jc_tmp, double *dst) {
        C_DGEMM('n', 'n', v1, v2tri, nQ, 1.0, const_cast<double *>(biaQ1 + i * v1 * nQ), nQ,
                const_cast<double *>(bQab2), v2tri, 0.0, Jc_tmp, v2tri);
#pragma omp parallel for schedule(static)
        for (long int b = 0; b < v2; ++b) {
            double *dst_b = dst + b * v1 * v2;
            for (long int a = 0; a < v1; ++a) {
                const double *jc_a = Jc_tmp + a * v2tri;
                double *dst_ba = dst_b + a * v2;
                std::memcpy(dst_ba, jc_a + b * (b + 1) / 2, (b + 1) * sizeof(double));
                for (long int c = b + 1; c < v2; ++c) {
                    dst_ba[c] = jc_a[c * (c + 1) / 2 + b];
                }
            }
        }
    };

    // Determine if all 4 (ov|vv) tensors fit in shared RAM simultaneously (up to 65% of memory)
    const size_t total_ovvv_bytes =
        (static_cast<size_t>(oA) * vA3 + static_cast<size_t>(oB) * vB3 +
         static_cast<size_t>(oB) * vB * vA2 + static_cast<size_t>(oA) * vA * vB2) *
        sizeof(double);
    const bool ovvv_incore = (total_ovvv_bytes <= static_cast<size_t>(0.65 * static_cast<double>(total_mem)));

    outfile->Printf("\tUsing optimized %s UHF (T) algorithm (ovvv = %.3lf GiB, threads = %i)...\n\n",
                    ovvv_incore ? "in-core" : "on-the-fly",
                    static_cast<double>(total_ovvv_bytes) / (1024.0 * 1024.0 * 1024.0), nthreads);

    std::vector<double> G_AAAA_all, G_BBBB_all, K_BABA_all, K_ABAB_all;
    if (ovvv_incore) {
        std::vector<double> Jc_tmp(static_cast<size_t>(std::max(vA, vB)) * std::max<long int>(ntri_abAA, ntri_abBB));
        G_AAAA_all.resize(static_cast<size_t>(oA) * vA3);
        for (long int i = 0; i < oA; ++i) {
            build_G_same(i, vA, ntri_abAA, biaQA_d, bQabA_d, Jc_tmp.data(), G_AAAA_all.data() + static_cast<size_t>(i) * vA3);
        }
        G_BBBB_all.resize(static_cast<size_t>(oB) * vB3);
        for (long int i = 0; i < oB; ++i) {
            build_G_same(i, vB, ntri_abBB, biaQB_d, bQabB_d, Jc_tmp.data(), G_BBBB_all.data() + static_cast<size_t>(i) * vB3);
        }
        K_BABA_all.resize(static_cast<size_t>(oB) * vB * vA2);
        for (long int i = 0; i < oB; ++i) {
            build_K_mixed(i, vB, vA, ntri_abAA, biaQB_d, bQabA_d, Jc_tmp.data(),
                          K_BABA_all.data() + static_cast<size_t>(i) * vB * vA2);
        }
        K_ABAB_all.resize(static_cast<size_t>(oA) * vA * vB2);
        for (long int i = 0; i < oA; ++i) {
            build_K_mixed(i, vA, vB, ntri_abBB, biaQA_d, bQabB_d, Jc_tmp.data(),
                          K_ABAB_all.data() + static_cast<size_t>(i) * vA * vB2);
        }
    }

    // Read T2 tensors once
    SharedTensor2d t2AA = std::make_shared<Tensor2d>("T2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    t2AA->read_anti_symm(psio_, PSIF_DFOCC_AMPS);
    SharedTensor2d t2BB = std::make_shared<Tensor2d>("T2 <ij|ab>", naoccB, naoccB, navirB, navirB);
    t2BB->read_anti_symm(psio_, PSIF_DFOCC_AMPS);
    SharedTensor2d t2AB = std::make_shared<Tensor2d>("T2 <Ij|Ab>", naoccA, naoccB, navirA, navirB);
    t2AB->read(psio_, PSIF_DFOCC_AMPS);
    SharedTensor2d t2BA = std::make_shared<Tensor2d>("T2 <iJ|aB>", naoccB, naoccA, navirB, navirA);
    t2BA->sort(2143, t2AB, 1.0, 0.0);

    // Build <IJ||AK>, <ij||ak>, <IJ||AB>, <ij||ab>, <Ij|Ka>, <Ij|Ak>, <Ij|Ab> ONCE in RAM
    SharedTensor2d G_IJAK, G_ijak, G_IJAB, G_ijab, K_IjKa, K_IjAk, K_IjAb;
    {
        SharedTensor2d J_IAJK = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IA|JK)", naoccA, navirA, naoccA, naoccA);
        J_IAJK->gemm(true, false, bQiaA, bQijA, 1.0, 0.0);
        SharedTensor2d J_JAIK = std::make_shared<Tensor2d>("J (JA|IK)", naoccA, navirA, naoccA, naoccA);
        J_JAIK->sort(3214, J_IAJK, -1.0, 0.0);
        J_IAJK->axpy(J_JAIK, 1.0);
        J_JAIK.reset();
        G_IJAK = std::make_shared<Tensor2d>("G <IJ||AK>", naoccA, naoccA, navirA, naoccA);
        G_IJAK->sort(1324, J_IAJK, 1.0, 0.0);
    }
    {
        SharedTensor2d J_iajk = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (ia|jk)", naoccB, navirB, naoccB, naoccB);
        J_iajk->gemm(true, false, bQiaB, bQijB, 1.0, 0.0);
        SharedTensor2d J_jaik = std::make_shared<Tensor2d>("J (ja|ik)", naoccB, navirB, naoccB, naoccB);
        J_jaik->sort(3214, J_iajk, -1.0, 0.0);
        J_iajk->axpy(J_jaik, 1.0);
        J_jaik.reset();
        G_ijak = std::make_shared<Tensor2d>("G <ij||ak>", naoccB, naoccB, navirB, naoccB);
        G_ijak->sort(1324, J_iajk, 1.0, 0.0);
    }
    {
        SharedTensor2d J_IAJB = std::make_shared<Tensor2d>("J (IA|JB)", naoccA, navirA, naoccA, navirA);
        J_IAJB->gemm(true, false, bQiaA, bQiaA, 1.0, 0.0);
        G_IJAB = std::make_shared<Tensor2d>("G <IJ||AB>", naoccA, naoccA, navirA, navirA);
        G_IJAB->sort(1324, J_IAJB, 1.0, 0.0);
        G_IJAB->sort(1342, J_IAJB, -1.0, 1.0);
    }
    {
        SharedTensor2d J_iajb = std::make_shared<Tensor2d>("J (ia|jb)", naoccB, navirB, naoccB, navirB);
        J_iajb->gemm(true, false, bQiaB, bQiaB, 1.0, 0.0);
        G_ijab = std::make_shared<Tensor2d>("G <ij||ab>", naoccB, naoccB, navirB, navirB);
        G_ijab->sort(1324, J_iajb, 1.0, 0.0);
        G_ijab->sort(1342, J_iajb, -1.0, 1.0);
    }
    {
        SharedTensor2d J_IJka = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IJ|ka)", naoccA, naoccA, naoccB, navirB);
        J_IJka->gemm(true, false, bQijA, bQiaB, 1.0, 0.0);
        K_IjKa = std::make_shared<Tensor2d>("K <Ij|Ka>", naoccA, naoccB, naoccA, navirB);
        K_IjKa->sort(1324, J_IJka, 1.0, 0.0);
    }
    {
        SharedTensor2d J_IAjk = std::make_shared<Tensor2d>("J (IA|jk)", naoccA, navirA, naoccB, naoccB);
        J_IAjk->gemm(true, false, bQiaA, bQijB, 1.0, 0.0);
        K_IjAk = std::make_shared<Tensor2d>("K <Ij|Ak>", naoccA, naoccB, navirA, naoccB);
        K_IjAk->sort(1324, J_IAjk, 1.0, 0.0);
    }
    {
        SharedTensor2d J_IAjb = std::make_shared<Tensor2d>("J (IA|jb)", naoccA, navirA, naoccB, navirB);
        J_IAjb->gemm(true, false, bQiaA, bQiaB, 1.0, 0.0);
        K_IjAb = std::make_shared<Tensor2d>("K <Ij|Ab>", naoccA, naoccB, navirA, navirB);
        K_IjAb->sort(1324, J_IAjb, 1.0, 0.0);
    }

    const double *t2AA_d = t2AA->data();
    const double *t2BB_d = t2BB->data();
    const double *t2AB_d = t2AB->data();
    const double *t2BA_d = t2BA->data();
    const double *G_IJAK_d = G_IJAK->data();
    const double *G_ijak_d = G_ijak->data();
    const double *G_IJAB_d = G_IJAB->data();
    const double *G_ijab_d = G_ijab->data();
    const double *K_IjKa_d = K_IjKa->data();
    const double *K_IjAk_d = K_IjAk->data();
    const double *K_IjAb_d = K_IjAb->data();

    E_t = 0.0;

    // Helper for same-spin AAA and BBB blocks
    auto run_same_spin = [&](const char *label, long int o, long int v, long int vtri,
                             const std::vector<double> &Fo, const std::vector<double> &Fv,
                             const std::vector<double> &Fov, const std::vector<double> &t1_r,
                             const double *t2_d, const double *G_ijak_ptr, const double *G_ijab_ptr,
                             const std::vector<double> &G_all, const double *biaQ, const double *bQab) -> double {
        const long int v2 = v * v;
        const long int v3 = v2 * v;
        std::vector<std::array<long int, 3>> ijk_list;
        for (long int i = 0; i < o; ++i)
            for (long int j = 0; j < i; ++j)
                for (long int k = 0; k < j; ++k) ijk_list.push_back({i, j, k});
        const long int nijk = static_cast<long int>(ijk_list.size());
        outfile->Printf("\tNumber of ijk combinations for %s: %li \n", label, nijk);
        if (nijk == 0) return 0.0;

        const bool outer_omp = ovvv_incore && (nijk >= 2 * nthreads) &&
                               (static_cast<size_t>(nthreads) * 2UL * v3 * sizeof(double) <=
                                static_cast<size_t>(0.25 * static_cast<double>(total_mem)));

        double sum = 0.0;
        if (outer_omp) {
            std::vector<std::vector<double>> X_thr(nthreads, std::vector<double>(v3));
            std::vector<std::vector<double>> Y_thr(nthreads, std::vector<double>(v3));
            ScopedBlasSingleThread blas_guard;
#pragma omp parallel for schedule(dynamic) num_threads(nthreads) reduction(+ : sum)
            for (long int idx = 0; idx < nijk; ++idx) {
                const long int i = ijk_list[idx][0], j = ijk_list[idx][1], k = ijk_list[idx][2];
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                double *X = X_thr[tid].data();
                double *Y = Y_thr[tid].data();
                const double *GI = G_all.data() + static_cast<size_t>(i) * v3;
                const double *GJ = G_all.data() + static_cast<size_t>(j) * v3;
                const double *GK = G_all.data() + static_cast<size_t>(k) * v3;

                C_DGEMM('n', 'n', v, v2, v, 1.0, const_cast<double *>(t2_d + (i * o + j) * v2), v,
                        const_cast<double *>(GK), v2, 0.0, X, v2);
                C_DGEMM('n', 'n', v, v2, v, -1.0, const_cast<double *>(t2_d + (k * o + j) * v2), v,
                        const_cast<double *>(GI), v2, 1.0, X, v2);
                C_DGEMM('n', 'n', v, v2, v, -1.0, const_cast<double *>(t2_d + (i * o + k) * v2), v,
                        const_cast<double *>(GJ), v2, 1.0, X, v2);

                C_DGEMM('n', 'n', v, v2, o, -1.0, const_cast<double *>(G_ijak_ptr + (k * o + j) * v * o), o,
                        const_cast<double *>(t2_d + i * o * v2), v2, 0.0, Y, v2);
                C_DGEMM('n', 'n', v, v2, o, 1.0, const_cast<double *>(G_ijak_ptr + (k * o + i) * v * o), o,
                        const_cast<double *>(t2_d + j * o * v2), v2, 1.0, Y, v2);
                C_DGEMM('n', 'n', v, v2, o, 1.0, const_cast<double *>(G_ijak_ptr + (i * o + j) * v * o), o,
                        const_cast<double *>(t2_d + k * o * v2), v2, 1.0, Y, v2);

                const double Dijk = Fo[i] + Fo[j] + Fo[k];
                const double *G_ij = G_ijab_ptr + (i * o + j) * v2;
                const double *G_kj = G_ijab_ptr + (k * o + j) * v2;
                const double *G_ik = G_ijab_ptr + (i * o + k) * v2;
                const double *T_ij = t2_d + (i * o + j) * v2;
                const double *T_kj = t2_d + (k * o + j) * v2;
                const double *T_ik = t2_d + (i * o + k) * v2;

                double loc = 0.0;
                for (long int a = 0; a < v; ++a) {
                    const double Dijka = Dijk - Fv[a];
                    const double t_ia = t1_r[i * v + a], t_ja = t1_r[j * v + a], t_ka = t1_r[k * v + a];
                    const double f_ia = Fov[i * v + a], f_ja = Fov[j * v + a], f_ka = Fov[k * v + a];
                    for (long int b = 0; b < a; ++b) {
                        const double Dijkab = Dijka - Fv[b];
                        const long int ab = a * v + b;
                        const double t_ib = t1_r[i * v + b], t_jb = t1_r[j * v + b], t_kb = t1_r[k * v + b];
                        const double f_ib = Fov[i * v + b], f_jb = Fov[j * v + b], f_kb = Fov[k * v + b];
                        const double Gij_ab = G_ij[ab], Gkj_ab = G_kj[ab], Gik_ab = G_ik[ab];
                        const double Tij_ab = T_ij[ab], Tkj_ab = T_kj[ab], Tik_ab = T_ik[ab];
                        for (long int c = 0; c < b; ++c) {
                            const long int ac = a * v + c, ca = c * v + a, cb = c * v + b;
                            const double W = X[a * v2 + cb] - X[b * v2 + ca] - X[c * v2 + ab] +
                                             Y[c * v2 + ab] - Y[a * v2 + cb] - Y[b * v2 + ac];
                            const double V =
                                t1_r[k * v + c] * Gij_ab + Tij_ab * Fov[k * v + c] -
                                t1_r[i * v + c] * Gkj_ab - Tkj_ab * Fov[i * v + c] -
                                t1_r[j * v + c] * Gik_ab - Tik_ab * Fov[j * v + c] -
                                t_ka * G_ij[cb] - T_ij[cb] * f_ka +
                                t_ia * G_kj[cb] + T_kj[cb] * f_ia +
                                t_ja * G_ik[cb] + T_ik[cb] * f_ja -
                                t_kb * G_ij[ac] - T_ij[ac] * f_kb +
                                t_ib * G_kj[ac] + T_kj[ac] * f_ib +
                                t_jb * G_ik[ac] + T_ik[ac] * f_jb;
                            loc += (W + V) * W / (Dijkab - Fv[c]);
                        }
                    }
                }
                sum += loc;
            }
        } else {
            // Multi-threaded MKL + OpenMP raw-pointer energy loop (optimal for small Nijk or out-of-core)
            std::vector<double> X(v3), Y(v3);
            std::vector<double> GI_buf, GJ_buf, GK_buf, Jc_tmp;
            if (!ovvv_incore) {
                GI_buf.resize(v3);
                GJ_buf.resize(v3);
                GK_buf.resize(v3);
                Jc_tmp.resize(static_cast<size_t>(v) * vtri);
            }
            long int last_i = -1, last_j = -1;
            for (long int idx = 0; idx < nijk; ++idx) {
                const long int i = ijk_list[idx][0], j = ijk_list[idx][1], k = ijk_list[idx][2];
                const double *GI = nullptr, *GJ = nullptr, *GK = nullptr;
                if (ovvv_incore) {
                    GI = G_all.data() + static_cast<size_t>(i) * v3;
                    GJ = G_all.data() + static_cast<size_t>(j) * v3;
                    GK = G_all.data() + static_cast<size_t>(k) * v3;
                } else {
                    if (i != last_i) {
                        build_G_same(i, v, vtri, biaQ, bQab, Jc_tmp.data(), GI_buf.data());
                        last_i = i;
                    }
                    if (j != last_j) {
                        build_G_same(j, v, vtri, biaQ, bQab, Jc_tmp.data(), GJ_buf.data());
                        last_j = j;
                    }
                    build_G_same(k, v, vtri, biaQ, bQab, Jc_tmp.data(), GK_buf.data());
                    GI = GI_buf.data();
                    GJ = GJ_buf.data();
                    GK = GK_buf.data();
                }

                C_DGEMM('n', 'n', v, v2, v, 1.0, const_cast<double *>(t2_d + (i * o + j) * v2), v,
                        const_cast<double *>(GK), v2, 0.0, X.data(), v2);
                C_DGEMM('n', 'n', v, v2, v, -1.0, const_cast<double *>(t2_d + (k * o + j) * v2), v,
                        const_cast<double *>(GI), v2, 1.0, X.data(), v2);
                C_DGEMM('n', 'n', v, v2, v, -1.0, const_cast<double *>(t2_d + (i * o + k) * v2), v,
                        const_cast<double *>(GJ), v2, 1.0, X.data(), v2);

                C_DGEMM('n', 'n', v, v2, o, -1.0, const_cast<double *>(G_ijak_ptr + (k * o + j) * v * o), o,
                        const_cast<double *>(t2_d + i * o * v2), v2, 0.0, Y.data(), v2);
                C_DGEMM('n', 'n', v, v2, o, 1.0, const_cast<double *>(G_ijak_ptr + (k * o + i) * v * o), o,
                        const_cast<double *>(t2_d + j * o * v2), v2, 1.0, Y.data(), v2);
                C_DGEMM('n', 'n', v, v2, o, 1.0, const_cast<double *>(G_ijak_ptr + (i * o + j) * v * o), o,
                        const_cast<double *>(t2_d + k * o * v2), v2, 1.0, Y.data(), v2);

                const double Dijk = Fo[i] + Fo[j] + Fo[k];
                const double *G_ij = G_ijab_ptr + (i * o + j) * v2;
                const double *G_kj = G_ijab_ptr + (k * o + j) * v2;
                const double *G_ik = G_ijab_ptr + (i * o + k) * v2;
                const double *T_ij = t2_d + (i * o + j) * v2;
                const double *T_kj = t2_d + (k * o + j) * v2;
                const double *T_ik = t2_d + (i * o + k) * v2;

#pragma omp parallel for schedule(dynamic) reduction(+ : sum)
                for (long int a = 0; a < v; ++a) {
                    const double Dijka = Dijk - Fv[a];
                    const double t_ia = t1_r[i * v + a], t_ja = t1_r[j * v + a], t_ka = t1_r[k * v + a];
                    const double f_ia = Fov[i * v + a], f_ja = Fov[j * v + a], f_ka = Fov[k * v + a];
                    double loc = 0.0;
                    for (long int b = 0; b < a; ++b) {
                        const double Dijkab = Dijka - Fv[b];
                        const long int ab = a * v + b;
                        const double t_ib = t1_r[i * v + b], t_jb = t1_r[j * v + b], t_kb = t1_r[k * v + b];
                        const double f_ib = Fov[i * v + b], f_jb = Fov[j * v + b], f_kb = Fov[k * v + b];
                        const double Gij_ab = G_ij[ab], Gkj_ab = G_kj[ab], Gik_ab = G_ik[ab];
                        const double Tij_ab = T_ij[ab], Tkj_ab = T_kj[ab], Tik_ab = T_ik[ab];
                        for (long int c = 0; c < b; ++c) {
                            const long int ac = a * v + c, ca = c * v + a, cb = c * v + b;
                            const double W = X[a * v2 + cb] - X[b * v2 + ca] - X[c * v2 + ab] +
                                             Y[c * v2 + ab] - Y[a * v2 + cb] - Y[b * v2 + ac];
                            const double V =
                                t1_r[k * v + c] * Gij_ab + Tij_ab * Fov[k * v + c] -
                                t1_r[i * v + c] * Gkj_ab - Tkj_ab * Fov[i * v + c] -
                                t1_r[j * v + c] * Gik_ab - Tik_ab * Fov[j * v + c] -
                                t_ka * G_ij[cb] - T_ij[cb] * f_ka +
                                t_ia * G_kj[cb] + T_kj[cb] * f_ia +
                                t_ja * G_ik[cb] + T_ik[cb] * f_ja -
                                t_kb * G_ij[ac] - T_ij[ac] * f_kb +
                                t_ib * G_kj[ac] + T_kj[ac] * f_ib +
                                t_jb * G_ik[ac] + T_ik[ac] * f_jb;
                            loc += (W + V) * W / (Dijkab - Fv[c]);
                        }
                    }
                    sum += loc;
                }
            }
        }
        return sum;
    };

    // ==================== AAA ====================
    timer_on("CCSD(T)-HM-AAA");
    double sumAAA = run_same_spin("AAA", oA, vA, ntri_abAA, FoA, FvA, FovA, t1A_raw, t2AA_d, G_IJAK_d, G_IJAB_d,
                                  G_AAAA_all, biaQA_d, bQabA_d);
    outfile->Printf("\tAAA (T) energy                     : % 20.14f\n", sumAAA);
    E_t += sumAAA;
    timer_off("CCSD(T)-HM-AAA");

    // ==================== BBB ====================
    timer_on("CCSD(T)-HM-BBB");
    double sumBBB = run_same_spin("BBB", oB, vB, ntri_abBB, FoB, FvB, FovB, t1B_raw, t2BB_d, G_ijak_d, G_ijab_d,
                                  G_BBBB_all, biaQB_d, bQabB_d);
    outfile->Printf("\tBBB (T) energy                     : % 20.14f\n", sumBBB);
    E_t += sumBBB;
    timer_off("CCSD(T)-HM-BBB");

    // ==================== AAB ====================
    timer_on("CCSD(T)-HM-AAB");
    double sumAAB = 0.0;
    {
        std::vector<std::array<long int, 3>> ijk_list;
        for (long int i = 0; i < oA; ++i)
            for (long int j = 0; j < i; ++j)
                for (long int k = 0; k < oB; ++k) ijk_list.push_back({i, j, k});
        const long int nijk = static_cast<long int>(ijk_list.size());
        outfile->Printf("\n\tNumber of ijk combinations for AAB: %li \n", nijk);

        const size_t w_sz = static_cast<size_t>(vA2) * vB;
        const bool outer_omp = ovvv_incore && (nijk >= 2 * nthreads) &&
                               (static_cast<size_t>(nthreads) * 2UL * w_sz * sizeof(double) <=
                                static_cast<size_t>(0.25 * static_cast<double>(total_mem)));

        auto eval_aab_one = [&](long int i, long int j, long int k, const double *Kk, const double *GI,
                                const double *GJ, const double *KI_ab, const double *KJ_ab, double *W, double *Waux,
                                bool inner_omp) -> double {
            // (1) Waux(A, cB) = T_AA[ij](A, E) * Kk(E, cB)
            C_DGEMM('n', 'n', vA, vB * vA, vA, 1.0, const_cast<double *>(t2AA_d + (i * oA + j) * vA2), vA,
                    const_cast<double *>(Kk), vB * vA, 0.0, Waux, vB * vA);
            // W(A, B, c) = Waux(A, c, B) - Waux(B, c, A)
#pragma omp parallel for schedule(static) if (inner_omp)
            for (long int A = 0; A < vA; ++A) {
                for (long int B = 0; B < vA; ++B) {
                    double *dst = W + (A * vA + B) * vB;
                    for (long int c = 0; c < vB; ++c) {
                        dst[c] = Waux[(A * vB + c) * vA + B] - Waux[(B * vB + c) * vA + A];
                    }
                }
            }

            // (2) Waux(B, cA) = G_IJAK[ij](B, M) * t2BA[k](M, cA)
            C_DGEMM('n', 'n', vA, vB * vA, oA, 1.0, const_cast<double *>(G_IJAK_d + (i * oA + j) * vA * oA), oA,
                    const_cast<double *>(t2BA_d + k * oA * vB * vA), vB * vA, 0.0, Waux, vB * vA);
            // W(A, B, c) += Waux(B, c, A) - Waux(A, c, B)
#pragma omp parallel for schedule(static) if (inner_omp)
            for (long int A = 0; A < vA; ++A) {
                for (long int B = 0; B < vA; ++B) {
                    double *dst = W + (A * vA + B) * vB;
                    for (long int c = 0; c < vB; ++c) {
                        dst[c] += Waux[(B * vB + c) * vA + A] - Waux[(A * vB + c) * vA + B];
                    }
                }
            }

            // (3)-(6) directly into W(AB, c)
            C_DGEMM('t', 'n', vA2, vB, vA, 1.0, const_cast<double *>(GI), vA2,
                    const_cast<double *>(t2AB_d + (j * oB + k) * vAB), vB, 1.0, W, vB);
            C_DGEMM('t', 'n', vA2, vB, vA, -1.0, const_cast<double *>(GJ), vA2,
                    const_cast<double *>(t2AB_d + (i * oB + k) * vAB), vB, 1.0, W, vB);
            C_DGEMM('t', 'n', vA2, vB, oA, 1.0, const_cast<double *>(t2AA_d + j * oA * vA2), vA2,
                    const_cast<double *>(K_IjKa_d + (i * oB + k) * oA * vB), vB, 1.0, W, vB);
            C_DGEMM('t', 'n', vA2, vB, oA, -1.0, const_cast<double *>(t2AA_d + i * oA * vA2), vA2,
                    const_cast<double *>(K_IjKa_d + (j * oB + k) * oA * vB), vB, 1.0, W, vB);

            // (7)-(10) into Waux(A, Bc)
            C_DGEMM('n', 'n', vA, vAB, vB, 1.0, const_cast<double *>(t2AB_d + (i * oB + k) * vAB), vB,
                    const_cast<double *>(KJ_ab), vAB, 0.0, Waux, vAB);
            C_DGEMM('n', 'n', vA, vAB, vB, -1.0, const_cast<double *>(t2AB_d + (j * oB + k) * vAB), vB,
                    const_cast<double *>(KI_ab), vAB, 1.0, Waux, vAB);
            C_DGEMM('n', 'n', vA, vAB, oB, 1.0, const_cast<double *>(K_IjAk_d + (j * oB + k) * vA * oB), oB,
                    const_cast<double *>(t2AB_d + i * oB * vAB), vAB, 1.0, Waux, vAB);
            C_DGEMM('n', 'n', vA, vAB, oB, -1.0, const_cast<double *>(K_IjAk_d + (i * oB + k) * vA * oB), oB,
                    const_cast<double *>(t2AB_d + j * oB * vAB), vAB, 1.0, Waux, vAB);

            // W(A, B, c) += Waux(A, B, c) - Waux(B, A, c) and fuse energy evaluation!
            const double Dijk = FoA[i] + FoA[j] + FoB[k];
            const double *T_jk = t2AB_d + (j * oB + k) * vAB;
            const double *T_ik = t2AB_d + (i * oB + k) * vAB;
            const double *K_jk = K_IjAb_d + (j * oB + k) * vAB;
            const double *K_ik = K_IjAb_d + (i * oB + k) * vAB;
            const double *T_ij = t2AA_d + (i * oA + j) * vA2;
            const double *G_ij = G_IJAB_d + (i * oA + j) * vA2;

            double loc = 0.0;
#pragma omp parallel for schedule(dynamic) reduction(+ : loc) if (inner_omp)
            for (long int a = 0; a < vA; ++a) {
                const double Dijka = Dijk - FvA[a];
                const double f_ia = FovA[i * vA + a], f_ja = FovA[j * vA + a];
                const double t_ia = t1A_raw[i * vA + a], t_ja = t1A_raw[j * vA + a];
                for (long int b = 0; b < a; ++b) {
                    const double Dijkab = Dijka - FvA[b];
                    const long int ab = a * vA + b;
                    const double f_ib = FovA[i * vA + b], f_jb = FovA[j * vA + b];
                    const double t_ib = t1A_raw[i * vA + b], t_jb = t1A_raw[j * vA + b];
                    const double Tij_ab = T_ij[ab], Gij_ab = G_ij[ab];
                    const double *w_ab = W + ab * vB;
                    const double *wx_ab = Waux + ab * vB;
                    const double *wx_ba = Waux + (b * vA + a) * vB;
                    const double *tjk_b = T_jk + b * vB, *tik_b = T_ik + b * vB;
                    const double *kjk_b = K_jk + b * vB, *kik_b = K_ik + b * vB;
                    const double *tjk_a = T_jk + a * vB, *tik_a = T_ik + a * vB;
                    const double *kjk_a = K_jk + a * vB, *kik_a = K_ik + a * vB;
                    for (long int c = 0; c < vB; ++c) {
                        const double Wval = w_ab[c] + wx_ab[c] - wx_ba[c];
                        const double Vval =
                            tjk_b[c] * f_ia + t_ia * kjk_b[c] -
                            tik_b[c] * f_ja - t_ja * kik_b[c] -
                            tjk_a[c] * f_ib - t_ib * kjk_a[c] +
                            tik_a[c] * f_jb + t_jb * kik_a[c] +
                            Tij_ab * FovB[k * vB + c] + t1B_raw[k * vB + c] * Gij_ab;
                        loc += (Wval + Vval) * Wval / (Dijkab - FvB[c]);
                    }
                }
            }
            return loc;
        };

        if (outer_omp) {
            std::vector<std::vector<double>> W_thr(nthreads, std::vector<double>(w_sz));
            std::vector<std::vector<double>> Waux_thr(nthreads, std::vector<double>(w_sz));
            ScopedBlasSingleThread blas_guard;
#pragma omp parallel for schedule(dynamic) num_threads(nthreads) reduction(+ : sumAAB)
            for (long int idx = 0; idx < nijk; ++idx) {
                const long int i = ijk_list[idx][0], j = ijk_list[idx][1], k = ijk_list[idx][2];
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                sumAAB += eval_aab_one(i, j, k,
                                       K_BABA_all.data() + static_cast<size_t>(k) * vB * vA2,
                                       G_AAAA_all.data() + static_cast<size_t>(i) * vA3,
                                       G_AAAA_all.data() + static_cast<size_t>(j) * vA3,
                                       K_ABAB_all.data() + static_cast<size_t>(i) * vA * vB2,
                                       K_ABAB_all.data() + static_cast<size_t>(j) * vA * vB2,
                                       W_thr[tid].data(), Waux_thr[tid].data(), false);
            }
        } else {
            std::vector<double> W(w_sz), Waux(w_sz);
            std::vector<double> GI_buf, GJ_buf, Kk_buf, KI_buf, KJ_buf, Jc_tmp;
            if (!ovvv_incore) {
                GI_buf.resize(vA3);
                GJ_buf.resize(vA3);
                Kk_buf.resize(vB * vA2);
                KI_buf.resize(vA * vB2);
                KJ_buf.resize(vA * vB2);
                Jc_tmp.resize(static_cast<size_t>(std::max(vA, vB)) * std::max<long int>(ntri_abAA, ntri_abBB));
            }
            long int last_i = -1, last_j = -1;
            for (long int idx = 0; idx < nijk; ++idx) {
                const long int i = ijk_list[idx][0], j = ijk_list[idx][1], k = ijk_list[idx][2];
                const double *Kk, *GI, *GJ, *KI_ab, *KJ_ab;
                if (ovvv_incore) {
                    Kk = K_BABA_all.data() + static_cast<size_t>(k) * vB * vA2;
                    GI = G_AAAA_all.data() + static_cast<size_t>(i) * vA3;
                    GJ = G_AAAA_all.data() + static_cast<size_t>(j) * vA3;
                    KI_ab = K_ABAB_all.data() + static_cast<size_t>(i) * vA * vB2;
                    KJ_ab = K_ABAB_all.data() + static_cast<size_t>(j) * vA * vB2;
                } else {
                    if (i != last_i) {
                        build_G_same(i, vA, ntri_abAA, biaQA_d, bQabA_d, Jc_tmp.data(), GI_buf.data());
                        build_K_mixed(i, vA, vB, ntri_abBB, biaQA_d, bQabB_d, Jc_tmp.data(), KI_buf.data());
                        last_i = i;
                    }
                    if (j != last_j) {
                        build_G_same(j, vA, ntri_abAA, biaQA_d, bQabA_d, Jc_tmp.data(), GJ_buf.data());
                        build_K_mixed(j, vA, vB, ntri_abBB, biaQA_d, bQabB_d, Jc_tmp.data(), KJ_buf.data());
                        last_j = j;
                    }
                    build_K_mixed(k, vB, vA, ntri_abAA, biaQB_d, bQabA_d, Jc_tmp.data(), Kk_buf.data());
                    Kk = Kk_buf.data();
                    GI = GI_buf.data();
                    GJ = GJ_buf.data();
                    KI_ab = KI_buf.data();
                    KJ_ab = KJ_buf.data();
                }
                sumAAB += eval_aab_one(i, j, k, Kk, GI, GJ, KI_ab, KJ_ab, W.data(), Waux.data(), true);
            }
        }
    }
    outfile->Printf("\tAAB (T) energy                     : % 20.14f\n", sumAAB);
    E_t += sumAAB;
    timer_off("CCSD(T)-HM-AAB");

    // ==================== ABB ====================
    timer_on("CCSD(T)-HM-ABB");
    double sumABB = 0.0;
    {
        std::vector<std::array<long int, 3>> ijk_list;
        for (long int i = 0; i < oA; ++i)
            for (long int j = 0; j < oB; ++j)
                for (long int k = 0; k < j; ++k) ijk_list.push_back({i, j, k});
        const long int nijk = static_cast<long int>(ijk_list.size());
        outfile->Printf("\n\tNumber of ijk combinations for ABB: %li \n", nijk);

        const size_t w_sz = static_cast<size_t>(vA) * vB2;
        const bool outer_omp = ovvv_incore && (nijk >= 2 * nthreads) &&
                               (static_cast<size_t>(nthreads) * 2UL * w_sz * sizeof(double) <=
                                static_cast<size_t>(0.25 * static_cast<double>(total_mem)));

        auto eval_abb_one = [&](long int i, long int j, long int k, const double *Gk, const double *Gj,
                                const double *KI_ab, const double *Kk_ba, const double *Kj_ba, double *W, double *Waux,
                                bool inner_omp) -> double {
            // (1)-(4) directly into W(A, c, b)
            C_DGEMM('n', 'n', vA, vB2, vB, 1.0, const_cast<double *>(t2AB_d + (i * oB + j) * vAB), vB,
                    const_cast<double *>(Gk), vB2, 0.0, W, vB2);
            C_DGEMM('n', 'n', vA, vB2, vB, -1.0, const_cast<double *>(t2AB_d + (i * oB + k) * vAB), vB,
                    const_cast<double *>(Gj), vB2, 1.0, W, vB2);
            C_DGEMM('n', 'n', vA, vB2, oB, 1.0, const_cast<double *>(K_IjAk_d + (i * oB + k) * vA * oB), oB,
                    const_cast<double *>(t2BB_d + j * oB * vB2), vB2, 1.0, W, vB2);
            C_DGEMM('n', 'n', vA, vB2, oB, -1.0, const_cast<double *>(K_IjAk_d + (i * oB + j) * vA * oB), oB,
                    const_cast<double *>(t2BB_d + k * oB * vB2), vB2, 1.0, W, vB2);

            // (5) Waux(b, Ac) = G_ijak[kj](b, m) * t2AB[i](m, Ac)
            C_DGEMM('n', 'n', vB, vAB, oB, 1.0, const_cast<double *>(G_ijak_d + (k * oB + j) * vB * oB), oB,
                    const_cast<double *>(t2AB_d + i * oB * vAB), vAB, 0.0, Waux, vAB);
            // W(A, c, b) += Waux(b, A, c) - Waux(c, A, b)
#pragma omp parallel for schedule(static) if (inner_omp)
            for (long int A = 0; A < vA; ++A) {
                double *wA = W + A * vB2;
                for (long int c = 0; c < vB; ++c) {
                    const double *wx_cA = Waux + (c * vA + A) * vB;
                    double *wAc = wA + c * vB;
                    for (long int b = 0; b < vB; ++b) {
                        wAc[b] += Waux[(b * vA + A) * vB + c] - wx_cA[b];
                    }
                }
            }

            // (6) Waux(c, Ab) = t2BB[kj](c, e) * KI_ab(e, Ab)
            C_DGEMM('n', 'n', vB, vAB, vB, 1.0, const_cast<double *>(t2BB_d + (k * oB + j) * vB2), vB,
                    const_cast<double *>(KI_ab), vAB, 0.0, Waux, vAB);
            // W(A, c, b) += Waux(c, A, b) - Waux(b, A, c)
#pragma omp parallel for schedule(static) if (inner_omp)
            for (long int A = 0; A < vA; ++A) {
                double *wA = W + A * vB2;
                for (long int c = 0; c < vB; ++c) {
                    const double *wx_cA = Waux + (c * vA + A) * vB;
                    double *wAc = wA + c * vB;
                    for (long int b = 0; b < vB; ++b) {
                        wAc[b] += wx_cA[b] - Waux[(b * vA + A) * vB + c];
                    }
                }
            }

            // (7)-(8) Waux(b, cA) = t2AB[ij]^T * Kk_ba - t2AB[ik]^T * Kj_ba
            C_DGEMM('t', 'n', vB, vB * vA, vA, 1.0, const_cast<double *>(t2AB_d + (i * oB + j) * vAB), vB,
                    const_cast<double *>(Kk_ba), vB * vA, 0.0, Waux, vB * vA);
            C_DGEMM('t', 'n', vB, vB * vA, vA, -1.0, const_cast<double *>(t2AB_d + (i * oB + k) * vAB), vB,
                    const_cast<double *>(Kj_ba), vB * vA, 1.0, Waux, vB * vA);
            // W(A, c, b) += Waux(b, c, A) - Waux(c, b, A)
#pragma omp parallel for schedule(static) if (inner_omp)
            for (long int A = 0; A < vA; ++A) {
                double *wA = W + A * vB2;
                for (long int c = 0; c < vB; ++c) {
                    double *wAc = wA + c * vB;
                    for (long int b = 0; b < vB; ++b) {
                        wAc[b] += Waux[(b * vB + c) * vA + A] - Waux[(c * vB + b) * vA + A];
                    }
                }
            }

            // (9)-(10) Waux(c, bA) = K_IjKa[ij]^T * t2BA[k] - K_IjKa[ik]^T * t2BA[j]
            C_DGEMM('t', 'n', vB, vB * vA, oA, 1.0, const_cast<double *>(K_IjKa_d + (i * oB + j) * oA * vB), vB,
                    const_cast<double *>(t2BA_d + k * oA * vB * vA), vB * vA, 0.0, Waux, vB * vA);
            C_DGEMM('t', 'n', vB, vB * vA, oA, -1.0, const_cast<double *>(K_IjKa_d + (i * oB + k) * oA * vB), vB,
                    const_cast<double *>(t2BA_d + j * oA * vB * vA), vB * vA, 1.0, Waux, vB * vA);

            // Fuse (9)-(10) scatter + energy evaluation!
            // W(A, c, b) += Waux(c, b, A) - Waux(b, c, A)
            const double Dijk = FoA[i] + FoB[j] + FoB[k];
            const double *T_ij = t2AB_d + (i * oB + j) * vAB;
            const double *T_ik = t2AB_d + (i * oB + k) * vAB;
            const double *K_ij = K_IjAb_d + (i * oB + j) * vAB;
            const double *K_ik = K_IjAb_d + (i * oB + k) * vAB;
            const double *T_kj = t2BB_d + (k * oB + j) * vB2;
            const double *G_kj = G_ijab_d + (k * oB + j) * vB2;

            double loc = 0.0;
#pragma omp parallel for schedule(dynamic) reduction(+ : loc) if (inner_omp)
            for (long int a = 0; a < vA; ++a) {
                const double Dijka = Dijk - FvA[a];
                const double f_ia = FovA[i * vA + a], t_ia = t1A_raw[i * vA + a];
                const double *w_a = W + a * vB2;
                const double *tij_a = T_ij + a * vB, *tik_a = T_ik + a * vB;
                const double *kij_a = K_ij + a * vB, *kik_a = K_ik + a * vB;
                for (long int b = 0; b < vB; ++b) {
                    const double Dijkab = Dijka - FvB[b];
                    const double f_kb = FovB[k * vB + b], f_jb = FovB[j * vB + b];
                    const double t_kb = t1B_raw[k * vB + b], t_jb = t1B_raw[j * vB + b];
                    const double tij_ab = tij_a[b], tik_ab = tik_a[b];
                    const double kij_ab = kij_a[b], kik_ab = kik_a[b];
                    for (long int c = 0; c < b; ++c) {
                        const long int cb = c * vB + b;
                        const double Wval =
                            w_a[cb] + Waux[(c * vB + b) * vA + a] - Waux[(b * vB + c) * vA + a];
                        const double Vval =
                            tij_ab * FovB[k * vB + c] + t1B_raw[k * vB + c] * kij_ab -
                            tik_ab * FovB[j * vB + c] - t1B_raw[j * vB + c] * kik_ab -
                            tij_a[c] * f_kb - t_kb * kij_a[c] +
                            tik_a[c] * f_jb + t_jb * kik_a[c] +
                            T_kj[cb] * f_ia + t_ia * G_kj[cb];
                        loc += (Wval + Vval) * Wval / (Dijkab - FvB[c]);
                    }
                }
            }
            return loc;
        };

        if (outer_omp) {
            std::vector<std::vector<double>> W_thr(nthreads, std::vector<double>(w_sz));
            std::vector<std::vector<double>> Waux_thr(nthreads, std::vector<double>(w_sz));
            ScopedBlasSingleThread blas_guard;
#pragma omp parallel for schedule(dynamic) num_threads(nthreads) reduction(+ : sumABB)
            for (long int idx = 0; idx < nijk; ++idx) {
                const long int i = ijk_list[idx][0], j = ijk_list[idx][1], k = ijk_list[idx][2];
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                sumABB += eval_abb_one(i, j, k,
                                       G_BBBB_all.data() + static_cast<size_t>(k) * vB3,
                                       G_BBBB_all.data() + static_cast<size_t>(j) * vB3,
                                       K_ABAB_all.data() + static_cast<size_t>(i) * vA * vB2,
                                       K_BABA_all.data() + static_cast<size_t>(k) * vB * vA2,
                                       K_BABA_all.data() + static_cast<size_t>(j) * vB * vA2,
                                       W_thr[tid].data(), Waux_thr[tid].data(), false);
            }
        } else {
            std::vector<double> W(w_sz), Waux(w_sz);
            std::vector<double> Gk_buf, Gj_buf, KI_buf, Kk_buf, Kj_buf, Jc_tmp;
            if (!ovvv_incore) {
                Gk_buf.resize(vB3);
                Gj_buf.resize(vB3);
                KI_buf.resize(vA * vB2);
                Kk_buf.resize(vB * vA2);
                Kj_buf.resize(vB * vA2);
                Jc_tmp.resize(static_cast<size_t>(std::max(vA, vB)) * std::max<long int>(ntri_abAA, ntri_abBB));
            }
            long int last_i = -1, last_j = -1;
            for (long int idx = 0; idx < nijk; ++idx) {
                const long int i = ijk_list[idx][0], j = ijk_list[idx][1], k = ijk_list[idx][2];
                const double *Gk, *Gj, *KI_ab, *Kk_ba, *Kj_ba;
                if (ovvv_incore) {
                    Gk = G_BBBB_all.data() + static_cast<size_t>(k) * vB3;
                    Gj = G_BBBB_all.data() + static_cast<size_t>(j) * vB3;
                    KI_ab = K_ABAB_all.data() + static_cast<size_t>(i) * vA * vB2;
                    Kk_ba = K_BABA_all.data() + static_cast<size_t>(k) * vB * vA2;
                    Kj_ba = K_BABA_all.data() + static_cast<size_t>(j) * vB * vA2;
                } else {
                    if (i != last_i) {
                        build_K_mixed(i, vA, vB, ntri_abBB, biaQA_d, bQabB_d, Jc_tmp.data(), KI_buf.data());
                        last_i = i;
                    }
                    if (j != last_j) {
                        build_G_same(j, vB, ntri_abBB, biaQB_d, bQabB_d, Jc_tmp.data(), Gj_buf.data());
                        build_K_mixed(j, vB, vA, ntri_abAA, biaQB_d, bQabA_d, Jc_tmp.data(), Kj_buf.data());
                        last_j = j;
                    }
                    build_G_same(k, vB, ntri_abBB, biaQB_d, bQabB_d, Jc_tmp.data(), Gk_buf.data());
                    build_K_mixed(k, vB, vA, ntri_abAA, biaQB_d, bQabA_d, Jc_tmp.data(), Kk_buf.data());
                    Gk = Gk_buf.data();
                    Gj = Gj_buf.data();
                    KI_ab = KI_buf.data();
                    Kk_ba = Kk_buf.data();
                    Kj_ba = Kj_buf.data();
                }
                sumABB += eval_abb_one(i, j, k, Gk, Gj, KI_ab, Kk_ba, Kj_ba, W.data(), Waux.data(), true);
            }
        }
    }
    outfile->Printf("\tABB (T) energy                     : % 20.14f\n\n", sumABB);
    E_t += sumABB;
    Eccsd_t = Eccsd + E_t;
    timer_off("CCSD(T)-HM-ABB");
}  // uccsd_triples_hm()

}  // namespace dfoccwave
}  // namespace psi
