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

void DFOCC::ccsd_canonic_triples_tiled() {
    const long int o = naoccA;
    const long int v = navirA;
    const long int oo = o * o;
    const long int ov = o * v;
    const long int vv = v * v;
    const long int vvv = vv * v;
    const long int vtri = ntri_abAA;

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

    // 2. Read T2 (IA|JB) and pack into T2_ijab[i,j,a,b] and block-panel T_occ_blk[i, X, Y, m]
    t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    const double *t2_raw = t2->data();

    std::vector<double> T2_ijab(static_cast<size_t>(oo) * vv);
    std::vector<double> T_occ_blk(static_cast<size_t>(oo) * vv);
#pragma omp parallel for schedule(static)
    for (long int i = 0; i < o; ++i) {
        for (long int j = 0; j < o; ++j) {
            double *dst = T2_ijab.data() + (i * o + j) * vv;
            for (long int a = 0; a < v; ++a) {
                const double *src = t2_raw + (i * v + a) * ov + j * v;
                std::memcpy(dst + a * v, src, v * sizeof(double));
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
                    const long int ix = i * v + (x0 + xl);
                    for (long int yl = 0; yl < bY; ++yl) {
                        const long int y = y0 + yl;
                        double *row = dst + (xl * bY + yl) * o;
                        for (long int m = 0; m < o; ++m) {
                            row[m] = t2_raw[ix * ov + m * v + y];
                        }
                    }
                }
            }
        }
    }
    t2.reset();

    // 3. Read B(Q|IA), B(Q|IJ), B(Q|A>=B) and build I_jk[j,k,m,z] = (jm|kz) and (ia|jb)
    SharedTensor2d M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
    M->read(psio_, PSIF_DFOCC_INTS);
    SharedTensor2d K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IJ)", nQ, naoccA, naoccA);
    K->read(psio_, PSIF_DFOCC_INTS);

    std::vector<double> I_jk(static_cast<size_t>(oo) * ov);
    {
        std::vector<double> tmp_ooov(static_cast<size_t>(oo) * ov, 0.0);
        C_DGEMM('t', 'n', oo, ov, nQ, 1.0, K->data(), oo, M->data(), ov, 0.0, tmp_ooov.data(), ov);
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
    K.reset();

    // Pre-sort (ia|jb) into J_ijab[(i*o + j)*vv + a*v + b] so all lookups in the inner c-loop are unit-stride contiguous
    std::vector<double> J_ijab(static_cast<size_t>(oo) * vv);
    {
        std::vector<double> iajb_buf(static_cast<size_t>(ov) * ov, 0.0);
        C_DSYRK('U', 'T', ov, nQ, 1.0, M->data(), ov, 0.0, iajb_buf.data(), ov);
#pragma omp parallel for schedule(static)
        for (long int p = 0; p < ov; ++p) {
            for (long int q = p + 1; q < ov; ++q) {
                iajb_buf[q * ov + p] = iajb_buf[p * ov + q];
            }
        }
#pragma omp parallel for schedule(static)
        for (long int i = 0; i < o; ++i) {
            for (long int j = 0; j < o; ++j) {
                double *dst = J_ijab.data() + (i * o + j) * vv;
                for (long int a = 0; a < v; ++a) {
                    std::memcpy(dst + a * v, iajb_buf.data() + (i * v + a) * ov + j * v, v * sizeof(double));
                }
            }
        }
    }

    // B_ov_i[i](v, nQ)
    std::vector<double> B_ov_i(static_cast<size_t>(o) * v * nQ);
    {
        const double *md = M->data();
#pragma omp parallel for schedule(static)
        for (long int i = 0; i < o; ++i) {
            double *dst_i = B_ov_i.data() + static_cast<size_t>(i) * v * nQ;
            for (long int a = 0; a < v; ++a) {
                double *dst_ia = dst_i + a * nQ;
                for (long int q = 0; q < nQ; ++q) {
                    dst_ia[q] = md[(static_cast<size_t>(q) * o + i) * v + a];
                }
            }
        }
    }
    M.reset();

    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
    K->read(psio_, PSIF_DFOCC_INTS);
    const double *bvv_sym = K->data();

    // Extract contiguous Fock diagonals, t1(i,a), and non-canonical F_ov(i,a)
    std::vector<double> Fo(o), Fv(v), t1_ov(ov), F_ov(ov);
    for (long int i = 0; i < o; ++i) Fo[i] = FockA->get(i + nfrzc, i + nfrzc);
    for (long int a = 0; a < v; ++a) Fv[a] = FockA->get(a + noccA, a + noccA);
    double max_fov = 0.0;
    for (long int i = 0; i < o; ++i) {
        for (long int a = 0; a < v; ++a) {
            t1_ov[i * v + a] = t1A->get(i, a);
            const double fv = FockA->get(i + nfrzc, a + noccA);
            F_ov[i * v + a] = fv;
            if (std::fabs(fv) > max_fov) max_fov = std::fabs(fv);
        }
    }
    const bool has_fov = (max_fov > 1e-14);

    // Helper: build J_i in block-panel layout directly into dst (size v^3)
    std::vector<double> Jt_buf(static_cast<size_t>(v) * vtri);
    auto build_J_slice = [&](long int i, double *dst) {
        C_DGEMM('n', 'n', v, vtri, nQ, 1.0, B_ov_i.data() + static_cast<size_t>(i) * v * nQ, nQ,
                const_cast<double *>(bvv_sym), vtri, 0.0, Jt_buf.data(), vtri);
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
                        std::memcpy(row_out, jt_row + y * (y + 1) / 2, (y + 1) * sizeof(double));
                        for (long int d = y + 1; d < v; ++d) {
                            row_out[d] = jt_row[d * (d + 1) / 2 + y];
                        }
                    }
                }
            }
        }
    };

    // Decide shared J cache size (in-core all o slices vs super-blocked occupied batches)
    const size_t total_mem = Process::environment.get_memory();
    const size_t slice_bytes = static_cast<size_t>(vvv) * sizeof(double);
    const size_t fixed_bytes =
        (3UL * static_cast<size_t>(oo) * vv + static_cast<size_t>(oo) * ov + static_cast<size_t>(nQ) * (vtri + ov) +
         static_cast<size_t>(v) * vtri) *
        sizeof(double);
    const size_t avail_bytes = (total_mem > fixed_bytes) ? (total_mem - fixed_bytes) : (4UL * slice_bytes);
    long int max_cached = static_cast<long int>((0.70 * static_cast<double>(avail_bytes)) / std::max<size_t>(1UL, slice_bytes));
    max_cached = std::max<long int>(std::min<long int>(o, 3L), std::min<long int>(o, max_cached));
    const bool all_J_incore = (max_cached >= o);
    const long int Bo = all_J_incore ? o : std::max<long int>(1L, max_cached / 3L);

    const long int Nijk = o * (o + 1) * (o + 2) / 6;
    outfile->Printf("\tNumber of ijk combinations: %li (tiled disk-free, Bv=%li, Bo=%li/%li)\n", Nijk, Bv, Bo, o);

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

    const size_t blk3 = static_cast<size_t>(Bv) * Bv * Bv;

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

        // P1(x, y, z)
        C_DGEMM('n', 't', bX * bY, bZ, v, 1.0, const_cast<double *>(Ji + panel_off[X * nblk + Y] * v), v,
                const_cast<double *>(T_kj + z0 * v), v, 0.0, Wout, bZ);
        C_DGEMM('n', 'n', bX * bY, bZ, o, -1.0, const_cast<double *>(Ti_occ + panel_off[X * nblk + Y] * o), o,
                const_cast<double *>(I_jk_p + z0), v, 1.0, Wout, bZ);

        // P2(x, z, y)
        C_DGEMM('n', 't', bX * bZ, bY, v, 1.0, const_cast<double *>(Ji + panel_off[X * nblk + Z] * v), v,
                const_cast<double *>(T_jk + y0 * v), v, 0.0, Ptmp, bY);
        C_DGEMM('n', 'n', bX * bZ, bY, o, -1.0, const_cast<double *>(Ti_occ + panel_off[X * nblk + Z] * o), o,
                const_cast<double *>(I_kj + y0), v, 1.0, Ptmp, bY);
        for (long int xl = 0; xl < bX; ++xl) {
            double *w_x = Wout + xl * bY * bZ;
            const double *p_x = Ptmp + xl * bZ * bY;
            for (long int yl = 0; yl < bY; ++yl) {
                double *w_xy = w_x + yl * bZ;
                for (long int zl = 0; zl < bZ; ++zl) w_xy[zl] += p_x[zl * bY + yl];
            }
        }

        // P3(y, x, z)
        C_DGEMM('n', 't', bY * bX, bZ, v, 1.0, const_cast<double *>(Jj + panel_off[Y * nblk + X] * v), v,
                const_cast<double *>(T_ki + z0 * v), v, 0.0, Ptmp, bZ);
        C_DGEMM('n', 'n', bY * bX, bZ, o, -1.0, const_cast<double *>(Tj_occ + panel_off[Y * nblk + X] * o), o,
                const_cast<double *>(I_ik + z0), v, 1.0, Ptmp, bZ);
        for (long int xl = 0; xl < bX; ++xl) {
            double *w_x = Wout + xl * bY * bZ;
            for (long int yl = 0; yl < bY; ++yl) {
                double *w_xy = w_x + yl * bZ;
                const double *p_yx = Ptmp + (yl * bX + xl) * bZ;
                for (long int zl = 0; zl < bZ; ++zl) w_xy[zl] += p_yx[zl];
            }
        }

        // P4(y, z, x)
        C_DGEMM('n', 't', bY * bZ, bX, v, 1.0, const_cast<double *>(Jj + panel_off[Y * nblk + Z] * v), v,
                const_cast<double *>(T_ik + x0 * v), v, 0.0, Ptmp, bX);
        C_DGEMM('n', 'n', bY * bZ, bX, o, -1.0, const_cast<double *>(Tj_occ + panel_off[Y * nblk + Z] * o), o,
                const_cast<double *>(I_ki + x0), v, 1.0, Ptmp, bX);
        for (long int yl = 0; yl < bY; ++yl) {
            const double *p_y = Ptmp + yl * bZ * bX;
            for (long int zl = 0; zl < bZ; ++zl) {
                const double *p_yz = p_y + zl * bX;
                for (long int xl = 0; xl < bX; ++xl) Wout[(xl * bY + yl) * bZ + zl] += p_yz[xl];
            }
        }

        // P5(z, x, y)
        C_DGEMM('n', 't', bZ * bX, bY, v, 1.0, const_cast<double *>(Jk + panel_off[Z * nblk + X] * v), v,
                const_cast<double *>(T_ji + y0 * v), v, 0.0, Ptmp, bY);
        C_DGEMM('n', 'n', bZ * bX, bY, o, -1.0, const_cast<double *>(Tk_occ + panel_off[Z * nblk + X] * o), o,
                const_cast<double *>(I_ij + y0), v, 1.0, Ptmp, bY);
        for (long int zl = 0; zl < bZ; ++zl) {
            const double *p_z = Ptmp + zl * bX * bY;
            for (long int xl = 0; xl < bX; ++xl) {
                double *w_x = Wout + xl * bY * bZ + zl;
                const double *p_zx = p_z + xl * bY;
                for (long int yl = 0; yl < bY; ++yl) w_x[yl * bZ] += p_zx[yl];
            }
        }

        // P6(z, y, x)
        C_DGEMM('n', 't', bZ * bY, bX, v, 1.0, const_cast<double *>(Jk + panel_off[Z * nblk + Y] * v), v,
                const_cast<double *>(T_ij + x0 * v), v, 0.0, Ptmp, bX);
        C_DGEMM('n', 'n', bZ * bY, bX, o, -1.0, const_cast<double *>(Tk_occ + panel_off[Z * nblk + Y] * o), o,
                const_cast<double *>(I_ji + x0), v, 1.0, Ptmp, bX);
        for (long int zl = 0; zl < bZ; ++zl) {
            const double *p_z = Ptmp + zl * bY * bX;
            for (long int yl = 0; yl < bY; ++yl) {
                const double *p_zy = p_z + yl * bX;
                for (long int xl = 0; xl < bX; ++xl) Wout[(xl * bY + yl) * bZ + zl] += p_zy[xl];
            }
        }
    };

    // Fused 6-block W_{ijk} builder for A > B > C, i > j > k (reads each J panel ONCE with N = 2*bW)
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

        do_pair(Ji, Ti_occ, A, B, C, T_kj, T_jk, I_jk_p, I_kj, W0, W3, 0);
        do_pair(Ji, Ti_occ, A, C, B, T_kj, T_jk, I_jk_p, I_kj, W3, W0, 0);
        do_pair(Ji, Ti_occ, B, C, A, T_kj, T_jk, I_jk_p, I_kj, W1, W4, 0);
        do_pair(Ji, Ti_occ, B, A, C, T_kj, T_jk, I_jk_p, I_kj, W4, W1, 0);
        do_pair(Ji, Ti_occ, C, A, B, T_kj, T_jk, I_jk_p, I_kj, W2, W5, 0);
        do_pair(Ji, Ti_occ, C, B, A, T_kj, T_jk, I_jk_p, I_kj, W5, W2, 0);
        do_pair(Jj, Tj_occ, A, B, C, T_ki, T_ik, I_ik, I_ki, W4, W2, 1);
        do_pair(Jj, Tj_occ, A, C, B, T_ki, T_ik, I_ik, I_ki, W2, W4, 1);
        do_pair(Jj, Tj_occ, B, A, C, T_ki, T_ik, I_ik, I_ki, W0, W5, 1);
        do_pair(Jj, Tj_occ, B, C, A, T_ki, T_ik, I_ik, I_ki, W5, W0, 1);
        do_pair(Jj, Tj_occ, C, A, B, T_ki, T_ik, I_ik, I_ki, W3, W1, 1);
        do_pair(Jj, Tj_occ, C, B, A, T_ki, T_ik, I_ik, I_ki, W1, W3, 1);
        do_pair(Jk, Tk_occ, A, B, C, T_ji, T_ij, I_ij, I_ji, W1, W5, 2);
        do_pair(Jk, Tk_occ, A, C, B, T_ji, T_ij, I_ij, I_ji, W5, W1, 2);
        do_pair(Jk, Tk_occ, B, A, C, T_ji, T_ij, I_ij, I_ji, W3, W2, 2);
        do_pair(Jk, Tk_occ, B, C, A, T_ji, T_ij, I_ij, I_ji, W2, W3, 2);
        do_pair(Jk, Tk_occ, C, A, B, T_ji, T_ij, I_ij, I_ji, W0, W4, 2);
        do_pair(Jk, Tk_occ, C, B, A, T_ji, T_ij, I_ij, I_ji, W4, W0, 2);
    };

    // Scatter a pair of P blocks (p0 -> Wa, p1 -> Wb) from (U, V, W) layout into canonical contiguous (al, bl, cl) layout.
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

    auto process_batch = [&](const std::vector<std::array<long int, 3>> &ijk_list,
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
        const long int ntasks = static_cast<long int>(batches.size()) * nvorb;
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
                const double *Fv_c = Fv.data() + c0;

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
                        const double dijk = Fo[i] + Fo[j] + Fo[k];
                        const double *t1j = t1_ov.data() + j * v;
                        const double *t1k = t1_ov.data() + k * v;
                        const double *J_ij = J_ijab.data() + (i * o + j) * vv;
                        const double *J_ji = J_ijab.data() + (j * o + i) * vv;
                        const double *J_ik = J_ijab.data() + (i * o + k) * vv;
                        const double *J_ki = J_ijab.data() + (k * o + i) * vv;
                        const double *J_jk = J_ijab.data() + (j * o + k) * vv;
                        const double *J_kj = J_ijab.data() + (k * o + j) * vv;
                        const double *t1j_c = t1j + c0, *t1k_c = t1k + c0;
                        const double *W0r = W_kb[r][0], *W1r = W_kb[r][1], *W2r = W_kb[r][2];
                        const double *W3r = W_kb[r][3], *W4r = W_kb[r][4], *W5r = W_kb[r][5];
                        double loc_e = 0.0;
                        if (!has_fov) {
                            for (long int al = 0; al < bA; ++al) {
                                const long int a = a0 + al;
                                const double dijka = dijk - Fv[a];
                                const double tai = t1i[a], taj = t1j[a], tak = t1k[a];
                                const double *jjk_a = J_jk + a * v + c0, *jkj_a = J_kj + a * v + c0;
                                const double *jik_a = J_ik + a * v + c0, *jki_a = J_ki + a * v + c0;
                                const double *jij_a = J_ij + a * v + c0, *jji_a = J_ji + a * v + c0;
                                const long int b_end = (vcase == 1) ? (al + 1) : bB;
                                for (long int bl = 0; bl < b_end; ++bl) {
                                    const long int b = b0 + bl;
                                    const double dijkab = dijka - Fv[b];
                                    const double w_ab = (vcase == 1 && al == bl) ? 0.5 : 1.0;
                                    const double tbi = t1i[b], tbj = t1j[b], tbk = t1k[b];
                                    const double Jij_ab = J_ij[a * v + b], Jij_ba = J_ij[b * v + a];
                                    const double Jik_ab = J_ik[a * v + b], Jik_ba = J_ik[b * v + a];
                                    const double Jjk_ab = J_jk[a * v + b], Jjk_ba = J_jk[b * v + a];
                                    const double *jjk_b = J_jk + b * v + c0, *jkj_b = J_kj + b * v + c0;
                                    const double *jik_b = J_ik + b * v + c0, *jki_b = J_ki + b * v + c0;
                                    const double *jij_b = J_ij + b * v + c0, *jji_b = J_ji + b * v + c0;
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
                                        row_e += w_bc * (num / (dijkab - Fv_c[cl]));
                                    }
                                    loc_e += w_ab * row_e;
                                }
                            }
                        } else {
                            const double *T_ij = T2_ijab.data() + (i * o + j) * vv;
                            const double *T_ik = T2_ijab.data() + (i * o + k) * vv;
                            const double *T_jk = T2_ijab.data() + (j * o + k) * vv;
                            auto disc_r = [&](long int x, long int y, long int z) -> double {
                                return t1i[x] * J_jk[y * v + z] + t1j[y] * J_ik[x * v + z] + t1k[z] * J_ij[x * v + y] +
                                       F_ov[i * v + x] * T_jk[y * v + z] + F_ov[j * v + y] * T_ik[x * v + z] +
                                       F_ov[k * v + z] * T_ij[x * v + y];
                            };
                            for (long int al = 0; al < bA; ++al) {
                                const long int a = a0 + al;
                                const double dijka = dijk - Fv[a];
                                const long int b_end = (vcase == 1) ? (al + 1) : bB;
                                for (long int bl = 0; bl < b_end; ++bl) {
                                    const long int b = b0 + bl;
                                    const double dijkab = dijka - Fv[b];
                                    const double w_ab = (vcase == 1 && al == bl) ? 0.5 : 1.0;
                                    const long int ab_off = (al * bB + bl) * bC;
                                    const long int c_end = (vcase == 2) ? (bl + 1) : bC;
                                    for (long int cl = 0; cl < c_end; ++cl) {
                                        const long int c = c0 + cl;
                                        const double w_bc = (vcase == 2 && cl == bl) ? 0.5 : 1.0;
                                        const double w1 = W0r[ab_off + cl], w2 = W1r[ab_off + cl], w3 = W2r[ab_off + cl];
                                        const double w4 = W3r[ab_off + cl], w5 = W4r[ab_off + cl], w6 = W5r[ab_off + cl];
                                        const double v1 = w1 + disc_r(a, b, c);
                                        const double v2 = w2 + disc_r(b, c, a);
                                        const double v3 = w3 + disc_r(c, a, b);
                                        const double v4 = w4 + disc_r(a, c, b);
                                        const double v5 = w5 + disc_r(b, a, c);
                                        const double v6 = w6 + disc_r(c, b, a);
                                        const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                                        const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                                        const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                                        const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                                        loc_e += w_ab * w_bc * (num / (dijkab - Fv[c]));
                                    }
                                }
                            }
                        }
                        batch_et += loc_e * 2.0;
                    }
                    continue;
                }

                for (int r_j = 0; r_j < kb.nj; ++r_j) {
                    const long int j = kb.js[r_j];
                    const double *Jj = J_ptrs[j];
                    const double *T_ij = T2_ijab.data() + (i * o + j) * vv;
                    const double *J_ij = J_ijab.data() + (i * o + j) * vv;
                    const double *t1j = t1_ov.data() + j * v;
                for (int r_k = 0; r_k < kb.nk; ++r_k) {
                    const long int k = kb.ks[r_k];
                    const double *Jk = J_ptrs[k];
                    const double dijk = Fo[i] + Fo[j] + Fo[k];
                    const double ijk_fac = (i == j || j == k) ? 1.0 : 2.0;
                    const double *T_ik = T2_ijab.data() + (i * o + k) * vv;
                    const double *T_jk = T2_ijab.data() + (j * o + k) * vv;
                    const double *J_ik = J_ijab.data() + (i * o + k) * vv;
                    const double *J_jk = J_ijab.data() + (j * o + k) * vv;
                    const double *t1k = t1_ov.data() + k * v;

                    auto disc = [&](long int x, long int y, long int z) -> double {
                        double val = t1i[x] * J_jk[y * v + z] + t1j[y] * J_ik[x * v + z] + t1k[z] * J_ij[x * v + y];
                        if (has_fov) {
                            val += F_ov[i * v + x] * T_jk[y * v + z] + F_ov[j * v + y] * T_ik[x * v + z] +
                                   F_ov[k * v + z] * T_ij[x * v + y];
                        }
                        return val;
                    };
                    double loc_e = 0.0;

            if (A > B && B > C) {
                if (i == j) {
                    compute_W_block(i, j, k, Ji, Jj, Jk, A, B, C, W0, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, A, C, B, W3, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, B, C, A, W1, Ptmp);
                    for (long int al = 0; al < bA; ++al) {
                        const long int a = a0 + al;
                        const double dijka = dijk - Fv[a];
                        for (long int bl = 0; bl < bB; ++bl) {
                            const long int b = b0 + bl;
                            const double dijkab = dijka - Fv[b];
                            const double *w0_ab = W0 + (al * bB + bl) * bC;
                            for (long int cl = 0; cl < bC; ++cl) {
                                const long int c = c0 + cl;
                                const double w1 = w0_ab[cl];
                                const double w4 = W3[(al * bC + cl) * bB + bl];
                                const double w2 = W1[(bl * bC + cl) * bA + al];
                                const double v1 = w1 + disc(a, b, c);
                                const double v4 = w4 + disc(a, c, b);
                                const double v2 = w2 + disc(b, c, a);
                                const double num =
                                    6.0 * (w1 * v1 + w2 * v2 + w4 * v4) - 2.0 * (w1 + w2 + w4) * (v1 + v2 + v4);
                                loc_e += num / (dijkab - Fv[c]);
                            }
                        }
                    }
                } else if (j == k) {
                    compute_W_block(i, j, k, Ji, Jj, Jk, A, B, C, W0, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, B, A, C, W4, Ptmp);
                    compute_W_block(i, j, k, Ji, Jj, Jk, C, A, B, W2, Ptmp);
                    for (long int al = 0; al < bA; ++al) {
                        const long int a = a0 + al;
                        const double dijka = dijk - Fv[a];
                        for (long int bl = 0; bl < bB; ++bl) {
                            const long int b = b0 + bl;
                            const double dijkab = dijka - Fv[b];
                            const double *w0_ab = W0 + (al * bB + bl) * bC;
                            const double *w4_ba = W4 + (bl * bA + al) * bC;
                            for (long int cl = 0; cl < bC; ++cl) {
                                const long int c = c0 + cl;
                                const double w1 = w0_ab[cl];
                                const double w5 = w4_ba[cl];
                                const double w3 = W2[(cl * bA + al) * bB + bl];
                                const double v1 = w1 + disc(a, b, c);
                                const double v5 = w5 + disc(b, a, c);
                                const double v3 = w3 + disc(c, a, b);
                                const double num =
                                    6.0 * (w1 * v1 + w5 * v5 + w3 * v3) - 2.0 * (w1 + w5 + w3) * (v1 + v5 + v3);
                                loc_e += num / (dijkab - Fv[c]);
                            }
                        }
                    }
                } else {
                    compute_W6_fused(i, j, k, Ji, Jj, Jk, A, B, C, W0, W1, W2, W3, W4, W5, Tpack_buf.data(),
                                     Ipack_buf.data(), Ppair_buf.data());
                    for (long int al = 0; al < bA; ++al) {
                        const long int a = a0 + al;
                        const double dijka = dijk - Fv[a];
                        for (long int bl = 0; bl < bB; ++bl) {
                            const long int b = b0 + bl;
                            const double dijkab = dijka - Fv[b];
                            const double *w0_ab = W0 + (al * bB + bl) * bC;
                            const double *w4_ba = W4 + (bl * bA + al) * bC;
                            for (long int cl = 0; cl < bC; ++cl) {
                                const long int c = c0 + cl;
                                const double w1 = w0_ab[cl];
                                const double w2 = W1[(bl * bC + cl) * bA + al];
                                const double w3 = W2[(cl * bA + al) * bB + bl];
                                const double w4 = W3[(al * bC + cl) * bB + bl];
                                const double w5 = w4_ba[cl];
                                const double w6 = W5[(cl * bB + bl) * bA + al];
                                const double v1 = w1 + disc(a, b, c);
                                const double v2 = w2 + disc(b, c, a);
                                const double v3 = w3 + disc(c, a, b);
                                const double v4 = w4 + disc(a, c, b);
                                const double v5 = w5 + disc(b, a, c);
                                const double v6 = w6 + disc(c, b, a);
                                const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                                const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                                const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                                const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                                loc_e += num / (dijkab - Fv[c]);
                            }
                        }
                    }
                }
            } else if (A == B && B > C) {
                compute_W_block(i, j, k, Ji, Jj, Jk, A, A, C, W0, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, A, C, A, W1, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, C, A, A, W2, Ptmp);
                for (long int al = 0; al < bA; ++al) {
                    const long int a = a0 + al;
                    const double dijka = dijk - Fv[a];
                    for (long int bl = 0; bl <= al; ++bl) {
                        const long int b = b0 + bl;
                        const double dijkab = dijka - Fv[b];
                        const double w_ab = (al == bl) ? 0.5 : 1.0;
                        for (long int cl = 0; cl < bC; ++cl) {
                            const long int c = c0 + cl;
                            const double w1 = W0[(al * bA + bl) * bC + cl];
                            const double w2 = W1[(bl * bC + cl) * bA + al];
                            const double w3 = W2[(cl * bA + al) * bA + bl];
                            const double w4 = W1[(al * bC + cl) * bA + bl];
                            const double w5 = W0[(bl * bA + al) * bC + cl];
                            const double w6 = W2[(cl * bA + bl) * bA + al];
                            const double v1 = w1 + disc(a, b, c);
                            const double v2 = w2 + disc(b, c, a);
                            const double v3 = w3 + disc(c, a, b);
                            const double v4 = w4 + disc(a, c, b);
                            const double v5 = w5 + disc(b, a, c);
                            const double v6 = w6 + disc(c, b, a);
                            const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                            const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                            const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                            const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                            loc_e += w_ab * num / (dijkab - Fv[c]);
                        }
                    }
                }
            } else if (A > B && B == C) {
                compute_W_block(i, j, k, Ji, Jj, Jk, A, B, B, W0, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, B, A, B, W1, Ptmp);
                compute_W_block(i, j, k, Ji, Jj, Jk, B, B, A, W2, Ptmp);
                for (long int al = 0; al < bA; ++al) {
                    const long int a = a0 + al;
                    const double dijka = dijk - Fv[a];
                    for (long int bl = 0; bl < bB; ++bl) {
                        const long int b = b0 + bl;
                        const double dijkab = dijka - Fv[b];
                        for (long int cl = 0; cl <= bl; ++cl) {
                            const long int c = c0 + cl;
                            const double w_bc = (bl == cl) ? 0.5 : 1.0;
                            const double w1 = W0[(al * bB + bl) * bB + cl];
                            const double w2 = W2[(bl * bB + cl) * bA + al];
                            const double w3 = W1[(cl * bA + al) * bB + bl];
                            const double w4 = W0[(al * bB + cl) * bB + bl];
                            const double w5 = W1[(bl * bA + al) * bB + cl];
                            const double w6 = W2[(cl * bB + bl) * bA + al];
                            const double v1 = w1 + disc(a, b, c);
                            const double v2 = w2 + disc(b, c, a);
                            const double v3 = w3 + disc(c, a, b);
                            const double v4 = w4 + disc(a, c, b);
                            const double v5 = w5 + disc(b, a, c);
                            const double v6 = w6 + disc(c, b, a);
                            const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                            const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                            const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                            const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                            loc_e += w_bc * num / (dijkab - Fv[c]);
                        }
                    }
                }
            } else {
                compute_W_block(i, j, k, Ji, Jj, Jk, A, A, A, W0, Ptmp);
                for (long int al = 0; al < bA; ++al) {
                    const long int a = a0 + al;
                    const double dijka = dijk - Fv[a];
                    for (long int bl = 0; bl <= al; ++bl) {
                        const long int b = b0 + bl;
                        const double dijkab = dijka - Fv[b];
                        for (long int cl = 0; cl <= bl; ++cl) {
                            if (al == bl && bl == cl) continue;
                            const long int c = c0 + cl;
                            const double w_abc = (al == bl || bl == cl) ? 0.5 : 1.0;
                            const double w1 = W0[(al * bA + bl) * bA + cl];
                            const double w2 = W0[(bl * bA + cl) * bA + al];
                            const double w3 = W0[(cl * bA + al) * bA + bl];
                            const double w4 = W0[(al * bA + cl) * bA + bl];
                            const double w5 = W0[(bl * bA + al) * bA + cl];
                            const double w6 = W0[(cl * bA + bl) * bA + al];
                            const double v1 = w1 + disc(a, b, c);
                            const double v2 = w2 + disc(b, c, a);
                            const double v3 = w3 + disc(c, a, b);
                            const double v4 = w4 + disc(a, c, b);
                            const double v5 = w5 + disc(b, a, c);
                            const double v6 = w6 + disc(c, b, a);
                            const double we = w1 + w2 + w3, wo = w4 + w5 + w6;
                            const double ve = v1 + v2 + v3, vo = v4 + v5 + v6;
                            const double Xv = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 + w6 * v6;
                            const double num = 3.0 * Xv + (ve - 2.0 * vo) * we + (vo - 2.0 * ve) * wo;
                            loc_e += w_abc * num / (dijkab - Fv[c]);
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

    double sum = 0.0;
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
        sum = process_batch(ijk_list, J_ptrs);
    } else {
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
                    sum += process_batch(ijk_list, J_ptrs);
                }
            }
        }
    }

    K.reset();
    E_t = sum;
    Eccsd_t = Eccsd + E_t;
}

void DFOCC::ccsd_canonic_triples() { ccsd_canonic_triples_tiled(); }

void DFOCC::ccsd_canonic_triples_hm() { ccsd_canonic_triples_tiled(); }

void DFOCC::ccsd_canonic_triples_disk() { ccsd_canonic_triples_tiled(); }

//======================================================================
//       (T): grad
//======================================================================
void DFOCC::ccsd_canonic_triples_grad() {
    // defs
    SharedTensor2d K, L, M, I, I2, I3, J, T, U, Tau, W, X, Y, Z;
    SharedTensor2d V, J1, J2, J3, Jt, tL1, tL2, P2, P3, L2, L2c;
    SharedTensor2d Mijam, Mijab, Miabd;
    SharedTensor1d P1;
    long int Nijk;

    // Find number of unique ijk combinations (i>=j>=k)
    Nijk = naoccA * (naoccA + 1) * (naoccA + 2) / 6;
    outfile->Printf("\tNumber of ijk combinations: %i \n", Nijk);

    // Memory: 2*O^2V^2 + 4*V^3 + O^3V + V^2N + V^3/2

    // Read t2 amps
    if (!t2_incore) {
        t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
        t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    }
    T = std::make_shared<Tensor2d>("T2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    T->sort(1324, t2, 1.0, 0.0);
    t2.reset();

    // Form (ij|ka)
    M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
    M->read(psio_, PSIF_DFOCC_INTS);
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IJ)", nQ, naoccA, naoccA);
    K->read(psio_, PSIF_DFOCC_INTS);
    J = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IJ|KA)", naoccA, naoccA, naoccA, navirA);
    J->gemm(true, false, K, M, 1.0, 0.0);
    K.reset();
    I = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints <IJ|KA>", naoccA, naoccA, naoccA, navirA);
    I->sort(1324, J, 1.0, 0.0);
    J.reset();

    // Form (ia|jb)
    J = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IA|JB)", naoccA, navirA, naoccA, navirA);
    J->gemm(true, false, M, M, 1.0, 0.0);
    I2 = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints <IJ|AB>", naoccA, naoccA, navirA, navirA);
    I2->sort(1324, J, 1.0, 0.0);
    J.reset();

    // B(iaQ)
    L = std::make_shared<Tensor2d>("DF_BASIS_CC B (IA|Q)", naoccA * navirA, nQ);
    L = M->transpose();
    M.reset();

    // B(Q,ab)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
    K->read(psio_, PSIF_DFOCC_INTS);

    // Form (ia|bc)
    J1 = std::make_shared<Tensor2d>("J[I] (A|BC)", navirA * navirA, navirA);
    Jt = std::make_shared<Tensor2d>("J[I] <A|B>=C", navirA, ntri_abAA);
    Jt->contract(false, false, navirA, ntri_abAA, nQ, L, K, 0, 0, 1.0, 0.0);
    J1->expand23(navirA, navirA, navirA, Jt);
    J1->mywrite(psio_, PSIF_DFOCC_IABC, false);
    for (long int i = 1; i < naoccA; ++i) {
        // Compute J[i](a,bc) = (ia|bc) = \sum(Q) B[i](aQ) * B(Q,bc)
        Jt->contract(false, false, navirA, ntri_abAA, nQ, L, K, i * navirA * nQ, 0, 1.0, 0.0);
        J1->expand23(navirA, navirA, navirA, Jt);

        // write
        J1->mywrite(psio_, PSIF_DFOCC_IABC, true);
    }
    K.reset();
    Jt.reset();
    L.reset();

    // Alloc (t)^L_i^a amps
    tL1 = std::make_shared<Tensor2d>("(T)L <I|A>", naoccA, navirA);
    P1 = std::make_shared<Tensor1d>("P1 <A>", navirA);
    P2 = std::make_shared<Tensor2d>("P2 <A|B>", navirA, navirA);
    P3 = std::make_shared<Tensor2d>("P3 <A|I>", navirA, naoccA);
    // G1c_ii = std::make_shared<Tensor1d>("(T) Correlation OPDM <I|I>", naoccA);
    // G1c_aa = std::make_shared<Tensor1d>("(T) Correlation OPDM <A|A>", navirA);
    G1c_ia = std::make_shared<Tensor2d>("(T) Correlation OPDM <I|A>", naoccA, navirA);
    G1c_ab = std::make_shared<Tensor2d>("(T) Correlation OPDM <A|B>", navirA, navirA);
    L2 = std::make_shared<Tensor2d>("(T)AL2 <IJ|AB>", naoccA, naoccA, navirA, navirA);

    // malloc W[ijk](abc)
    W = std::make_shared<Tensor2d>("W[IJK] <AB|C>", navirA * navirA, navirA);
    V = std::make_shared<Tensor2d>("V[IJK] <AB|C>", navirA * navirA, navirA);
    I3 = std::make_shared<Tensor2d>("I[I] (A|BC)", navirA * navirA, navirA);
    Z = std::make_shared<Tensor2d>("Z[IJK] <I|AB>", naoccA, navirA * navirA);

    // Malloc M long intermediates
    Mijam = std::make_shared<Tensor2d>("M <IJ|AM>", naoccA, naoccA, navirA, naoccA);
    Mijab = std::make_shared<Tensor2d>("M <IJ|AB>", naoccA, naoccA, navirA, navirA);
    Miabd = std::make_shared<Tensor2d>("M[I] <AB|D>", navirA * navirA, navirA);

    // main loop
    E_t = 0.0;
    double sum = 0.0;
    for (long int i = 0; i < naoccA; ++i) {
        double Di = FockA->get(i + nfrzc, i + nfrzc);
        Miabd->zero();
        for (long int j = 0; j < naoccA; ++j) {
            long int ij = ij_idxAA->get(i, j);
            double Dij = Di + FockA->get(j + nfrzc, j + nfrzc);
            for (long int k = 0; k < naoccA; ++k) {
                long int ik = ij_idxAA->get(i, k);
                long int jk = ij_idxAA->get(j, k);

                // Read J[i](a,bc)
                J1->myread(psio_, PSIF_DFOCC_IABC, ((size_t)i * navirA * navirA * navirA) * sizeof(double));

                // W[ijk](ab,c) = \sum(e) t_jk^ec (ia|be) (1+):123
                // W[ijk](ab,c) = \sum(e) J[i](ab,e) T[jk](ec)
                W->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (j * naoccA * navirA * navirA) + (k * navirA * navirA), 1.0, 0.0);

                // W[ijk](ab,c) -= \sum(m) t_im^ab <jk|mc> (1-)
                // W[ijk](ab,c) -= \sum(m) T[i](m,ab) I[jk](mc)
                W->contract(true, false, navirA * navirA, navirA, naoccA, T, I, i * naoccA * navirA * navirA,
                            (j * naoccA * naoccA * navirA) + (k * naoccA * navirA), -1.0, 1.0);

                // W[ijk](ac,b) = \sum(e) t_kj^eb (ia|ce) (2+):132
                // W[ijk](ac,b) = \sum(e) J[i](ac,e) T[kj](eb)
                V->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (k * naoccA * navirA * navirA) + (j * navirA * navirA), 1.0, 0.0);

                // W[ijk](ac,b) -= \sum(m) t_im^ac <kj|mb> (2-)
                // W[ijk](ac,b) -= \sum(m) T[i](m,ac) I[kj](mb)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, i * naoccA * navirA * navirA,
                            (k * naoccA * naoccA * navirA) + (j * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, a * navirA * navirA + b, navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                // Read J[j](a,bc)
                J1->myread(psio_, PSIF_DFOCC_IABC, ((size_t)j * navirA * navirA * navirA) * sizeof(double));

                // W[ijk](ba,c) = \sum(e) t_ik^ec (jb|ae) (3+):213
                // W[ijk](ba,c) = \sum(e) J[j](ba,e) T[ik](ec)
                V->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (i * naoccA * navirA * navirA) + (k * navirA * navirA), 1.0, 0.0);

                // W[ijk](ba,c) -= \sum(m) t_jm^ba <ik|mc> (3-)
                // W[ijk](ba,c) -= \sum(m) T[j](m,ba) I[ik](mc)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, j * naoccA * navirA * navirA,
                            (i * naoccA * naoccA * navirA) + (k * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, b * navirA * navirA + a * navirA, 1, V,
                                a * navirA * navirA + b * navirA, 1, 1.0);
                    }
                }

                // W[ijk](bc,a) = \sum(e) t_ki^ea (jb|ce) (4+):231
                // W[ijk](bc,a) = \sum(e) J[j](bc,e) T[ki](ea)
                V->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (k * naoccA * navirA * navirA) + (i * navirA * navirA), 1.0, 0.0);

                // W[ijk](bc,a) -= \sum(m) t_jm^bc <ki|ma> (4-)
                // W[ijk](bc,a) -= \sum(m) T[j](m,bc) I[ki](ma)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, j * naoccA * navirA * navirA,
                            (k * naoccA * naoccA * navirA) + (i * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, b * navirA * navirA + a, navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                // Read J[k](a,bc)
                J1->myread(psio_, PSIF_DFOCC_IABC, ((size_t)k * navirA * navirA * navirA) * sizeof(double));

                // W[ijk](ca,b) = \sum(e) t_ij^eb (kc|ae) (5+):312
                // W[ijk](ca,b) = \sum(e) J[k](ca,e) T[ij](eb)
                V->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (i * naoccA * navirA * navirA) + (j * navirA * navirA), 1.0, 0.0);

                // W[ijk](ca,b) -= \sum(m) t_km^ca <ij|mb> (5-)
                // W[ijk](ca,b) -= \sum(m) T[k](m,ca) I[ij](mb)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, k * naoccA * navirA * navirA,
                            (i * naoccA * naoccA * navirA) + (j * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, a * navirA + b, navirA * navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                // W[ijk](cb,a) = \sum(e) t_ji^ea (kc|be) (6+):321
                // W[ijk](cb,a) = \sum(e) J[k](cb,e) T[ji](ea)
                V->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (j * naoccA * navirA * navirA) + (i * navirA * navirA), 1.0, 0.0);

                // W[ijk](cb,a) -= \sum(m) t_km^cb <ji|ma> (6-)
                // W[ijk](cb,a) -= \sum(m) T[k](m,cb) I[ji](ma)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, k * naoccA * navirA * navirA,
                            (j * naoccA * naoccA * navirA) + (i * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, b * navirA + a, navirA * navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                // V[ijk](ab,c) = W[ijk](ab,c)
                V->copy(W);

// V[ijk](ab,c) += t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb)
// V[ijk](ab,c) += t_i^a <jk|bc> + t_j^b <ik|ac> + t_k^c <ij|ab>
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        long int ab = ab_idxAA->get(a, b);
                        for (long int c = 0; c < navirA; ++c) {
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            double value = V->get(ab, c) + (t1A->get(i, a) * I2->get(jk, bc)) +
                                           (t1A->get(j, b) * I2->get(ik, ac)) + (t1A->get(k, c) * I2->get(ij, ab));
                            V->set(ab, c, value);
                        }
                    }
                }

                // Denom
                double Dijk = Dij + FockA->get(k + nfrzc, k + nfrzc);

// W = W/D and V = V/D
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    double Dijka = Dijk - FockA->get(a + noccA, a + noccA);
                    for (long int b = 0; b < navirA; ++b) {
                        double Dijkab = Dijka - FockA->get(b + noccA, b + noccA);
                        long int ab = ab_idxAA->get(a, b);
                        for (long int c = 0; c < navirA; ++c) {
                            double Dijkabc = Dijkab - FockA->get(c + noccA, c + noccA);
                            W->set(ab, c, W->get(ab, c) / Dijkabc);
                            V->set(ab, c, V->get(ab, c) / Dijkabc);
                        }
                    }
                }

                // Sort J[k](abc) -> I[k](bca)
                I3->sort3b(231, navirA, navirA, navirA, J1, 1.0, 0.0);

                // Compute energy
                double value_ = 0.0;
                double value2_ = 0.0;
//#pragma omp parallel for private(value_,value2_,value3_) reduction(+:sum)
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    double Dijka = Dijk - FockA->get(a + noccA, a + noccA);
                    for (long int b = 0; b < navirA; ++b) {
                        double Dijkab = Dijka - FockA->get(b + noccA, b + noccA);
                        long int ab = ab_idxAA->get(a, b);
                        long int ba = ab_idxAA->get(b, a);
                        for (long int c = 0; c < navirA; ++c) {
                            long int bc = ab_idxAA->get(b, c);
                            long int ca = ab_idxAA->get(c, a);
                            long int cb = ab_idxAA->get(c, b);
                            long int ac = ab_idxAA->get(a, c);

                            // contributions to energy
                            value_ = (V->get(ab, c) - V->get(cb, a)) *
                                     ((4.0 * W->get(ab, c)) + W->get(bc, a) + W->get(ca, b));
                            double Dijkabc = Dijkab - FockA->get(c + noccA, c + noccA);
                            // sum += value_ / Dijkabc;
                            sum += value_ * Dijkabc;

                            // contributions to (t)^L_i^a
                            // (t)^L_i^a = 1/2 \sum(jkbc) X[ijk](a,bc) I[jk](bc)
                            value2_ = (4.0 * W->get(ab, c)) + W->get(bc, a) + W->get(ca, b) - (3.0 * W->get(cb, a)) -
                                      (2.0 * W->get(ac, b)) - W->get(ba, c);
                            // overwrite J1 with X
                            // J1->set(ab, c, value2_/Dijkabc);
                            J1->set(ab, c, value2_);

                            // contributions to G_ii & G_aa
                            // value3_ = V->get(ab,c) * ( (4.0*W->get(ab,c)) + W->get(bc,a) + W->get(ca,b) -
                            // (3.0*W->get(cb,a)) - (2.0*W->get(ac,b)) - W->get(ba,c) ) ;
                            /*
                            value3_ = value2_ * V->get(ab,c);
                            G1c_ii->subtract(i, value3_/(Dijkabc*Dijkabc));
                            G1c_aa->add(a, value3_/(Dijkabc*Dijkabc));
                            */
                        }
                    }
                }

                // Compute (t)^L_i^a
                P2->get_row(I2, jk);
                P1->gemv(false, navirA, navirA * navirA, J1, P2, 0.5, 0.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    tL1->add(i, a, P1->get(a));
                }

// G_ia = \sum(jkbc) X[ijk](a,bc) T[jk](bc)
// overwrite J1 with X
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        long int ab = ab_idxAA->get(a, b);
                        long int ba = ab_idxAA->get(b, a);
                        for (long int c = 0; c < navirA; ++c) {
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            long int ca = ab_idxAA->get(c, a);
                            long int cb = ab_idxAA->get(c, b);
                            double value = (4.0 * W->get(ab, c)) + W->get(bc, a) + W->get(ca, b) - W->get(cb, a) -
                                           (2.0 * W->get(ac, b)) - (3.0 * W->get(ba, c));
                            J1->set(ab, c, value);
                        }
                    }
                }
                P2->get_row(T, jk);
                P1->gemv(false, navirA, navirA * navirA, J1, P2, 0.5, 0.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    G1c_ia->add(i, a, P1->get(a));
                }

// G_ae = -1/2 \sum(ijkbc) X[ijk](a,bc) Y[ijk](e,bc)
// overwrite J1 with X
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        long int ab = ab_idxAA->get(a, b);
                        long int ba = ab_idxAA->get(b, a);
                        for (long int c = 0; c < navirA; ++c) {
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            long int ca = ab_idxAA->get(c, a);
                            long int cb = ab_idxAA->get(c, b);
                            double value = (4.0 * W->get(ab, c)) + W->get(bc, a) + W->get(ca, b) -
                                           (3.0 * W->get(cb, a)) - (2.0 * W->get(ac, b)) - W->get(ba, c);
                            J1->set(ab, c, value);
                        }
                    }
                }
                // G[ijk](a,e) += -1/2 \sum(bc) X[ijk](a,bc) Y[ijk](e,bc)
                G1c_ab->contract(false, true, navirA, navirA, navirA * navirA, J1, V, -0.5, 1.0);

// Mijab = \sum(kc) X[ijk](ab,c) T[k](c)
// overwrite J1 with X
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        long int ab = ab_idxAA->get(a, b);
                        long int ba = ab_idxAA->get(b, a);
                        for (long int c = 0; c < navirA; ++c) {
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            long int ca = ab_idxAA->get(c, a);
                            long int cb = ab_idxAA->get(c, b);
                            double value = (4.0 * W->get(ab, c)) + W->get(bc, a) + W->get(ca, b) -
                                           (2.0 * W->get(cb, a)) - (2.0 * W->get(ac, b)) - (2.0 * W->get(ba, c));
                            J1->set(ab, c, value);
                        }
                    }
                }
                // M[ijk](a,b) = \sum(c) X[ijk](ab,c) T[k](c)
                P2->contract(false, true, navirA * navirA, 1, navirA, J1, t1A, 0, k * navirA, 1.0, 0.0);
                // M(ij,ab) = \sum(k) M[ijk](a,b)
                Mijab->add2row(P2, ij);

                //================================================
                //============ Form M_ijk^abc ====================
                //================================================
                // M[ijk](ab,c) = ( W[ijk](ab,c) + V[ijk](ab,c) ) / D_ijk^abc
                // Overwrite W with M
                W->axpy(V, 1.0);

// Compute (t)^L_ij^ab
// (t)^L_ij^ad += \sum(kbc) X[ijk](a,bc) I[k](d,bc)
// overwrite V with X
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        long int ab = ab_idxAA->get(a, b);
                        for (long int c = 0; c < navirA; ++c) {
                            long int cb = ab_idxAA->get(c, b);
                            long int ac = ab_idxAA->get(a, c);
                            double value = (2.0 * W->get(ab, c)) - W->get(cb, a) - W->get(ac, b);
                            V->set(ab, c, value);
                        }
                    }
                }
                // P[ijk](a,d) = \sum(bc) X[ijk](a,bc) I[k](d,bc)
                P2->contract(false, true, navirA, navirA, navirA * navirA, V, I3, 1.0, 0.0);
                // (t)^L(ij,ad) += \sum(k) P[ijk](a,d)
                L2->add2row(P2, ij);

                // (t)^L_il^ab -= \sum(jkc) X[ijk](ab,c) I[jk](l,c)
                // Z[ijk](l,ab) = -\sum(c) I[jk](l,c) X[ijk](ab,c)
                Z->contract(false, true, naoccA, navirA * navirA, navirA, I, V,
                            (j * naoccA * naoccA * navirA) + (k * naoccA * navirA), 0, -1.0, 0.0);
                // (t)^L(il,ab) += \sum(jk) Z[ijk](l,ab)
                L2->axpy((size_t)naoccA * navirA * navirA, 0, 1, Z, i * naoccA * navirA * navirA, 1, 1.0);

// Mijam = \sum(kbc) X[ijk](a,cb) T[k](m,cb)
// overwrite V with X
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        long int ab = ab_idxAA->get(a, b);
                        long int ba = ab_idxAA->get(b, a);
                        for (long int c = 0; c < navirA; ++c) {
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            long int ca = ab_idxAA->get(c, a);
                            long int cb = ab_idxAA->get(c, b);
                            double value = (2.0 * W->get(ab, c)) + (2.0 * W->get(bc, a)) + (2.0 * W->get(ca, b)) -
                                           W->get(cb, a) - W->get(ac, b) - (4.0 * W->get(ba, c));
                            V->set(ac, b, value);
                        }
                    }
                }
                // M[ijk](a,m) = \sum(bc) X[ijk](a,cb) T[k](m,cb)
                P3->contract(false, true, navirA, naoccA, navirA * navirA, V, T, 0, k * naoccA * navirA * navirA, 1.0,
                             0.0);
                // M(ij,am) = \sum(k) M[ijk](a,m)
                Mijam->add2row(P3, ij);

// overwrite V with X
// Miabd += \sum(jkc) X[ijk](ab,c) T[jk](d,c)
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        long int ab = ab_idxAA->get(a, b);
                        long int ba = ab_idxAA->get(b, a);
                        for (long int c = 0; c < navirA; ++c) {
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            long int ca = ab_idxAA->get(c, a);
                            long int cb = ab_idxAA->get(c, b);
                            double value = (4.0 * W->get(ab, c)) + W->get(bc, a) + W->get(ca, b) -
                                           (2.0 * W->get(cb, a)) - (2.0 * W->get(ac, b)) - (2.0 * W->get(ba, c));
                            V->set(ab, c, value);
                        }
                    }
                }
                Miabd->contract(false, true, navirA * navirA, navirA, navirA, V, T, 0,
                                (j * naoccA * navirA * navirA) + (k * navirA * navirA), 1.0, 1.0);

            }  // k
        }      // j
        Miabd->mywrite(psio_, PSIF_DFOCC_MIABC, true);
    }  // i
    // T.reset();
    I2.reset();
    W.reset();
    V.reset();
    J1.reset();
    I3.reset();
    Miabd.reset();
    I.reset();
    Z.reset();
    P1.reset();
    P2.reset();
    P3.reset();

    // set energy
    E_t = sum / 3.0;
    Eccsd_t = Eccsd + E_t;

    // Write M to disk
    Mijab->write(psio_, PSIF_DFOCC_DENS);
    Mijab.reset();
    Mijam->write(psio_, PSIF_DFOCC_DENS);
    Mijam.reset();

    // Form L2
    L2c = std::make_shared<Tensor2d>("(T)AL2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    L2c->sort(1324, L2, 1.0, 0.0);
    L2.reset();
    tL2 = std::make_shared<Tensor2d>("(T)L2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    tL2->symmetrize(L2c);
    tL2->scale(2.0);
    L2c.reset();
    tL2->write_symm(psio_, PSIF_DFOCC_AMPS);
    tL2.reset();

    // write
    tL1->write(psio_, PSIF_DFOCC_AMPS);
    tL1.reset();

    // Delete the (IA|BC) file
    remove_binary_file(PSIF_DFOCC_IABC);

    //==========================================================================
    // Start for WIJK & VIJK
    //==========================================================================
    // Form (ij|ka)
    M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
    M->read(psio_, PSIF_DFOCC_INTS);
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IJ)", nQ, naoccA, naoccA);
    K->read(psio_, PSIF_DFOCC_INTS);
    J = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IJ|KA)", naoccA, naoccA, naoccA, navirA);
    J->gemm(true, false, K, M, 1.0, 0.0);
    K.reset();
    I = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints <AI|JK>", navirA, naoccA, naoccA, naoccA);
    I->sort(4132, J, 1.0, 0.0);
    J.reset();

    // Form (ia|jb)
    J = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IA|JB)", naoccA, navirA, naoccA, navirA);
    J->gemm(true, false, M, M, 1.0, 0.0);
    I2 = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints <IJ|AB>", naoccA, naoccA, navirA, navirA);
    I2->sort(1324, J, 1.0, 0.0);
    J.reset();

    // Read
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AI)", nQ, navirA, naoccA);
    K->swap_3index_col(M);
    M.reset();

    // B(iaQ)
    L = std::make_shared<Tensor2d>("DF_BASIS_CC B (AI|Q)", naoccA * navirA, nQ);
    L = K->transpose();
    K.reset();

    // B(Q,ab)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
    K->read(psio_, PSIF_DFOCC_INTS);

    // Form (ia|bc)
    J1 = std::make_shared<Tensor2d>("J[A] (IB|C)", naoccA * navirA, navirA);
    Jt = std::make_shared<Tensor2d>("J[A] <I|B>=C", naoccA, ntri_abAA);
    I3 = std::make_shared<Tensor2d>("I[AB] <I|C>", naoccA, navirA);
    for (long int a = 0; a < navirA; ++a) {
        // Compute J[a](i,bc) = (ai|bc) = \sum(Q) B[a](iQ) * B(Q,bc)
        Jt->contract(false, false, naoccA, ntri_abAA, nQ, L, K, a * naoccA * nQ, 0, 1.0, 0.0);
        J1->expand23(naoccA, navirA, navirA, Jt);

        //#pragma omp parallel for
        for (long int b = 0; b < navirA; ++b) {
            for (long int i = 0; i < naoccA; ++i) {
                long int ib = ia_idxAA->get(i, b);
                for (long int c = 0; c < navirA; ++c) {
                    I3->set(i, c, J1->get(ib, c));
                }
            }
            I3->mywrite(psio_, PSIF_DFOCC_ABIC, true);
        }
    }
    K.reset();
    Jt.reset();
    J1.reset();
    L.reset();

    // Form T transpose
    U = std::make_shared<Tensor2d>("T2 <AB|IJ>", navirA, navirA, naoccA, naoccA);
    U->trans(T);
    T.reset();

    // malloc W[abc](ijk)
    W = std::make_shared<Tensor2d>("W[ABC] <I|JK>", naoccA, naoccA * naoccA);
    V = std::make_shared<Tensor2d>("V[ABC] <I|JK>", naoccA, naoccA * naoccA);
    X = std::make_shared<Tensor2d>("X[ABC] <I|JK>", naoccA, naoccA * naoccA);
    G1c_ij = std::make_shared<Tensor2d>("(T) Correlation OPDM <I|J>", naoccA, naoccA);

    // main loop
    // E_t = 0.0;
    // sum = 0.0;
    size_t syc = 0;
    for (long int a = 0; a < navirA; ++a) {
        double Da = -1.0 * FockA->get(a + noccA, a + noccA);
        for (long int b = 0; b < navirA; ++b) {
            double Dab = Da - FockA->get(b + noccA, b + noccA);
            long int ab = ab_idxAA->get(a, b);
            for (long int c = 0; c < navirA; ++c) {
                long int ac = ab_idxAA->get(a, c);
                long int bc = ab_idxAA->get(b, c);

                // Read I[ac]
                syc = (a * navirA * naoccA * navirA) + (c * naoccA * navirA);
                I3->myread(psio_, PSIF_DFOCC_ABIC, syc * sizeof(double));

                // W[abc](i,jk) = \sum(e) I[ac](i,e) T'[b](e,jk) (1+):123
                W->contract(false, false, naoccA, naoccA * naoccA, navirA, I3, U, 0, b * navirA * naoccA * naoccA, 1.0,
                            0.0);

                // W[abc](i,jk) -= \sum(m) T'[ac](i,m) I[b](m,jk) (1-)
                W->contract(false, false, naoccA, naoccA * naoccA, naoccA, U, I,
                            (a * navirA * naoccA * naoccA) + (c * naoccA * naoccA), b * naoccA * naoccA * naoccA, -1.0,
                            1.0);

                // Read I[ab]
                syc = (a * navirA * naoccA * navirA) + (b * naoccA * navirA);
                I3->myread(psio_, PSIF_DFOCC_ABIC, syc * sizeof(double));

                // W[abc](i,kj) = \sum(e) I[ab](i,e) T'[c](e,kj) (2+):132
                V->contract(false, false, naoccA, naoccA * naoccA, navirA, I3, U, 0, c * navirA * naoccA * naoccA, 1.0,
                            0.0);

                // W[abc](i,kj) -= \sum(m) T'[ab](i,m) I[c](m,kj) (2-)
                V->contract(false, false, naoccA, naoccA * naoccA, naoccA, U, I,
                            (a * navirA * naoccA * naoccA) + (b * naoccA * naoccA), c * naoccA * naoccA * naoccA, -1.0,
                            1.0);
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    for (long int j = 0; j < naoccA; ++j) {
                        W->axpy((size_t)naoccA, i * naoccA * naoccA + j, naoccA, V, i * naoccA * naoccA + j * naoccA, 1,
                                1.0);
                    }
                }

                // Read I[bc]
                syc = (b * navirA * naoccA * navirA) + (c * naoccA * navirA);
                I3->myread(psio_, PSIF_DFOCC_ABIC, syc * sizeof(double));

                // W[abc](j,ik) = \sum(e) I[bc](j,e) T'[a](e,ik) (3+):213
                V->contract(false, false, naoccA, naoccA * naoccA, navirA, I3, U, 0, a * navirA * naoccA * naoccA, 1.0,
                            0.0);

                // W[abc](j,ik) -= \sum(m) T'[bc](j,m) I[a](m,ik) (3-)
                V->contract(false, false, naoccA, naoccA * naoccA, naoccA, U, I,
                            (b * navirA * naoccA * naoccA) + (c * naoccA * naoccA), a * naoccA * naoccA * naoccA, -1.0,
                            1.0);
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    for (long int j = 0; j < naoccA; ++j) {
                        W->axpy((size_t)naoccA, j * naoccA * naoccA + i * naoccA, 1, V,
                                i * naoccA * naoccA + j * naoccA, 1, 1.0);
                    }
                }

                // Read I[ba]
                syc = (b * navirA * naoccA * navirA) + (a * naoccA * navirA);
                I3->myread(psio_, PSIF_DFOCC_ABIC, syc * sizeof(double));

                // W[abc](j,ki) = \sum(e) I[ba](j,e) T'[c](e,ki) (4+):231
                V->contract(false, false, naoccA, naoccA * naoccA, navirA, I3, U, 0, c * navirA * naoccA * naoccA, 1.0,
                            0.0);

                // W[abc](j,ki) -= \sum(m) T'[ba](j,m) I[c](m,ki) (4-)
                V->contract(false, false, naoccA, naoccA * naoccA, naoccA, U, I,
                            (b * navirA * naoccA * naoccA) + (a * naoccA * naoccA), c * naoccA * naoccA * naoccA, -1.0,
                            1.0);
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    for (long int j = 0; j < naoccA; ++j) {
                        W->axpy((size_t)naoccA, j * naoccA * naoccA + i, naoccA, V, i * naoccA * naoccA + j * naoccA, 1,
                                1.0);
                    }
                }

                // Read I[cb]
                syc = (c * navirA * naoccA * navirA) + (b * naoccA * navirA);
                I3->myread(psio_, PSIF_DFOCC_ABIC, syc * sizeof(double));

                // W[abc](k,ij) = \sum(e) I[cb](k,e) T'[a](e,ij) (5+):312
                V->contract(false, false, naoccA, naoccA * naoccA, navirA, I3, U, 0, a * navirA * naoccA * naoccA, 1.0,
                            0.0);

                // W[abc](k,ij) -= \sum(m) T'[cb](k,m) I[a](m,ij) (5-)
                V->contract(false, false, naoccA, naoccA * naoccA, naoccA, U, I,
                            (c * navirA * naoccA * naoccA) + (b * naoccA * naoccA), a * naoccA * naoccA * naoccA, -1.0,
                            1.0);
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    for (long int j = 0; j < naoccA; ++j) {
                        W->axpy((size_t)naoccA, i * naoccA + j, naoccA * naoccA, V, i * naoccA * naoccA + j * naoccA, 1,
                                1.0);
                    }
                }

                // Read I[ca]
                syc = (c * navirA * naoccA * navirA) + (a * naoccA * navirA);
                I3->myread(psio_, PSIF_DFOCC_ABIC, syc * sizeof(double));

                // W[abc](k,ji) = \sum(e) I[ca](k,e) T'[b](e,ji) (6+):321
                V->contract(false, false, naoccA, naoccA * naoccA, navirA, I3, U, 0, b * navirA * naoccA * naoccA, 1.0,
                            0.0);

                // W[abc](k,ji) -= \sum(m) T'[ca](k,m) I[b](m,ji) (6-)
                V->contract(false, false, naoccA, naoccA * naoccA, naoccA, U, I,
                            (c * navirA * naoccA * naoccA) + (a * naoccA * naoccA), b * naoccA * naoccA * naoccA, -1.0,
                            1.0);
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    for (long int j = 0; j < naoccA; ++j) {
                        W->axpy((size_t)naoccA, j * naoccA + i, naoccA * naoccA, V, i * naoccA * naoccA + j * naoccA, 1,
                                1.0);
                    }
                }

                // V[abc](i,jk) = W[abc](i,jk)
                V->copy(W);

// V[abc](i,jk) += t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb)
// V[abc](i,jk) += t_i^a <jk|bc> + t_j^b <ik|ac> + t_k^c <ij|ab>
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    for (long int j = 0; j < naoccA; ++j) {
                        long int ij = ij_idxAA->get(i, j);
                        for (long int k = 0; k < naoccA; ++k) {
                            long int jk = ij_idxAA->get(j, k);
                            long int ik = ij_idxAA->get(i, k);
                            double value = V->get(i, jk) + (t1A->get(i, a) * I2->get(jk, bc)) +
                                           (t1A->get(j, b) * I2->get(ik, ac)) + (t1A->get(k, c) * I2->get(ij, ab));
                            V->set(i, jk, value);
                        }
                    }
                }

                // Denom
                double Dabc = Dab - FockA->get(c + noccA, c + noccA);

// W = W/D and V = V/D
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    double Diabc = Dabc + FockA->get(i + nfrzc, i + nfrzc);
                    for (long int j = 0; j < naoccA; ++j) {
                        double Dijabc = Diabc + FockA->get(j + nfrzc, j + nfrzc);
                        for (long int k = 0; k < naoccA; ++k) {
                            long int jk = ij_idxAA->get(j, k);
                            double Dijkabc = Dijabc + FockA->get(k + nfrzc, k + nfrzc);
                            W->set(i, jk, W->get(i, jk) / Dijkabc);
                            V->set(i, jk, V->get(i, jk) / Dijkabc);
                        }
                    }
                }

// Compute energy
/*
double value_ = 0.0;
//#pragma omp parallel for private(value_) reduction(+:sum)
#pragma omp parallel for
for(long int i = 0 ; i < naoccA; ++i){
    double Diabc = Dabc + FockA->get(i + nfrzc, i + nfrzc);
    for(long int j = 0 ; j < naoccA; ++j){
        double Dijabc = Diabc + FockA->get(j + nfrzc, j + nfrzc);
        long int ij = ij_idxAA->get(i,j);
        long int ji = ij_idxAA->get(j,i);
        for(long int k = 0 ; k < naoccA; ++k){
            double Dijkabc = Dijabc + FockA->get(k + nfrzc, k + nfrzc);
            long int jk = ij_idxAA->get(j,k);
            long int ki = ij_idxAA->get(k,i);

            // contributions to energy
            value_ = ( V->get(i,jk) - V->get(k,ji) ) * ( (4.0*W->get(i,jk)) + W->get(k,ij) + W->get(j,ki) ) ;
            sum += value_ * Dijkabc;
        }
    }
}
*/

// G_im = 1/2 \sum(jkabc) X[abc](i,jk) V[abc](m,jk)
// overwrite J1 with X
#pragma omp parallel for
                for (long int i = 0; i < naoccA; ++i) {
                    for (long int j = 0; j < naoccA; ++j) {
                        long int ij = ij_idxAA->get(i, j);
                        long int ji = ij_idxAA->get(j, i);
                        for (long int k = 0; k < naoccA; ++k) {
                            long int ik = ij_idxAA->get(i, k);
                            long int jk = ij_idxAA->get(j, k);
                            long int ki = ij_idxAA->get(k, i);
                            long int kj = ij_idxAA->get(k, j);
                            double value = (4.0 * W->get(i, jk)) + W->get(j, ki) + W->get(k, ij) -
                                           (3.0 * W->get(k, ji)) - (2.0 * W->get(i, kj)) - W->get(j, ik);
                            X->set(i, jk, value);
                        }
                    }
                }
                // G[abc](i,m) += 1/2 \sum(jk) X[abc](i,jk) V[abc](m,jk)
                G1c_ij->contract(false, true, naoccA, naoccA, naoccA * naoccA, X, V, 0.5, 1.0);

            }  // c
        }      // b
    }          // a
    U.reset();
    I2.reset();
    I3.reset();
    W.reset();
    V.reset();
    X.reset();
    I.reset();

    // set energy
    // E_t = sum/3.0;
    // Eccsd_t = Eccsd + E_t;

    // Delete the <AB|IC> file
    remove_binary_file(PSIF_DFOCC_ABIC);

    // Read t2 amps
    if (t2_incore || cc_lambda_ == "TRUE") {
        t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
        t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    }

}  // end ccsd_canonic_triples_grad

//======================================================================
//      New (T) Grad
//======================================================================
void DFOCC::ccsd_canonic_triples_grad2() {
    const long int o = naoccA;
    const long int v = navirA;
    const long int oo = o * o;
    const long int ov = o * v;
    const long int vv = v * v;
    const long int vvv = vv * v;
    const long int vtri = ntri_abAA;

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    // 1. Virtual tiling setup (default Bv = 24, overrideable via -DPSI4_TRIPLES_BV=<N> for AVX-512/Zen4/ARM64 tuning)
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

    // 2. Read T2 (IA|JB) and pack into T2_ijab[i,j,a,b] and block-panel T_occ_blk[i, X, Y, m]
    if (!t2_incore) {
        t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
        t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    }
    const double *t2_raw = t2->data();

    std::vector<double> T2_ijab(static_cast<size_t>(oo) * vv);
    std::vector<double> T_occ_blk(static_cast<size_t>(oo) * vv);
#pragma omp parallel for schedule(static)
    for (long int i = 0; i < o; ++i) {
        for (long int j = 0; j < o; ++j) {
            double *dst = T2_ijab.data() + (i * o + j) * vv;
            for (long int a = 0; a < v; ++a) {
                std::memcpy(dst + a * v, t2_raw + (i * v + a) * ov + j * v, v * sizeof(double));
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
                    const long int ix = i * v + (x0 + xl);
                    for (long int yl = 0; yl < bY; ++yl) {
                        const long int y = y0 + yl;
                        double *row = dst + (xl * bY + yl) * o;
                        for (long int m = 0; m < o; ++m) {
                            row[m] = t2_raw[ix * ov + m * v + y];
                        }
                    }
                }
            }
        }
    }
    t2.reset();

    // 3. Build I_jk[j,k,m,c] = <jk|mc> = (jm|kc) and I2_ijab[i,j,a,b] = <ij|ab> = (ia|jb)
    SharedTensor2d M = bQiaA;
    if (!M) {
        M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
        M->read(psio_, PSIF_DFOCC_INTS);
    }
    SharedTensor2d K = bQijA;
    if (!K) {
        K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IJ)", nQ, naoccA, naoccA);
        K->read(psio_, PSIF_DFOCC_INTS);
    }

    std::vector<double> I_jk(static_cast<size_t>(oo) * ov);
    {
        std::vector<double> tmp_ooov(static_cast<size_t>(oo) * ov, 0.0);
        C_DGEMM('t', 'n', oo, ov, nQ, 1.0, K->data(), oo, M->data(), ov, 0.0, tmp_ooov.data(), ov);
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
    K.reset();

    std::vector<double> I2_ijab(static_cast<size_t>(oo) * vv);
    {
        const double *iajb_src = nullptr;
        std::vector<double> iajb_local;
        if (J_iajb_cache_) {
            iajb_src = J_iajb_cache_->data();
        } else {
            iajb_local.assign(static_cast<size_t>(ov) * ov, 0.0);
            C_DSYRK('U', 'T', ov, nQ, 1.0, M->data(), ov, 0.0, iajb_local.data(), ov);
#pragma omp parallel for schedule(static)
            for (long int p = 0; p < ov; ++p) {
                for (long int q = p + 1; q < ov; ++q) {
                    iajb_local[q * ov + p] = iajb_local[p * ov + q];
                }
            }
            iajb_src = iajb_local.data();
        }
#pragma omp parallel for schedule(static)
        for (long int i = 0; i < o; ++i) {
            for (long int j = 0; j < o; ++j) {
                double *dst = I2_ijab.data() + (i * o + j) * vv;
                for (long int a = 0; a < v; ++a) {
                    std::memcpy(dst + a * v, iajb_src + (i * v + a) * ov + j * v, v * sizeof(double));
                }
            }
        }
    }

    // B_ov_i[i](v, nQ)
    std::vector<double> B_ov_i(static_cast<size_t>(o) * v * nQ);
    {
        const double *md = M->data();
#pragma omp parallel for schedule(static)
        for (long int i = 0; i < o; ++i) {
            double *dst_i = B_ov_i.data() + static_cast<size_t>(i) * v * nQ;
            for (long int a = 0; a < v; ++a) {
                double *dst_ia = dst_i + a * nQ;
                for (long int q = 0; q < nQ; ++q) {
                    dst_ia[q] = md[(static_cast<size_t>(q) * o + i) * v + a];
                }
            }
        }
    }
    M.reset();

    // Symmetric B(Q, a>=b) for 2x faster J_i formation
    std::vector<double> bvv_sym_vec(static_cast<size_t>(nQ) * vtri);
    if (df_ints_incore && bQabA) {
        const double *bsrc = bQabA->data();
#pragma omp parallel for schedule(static)
        for (long int q = 0; q < nQ; ++q) {
            const double *sq = bsrc + static_cast<size_t>(q) * vv;
            double *dq = bvv_sym_vec.data() + static_cast<size_t>(q) * vtri;
            for (long int a = 0; a < v; ++a) {
                std::memcpy(dq + a * (a + 1) / 2, sq + a * v, (a + 1) * sizeof(double));
            }
        }
    } else {
        K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
        K->read(psio_, PSIF_DFOCC_INTS);
        std::memcpy(bvv_sym_vec.data(), K->data(), static_cast<size_t>(nQ) * vtri * sizeof(double));
        K.reset();
    }
    const double *bvv_sym = bvv_sym_vec.data();

    // Contiguous Fock diagonals and t1_ov[i*v + a]
    std::vector<double> Fo(o), Fv(v), t1_ov(ov);
    for (long int i = 0; i < o; ++i) Fo[i] = FockA->get(i + nfrzc, i + nfrzc);
    for (long int a = 0; a < v; ++a) Fv[a] = FockA->get(a + noccA, a + noccA);
    for (long int i = 0; i < o; ++i) {
        for (long int a = 0; a < v; ++a) {
            t1_ov[i * v + a] = t1A->get(i, a);
        }
    }

    // Helper: build J_i in block-panel layout directly into dst (size v^3)
    std::vector<double> Jt_buf(static_cast<size_t>(v) * vtri);
    auto build_J_slice = [&](long int i, double *dst) {
        C_DGEMM('n', 'n', v, vtri, nQ, 1.0, B_ov_i.data() + static_cast<size_t>(i) * v * nQ, nQ,
                const_cast<double *>(bvv_sym), vtri, 0.0, Jt_buf.data(), vtri);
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
                        std::memcpy(row_out, jt_row + y * (y + 1) / 2, (y + 1) * sizeof(double));
                        for (long int d = y + 1; d < v; ++d) {
                            row_out[d] = jt_row[d * (d + 1) / 2 + y];
                        }
                    }
                }
            }
        }
    };

    // 4. Allocate gradient output accumulators
    SharedTensor2d tL1 = std::make_shared<Tensor2d>("(T)L <I|A>", naoccA, navirA);
    G1c_ii = std::make_shared<Tensor1d>("(T) Correlation OPDM <I|I>", naoccA);
    G1c_aa = std::make_shared<Tensor1d>("(T) Correlation OPDM <A|A>", navirA);
    SharedTensor2d L2 = std::make_shared<Tensor2d>("(T)AL2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    SharedTensor2d Mijam = std::make_shared<Tensor2d>("M <IJ|AM>", naoccA, naoccA, navirA, naoccA);
    SharedTensor2d Mijab = std::make_shared<Tensor2d>("M <IJ|AB>", naoccA, naoccA, navirA, navirA);

    double *L2_d = L2->data();
    double *Mijab_d = Mijab->data();
    double *Mijam_d = Mijam->data();

    // Shared block-panel Miabd_all[p, panel(X, Y), d] (size o * v^3), NUMA page-interleaved
    const size_t miabd_total = static_cast<size_t>(o) * vvv;
    std::unique_ptr<double[]> Miabd_all(new double[miabd_total]);
#pragma omp parallel for schedule(static, 262144)
    for (size_t idx = 0; idx < miabd_total; ++idx) Miabd_all[idx] = 0.0;

    // Decide shared J cache size (in-core all o slices vs super-blocked occupied batches)
    const size_t total_mem = Process::environment.get_memory();
    const size_t slice_bytes = static_cast<size_t>(vvv) * sizeof(double);
    const size_t fixed_bytes =
        (static_cast<size_t>(o) * slice_bytes + 5UL * static_cast<size_t>(oo) * vv * sizeof(double) +
         2UL * static_cast<size_t>(oo) * ov * sizeof(double) +
         static_cast<size_t>(nQ) * (vtri + ov) * sizeof(double) + static_cast<size_t>(v) * vtri * sizeof(double));
    const size_t avail_bytes = (total_mem > fixed_bytes) ? (total_mem - fixed_bytes) : (4UL * slice_bytes);
    long int max_cached =
        static_cast<long int>((0.70 * static_cast<double>(avail_bytes)) / std::max<size_t>(1UL, slice_bytes));
    max_cached = std::max<long int>(std::min<long int>(o, 3L), std::min<long int>(o, max_cached));
    const bool all_J_incore = (max_cached >= o);
    const long int Bo = all_J_incore ? o : std::max<long int>(1L, max_cached / 3L);

    const long int Nijk_uniq = o * (o + 1) * (o + 2) / 6 - o;
    outfile->Printf("\tnthreads: %i \n", nthreads);
    outfile->Printf("\tNumber of unique ijk combinations: %li (tiled disk-free grad, Bv=%li, Bo=%li/%li)\n", Nijk_uniq,
                    Bv, Bo, o);

    // Virtual block orbits A >= B >= C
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

    // Thread-local scratch allocated INSIDE #pragma omp parallel; small per-thread accumulators kept here
    const size_t blk3 = static_cast<size_t>(Bv) * Bv * Bv;
    const size_t blk2 = static_cast<size_t>(Bv) * Bv;
    std::vector<std::vector<double>> tL1_thr(nthreads, std::vector<double>(ov, 0.0));
    std::vector<std::vector<double>> gii_thr(nthreads, std::vector<double>(o, 0.0));
    std::vector<std::vector<double>> gaa_thr(nthreads, std::vector<double>(v, 0.0));

#ifdef _OPENMP
    std::vector<omp_lock_t> pq_locks(static_cast<size_t>(oo));
    for (long int idx = 0; idx < oo; ++idx) omp_init_lock(&pq_locks[idx]);
    std::vector<omp_lock_t> miabd_locks(static_cast<size_t>(o) * nblk * nblk);
    for (size_t idx = 0; idx < miabd_locks.size(); ++idx) omp_init_lock(&miabd_locks[idx]);
#endif

    // Canonical permutation map: P_MAP[ip][k] maps (p,q,r) slot k in {abc, bca, cab, cba, acb, bac}
    // to canonical (i,j,k) slot in {abc, bca, cab, cba, acb, bac}.
    static constexpr int P_MAP[6][6] = {
        {0, 1, 2, 3, 4, 5},  // (i, j, k)
        {2, 0, 1, 4, 5, 3},  // (j, k, i)
        {1, 2, 0, 5, 3, 4},  // (k, i, j)
        {4, 5, 3, 2, 0, 1},  // (i, k, j)
        {5, 3, 4, 1, 2, 0},  // (j, i, k)
        {3, 4, 5, 0, 1, 2},  // (k, j, i)
    };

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

        // P1(x, y, z)
        C_DGEMM('n', 't', bX * bY, bZ, v, 1.0, const_cast<double *>(Ji + panel_off[X * nblk + Y] * v), v,
                const_cast<double *>(T_kj + z0 * v), v, 0.0, Wout, bZ);
        C_DGEMM('n', 'n', bX * bY, bZ, o, -1.0, const_cast<double *>(Ti_occ + panel_off[X * nblk + Y] * o), o,
                const_cast<double *>(I_jk_p + z0), v, 1.0, Wout, bZ);

        // P2(x, z, y)
        C_DGEMM('n', 't', bX * bZ, bY, v, 1.0, const_cast<double *>(Ji + panel_off[X * nblk + Z] * v), v,
                const_cast<double *>(T_jk + y0 * v), v, 0.0, Ptmp, bY);
        C_DGEMM('n', 'n', bX * bZ, bY, o, -1.0, const_cast<double *>(Ti_occ + panel_off[X * nblk + Z] * o), o,
                const_cast<double *>(I_kj + y0), v, 1.0, Ptmp, bY);
        for (long int xl = 0; xl < bX; ++xl) {
            double *w_x = Wout + xl * bY * bZ;
            const double *p_x = Ptmp + xl * bZ * bY;
            for (long int yl = 0; yl < bY; ++yl) {
                double *w_xy = w_x + yl * bZ;
                for (long int zl = 0; zl < bZ; ++zl) w_xy[zl] += p_x[zl * bY + yl];
            }
        }

        // P3(y, x, z)
        C_DGEMM('n', 't', bY * bX, bZ, v, 1.0, const_cast<double *>(Jj + panel_off[Y * nblk + X] * v), v,
                const_cast<double *>(T_ki + z0 * v), v, 0.0, Ptmp, bZ);
        C_DGEMM('n', 'n', bY * bX, bZ, o, -1.0, const_cast<double *>(Tj_occ + panel_off[Y * nblk + X] * o), o,
                const_cast<double *>(I_ik + z0), v, 1.0, Ptmp, bZ);
        for (long int xl = 0; xl < bX; ++xl) {
            double *w_x = Wout + xl * bY * bZ;
            for (long int yl = 0; yl < bY; ++yl) {
                double *w_xy = w_x + yl * bZ;
                const double *p_yx = Ptmp + (yl * bX + xl) * bZ;
                for (long int zl = 0; zl < bZ; ++zl) w_xy[zl] += p_yx[zl];
            }
        }

        // P4(y, z, x)
        C_DGEMM('n', 't', bY * bZ, bX, v, 1.0, const_cast<double *>(Jj + panel_off[Y * nblk + Z] * v), v,
                const_cast<double *>(T_ik + x0 * v), v, 0.0, Ptmp, bX);
        C_DGEMM('n', 'n', bY * bZ, bX, o, -1.0, const_cast<double *>(Tj_occ + panel_off[Y * nblk + Z] * o), o,
                const_cast<double *>(I_ki + x0), v, 1.0, Ptmp, bX);
        for (long int yl = 0; yl < bY; ++yl) {
            const double *p_y = Ptmp + yl * bZ * bX;
            for (long int zl = 0; zl < bZ; ++zl) {
                const double *p_yz = p_y + zl * bX;
                for (long int xl = 0; xl < bX; ++xl) Wout[(xl * bY + yl) * bZ + zl] += p_yz[xl];
            }
        }

        // P5(z, x, y)
        C_DGEMM('n', 't', bZ * bX, bY, v, 1.0, const_cast<double *>(Jk + panel_off[Z * nblk + X] * v), v,
                const_cast<double *>(T_ji + y0 * v), v, 0.0, Ptmp, bY);
        C_DGEMM('n', 'n', bZ * bX, bY, o, -1.0, const_cast<double *>(Tk_occ + panel_off[Z * nblk + X] * o), o,
                const_cast<double *>(I_ij + y0), v, 1.0, Ptmp, bY);
        for (long int zl = 0; zl < bZ; ++zl) {
            const double *p_z = Ptmp + zl * bX * bY;
            for (long int xl = 0; xl < bX; ++xl) {
                double *w_x = Wout + xl * bY * bZ + zl;
                const double *p_zx = p_z + xl * bY;
                for (long int yl = 0; yl < bY; ++yl) w_x[yl * bZ] += p_zx[yl];
            }
        }

        // P6(z, y, x)
        C_DGEMM('n', 't', bZ * bY, bX, v, 1.0, const_cast<double *>(Jk + panel_off[Z * nblk + Y] * v), v,
                const_cast<double *>(T_ij + x0 * v), v, 0.0, Ptmp, bX);
        C_DGEMM('n', 'n', bZ * bY, bX, o, -1.0, const_cast<double *>(Tk_occ + panel_off[Z * nblk + Y] * o), o,
                const_cast<double *>(I_ji + x0), v, 1.0, Ptmp, bX);
        for (long int zl = 0; zl < bZ; ++zl) {
            const double *p_z = Ptmp + zl * bY * bX;
            for (long int yl = 0; yl < bY; ++yl) {
                const double *p_zy = p_z + yl * bX;
                for (long int xl = 0; xl < bX; ++xl) Wout[(xl * bY + yl) * bZ + zl] += p_zy[xl];
            }
        }
    };

    // Fused 6-block W_{ijk} builder for A > B > C, i > j > k (reads each J panel ONCE with N = 2*bW)
    auto compute_W6_fused_grad = [&](long int i, long int j, long int k, const double *Ji, const double *Jj,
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

        do_pair(Ji, Ti_occ, A, B, C, T_kj, T_jk, I_jk_p, I_kj, W0, W3, 0);
        do_pair(Ji, Ti_occ, A, C, B, T_kj, T_jk, I_jk_p, I_kj, W3, W0, 0);
        do_pair(Ji, Ti_occ, B, C, A, T_kj, T_jk, I_jk_p, I_kj, W1, W4, 0);
        do_pair(Ji, Ti_occ, B, A, C, T_kj, T_jk, I_jk_p, I_kj, W4, W1, 0);
        do_pair(Ji, Ti_occ, C, A, B, T_kj, T_jk, I_jk_p, I_kj, W2, W5, 0);
        do_pair(Ji, Ti_occ, C, B, A, T_kj, T_jk, I_jk_p, I_kj, W5, W2, 0);
        do_pair(Jj, Tj_occ, A, B, C, T_ki, T_ik, I_ik, I_ki, W4, W2, 1);
        do_pair(Jj, Tj_occ, A, C, B, T_ki, T_ik, I_ik, I_ki, W2, W4, 1);
        do_pair(Jj, Tj_occ, B, A, C, T_ki, T_ik, I_ik, I_ki, W0, W5, 1);
        do_pair(Jj, Tj_occ, B, C, A, T_ki, T_ik, I_ik, I_ki, W5, W0, 1);
        do_pair(Jj, Tj_occ, C, A, B, T_ki, T_ik, I_ik, I_ki, W3, W1, 1);
        do_pair(Jj, Tj_occ, C, B, A, T_ki, T_ik, I_ik, I_ki, W1, W3, 1);
        do_pair(Jk, Tk_occ, A, B, C, T_ji, T_ij, I_ij, I_ji, W1, W5, 2);
        do_pair(Jk, Tk_occ, A, C, B, T_ji, T_ij, I_ij, I_ji, W5, W1, 2);
        do_pair(Jk, Tk_occ, B, A, C, T_ji, T_ij, I_ij, I_ji, W3, W2, 2);
        do_pair(Jk, Tk_occ, B, C, A, T_ji, T_ij, I_ij, I_ji, W2, W3, 2);
        do_pair(Jk, Tk_occ, C, A, B, T_ji, T_ij, I_ij, I_ji, W0, W4, 2);
        do_pair(Jk, Tk_occ, C, B, A, T_ji, T_ij, I_ij, I_ji, W4, W0, 2);
    };

    // Canonical (al, bl, cl) scatter helper for grad Pass 1 (zero strided layout mismatch! Supports overwrite on first write)
    auto scatter_pair_canon_g = [&](const double *Pmat, long int ldP, long int off_r, long int bA, long int bB,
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

    // Transpose a canonical (bA, bB, bC) block into (bX, bY, bZ) order for vblks[s]:
    // s=0:(A,B,C), 1:(B,C,A), 2:(C,A,B), 3:(C,B,A), 4:(A,C,B), 5:(B,A,C)
    auto transpose_abc_to_s = [&](const double *src, double *dst, long int bA, long int bB, long int bC, int s) {
        if (s == 0) {
            std::memcpy(dst, src, static_cast<size_t>(bA) * bB * bC * sizeof(double));
        } else if (s == 5) {
            for (long int bl = 0; bl < bB; ++bl) {
                for (long int al = 0; al < bA; ++al) {
                    std::memcpy(dst + (bl * bA + al) * bC, src + (al * bB + bl) * bC,
                                static_cast<size_t>(bC) * sizeof(double));
                }
            }
        } else if (s == 4) {
            // (A, B, C) -> (A, C, B)
            for (long int al = 0; al < bA; ++al) {
                const double *sa = src + al * bB * bC;
                double *da = dst + al * bC * bB;
                for (long int bl = 0; bl < bB; ++bl) {
                    const double *sab = sa + bl * bC;
                    for (long int cl = 0; cl < bC; ++cl) da[cl * bB + bl] = sab[cl];
                }
            }
        } else if (s == 1) {
            // (A, B, C) -> (B, C, A)
            for (long int al = 0; al < bA; ++al) {
                const double *sa = src + al * bB * bC;
                for (long int bl = 0; bl < bB; ++bl) {
                    const double *sab = sa + bl * bC;
                    double *db = dst + bl * bC * bA + al;
                    for (long int cl = 0; cl < bC; ++cl) db[cl * bA] = sab[cl];
                }
            }
        } else if (s == 2) {
            // (A, B, C) -> (C, A, B)
            for (long int al = 0; al < bA; ++al) {
                const double *sa = src + al * bB * bC;
                for (long int bl = 0; bl < bB; ++bl) {
                    const double *sab = sa + bl * bC;
                    double *dab = dst + al * bB + bl;
                    for (long int cl = 0; cl < bC; ++cl) dab[cl * bA * bB] = sab[cl];
                }
            }
        } else {
            // s == 3: (A, B, C) -> (C, B, A)
            for (long int al = 0; al < bA; ++al) {
                const double *sa = src + al * bB * bC;
                for (long int bl = 0; bl < bB; ++bl) {
                    const double *sab = sa + bl * bC;
                    double *dba = dst + bl * bA + al;
                    for (long int cl = 0; cl < bC; ++cl) dba[cl * bB * bA] = sab[cl];
                }
            }
        }
    };

    // Map energy slots (0=ABC,1=BCA,2=CAB,3=ACB,4=BAC,5=CBA) -> vblks slots (0=ABC,1=BCA,2=CAB,3=CBA,4=ACB,5=BAC)
    static constexpr int E2V[6] = {0, 1, 2, 4, 5, 3};

    // 1x3 k-batched canonical-(al,bl,cl) W_{ijk} builder for grad Pass 1 (paired by W -> 2x fewer Tpack/Ipack copies, zero memset!)
    auto compute_W6_kbatch_grad = [&](long int i, long int j, const long int *ks, int nk, const double *Ji,
                                      const double *Jj, const std::vector<const double *> &J_ptrs, long int A,
                                      long int B, long int C, double *W_kb[4][6], double *Tpack_k, double *Ipack_k,
                                      double *Ppair_k) {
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

        auto run_shared_k = [&](const double *Jm, const double *Tm, long int U, long int V, long int W, int wa_e,
                                int wb_e, int perm_id, bool overwrite) {
            const int wa_v = E2V[wa_e], wb_v = E2V[wb_e];
            const long int bU = blk_off[U + 1] - blk_off[U];
            const long int bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W];
            const long int totW = 2 * nk * bW;
            const size_t pan = panel_off[U * nblk + V];
            C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jm + pan * v), v, Tpack_k, v, 0.0, Ppair_k,
                    totW);
            C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tm + pan * o), o, Ipack_k, totW, 1.0,
                    Ppair_k, totW);
            for (int r = 0; r < nk; ++r) {
                scatter_pair_canon_g(Ppair_k, totW, 2 * r * bW, bA, bB, bC, perm_id, W_kb[r][wa_v], W_kb[r][wb_v],
                                     overwrite);
            }
        };

        // Group 0: Ji paired by W (first 3 unique (wa,wb) pairs overwrite -> zero memset!)
        pack_shared_W(j, C);
        run_shared_k(Ji, Ti_occ, A, B, C, 0, 3, 0, true);
        run_shared_k(Ji, Ti_occ, B, A, C, 4, 1, 1, true);
        pack_shared_W(j, B);
        run_shared_k(Ji, Ti_occ, C, A, B, 2, 5, 3, true);
        run_shared_k(Ji, Ti_occ, A, C, B, 3, 0, 2, false);
        pack_shared_W(j, A);
        run_shared_k(Ji, Ti_occ, B, C, A, 1, 4, 4, false);
        run_shared_k(Ji, Ti_occ, C, B, A, 5, 2, 5, false);

        // Group 1: Jj paired by W
        pack_shared_W(i, C);
        run_shared_k(Jj, Tj_occ, A, B, C, 4, 2, 0, false);
        run_shared_k(Jj, Tj_occ, B, A, C, 0, 5, 1, false);
        pack_shared_W(i, B);
        run_shared_k(Jj, Tj_occ, A, C, B, 2, 4, 2, false);
        run_shared_k(Jj, Tj_occ, C, A, B, 3, 1, 3, false);
        pack_shared_W(i, A);
        run_shared_k(Jj, Tj_occ, B, C, A, 5, 0, 4, false);
        run_shared_k(Jj, Tj_occ, C, B, A, 1, 3, 5, false);

        // Group 2: Jk paired by W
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
        auto run_jk_panel = [&](long int U, long int V, long int W, int wa_e, int wb_e, int perm_id) {
            const int wa_v = E2V[wa_e], wb_v = E2V[wb_e];
            const long int bU = blk_off[U + 1] - blk_off[U];
            const long int bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W];
            const long int twoW = 2 * bW;
            const size_t pan = panel_off[U * nblk + V];
            for (int r = 0; r < nk; ++r) {
                const long int kr = ks[r];
                const double *Jk = J_ptrs[kr];
                const double *Tk = T_occ_blk.data() + static_cast<size_t>(kr) * vv * o;
                C_DGEMM('n', 't', bU * bV, twoW, v, 1.0, const_cast<double *>(Jk + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, twoW);
                C_DGEMM('n', 'n', bU * bV, twoW, o, -1.0, const_cast<double *>(Tk + pan * o), o, Ipack_k, twoW, 1.0,
                        Ppair_k, twoW);
                scatter_pair_canon_g(Ppair_k, twoW, 0, bA, bB, bC, perm_id, W_kb[r][wa_v], W_kb[r][wb_v], false);
            }
        };
        pack_jk_W(C);
        run_jk_panel(A, B, C, 1, 5, 0);
        run_jk_panel(B, A, C, 3, 2, 1);
        pack_jk_W(B);
        run_jk_panel(A, C, B, 5, 1, 2);
        run_jk_panel(C, A, B, 0, 4, 3);
        pack_jk_W(A);
        run_jk_panel(B, C, A, 2, 3, 4);
        run_jk_panel(C, B, A, 4, 0, 5);
    };

    // 2x2 (j,k)-batched canonical-(al,bl,cl) W_{ijk} builder for grad Pass 1 (Ji 8x at N=192, Jj/Jk 4x at N=96, paired by W, zero memset!)
    // Slot order r = rj*2 + rk: 0=(j0,k0), 1=(j0,k1), 2=(j1,k0), 3=(j1,k1)
    auto compute_W6_jk2x2_grad = [&](long int i, const long int js[2], const long int ks[2], const double *Ji,
                                     const std::vector<const double *> &J_ptrs, long int A, long int B, long int C,
                                     double *W_kb[4][6], double *Tpack_k, double *Ipack_k, double *Ppair_k) {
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
        auto run_ji_8x = [&](long int U, long int V, long int W, int wa_e, int wb_e, int perm_id, bool overwrite) {
            const int wa_v = E2V[wa_e], wb_v = E2V[wb_e];
            const long int bU = blk_off[U + 1] - blk_off[U];
            const long int bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W];
            const long int totW = 8 * bW;
            const size_t pan = panel_off[U * nblk + V];
            C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Ji + pan * v), v, Tpack_k, v, 0.0, Ppair_k,
                    totW);
            C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Ti_occ + pan * o), o, Ipack_k, totW, 1.0,
                    Ppair_k, totW);
            for (int slot = 0; slot < 4; ++slot) {
                scatter_pair_canon_g(Ppair_k, totW, 2 * slot * bW, bA, bB, bC, perm_id, W_kb[slot][wa_v],
                                     W_kb[slot][wb_v], overwrite);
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
        auto run_jj_4x = [&](long int U, long int V, long int W, int wa_e, int wb_e, int perm_id) {
            const int wa_v = E2V[wa_e], wb_v = E2V[wb_e];
            const long int bU = blk_off[U + 1] - blk_off[U];
            const long int bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W];
            const long int totW = 4 * bW;
            const size_t pan = panel_off[U * nblk + V];
            for (int rj = 0; rj < 2; ++rj) {
                C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jj[rj] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, totW);
                C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tj_occ[rj] + pan * o), o, Ipack_k, totW,
                        1.0, Ppair_k, totW);
                for (int rk = 0; rk < 2; ++rk) {
                    const int slot = rj * 2 + rk;
                    scatter_pair_canon_g(Ppair_k, totW, 2 * rk * bW, bA, bB, bC, perm_id, W_kb[slot][wa_v],
                                         W_kb[slot][wb_v], false);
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
        auto run_jk_4x = [&](long int U, long int V, long int W, int wa_e, int wb_e, int perm_id) {
            const int wa_v = E2V[wa_e], wb_v = E2V[wb_e];
            const long int bU = blk_off[U + 1] - blk_off[U];
            const long int bV = blk_off[V + 1] - blk_off[V];
            const long int bW = blk_off[W + 1] - blk_off[W];
            const long int totW = 4 * bW;
            const size_t pan = panel_off[U * nblk + V];
            for (int rk = 0; rk < 2; ++rk) {
                C_DGEMM('n', 't', bU * bV, totW, v, 1.0, const_cast<double *>(Jk[rk] + pan * v), v, Tpack_k, v, 0.0,
                        Ppair_k, totW);
                C_DGEMM('n', 'n', bU * bV, totW, o, -1.0, const_cast<double *>(Tk_occ[rk] + pan * o), o, Ipack_k, totW,
                        1.0, Ppair_k, totW);
                for (int rj = 0; rj < 2; ++rj) {
                    const int slot = rj * 2 + rk;
                    scatter_pair_canon_g(Ppair_k, totW, 2 * rj * bW, bA, bB, bC, perm_id, W_kb[slot][wa_v],
                                         W_kb[slot][wb_v], false);
                }
            }
        };

        pack_ji_W(C);
        run_ji_8x(A, B, C, 0, 3, 0, true);
        run_ji_8x(B, A, C, 4, 1, 1, true);
        pack_ji_W(B);
        run_ji_8x(C, A, B, 2, 5, 3, true);
        run_ji_8x(A, C, B, 3, 0, 2, false);
        pack_ji_W(A);
        run_ji_8x(B, C, A, 1, 4, 4, false);
        run_ji_8x(C, B, A, 5, 2, 5, false);

        pack_jj_W(C);
        run_jj_4x(A, B, C, 4, 2, 0);
        run_jj_4x(B, A, C, 0, 5, 1);
        pack_jj_W(B);
        run_jj_4x(A, C, B, 2, 4, 2);
        run_jj_4x(C, A, B, 3, 1, 3);
        pack_jj_W(A);
        run_jj_4x(B, C, A, 5, 0, 4);
        run_jj_4x(C, B, A, 1, 3, 5);

        pack_jk_W(C);
        run_jk_4x(A, B, C, 1, 5, 0);
        run_jk_4x(B, A, C, 3, 2, 1);
        pack_jk_W(B);
        run_jk_4x(A, C, B, 5, 1, 2);
        run_jk_4x(C, A, B, 0, 4, 3);
        pack_jk_W(A);
        run_jk_4x(B, C, A, 2, 3, 4);
        run_jk_4x(C, B, A, 4, 0, 5);
    };

    auto process_grad_batch = [&](const std::vector<std::array<long int, 3>> &ijk_list,
                                  const std::vector<const double *> &J_ptrs) -> double {
        // Pair strict i > j > k entries by (i, j0, j1) for 2x2 (j,k)-batching (doubling r=k M & halving p=k Miabd RMWs!),
        // with 1x3 k-batches for remaining/unpaired ks; LPT-sorted descending by weight for zero tail imbalance!
        struct StrictPairGroup {
            long int i;
            int nj;
            long int js[2];
            std::vector<std::array<long int, 2>> common_k2;  // 2x2 (k0, k1) pairs shared by js[0] and js[1]
            std::vector<long int> rem_k[2];                  // remaining ks for js[0] and js[1] (1x3 batched)
            long int total_triples;
        };
        std::vector<std::vector<std::pair<long int, std::vector<long int>>>> strict_by_i(o);
        std::vector<std::array<long int, 3>> edge_ijk;
        for (const auto &t : ijk_list) {
            if (t[0] > t[1] && t[1] > t[2]) {
                auto &vec = strict_by_i[t[0]];
                if (vec.empty() || vec.back().first != t[1]) vec.push_back({t[1], {}});
                vec.back().second.push_back(t[2]);
            } else {
                edge_ijk.push_back(t);
            }
        }
        std::vector<StrictPairGroup> strict_groups;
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
                    StrictPairGroup g;
                    g.i = i;
                    g.nj = 2;
                    g.js[0] = j0;
                    g.js[1] = j1;
                    size_t cp = 0;
                    for (; cp + 1 < common.size(); cp += 2) {
                        g.common_k2.push_back({common[cp], common[cp + 1]});
                    }
                    if (cp < common.size()) {
                        rem0.push_back(common[cp]);
                        rem1.push_back(common[cp]);
                    }
                    g.rem_k[0] = std::move(rem0);
                    g.rem_k[1] = std::move(rem1);
                    g.total_triples = static_cast<long int>(4 * g.common_k2.size() + g.rem_k[0].size() + g.rem_k[1].size());
                    strict_groups.push_back(std::move(g));
                    jp += 2;
                } else {
                    StrictPairGroup g;
                    g.i = i;
                    g.nj = 1;
                    g.js[0] = j0;
                    g.js[1] = -1;
                    g.rem_k[0] = k0v;
                    g.total_triples = static_cast<long int>(k0v.size());
                    strict_groups.push_back(std::move(g));
                    jp += 1;
                }
            }
            if (jp < jlist.size()) {
                StrictPairGroup g;
                g.i = i;
                g.nj = 1;
                g.js[0] = jlist[jp].first;
                g.js[1] = -1;
                g.rem_k[0] = jlist[jp].second;
                g.total_triples = static_cast<long int>(jlist[jp].second.size());
                strict_groups.push_back(std::move(g));
            }
        }

        // Sort strict_groups descending by total_triples, then interleave groups across
        // orb_id inside coarse buckets of <=16 groups -> preserves LPT tail balance while
        // preventing all 64 threads from hammering the same (i, j0, j1) locks simultaneously!
        std::stable_sort(strict_groups.begin(), strict_groups.end(),
                         [](const StrictPairGroup &a, const StrictPairGroup &b) {
                             return a.total_triples > b.total_triples;
                         });

        struct GradTask {
            bool is_strict_abc;
            long int weight;
            long int i, j, k_or_gid, orb_id;
        };
        std::vector<GradTask> tasks;
        tasks.reserve(strict_groups.size() * nvorb + edge_ijk.size() * nvorb);
        std::vector<long int> strict_orbs, nonstrict_orbs;
        strict_orbs.reserve(nvorb);
        for (long int orb_id = 0; orb_id < nvorb; ++orb_id) {
            const long int A = vorbits[orb_id].A, B = vorbits[orb_id].B, C = vorbits[orb_id].C;
            if (A > B && B > C) {
                strict_orbs.push_back(orb_id);
            } else {
                nonstrict_orbs.push_back(orb_id);
            }
        }
        const long int ng = static_cast<long int>(strict_groups.size());
        constexpr long int kGroupBucket = 16;
        for (long int g0 = 0; g0 < ng; g0 += kGroupBucket) {
            const long int g1 = std::min<long int>(ng, g0 + kGroupBucket);
            for (long int orb_id : strict_orbs) {
                for (long int gid = g0; gid < g1; ++gid) {
                    tasks.push_back(GradTask{true, strict_groups[gid].total_triples * 6, strict_groups[gid].i,
                                             strict_groups[gid].js[0], gid, orb_id});
                }
            }
        }
        for (long int orb_id : strict_orbs) {
            for (const auto &t : edge_ijk) {
                tasks.push_back(GradTask{false, 3, t[0], t[1], t[2], orb_id});
            }
        }
        for (long int orb_id : nonstrict_orbs) {
            const long int A = vorbits[orb_id].A, B = vorbits[orb_id].B, C = vorbits[orb_id].C;
            const long int w = (A == B && B == C) ? 1 : 3;
            for (const auto &t : ijk_list) {
                tasks.push_back(GradTask{false, w, t[0], t[1], t[2], orb_id});
            }
        }
        const long int ntasks = static_cast<long int>(tasks.size());
        double batch_sum = 0.0;

        // Permutation table for vblks = {0:(ABC), 1:(BCA), 2:(CAB), 3:(CBA), 4:(ACB), 5:(BAC)}
        static constexpr int VBLK_PERM[6][6] = {
            {0, 1, 2, 3, 4, 5},  // s=0: (A,B,C)
            {1, 2, 0, 4, 5, 3},  // s=1: (B,C,A)
            {2, 0, 1, 5, 3, 4},  // s=2: (C,A,B)
            {3, 5, 4, 0, 2, 1},  // s=3: (C,B,A)
            {4, 3, 5, 1, 0, 2},  // s=4: (A,C,B)
            {5, 4, 3, 2, 1, 0},  // s=5: (B,A,C)
        };

        {
        ScopedBlasSingleThread blas_guard;
#pragma omp parallel num_threads(nthreads) reduction(+ : batch_sum)
        {
#ifdef USING_LAPACK_MKL
            mkl_set_num_threads_local(1);
#endif
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            // 2x2 / 1x3 Pass-1 canonical (al,bl,cl) buffers (4 * 6 * blk3 each = 2.53 MiB)
            std::vector<double> W_kb_stor(static_cast<size_t>(4 * 6) * blk3);
            std::vector<double> V_kb_stor(static_cast<size_t>(4 * 6) * blk3);
            double *W_kb[4][6];
            double *V_kb[4][6];
            for (int r = 0; r < 4; ++r) {
                for (int s = 0; s < 6; ++s) {
                    W_kb[r][s] = W_kb_stor.data() + static_cast<size_t>(r * 6 + s) * blk3;
                    V_kb[r][s] = V_kb_stor.data() + static_cast<size_t>(r * 6 + s) * blk3;
                }
            }
            // Per-s transposed unit-stride (xl,yl,zl) W/V buffers
            std::array<std::vector<double>, 6> Ws_buf, Vs_buf;
            for (int u = 0; u < 6; ++u) {
                Ws_buf[u].resize(blk3);
                Vs_buf[u].resize(blk3);
            }
            // Workspace & Pass-1/2 packing buffers (sized for 2x2: up to 8*Bv)
            std::vector<double> Ptmp_buf(blk3);
            std::vector<double> Tpack_buf(static_cast<size_t>(8 * Bv) * v);
            std::vector<double> Ipack_buf(static_cast<size_t>(o) * 8 * Bv);
            std::vector<double> Ppair_buf(8 * blk3);
            std::vector<double> XL2_abc_buf(blk3), XL2_acb_buf(blk3);
            std::vector<double> XMijam_abc_buf(blk3), XMijam_acb_buf(blk3), XMiabd_abc_buf(blk3);
            // Tiny L1-resident (bY*bZ) face transpose buffers for fused 6-ip Pass 2 (12 * 4.5 KiB = 54 KiB)
            std::array<std::vector<double>, 6> xl2_face_buf, xmij_face_buf;
            for (int ip = 0; ip < 6; ++ip) {
                xl2_face_buf[ip].resize(blk2);
                xmij_face_buf[ip].resize(blk2);
            }

            // Fused Pass-2 buffers: r=i (M<=192), r=j[2] (M<=144), r=k[3] (M<=96), p=i (K<=192), p=j[2] (K<=144), p=k[3] (K<=96)
            std::vector<double> XL2_acb_ri(static_cast<size_t>(8) * blk3);
            std::vector<double> XMijam_acb_ri(static_cast<size_t>(8) * blk3);
            std::array<std::vector<double>, 2> XL2_acb_rj, XMijam_acb_rj;
            for (int rj = 0; rj < 2; ++rj) {
                XL2_acb_rj[rj].resize(static_cast<size_t>(6) * blk3);
                XMijam_acb_rj[rj].resize(static_cast<size_t>(6) * blk3);
            }
            std::array<std::vector<double>, 3> XL2_acb_rk, XMijam_acb_rk;
            std::array<std::vector<double>, 3> XMiabd_pk, XL2_abc_pk;
            for (int rk = 0; rk < 3; ++rk) {
                XL2_acb_rk[rk].resize(static_cast<size_t>(4) * blk3);
                XMijam_acb_rk[rk].resize(static_cast<size_t>(4) * blk3);
                XMiabd_pk[rk].resize(static_cast<size_t>(4) * blk3);
                XL2_abc_pk[rk].resize(static_cast<size_t>(4) * blk3);
            }
            std::vector<double> XMiabd_pi(static_cast<size_t>(8) * blk3);
            std::vector<double> XL2_abc_pi(static_cast<size_t>(8) * blk3);
            std::array<std::vector<double>, 2> XMiabd_pj, XL2_abc_pj;
            for (int rj = 0; rj < 2; ++rj) {
                XMiabd_pj[rj].resize(static_cast<size_t>(6) * blk3);
                XL2_abc_pj[rj].resize(static_cast<size_t>(6) * blk3);
            }

            // Coalesced per-s flush buffers for r=i, r=j, and p=k (flushed ONCE after s=0..5 -> 6-12x fewer pq_locks!)
            std::array<std::vector<double>, 6> P2_ri_s, P3_ri_s, Mijab_ri_s;
            std::array<std::vector<double>, 6> P2_rj_s, P3_rj_s, Mijab_rj_s;
            std::array<std::vector<double>, 6> Z_pk_s;
            for (int s = 0; s < 6; ++s) {
                P2_ri_s[s].resize(static_cast<size_t>(8 * Bv) * v);
                P3_ri_s[s].resize(static_cast<size_t>(8 * Bv) * o);
                Mijab_ri_s[s].resize(static_cast<size_t>(8) * blk2);
                P2_rj_s[s].resize(static_cast<size_t>(6 * Bv) * v);
                P3_rj_s[s].resize(static_cast<size_t>(6 * Bv) * o);
                Mijab_rj_s[s].resize(static_cast<size_t>(6) * blk2);
                Z_pk_s[s].resize(static_cast<size_t>(3 * o) * blk2);
            }

            // Cross-k accumulators for an entire (i, j0[, j1], A, B, C) task (ZERO memset via beta=0.0 on first write!)
            std::array<std::vector<double>, 6> M_acc_i, Z_acc_i;
            std::array<std::array<std::vector<double>, 6>, 2> M_acc_j, Z_acc_j;
            std::array<std::vector<double>, 6> P2_ij_acc, P3_ij_acc, Mijab_ij_acc;
            for (int s = 0; s < 6; ++s) {
                M_acc_i[s].resize(blk2 * v);
                Z_acc_i[s].resize(static_cast<size_t>(o) * blk2);
                M_acc_j[0][s].resize(blk2 * v);
                M_acc_j[1][s].resize(blk2 * v);
                Z_acc_j[0][s].resize(static_cast<size_t>(o) * blk2);
                Z_acc_j[1][s].resize(static_cast<size_t>(o) * blk2);
                P2_ij_acc[s].resize(static_cast<size_t>(4 * Bv) * v);
                P3_ij_acc[s].resize(static_cast<size_t>(4 * Bv) * o);
                Mijab_ij_acc[s].resize(static_cast<size_t>(4) * blk2);
            }

            std::vector<double> Mijab_loc_buf(blk2);
            std::vector<double> P2_loc_buf(static_cast<size_t>(2 * Bv) * v);
            std::vector<double> Z_loc_buf(static_cast<size_t>(o) * blk2);
            std::vector<double> P3_loc_buf(static_cast<size_t>(2 * Bv) * o);
            std::vector<double> M_loc_buf(blk2 * v);

            double *Ptmp = Ptmp_buf.data();
            double *XL2_abc = XL2_abc_buf.data();
            double *XL2_acb = XL2_acb_buf.data();
            double *XMijam_abc = XMijam_abc_buf.data();
            double *XMijam_acb = XMijam_acb_buf.data();
            double *XMiabd_abc = XMiabd_abc_buf.data();
            double *Mijab_loc = Mijab_loc_buf.data();
            double *P2_loc = P2_loc_buf.data();
            double *Z_loc = Z_loc_buf.data();
            double *P3_loc = P3_loc_buf.data();
            double *M_loc = M_loc_buf.data();
            double *tl1_loc = tL1_thr[tid].data();
            double *gii_loc = gii_thr[tid].data();
            double *gaa_loc = gaa_thr[tid].data();

#pragma omp for schedule(dynamic, 1)
            for (long int tidx = 0; tidx < ntasks; ++tidx) {
                const GradTask &task = tasks[tidx];
                const long int i = task.i;
                const long int j = task.j;
                const long int orb_id = task.orb_id;
                const long int A = vorbits[orb_id].A;
                const long int B = vorbits[orb_id].B;
                const long int C = vorbits[orb_id].C;
                const double *Ji = J_ptrs[i];
                const double *Jj = J_ptrs[j];

                // =========================================================================
                // FAST PATH: strict i > j > k, A > B > C with 2x2 (j,k) + 1x3 k-batch,
                // fused single-pass 6-ip AVX2 Pass 2, stacked Z DGEMMs, coalesced pq_locks, ZERO memset!
                // =========================================================================
                if (task.is_strict_abc) {
                    const StrictPairGroup &grp = strict_groups[task.k_or_gid];
                    const long int a0 = blk_off[A], bA = blk_off[A + 1] - a0;
                    const long int b0 = blk_off[B], bB = blk_off[B + 1] - b0;
                    const long int c0 = blk_off[C], bC = blk_off[C + 1] - c0;
                    const double *t1i = t1_ov.data() + i * v;
                    const double *Fv_c = Fv.data() + c0;
                    const std::array<std::array<long int, 3>, 6> vblks = {{
                        {A, B, C}, {B, C, A}, {C, A, B}, {C, B, A}, {A, C, B}, {B, A, C}
                    }};

                    bool has_i = false;
                    bool has_j[2] = {false, false};
                    double loc_sum = 0.0;

                    // Helper: form canonical V_kb[slot][0..5] and divide W_kb & V_kb by D in ONE unit-stride SIMD pass
                    auto form_WV_slot = [&](int slot, long int j_occ, long int k_occ) {
                        const double Dijk = Fo[i] + Fo[j_occ] + Fo[k_occ];
                        const double *t1j = t1_ov.data() + j_occ * v;
                        const double *t1k = t1_ov.data() + k_occ * v;
                        const double *t1i_c = t1i + c0, *t1j_c = t1j + c0, *t1k_c = t1k + c0;
                        const double *I2_ij = I2_ijab.data() + (i * o + j_occ) * vv;
                        const double *I2_ji = I2_ijab.data() + (j_occ * o + i) * vv;
                        const double *I2_ik = I2_ijab.data() + (i * o + k_occ) * vv;
                        const double *I2_ki = I2_ijab.data() + (k_occ * o + i) * vv;
                        const double *I2_jk = I2_ijab.data() + (j_occ * o + k_occ) * vv;
                        const double *I2_kj = I2_ijab.data() + (k_occ * o + j_occ) * vv;
                        for (long int al = 0; al < bA; ++al) {
                            const long int a = a0 + al;
                            const double Dijkx = Dijk - Fv[a];
                            const double tai = t1i[a], taj = t1j[a], tak = t1k[a];
                            const double *i2jk_a = I2_jk + a * v + c0, *i2kj_a = I2_kj + a * v + c0;
                            const double *i2ik_a = I2_ik + a * v + c0, *i2ki_a = I2_ki + a * v + c0;
                            const double *i2ij_a = I2_ij + a * v + c0, *i2ji_a = I2_ji + a * v + c0;
                            for (long int bl = 0; bl < bB; ++bl) {
                                const long int b = b0 + bl;
                                const double Dijkxy = Dijkx - Fv[b];
                                const double tbi = t1i[b], tbj = t1j[b], tbk = t1k[b];
                                const double i2ij_ab = I2_ij[a * v + b], i2ij_ba = I2_ij[b * v + a];
                                const double i2ik_ab = I2_ik[a * v + b], i2ik_ba = I2_ik[b * v + a];
                                const double i2jk_ab = I2_jk[a * v + b], i2jk_ba = I2_jk[b * v + a];
                                const double *i2jk_b = I2_jk + b * v + c0, *i2kj_b = I2_kj + b * v + c0;
                                const double *i2ik_b = I2_ik + b * v + c0, *i2ki_b = I2_ki + b * v + c0;
                                const double *i2ij_b = I2_ij + b * v + c0, *i2ji_b = I2_ji + b * v + c0;
                                const long int off = (al * bB + bl) * bC;
                                double *w0 = W_kb[slot][0] + off, *v0 = V_kb[slot][0] + off;
                                double *w1 = W_kb[slot][1] + off, *v1 = V_kb[slot][1] + off;
                                double *w2 = W_kb[slot][2] + off, *v2 = V_kb[slot][2] + off;
                                double *w3 = W_kb[slot][3] + off, *v3 = V_kb[slot][3] + off;
                                double *w4 = W_kb[slot][4] + off, *v4 = V_kb[slot][4] + off;
                                double *w5 = W_kb[slot][5] + off, *v5 = V_kb[slot][5] + off;
#pragma omp simd
                                for (long int cl = 0; cl < bC; ++cl) {
                                    const double invD = 1.0 / (Dijkxy - Fv_c[cl]);
                                    const double tci = t1i_c[cl], tcj = t1j_c[cl], tck = t1k_c[cl];
                                    const double d0 = w0[cl], d1 = w1[cl], d2 = w2[cl];
                                    const double d3 = w3[cl], d4 = w4[cl], d5 = w5[cl];
                                    v0[cl] = (d0 + tai * i2jk_b[cl] + tbj * i2ik_a[cl] + tck * i2ij_ab) * invD;
                                    v1[cl] = (d1 + tbi * i2kj_a[cl] + tcj * i2ik_ba + tak * i2ij_b[cl]) * invD;
                                    v2[cl] = (d2 + tci * i2jk_ab + taj * i2ki_b[cl] + tbk * i2ji_a[cl]) * invD;
                                    v3[cl] = (d3 + tci * i2jk_ba + tbj * i2ki_a[cl] + tak * i2ji_b[cl]) * invD;
                                    v4[cl] = (d4 + tai * i2kj_b[cl] + tcj * i2ik_ab + tbk * i2ij_a[cl]) * invD;
                                    v5[cl] = (d5 + tbi * i2jk_a[cl] + taj * i2ik_b[cl] + tck * i2ij_ba) * invD;
                                    w0[cl] = d0 * invD;
                                    w1[cl] = d1 * invD;
                                    w2[cl] = d2 * invD;
                                    w3[cl] = d3 * invD;
                                    w4[cl] = d4 * invD;
                                    w5[cl] = d5 * invD;
                                }
                            }
                        }
                    };

                    // Unified Pass-2 engine for a batch of (nj_cur x nk_cur) triples already in W_kb/V_kb:
                    // Supports BOTH 2x2 (nj_cur=2, nk_cur=2, j_acc_off=0) AND 1x3 (nj_cur=1, nk_cur<=3, j_acc_off=0 or 1)!
                    auto run_pass2_tile = [&](int nj_cur, int nk_cur, const long int *js_cur, const long int *ks_cur,
                                              int j_acc_off) {
                        const int nslots = nj_cur * nk_cur;
                        for (int s = 0; s < 6; ++s) {
                            const long int X = vblks[s][0], Y = vblks[s][1], Z = vblks[s][2];
                            const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                            const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                            const long int z0 = blk_off[Z], bZ = blk_off[Z + 1] - z0;
                            const long int bXY = bX * bY;
                            const long int bXYZ = bXY * bZ;
                            const long int twoNslotsZ = 2 * nslots * bZ;
                            const long int twoNkZ = 2 * nk_cur * bZ;
                            const long int twoNjZ = 2 * nj_cur * bZ;
                            const double *Fv_z = Fv.data() + z0;

                            // Fused single-pass 6-ip Pass-2 elementwise kernel: loads W0..W5 & V0..V5 ONCE per (al,bl,cl)!
                            for (int rj = 0; rj < nj_cur; ++rj) {
                                const long int j_occ = js_cur[rj];
                                const int j_slot = j_acc_off + rj;
                                for (int rk = 0; rk < nk_cur; ++rk) {
                                    const int slot = rj * nk_cur + rk;
                                    const long int k_occ = ks_cur[rk];
                                    const double Dijk = Fo[i] + Fo[j_occ] + Fo[k_occ];
                                    const double *Wp[6], *Vp[6];
                                    if (s == 0) {
                                        for (int u = 0; u < 6; ++u) {
                                            Wp[u] = W_kb[slot][VBLK_PERM[0][u]];
                                            Vp[u] = V_kb[slot][VBLK_PERM[0][u]];
                                        }
                                    } else {
                                        for (int u = 0; u < 6; ++u) {
                                            transpose_abc_to_s(W_kb[slot][VBLK_PERM[s][u]], Ws_buf[u].data(), bA, bB, bC, s);
                                            transpose_abc_to_s(V_kb[slot][VBLK_PERM[s][u]], Vs_buf[u].data(), bA, bB, bC, s);
                                            Wp[u] = Ws_buf[u].data();
                                            Vp[u] = Vs_buf[u].data();
                                        }
                                    }

                                    const double *I2_qr[6] = {
                                        I2_ijab.data() + (j_occ * o + k_occ) * vv,  // ip=0: (i,j,k)
                                        I2_ijab.data() + (k_occ * o + i) * vv,      // ip=1: (j,k,i)
                                        I2_ijab.data() + (i * o + j_occ) * vv,      // ip=2: (k,i,j)
                                        I2_ijab.data() + (k_occ * o + j_occ) * vv,  // ip=3: (i,k,j)
                                        I2_ijab.data() + (i * o + k_occ) * vv,      // ip=4: (j,i,k)
                                        I2_ijab.data() + (j_occ * o + i) * vv,      // ip=5: (k,j,i)
                                    };
                                    const double *t1_r_z[6] = {
                                        t1_ov.data() + k_occ * v + z0,  // ip=0: r=k
                                        t1_ov.data() + i * v + z0,      // ip=1: r=i
                                        t1_ov.data() + j_occ * v + z0,  // ip=2: r=j
                                        t1_ov.data() + j_occ * v + z0,  // ip=3: r=j
                                        t1_ov.data() + k_occ * v + z0,  // ip=4: r=k
                                        t1_ov.data() + i * v + z0,      // ip=5: r=i
                                    };

                                    double *xl2_abc_d[6] = {
                                        XL2_abc_pi.data() + (2 * slot + 0) * bZ,
                                        XL2_abc_pj[rj].data() + (2 * rk + 0) * bZ,
                                        XL2_abc_pk[rk].data() + (2 * rj + 0) * bZ,
                                        XL2_abc_pi.data() + (2 * slot + 1) * bZ,
                                        XL2_abc_pj[rj].data() + (2 * rk + 1) * bZ,
                                        XL2_abc_pk[rk].data() + (2 * rj + 1) * bZ,
                                    };
                                    double *xmi_d[6] = {
                                        XMiabd_pi.data() + (2 * slot + 0) * bZ,
                                        XMiabd_pj[rj].data() + (2 * rk + 0) * bZ,
                                        XMiabd_pk[rk].data() + (2 * rj + 0) * bZ,
                                        XMiabd_pi.data() + (2 * slot + 1) * bZ,
                                        XMiabd_pj[rj].data() + (2 * rk + 1) * bZ,
                                        XMiabd_pk[rk].data() + (2 * rj + 1) * bZ,
                                    };
                                    const long int p_ld[6] = {twoNslotsZ, twoNkZ, twoNjZ, twoNslotsZ, twoNkZ, twoNjZ};

                                    double *xl2_acb_d[6] = {
                                        XL2_acb_rk[rk].data() + (2 * rj + 0) * bXYZ,
                                        XL2_acb_ri.data() + (2 * slot + 0) * bXYZ,
                                        XL2_acb_rj[rj].data() + (2 * rk + 0) * bXYZ,
                                        XL2_acb_rj[rj].data() + (2 * rk + 1) * bXYZ,
                                        XL2_acb_rk[rk].data() + (2 * rj + 1) * bXYZ,
                                        XL2_acb_ri.data() + (2 * slot + 1) * bXYZ,
                                    };
                                    double *xmij_acb_d[6] = {
                                        XMijam_acb_rk[rk].data() + (2 * rj + 0) * bXYZ,
                                        XMijam_acb_ri.data() + (2 * slot + 0) * bXYZ,
                                        XMijam_acb_rj[rj].data() + (2 * rk + 0) * bXYZ,
                                        XMijam_acb_rj[rj].data() + (2 * rk + 1) * bXYZ,
                                        XMijam_acb_rk[rk].data() + (2 * rj + 1) * bXYZ,
                                        XMijam_acb_ri.data() + (2 * slot + 1) * bXYZ,
                                    };
                                    double *mijab_d[6] = {
                                        Mijab_ij_acc[s].data() + (2 * j_slot + 0) * bXY,
                                        Mijab_ri_s[s].data() + (2 * slot + 0) * bXY,
                                        Mijab_rj_s[s].data() + (2 * rk + 0) * bXY,
                                        Mijab_rj_s[s].data() + (2 * rk + 1) * bXY,
                                        Mijab_ij_acc[s].data() + (2 * j_slot + 1) * bXY,
                                        Mijab_ri_s[s].data() + (2 * slot + 1) * bXY,
                                    };
                                    const bool mijab_acc_ij = (has_j[j_slot] || rk > 0);
                                    const bool mijab_acc_rj = (rj > 0);

                                    double gii_i = 0.0, gii_j = 0.0, gii_k = 0.0;
                                    const double *W0p = Wp[0], *W1p = Wp[1], *W2p = Wp[2];
                                    const double *W3p = Wp[3], *W4p = Wp[4], *W5p = Wp[5];
                                    const double *V0p = Vp[0], *V1p = Vp[1], *V2p = Vp[2];
                                    const double *V3p = Vp[3], *V4p = Vp[4], *V5p = Vp[5];
                                    const double *t1i_z = t1_r_z[1], *t1j_z = t1_r_z[2], *t1k_z = t1_r_z[0];

                                    for (long int al = 0; al < bX; ++al) {
                                        const long int a = x0 + al;
                                        const double Dijka = Dijk - Fv[a];
                                        double gaa_a = 0.0;
                                        double tl1_ia = 0.0, tl1_ja = 0.0, tl1_ka = 0.0;
                                        for (long int bl = 0; bl < bY; ++bl) {
                                            const long int b = y0 + bl;
                                            const double Dijkab = Dijka - Fv[b];
                                            const double *i2_0 = I2_qr[0] + b * v + z0;
                                            const double *i2_1 = I2_qr[1] + b * v + z0;
                                            const double *i2_2 = I2_qr[2] + b * v + z0;
                                            const double *i2_3 = I2_qr[3] + b * v + z0;
                                            const double *i2_4 = I2_qr[4] + b * v + z0;
                                            const double *i2_5 = I2_qr[5] + b * v + z0;
                                            const long int ab_row = al * bY + bl;
                                            const long int ab_off = ab_row * bZ;
                                            const double *w0r = W0p + ab_off, *w1r = W1p + ab_off, *w2r = W2p + ab_off;
                                            const double *w3r = W3p + ab_off, *w4r = W4p + ab_off, *w5r = W5p + ab_off;
                                            const double *v0r = V0p + ab_off, *v1r = V1p + ab_off, *v2r = V2p + ab_off;
                                            const double *v3r = V3p + ab_off, *v4r = V4p + ab_off, *v5r = V5p + ab_off;

                                            double *xl2_r0 = xl2_abc_d[0] + ab_row * p_ld[0];
                                            double *xl2_r1 = xl2_abc_d[1] + ab_row * p_ld[1];
                                            double *xl2_r2 = xl2_abc_d[2] + ab_row * p_ld[2];
                                            double *xl2_r3 = xl2_abc_d[3] + ab_row * p_ld[3];
                                            double *xl2_r4 = xl2_abc_d[4] + ab_row * p_ld[4];
                                            double *xl2_r5 = xl2_abc_d[5] + ab_row * p_ld[5];
                                            double *xmi_r0 = xmi_d[0] + ab_row * p_ld[0];
                                            double *xmi_r1 = xmi_d[1] + ab_row * p_ld[1];
                                            double *xmi_r2 = xmi_d[2] + ab_row * p_ld[2];
                                            double *xmi_r3 = xmi_d[3] + ab_row * p_ld[3];
                                            double *xmi_r4 = xmi_d[4] + ab_row * p_ld[4];
                                            double *xmi_r5 = xmi_d[5] + ab_row * p_ld[5];
                                            double *xf0 = xl2_face_buf[0].data() + bl * bZ;
                                            double *xf1 = xl2_face_buf[1].data() + bl * bZ;
                                            double *xf2 = xl2_face_buf[2].data() + bl * bZ;
                                            double *xf3 = xl2_face_buf[3].data() + bl * bZ;
                                            double *xf4 = xl2_face_buf[4].data() + bl * bZ;
                                            double *xf5 = xl2_face_buf[5].data() + bl * bZ;
                                            double *mf0 = xmij_face_buf[0].data() + bl * bZ;
                                            double *mf1 = xmij_face_buf[1].data() + bl * bZ;
                                            double *mf2 = xmij_face_buf[2].data() + bl * bZ;
                                            double *mf3 = xmij_face_buf[3].data() + bl * bZ;
                                            double *mf4 = xmij_face_buf[4].data() + bl * bZ;
                                            double *mf5 = xmij_face_buf[5].data() + bl * bZ;

                                            double mij0 = 0.0, mij1 = 0.0, mij2 = 0.0, mij3 = 0.0, mij4 = 0.0, mij5 = 0.0;
#pragma omp simd reduction(+ : loc_sum, gii_i, gii_j, gii_k, gaa_a, tl1_ia, tl1_ja, tl1_ka, mij0, mij1, mij2, mij3, mij4, mij5)
                                            for (long int cl = 0; cl < bZ; ++cl) {
                                                const double w0 = w0r[cl], w1 = w1r[cl], w2 = w2r[cl];
                                                const double w3 = w3r[cl], w4 = w4r[cl], w5 = w5r[cl];
                                                const double v0 = v0r[cl], v1 = v1r[cl], v2 = v2r[cl];
                                                const double v3 = v3r[cl], v4 = v4r[cl], v5 = v5r[cl];
                                                const double d_abc = Dijkab - Fv_z[cl];

                                                const double we = w0 + w1 + w2, wo = w3 + w4 + w5;
                                                const double m0 = w0 + v0, m1 = w1 + v1, m2 = w2 + v2;
                                                const double m3 = w3 + v3, m4 = w4 + v4, m5 = w5 + v5;
                                                const double me = m0 + m1 + m2, mo = m3 + m4 + m5;

                                                const double w_e_m_o = we - wo;
                                                const double xmi_be = me - 2.0 * mo, xmi_bo = mo - 2.0 * me;
                                                const double xmij_be = 2.0 * me - mo, xmij_bo = 2.0 * mo - me;
                                                const double xmab_be = we - 2.0 * wo, xmab_bo = wo - 2.0 * we;
                                                const double tci = t1i_z[cl], tcj = t1j_z[cl], tck = t1k_z[cl];

                                                // ip=0: (i,j,k), pm={0,1,2,3,4,5}
                                                {
                                                    loc_sum += (v0 - v3) * (3.0 * w0 + we) * d_abc;
                                                    const double xl1 = 3.0 * w0 + w_e_m_o - 2.0 * w3 - w4;
                                                    const double gt = v0 * xl1;
                                                    gii_i -= gt; gaa_a += gt;
                                                    tl1_ia += 0.5 * xl1 * i2_0[cl];
                                                    mij0 += (3.0 * w0 + xmab_be) * tck;
                                                    const double xl2 = 2.0 * m0 - m3 - m4;
                                                    xl2_r0[cl] = xl2; xf0[cl] = xl2;
                                                    mf0[cl] = xmij_be - 3.0 * m5;
                                                    xmi_r0[cl] = 3.0 * m0 + xmi_be;
                                                }
                                                // ip=1: (j,k,i), pm={2,0,1,4,5,3}
                                                {
                                                    loc_sum += (v2 - v4) * (3.0 * w2 + we) * d_abc;
                                                    const double xl1 = 3.0 * w2 + w_e_m_o - 2.0 * w4 - w5;
                                                    const double gt = v2 * xl1;
                                                    gii_j -= gt; gaa_a += gt;
                                                    tl1_ja += 0.5 * xl1 * i2_1[cl];
                                                    mij1 += (3.0 * w2 + xmab_be) * tci;
                                                    const double xl2 = 2.0 * m2 - m4 - m5;
                                                    xl2_r1[cl] = xl2; xf1[cl] = xl2;
                                                    mf1[cl] = xmij_be - 3.0 * m3;
                                                    xmi_r1[cl] = 3.0 * m2 + xmi_be;
                                                }
                                                // ip=2: (k,i,j), pm={1,2,0,5,3,4}
                                                {
                                                    loc_sum += (v1 - v5) * (3.0 * w1 + we) * d_abc;
                                                    const double xl1 = 3.0 * w1 + w_e_m_o - 2.0 * w5 - w3;
                                                    const double gt = v1 * xl1;
                                                    gii_k -= gt; gaa_a += gt;
                                                    tl1_ka += 0.5 * xl1 * i2_2[cl];
                                                    mij2 += (3.0 * w1 + xmab_be) * tcj;
                                                    const double xl2 = 2.0 * m1 - m5 - m3;
                                                    xl2_r2[cl] = xl2; xf2[cl] = xl2;
                                                    mf2[cl] = xmij_be - 3.0 * m4;
                                                    xmi_r2[cl] = 3.0 * m1 + xmi_be;
                                                }
                                                // ip=3: (i,k,j), pm={4,5,3,2,0,1}
                                                {
                                                    loc_sum += (v4 - v2) * (3.0 * w4 + wo) * d_abc;
                                                    const double xl1 = 3.0 * w4 - w_e_m_o - 2.0 * w2 - w0;
                                                    const double gt = v4 * xl1;
                                                    gii_i -= gt; gaa_a += gt;
                                                    tl1_ia += 0.5 * xl1 * i2_3[cl];
                                                    mij3 += (3.0 * w4 + xmab_bo) * tcj;
                                                    const double xl2 = 2.0 * m4 - m2 - m0;
                                                    xl2_r3[cl] = xl2; xf3[cl] = xl2;
                                                    mf3[cl] = xmij_bo - 3.0 * m1;
                                                    xmi_r3[cl] = 3.0 * m4 + xmi_bo;
                                                }
                                                // ip=4: (j,i,k), pm={5,3,4,1,2,0}
                                                {
                                                    loc_sum += (v5 - v1) * (3.0 * w5 + wo) * d_abc;
                                                    const double xl1 = 3.0 * w5 - w_e_m_o - 2.0 * w1 - w2;
                                                    const double gt = v5 * xl1;
                                                    gii_j -= gt; gaa_a += gt;
                                                    tl1_ja += 0.5 * xl1 * i2_4[cl];
                                                    mij4 += (3.0 * w5 + xmab_bo) * tck;
                                                    const double xl2 = 2.0 * m5 - m1 - m2;
                                                    xl2_r4[cl] = xl2; xf4[cl] = xl2;
                                                    mf4[cl] = xmij_bo - 3.0 * m0;
                                                    xmi_r4[cl] = 3.0 * m5 + xmi_bo;
                                                }
                                                // ip=5: (k,j,i), pm={3,4,5,0,1,2}
                                                {
                                                    loc_sum += (v3 - v0) * (3.0 * w3 + wo) * d_abc;
                                                    const double xl1 = 3.0 * w3 - w_e_m_o - 2.0 * w0 - w1;
                                                    const double gt = v3 * xl1;
                                                    gii_k -= gt; gaa_a += gt;
                                                    tl1_ka += 0.5 * xl1 * i2_5[cl];
                                                    mij5 += (3.0 * w3 + xmab_bo) * tci;
                                                    const double xl2 = 2.0 * m3 - m0 - m1;
                                                    xl2_r5[cl] = xl2; xf5[cl] = xl2;
                                                    mf5[cl] = xmij_bo - 3.0 * m2;
                                                    xmi_r5[cl] = 3.0 * m3 + xmi_bo;
                                                }
                                            }
                                            if (mijab_acc_ij) {
                                                mijab_d[0][ab_row] += mij0;
                                                mijab_d[4][ab_row] += mij4;
                                            } else {
                                                mijab_d[0][ab_row] = mij0;
                                                mijab_d[4][ab_row] = mij4;
                                            }
                                            mijab_d[1][ab_row] = mij1;
                                            mijab_d[5][ab_row] = mij5;
                                            if (mijab_acc_rj) {
                                                mijab_d[2][ab_row] += mij2;
                                                mijab_d[3][ab_row] += mij3;
                                            } else {
                                                mijab_d[2][ab_row] = mij2;
                                                mijab_d[3][ab_row] = mij3;
                                            }
                                        }
                                        // L1-local (bY x bZ) -> (bZ x bY) face transposes for all 6 ips
                                        for (int ip = 0; ip < 6; ++ip) {
                                            const double *xf = xl2_face_buf[ip].data();
                                            const double *mf = xmij_face_buf[ip].data();
                                            double *xl2_t = xl2_acb_d[ip] + al * bZ * bY;
                                            double *xmij_t = xmij_acb_d[ip] + al * bZ * bY;
                                            for (long int bl = 0; bl < bY; ++bl) {
                                                const double *s1 = xf + bl * bZ;
                                                const double *s2 = mf + bl * bZ;
                                                for (long int cl = 0; cl < bZ; ++cl) {
                                                    xl2_t[cl * bY + bl] = s1[cl];
                                                    xmij_t[cl * bY + bl] = s2[cl];
                                                }
                                            }
                                        }
                                        gaa_loc[a] += gaa_a;
                                        tl1_loc[i * v + a] += tl1_ia;
                                        tl1_loc[j_occ * v + a] += tl1_ja;
                                        tl1_loc[k_occ * v + a] += tl1_ka;
                                    }
                                    gii_loc[i] += gii_i;
                                    gii_loc[j_occ] += gii_j;
                                    gii_loc[k_occ] += gii_k;
                                }  // rk
                            }      // rj

                            // ---- Fused Pass-2 r-group DGEMMs (deferred flush after s=0..5 -> 6-12x fewer pq_locks!) ----
                            // (1) r = i: M = 2*nslots*bX <= 192 (8x reuse of J_i_ZY!)
                            {
                                const double *J_i_ZY = Ji + panel_off[Z * nblk + Y] * v;
                                const double *T_occ_i_ZY =
                                    T_occ_blk.data() + (static_cast<size_t>(i) * vv + panel_off[Z * nblk + Y]) * o;
                                C_DGEMM('n', 'n', 2 * nslots * bX, v, bZ * bY, 1.0, XL2_acb_ri.data(), bZ * bY,
                                        const_cast<double *>(J_i_ZY), v, 0.0, P2_ri_s[s].data(), v);
                                C_DGEMM('n', 'n', 2 * nslots * bX, o, bZ * bY, 1.0, XMijam_acb_ri.data(), bZ * bY,
                                        const_cast<double *>(T_occ_i_ZY), o, 0.0, P3_ri_s[s].data(), o);
                            }
                            // (2) r = js[rj]: M = 2*nk_cur*bX <= 144; both rj=0,1 sum directly into P2_rj_s[s]/P3_rj_s[s]!
                            for (int rj = 0; rj < nj_cur; ++rj) {
                                const long int j_occ = js_cur[rj];
                                const double beta_rj = (rj == 0) ? 0.0 : 1.0;
                                const double *J_j_ZY = J_ptrs[j_occ] + panel_off[Z * nblk + Y] * v;
                                const double *T_occ_j_ZY =
                                    T_occ_blk.data() + (static_cast<size_t>(j_occ) * vv + panel_off[Z * nblk + Y]) * o;
                                C_DGEMM('n', 'n', 2 * nk_cur * bX, v, bZ * bY, 1.0, XL2_acb_rj[rj].data(), bZ * bY,
                                        const_cast<double *>(J_j_ZY), v, beta_rj, P2_rj_s[s].data(), v);
                                C_DGEMM('n', 'n', 2 * nk_cur * bX, o, bZ * bY, 1.0, XMijam_acb_rj[rj].data(), bZ * bY,
                                        const_cast<double *>(T_occ_j_ZY), o, beta_rj, P3_rj_s[s].data(), o);
                            }
                            // (3) r = ks[rk]: M = 2*nj_cur*bX (96 in 2x2!), accumulates directly into P2_ij_acc[s]/P3_ij_acc[s] (ZERO locks!)
                            {
                                double *p2_dst = P2_ij_acc[s].data() + static_cast<size_t>(2 * j_acc_off * bX) * v;
                                double *p3_dst = P3_ij_acc[s].data() + static_cast<size_t>(2 * j_acc_off * bX) * o;
                                for (int rk = 0; rk < nk_cur; ++rk) {
                                    const long int k_occ = ks_cur[rk];
                                    const double beta_ij = (has_j[j_acc_off] || rk > 0) ? 1.0 : 0.0;
                                    const double *J_k_ZY = J_ptrs[k_occ] + panel_off[Z * nblk + Y] * v;
                                    const double *T_occ_k_ZY =
                                        T_occ_blk.data() + (static_cast<size_t>(k_occ) * vv + panel_off[Z * nblk + Y]) * o;
                                    C_DGEMM('n', 'n', 2 * nj_cur * bX, v, bZ * bY, 1.0, XL2_acb_rk[rk].data(), bZ * bY,
                                            const_cast<double *>(J_k_ZY), v, beta_ij, p2_dst, v);
                                    C_DGEMM('n', 'n', 2 * nj_cur * bX, o, bZ * bY, 1.0, XMijam_acb_rk[rk].data(),
                                            bZ * bY, const_cast<double *>(T_occ_k_ZY), o, beta_ij, p3_dst, o);
                                }
                            }

                            // ---- Fused Pass-2 p-group DGEMMs (stacked Z & M at K <= 192, ZERO memset!) ----
                            // (4) p = i: ONE Z DGEMM + ONE M DGEMM at K = 2*nslots*bZ <= 192!
                            {
                                const double beta_i = has_i ? 1.0 : 0.0;
                                for (int rj = 0; rj < nj_cur; ++rj) {
                                    const long int j_occ = js_cur[rj];
                                    for (int rk = 0; rk < nk_cur; ++rk) {
                                        const int slot = rj * nk_cur + rk;
                                        const long int k_occ = ks_cur[rk];
                                        const double *I_jk_p = I_jk.data() + (j_occ * o + k_occ) * ov + z0;
                                        const double *I_kj_p = I_jk.data() + (k_occ * o + j_occ) * ov + z0;
                                        for (long int l = 0; l < o; ++l) {
                                            std::memcpy(Ipack_buf.data() + l * twoNslotsZ + (2 * slot) * bZ,
                                                        I_jk_p + l * v, static_cast<size_t>(bZ) * sizeof(double));
                                            std::memcpy(Ipack_buf.data() + l * twoNslotsZ + (2 * slot + 1) * bZ,
                                                        I_kj_p + l * v, static_cast<size_t>(bZ) * sizeof(double));
                                        }
                                        const double *T_kj = T2_ijab.data() + (k_occ * o + j_occ) * vv + z0 * v;
                                        const double *T_jk = T2_ijab.data() + (j_occ * o + k_occ) * vv + z0 * v;
                                        std::memcpy(Tpack_buf.data() + static_cast<size_t>(2 * slot) * bZ * v, T_kj,
                                                    static_cast<size_t>(bZ) * v * sizeof(double));
                                        std::memcpy(Tpack_buf.data() + static_cast<size_t>(2 * slot + 1) * bZ * v, T_jk,
                                                    static_cast<size_t>(bZ) * v * sizeof(double));
                                    }
                                }
                                C_DGEMM('n', 't', o, bXY, twoNslotsZ, -1.0, Ipack_buf.data(), twoNslotsZ,
                                        XL2_abc_pi.data(), twoNslotsZ, beta_i, Z_acc_i[s].data(), bXY);
                                C_DGEMM('n', 'n', bXY, v, twoNslotsZ, 1.0, XMiabd_pi.data(), twoNslotsZ,
                                        Tpack_buf.data(), v, beta_i, M_acc_i[s].data(), v);
                            }
                            // (5) p = js[rj]: pack I & T ONCE, reuse for BOTH rj=0 and rj=1!
                            {
                                for (int rk = 0; rk < nk_cur; ++rk) {
                                    const long int k_occ = ks_cur[rk];
                                    const double *I_ki_p = I_jk.data() + (k_occ * o + i) * ov + z0;
                                    const double *I_ik_p = I_jk.data() + (i * o + k_occ) * ov + z0;
                                    for (long int l = 0; l < o; ++l) {
                                        std::memcpy(Ipack_buf.data() + l * twoNkZ + (2 * rk) * bZ, I_ki_p + l * v,
                                                    static_cast<size_t>(bZ) * sizeof(double));
                                        std::memcpy(Ipack_buf.data() + l * twoNkZ + (2 * rk + 1) * bZ, I_ik_p + l * v,
                                                    static_cast<size_t>(bZ) * sizeof(double));
                                    }
                                    const double *T_ik = T2_ijab.data() + (i * o + k_occ) * vv + z0 * v;
                                    const double *T_ki = T2_ijab.data() + (k_occ * o + i) * vv + z0 * v;
                                    std::memcpy(Tpack_buf.data() + static_cast<size_t>(2 * rk) * bZ * v, T_ik,
                                                static_cast<size_t>(bZ) * v * sizeof(double));
                                    std::memcpy(Tpack_buf.data() + static_cast<size_t>(2 * rk + 1) * bZ * v, T_ki,
                                                static_cast<size_t>(bZ) * v * sizeof(double));
                                }
                                for (int rj = 0; rj < nj_cur; ++rj) {
                                    const int j_slot = j_acc_off + rj;
                                    const double beta_j = has_j[j_slot] ? 1.0 : 0.0;
                                    C_DGEMM('n', 't', o, bXY, twoNkZ, -1.0, Ipack_buf.data(), twoNkZ,
                                            XL2_abc_pj[rj].data(), twoNkZ, beta_j, Z_acc_j[j_slot][s].data(), bXY);
                                    C_DGEMM('n', 'n', bXY, v, twoNkZ, 1.0, XMiabd_pj[rj].data(), twoNkZ,
                                            Tpack_buf.data(), v, beta_j, M_acc_j[j_slot][s].data(), v);
                                }
                            }
                            // (6) p = ks[rk]: pack I & T ONCE, run K=96 (2x2!) -> HALVES p=k Miabd RMWs & locks!
                            // Z_pk stored in Z_pk_s[s] and flushed ONCE after s=0..5 (6x fewer pq_locks!)
                            {
                                for (int rj = 0; rj < nj_cur; ++rj) {
                                    const long int j_occ = js_cur[rj];
                                    const double *I_ij_p = I_jk.data() + (i * o + j_occ) * ov + z0;
                                    const double *I_ji_p = I_jk.data() + (j_occ * o + i) * ov + z0;
                                    for (long int l = 0; l < o; ++l) {
                                        std::memcpy(Ipack_buf.data() + l * twoNjZ + (2 * rj) * bZ, I_ij_p + l * v,
                                                    static_cast<size_t>(bZ) * sizeof(double));
                                        std::memcpy(Ipack_buf.data() + l * twoNjZ + (2 * rj + 1) * bZ, I_ji_p + l * v,
                                                    static_cast<size_t>(bZ) * sizeof(double));
                                    }
                                    const double *T_ji = T2_ijab.data() + (j_occ * o + i) * vv + z0 * v;
                                    const double *T_ij = T2_ijab.data() + (i * o + j_occ) * vv + z0 * v;
                                    std::memcpy(Tpack_buf.data() + static_cast<size_t>(2 * rj) * bZ * v, T_ji,
                                                static_cast<size_t>(bZ) * v * sizeof(double));
                                    std::memcpy(Tpack_buf.data() + static_cast<size_t>(2 * rj + 1) * bZ * v, T_ij,
                                                static_cast<size_t>(bZ) * v * sizeof(double));
                                }
                                for (int rk = 0; rk < nk_cur; ++rk) {
                                    const long int k_occ = ks_cur[rk];
                                    double *z_pk_dst = Z_pk_s[s].data() + static_cast<size_t>(rk) * o * bXY;
                                    C_DGEMM('n', 't', o, bXY, twoNjZ, -1.0, Ipack_buf.data(), twoNjZ,
                                            XL2_abc_pk[rk].data(), twoNjZ, 0.0, z_pk_dst, bXY);
                                    C_DGEMM('n', 'n', bXY, v, twoNjZ, 1.0, XMiabd_pk[rk].data(), twoNjZ,
                                            Tpack_buf.data(), v, 0.0, M_loc, v);
                                    const size_t lock_id = (static_cast<size_t>(k_occ) * nblk + X) * nblk + Y;
                                    double *miabd_tile =
                                        Miabd_all.get() + (static_cast<size_t>(k_occ) * vv + panel_off[X * nblk + Y]) * v;
#ifdef _OPENMP
                                    omp_set_lock(&miabd_locks[lock_id]);
#endif
                                    C_DAXPY(static_cast<size_t>(bXY) * v, 1.0, M_loc, 1, miabd_tile, 1);
#ifdef _OPENMP
                                    omp_unset_lock(&miabd_locks[lock_id]);
#endif
                                }
                            }
                        }  // s

                        // Coalesced pq_locks flushes ONCE across ALL s = 0..5 (6-12x fewer locks!)
                        // Flush r = i -> (js[rj], ks[rk]) and (ks[rk], js[rj])
                        for (int rj = 0; rj < nj_cur; ++rj) {
                            const long int j_occ = js_cur[rj];
                            for (int rk = 0; rk < nk_cur; ++rk) {
                                const int slot = rj * nk_cur + rk;
                                const long int k_occ = ks_cur[rk];
                                const long int pqs[2] = {j_occ * o + k_occ, k_occ * o + j_occ};
                                for (int sl = 0; sl < 2; ++sl) {
                                    const int idx_s = 2 * slot + sl;
                                    const long int pq = pqs[sl];
#ifdef _OPENMP
                                    omp_set_lock(&pq_locks[pq]);
#endif
                                    double *mijab_pq = Mijab_d + static_cast<size_t>(pq) * vv;
                                    double *l2_pq = L2_d + static_cast<size_t>(pq) * vv;
                                    double *mijam_pq = Mijam_d + static_cast<size_t>(pq) * ov;
                                    for (int s = 0; s < 6; ++s) {
                                        const long int X = vblks[s][0], Y = vblks[s][1];
                                        const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                                        const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                                        const double *ml_s = Mijab_ri_s[s].data() + static_cast<size_t>(idx_s) * bX * bY;
                                        const double *p2_s = P2_ri_s[s].data() + static_cast<size_t>(idx_s) * bX * v;
                                        const double *p3_s = P3_ri_s[s].data() + static_cast<size_t>(idx_s) * bX * o;
                                        for (long int al = 0; al < bX; ++al) {
                                            const long int a = x0 + al;
                                            double *mijab_row = mijab_pq + a * v + y0;
                                            const double *ml_row = ml_s + al * bY;
                                            for (long int bl = 0; bl < bY; ++bl) mijab_row[bl] += ml_row[bl];
                                            C_DAXPY(v, 1.0, p2_s + al * v, 1, l2_pq + a * v, 1);
                                            double *mijam_row = mijam_pq + a * o;
                                            const double *p3_row = p3_s + al * o;
                                            for (long int m = 0; m < o; ++m) mijam_row[m] += p3_row[m];
                                        }
                                    }
#ifdef _OPENMP
                                    omp_unset_lock(&pq_locks[pq]);
#endif
                                }
                            }
                        }
                        // Flush r = j -> (ks[rk], i) and (i, ks[rk]) (combined across j0+j1 AND all 6 s!)
                        for (int rk = 0; rk < nk_cur; ++rk) {
                            const long int k_occ = ks_cur[rk];
                            const long int pqs[2] = {k_occ * o + i, i * o + k_occ};
                            for (int sl = 0; sl < 2; ++sl) {
                                const int idx_s = 2 * rk + sl;
                                const long int pq = pqs[sl];
#ifdef _OPENMP
                                omp_set_lock(&pq_locks[pq]);
#endif
                                double *mijab_pq = Mijab_d + static_cast<size_t>(pq) * vv;
                                double *l2_pq = L2_d + static_cast<size_t>(pq) * vv;
                                double *mijam_pq = Mijam_d + static_cast<size_t>(pq) * ov;
                                for (int s = 0; s < 6; ++s) {
                                    const long int X = vblks[s][0], Y = vblks[s][1];
                                    const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                                    const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                                    const double *ml_s = Mijab_rj_s[s].data() + static_cast<size_t>(idx_s) * bX * bY;
                                    const double *p2_s = P2_rj_s[s].data() + static_cast<size_t>(idx_s) * bX * v;
                                    const double *p3_s = P3_rj_s[s].data() + static_cast<size_t>(idx_s) * bX * o;
                                    for (long int al = 0; al < bX; ++al) {
                                        const long int a = x0 + al;
                                        double *mijab_row = mijab_pq + a * v + y0;
                                        const double *ml_row = ml_s + al * bY;
                                        for (long int bl = 0; bl < bY; ++bl) mijab_row[bl] += ml_row[bl];
                                        C_DAXPY(v, 1.0, p2_s + al * v, 1, l2_pq + a * v, 1);
                                        double *mijam_row = mijam_pq + a * o;
                                        const double *p3_row = p3_s + al * o;
                                        for (long int m = 0; m < o; ++m) mijam_row[m] += p3_row[m];
                                    }
                                }
#ifdef _OPENMP
                                omp_unset_lock(&pq_locks[pq]);
#endif
                            }
                        }
                        // Flush p = k Z_pk_s ONCE per (k, l) across ALL 6 s!
                        for (int rk = 0; rk < nk_cur; ++rk) {
                            const long int k_occ = ks_cur[rk];
                            for (long int l = 0; l < o; ++l) {
                                const long int pl = k_occ * o + l;
#ifdef _OPENMP
                                omp_set_lock(&pq_locks[pl]);
#endif
                                double *l2_pl = L2_d + static_cast<size_t>(pl) * vv;
                                for (int s = 0; s < 6; ++s) {
                                    const long int X = vblks[s][0], Y = vblks[s][1];
                                    const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                                    const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                                    const double *z_l = Z_pk_s[s].data() + (static_cast<size_t>(rk) * o + l) * bX * bY;
                                    for (long int al = 0; al < bX; ++al) {
                                        double *l2_row = l2_pl + (x0 + al) * v + y0;
                                        const double *z_row = z_l + al * bY;
                                        for (long int bl = 0; bl < bY; ++bl) l2_row[bl] += z_row[bl];
                                    }
                                }
#ifdef _OPENMP
                                omp_unset_lock(&pq_locks[pl]);
#endif
                            }
                        }

                        has_i = true;
                        for (int rj = 0; rj < nj_cur; ++rj) has_j[j_acc_off + rj] = true;
                    };

                    // (A) Process all 2x2 (j0, j1) x (k0, k1) tiles first
                    for (const auto &kp : grp.common_k2) {
                        const long int ks2[2] = {kp[0], kp[1]};
                        compute_W6_jk2x2_grad(i, grp.js, ks2, Ji, J_ptrs, A, B, C, W_kb, Tpack_buf.data(),
                                              Ipack_buf.data(), Ppair_buf.data());
                        for (int rj = 0; rj < 2; ++rj) {
                            for (int rk = 0; rk < 2; ++rk) {
                                form_WV_slot(rj * 2 + rk, grp.js[rj], ks2[rk]);
                            }
                        }
                        run_pass2_tile(2, 2, grp.js, ks2, 0);
                    }

                    // (B) Process remaining / unpaired ks in 1x3 k-batches for each j in grp
                    for (int j_idx = 0; j_idx < grp.nj; ++j_idx) {
                        const auto &rks = grp.rem_k[j_idx];
                        const long int j_occ = grp.js[j_idx];
                        const double *Jj_occ = J_ptrs[j_occ];
                        const long int nk_rem = static_cast<long int>(rks.size());
                        for (long int k0 = 0; k0 < nk_rem; k0 += 3) {
                            const int nk = static_cast<int>(std::min<long int>(3, nk_rem - k0));
                            const long int *kptr = &rks[k0];
                            compute_W6_kbatch_grad(i, j_occ, kptr, nk, Ji, Jj_occ, J_ptrs, A, B, C, W_kb,
                                                   Tpack_buf.data(), Ipack_buf.data(), Ppair_buf.data());
                            for (int rk = 0; rk < nk; ++rk) {
                                form_WV_slot(rk, j_occ, kptr[rk]);
                            }
                            run_pass2_tile(1, nk, &j_occ, kptr, j_idx);
                        }
                    }

                    // ---- Flush cross-k accumulators ONCE per (i, j0[, j1], A, B, C) task! ----
                    for (int j_idx = 0; j_idx < grp.nj; ++j_idx) {
                        if (!has_j[j_idx]) continue;
                        const long int j_occ = grp.js[j_idx];
                        const long int pqs_ij[2] = {i * o + j_occ, j_occ * o + i};
                        for (int sl = 0; sl < 2; ++sl) {
                            const long int pq = pqs_ij[sl];
                            const int row_sl = 2 * j_idx + sl;
#ifdef _OPENMP
                            omp_set_lock(&pq_locks[pq]);
#endif
                            double *mijab_pq = Mijab_d + static_cast<size_t>(pq) * vv;
                            double *l2_pq = L2_d + static_cast<size_t>(pq) * vv;
                            double *mijam_pq = Mijam_d + static_cast<size_t>(pq) * ov;
                            for (int s = 0; s < 6; ++s) {
                                const long int X = vblks[s][0], Y = vblks[s][1];
                                const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                                const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                                const double *mijab_s = Mijab_ij_acc[s].data() + static_cast<size_t>(row_sl) * bX * bY;
                                const double *p2_s = P2_ij_acc[s].data() + static_cast<size_t>(row_sl) * bX * v;
                                const double *p3_s = P3_ij_acc[s].data() + static_cast<size_t>(row_sl) * bX * o;
                                for (long int al = 0; al < bX; ++al) {
                                    const long int a = x0 + al;
                                    double *mijab_row = mijab_pq + a * v + y0;
                                    const double *ml_row = mijab_s + al * bY;
                                    for (long int bl = 0; bl < bY; ++bl) mijab_row[bl] += ml_row[bl];
                                    C_DAXPY(v, 1.0, p2_s + al * v, 1, l2_pq + a * v, 1);
                                    double *mijam_row = mijam_pq + a * o;
                                    const double *p3_row = p3_s + al * o;
                                    for (long int m = 0; m < o; ++m) mijam_row[m] += p3_row[m];
                                }
                            }
#ifdef _OPENMP
                            omp_unset_lock(&pq_locks[pq]);
#endif
                        }
                    }

                    // Flush Z_acc_i and Z_acc_j[0..nj-1] under (1 + nj)*o locks!
                    auto flush_Z_acc = [&](long int p_occ, const std::array<std::vector<double>, 6> &Z_acc) {
                        for (long int l = 0; l < o; ++l) {
                            const long int pl = p_occ * o + l;
#ifdef _OPENMP
                            omp_set_lock(&pq_locks[pl]);
#endif
                            double *l2_pl = L2_d + static_cast<size_t>(pl) * vv;
                            for (int s = 0; s < 6; ++s) {
                                const long int X = vblks[s][0], Y = vblks[s][1];
                                const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                                const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                                const double *z_l = Z_acc[s].data() + l * bX * bY;
                                for (long int al = 0; al < bX; ++al) {
                                    double *l2_row = l2_pl + (x0 + al) * v + y0;
                                    const double *z_row = z_l + al * bY;
                                    for (long int bl = 0; bl < bY; ++bl) l2_row[bl] += z_row[bl];
                                }
                            }
#ifdef _OPENMP
                            omp_unset_lock(&pq_locks[pl]);
#endif
                        }
                    };
                    if (has_i) flush_Z_acc(i, Z_acc_i);
                    for (int j_idx = 0; j_idx < grp.nj; ++j_idx) {
                        if (has_j[j_idx]) flush_Z_acc(grp.js[j_idx], Z_acc_j[j_idx]);
                    }

                    // Flush M_acc_i and M_acc_j[0..nj-1] to Miabd_all (ONLY 6*(1+nj) locks & RMWs for ALL (j,k)!)
                    auto flush_M_acc = [&](long int p_occ, const std::array<std::vector<double>, 6> &M_acc) {
                        for (int s = 0; s < 6; ++s) {
                            const long int X = vblks[s][0], Y = vblks[s][1];
                            const long int bX = blk_off[X + 1] - blk_off[X];
                            const long int bY = blk_off[Y + 1] - blk_off[Y];
                            const size_t n_tile = static_cast<size_t>(bX * bY) * v;
                            const size_t lock_p = (static_cast<size_t>(p_occ) * nblk + X) * nblk + Y;
                            double *miabd_p =
                                Miabd_all.get() + (static_cast<size_t>(p_occ) * vv + panel_off[X * nblk + Y]) * v;
#ifdef _OPENMP
                            omp_set_lock(&miabd_locks[lock_p]);
#endif
                            C_DAXPY(n_tile, 1.0, M_acc[s].data(), 1, miabd_p, 1);
#ifdef _OPENMP
                            omp_unset_lock(&miabd_locks[lock_p]);
#endif
                        }
                    };
                    if (has_i) flush_M_acc(i, M_acc_i);
                    for (int j_idx = 0; j_idx < grp.nj; ++j_idx) {
                        if (has_j[j_idx]) flush_M_acc(grp.js[j_idx], M_acc_j[j_idx]);
                    }

                    batch_sum += loc_sum;
                    continue;
                }

                // =========================================================================
                // BOUNDARY / EDGE PATH: i==j, j==k, A==B, B==C, or A==B==C
                // =========================================================================
                const long int k = task.k_or_gid;
                const double *Jk = J_ptrs[k];
                const double Dijk = Fo[i] + Fo[j] + Fo[k];

                std::array<std::array<long int, 3>, 6> vblks;
                int n_vblk = 0;
                if (A > B && B > C) {
                    vblks[0] = {A, B, C};
                    vblks[1] = {B, C, A};
                    vblks[2] = {C, A, B};
                    vblks[3] = {C, B, A};
                    vblks[4] = {A, C, B};
                    vblks[5] = {B, A, C};
                    n_vblk = 6;
                } else if (A == B && B > C) {
                    vblks[0] = {A, A, C};
                    vblks[1] = {A, C, A};
                    vblks[2] = {C, A, A};
                    n_vblk = 3;
                } else if (A > B && B == C) {
                    vblks[0] = {A, B, B};
                    vblks[1] = {B, B, A};
                    vblks[2] = {B, A, B};
                    n_vblk = 3;
                } else {
                    vblks[0] = {A, A, A};
                    n_vblk = 1;
                }

                auto find_vblk = [&](long int X, long int Y, long int Z) -> int {
                    for (int s = 0; s < n_vblk; ++s) {
                        if (vblks[s][0] == X && vblks[s][1] == Y && vblks[s][2] == Z) return s;
                    }
                    return 0;
                };

                std::array<bool, 6> computed = {false, false, false, false, false, false};
                for (int s = 0; s < n_vblk; ++s) {
                    const long int X = vblks[s][0], Y = vblks[s][1], Z = vblks[s][2];
                    if (i == j && X < Y) continue;
                    if (j == k && Y < Z) continue;
                    compute_W_block(i, j, k, Ji, Jj, Jk, X, Y, Z, W_kb[0][s], Ptmp);
                    computed[s] = true;
                }
                for (int s = 0; s < n_vblk; ++s) {
                    if (computed[s]) continue;
                    const long int X = vblks[s][0], Y = vblks[s][1], Z = vblks[s][2];
                    const long int bX = blk_off[X + 1] - blk_off[X];
                    const long int bY = blk_off[Y + 1] - blk_off[Y];
                    const long int bZ = blk_off[Z + 1] - blk_off[Z];
                    double *dst = W_kb[0][s];
                    if (i == j && X < Y) {
                        const double *src = W_kb[0][find_vblk(Y, X, Z)];
                        for (long int xl = 0; xl < bX; ++xl) {
                            for (long int yl = 0; yl < bY; ++yl) {
                                std::memcpy(dst + (xl * bY + yl) * bZ, src + (yl * bX + xl) * bZ, bZ * sizeof(double));
                            }
                        }
                    } else if (j == k && Y < Z) {
                        const double *src = W_kb[0][find_vblk(X, Z, Y)];
                        for (long int xl = 0; xl < bX; ++xl) {
                            for (long int yl = 0; yl < bY; ++yl) {
                                for (long int zl = 0; zl < bZ; ++zl) {
                                    dst[(xl * bY + yl) * bZ + zl] = src[(xl * bZ + zl) * bY + yl];
                                }
                            }
                        }
                    }
                    computed[s] = true;
                }

                const double *t1i = t1_ov.data() + i * v;
                const double *t1j = t1_ov.data() + j * v;
                const double *t1k = t1_ov.data() + k * v;
                const double *I2_ij = I2_ijab.data() + (i * o + j) * vv;
                const double *I2_ik = I2_ijab.data() + (i * o + k) * vv;
                const double *I2_jk = I2_ijab.data() + (j * o + k) * vv;

                for (int s = 0; s < n_vblk; ++s) {
                    const long int X = vblks[s][0], Y = vblks[s][1], Z = vblks[s][2];
                    const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                    const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                    const long int z0 = blk_off[Z], bZ = blk_off[Z + 1] - z0;
                    double *wb = W_kb[0][s];
                    double *vb = V_kb[0][s];
                    const double *t1k_z = t1k + z0;
                    const double *Fv_z = Fv.data() + z0;
                    for (long int xl = 0; xl < bX; ++xl) {
                        const long int x = x0 + xl;
                        const double Dijkx = Dijk - Fv[x];
                        const double tix = t1i[x];
                        const double *i2ik_x = I2_ik + x * v + z0;
                        for (long int yl = 0; yl < bY; ++yl) {
                            const long int y = y0 + yl;
                            const double Dijkxy = Dijkx - Fv[y];
                            const double tjy = t1j[y];
                            const double i2ij_xy = I2_ij[x * v + y];
                            const double *i2jk_y = I2_jk + y * v + z0;
                            double *w_xy = wb + (xl * bY + yl) * bZ;
                            double *v_xy = vb + (xl * bY + yl) * bZ;
                            for (long int zl = 0; zl < bZ; ++zl) {
                                const double invD = 1.0 / (Dijkxy - Fv_z[zl]);
                                const double wv = w_xy[zl];
                                const double vv_val = wv + tix * i2jk_y[zl] + tjy * i2ik_x[zl] + t1k_z[zl] * i2ij_xy;
                                w_xy[zl] = wv * invD;
                                v_xy[zl] = vv_val * invD;
                            }
                        }
                    }
                }

                std::array<std::array<long int, 3>, 6> iperms = {{
                    {i, j, k}, {j, k, i}, {k, i, j}, {i, k, j}, {j, i, k}, {k, j, i}
                }};
                const int n_iperm = (i > j && j > k) ? 6 : 3;

                double loc_sum = 0.0;

                for (int s = 0; s < n_vblk; ++s) {
                    const long int X = vblks[s][0], Y = vblks[s][1], Z = vblks[s][2];
                    const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                    const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                    const long int z0 = blk_off[Z], bZ = blk_off[Z + 1] - z0;

                    const int s0 = find_vblk(X, Y, Z);
                    const int s1 = find_vblk(Y, Z, X);
                    const int s2 = find_vblk(Z, X, Y);
                    const int s3 = find_vblk(Z, Y, X);
                    const int s4 = find_vblk(X, Z, Y);
                    const int s5 = find_vblk(Y, X, Z);

                    const double *W0p = W_kb[0][s0], *V0p = V_kb[0][s0];
                    const double *W1p = W_kb[0][s1], *V1p = V_kb[0][s1];
                    const double *W2p = W_kb[0][s2], *V2p = V_kb[0][s2];
                    const double *W3p = W_kb[0][s3], *V3p = V_kb[0][s3];
                    const double *W4p = W_kb[0][s4], *V4p = V_kb[0][s4];
                    const double *W5p = W_kb[0][s5], *V5p = V_kb[0][s5];
                    const double *Fv_z = Fv.data() + z0;

                    for (int ip = 0; ip < n_iperm; ++ip) {
                        const long int p = iperms[ip][0];
                        const long int q = iperms[ip][1];
                        const long int r = iperms[ip][2];
                        const int *pm = P_MAP[ip];

                        const double *I2_qr = I2_ijab.data() + (q * o + r) * vv;
                        const double *t1_r_z = t1_ov.data() + r * v + z0;
                        const double *I_qr = I_jk.data() + (q * o + r) * ov;
                        const double *J_r_ZY = J_ptrs[r] + panel_off[Z * nblk + Y] * v;
                        const double *T_occ_r_ZY =
                            T_occ_blk.data() + (static_cast<size_t>(r) * vv + panel_off[Z * nblk + Y]) * o;
                        const double *T_rq_Z = T2_ijab.data() + (r * o + q) * vv + z0 * v;

                        std::memset(Mijab_loc, 0, static_cast<size_t>(bX) * bY * sizeof(double));
                        double gii_add = 0.0;

                        for (long int al = 0; al < bX; ++al) {
                            const long int a = x0 + al;
                            const double Dijka = Dijk - Fv[a];
                            double gaa_a = 0.0;
                            double tl1_pa = 0.0;
                            for (long int bl = 0; bl < bY; ++bl) {
                                const long int b = y0 + bl;
                                const double Dijkab = Dijka - Fv[b];
                                const double *i2qr_b = I2_qr + b * v + z0;
                                double mijab_ab = 0.0;
                                const long int ab_off = (al * bY + bl) * bZ;
                                for (long int cl = 0; cl < bZ; ++cl) {
                                    const long int idx0 = ab_off + cl;
                                    const long int idx1 = (bl * bZ + cl) * bX + al;
                                    const long int idx2 = (cl * bX + al) * bY + bl;
                                    const long int idx3 = (cl * bY + bl) * bX + al;
                                    const long int idx4 = (al * bZ + cl) * bY + bl;
                                    const long int idx5 = (bl * bX + al) * bZ + cl;

                                    const double wc[6] = {W0p[idx0], W1p[idx1], W2p[idx2], W3p[idx3], W4p[idx4], W5p[idx5]};
                                    const double vc[6] = {V0p[idx0], V1p[idx1], V2p[idx2], V3p[idx3], V4p[idx4], V5p[idx5]};

                                    const double w0 = wc[pm[0]], w1 = wc[pm[1]], w2 = wc[pm[2]];
                                    const double w3 = wc[pm[3]], w4 = wc[pm[4]], w5 = wc[pm[5]];
                                    const double v0 = vc[pm[0]], v3 = vc[pm[3]];

                                    loc_sum += (v0 - v3) * (4.0 * w0 + w1 + w2) * (Dijkab - Fv_z[cl]);

                                    const double x_l1 = 4.0 * w0 + w1 + w2 - 3.0 * w3 - 2.0 * w4 - w5;
                                    const double g_term = v0 * x_l1;
                                    gii_add -= g_term;
                                    gaa_a += g_term;
                                    tl1_pa += 0.5 * x_l1 * i2qr_b[cl];

                                    const double x_mijab = 4.0 * w0 + w1 + w2 - 2.0 * (w3 + w4 + w5);
                                    mijab_ab += x_mijab * t1_r_z[cl];

                                    const double m0 = w0 + v0;
                                    const double m1 = w1 + vc[pm[1]];
                                    const double m2 = w2 + vc[pm[2]];
                                    const double m3 = w3 + v3;
                                    const double m4 = w4 + vc[pm[4]];
                                    const double m5 = w5 + vc[pm[5]];

                                    const double x_l2 = 2.0 * m0 - m3 - m4;
                                    XL2_abc[idx0] = x_l2;
                                    XL2_acb[idx4] = x_l2;
                                    XMijam_acb[idx4] = 2.0 * (m0 + m1 + m2) - m3 - m4 - 4.0 * m5;
                                    XMiabd_abc[idx0] = 4.0 * m0 + m1 + m2 - 2.0 * (m3 + m4 + m5);
                                }
                                Mijab_loc[al * bY + bl] = mijab_ab;
                            }
                            gaa_loc[a] += gaa_a;
                            tl1_loc[p * v + a] += tl1_pa;
                        }
                        gii_loc[p] += gii_add;

                        C_DGEMM('n', 'n', bX, v, bZ * bY, 1.0, XL2_acb, bZ * bY, const_cast<double *>(J_r_ZY), v, 0.0,
                                P2_loc, v);
                        C_DGEMM('n', 't', o, bX * bY, bZ, -1.0, const_cast<double *>(I_qr + z0), v, XL2_abc, bZ, 0.0,
                                Z_loc, bX * bY);
                        C_DGEMM('n', 'n', bX, o, bZ * bY, 1.0, XMijam_acb, bZ * bY, const_cast<double *>(T_occ_r_ZY), o,
                                0.0, P3_loc, o);
                        C_DGEMM('n', 'n', bX * bY, v, bZ, 1.0, XMiabd_abc, bZ, const_cast<double *>(T_rq_Z), v, 0.0,
                                M_loc, v);

                        const long int pq = p * o + q;
#ifdef _OPENMP
                        omp_set_lock(&pq_locks[pq]);
#endif
                        {
                            double *mijab_pq = Mijab_d + static_cast<size_t>(pq) * vv;
                            double *l2_pq = L2_d + static_cast<size_t>(pq) * vv;
                            double *mijam_pq = Mijam_d + static_cast<size_t>(pq) * ov;
                            for (long int al = 0; al < bX; ++al) {
                                const long int a = x0 + al;
                                double *mijab_row = mijab_pq + a * v + y0;
                                const double *ml_row = Mijab_loc + al * bY;
                                for (long int bl = 0; bl < bY; ++bl) mijab_row[bl] += ml_row[bl];
                                C_DAXPY(v, 1.0, P2_loc + al * v, 1, l2_pq + a * v, 1);
                                double *mijam_row = mijam_pq + a * o;
                                const double *p3_row = P3_loc + al * o;
                                for (long int m = 0; m < o; ++m) mijam_row[m] += p3_row[m];
                            }
                        }
#ifdef _OPENMP
                        omp_unset_lock(&pq_locks[pq]);
#endif

                        for (long int l = 0; l < o; ++l) {
                            const long int pl = p * o + l;
#ifdef _OPENMP
                            omp_set_lock(&pq_locks[pl]);
#endif
                            double *l2_pl = L2_d + static_cast<size_t>(pl) * vv;
                            const double *z_l = Z_loc + l * bX * bY;
                            for (long int al = 0; al < bX; ++al) {
                                double *l2_row = l2_pl + (x0 + al) * v + y0;
                                const double *z_row = z_l + al * bY;
                                for (long int bl = 0; bl < bY; ++bl) l2_row[bl] += z_row[bl];
                            }
#ifdef _OPENMP
                            omp_unset_lock(&pq_locks[pl]);
#endif
                        }

                        const size_t lock_id = (static_cast<size_t>(p) * nblk + X) * nblk + Y;
                        double *miabd_tile =
                            Miabd_all.get() + (static_cast<size_t>(p) * vv + panel_off[X * nblk + Y]) * v;
#ifdef _OPENMP
                        omp_set_lock(&miabd_locks[lock_id]);
#endif
                        C_DAXPY(static_cast<size_t>(bX) * bY * v, 1.0, M_loc, 1, miabd_tile, 1);
#ifdef _OPENMP
                        omp_unset_lock(&miabd_locks[lock_id]);
#endif
                    }  // ip
                }      // s

                batch_sum += loc_sum;
            }
#ifdef USING_LAPACK_MKL
            mkl_set_num_threads_local(0);
#endif
        }
        }
        return batch_sum;
    };

    double sum = 0.0;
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
        sum = process_grad_batch(ijk_list, J_ptrs);
    } else {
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
                    sum += process_grad_batch(ijk_list, J_ptrs);
                }
            }
        }
    }

#ifdef _OPENMP
    for (long int idx = 0; idx < oo; ++idx) omp_destroy_lock(&pq_locks[idx]);
    for (size_t idx = 0; idx < miabd_locks.size(); ++idx) omp_destroy_lock(&miabd_locks[idx]);
#endif

    // Reduce thread-local tL1, G1c_ii, G1c_aa
    double *tl1_d = tL1->data();
    for (int t = 0; t < nthreads; ++t) {
        for (long int idx = 0; idx < ov; ++idx) tl1_d[idx] += tL1_thr[t][idx];
        for (long int i = 0; i < o; ++i) G1c_ii->add(i, gii_thr[t][i]);
        for (long int a = 0; a < v; ++a) G1c_aa->add(a, gaa_thr[t][a]);
    }

    // Unpack block-panel Miabd_all[i]: keep in RAM (Miabd_cache_) when <= 30% of memory,
    // else stream sequentially to PSIF_DFOCC_MIABC on disk for scalability.
    const size_t miabd_bytes = static_cast<size_t>(o) * vvv * sizeof(double);
    const bool keep_miabd_incore =
        (miabd_bytes > 0 && miabd_bytes <= static_cast<size_t>(0.30 * static_cast<double>(total_mem)));
    if (keep_miabd_incore) {
        Miabd_cache_size_ = static_cast<size_t>(o) * vvv;
        Miabd_cache_.reset(new double[Miabd_cache_size_]);
#pragma omp parallel for schedule(static, 262144)
        for (size_t idx = 0; idx < Miabd_cache_size_; ++idx) Miabd_cache_[idx] = 0.0;
        for (long int i = 0; i < o; ++i) {
            const double *src_i = Miabd_all.get() + static_cast<size_t>(i) * vvv;
            double *dst_i = Miabd_cache_.get() + static_cast<size_t>(i) * vvv;
#pragma omp parallel for schedule(static)
            for (long int X = 0; X < nblk; ++X) {
                const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                for (long int Y = 0; Y < nblk; ++Y) {
                    const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                    const double *pan = src_i + panel_off[X * nblk + Y] * v;
                    for (long int xl = 0; xl < bX; ++xl) {
                        const long int a = x0 + xl;
                        for (long int yl = 0; yl < bY; ++yl) {
                            const long int b = y0 + yl;
                            std::memcpy(dst_i + (a * v + b) * v, pan + (xl * bY + yl) * v, v * sizeof(double));
                        }
                    }
                }
            }
        }
    } else {
        Miabd_cache_.reset();
        Miabd_cache_size_ = 0;
        SharedTensor2d Miabd = std::make_shared<Tensor2d>("M[I] <AB|D>", navirA * navirA, navirA);
        double *miabd_out = Miabd->data();
        for (long int i = 0; i < o; ++i) {
            const double *src_i = Miabd_all.get() + static_cast<size_t>(i) * vvv;
#pragma omp parallel for schedule(static)
            for (long int X = 0; X < nblk; ++X) {
                const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
                for (long int Y = 0; Y < nblk; ++Y) {
                    const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
                    const double *pan = src_i + panel_off[X * nblk + Y] * v;
                    for (long int xl = 0; xl < bX; ++xl) {
                        const long int a = x0 + xl;
                        for (long int yl = 0; yl < bY; ++yl) {
                            const long int b = y0 + yl;
                            std::memcpy(miabd_out + (a * v + b) * v, pan + (xl * bY + yl) * v, v * sizeof(double));
                        }
                    }
                }
            }
            Miabd->mywrite(psio_, PSIF_DFOCC_MIABC, i > 0);
        }
        Miabd.reset();
    }
    Miabd_all.reset();

    // Set energy
    E_t = sum / 3.0;
    Eccsd_t = Eccsd + E_t;

    // Write M to disk
    Mijab->write(psio_, PSIF_DFOCC_DENS);
    Mijab.reset();
    Mijam->write(psio_, PSIF_DFOCC_DENS);
    Mijam.reset();

    // Form L2
    SharedTensor2d L2c = std::make_shared<Tensor2d>("(T)AL2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    L2c->sort(1324, L2, 1.0, 0.0);
    L2.reset();
    SharedTensor2d tL2 = std::make_shared<Tensor2d>("(T)L2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    tL2->symmetrize(L2c);
    tL2->scale(2.0);
    L2c.reset();

    tL2->write_symm(psio_, PSIF_DFOCC_AMPS);
    tL2.reset();

    tL1->write(psio_, PSIF_DFOCC_AMPS);
    tL1.reset();

    // Read t2 amps
    if (t2_incore || cc_lambda_ == "TRUE") {
        t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
        t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    }

}  // end ccsd_canonic_triples_grad2

//======================================================================
//       Asymetric Triples: (AT)
//======================================================================
void DFOCC::ccsdl_canonic_triples_disk() {
    // defs
    SharedTensor2d K, L, M, I, J, T, U, Tau, W, WL, X, Y, Z;
    SharedTensor2d V, J1, J2, J3, Jt;
    SharedTensor1d Eijk;
    long int Nijk;

    // progress counter
    std::time_t stop, start = std::time(nullptr);
    long int ind = 0;
    double step_print = 10.0;
    double next_print = step_print;

    // Find number of unique ijk combinations (i>=j>=k)
    Nijk = naoccA * (naoccA + 1) * (naoccA + 2) / 6;
    outfile->Printf("\tNumber of ijk combinations: %i \n", Nijk);

    // Malloc Eijk
    // Eijk = std::make_shared<Tensor1d>("Eijk", Nijk);

    // Memory: 3*O^2V^2 + 5*V^3 + O^3V + V^2N + V^3/2

    // Read t2 amps
    t2 = std::make_shared<Tensor2d>("T2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    t2->read_symm(psio_, PSIF_DFOCC_AMPS);
    T = std::make_shared<Tensor2d>("T2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    T->sort(1324, t2, 1.0, 0.0);
    t2.reset();

    // Read l2 amps
    l2 = std::make_shared<Tensor2d>("L2 (IA|JB)", naoccA, navirA, naoccA, navirA);
    l2->read_symm(psio_, PSIF_DFOCC_AMPS);
    L = std::make_shared<Tensor2d>("L2 <IJ|AB>", naoccA, naoccA, navirA, navirA);
    L->sort(1324, l2, 1.0, 0.0);
    l2.reset();

    // Form (ij|ka)
    M = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IA)", nQ, naoccA, navirA);
    M->read(psio_, PSIF_DFOCC_INTS);
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|IJ)", nQ, naoccA, naoccA);
    K->read(psio_, PSIF_DFOCC_INTS);
    J = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IJ|KA)", naoccA, naoccA, naoccA, navirA);
    J->gemm(true, false, K, M, 1.0, 0.0);
    K.reset();
    I = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints <IJ|KA>", naoccA, naoccA, naoccA, navirA);
    I->sort(1324, J, 1.0, 0.0);
    J.reset();

    // Form (ia|jb)
    J = std::make_shared<Tensor2d>("DF_BASIS_CC MO Ints (IA|JB)", naoccA, navirA, naoccA, navirA);
    J->gemm(true, false, M, M, 1.0, 0.0);

    // B(iaQ)
    U = std::make_shared<Tensor2d>("DF_BASIS_CC B (IA|Q)", naoccA * navirA, nQ);
    U = M->transpose();
    M.reset();

    // malloc W[ijk](abc)
    W = std::make_shared<Tensor2d>("W[IJK] <AB|C>", navirA * navirA, navirA);
    WL = std::make_shared<Tensor2d>("WL[IJK] <AB|C>", navirA * navirA, navirA);
    V = std::make_shared<Tensor2d>("V[IJK] <BA|C>", navirA * navirA, navirA);
    J1 = std::make_shared<Tensor2d>("J[I] (A|BC)", navirA * navirA, navirA);
    J2 = std::make_shared<Tensor2d>("J[I] (A|BC)", navirA * navirA, navirA);
    J3 = std::make_shared<Tensor2d>("J[I] (A|BC)", navirA * navirA, navirA);

    // B(Q,ab)
    K = std::make_shared<Tensor2d>("DF_BASIS_CC B (Q|AB)", nQ, ntri_abAA);
    K->read(psio_, PSIF_DFOCC_INTS);

    // Form (ia|bc)
    Jt = std::make_shared<Tensor2d>("J[I] <A|B>=C", navirA, ntri_abAA);
    /*
    //psio_address addr = PSIO_ZERO;
    for(long int i = 0 ; i < naoccA; ++i){
        // Compute J[i](a,bc) = (ia|bc) = \sum(Q) B[i](aQ) * B(Q,bc)
        Jt->contract(false, false, navirA, ntri_abAA, nQ, U, K, i*navirA*nQ, 0, 1.0, 0.0);
        J1->expand23(navirA, navirA, navirA, Jt);

        // write
        psio_address addr = psio_get_address(PSIO_ZERO,(size_t)(i*navirA*navirA*navirA)*sizeof(double));
        J1->write(psio_, PSIF_DFOCC_INTS, addr, &addr);
    }
    */
    Jt->contract(false, false, navirA, ntri_abAA, nQ, U, K, 0, 0, 1.0, 0.0);
    J1->expand23(navirA, navirA, navirA, Jt);
    J1->mywrite(psio_, PSIF_DFOCC_IABC, false);
    for (long int i = 1; i < naoccA; ++i) {
        // Compute J[i](a,bc) = (ia|bc) = \sum(Q) B[i](aQ) * B(Q,bc)
        Jt->contract(false, false, navirA, ntri_abAA, nQ, U, K, i * navirA * nQ, 0, 1.0, 0.0);
        J1->expand23(navirA, navirA, navirA, Jt);

        // write
        J1->mywrite(psio_, PSIF_DFOCC_IABC, true);
    }

    K.reset();
    Jt.reset();
    U.reset();

    // main loop
    E_at = 0.0;
    double sum = 0.0;
    for (long int i = 0; i < naoccA; ++i) {
        double Di = FockA->get(i + nfrzc, i + nfrzc);

        // Read J[i](a,bc)
        // psio_address addr1 = psio_get_address(PSIO_ZERO,(size_t)(i*navirA*navirA*navirA)*sizeof(double));
        // J1->read(psio_, PSIF_DFOCC_INTS, addr1, &addr1);
        J1->myread(psio_, PSIF_DFOCC_IABC, ((size_t)i * navirA * navirA * navirA) * sizeof(double));

        for (long int j = 0; j <= i; ++j) {
            long int ij = ij_idxAA->get(i, j);
            double Dij = Di + FockA->get(j + nfrzc, j + nfrzc);

            // Read J[j](a,bc)
            // psio_address addr2 = psio_get_address(PSIO_ZERO,(size_t)(j*navirA*navirA*navirA)*sizeof(double));
            // J2->read(psio_, PSIF_DFOCC_INTS, addr2, &addr2);
            J2->myread(psio_, PSIF_DFOCC_IABC, ((size_t)j * navirA * navirA * navirA) * sizeof(double));

            for (long int k = 0; k <= j; ++k) {
                 long int ik = ij_idxAA->get(i, k);
                 long int jk = ij_idxAA->get(j, k);
                // Read J[k](a,bc)
                // psio_address addr3 = psio_get_address(PSIO_ZERO,(size_t)(k*navirA*navirA*navirA)*sizeof(double));
                // J3->read(psio_, PSIF_DFOCC_INTS, addr3, &addr3);
                J3->myread(psio_, PSIF_DFOCC_IABC, ((size_t)k * navirA * navirA * navirA) * sizeof(double));

                // W[ijk](ab,c) = \sum(e) t_jk^ec (ia|be) (1+)
                // W[ijk](ab,c) = \sum(e) J[i](ab,e) T[jk](ec)
                W->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (j * naoccA * navirA * navirA) + (k * navirA * navirA), 1.0, 0.0);

                // W[ijk](ab,c) -= \sum(m) t_im^ab <jk|mc> (1-)
                // W[ijk](ab,c) -= \sum(m) T[i](m,ab) I[jk](mc)
                W->contract(true, false, navirA * navirA, navirA, naoccA, T, I, i * naoccA * navirA * navirA,
                            (j * naoccA * naoccA * navirA) + (k * naoccA * navirA), -1.0, 1.0);

                // W[ijk](ac,b) = \sum(e) t_kj^eb (ia|ce) (2+)
                // W[ijk](ac,b) = \sum(e) J[i](ac,e) T[kj](eb)
                V->contract(false, false, navirA * navirA, navirA, navirA, J1, T, 0,
                            (k * naoccA * navirA * navirA) + (j * navirA * navirA), 1.0, 0.0);

                // W[ijk](ac,b) -= \sum(m) t_im^ac <kj|mb> (2-)
                // W[ijk](ac,b) -= \sum(m) T[i](m,ac) I[kj](mb)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, i * naoccA * navirA * navirA,
                            (k * naoccA * naoccA * navirA) + (j * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, a * navirA * navirA + b, navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                // W[ijk](ba,c) = \sum(e) t_ik^ec (jb|ae) (3+)
                // W[ijk](ba,c) = \sum(e) J[j](ba,e) T[ik](ec)
                V->contract(false, false, navirA * navirA, navirA, navirA, J2, T, 0,
                            (i * naoccA * navirA * navirA) + (k * navirA * navirA), 1.0, 0.0);

                // W[ijk](ba,c) -= \sum(m) t_jm^ba <ik|mc> (3-)
                // W[ijk](ba,c) -= \sum(m) T[j](m,ba) I[ik](mc)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, j * naoccA * navirA * navirA,
                            (i * naoccA * naoccA * navirA) + (k * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, b * navirA * navirA + a * navirA, 1, V,
                                a * navirA * navirA + b * navirA, 1, 1.0);
                    }
                }

                // W[ijk](bc,a) = \sum(e) t_ki^ea (jb|ce) (4+)
                // W[ijk](bc,a) = \sum(e) J[j](bc,e) T[ki](ea)
                V->contract(false, false, navirA * navirA, navirA, navirA, J2, T, 0,
                            (k * naoccA * navirA * navirA) + (i * navirA * navirA), 1.0, 0.0);

                // W[ijk](bc,a) -= \sum(m) t_jm^bc <ki|ma> (4-)
                // W[ijk](bc,a) -= \sum(m) T[j](m,bc) I[ki](ma)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, j * naoccA * navirA * navirA,
                            (k * naoccA * naoccA * navirA) + (i * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, b * navirA * navirA + a, navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                // W[ijk](ca,b) = \sum(e) t_ij^eb (kc|ae) (5+)
                // W[ijk](ca,b) = \sum(e) J[k](ca,e) T[ij](eb)
                V->contract(false, false, navirA * navirA, navirA, navirA, J3, T, 0,
                            (i * naoccA * navirA * navirA) + (j * navirA * navirA), 1.0, 0.0);

                // W[ijk](ca,b) -= \sum(m) t_km^ca <ij|mb> (5-)
                // W[ijk](ca,b) -= \sum(m) T[k](m,ca) I[ij](mb)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, k * naoccA * navirA * navirA,
                            (i * naoccA * naoccA * navirA) + (j * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, a * navirA + b, navirA * navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                // W[ijk](cb,a) = \sum(e) t_ji^ea (kc|be) (6+)
                // W[ijk](cb,a) = \sum(e) J[k](cb,e) T[ji](ea)
                V->contract(false, false, navirA * navirA, navirA, navirA, J3, T, 0,
                            (j * naoccA * navirA * navirA) + (i * navirA * navirA), 1.0, 0.0);

                // W[ijk](cb,a) -= \sum(m) t_km^cb <ji|ma> (6-)
                // W[ijk](cb,a) -= \sum(m) T[k](m,cb) I[ji](ma)
                V->contract(true, false, navirA * navirA, navirA, naoccA, T, I, k * naoccA * navirA * navirA,
                            (j * naoccA * naoccA * navirA) + (i * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        W->axpy((size_t)navirA, b * navirA + a, navirA * navirA, V, a * navirA * navirA + b * navirA, 1,
                                1.0);
                    }
                }

                //=========================
                // Asymmetric WL[ijk][abc]
                //=========================

                // W[ijk](ab,c) = \sum(e) l_jk^ec (ia|be) (1+)
                // W[ijk](ab,c) = \sum(e) J[i](ab,e) L[jk](ec)
                WL->contract(false, false, navirA * navirA, navirA, navirA, J1, L, 0,
                             (j * naoccA * navirA * navirA) + (k * navirA * navirA), 1.0, 0.0);

                // W[ijk](ab,c) -= \sum(m) l_im^ab <jk|mc> (1-)
                // W[ijk](ab,c) -= \sum(m) L[i](m,ab) I[jk](mc)
                WL->contract(true, false, navirA * navirA, navirA, naoccA, L, I, i * naoccA * navirA * navirA,
                             (j * naoccA * naoccA * navirA) + (k * naoccA * navirA), -1.0, 1.0);

                // W[ijk](ac,b) = \sum(e) l_kj^eb (ia|ce) (2+)
                // W[ijk](ac,b) = \sum(e) J[i](ac,e) L[kj](eb)
                V->contract(false, false, navirA * navirA, navirA, navirA, J1, L, 0,
                            (k * naoccA * navirA * navirA) + (j * navirA * navirA), 1.0, 0.0);

                // W[ijk](ac,b) -= \sum(m) l_im^ac <kj|mb> (2-)
                // W[ijk](ac,b) -= \sum(m) L[i](m,ac) I[kj](mb)
                V->contract(true, false, navirA * navirA, navirA, naoccA, L, I, i * naoccA * navirA * navirA,
                            (k * naoccA * naoccA * navirA) + (j * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        WL->axpy((size_t)navirA, a * navirA * navirA + b, navirA, V, a * navirA * navirA + b * navirA,
                                 1, 1.0);
                    }
                }

                // W[ijk](ba,c) = \sum(e) l_ik^ec (jb|ae) (3+)
                // W[ijk](ba,c) = \sum(e) J[j](ba,e) L[ik](ec)
                V->contract(false, false, navirA * navirA, navirA, navirA, J2, L, 0,
                            (i * naoccA * navirA * navirA) + (k * navirA * navirA), 1.0, 0.0);

                // W[ijk](ba,c) -= \sum(m) l_jm^ba <ik|mc> (3-)
                // W[ijk](ba,c) -= \sum(m) L[j](m,ba) I[ik](mc)
                V->contract(true, false, navirA * navirA, navirA, naoccA, L, I, j * naoccA * navirA * navirA,
                            (i * naoccA * naoccA * navirA) + (k * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        WL->axpy((size_t)navirA, b * navirA * navirA + a * navirA, 1, V,
                                 a * navirA * navirA + b * navirA, 1, 1.0);
                    }
                }

                // W[ijk](bc,a) = \sum(e) l_ki^ea (jb|ce) (4+)
                // W[ijk](bc,a) = \sum(e) J[j](bc,e) L[ki](ea)
                V->contract(false, false, navirA * navirA, navirA, navirA, J2, L, 0,
                            (k * naoccA * navirA * navirA) + (i * navirA * navirA), 1.0, 0.0);

                // W[ijk](bc,a) -= \sum(m) l_jm^bc <ki|ma> (4-)
                // W[ijk](bc,a) -= \sum(m) L[j](m,bc) I[ki](ma)
                V->contract(true, false, navirA * navirA, navirA, naoccA, L, I, j * naoccA * navirA * navirA,
                            (k * naoccA * naoccA * navirA) + (i * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        WL->axpy((size_t)navirA, b * navirA * navirA + a, navirA, V, a * navirA * navirA + b * navirA,
                                 1, 1.0);
                    }
                }

                // W[ijk](ca,b) = \sum(e) l_ij^eb (kc|ae) (5+)
                // W[ijk](ca,b) = \sum(e) J[k](ca,e) L[ij](eb)
                V->contract(false, false, navirA * navirA, navirA, navirA, J3, L, 0,
                            (i * naoccA * navirA * navirA) + (j * navirA * navirA), 1.0, 0.0);

                // W[ijk](ca,b) -= \sum(m) l_km^ca <ij|mb> (5-)
                // W[ijk](ca,b) -= \sum(m) L[k](m,ca) I[ij](mb)
                V->contract(true, false, navirA * navirA, navirA, naoccA, L, I, k * naoccA * navirA * navirA,
                            (i * naoccA * naoccA * navirA) + (j * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        WL->axpy((size_t)navirA, a * navirA + b, navirA * navirA, V, a * navirA * navirA + b * navirA,
                                 1, 1.0);
                    }
                }

                // W[ijk](cb,a) = \sum(e) l_ji^ea (kc|be) (6+)
                // W[ijk](cb,a) = \sum(e) J[k](cb,e) L[ji](ea)
                V->contract(false, false, navirA * navirA, navirA, navirA, J3, L, 0,
                            (j * naoccA * navirA * navirA) + (i * navirA * navirA), 1.0, 0.0);

                // W[ijk](cb,a) -= \sum(m) l_km^cb <ji|ma> (6-)
                // W[ijk](cb,a) -= \sum(m) L[k](m,cb) I[ji](ma)
                V->contract(true, false, navirA * navirA, navirA, naoccA, L, I, k * naoccA * navirA * navirA,
                            (j * naoccA * naoccA * navirA) + (i * naoccA * navirA), -1.0, 1.0);
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    for (long int b = 0; b < navirA; ++b) {
                        WL->axpy((size_t)navirA, b * navirA + a, navirA * navirA, V, a * navirA * navirA + b * navirA,
                                 1, 1.0);
                    }
                }

                // V[ijk](ab,c) = WL[ijk](ab,c)
                V->copy(WL);

// V[ijk](ab,c) += l_i^a (jb|kc) + l_j^b (ia|kc) + l_k^c (ia|jb)
// Vt[ijk](ab,c) = V[ijk](ab,c) / (1 + \delta(abc))
#pragma omp parallel for
                for (long int a = 0; a < navirA; ++a) {
                    long int ia = ia_idxAA->get(i, a);
                    for (long int b = 0; b < navirA; ++b) {
                        long int jb = ia_idxAA->get(j, b);
                        long int ab = ab_idxAA->get(a, b);
                        for (long int c = 0; c < navirA; ++c) {
                            long int kc = ia_idxAA->get(k, c);
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            double value = V->get(ab, c) + (l1A->get(i, a) * J->get(jb, kc)) +
                                           (l1A->get(j, b) * J->get(ia, kc)) + (l1A->get(k, c) * J->get(ia, jb));

                            // E[4]_DT term
                            value += (FockA->get(i+nfrzc, a+noccA) * L->get(jk, bc)) +
                                           (FockA->get(j+nfrzc, b+noccA) * L->get(ik, ac)) + (FockA->get(k+nfrzc, c+noccA) * L->get(ij, ab));

                            double denom = 1 + ((a == b) + (b == c) + (a == c));
                            V->set(ab, c, value / denom);
                        }
                    }
                }

                // Denom
                double Dijk = Dij + FockA->get(k + nfrzc, k + nfrzc);
                double factor = 2 - ((i == j) + (j == k) + (i == k));

                // Compute energy
                double Xvalue, Yvalue, Zvalue;
#pragma omp parallel for private(Xvalue, Yvalue, Zvalue) reduction(+ : sum)
                for (long int a = 0; a < navirA; ++a) {
                    double Dijka = Dijk - FockA->get(a + noccA, a + noccA);
                    for (long int b = 0; b <= a; ++b) {
                        double Dijkab = Dijka - FockA->get(b + noccA, b + noccA);
                        long int ab = ab_idxAA->get(a, b);
                        long int ba = ab_idxAA->get(b, a);
                        for (long int c = 0; c <= b; ++c) {
                            long int ac = ab_idxAA->get(a, c);
                            long int bc = ab_idxAA->get(b, c);
                            long int ca = ab_idxAA->get(c, a);
                            long int cb = ab_idxAA->get(c, b);

                            // X_ijk^abc
                            Xvalue = (W->get(ab, c) * V->get(ab, c)) + (W->get(ac, b) * V->get(ac, b)) +
                                     (W->get(ba, c) * V->get(ba, c)) + (W->get(bc, a) * V->get(bc, a)) +
                                     (W->get(ca, b) * V->get(ca, b)) + (W->get(cb, a) * V->get(cb, a));

                            // Y_ijk^abc
                            Yvalue = V->get(ab, c) + V->get(bc, a) + V->get(ca, b);

                            // Z_ijk^abc
                            Zvalue = V->get(ac, b) + V->get(ba, c) + V->get(cb, a);

                            // contributions to energy
                            double value = (Yvalue - (2.0 * Zvalue)) * (W->get(ab, c) + W->get(bc, a) + W->get(ca, b));
                            value += (Zvalue - (2.0 * Yvalue)) * (W->get(ac, b) + W->get(ba, c) + W->get(cb, a));
                            value += 3.0 * Xvalue;
                            double Dijkabc = Dijkab - FockA->get(c + noccA, c + noccA);
                            sum += (value * factor) / Dijkabc;
                        }
                    }
                }
                // progress counter
                ind += 1;
                double percent = static_cast<double>(ind) / static_cast<double>(Nijk) * 100.0;
                if (percent >= next_print) {
                    stop = std::time(nullptr);
                    next_print += step_print;
                    outfile->Printf("              %5.1lf  %8d s\n", percent,
                                    static_cast<int>(stop) - static_cast<int>(start));
                }

            }  // k
        }      // j
    }          // i
    T.reset();
    L.reset();
    J.reset();
    W.reset();
    WL.reset();
    V.reset();
    J1.reset();
    J2.reset();
    J3.reset();
    I.reset();

    // set energy
    E_at = sum;
    Eccsd_at = Eccsd + E_at;

    // Delete the (IA|BC) file
    remove_binary_file(PSIF_DFOCC_IABC);

}  // end ccsdl_canonic_triples_disk

}  // namespace dfoccwave
}  // namespace psi
