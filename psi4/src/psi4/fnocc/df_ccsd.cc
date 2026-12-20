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
#include <cmath>
#include <cstring>
#include <ctime>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_wtime() 0.0
#endif
#ifdef USING_LAPACK_MKL
#include <mkl.h>
#endif

#include "psi4/psi4-dec.h"
#include "psi4/times.h"

#include "psi4/lib3index/3index.h"
#include "psi4/libciomr/libciomr.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/libmints/vector.h"
#include "psi4/libmints/wavefunction.h"
#include "psi4/libqt/qt.h"

#include "blas.h"
#include "ccsd.h"

namespace psi {
namespace fnocc {

namespace {
using ScopedMKLSingleThreadCC = ScopedBlasSingleThread;
}  // namespace

// diagrams for mp3 and mp4
void DefineLinearTasks();
void DefineQuadraticTasks();

// coupled cluster constructor
DFCoupledCluster::DFCoupledCluster(SharedWavefunction ref_wfn, Options &options) : CoupledCluster(ref_wfn, options) {
    common_init();
}

DFCoupledCluster::~DFCoupledCluster() {}

double DFCoupledCluster::compute_energy() {
    PsiReturnType status = Success;

    AllocateMemory();
    {
        TimerGuard timer("FNOCC: CCSD");
        status = CCSDIterations();
    }

    // Free CCSD-only memory before (T)
    free(Fij);
    free(Fab);
    free(Abij);
    free(Sbij);
    free(integrals);
    free(w1);
    free(I1);
    free(I1p);
    free(diisvec);
    free(tempt);
    free(tempv);
    free(Qoo);
    free(Qvv);
    Vpm_abef_.reset();
    Vpm_abef_size_ = 0;
    J_bcd_cache_.reset();
    J_bcd_cache_size_ = 0;
    j_bcd_tried_ = false;
    vpm_tp_buf_.clear();
    vpm_tp_buf_.shrink_to_fit();
    vpm_tm_buf_.clear();
    vpm_tm_buf_.shrink_to_fit();
    vpm_s_buf_.clear();
    vpm_s_buf_.shrink_to_fit();
    vpm_a_buf_.clear();
    vpm_a_buf_.shrink_to_fit();
    oovv_int_buf_.reset();
    oovv_int_buf_size_ = 0;
    Y_Qdi_buf_.clear();
    Y_Qdi_buf_.shrink_to_fit();
    Y_pack_buf_.clear();
    Y_pack_buf_.shrink_to_fit();
    Qov_pack_buf_.clear();
    Qov_pack_buf_.shrink_to_fit();
    Vp_diag_.clear();
    Vp_diag_.shrink_to_fit();
    Vm_diag_.clear();
    Vm_diag_.shrink_to_fit();
    B0_vv_t_.clear();
    B0_vv_t_.shrink_to_fit();
    Bscf_oo_.clear();
    Bscf_oo_.shrink_to_fit();
    Bscf_ov_.clear();
    Bscf_ov_.shrink_to_fit();
    Bscf_vv_.clear();
    Bscf_vv_.shrink_to_fit();
    R2_buf_.clear();
    R2_buf_.shrink_to_fit();
    qvo_buf_.clear();
    qvo_buf_.shrink_to_fit();
    W_mnij_buf_.clear();
    W_mnij_buf_.shrink_to_fit();
    diis_old_vecs_.clear();
    diis_old_vecs_.shrink_to_fit();
    diis_err_vecs_.clear();
    diis_err_vecs_.shrink_to_fit();
    diis_err_mat_.clear();
    diis_err_mat_.shrink_to_fit();

    // tstart in fnocc
    tstop();

    // mp2 energy
    set_scalar_variable("MP2 CORRELATION ENERGY", emp2);
    set_scalar_variable("MP2 TOTAL ENERGY", emp2 + escf);
    set_scalar_variable("MP2 OPPOSITE-SPIN CORRELATION ENERGY", emp2_os);
    set_scalar_variable("MP2 SAME-SPIN CORRELATION ENERGY", emp2_ss);
    set_scalar_variable("MP2 SINGLES ENERGY", 0.0);  // fnocc is RHF only
    set_scalar_variable("MP2 DOUBLES ENERGY", emp2_os + emp2_ss);

    // ccsd energy
    set_scalar_variable("CCSD CORRELATION ENERGY", eccsd);
    set_scalar_variable("CCSD OPPOSITE-SPIN CORRELATION ENERGY", eccsd_os);
    set_scalar_variable("CCSD SAME-SPIN CORRELATION ENERGY", eccsd_ss);
    set_scalar_variable("CCSD SINGLES ENERGY", 0.0);  // fnocc is RHF only
    set_scalar_variable("CCSD DOUBLES ENERGY", eccsd_os + eccsd_ss);
    set_scalar_variable("CCSD TOTAL ENERGY", eccsd + escf);
    set_scalar_variable("CCSD ITERATIONS", iter);
    set_scalar_variable("CURRENT CORRELATION ENERGY", eccsd);
    set_scalar_variable("CURRENT ENERGY", eccsd + escf);
    /* updates the wavefunction for checkpointing */
    set_energy(eccsd + escf);
    name_ = "DF-CCSD";

    if (options_.get_bool("COMPUTE_TRIPLES")) {
        const long int o = ndoccact;
        const long int v = nvirt;

        // Restore bare (non-T1-transformed) diagonal orbital energies for (T)
        for (long int i = 0; i < o; ++i) eps[i] = F0_oo_[i * o + i];
        for (long int a = 0; a < v; ++a) eps[a + o] = F0_vv_[a * v + a];

        // Load t2 into memory if it was on disk
        if (t2_on_disk) {
            tb = (double *)malloc(static_cast<size_t>(o) * o * v * v * sizeof(double));
            auto psio = std::make_shared<PSIO>();
            psio->open(PSIF_DCC_T2, PSIO_OPEN_OLD);
            psio->read_entry(PSIF_DCC_T2, "t2", (char *)&tb[0], static_cast<size_t>(o) * o * v * v * sizeof(double));
            psio->close(PSIF_DCC_T2, 1);
        }

        tstart();
        ccmethod = 0;
        timer_on("FNOCC: triples");
        status = df_triples();
        timer_off("FNOCC: triples");
        if (status == Failure) {
            throw PsiException("Whoops, the (T) correction died.", __FILE__, __LINE__);
        }
        tstop();

        if (t2_on_disk) {
            free(tb);
        }

        // ccsd(t) energy
        set_scalar_variable("(T) CORRECTION ENERGY", et);
        set_scalar_variable("CCSD(T) CORRELATION ENERGY", eccsd + et);
        set_scalar_variable("CCSD(T) TOTAL ENERGY", eccsd + et + escf);
        set_scalar_variable("CURRENT CORRELATION ENERGY", eccsd + et);
        set_scalar_variable("CURRENT ENERGY", eccsd + et + escf);
    }

    // Free remaining memory
    free(Qov);
    B0_oo_.clear();
    B0_oo_.shrink_to_fit();
    B0_vv_.clear();
    B0_vv_.shrink_to_fit();
    E2iajb_buf_.clear();
    E2iajb_buf_.shrink_to_fit();
    F0_oo_.clear();
    F0_ov_.clear();
    F0_vv_.clear();
    free(Fia);
    free(Fai);
    free(t1);
    if (!t2_on_disk) {
        free(tb);
    }

    return scalar_variable("CURRENT ENERGY");
}

void DFCoupledCluster::WriteBanner() {
    outfile->Printf("\n\n");
    outfile->Printf("        *******************************************************\n");
    outfile->Printf("        *                                                     *\n");
    outfile->Printf("        *                       DF-CCSD                       *\n");
    outfile->Printf("        *                 Density-fitted CCSD                 *\n");
    outfile->Printf("        *                                                     *\n");
    outfile->Printf("        *                   Eugene DePrince                   *\n");
    outfile->Printf("        *                                                     *\n");
    outfile->Printf("        *******************************************************\n");
    outfile->Printf("\n\n");
}

/*===================================================================

  solve ccsd equations

===================================================================*/
PsiReturnType DFCoupledCluster::CCSDIterations() {
    int64_t o = ndoccact;
    int64_t v = nvirt;

    iter = 0;
    int diis_iter = 0;
    int replace_diis_iter = 1;
    double nrm = 1.0;
    double Eold = 1.0e9;
    if (brueckner_iter == 0) eccsd = 0.0;

    // zero residual
    if (r2_in_core_) {
        R2_buf_.assign(static_cast<size_t>(o) * o * v * v, 0.0);
    } else {
        auto psio = std::make_shared<PSIO>();
        psio->open(PSIF_DCC_R2, PSIO_OPEN_NEW);
        memset((void *)tempt, '\0', static_cast<size_t>(o) * o * v * v * sizeof(double));
        psio->write_entry(PSIF_DCC_R2, "residual", (char *)&tempt[0],
                          static_cast<size_t>(o) * o * v * v * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
    }

    // start timing the iterations
    const long clk_tck = sysconf(_SC_CLK_TCK);
    struct tms total_tmstime;
    times(&total_tmstime);

    std::time_t time_start = std::time(nullptr);
    double user_start = ((double)total_tmstime.tms_utime) / clk_tck;
    double sys_start = ((double)total_tmstime.tms_stime) / clk_tck;

    bool timer = options_.get_bool("CC_TIMINGS");

    memset((void *)Fij, '\0', o * o * sizeof(double));
    memset((void *)Fia, '\0', o * v * sizeof(double));
    memset((void *)Fai, '\0', o * v * sizeof(double));
    memset((void *)Fab, '\0', v * v * sizeof(double));

    double init_start = omp_get_wtime();
    InitBareIntegrals();
    T1Fock();
    T1Integrals();
    if (timer) {
        outfile->Printf("        One-time bare MO integrals + static intermediates:              %6.2lf\n",
                        omp_get_wtime() - init_start);
    }

    outfile->Printf("\n");
    outfile->Printf("  Begin singles and doubles coupled cluster iterations\n\n");
    outfile->Printf("   Iter  DIIS          Energy       d(Energy)          |d(T)|     time\n");

    memset((void *)diisvec, '\0', (maxdiis + 1) * sizeof(double));
    // => Perform CCSD iterations <= //
    while (iter < maxiter) {
        std::time_t iter_start = std::time(nullptr);

        // evaluate cc diagrams
        memset((void *)w1, '\0', o * v * sizeof(double));
        if (iter > 0 || brueckner_iter > 0) {
            CCResidual();
        }

        // update the amplitudes
        UpdateT2();
        UpdateT1();

        // add vector to list for diis
        DIISOldVector(iter, diis_iter, replace_diis_iter);

        // diis error vector and convergence check
        nrm = DIISErrorVector(diis_iter, replace_diis_iter, iter);

        // diis extrapolation
        if (diis_iter > 2) {
            if (diis_iter < maxdiis)
                DIIS(diisvec, diis_iter, o * o * v * v + o * v, replace_diis_iter);
            else
                DIIS(diisvec, maxdiis, o * o * v * v + o * v, replace_diis_iter);
            DIISNewAmplitudes(diis_iter, replace_diis_iter);
        }

        double start = 0.0;
        if (timer) start = omp_get_wtime();
        T1Fock();
        T1Integrals();

        if (timer) {
            outfile->Printf("        T1-transformed integrals                                        %6.2lf\n",
                            omp_get_wtime() - start);
            outfile->Printf("\n");
        }

        Eold = eccsd;
        eccsd = CheckEnergy();

        if (diis_iter <= maxdiis)
            diis_iter++;
        else if (replace_diis_iter < maxdiis)
            replace_diis_iter++;
        else
            replace_diis_iter = 1;

        std::time_t iter_stop = std::time(nullptr);
        outfile->Printf("  %5i   %i %i %15.10f %15.10f %15.10f %8d\n", iter, diis_iter - 1, replace_diis_iter, eccsd,
                        eccsd - Eold, nrm, (int)iter_stop - (int)iter_start);

        iter++;
        if (iter == 1) {
            emp2 = eccsd;
            SCS_MP2();
        }

        // energy and amplitude convergence check
        if (std::fabs(eccsd - Eold) < e_conv && nrm < r_conv) break;
    }

    times(&total_tmstime);
    std::time_t time_stop = std::time(nullptr);
    double user_stop = ((double)total_tmstime.tms_utime) / clk_tck;
    double sys_stop = ((double)total_tmstime.tms_stime) / clk_tck;

    if (iter == maxiter) {
        throw PsiException("  CCSD iterations did not converge.", __FILE__, __LINE__);
    }
    SCS_CCSD();

    outfile->Printf("\n");
    outfile->Printf("  CCSD iterations converged!\n");
    outfile->Printf("\n");

    // T1 and D1 diagnostics:
    double t1diag = C_DNRM2(o * v, t1, 1) / sqrt(2.0 * o);
    outfile->Printf("        T1 diagnostic:                  %20.12lf\n", t1diag);
    set_scalar_variable("CC T1 DIAGNOSTIC", t1diag);

    Matrix T(o, o);
    auto eigvec = std::make_shared<Matrix>(o, o);
    auto eigval = std::make_shared<Vector>(o);
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = 0; j < o; j++) {
            double dum = 0.0;
            for (int64_t a = 0; a < v; a++) {
                dum += t1[a * o + i] * t1[a * o + j];
            }
            T.set(i, j, dum);
        }
    }
    T.diagonalize(eigvec, eigval, descending);
    outfile->Printf("        D1 diagnostic:                  %20.12lf\n", sqrt(eigval->pointer()[0]));
    outfile->Printf("\n");
    set_scalar_variable("CC D1 DIAGNOSTIC", sqrt(eigval->pointer()[0]));

    // => Update internal vars for FNO correction, followed by printout. <= //
    if (options_.get_bool("NAT_ORBS")) {
        double delta_emp2 = scalar_variable("MP2 CORRELATION ENERGY") - emp2;
        double delta_emp2_os = scalar_variable("MP2 OPPOSITE-SPIN CORRELATION ENERGY") - emp2_os;
        double delta_emp2_ss = scalar_variable("MP2 SAME-SPIN CORRELATION ENERGY") - emp2_ss;

        emp2 += delta_emp2;
        emp2_os += delta_emp2_os;
        emp2_ss += delta_emp2_ss;

        eccsd += delta_emp2;
        eccsd_os += delta_emp2_os;
        eccsd_ss += delta_emp2_ss;

        outfile->Printf("        OS MP2 FNO correction:          %20.12lf\n", delta_emp2_os);
        outfile->Printf("        SS MP2 FNO correction:          %20.12lf\n", delta_emp2_ss);
        outfile->Printf("        MP2 FNO correction:             %20.12lf\n", delta_emp2);
        outfile->Printf("\n");
    }

    if (options_.get_bool("SCS_MP2")) {
        outfile->Printf("        OS SCS-MP2 correlation energy:  %20.12lf\n", emp2_os * emp2_os_fac);
        outfile->Printf("        SS SCS-MP2 correlation energy:  %20.12lf\n", emp2_ss * emp2_ss_fac);
        outfile->Printf("        SCS-MP2 correlation energy:     %20.12lf\n",
                        emp2_os * emp2_os_fac + emp2_ss * emp2_ss_fac);
        outfile->Printf("      * SCS-MP2 total energy:           %20.12lf\n",
                        emp2_os * emp2_os_fac + emp2_ss * emp2_ss_fac + escf);
        outfile->Printf("\n");
    }
    outfile->Printf("        OS MP2 correlation energy:      %20.12lf\n", emp2_os);
    outfile->Printf("        SS MP2 correlation energy:      %20.12lf\n", emp2_ss);
    outfile->Printf("        MP2 correlation energy:         %20.12lf\n", emp2);
    outfile->Printf("      * MP2 total energy:               %20.12lf\n", emp2 + escf);
    outfile->Printf("\n");
    if (options_.get_bool("SCS_CCSD")) {
        outfile->Printf("        OS SCS-CCSD correlation energy: %20.12lf\n", eccsd_os * eccsd_os_fac);
        outfile->Printf("        SS SCS-CCSD correlation energy: %20.12lf\n", eccsd_ss * eccsd_ss_fac);
        outfile->Printf("        SCS-CCSD correlation energy:    %20.12lf\n",
                        eccsd_os * eccsd_os_fac + eccsd_ss * eccsd_ss_fac);
        outfile->Printf("      * SCS-CCSD total energy:          %20.12lf\n",
                        eccsd_os * eccsd_os_fac + eccsd_ss * eccsd_ss_fac + escf);
        outfile->Printf("\n");
    }
    outfile->Printf("        OS CCSD correlation energy:     %20.12lf\n", eccsd_os);
    outfile->Printf("        SS CCSD correlation energy:     %20.12lf\n", eccsd_ss);
    outfile->Printf("        CCSD correlation energy:        %20.12lf\n", eccsd);
    outfile->Printf("      * CCSD total energy:              %20.12lf\n", eccsd + escf);
    outfile->Printf("\n");

    outfile->Printf("  Total time for CCSD iterations: %10.2lf s (user)\n", user_stop - user_start);
    outfile->Printf("                                  %10.2lf s (system)\n", sys_stop - sys_start);
    outfile->Printf("                                  %10d s (total)\n", (int)time_stop - (int)time_start);
    outfile->Printf("\n");
    if (iter > 1) {
        outfile->Printf("  Time per iteration:             %10.2lf s (user)\n", (user_stop - user_start) / (iter - 1));
        outfile->Printf("                                  %10.2lf s (system)\n", (sys_stop - sys_start) / (iter - 1));
        outfile->Printf("                                  %10.2lf s (total)\n",
                        ((double)time_stop - (double)time_start) / (iter - 1));
    }

    return Success;
}

double DFCoupledCluster::CheckEnergy() {
    const long int v = nvirt;
    const long int o = ndoccact;

    double *iajb_ptr = integrals;
    if (e2iajb_in_core_ && !E2iajb_buf_.empty()) {
        iajb_ptr = E2iajb_buf_.data();
    } else {
        F_DGEMM('n', 't', o * v, o * v, nQ, 1.0, Qov, o * v, Qov, o * v, 0.0, integrals, o * v);
    }

    if (t2_on_disk) {
        auto psio = std::make_shared<PSIO>();
        psio->open(PSIF_DCC_T2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_T2, "t2", (char *)&tempv[0], static_cast<size_t>(o) * o * v * v * sizeof(double));
        psio->close(PSIF_DCC_T2, 1);
        tb = tempv;
    }
    double energy = 0.0;
#pragma omp parallel for schedule(static) collapse(2) reduction(+ : energy)
    for (long int i = 0; i < o; i++) {
        for (long int j = 0; j < o; j++) {
            double loc = 0.0;
            for (long int a = 0; a < v; a++) {
                const double tai = t1[a * o + i];
                const double *int_ia_j = iajb_ptr + (i * v + a) * o * v + j * v;
                const double *int_ja_i = iajb_ptr + (j * v + a) * o * v + i * v;
                for (long int b = 0; b < v; b++) {
                    const long int ijab = (a * v + b) * o * o + i * o + j;
                    loc += (2.0 * int_ia_j[b] - int_ja_i[b]) * (tb[ijab] + tai * t1[b * o + j]);
                }
            }
            energy += loc;
        }
    }

    return energy;
}

/*===================================================================

  allocate cpu memory (without nQ*nso^2 bloat; enables in-core R2/DIIS)

===================================================================*/
void DFCoupledCluster::AllocateMemory() {
    if (nirrep_ > 1) {
        throw PsiException("df_ccsd requires symmetry c1", __FILE__, __LINE__);
    }

    ischolesky_ = (options_.get_str("DF_BASIS_CC") == "CHOLESKY");
    nQ = (int)Process::environment.globals["NAUX (CC)"];
    nQ_scf = (int)Process::environment.globals["NAUX (SCF)"];

    // orbital energies
    int count = 0;
    eps = (double *)malloc((ndoccact + nvirt) * sizeof(double));
    std::shared_ptr<Vector> eps_test = reference_wavefunction_->epsilon_a();
    for (int h = 0; h < nirrep_; h++) {
        for (int norb = frzcpi_[h]; norb < nalphapi_[h]; norb++) {
            eps[count++] = eps_test->get(h, norb);
        }
    }
    for (int h = 0; h < nirrep_; h++) {
        for (int norb = nalphapi_[h]; norb < nmopi_[h] - frzvpi_[h]; norb++) {
            eps[count++] = eps_test->get(h, norb);
        }
    }

    const long int o = ndoccact;
    const long int v = nvirt;

    // Streamlined buffer sizing: InitBareIntegrals streams Qso in 256 MiB batches, so
    // integrals no longer needs nQmax * nso * nso!
    long int dim = std::max<long int>(o * o * v * v, 2L * nQ * o * v);
    if (nso * nso > dim) dim = nso * nso;

    int64_t tempvdim = o * o * v * v + o * v;
    if (nQ * o * v > tempvdim) tempvdim = nQ * o * v;
    if (nso * nso > tempvdim) tempvdim = nso * nso;

    const long int temptdim = o * (o + 1) * v * (v + 1) + o * v;

    double total_memory =
        static_cast<double>(dim) + tempvdim + temptdim + static_cast<double>(o) * o * v * v + 2.0 * o * v + 2.0 * v * v;
    const long int qvv_elems = v * v * nQ;
    double df_memory = static_cast<double>(nQ) * (2.0 * o * o + 2.0 * o * v + 2.0 * v * v);

    total_memory *= 8.0 / 1024.0 / 1024.0 / 1024.0;
    df_memory *= 8.0 / 1024.0 / 1024.0 / 1024.0;

    double available_memory = (double)memory / 1024.0 / 1024.0 / 1024.0;
    double size_of_t2 = 8.0 * static_cast<double>(o) * o * v * v / 1024.0 / 1024.0 / 1024.0;

    if (available_memory < total_memory + df_memory) {
        if (available_memory > total_memory + df_memory - size_of_t2) {
            outfile->Printf("\n");
            outfile->Printf("        Warning: cannot accommodate T2 in core. T2 will be stored on disk.\n");
            outfile->Printf("\n");
            t2_on_disk = true;
        } else {
            outfile->Printf("\n");
            outfile->Printf("        error: not enough memory for ccsd.  increase available memory by %7.2lf GiB\n",
                            total_memory + df_memory - size_of_t2 - available_memory);
            outfile->Printf("\n");
            throw PsiException("not enough memory (ccsd).", __FILE__, __LINE__);
        }
    }

    // Decide in-core flags for R2, (ia|jb), and DIIS
    const double base_used = df_memory + total_memory - size_of_t2 * (t2_on_disk ? 1.0 : 0.0);
    double headroom = std::max(0.0, available_memory - base_used);
    if (headroom > 2.5 * size_of_t2 && !t2_on_disk) {
        r2_in_core_ = true;
        e2iajb_in_core_ = true;
        headroom -= 2.0 * size_of_t2;
    } else if (headroom > 1.2 * size_of_t2 && !t2_on_disk) {
        r2_in_core_ = true;
        e2iajb_in_core_ = false;
        headroom -= size_of_t2;
    } else {
        r2_in_core_ = false;
        e2iajb_in_core_ = false;
    }

    const double diis_gib = 2.0 * maxdiis * size_of_t2;
    diis_in_core_ = (!t2_on_disk && diis_gib <= 0.35 * headroom);

    outfile->Printf("  ==> Memory <==\n\n");
    outfile->Printf("        Total memory available:          %9.3lf [GiB]\n", available_memory);
    outfile->Printf("        CCSD base memory requirements:   %9.3lf [GiB]\n", base_used);
    outfile->Printf("            3-index integrals:           %9.3lf [GiB]\n", df_memory);
    outfile->Printf("            CCSD intermediates:          %9.3lf [GiB]\n", total_memory - size_of_t2 * t2_on_disk);
    outfile->Printf("        In-core R2 / (ia|jb) / DIIS:     %s / %s / %s\n", r2_in_core_ ? "yes" : "no",
                    e2iajb_in_core_ ? "yes" : "no", diis_in_core_ ? "yes" : "no");

    if (options_.get_bool("COMPUTE_TRIPLES")) {
        const double j_full_gib = 8.0 * static_cast<double>(o) * v * v * v / (1024.0 * 1024.0 * 1024.0);
        outfile->Printf("        (T) algorithm:                   virtual-tiled disk-free (full J = %.3lf GiB)\n",
                        j_full_gib);
    }
    outfile->Printf("\n");
    outfile->Printf("  ==> Input parameters <==\n\n");
    outfile->Printf("        Freeze core orbitals?               %5s\n", nfzc > 0 ? "yes" : "no");
    outfile->Printf("        Use frozen natural orbitals?        %5s\n", options_.get_bool("NAT_ORBS") ? "yes" : "no");
    outfile->Printf("        r_convergence:                  %5.3le\n", r_conv);
    outfile->Printf("        e_convergence:                  %5.3le\n", e_conv);
    outfile->Printf("        Number of DIIS vectors:             %5" PRId64 "\n", maxdiis);
    outfile->Printf("        Number of frozen core orbitals:     %5" PRId64 "\n", nfzc);
    outfile->Printf("        Number of active occupied orbitals: %5" PRId64 "\n", ndoccact);
    outfile->Printf("        Number of active virtual orbitals:  %5" PRId64 "\n", nvirt);
    outfile->Printf("        Number of frozen virtual orbitals:  %5" PRId64 "\n", nfzv);
    outfile->Printf("\n");

    // allocate memory for 3-index tensors
    Qoo = (double *)malloc(static_cast<size_t>(ndoccact) * ndoccact * nQ * sizeof(double));
    Qov = (double *)malloc(static_cast<size_t>(ndoccact) * nvirt * nQ * sizeof(double));
    Qvv = (double *)malloc(static_cast<size_t>(qvv_elems) * sizeof(double));

    integrals = (double *)malloc(static_cast<size_t>(dim) * sizeof(double));
    tempt = (double *)malloc(static_cast<size_t>(temptdim) * sizeof(double));
    tempv = (double *)malloc(static_cast<size_t>(tempvdim) * sizeof(double));
    Abij = (double *)malloc(static_cast<size_t>(o * (o + 1) / 2) * v * sizeof(double));
    Sbij = (double *)malloc(static_cast<size_t>(o * (o + 1) / 2) * v * sizeof(double));
    if (!t2_on_disk) {
        tb = (double *)malloc(static_cast<size_t>(o) * o * v * v * sizeof(double));
    }
    w1 = (double *)malloc(static_cast<size_t>(o) * v * sizeof(double));
    t1 = (double *)malloc(static_cast<size_t>(o) * v * sizeof(double));
    I1 = (double *)malloc(static_cast<size_t>(v) * v * sizeof(double));
    I1p = (double *)malloc(static_cast<size_t>(v) * v * sizeof(double));

#pragma omp parallel for schedule(static, 262144)
    for (size_t idx = 0; idx < static_cast<size_t>(dim); ++idx) integrals[idx] = 0.0;
#pragma omp parallel for schedule(static, 262144)
    for (size_t idx = 0; idx < static_cast<size_t>(tempvdim); ++idx) tempv[idx] = 0.0;
#pragma omp parallel for schedule(static, 262144)
    for (size_t idx = 0; idx < static_cast<size_t>(temptdim); ++idx) tempt[idx] = 0.0;
    if (!t2_on_disk) {
        const size_t t2n = static_cast<size_t>(o) * o * v * v;
#pragma omp parallel for schedule(static, 262144)
        for (size_t idx = 0; idx < t2n; ++idx) tb[idx] = 0.0;
    }
    memset((void *)w1, '\0', static_cast<size_t>(o) * v * sizeof(double));
    memset((void *)t1, '\0', static_cast<size_t>(o) * v * sizeof(double));
    memset((void *)I1, '\0', static_cast<size_t>(v) * v * sizeof(double));
    memset((void *)I1p, '\0', static_cast<size_t>(v) * v * sizeof(double));
    memset((void *)Abij, '\0', static_cast<size_t>(o * (o + 1) / 2) * v * sizeof(double));
    memset((void *)Sbij, '\0', static_cast<size_t>(o * (o + 1) / 2) * v * sizeof(double));

    // DIIS:
    diisvec = (double *)malloc(sizeof(double) * (maxdiis + 1));
    memset((void *)diisvec, '\0', (maxdiis + 1) * sizeof(double));

    // Fock blocks & reference pointers:
    Fij = (double *)malloc(o * o * sizeof(double));
    Fia = (double *)malloc(o * v * sizeof(double));
    Fai = (double *)malloc(o * v * sizeof(double));
    Fab = (double *)malloc(v * v * sizeof(double));
    Ca_R = nullptr;
    Ca_L = nullptr;
    Ca = reference_wavefunction_->Ca()->pointer();
    H = reference_wavefunction_->H()->clone();

    if (t2_on_disk) {
        auto psio = std::make_shared<PSIO>();
        psio->open(PSIF_DCC_T2, PSIO_OPEN_NEW);
        psio->write_entry(PSIF_DCC_T2, "t2", (char *)&tempt[0], static_cast<size_t>(o) * o * v * v * sizeof(double));
        psio->close(PSIF_DCC_T2, 1);
    }
}

/*================================================================

   update amplitudes

================================================================*/
void DFCoupledCluster::UpdateT1() {
    int64_t v = nvirt;
    int64_t o = ndoccact;
    int64_t rs = nmo;

#pragma omp parallel for schedule(static)
    for (int64_t a = o; a < rs; a++) {
        for (int64_t i = 0; i < o; i++) {
            double dia = -eps[i] + eps[a];
            double tnew = -w1[(a - o) * o + i] / dia;
            w1[(a - o) * o + i] = tnew + t1[(a - o) * o + i];
        }
    }
    // error vector for diis is in tempv:
    C_DCOPY(o * v, w1, 1, tempv + o * o * v * v, 1);
    C_DAXPY(o * v, -1.0, t1, 1, tempv + o * o * v * v, 1);
    C_DCOPY(o * v, w1, 1, t1, 1);
}

void DFCoupledCluster::UpdateT2() {
    const long int v = nvirt;
    const long int o = ndoccact;
    const long int ov = o * v;
    const long int oovv = o * o * v * v;

    auto psio = std::make_shared<PSIO>();

    // df (ai|bj) via symmetric C_DSYRK using in-core qvo_buf_ (half the FLOPs of DGEMM!)
    double *qvo_ptr = qvo_buf_.data();
    if (!qvo_in_core_) {
        psio->open(PSIF_DCC_QSO, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_QSO, "qvo", (char *)&tempv[0], static_cast<size_t>(nQ) * ov * sizeof(double));
        psio->close(PSIF_DCC_QSO, 1);
        qvo_ptr = tempv;
    }
    C_DSYRK('U', 'T', ov, nQ, 1.0, qvo_ptr, ov, 0.0, integrals, ov);
    // Blocked upper-to-lower symmetrization (cache-friendly + full 64-core scaling)
    {
        constexpr long int BS = 32;
        const long int nb = (ov + BS - 1) / BS;
#pragma omp parallel for schedule(dynamic, 1)
        for (long int bp = 0; bp < nb; ++bp) {
            const long int p0 = bp * BS, p1 = std::min<long int>(ov, p0 + BS);
            for (long int p = p0; p < p1; ++p) {
                for (long int q = p + 1; q < p1; ++q) integrals[q * ov + p] = integrals[p * ov + q];
            }
            for (long int bq = bp + 1; bq < nb; ++bq) {
                const long int q0 = bq * BS, q1 = std::min<long int>(ov, q0 + BS);
                for (long int p = p0; p < p1; ++p) {
                    for (long int q = q0; q < q1; ++q) integrals[q * ov + p] = integrals[p * ov + q];
                }
            }
        }
    }

    // Residual pointer
    const double *r2_ptr = nullptr;
    if (r2_in_core_) {
        r2_ptr = R2_buf_.data();
    } else {
        psio->open(PSIF_DCC_R2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_R2, "residual", (char *)&tempv[0], static_cast<size_t>(oovv) * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
        r2_ptr = tempv;
    }

    if (!t2_on_disk && r2_in_core_) {
        // Fused single-pass denom + error vector (tempv) + tb update (zero memcpy & zero extra DAXPY pass!)
#pragma omp parallel for collapse(2) schedule(static)
        for (long int a = 0; a < v; a++) {
            for (long int b = 0; b < v; b++) {
                const double dab = eps[a + o] + eps[b + o];
                const size_t ab_off = static_cast<size_t>(a * v + b) * o * o;
                double *err_ab = tempv + ab_off;
                double *tb_ab = tb + ab_off;
                const double *r2_ab = r2_ptr + ab_off;
                for (long int i = 0; i < o; i++) {
                    const double dabi = dab - eps[i];
                    const double *int_ai_b = integrals + (a * o + i) * ov + b * o;
                    double *err_abi = err_ab + i * o;
                    double *tb_abi = tb_ab + i * o;
                    const double *r2_abi = r2_ab + i * o;
                    for (long int j = 0; j < o; j++) {
                        const double dt = -(int_ai_b[j] + r2_abi[j]) / (dabi - eps[j]);
                        err_abi[j] = dt;
                        tb_abi[j] += dt;
                    }
                }
            }
        }
    } else {
#pragma omp parallel for collapse(2) schedule(static)
        for (long int a = 0; a < v; a++) {
            for (long int b = 0; b < v; b++) {
                const double dab = eps[a + o] + eps[b + o];
                double *dst_ab = tempt + (a * v + b) * o * o;
                const double *r2_ab = r2_ptr + (a * v + b) * o * o;
                for (long int i = 0; i < o; i++) {
                    const double dabi = dab - eps[i];
                    const double *int_ai_b = integrals + (a * o + i) * ov + b * o;
                    double *dst_abi = dst_ab + i * o;
                    const double *r2_abi = r2_ab + i * o;
                    for (long int j = 0; j < o; j++) {
                        dst_abi[j] = -(int_ai_b[j] + r2_abi[j]) / (dabi - eps[j]);
                    }
                }
            }
        }
#pragma omp parallel for schedule(static, 65536)
        for (size_t idx = 0; idx < static_cast<size_t>(oovv); ++idx) tempv[idx] = tempt[idx];

        if (t2_on_disk) {
            psio->open(PSIF_DCC_T2, PSIO_OPEN_OLD);
            psio->read_entry(PSIF_DCC_T2, "t2", (char *)&integrals[0], static_cast<size_t>(oovv) * sizeof(double));
#pragma omp parallel for schedule(static, 65536)
            for (size_t idx = 0; idx < static_cast<size_t>(oovv); ++idx) integrals[idx] += tempt[idx];
            psio->write_entry(PSIF_DCC_T2, "t2", (char *)&integrals[0], static_cast<size_t>(oovv) * sizeof(double));
            psio->close(PSIF_DCC_T2, 1);
        } else {
#pragma omp parallel for schedule(static, 65536)
            for (size_t idx = 0; idx < static_cast<size_t>(oovv); ++idx) tb[idx] += tempt[idx];
        }
    }
}

/**
 *  Exact 3-regime adaptive Particle-Particle Ladder (Vabcd1):
 *   - Regime 1 (in-core static V_bare_abef_): blocked symmetric/antisymmetric DGEMM + exact O(o^3 v^2 nQ / o v^3 nQ) t1 dressing
 *   - Regime 2 (out-of-core, o*(o+1) < 0.45*v): Q-batched direct B^Q * t_ij * (B^Q)^T (O(nQ o^2 v^3), zero t1 dressing)
 *   - Regime 3 (out-of-core, o*(o+1) >= 0.45*v): blocked symmetric B0_vv_t_ with (ab)<->(cd) symmetry (v^4 nQ / 4) + exact t1 dressing
 */
void DFCoupledCluster::Vabcd1() {
    const long int o = ndoccact;
    const long int v = nvirt;
    const long int oo = o * o;
    const long int vv = v * v;
    const long int oov = oo * v;
    const long int oovv = oo * vv;
    const long int otri = o * (o + 1) / 2;
    const long int vtri = v * (v + 1) / 2;

    auto psio = std::make_shared<PSIO>();

    std::vector<double> t2_disk_buf;
    if (t2_on_disk) {
        t2_disk_buf.resize(static_cast<size_t>(oovv));
        psio->open(PSIF_DCC_T2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_T2, "t2", reinterpret_cast<char *>(t2_disk_buf.data()), oovv * sizeof(double));
        psio->close(PSIF_DCC_T2, 1);
        tb = t2_disk_buf.data();
    }

    double *r2_ptr = nullptr;
    if (r2_in_core_) {
        r2_ptr = R2_buf_.data();
    } else {
        psio->open(PSIF_DCC_R2, PSIO_OPEN_OLD);
        psio->read_entry(PSIF_DCC_R2, "residual", (char *)&tempv[0], static_cast<size_t>(oovv) * sizeof(double));
        r2_ptr = tempv;
    }

    // Helper: add exact t1-dressing terms for bare-integral PPL (Regimes 1 and 3):
    //   delta R[a,b,i,j] = -sum_m t1[a,m] Z[m,b,i,j] - sum_n t1[b,n] Z[n,a,j,i] + sum_{m,n} t1[a,m] t1[b,n] W[m,n,i,j]
    //   where Z[m,b,i,j] = sum_{c,d,q} tb[c,d,i,j] * Qov[q,m,c] * B0_vv[q,b,d]
    auto add_t1_dressing = [&]() {
        if (C_DNRM2(o * v, t1, 1) == 0.0) return;

        std::vector<double> Z(static_cast<size_t>(o) * v * oo, 0.0);

        if (2 * oo < v) {
            // Path A: O(2 nQ o^3 v^2) — cheaper for small o, large v (e.g., H2S / (H2S)2 / Benzene TZ)
            const long int bq = std::min<long int>(
                nQ, std::max<long int>(1L, (128L * 1024L * 1024L) / std::max<long int>(1L, o * v * oo * (long int)sizeof(double))));
            std::vector<double> U_buf(static_cast<size_t>(bq) * o * v * oo);
            std::vector<double> U_pack(static_cast<size_t>(bq) * v * oo);
            std::vector<double> B_pack(static_cast<size_t>(v) * bq * v);

            for (long int q0 = 0; q0 < nQ; q0 += bq) {
                const long int nq = std::min<long int>(bq, nQ - q0);
                // U_buf(ql, m, d, ij) = sum_c Qov(q, m, c) * tb(c, d*oo)
                {
                    ScopedMKLSingleThreadCC mkl_guard;
#pragma omp parallel for schedule(static)
                    for (long int ql = 0; ql < nq; ++ql) {
                        C_DGEMM('n', 'n', o, v * oo, v, 1.0, Qov + static_cast<size_t>(q0 + ql) * o * v, v, tb, v * oo,
                                0.0, U_buf.data() + static_cast<size_t>(ql) * o * v * oo, v * oo);
                    }
                }
                // Pack B0_vv(q0..q0+nq-1, b, d) -> B_pack(b, ql * v + d)
#pragma omp parallel for schedule(static)
                for (long int b = 0; b < v; ++b) {
                    double *dst = B_pack.data() + b * (nq * v);
                    for (long int ql = 0; ql < nq; ++ql) {
                        std::memcpy(dst + ql * v, B0_vv_.data() + (static_cast<size_t>(q0 + ql) * v + b) * v,
                                    v * sizeof(double));
                    }
                }
                // For each m: Z(m, b, ij) += sum_{ql, d} B_pack(b, ql*v+d) * U_pack(ql*v+d, ij)
                for (long int m = 0; m < o; ++m) {
#pragma omp parallel for schedule(static)
                    for (long int ql = 0; ql < nq; ++ql) {
                        std::memcpy(U_pack.data() + static_cast<size_t>(ql) * v * oo,
                                    U_buf.data() + (static_cast<size_t>(ql) * o + m) * v * oo,
                                    static_cast<size_t>(v) * oo * sizeof(double));
                    }
                    C_DGEMM('n', 'n', v, oo, nq * v, 1.0, B_pack.data(), nq * v, U_pack.data(), oo, 1.0,
                            Z.data() + m * v * oo, oo);
                }
            }
        } else {
            // Path B: O(o^3 v^3) with one-time cached bare J_bcd[m, b, c, d] = (mc|bd) when RAM permits,
            // falling back to symmetric B0_vv_sym (2x fewer FLOPs) on-the-fly for tight-memory systems.
            const long int vtri_loc = v * (v + 1) / 2;
            const size_t vvv = static_cast<size_t>(v) * vv;
            if (!j_bcd_tried_) {
                j_bcd_tried_ = true;
                const size_t need_bytes = static_cast<size_t>(o) * vvv * sizeof(double);
                const size_t used_bytes =
                    (Vpm_abef_size_ + static_cast<size_t>(nQ) * (2 * oo + 2 * o * v + 2 * vv) +
                     6UL * static_cast<size_t>(oo) * vv) *
                    sizeof(double);
                const size_t avail_bytes =
                    (static_cast<size_t>(memory) > used_bytes) ? (static_cast<size_t>(memory) - used_bytes) : 0;
                if (need_bytes > 0 && need_bytes <= static_cast<size_t>(0.45 * static_cast<double>(avail_bytes))) {
                    J_bcd_cache_size_ = static_cast<size_t>(o) * vvv;
                    J_bcd_cache_.reset(new double[J_bcd_cache_size_]);
#pragma omp parallel for schedule(static, 262144)
                    for (size_t idx = 0; idx < J_bcd_cache_size_; ++idx) J_bcd_cache_[idx] = 0.0;

                    std::vector<double> B0_sym(static_cast<size_t>(nQ) * vtri_loc);
#pragma omp parallel for schedule(static)
                    for (long int q = 0; q < nQ; ++q) {
                        const double *src = B0_vv_.data() + static_cast<size_t>(q) * vv;
                        double *dst = B0_sym.data() + static_cast<size_t>(q) * vtri_loc;
                        for (long int b = 0; b < v; ++b) {
                            std::memcpy(dst + b * (b + 1) / 2, src + b * v, (b + 1) * sizeof(double));
                        }
                    }
                    std::vector<double> qov_m(static_cast<size_t>(nQ) * v);
                    std::vector<double> J_tri(static_cast<size_t>(v) * vtri_loc);
                    for (long int m = 0; m < o; ++m) {
#pragma omp parallel for schedule(static)
                        for (long int q = 0; q < nQ; ++q) {
                            std::memcpy(qov_m.data() + q * v, Qov + (static_cast<size_t>(q) * o + m) * v,
                                        v * sizeof(double));
                        }
                        C_DGEMM('t', 'n', v, vtri_loc, nQ, 1.0, qov_m.data(), v, B0_sym.data(), vtri_loc, 0.0,
                                J_tri.data(), vtri_loc);
                        double *dst_m = J_bcd_cache_.get() + static_cast<size_t>(m) * vvv;
#pragma omp parallel for schedule(static)
                        for (long int b = 0; b < v; ++b) {
                            double *dst_b = dst_m + b * vv;
                            for (long int c = 0; c < v; ++c) {
                                const double *jrow = J_tri.data() + c * vtri_loc;
                                double *dst_bc = dst_b + c * v;
                                std::memcpy(dst_bc, jrow + b * (b + 1) / 2, (b + 1) * sizeof(double));
                                for (long int d = b + 1; d < v; ++d) {
                                    dst_bc[d] = jrow[d * (d + 1) / 2 + b];
                                }
                            }
                        }
                    }
                }
            }

            if (J_bcd_cache_) {
                // Single collapsed DGEMM (M = o*v, N = o^2, K = v^2): reads tb ONCE instead of o times (+3.4x GF/s!)
                C_DGEMM('n', 'n', o * v, oo, vv, 1.0, J_bcd_cache_.get(), vv, tb, oo, 0.0, Z.data(), oo);
            } else {
                std::vector<double> B0_sym(static_cast<size_t>(nQ) * vtri_loc);
#pragma omp parallel for schedule(static)
                for (long int q = 0; q < nQ; ++q) {
                    const double *src = B0_vv_.data() + static_cast<size_t>(q) * vv;
                    double *dst = B0_sym.data() + static_cast<size_t>(q) * vtri_loc;
                    for (long int b = 0; b < v; ++b) {
                        std::memcpy(dst + b * (b + 1) / 2, src + b * v, (b + 1) * sizeof(double));
                    }
                }
                std::vector<double> qov_m(static_cast<size_t>(nQ) * v);
                std::vector<double> J_tri(static_cast<size_t>(v) * vtri_loc);
                std::vector<double> J_bcd(vvv);
                for (long int m = 0; m < o; ++m) {
#pragma omp parallel for schedule(static)
                    for (long int q = 0; q < nQ; ++q) {
                        std::memcpy(qov_m.data() + q * v, Qov + (static_cast<size_t>(q) * o + m) * v,
                                    v * sizeof(double));
                    }
                    C_DGEMM('t', 'n', v, vtri_loc, nQ, 1.0, qov_m.data(), v, B0_sym.data(), vtri_loc, 0.0,
                            J_tri.data(), vtri_loc);
#pragma omp parallel for schedule(static)
                    for (long int b = 0; b < v; ++b) {
                        double *dst_b = J_bcd.data() + b * vv;
                        for (long int c = 0; c < v; ++c) {
                            const double *jrow = J_tri.data() + c * vtri_loc;
                            double *dst_bc = dst_b + c * v;
                            std::memcpy(dst_bc, jrow + b * (b + 1) / 2, (b + 1) * sizeof(double));
                            for (long int d = b + 1; d < v; ++d) {
                                dst_bc[d] = jrow[d * (d + 1) / 2 + b];
                            }
                        }
                    }
                    C_DGEMM('n', 'n', v, oo, vv, 1.0, J_bcd.data(), vv, tb, oo, 0.0, Z.data() + m * v * oo, oo);
                }
            }
        }

        // X[a, b, i, j] = -sum_m t1[a, m] * Z[m, b, i, j]
        // Term 1 + Term 2 = X[a, b, i, j] + X[b, a, j, i]
        C_DGEMM('n', 'n', v, v * oo, o, -1.0, t1, o, Z.data(), v * oo, 0.0, integrals, v * oo);
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b < v; ++b) {
                double *r_ab = r2_ptr + (a * v + b) * oo;
                const double *x_ab = integrals + (a * v + b) * oo;
                const double *x_ba = integrals + (b * v + a) * oo;
                for (long int i = 0; i < o; ++i) {
                    for (long int j = 0; j < o; ++j) {
                        r_ab[i * o + j] += x_ab[i * o + j] + x_ba[j * o + i];
                    }
                }
            }
        }

        // Term 3: +sum_{m, n} t1[a, m] * t1[b, n] * W_mnij_buf_[m, n, i, j]
        if (!W_mnij_buf_.empty()) {
            std::vector<double> tmp_an(static_cast<size_t>(v) * o * oo, 0.0);
            C_DGEMM('n', 'n', v, o * oo, o, 1.0, t1, o, W_mnij_buf_.data(), o * oo, 0.0, tmp_an.data(), o * oo);
            {
                ScopedMKLSingleThreadCC mkl_guard;
#pragma omp parallel for schedule(static)
                for (long int a = 0; a < v; ++a) {
                    C_DGEMM('n', 'n', v, oo, o, 1.0, t1, o, tmp_an.data() + a * o * oo, oo, 1.0, r2_ptr + a * oov, oo);
                }
            }
        }
    };

    if (have_v_bare_abef_) {
        // ===== REGIME 1: Static packed Vpm_abef_ (upper = Vp, lower = Vm) -> blocked symmetric-panel DGEMM =====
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
        for (long int c = 0; c < v; ++c) {
            for (long int d = 0; d <= c; ++d) {
                const long int cd = c * (c + 1) / 2 + d;
                const double *t_cd = tb + (c * v + d) * oo;
                const double *t_dc = tb + (d * v + c) * oo;
                double *tp_row = Tp.data() + cd * otri;
                double *tm_row = Tm.data() + cd * otri;
                const double fac = (c == d) ? 0.5 : 1.0;
                long int ij = 0;
                for (long int i = 0; i < o; ++i) {
                    for (long int j = 0; j <= i; ++j, ++ij) {
                        const double v1 = t_cd[i * o + j];
                        const double v2 = t_dc[i * o + j];
                        tp_row[ij] = fac * (v1 + v2);
                        tm_row[ij] = (c == d) ? 0.0 : (v1 - v2);
                    }
                }
            }
        }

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
                        C_DGEMM('n', 'n', bI, otri, rem, 1.0, Vpanel, vtri, const_cast<double *>(Xmat + i1 * otri),
                                otri, 1.0, Ymat + i0 * otri, otri);
                        C_DGEMM('t', 'n', rem, otri, bI, 1.0, Vpanel, vtri, const_cast<double *>(Xmat + i0 * otri),
                                otri, 1.0, Ymat + i1 * otri, otri);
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
            Vpm_abef_[static_cast<size_t>(p) * vtri + p] = Vp_diag_[p];
        }
        symm_blocked_gemm('U', Vpm_abef_.get(), Tp.data(), S_all.data());

#pragma omp parallel for schedule(static)
        for (long int p = 0; p < vtri; ++p) {
            Vpm_abef_[static_cast<size_t>(p) * vtri + p] = Vm_diag_[p];
        }
        symm_blocked_gemm('L', Vpm_abef_.get(), Tm.data(), A_all.data());

#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b <= a; ++b) {
                const long int ab = a * (a + 1) / 2 + b;
                const double *s_row = S_all.data() + ab * otri;
                const double *a_row = A_all.data() + ab * otri;
                double *r_ab = r2_ptr + (a * v + b) * oo;
                double *r_ba = r2_ptr + (b * v + a) * oo;
                long int ij = 0;
                for (long int i = 0; i < o; ++i) {
                    for (long int j = 0; j <= i; ++j, ++ij) {
                        const double sp = s_row[ij] + a_row[ij];
                        const double sm = s_row[ij] - a_row[ij];
                        r_ab[i * o + j] += sp;
                        if (i != j) r_ab[j * o + i] += sm;
                        if (a != b) {
                            r_ba[i * o + j] += sm;
                            if (i != j) r_ba[j * o + i] += sp;
                        }
                    }
                }
            }
        }

        add_t1_dressing();
    } else if (o * (o + 1) < static_cast<long int>(0.45 * v)) {
        // ===== REGIME 2: Q-batched direct B^Q * t_ij * (B^Q)^T (O(nQ o^2 v^3), zero t1 dressing!) =====
        // Pack t_ij(c, d) for i >= j as (v, v * otri) -> t_packed[c * (otri * v) + ij * v + d]
        std::vector<double> t_packed(static_cast<size_t>(v) * v * otri);
#pragma omp parallel for schedule(static)
        for (long int c = 0; c < v; ++c) {
            for (long int d = 0; d < v; ++d) {
                const double *src = tb + (c * v + d) * oo;
                long int ij = 0;
                for (long int i = 0; i < o; ++i) {
                    for (long int j = 0; j <= i; ++j, ++ij) {
                        t_packed[c * (otri * v) + ij * v + d] = src[i * o + j];
                    }
                }
            }
        }

        int nthreads = 1;
#ifdef _OPENMP
        nthreads = Process::environment.get_n_threads();
#endif
        const size_t r_tri_elems = static_cast<size_t>(otri) * vv;
        const bool per_thread_r = (static_cast<size_t>(nthreads) * r_tri_elems * sizeof(double) <= 512UL * 1024UL * 1024UL);
        std::vector<double> R_tri(r_tri_elems, 0.0);

        if (per_thread_r) {
            std::vector<std::vector<double>> R_thr(nthreads, std::vector<double>(r_tri_elems, 0.0));
            std::vector<std::vector<double>> X_thr(nthreads, std::vector<double>(static_cast<size_t>(v) * otri * v));
            {
                ScopedMKLSingleThreadCC mkl_guard;
#pragma omp parallel for schedule(static) num_threads(nthreads)
                for (long int q = 0; q < nQ; ++q) {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    const double *Bq = Qvv + static_cast<size_t>(q) * vv;
                    double *Xq = X_thr[tid].data();
                    double *Rloc = R_thr[tid].data();
                    // Xq(a, ij*v + d) = sum_c Bq(a, c) * t_packed(c, ij*v + d)
                    C_DGEMM('n', 'n', v, otri * v, v, 1.0, const_cast<double *>(Bq), v, t_packed.data(), otri * v, 0.0,
                            Xq, otri * v);
                    for (long int ij = 0; ij < otri; ++ij) {
                        // Rloc[ij](a, b) += sum_d Xq(a, ij*v + d) * Bq(b, d)
                        C_DGEMM('n', 't', v, v, v, 1.0, Xq + ij * v, otri * v, const_cast<double *>(Bq), v, 1.0,
                                Rloc + ij * vv, v);
                    }
                }
            }
            for (int tid = 0; tid < nthreads; ++tid) {
                C_DAXPY(r_tri_elems, 1.0, R_thr[tid].data(), 1, R_tri.data(), 1);
            }
        } else {
            std::vector<double> Xq(static_cast<size_t>(v) * otri * v);
            for (long int q = 0; q < nQ; ++q) {
                const double *Bq = Qvv + static_cast<size_t>(q) * vv;
                C_DGEMM('n', 'n', v, otri * v, v, 1.0, const_cast<double *>(Bq), v, t_packed.data(), otri * v, 0.0,
                        Xq.data(), otri * v);
                ScopedMKLSingleThreadCC mkl_guard;
#pragma omp parallel for schedule(static)
                for (long int ij = 0; ij < otri; ++ij) {
                    C_DGEMM('n', 't', v, v, v, 1.0, Xq.data() + ij * v, otri * v, const_cast<double *>(Bq), v, 1.0,
                            R_tri.data() + ij * vv, v);
                }
            }
        }

        // Scatter R_tri[ij](a, b) into r2_ptr[a, b, i, j] using R_{ji}^{ab} = R_{ij}^{ba}
#pragma omp parallel for schedule(static)
        for (long int a = 0; a < v; ++a) {
            for (long int b = 0; b < v; ++b) {
                double *r_ab = r2_ptr + (a * v + b) * oo;
                long int ij = 0;
                for (long int i = 0; i < o; ++i) {
                    for (long int j = 0; j <= i; ++j, ++ij) {
                        r_ab[i * o + j] += R_tri[ij * vv + a * v + b];
                        if (i != j) {
                            r_ab[j * o + i] += R_tri[ij * vv + b * v + a];
                        }
                    }
                }
            }
        }
    } else {
        // ===== REGIME 3: Out-of-core blocked bare B0_vv_t_ with (ab)<->(cd) symmetry (v^4 nQ / 4) =====
        const long int Bv = 48;
        std::vector<long int> blk_off;
        for (long int a = 0; a < v; a += Bv) blk_off.push_back(a);
        blk_off.push_back(v);
        const long int nblk = static_cast<long int>(blk_off.size()) - 1;

        struct PairBlk {
            long int A, B, off, len;
        };
        std::vector<PairBlk> pblks;
        long int total_p = 0;
        for (long int A = 0; A < nblk; ++A) {
            const long int bA = blk_off[A + 1] - blk_off[A];
            for (long int B = 0; B <= A; ++B) {
                const long int bB = blk_off[B + 1] - blk_off[B];
                const long int len = (A == B) ? (bA * (bA + 1) / 2) : (bA * bB);
                pblks.push_back({A, B, total_p, len});
                total_p += len;
            }
        }
        const long int npblks = static_cast<long int>(pblks.size());

        std::vector<double> Tp(static_cast<size_t>(total_p) * otri, 0.0);
        std::vector<double> Tm(static_cast<size_t>(total_p) * otri, 0.0);
        std::vector<double> Sp(static_cast<size_t>(total_p) * otri, 0.0);
        std::vector<double> Am(static_cast<size_t>(total_p) * otri, 0.0);

#pragma omp parallel for schedule(static)
        for (long int pid = 0; pid < npblks; ++pid) {
            const long int A = pblks[pid].A, B = pblks[pid].B;
            const long int a0 = blk_off[A], a1 = blk_off[A + 1];
            const long int b0 = blk_off[B], b1 = blk_off[B + 1];
            long int pl = pblks[pid].off;
            for (long int a = a0; a < a1; ++a) {
                const long int bmax = (A == B) ? (a + 1) : b1;
                for (long int b = b0; b < bmax; ++b, ++pl) {
                    const double *t_ab = tb + (a * v + b) * oo;
                    const double *t_ba = tb + (b * v + a) * oo;
                    double *tp_row = Tp.data() + pl * otri;
                    double *tm_row = Tm.data() + pl * otri;
                    const double fac = (a == b) ? 0.5 : 1.0;
                    long int ij = 0;
                    for (long int i = 0; i < o; ++i) {
                        for (long int j = 0; j <= i; ++j, ++ij) {
                            tp_row[ij] = fac * (t_ab[i * o + j] + t_ba[i * o + j]);
                            tm_row[ij] = (a == b) ? 0.0 : (t_ab[i * o + j] - t_ba[i * o + j]);
                        }
                    }
                }
            }
        }

        const long int max_b2 = Bv * Bv;
        std::vector<double> B_AC(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> B_BD(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> B_AD(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> B_BC(static_cast<size_t>(max_b2) * nQ);
        std::vector<double> M1(static_cast<size_t>(max_b2) * max_b2);
        std::vector<double> M2(static_cast<size_t>(max_b2) * max_b2);
        std::vector<double> Vp_tile(static_cast<size_t>(max_b2) * max_b2);
        std::vector<double> Vm_tile(static_cast<size_t>(max_b2) * max_b2);

        auto pack_B_panel = [&](long int X, long int Y, std::vector<double> &dst) {
            const long int x0 = blk_off[X], bX = blk_off[X + 1] - x0;
            const long int y0 = blk_off[Y], bY = blk_off[Y + 1] - y0;
#pragma omp parallel for schedule(static)
            for (long int xl = 0; xl < bX; ++xl) {
                std::memcpy(dst.data() + xl * bY * nQ, B0_vv_t_.data() + ((x0 + xl) * v + y0) * nQ,
                            static_cast<size_t>(bY) * nQ * sizeof(double));
            }
        };

        for (long int pid = 0; pid < npblks; ++pid) {
            const long int A = pblks[pid].A, B = pblks[pid].B;
            const long int bA = blk_off[A + 1] - blk_off[A];
            const long int bB = blk_off[B + 1] - blk_off[B];
            const long int lenP = pblks[pid].len;

            for (long int qid = 0; qid <= pid; ++qid) {
                const long int C = pblks[qid].A, D = pblks[qid].B;
                const long int bC = blk_off[C + 1] - blk_off[C];
                const long int bD = blk_off[D + 1] - blk_off[D];
                const long int lenQ = pblks[qid].len;

                pack_B_panel(A, C, B_AC);
                pack_B_panel(B, D, B_BD);
                C_DGEMM('n', 't', bA * bC, bB * bD, nQ, 1.0, B_AC.data(), nQ, B_BD.data(), nQ, 0.0, M1.data(), bB * bD);

                pack_B_panel(A, D, B_AD);
                pack_B_panel(B, C, B_BC);
                C_DGEMM('n', 't', bA * bD, bB * bC, nQ, 1.0, B_AD.data(), nQ, B_BC.data(), nQ, 0.0, M2.data(), bB * bC);

                // Assemble Vp_tile(lenP, lenQ) and Vm_tile(lenP, lenQ)
#pragma omp parallel for schedule(static)
                for (long int al = 0; al < bA; ++al) {
                    const long int bl_max = (A == B) ? (al + 1) : bB;
                    const long int p_base = (A == B) ? (al * (al + 1) / 2) : (al * bB);
                    for (long int bl = 0; bl < bl_max; ++bl) {
                        const long int pl = p_base + bl;
                        double *vp_row = Vp_tile.data() + pl * lenQ;
                        double *vm_row = Vm_tile.data() + pl * lenQ;
                        long int ql = 0;
                        for (long int cl = 0; cl < bC; ++cl) {
                            const long int dl_max = (C == D) ? (cl + 1) : bD;
                            const double *m1_row = M1.data() + (al * bC + cl) * (bB * bD) + bl * bD;
                            for (long int dl = 0; dl < dl_max; ++dl, ++ql) {
                                const double x1 = m1_row[dl];
                                const double x2 = M2[(al * bD + dl) * (bB * bC) + bl * bC + cl];
                                vp_row[ql] = 0.5 * (x1 + x2);
                                vm_row[ql] = 0.5 * (x1 - x2);
                            }
                        }
                    }
                }

                C_DGEMM('n', 'n', lenP, otri, lenQ, 1.0, Vp_tile.data(), lenQ, Tp.data() + pblks[qid].off * otri, otri,
                        1.0, Sp.data() + pblks[pid].off * otri, otri);
                C_DGEMM('n', 'n', lenP, otri, lenQ, 1.0, Vm_tile.data(), lenQ, Tm.data() + pblks[qid].off * otri, otri,
                        1.0, Am.data() + pblks[pid].off * otri, otri);

                if (qid < pid) {
                    C_DGEMM('t', 'n', lenQ, otri, lenP, 1.0, Vp_tile.data(), lenQ, Tp.data() + pblks[pid].off * otri,
                            otri, 1.0, Sp.data() + pblks[qid].off * otri, otri);
                    C_DGEMM('t', 'n', lenQ, otri, lenP, 1.0, Vm_tile.data(), lenQ, Tm.data() + pblks[pid].off * otri,
                            otri, 1.0, Am.data() + pblks[qid].off * otri, otri);
                }
            }
        }

#pragma omp parallel for schedule(static)
        for (long int pid = 0; pid < npblks; ++pid) {
            const long int A = pblks[pid].A, B = pblks[pid].B;
            const long int a0 = blk_off[A], a1 = blk_off[A + 1];
            const long int b0 = blk_off[B], b1 = blk_off[B + 1];
            long int pl = pblks[pid].off;
            for (long int a = a0; a < a1; ++a) {
                const long int bmax = (A == B) ? (a + 1) : b1;
                for (long int b = b0; b < bmax; ++b, ++pl) {
                    const double *s_row = Sp.data() + pl * otri;
                    const double *a_row = Am.data() + pl * otri;
                    double *r_ab = r2_ptr + (a * v + b) * oo;
                    double *r_ba = r2_ptr + (b * v + a) * oo;
                    long int ij = 0;
                    for (long int i = 0; i < o; ++i) {
                        for (long int j = 0; j <= i; ++j, ++ij) {
                            const double sp = s_row[ij] + a_row[ij];
                            const double sm = s_row[ij] - a_row[ij];
                            r_ab[i * o + j] += sp;
                            if (i != j) r_ab[j * o + i] += sm;
                            if (a != b) {
                                r_ba[i * o + j] += sm;
                                if (i != j) r_ba[j * o + i] += sp;
                            }
                        }
                    }
                }
            }
        }

        add_t1_dressing();
    }

    if (!r2_in_core_) {
        psio->write_entry(PSIF_DCC_R2, "residual", (char *)&tempv[0], static_cast<size_t>(oovv) * sizeof(double));
        psio->close(PSIF_DCC_R2, 1);
    }
}

}  // namespace fnocc
}  // namespace psi
