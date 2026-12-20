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

#ifndef CCSD_H
#define CCSD_H

#include <cstdint>
#include <string>
#include <utility>

#include "psi4/psi4-dec.h"
#include "psi4/libiwl/iwl.h"
#include "psi4/libpsio/psio.hpp"
#include "psi4/libpsio/psio.h"
#include "psi4/libmints/wavefunction.h"
#include "psi4/psifiles.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libqt/qt.h"
#ifdef USING_LAPACK_MKL
#include <mkl.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

PSI_API int64_t Position(int64_t i, int64_t j);

namespace psi {
namespace fnocc {

/// timer_on for the guard's lifetime; timer_off runs even when an exception (e.g., not enough memory or
/// nonconvergence) unwinds the scope, else the next fnocc call in this process dies on "timer is already on"
class TimerGuard {
   public:
    explicit TimerGuard(std::string key) : key_(std::move(key)) { timer_on(key_); }
    ~TimerGuard() {
        try {
            timer_off(key_);
        } catch (...) {  // never throw from a destructor, possibly mid-unwind
        }
    }
    TimerGuard(const TimerGuard &) = delete;
    TimerGuard &operator=(const TimerGuard &) = delete;

   private:
    std::string key_;
};

// Portable RAII guard that pins BLAS to 1 thread across outer OpenMP regions.
// Uses compile-time MKL API when linked with MKL, otherwise resolves OpenBLAS or BLIS
// thread-control symbols dynamically via dlsym (zero extra link dependencies).
struct ScopedBlasSingleThread {
    int prev_mkl = 1;
    int prev_ob = 0;
    long prev_blis = 0;
    using ob_get_t = int (*)();
    using ob_set_t = void (*)(int);
    using blis_get_t = long (*)();
    using blis_set_t = void (*)(long);
    ob_set_t ob_set = nullptr;
    blis_set_t blis_set = nullptr;

    ScopedBlasSingleThread() {
#ifdef USING_LAPACK_MKL
        prev_mkl = mkl_get_max_threads();
        mkl_set_num_threads(1);
#elif defined(__unix__) || defined(__APPLE__)
        static ob_get_t s_ob_get = reinterpret_cast<ob_get_t>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
        static ob_set_t s_ob_set = reinterpret_cast<ob_set_t>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
        static blis_get_t s_blis_get = reinterpret_cast<blis_get_t>(dlsym(RTLD_DEFAULT, "bli_thread_get_num_threads"));
        static blis_set_t s_blis_set = reinterpret_cast<blis_set_t>(dlsym(RTLD_DEFAULT, "bli_thread_set_num_threads"));
        if (s_ob_get && s_ob_set) {
            prev_ob = s_ob_get();
            if (prev_ob > 1) {
                s_ob_set(1);
                ob_set = s_ob_set;
            }
        }
        if (s_blis_get && s_blis_set) {
            prev_blis = s_blis_get();
            if (prev_blis > 1) {
                s_blis_set(1);
                blis_set = s_blis_set;
            }
        }
#endif
    }
    ~ScopedBlasSingleThread() {
#ifdef USING_LAPACK_MKL
        mkl_set_num_threads(prev_mkl);
#elif defined(__unix__) || defined(__APPLE__)
        if (ob_set) ob_set(prev_ob);
        if (blis_set) blis_set(prev_blis);
#endif
    }
};

std::tuple<SharedMatrix, SharedMatrix> spin_adapt(SharedMatrix ss, SharedMatrix os);

class CoupledCluster : public Wavefunction {
   public:
    CoupledCluster(std::shared_ptr<Wavefunction> reference_wavefunction, Options &options);
    ~CoupledCluster() override;

    double compute_energy() override;

   protected:
    int iter;
    int brueckner_iter;

    void common_init();
    void finalize();

    /// is t2 on disk or held in main memory?
    bool t2_on_disk;

    /// which cc method?
    bool mp2_only, mp3_only, mp4_only, isccsd;
    int ccmethod;

    /// flag for low-memory triples algorithm
    bool isLowMemory;

    /// Define "tasks" for QCI/CC/MP computations.
    /// Lists are created and populated that store functions to perform tensor contractions.
    void DefineTasks();
    void DefineLinearTasks();
    void DefineQuadraticTasks();
    int64_t ncctasks, nqtasks, nltasks;

    /// task parameters - not used currently
    struct CCTaskParams {
        int mtile, ntile, ktile;
    };
    CCTaskParams *CCParams, *CCSubParams1, *CCSubParams2, *QParams, *LParams;

    /// cc/qci/mp task
    struct CCTask {
        void (psi::fnocc::CoupledCluster::*func)(CCTaskParams);
        double flopcount;
        char *name;
    };
    CCTask *CCTasklist, *CCSubTasklist1, *CCSubTasklist2, *LTasklist, *QTasklist;

    /// solve qcisd/ccsd equations
    PsiReturnType CCSDIterations();

    /// SCS-MP2 function and variables
    void SCS_MP2();
    // WARNING! If FNO is in used, these energies at first neglect the FNO correction but add it later.
    double emp2, emp2_os, emp2_ss, emp2_os_fac, emp2_ss_fac;

    /// SCS-CCSD function and variables
    void SCS_CCSD();
    // WARNING! If FNO is in used, these energies at first neglect the FNO correction but add it later.
    double eccsd, eccsd_os, eccsd_ss, eccsd_os_fac, eccsd_ss_fac;

    /// cc or qci (t)
    PsiReturnType triples();
    PSI_API PsiReturnType lowmemory_triples();
    double et;

    /// mp4 triples
    void mp4_triples();
    double emp4_t;

    void WriteBanner();
    void WriteOptions();

    /// allocate memory
    virtual void AllocateMemory();

    /// some cc/qci diagrams
    void CPU_t1_vmeai(CCTaskParams params);
    void CPU_t1_vmeni(CCTaskParams params);
    void CPU_t1_vmaef(CCTaskParams params);
    void CPU_I1ab(CCTaskParams params);
    void CPU_I1pij_I1ia_lessmem(CCTaskParams params);
    void CPU_I2p_abci_refactored_term2(CCTaskParams params);

    /// linear diagrams for mp4
    void I2iabj_linear(CCTaskParams params);
    void I2iajb_linear(CCTaskParams params);
    void I2ijkl_linear(CCTaskParams params);
    void I2piajk_linear(CCTaskParams params);
    void CPU_t1_vmeni_linear(CCTaskParams params);
    void CPU_t1_vmaef_linear(CCTaskParams params);
    void CPU_I2p_abci_refactored_term1_linear(CCTaskParams params);
    void CPU_t1_vmeai_linear(CCTaskParams params);
    void Vabcd1_linear(CCTaskParams params);
    void Vabcd2_linear(CCTaskParams params);

    /// linear diagrams for mp4
    void I2iabj_quadratic(CCTaskParams params);
    void I2ijkl_quadratic(CCTaskParams params);
    void I2iajb_quadratic(CCTaskParams params);
    void CPU_I1ab_quadratic(CCTaskParams params);
    void CPU_I1pij_I1ia_lessmem_quadratic(CCTaskParams params);

    /// mp2
    void MP2();

    /// mp4(sdq)
    void MP4_SDQ();

    /// components of mp3 and mp4 energies
    double emp3_os, emp3_ss, emp3, emp4_sd_os, emp4_sd_ss, emp4_sd;
    double emp4_q_os, emp4_q_ss, emp4_q;

    /// Update t1
    void UpdateT1(int64_t iter);
    void UpdateT1_mp4(int64_t iter);

    /// Update t2
    void UpdateT2(int64_t iter);
    void UpdateT2_mp4(int64_t iter);

    /// evaluate energy
    double CheckEnergy();

    /// the n^6 cc/qci diagrams
    void I2ijkl(CCTaskParams params);
    void I2piajk(CCTaskParams params);
    void Vabcd1(CCTaskParams params);
    void Vabcd2(CCTaskParams params);
    void Vabcd(CCTaskParams params);
    void K(CCTaskParams params);
    void TwoJminusK(CCTaskParams params);

    /// DIIS functions
    void DIIS(double *c, int64_t nvec, int64_t n, int replace_diis_iter);
    void DIISOldVector(int64_t iter, int diis_iter, int replace_diis_iter);
    double DIISErrorVector(int diis_iter, int replace_diis_iter, int iter);
    void DIISNewAmplitudes(int diis_iter, int &replace_diis_iter);
    int64_t maxdiis;
    double *diisvec;
    bool diis_in_core_ = false;
    std::vector<std::vector<double>> diis_old_vecs_;
    std::vector<std::vector<double>> diis_err_vecs_;
    std::vector<double> diis_err_mat_;

    /// basic parameters
    int64_t ndoccact, ndocc, nvirt, nso, nmotemp, nmo, nfzc, nfzv, nvirt_no;

    /// available memory
    int64_t memory;

    /// maximum number of iterations
    int64_t maxiter;

    /// energy convergence
    double e_conv;

    /// amplitude convergence
    double r_conv;

    /// orbital energies
    double *eps;

    /// reference energy
    double escf;

    /// workspace buffers.
    double *integrals, *tempt, *tempv;

    /// t1 and t2 buffers
    double *tb, *t1;

    /// buffers for singles residual and a couple of tiny intermediates
    double *w1, *I1, *I1p;

    /// define tiling
    void DefineTilingCPU();
    int64_t ovtilesize, lastovtile, lastov2tile, ov2tilesize;
    int64_t tilesize, lasttile, maxelem;
    int64_t ntiles, novtiles, nov2tiles;
};

// DF CC class
class PSI_API DFCoupledCluster : public CoupledCluster {
   public:
    DFCoupledCluster(SharedWavefunction ref_wfn, Options &options);
    ~DFCoupledCluster() override;

    double compute_energy() override;

   protected:
    void finalize();

    /// CCSD iterations
    PsiReturnType CCSDIterations();

    void WriteBanner();

    /// allocate memory
    void AllocateMemory() override;

    /// update t1 amplitudes
    void UpdateT1();

    /// update t2 amplitudes
    virtual void UpdateT2();

    /// v^4 CC diagram
    virtual void Vabcd1();

    /// workspace buffers.
    double *Abij, *Sbij;

    /// check energy
    virtual double CheckEnergy();

    ///  3-index integrals for density fitting.
    bool ischolesky_;
    int64_t nQ;
    int64_t nQ_scf;
    double *Qov, *Qvv, *Qoo;
    void ThreeIndexIntegrals();

    /// more 3-index stuff for t1-transformed integrals
    double *Ca_L, *Ca_R, **Ca;
    double *Fij, *Fab, *Fia, *Fai;
    SharedMatrix H;

    /// FNO deltas for pair energies. Should in principle apply in non-DF case as well.
    SharedMatrix delta_pair_energies_ss, delta_pair_energies_os;

    /// generate t1-transformed 3-index integrals
    virtual void T1Integrals();
    /// generate t1-transformed Fock matrix
    virtual void T1Fock();

    /// one-time initialization of bare MO 3-index integrals, bare Fock, and cached intermediates
    void InitBareIntegrals();
    /// disk-free virtual-tiled DF-(T)
    PsiReturnType df_triples();

    bool bare_ints_ready_ = false;
    bool scf_bvv_incore_ = false;
    bool have_v_bare_abef_ = false;
    bool r2_in_core_ = false;
    bool qvo_in_core_ = false;
    bool e2iajb_in_core_ = false;

    std::vector<double> B0_oo_;        // (nQ, o, o) bare CC 3-index integrals
    std::vector<double> B0_vv_;        // (nQ, v, v) bare CC 3-index integrals
    std::vector<double> B0_vv_t_;      // (v, v, nQ) bare CC 3-index integrals (for fast Vabcd / triples)
    std::vector<double> Bscf_oo_;      // (nQ_scf, o, o)
    std::vector<double> Bscf_ov_;      // (nQ_scf, o, v)
    std::vector<double> Bscf_vv_;      // (nQ_scf, v, v) if scf_bvv_incore_
    std::vector<double> F0_oo_;        // (o, o) bare active Fock
    std::vector<double> F0_ov_;        // (o, v) bare active Fock
    std::vector<double> F0_vv_;        // (v, v) bare active Fock
    std::vector<double> R2_buf_;       // (o^2 v^2) in-core residual
    std::vector<double> qvo_buf_;      // (nQ, v, o) in-core T1-transformed qvo
    std::vector<double> E2iajb_buf_;   // (o*v, o*v) constant (ia|jb)
    std::vector<double> W_mnij_buf_;   // (o^4) saved sum_{cd} t(cd,ij) (mc|nd) for Vabcd1 t1 dressing
    std::unique_ptr<double[]> Vpm_abef_;  // (vtri, vtri) NUMA-interleaved static packed Vp (upper) & Vm (lower)
    size_t Vpm_abef_size_ = 0;
    std::vector<double> Vp_diag_;         // (vtri) diagonal of Vp
    std::vector<double> Vm_diag_;         // (vtri) diagonal of Vm
    std::unique_ptr<double[]> J_bcd_cache_;  // (o, v, v, v) NUMA-interleaved cached bare (mc|bd) for Path B t1-dressing
    size_t J_bcd_cache_size_ = 0;
    std::vector<double> vpm_tp_buf_, vpm_tm_buf_, vpm_s_buf_, vpm_a_buf_;
    std::unique_ptr<double[]> oovv_int_buf_;
    size_t oovv_int_buf_size_ = 0;
    std::vector<double> Y_Qdi_buf_, Y_pack_buf_, Qov_pack_buf_;
    bool j_bcd_tried_ = false;

    /// evaluate cc diagrams
    virtual void CCResidual();

    std::tuple<double, double, SharedMatrix, SharedMatrix> ComputePair(const std::string& name);

    /// SCS-MP2 function and variables
    virtual void SCS_MP2();

    /// SCS-CCSD function and variables
    virtual void SCS_CCSD();
};

// coupled pair class
class CoupledPair : public CoupledCluster {
   public:
    CoupledPair(std::shared_ptr<psi::Wavefunction> wfn, Options &options);
    ~CoupledPair() override;

    double compute_energy() override;

   protected:
    /// coupled pair iterations
    PsiReturnType CEPAIterations();

    /// free memory
    void finalize();

    /// pair energies
    void PairEnergy();
    double *pair_energy;

    /// what kind of coupled pair method?
    char *cepa_type;
    int cepa_level;

    /// check energy
    double CheckEnergy();

    /// check energy for coupled pair methods that have an energy functional
    double VariationalEnergy();
    double evar;

    /// update t1 amplitudes
    void UpdateT1();

    /// update t2 amplitudes
    void UpdateT2();

    /// scs functions
    void SCS_CEPA();

    /// compute opdm - only valid for cisd, acpf, aqcc, and cepa(0)
    void OPDM();

    /// banner
    void WriteBanner();
};
}
}

#endif
