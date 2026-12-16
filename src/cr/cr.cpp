//======================================================================================
// Athena++ astrophysical MHD code
// Copyright (C) 2014 James M. Stone  <jmstone@princeton.edu>
//
// This program is free software: you can redistribute and/or modify it under the terms
// of the GNU General Public License (GPL) as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
//
// You should have received a copy of GNU GPL in the file LICENSE included in the code
// distribution.  If not see <http://www.gnu.org/licenses/>.
//======================================================================================
//! \file cr.cpp
//  \brief implementation of functions in cosmic ray class
//======================================================================================

// C headers

// C++ headers
#include <cstdio>  // fopen and fwrite
#include <iostream>  // cout
#include <sstream>  // msg
#include <stdexcept> // runtime erro

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "cr.hpp"
#include "integrators/cr_integrators.hpp"

// constructor, initializes data structures and parameters

// The default opacity function.

// This function also needs to set the streaming velocity
// This is needed to calculate the work term
inline void DefaultOpacity(MeshBlock *pmb, AthenaArray<Real> &u_cr,
              AthenaArray<Real> &prim, AthenaArray<Real> &bcc) {
  // set the default opacity to be a large value in the default hydro case
  CosmicRay *pcr=pmb->pcr;
  int kl=pmb->ks, ku=pmb->ke;
  int jl=pmb->js, ju=pmb->je;
  int il=pmb->is-1, iu=pmb->ie+1;
  if (pmb->block_size.nx2 > 1) {
    jl -= 1;
    ju += 1;
  }
  if (pmb->block_size.nx3 > 1) {
    kl -= 1;
    ku += 1;
  }
  Real invlim = 1.0/pcr->vmax;
  for(int k=kl; k<=ku; ++k) {
    for(int j=jl; j<=ju; ++j) {
#pragma omp simd
      for(int i=il; i<=iu; ++i) {
        pcr->sigma_diff(0,k,j,i) = pcr->max_opacity;
        pcr->sigma_diff(1,k,j,i) = pcr->max_opacity;
        pcr->sigma_diff(2,k,j,i) = pcr->max_opacity;
      }
    }
  }

  // The threshold source rotates with the stage field directly. No gradient
  // opacity is needed, even on the faces next to a singleton dimension.
  if (pcr->flux_threshold) return;

  // Need to calculate the rotation matrix
  // We need this to determine the direction of rotation velocity
  if (MAGNETIC_FIELDS_ENABLED && (pcr->stream_flag > 0)) {
    //First, calculate B_dot_grad_Pc
    for(int k=kl; k<=ku; ++k) {
      for(int j=jl; j<=ju; ++j) {
      // diffusion coefficient is calculated with respect to B direction
      // Use a simple estimate of Grad Pc

        // x component
        pmb->pcoord->CenterWidth1(k,j,il-1,iu+1,pcr->cwidth);
        for(int i=il; i<=iu; ++i) {
          Real distance = 0.5*(pcr->cwidth(i-1) + pcr->cwidth(i+1))
                         + pcr->cwidth(i);
          Real dprdx=(u_cr(CRE,k,j,i+1) - u_cr(CRE,k,j,i-1))/3.0;
          dprdx /= distance;
          pcr->sigma_adv(0,k,j,i) = dprdx;
        }
        // y component
        pmb->pcoord->CenterWidth2(k,j-1,il,iu,pcr->cwidth1);
        pmb->pcoord->CenterWidth2(k,j,il,iu,pcr->cwidth);
        pmb->pcoord->CenterWidth2(k,j+1,il,iu,pcr->cwidth2);

        for(int i=il; i<=iu; ++i) {
          Real distance = 0.5*(pcr->cwidth1(i) + pcr->cwidth2(i))
                         + pcr->cwidth(i);
          Real dprdy=(u_cr(CRE,k,j+1,i) - u_cr(CRE,k,j-1,i))/3.0;
          dprdy /= distance;
          pcr->sigma_adv(1,k,j,i) = dprdy;
        }
        // z component
        pmb->pcoord->CenterWidth3(k-1,j,il,iu,pcr->cwidth1);
        pmb->pcoord->CenterWidth3(k,j,il,iu,pcr->cwidth);
        pmb->pcoord->CenterWidth3(k+1,j,il,iu,pcr->cwidth2);

        for(int i=il; i<=iu; ++i) {
          Real distance = 0.5*(pcr->cwidth1(i) + pcr->cwidth2(i))
                          + pcr->cwidth(i);
          Real dprdz=(u_cr(CRE,k+1,j,i) -  u_cr(CRE,k-1,j,i))/3.0;
          dprdz /= distance;
          pcr->sigma_adv(2,k,j,i) = dprdz;
        }

        for(int i=il; i<=iu; ++i) {
          // Now calculate the angles of B
          Real bxby = std::sqrt(bcc(IB1,k,j,i)*bcc(IB1,k,j,i) +
                           bcc(IB2,k,j,i)*bcc(IB2,k,j,i));
          Real btot = std::sqrt(bcc(IB1,k,j,i)*bcc(IB1,k,j,i) +
                           bcc(IB2,k,j,i)*bcc(IB2,k,j,i) +
                           bcc(IB3,k,j,i)*bcc(IB3,k,j,i));

          if (btot > TINY_NUMBER) {
            pcr->b_angle(0,k,j,i) = bxby/btot;
            pcr->b_angle(1,k,j,i) = bcc(IB3,k,j,i)/btot;
          } else {
            pcr->b_angle(0,k,j,i) = 1.0;
            pcr->b_angle(1,k,j,i) = 0.0;
          }
          if (bxby > TINY_NUMBER) {
            pcr->b_angle(2,k,j,i) = bcc(IB2,k,j,i)/bxby;
            pcr->b_angle(3,k,j,i) = bcc(IB1,k,j,i)/bxby;
          } else {
            pcr->b_angle(2,k,j,i) = 0.0;
            pcr->b_angle(3,k,j,i) = 1.0;
          }

          Real va = std::sqrt(btot*btot/prim(IDN,k,j,i));
          if (va < TINY_NUMBER) {
            pcr->sigma_adv(0,k,j,i) = pcr->max_opacity;
          } else {
            Real b_grad_pc = bcc(IB1,k,j,i) * pcr->sigma_adv(0,k,j,i)
                           + bcc(IB2,k,j,i) * pcr->sigma_adv(1,k,j,i)
                           + bcc(IB3,k,j,i) * pcr->sigma_adv(2,k,j,i);
            pcr->sigma_adv(0,k,j,i) = std::abs(b_grad_pc)/(btot * va * (1.0 + 1.0/3.0)
                                               * invlim * u_cr(CRE,k,j,i));
          }
          pcr->sigma_adv(1,k,j,i) = pcr->max_opacity;
          pcr->sigma_adv(2,k,j,i) = pcr->max_opacity;
        }
      }
    }
  } else {
    for(int k=kl; k<=ku; ++k) {
      for(int j=jl; j<=ju; ++j) {
#pragma omp simd
        for(int i=il; i<=iu; ++i) {
          pcr->sigma_adv(0,k,j,i) = pcr->max_opacity;
          pcr->sigma_adv(1,k,j,i) = pcr->max_opacity;
          pcr->sigma_adv(2,k,j,i) = pcr->max_opacity;

          pcr->v_adv(0,k,j,i) = 0.0;
          pcr->v_adv(1,k,j,i) = 0.0;
          pcr->v_adv(2,k,j,i) = 0.0;
        }
      }
    }
  }
}

inline void DefaultStreaming(MeshBlock *pmb, AthenaArray<Real> &u_cr,
             AthenaArray<Real> &prim, AthenaArray<Real> &bcc,
             AthenaArray<Real> &grad_pc, int k, int j, int is, int ie) {
  CosmicRay *pcr=pmb->pcr;
  if (pcr->flux_threshold) return;
  Real invlim = 1.0/pcr->vmax;

  for(int i=is; i<=ie; ++i) {
    Real inv_sqrt_rho = 1.0/std::sqrt(prim(IDN,k,j,i));
    Real bsq = bcc(IB1,k,j,i)*bcc(IB1,k,j,i)
              +bcc(IB2,k,j,i)*bcc(IB2,k,j,i)
              +bcc(IB3,k,j,i)*bcc(IB3,k,j,i);

    Real b_grad_pc = bcc(IB1,k,j,i) * grad_pc(0,k,j,i)
                   + bcc(IB2,k,j,i) * grad_pc(1,k,j,i)
                   + bcc(IB3,k,j,i) * grad_pc(2,k,j,i);

    Real va1 = bcc(IB1,k,j,i) * inv_sqrt_rho;
    Real va2 = bcc(IB2,k,j,i) * inv_sqrt_rho;
    Real va3 = bcc(IB3,k,j,i) * inv_sqrt_rho;

    Real va = std::sqrt(bsq) * inv_sqrt_rho;
    Real dpc_sign = 0.0;

    if (b_grad_pc > TINY_NUMBER) dpc_sign = 1.0;
    else if (-b_grad_pc > TINY_NUMBER) dpc_sign = -1.0;

    if (pcr->stream_flag > 0) {
      pcr->v_adv(0,k,j,i) = -va1 * dpc_sign;
      pcr->v_adv(1,k,j,i) = -va2 * dpc_sign;
      pcr->v_adv(2,k,j,i) = -va3 * dpc_sign;
      if (va > TINY_NUMBER) {
        pcr->sigma_adv(0,k,j,i) = std::abs(b_grad_pc)/(std::sqrt(bsq) * va *
                               (4.0/3.0) * invlim * u_cr(CRE,k,j,i));
        pcr->sigma_adv(1,k,j,i) = pcr->max_opacity;
        pcr->sigma_adv(2,k,j,i) = pcr->max_opacity;
      }
    } else {
      pcr->v_adv(0,k,j,i) = 0.0;
      pcr->v_adv(1,k,j,i) = 0.0;
      pcr->v_adv(2,k,j,i) = 0.0;
      pcr->sigma_adv(0,k,j,i)  = pcr->max_opacity;
      pcr->sigma_adv(1,k,j,i)  = pcr->max_opacity;
      pcr->sigma_adv(2,k,j,i)  = pcr->max_opacity;
    }
  }
}

CosmicRay::CosmicRay(MeshBlock *pmb, ParameterInput *pin):
    pmy_block(pmb), u_cr(NCR,pmb->ncells3,pmb->ncells2,pmb->ncells1),
    u_cr1(NCR,pmb->ncells3,pmb->ncells2,pmb->ncells1),
    coarse_cr_(NCR,pmb->ncc3, pmb->ncc2, pmb->ncc1,
               (pmb->pmy_mesh->multilevel ? AthenaArray<Real>::DataStatus::allocated :
                AthenaArray<Real>::DataStatus::empty)),
    sigma_diff(3,pmb->ncells3,pmb->ncells2,pmb->ncells1),
    sigma_adv(3,pmb->ncells3,pmb->ncells2,pmb->ncells1),
    v_adv(3,pmb->ncells3,pmb->ncells2,pmb->ncells1),
    v_diff(3,pmb->ncells3,pmb->ncells2,pmb->ncells1),
    // constructor overload resolution of non-aggregate class type AthenaArray<Real>
    flux{ {NCR, pmb->ncells3, pmb->ncells2, pmb->ncells1+1},
      {NCR,pmb->ncells3, pmb->ncells2+1, pmb->ncells1,
       (pmb->pmy_mesh->f2 ? AthenaArray<Real>::DataStatus::allocated :
        AthenaArray<Real>::DataStatus::empty)},
      {NCR,pmb->ncells3+1, pmb->ncells2, pmb->ncells1,
       (pmb->pmy_mesh->f3 ? AthenaArray<Real>::DataStatus::allocated :
        AthenaArray<Real>::DataStatus::empty)}
    },
    cr_bvar(pmb, &u_cr, &coarse_cr_, flux, true),
    UserSourceTerm_{} {
  Mesh *pm = pmy_block->pmy_mesh;
  pmb->RegisterMeshBlockData(u_cr);
  // "Enroll" in S/AMR by adding to vector of tuples of pointers in MeshRefinement class
  if (pm->multilevel) {
    refinement_idx = pmy_block->pmr->AddToRefinement(&u_cr, &coarse_cr_);
  }
  cr_source_defined = false;
  cr_bvar.bvar_index = pmb->pbval->bvars.size();
  pmb->pbval->bvars.push_back(&cr_bvar);
  pmb->pbval->bvars_main_int.push_back(&cr_bvar);

  vmax = pin->GetOrAddReal("cr", "vmax", 1.0);
  vlim = pin->GetOrAddReal("cr", "vlim", 0.9);
  max_opacity = pin->GetOrAddReal("cr", "max_opacity", BIG_NUMBER);
  stream_flag = pin->GetOrAddInteger("cr", "vs_flag", 1);
  src_flag = pin->GetOrAddInteger("cr", "src_flag", 1);
  const std::string closure = pin->GetOrAddString("cr", "streaming_closure", "jiang_oh");
  comoving = (closure == "comoving");
  longitudinal_hll = pin->GetOrAddBoolean("cr", "longitudinal_hll", false);
  if (longitudinal_hll && (!comoving || NON_BAROTROPIC_EOS ||
                           std::string(RIEMANN_SOLVER) != "hlld")) {
    std::stringstream msg;
    msg << "longitudinal_hll requires the isothermal HLLD build and comoving.";
    ATHENA_ERROR(msg);
  }
  streaming_dissipation = pin->GetOrAddBoolean("cr", "streaming_dissipation", false);
  if (streaming_dissipation && (!comoving || GENERAL_EOS)) {
    std::stringstream msg;
    msg << "streaming_dissipation requires cr/streaming_closure=comoving "
        << "and an isothermal or ideal gas.";
    ATHENA_ERROR(msg);
  }
  flux_threshold = comoving || (closure == "flux_threshold");
  full_signal_speed = pin->GetOrAddBoolean("cr", "full_signal_speed", flux_threshold);
  characteristic_plm = pin->GetOrAddBoolean("cr", "characteristic_plm", false);
  wave_limiter = pin->GetOrAddBoolean("cr", "wave_limiter", false);
  rk2_impulse_work = pin->GetOrAddBoolean("cr", "rk2_impulse_work", false);
  if (rk2_impulse_work && (!flux_threshold || !NON_BAROTROPIC_EOS || src_flag <= 0 ||
      pm->orbital_advection != 0 || pin->GetOrAddString("time", "integrator", "vl2")
      != "rk2")) {
    std::stringstream msg;
    msg << "rk2_impulse_work requires energy-evolving flux_threshold with feedback, "
        << "RK2 and no orbital advection." << std::endl;
    ATHENA_ERROR(msg);
  }
  const std::string law = pin->GetOrAddString("cr", "threshold_law", "linear");
  quadratic_threshold = (law == "quadratic");
  if (comoving) {
    const int order = pin->GetOrAddInteger("time", "cr_xorder", 2);
    const auto scheme = pin->GetOrAddString("time", "integrator", "vl2");
    if (pm->ndim != 1 || pm->multilevel || pm->orbital_advection != 0 ||
        std::string(COORDINATE_SYSTEM) != "cartesian" ||
        law != "linear" || (order != 1 && order != 2) ||
        (scheme != "vl2" && scheme != "rk2")) {
      std::stringstream msg;
      msg << "comoving needs 1-D single-level Cartesian MHD, no orbital "
          << "advection, linear law, cr_xorder 1 or 2 and vl2 or rk2.";
      ATHENA_ERROR(msg);
    }
  }
  nlld_prefactor = pin->GetOrAddReal("cr", "nlld_prefactor", 0.0);
  if (law != "linear" && !quadratic_threshold) {
    std::stringstream msg;
    msg << "Unknown cr/threshold_law '" << law << "'. Choose linear or quadratic.";
    ATHENA_ERROR(msg);
  }
  if (quadratic_threshold && (!flux_threshold || !NON_BAROTROPIC_EOS ||
      !(nlld_prefactor > 0.0) || !std::isfinite(nlld_prefactor))) {
    std::stringstream msg;
    msg << "quadratic requires flux_threshold, gas pressure and a positive finite "
        << "cr/nlld_prefactor in code units." << std::endl;
    ATHENA_ERROR(msg);
  }
  if ((characteristic_plm || wave_limiter) && (!flux_threshold || pm->ndim != 1 ||
      (characteristic_plm && wave_limiter) ||
      std::string(COORDINATE_SYSTEM) != "cartesian" ||
      pin->GetOrAddInteger("time", "cr_xorder", 2) != 2)) {
    std::stringstream msg;
    msg << "Choose at most one of characteristic_plm and wave_limiter. Both require "
        << "1-D Cartesian flux_threshold and cr_xorder=2.";
    ATHENA_ERROR(msg);
  }
  if (!flux_threshold && closure != "jiang_oh") {
    std::stringstream msg;
    msg << "Unknown cr/streaming_closure '" << closure
        << "'. Choose jiang_oh, flux_threshold or comoving." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (flux_threshold && (!MAGNETIC_FIELDS_ENABLED || RELATIVISTIC_DYNAMICS
                         || stream_flag <= 0 || !full_signal_speed
                         || !(vmax > 0.0) || !std::isfinite(vmax))) {
    std::stringstream msg;
    msg << "flux_threshold requires Newtonian MHD, vs_flag > 0, "
        << "full_signal_speed=true and finite vmax > 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (flux_threshold) {
    if (pm->fluid_setup == FluidFormulation::fixed ||
        (pm->fluid_setup != FluidFormulation::evolve && src_flag > 0)) {
      std::stringstream msg;
      msg << "For prescribed gas with flux_threshold use hydro/active=background "
          << "and cr/src_flag=0 so CR transport sets the timestep." << std::endl;
      ATHENA_ERROR(msg);
    }
    sigma_adv.ZeroClear();
    v_adv.ZeroClear();
  }

  int nc1 = pmb->ncells1, nc2 = pmb->ncells2, nc3 = pmb->ncells3;
  b_grad_pc.NewAthenaArray(nc3, nc2, nc1);
  b_angle.NewAthenaArray(4, nc3, nc2, nc1);
  q_cr_gas_total.NewAthenaArray(nc3, nc2, nc1);
  q_cr_gas_implicit.NewAthenaArray(nc3, nc2, nc1);
  q_cr_gas_ecsource.NewAthenaArray(nc3, nc2, nc1);
  q_cr_gas_stream.NewAthenaArray(nc3, nc2, nc1);
  cr_grad_pc.NewAthenaArray(3, nc3, nc2, nc1);
  cr_dfc_dt_src.NewAthenaArray(3, nc3, nc2, nc1);
  cr_force_src.NewAthenaArray(3, nc3, nc2, nc1);
  cr_dfc_dt_relax.NewAthenaArray(3, nc3, nc2, nc1);
  cr_dfc_dt_eq.NewAthenaArray(3, nc3, nc2, nc1);
  q_cr_gas_total.ZeroClear();
  q_cr_gas_implicit.ZeroClear();
  q_cr_gas_ecsource.ZeroClear();
  q_cr_gas_stream.ZeroClear();
  cr_grad_pc.ZeroClear();
  cr_dfc_dt_src.ZeroClear();
  cr_force_src.ZeroClear();
  cr_dfc_dt_relax.ZeroClear();
  cr_dfc_dt_eq.ZeroClear();

  cwidth.NewAthenaArray(nc1);
  cwidth1.NewAthenaArray(nc1);
  cwidth2.NewAthenaArray(nc1);

  // set a default opacity function
  UpdateOpacity = DefaultOpacity;
  UpdateStreaming = DefaultStreaming;
  pcrintegrator = new CRIntegrator(this, pin);
}

void CosmicRay::EnrollOpacityFunction(CROpacityFunc MyOpacityFunction) {
  UpdateOpacity = MyOpacityFunction;
}

void CosmicRay::EnrollStreamingFunction(CRStreamingFunc MyStreamingFunction) {
  UpdateStreaming = MyStreamingFunction;
}

void CosmicRay::EnrollUserCRSource(CRSrcTermFunc my_func) {
  UserSourceTerm_ = my_func;
  cr_source_defined = true;
}
