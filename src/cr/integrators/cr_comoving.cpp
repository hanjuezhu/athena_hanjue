//========================================================================================
// Athena++ astrophysical MHD code. See LICENSE for details.
//========================================================================================
//! \file cr_comoving.cpp
//! \brief Field-aligned 1-D conservative relaxation in gas-relative flux variables.

#include <cmath>
#include <sstream>

#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "../../mesh/mesh.hpp"
#include "../cr.hpp"
#include "cr_integrators.hpp"

void CRIntegrator::AddComovingSource(MeshBlock *pmb, Real dt, AthenaArray<Real> &u,
    const AthenaArray<Real> &bcc, AthenaArray<Real> &cr, int stage) {
  CosmicRay *p = pmb->pcr;
  const Real c = p->vmax, gamma = 4.0/3.0;
  const int k = pmb->ks, j = pmb->js;
  for (int i=pmb->is; i<=pmb->ie; ++i) {
    const Real rho = u(IDN,k,j,i), v = u(IM1,k,j,i)/rho;
    const Real r = p->src_flag > 0 ? 1.0/rho : 0.0;
    const Real a = std::abs(bcc(IB1,k,j,i))/std::sqrt(rho);
    const Real sigma = p->sigma_diff(0,k,j,i);
    const Real before = cr(CRE,k,j,i), f = c*cr(CRF1,k,j,i);
    const Real q = cr(CRF1,k,j,i)/c;
    Real z = before;
    if (p->rk2_impulse_work && stage == 2) {
      // Half the predictor impulse is already present. Recompute its kinetic
      // work at the new stage density and momentum, retaining its heat.
      const Real half = dt*p->cr_force_src(0,k,j,i);
      const Real work = dt*(p->q_cr_gas_total(k,j,i) - p->q_cr_gas_stream(k,j,i));
      z += work - (v-0.5*r*half)*half;
    }
    const Real e = z - v*q;
    const Real d = std::abs(f) - gamma*a*e;
    const Real slope = c*c - gamma*a*(a+r*std::abs(q));
    if (!(dt > 0 && rho > 0 && std::isfinite(rho) && std::isfinite(f) &&
          e >= 0 && std::isfinite(e) && sigma >= 0 && std::isfinite(sigma) &&
          c > std::sqrt(3.0)*gamma*a && slope > 0 &&
          bcc(IB2,k,j,i) == 0 && bcc(IB3,k,j,i) == 0 &&
          cr(CRF2,k,j,i) == 0 && cr(CRF3,k,j,i) == 0)) {
      std::stringstream msg;
      msg << "Invalid comoving state at block " << pmb->gid << " i=" << i
          << ". Check E=" << e << ", rho=" << rho << ", sigma=" << sigma
          << ", vmax > " << std::sqrt(3.0)*gamma*a << ", source slope=" << slope
          << " and zero transverse B and CR flux.";
      ATHENA_ERROR(msg);
    }

    // Backward Euler for the LINEAR scattering law G=K sign(f) (|f|-gamma a E)_+.
    // The kinetic work is integrated exactly in the impulse J. Eliminating
    // E' and u' leaves one positive scalar root, with no iteration or sign guess.
    const bool active = d > 0 && sigma > 0;
    Real impulse = 0.0, f1 = f, e1 = e;
    if (active) {
      const Real inv = (c/sigma)/dt;  // 1/(K dt)
      const Real b = slope + inv;
      const Real mag = 2*d/(b + std::sqrt(b*b + 2*gamma*a*r*d));
      impulse = std::copysign(mag,f);
      e1 = e - (a + r*std::abs(q) - 0.5*r*mag)*mag;
      // Use the final excess to avoid loss of accuracy at very large K dt.
      f1 = inv < slope ? std::copysign(gamma*a*e1 + inv*mag, f) : f-c*c*impulse;
      if (!(e1 >= 0 && std::isfinite(e1) && std::isfinite(f1) && mag <= std::abs(q)
            + 1.e-14*std::abs(q))) {
        std::stringstream msg;
        msg << "Inadmissible comoving source step at block " << pmb->gid << " i=" << i;
        ATHENA_ERROR(msg);
      }
    }
    const Real heat = a*std::abs(impulse);
    const Real transfer = (before-z) + (v+0.5*r*impulse)*impulse + heat;
    cr(CRE,k,j,i) = before - transfer;
    cr(CRF1,k,j,i) = f1/c;
    if (p->src_flag > 0) {
      u(IM1,k,j,i) += impulse;
      // The isothermal reservoir removes the heat. There is no gas energy slot.
      if (NON_BAROTROPIC_EOS) u(IEN,k,j,i) += transfer;
    }
    p->q_cr_gas_total(k,j,i) = p->q_cr_gas_implicit(k,j,i) = transfer/dt;
    p->q_cr_gas_stream(k,j,i) = heat/dt;
    p->q_cr_gas_ecsource(k,j,i) = 0.0;
    const Real drift = active ? std::copysign(a,f) : 0.0;
    for (int n=0; n<3; ++n) {
      p->v_adv(n,k,j,i) = n == 0 ? drift : 0.0;
      p->cr_force_src(n,k,j,i) = n == 0 ? impulse/dt : 0.0;
      p->cr_dfc_dt_src(n,k,j,i) = n == 0 ? -c*impulse/dt : 0.0;
      p->cr_dfc_dt_relax(n,k,j,i) = n == 0 && active ? -sigma*f1 : 0.0;
      p->cr_dfc_dt_eq(n,k,j,i) = n == 0 ? sigma*gamma*e1*drift : 0.0;
    }
  }
}
