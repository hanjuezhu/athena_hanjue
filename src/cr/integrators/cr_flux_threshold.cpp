//========================================================================================
// Athena++ astrophysical MHD code. See LICENSE for details.
//========================================================================================
//! \file cr_flux_threshold.cpp
//! \brief Local linear excess-flux closure for Newtonian CR MHD.

#include <cmath>
#include <limits>
#include <sstream>

#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "../../mesh/mesh.hpp"
#include "../../utils/utils.hpp"
#include "../cr.hpp"
#include "cr_integrators.hpp"

namespace {
constexpr Real gamma_cr = 4.0/3.0;

// Work in the field frame. F is the physical lab flux, not Athena's F/c.
// J is the impulse delivered to the gas. With r=1/rho (zero for fixed gas),
// the final gas velocity is u+rJ. At a trial final energy e, solve
//   J = dt (sigma/c) [F - c^2 J - gamma_cr e (u + rJ + v_s)]
// on the active parallel branch and both transverse axes. The parallel
// component vanishes inside the Alfven interval. v_s is zero transversely.
struct Exchange {
  Real impulse[3], drift, energy;
};

bool SolveExchange(Real e0, const Real f[3], const Real u[3], const Real sigma[3],
                   Real c, Real va, Real r, Real dt, Exchange &out) {
  if (!(e0 >= 0.0 && dt > 0.0 && std::isfinite(va))) return false;
  Real inverse[3];
  for (int n=0; n<3; ++n) {
    if (!(sigma[n] >= 0.0 && std::isfinite(sigma[n]))) return false;
    inverse[n] = sigma[n] == 0.0 ? 0.0 : 1.0/(c*c + (c/sigma[n])/dt);
  }

  // Scalar Newton solve for e. The energy transferred to gas is exactly
  // the kinetic increment plus va*|J_parallel|. Re-select the branch on
  // every iteration since transverse work can move the threshold.
  Real e = e0;
  for (int iter=0; iter<20; ++iter) {
    const Real h = gamma_cr * e;
    const Real excess = f[0] - h*u[0];
    const bool active = std::abs(excess) > h*va && inverse[0] > 0.0;
    out.drift = active ? std::copysign(va, excess) : 0.0;
    Real residual = e - e0, derivative = 1.0;
    for (int n=0; n<3; ++n) {
      const Real w = u[n] + (n == 0 ? out.drift : 0.0);
      const Real a = (n == 0 && !active) ? 0.0 : inverse[n]/(1.0 + h*r*inverse[n]);
      const Real j = a * (f[n] - h*w);
      out.impulse[n] = j;
      residual += (w + 0.5*r*j)*j;
      derivative -= gamma_cr * a * (w + r*j)*(w + r*j);
    }
    if (!(derivative > 0.0 && std::isfinite(residual))) return false;
    if (std::abs(residual) <= 16*std::numeric_limits<Real>::epsilon()*(e0 + e)) {
      out.energy = e;
      return true;
    }
    e -= residual/derivative;
    if (!(e >= 0.0 && std::isfinite(e))) return false;
  }
  return false;
}
}  // namespace

void CRIntegrator::AddFluxThresholdSource(MeshBlock *pmb, Real dt, AthenaArray<Real> &u,
                                          AthenaArray<Real> &bcc, AthenaArray<Real> &cr) {
  CosmicRay *p = pmb->pcr;
  const Real c = p->vmax;
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        const Real bx = bcc(IB1,k,j,i), by = bcc(IB2,k,j,i), bz = bcc(IB3,k,j,i);
        const Real bxy = std::sqrt(bx*bx + by*by), b = std::sqrt(bxy*bxy + bz*bz);
        const Real st = b > 0.0 ? bxy/b : 1.0, ct = b > 0.0 ? bz/b : 0.0;
        const Real sp = bxy > 0.0 ? by/bxy : 0.0, cp = bxy > 0.0 ? bx/bxy : 1.0;
        const Real rho = u(IDN,k,j,i), va = b/std::sqrt(rho);
        const Real r = p->src_flag > 0 ? 1.0/rho : 0.0;
        const Real e0 = cr(CRE,k,j,i);
        Real v[3], f[3], sigma[3];
        for (int n=0; n<3; ++n) {
          v[n] = u(IM1+n,k,j,i)/rho;
          f[n] = c * cr(CRF1+n,k,j,i);
          sigma[n] = p->sigma_diff(n,k,j,i);
        }
        RotateVec(st,ct,sp,cp,v[0],v[1],v[2]);
        RotateVec(st,ct,sp,cp,f[0],f[1],f[2]);
        Exchange result;
        // Check both streaming directions, including any transverse flow.
        const Real along = std::abs(v[0]) + va;
        const Real cmin = (4.0/std::sqrt(3.0)) *
            std::sqrt(along*along + v[1]*v[1] + v[2]*v[2]);
        if (!(c > cmin)
            || !SolveExchange(e0, f, v, sigma, c, va, r, dt, result)) {
          std::stringstream msg;
          msg << "flux_threshold source failed at block " << pmb->gid
              << " cell (" << i << "," << j << "," << k << "). Check vmax > "
              << cmin
              << ", positive state, timestep and finite nonnegative opacities."
              << std::endl;
          ATHENA_ERROR(msg);
        }

        Real *imp = result.impulse;
        Real drift[3] = {result.drift, 0.0, 0.0};
        Real relax[3], eq[3];
        for (int n=0; n<3; ++n) {
          // No parallel relaxation or equilibrium source inside the interval.
          const Real rate = (n == 0 && imp[0] == 0.0) ? 0.0 : sigma[n];
          relax[n] = -rate * (f[n] - c*c*imp[n]);
          eq[n] = rate * gamma_cr * result.energy * (v[n] + r*imp[n] + drift[n]);
        }
        p->q_cr_gas_stream(k,j,i) = va*std::abs(imp[0])/dt;
        p->q_cr_gas_total(k,j,i) = p->q_cr_gas_implicit(k,j,i) = (e0-result.energy)/dt;
        p->q_cr_gas_ecsource(k,j,i) = 0.0;
        InvRotateVec(st,ct,sp,cp,imp[0],imp[1],imp[2]);
        InvRotateVec(st,ct,sp,cp,drift[0],drift[1],drift[2]);
        InvRotateVec(st,ct,sp,cp,relax[0],relax[1],relax[2]);
        InvRotateVec(st,ct,sp,cp,eq[0],eq[1],eq[2]);
        for (int n=0; n<3; ++n) {
          p->v_adv(n,k,j,i) = drift[n];
          p->cr_force_src(n,k,j,i) = imp[n]/dt;
          p->cr_dfc_dt_src(n,k,j,i) = -c*imp[n]/dt;
          p->cr_dfc_dt_relax(n,k,j,i) = relax[n];
          p->cr_dfc_dt_eq(n,k,j,i) = eq[n];
          cr(CRF1+n,k,j,i) -= c*imp[n];
          if (p->src_flag > 0) u(IM1+n,k,j,i) += imp[n];
        }
        cr(CRE,k,j,i) = result.energy;
        if (NON_BAROTROPIC_EOS && p->src_flag > 0)
          u(IEN,k,j,i) += e0 - result.energy;
      }
    }
  }
}
