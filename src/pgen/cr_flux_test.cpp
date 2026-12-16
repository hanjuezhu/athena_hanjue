//========================================================================================
// Athena++ astrophysical MHD code. See LICENSE for details.
//========================================================================================
//! \file cr_flux_test.cpp
//! \brief One-block periodic test of CR transport and momentum/heat exchange.

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "../athena.hpp"
#include "../coordinates/coordinates.hpp"
#include "../cr/cr.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  if (!CR_ENABLED || !MAGNETIC_FIELDS_ENABLED ||
      pmy_mesh->nbtotal != 1 || block_size.nx2 != 1 || block_size.nx3 != 1 ||
      !pcr->flux_threshold) {
    std::stringstream msg;
    msg << "cr_flux_test requires one 1-D MHD block with flux_threshold or comoving.";
    ATHENA_ERROR(msg);
  }
  const Real bx = pin->GetReal("problem", "bx"), by = pin->GetReal("problem", "by");
  const Real bz = pin->GetReal("problem", "bz"), u0 = pin->GetReal("problem", "ux");
  const Real du = pin->GetOrAddReal("problem", "ux_slope", 0.0);
  const Real de = pin->GetOrAddReal("problem", "e_slope", 0.0);
  const Real df = pin->GetOrAddReal("problem", "fx_slope", 0.0);
  const Real uy = pin->GetReal("problem", "uy"), uz = pin->GetReal("problem", "uz");
  const Real fx = pin->GetReal("problem", "fx"), fy = pin->GetReal("problem", "fy");
  const Real fz = pin->GetReal("problem", "fz");
  const Real peak = pin->GetReal("problem", "peak");
  const Real quad = pin->GetReal("problem", "quad");
  const Real ec = pin->GetOrAddReal("problem", "e_cos", 0.0);
  const Real fc = pin->GetOrAddReal("problem", "fx_cos", 0.0);
  const Real fs = pin->GetOrAddReal("problem", "fx_sin", 0.0);
  const bool beams = pin->GetOrAddBoolean("problem", "crossing_beams", false);
  const bool cone_test = pin->GetOrAddBoolean("problem", "cone_test", false);
  const Real rho0 = pin->GetReal("problem", "rho");
  const Real dc = pin->GetOrAddReal("problem", "rho_cos", 0.0);
  const Real seed = pin->GetOrAddReal("problem", "sound_seed", 0.0);
  const Real mode = pin->GetOrAddReal("problem", "sound_mode", 32.0);
  const Real side = pin->GetOrAddReal("problem", "sound_direction", 1.0);
  const Real e0 = pin->GetOrAddReal("problem", "e0", 1.0);
  const bool saturated = pin->GetOrAddBoolean("problem", "saturated", false);
  if ((seed != 0 || saturated) && !pcr->comoving) {
    std::stringstream msg;
    msg << "sound_seed and saturated require comoving.";
    ATHENA_ERROR(msg);
  }
  const int k = ks, j = js;
  auto &u = phydro->u;
  auto &cr = pcr->u_cr;
  for (int i=is; i<=ie; ++i) {
    const Real x = pcoord->x1v(i);
    const Real phase = 2.0*std::acos(-1.0)*x;
    const Real dr = seed*std::cos(mode*phase);
    const Real rho = rho0*(1.0+dc*std::cos(phase)+dr);
    const Real cs2 = NON_BAROTROPIC_EOS ? peos->GetGamma()/rho0 :
        SQR(peos->GetIsoSoundSpeed());
    const Real ux = u0 + du*x + side*std::sqrt(cs2 + 2.0*e0/(9.0*rho0))*dr;
    pfield->b.x1f(k,j,i) = bx;
    pfield->b.x2f(k,j,i) = pfield->b.x2f(k,j+1,i) = by;
    pfield->b.x3f(k,j,i) = pfield->b.x3f(k+1,j,i) = bz;
    u(IDN,k,j,i) = rho;
    u(IM1,k,j,i) = rho*ux;
    u(IM2,k,j,i) = rho*uy;
    u(IM3,k,j,i) = rho*uz;
    if (NON_BAROTROPIC_EOS) {
      u(IEN,k,j,i) = (1.0+peos->GetGamma()*dr)/(peos->GetGamma()-1.0)
                   + 0.5*(bx*bx+by*by+bz*bz) + 0.5*rho*(ux*ux+uy*uy+uz*uz);
    }
    cr(CRE,k,j,i) = e0 + peak*std::exp(-40.0*x*x) + ((i-is)%4 < 2 ? quad : -quad);
    cr(CRE,k,j,i) += de*x + ec*std::cos(phase);
    cr(CRE,k,j,i) *= 1.0 + (2.0/3.0)*dr;
    cr(CRF1,k,j,i) = (fx + df*x + fc*std::cos(phase) + fs*std::sin(phase))/pcr->vmax;
    if (saturated)
      cr(CRF1,k,j,i) = (4.0/3.0)*cr(CRE,k,j,i)*std::abs(bx)/
                       (std::sqrt(rho)*pcr->vmax);
    if (beams) {
      // Two positive counterpropagating eigenmodes on a nearly empty background.
      const Real right = std::exp(-0.5*SQR((x+0.16)/0.028));
      const Real left = 0.7*std::exp(-0.5*SQR((x-0.16)/0.028));
      cr(CRE,k,j,i) = 1.e-9 + right + left;
      cr(CRF1,k,j,i) = (right - left)/std::sqrt(3.0);
    }
    if (cone_test) {
      // In cell 3, separate E and F slopes send out more of the weak
      // right-moving mode than is available in that cell.
      const int m = (i-is)%8;
      cr(CRE,k,j,i) = m < 3 ? 1.0 : (m == 3 ? 2.0 : 3.0);
      cr(CRF1,k,j,i) = -0.999*(m < 3 ? 1.0 : 2.0)/std::sqrt(3.0);
    }
    cr(CRF2,k,j,i) = fy/pcr->vmax;
    cr(CRF3,k,j,i) = fz/pcr->vmax;
    if (pcr->comoving) cr(CRE,k,j,i) += ux*cr(CRF1,k,j,i)/pcr->vmax;
  }
  pfield->b.x1f(k,j,ie+1) = bx;
}

void Mesh::UserWorkAfterLoop(ParameterInput *) {
  MeshBlock *b = my_blocks(0);
  auto &u = b->phydro->u;
  auto &cr = b->pcr->u_cr;
  const int k = b->ks, j = b->js;
  std::ofstream file("cr_flux_test.dat");
  file << std::setprecision(17) << "# x E " << (b->pcr->comoving ? "fx fy fz" : "Fx Fy Fz")
       << " rho mx my mz Eg Qstream Gx Gy Gz\n";
  for (int i=b->is; i<=b->ie; ++i) {
    Real e = cr(CRE,k,j,i);
    if (b->pcr->comoving)
      e -= (u(IM1,k,j,i)/u(IDN,k,j,i))*cr(CRF1,k,j,i)/b->pcr->vmax;
    file << b->pcoord->x1v(i) << " " << e;
    for (int n=0; n<3; ++n) file << " " << b->pcr->vmax*cr(CRF1+n,k,j,i);
    for (int n=0; n<NHYDRO; ++n) file << " " << u(n,k,j,i);
    if (!NON_BAROTROPIC_EOS) file << " 0";
    file << " " << b->pcr->q_cr_gas_stream(k,j,i);
    for (int n=0; n<3; ++n) file << " " << b->pcr->cr_force_src(n,k,j,i);
    file << "\n";
  }
}
