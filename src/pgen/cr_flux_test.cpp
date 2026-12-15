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
  if (!CR_ENABLED || !MAGNETIC_FIELDS_ENABLED || !NON_BAROTROPIC_EOS ||
      pmy_mesh->nbtotal != 1 || block_size.nx2 != 1 || block_size.nx3 != 1 ||
      !pcr->flux_threshold) {
    std::stringstream msg;
    msg << "cr_flux_test requires one 1-D adiabatic MHD block with flux_threshold.";
    ATHENA_ERROR(msg);
  }
  const Real bx = pin->GetReal("problem", "bx"), by = pin->GetReal("problem", "by");
  const Real bz = pin->GetReal("problem", "bz"), ux = pin->GetReal("problem", "ux");
  const Real uy = pin->GetReal("problem", "uy"), uz = pin->GetReal("problem", "uz");
  const Real fx = pin->GetReal("problem", "fx"), fy = pin->GetReal("problem", "fy");
  const Real fz = pin->GetReal("problem", "fz");
  const Real peak = pin->GetReal("problem", "peak");
  const Real quad = pin->GetReal("problem", "quad");
  const Real rho = pin->GetReal("problem", "rho");
  const int k = ks, j = js;
  auto &u = phydro->u;
  auto &cr = pcr->u_cr;
  for (int i=is; i<=ie; ++i) {
    const Real x = pcoord->x1v(i);
    pfield->b.x1f(k,j,i) = bx;
    pfield->b.x2f(k,j,i) = pfield->b.x2f(k,j+1,i) = by;
    pfield->b.x3f(k,j,i) = pfield->b.x3f(k+1,j,i) = bz;
    u(IDN,k,j,i) = rho;
    u(IM1,k,j,i) = rho*ux;
    u(IM2,k,j,i) = rho*uy;
    u(IM3,k,j,i) = rho*uz;
    u(IEN,k,j,i) = 1.0/(peos->GetGamma()-1.0) + 0.5*(bx*bx+by*by+bz*bz)
                 + 0.5*rho*(ux*ux+uy*uy+uz*uz);
    cr(CRE,k,j,i) = 1.0 + peak*std::exp(-40.0*x*x) + ((i-is)%4 < 2 ? quad : -quad);
    cr(CRF1,k,j,i) = fx/pcr->vmax;
    cr(CRF2,k,j,i) = fy/pcr->vmax;
    cr(CRF3,k,j,i) = fz/pcr->vmax;
  }
  pfield->b.x1f(k,j,ie+1) = bx;
}

void Mesh::UserWorkAfterLoop(ParameterInput *) {
  MeshBlock *b = my_blocks(0);
  auto &u = b->phydro->u;
  auto &cr = b->pcr->u_cr;
  const int k = b->ks, j = b->js;
  std::ofstream file("cr_flux_test.dat");
  file << std::setprecision(17) << "# x E Fx Fy Fz rho mx my mz Eg Qstream Gx Gy Gz\n";
  for (int i=b->is; i<=b->ie; ++i) {
    file << b->pcoord->x1v(i) << " " << cr(CRE,k,j,i);
    for (int n=0; n<3; ++n) file << " " << b->pcr->vmax*cr(CRF1+n,k,j,i);
    for (int n=0; n<5; ++n) file << " " << u(n,k,j,i);
    file << " " << b->pcr->q_cr_gas_stream(k,j,i);
    for (int n=0; n<3; ++n) file << " " << b->pcr->cr_force_src(n,k,j,i);
    file << "\n";
  }
}
