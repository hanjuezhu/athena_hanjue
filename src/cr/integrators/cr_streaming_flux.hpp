#ifndef CR_INTEGRATORS_CR_STREAMING_FLUX_HPP_
#define CR_INTEGRATORS_CR_STREAMING_FLUX_HPP_
// Athena++ astrophysical MHD code. See LICENSE for details.
// Local HLL dissipation correction for the field-aligned active streaming branch.
// All moment fluxes use (Z, f/c), not (E, f) or (Z, f/c^2).

#include <algorithm>
#include <cmath>
#include <limits>

namespace cr_streaming {
template<typename T>
struct Face {
  T rho, u, e, fc;  // intrinsic energy and gas-frame flux divided by c
};

// The streaming threshold is a graph. Both projected cell centers must
// lie on the same active branch, including equality to roundoff. Leave the
// full moment viscosity on plateaus, at reversals and for transparent gas.
template<typename T>
inline T Weight(const Face<T> &l, const Face<T> &r, T vl, T vr, T c) {
  if (!(vl > 0 && vr > 0 && l.e > 0 && r.e > 0 &&
        l.rho > 0 && r.rho > 0 && l.fc*r.fc > 0)) return 0;
  const T threshold = (T(4)/3)*(1-64*std::numeric_limits<T>::epsilon());
  if (c*std::abs(l.fc) < threshold*vl*l.e ||
      c*std::abs(r.fc) < threshold*vr*r.e) return 0;
  const T de = (r.e-l.e)/(r.e+l.e);
  const T dr = (r.rho-l.rho)/(r.rho+l.rho);
  return (1-dr*dr)*(1-de*de);
}

template<typename T>
inline T DepthFactor(T tau) {
  return tau > 0 ? 1/(1+(1/tau)/tau) : 0;
}

// Isothermal equilibrium acoustic speed, capped by the moment signal bound.
template<typename T>
inline T Sound(const Face<T> &l, const Face<T> &r, T ci, T c) {
  return std::min(c/std::sqrt(T(3)),
                  std::sqrt(ci*ci+(T(2)/9)*(l.e+r.e)/(l.rho+r.rho)));
}

// Correct a single conservative face flux, shared by the adjacent cells.
// va is signed by the streaming direction. tau is the smaller scattering
// depth sigma_diff * dx. The finite-c terms match the active tangent, not
// a new constitutive law. cs is the matching gas speed in the local frame.
template<typename T>
inline void Correct(const Face<T> &l, const Face<T> &r, T c, T va, T cs, T tau, T weight,
                    T &flux_z, T &flux_fc) {
  const T root3 = std::sqrt(T(3)), a = c/root3;
  const T sl = std::min(l.u,r.u)-a, sr = std::max(l.u,r.u)+a;
  if (!(sl < 0 && sr > 0 && weight > 0 && tau > 0 && va != 0 && cs >= 0 && cs < a &&
        l.rho > 0 && r.rho > 0 && l.e > root3*std::abs(l.fc) &&
        r.e > root3*std::abs(r.fc))) return;

  const T rho = (l.rho+r.rho)/2, e = (l.e+r.e)/2;
  const T q = (T(4)/3)*va*e/(c*c), delta = (r.rho-l.rho)/rho;
  const T p = (r.e-l.e)/e;
  const T d = e-q*(va+q/rho);
  if (!(d > 0)) return;
  // Correct the equilibrium part of the flux moment in both equations of state.
  const T dq = q*(p-delta/2);
#if defined(NON_BAROTROPIC_EOS) && NON_BAROTROPIC_EOS
  // Streaming heating changes the acoustic response. Keep full HLL dissipation
  // on Z so a density jump cannot directly correct the CR energy flux.
  const T dz = T(0);
#else
  // Isothermal compression follows p = 2 delta/3 in the strong-field limit.
  const T u = (l.u+r.u)/2, eta = p-(T(2)/3)*delta;
  const T dz = (r.e-l.e)-d*eta + q*(r.u-l.u) + u*dq;
#endif
  const T inv = 1/(sr-sl);
  const T strength = -weight*sl*sr*inv*(1-cs/a)*DepthFactor(tau);
  T fz = strength*dz, ff = strength*c*dq;

  // Bound both modified HLL intermediate states in the two-wave cone,
  // measuring their intrinsic energies with the respective gas velocities.
  const T zl = l.e+l.u*l.fc/c, zr = r.e+r.u*r.fc/c;
  const T zstar = ((sr-r.u)*zr+(l.u-sl)*zl+(l.u*l.e-r.u*r.e)/3
                   + c*(l.fc-r.fc))*inv;
  const T wstar = ((sr-r.u)*r.fc+(l.u-sl)*l.fc+c*(l.e-r.e)/3)*inv;
  T theta = 1;
  for (int side=0; side<2; ++side) {
    const T v = side == 0 ? l.u : r.u, s = side == 0 ? sl : sr;
    for (int sign=-1; sign<=1; sign+=2) {
      const T k = sign*root3-v/c;
      const T margin = zstar + k*wstar, change = (fz+k*ff)/s;
      if (!(margin > 0)) return;
      if (change < -margin) theta = std::min(theta, -margin/change);
    }
  }
  flux_z += theta*fz;
  flux_fc += theta*ff;
}
}  // namespace cr_streaming
#endif  // CR_INTEGRATORS_CR_STREAMING_FLUX_HPP_
