# A gas-frame two-moment experiment

This option is restricted to single-level, field-aligned, Cartesian 1-D MHD.
Isothermal runs remove the heat through the imposed equation of state and
require `rk2_impulse_work = false`. See the optional
[streaming dissipation and longitudinal flux](cr_streaming_dissipation.md).
The default remains `jiang_oh`. The `flux_threshold` option and its two
force laws are unchanged. Use a problem generator that explicitly initializes
the new conservative variables. The supplied `cr_flux_test` does so.

```ini
<time>
integrator = rk2
cr_xorder = 2
<cr>
streaming_closure = comoving
wave_limiter = true
rk2_impulse_work = true
vmax = 10
max_opacity = 20
vs_flag = 1
src_flag = 1
```

For a prescribed gas use `hydro/active = background`, `src_flag = 0` and
`rk2_impulse_work = false`. First-order spatial reconstruction requires
`wave_limiter = false`. The integrators supported here are RK2 and VL2. The
optional impulse work correction requires RK2 with feedback. The source is
implicit and generally first order in time. Avoid restarting a lab-frame
calculation in this mode.

## Constitutive assumption

Let $E$ and $f$ be the intrinsic CR energy and energy flux along the x axis,
$P=E/3$, $A=|B_x|/\sqrt{\rho}$ and $H=A(E+P)$. In the diffusion and streaming
equilibrium sought by [Jiang & Oh](https://arxiv.org/abs/1712.07117), with
$G=-\partial_x P\ne0$, the desired relative flux is
$f=H\,\mathrm{sgn}(G)+G/K$. Keep $K$ as an input. In Athena units
$K=\mathrm{sigma\_diff}[0]/c$, $c=\mathrm{vmax}$, so the diffusivity
multiplying $-\partial_x E$ is $1/(3K)$. The default opacity callback reads
`max_opacity`. Keep $K$ fixed when changing $c$ by scaling the input opacity.

Complete this graph monotonically with $|f|\le H$ at $G=0$ and invert it.
Equivalently minimize $H|g|+g^2/(2K)-fg$ over the trial force $g$.
For $K>0$ this gives the single-valued local law

$$
G=K[f-\mathrm{clip}(f,-H,H)],\qquad Q=A|G|.
$$

At $K=0$ set $G=Q=0$. This clips only the flux used to define the equilibrium
target. The evolved flux is never clipped. The product $fG=H|G|+G^2/K$ is
nonnegative and has different units from the heat $Q$. The model assumes
instantaneous thermalization of streaming work. The continuation to finite
relaxation time is a modeling choice. There is no wave-energy state or
damping coefficient. A flat pressure profile alone does not prescribe the
instantaneous flux.

## Balance laws and frame convention

Set $q=f/c^2$ and $Z=E+u q$. Use the ordinary gas solver with exchange
sources $+G$ in gas momentum and $+uG+Q$ in gas total energy. The CR equations
are

$$
\partial_t q + \partial_x(uq+P)=-G,
\qquad \partial_t Z + \partial_x[u(Z+P)+f]=-uG-Q.
$$

The code stores `CRE = Z`, `CRF1 = f/c`, `CRF2 = CRF3 = 0`. Boundary states,
user sources and any opacity callback must respect these conventions.
Standard Ec output and the test table report $E=Z-uq$. The usual Fc output
reports $f/c$, while the test table and its `problem/fx` parameter use $f$.
With feedback and no external sources, the conserved total momentum is
$\rho u+q$. With an evolving gas energy the total $E_g+Z$ is also conserved.
The gas internal heat is $Q$.

For a boost $u'=u+U$, $x'=x+Ut$, $q$ and $E$ are invariant and $Z'=Z+Uq$.
The Z equation transforms into itself plus $U$ times the q equation. With
$D=\partial_t+u\partial_x$ the intrinsic equations are

$$
D f+ f\partial_x u+c^2\partial_x P=-c^2G,\qquad
D E+(E+P)\partial_x u+\partial_x f=-Q-qD u.
$$

The acceleration term follows from this choice of conserved energy.
The reduced momentum is an auxiliary moment, distinct from the mass current.
This construction is Galilean covariant as a continuum balance law. It does
not implement relativistic free streaming or all compression terms of
[Thomas & Pfrommer](https://arxiv.org/abs/1805.11092). At vanishing scattering
the two waves still move with gas-relative speeds $\pm c/\sqrt{3}$ in a
uniform flow. Finite-volume errors can depend on the chosen grid frame.

## Source and stability limits

In each source solve set $r=1/\rho$ with feedback and $r=0$ for a fixed gas.
For impulse $J=\Delta t\,G'$ use the exact kinetic work
$(u+rJ/2)J$. Then $E'=E-(A+r|q|)|J|+rJ^2/2$ on a fixed active branch.
For $d=|f|-H>0$, $B=c^2-4A(A+r|q|)/3+1/(K\Delta t)$,

$$
J=\mathrm{sgn}(f)\frac{2d}{B+\sqrt{B^2+(8/3)Ard}}.
$$

The square root comes from the kinetic work. Scattering remains linear in
excess flux. For $d\le0$ the impulse vanishes. For fixed gas, the active
slow wave travels at $u\pm A/(1-4A^2/(3c^2))$. Requiring its relative speed
to lie below $a=c/\sqrt{3}$ gives $a>4A/3$. This bound and a positive local
relaxation slope are checked at runtime.

In the longitudinal gas system the principal speeds are $u$, $u\pm c_s$,
$u\pm a$. Keep $a$ well separated from $c_s$ to avoid a possible Jordan
block. The fixed-gas bound alone cannot prove stability with feedback.
A one-sided, active-branch linearization can show growing sound modes even
in the large-$c$ limit. The piecewise source is nonsmooth at the threshold.
Full-speed HLL also has excess diffusion on coarse optically thick grids.
No general positivity or stiff-limit accuracy guarantee is assumed.

## Reproduce

```sh
python3 configure.py -b -cr --prob=cr_flux_test
make -j 2
python3 tst/cr_flux_threshold.py
python3 tst/cr_solver_experiments.py results/legacy
python3 tst/cr_comoving.py results/comoving
```

The new suite measures homogeneous impulses and heat, active affine solutions,
smooth expansion, a live gas peak, periodic translations and diffusion.
The affine and expansion tests inspect an interior interval before boundary
disturbances arrive. The expansion column `f_TP` is the analytic prediction
for the alternative $D f+2 f\partial_x u$ compression law.
