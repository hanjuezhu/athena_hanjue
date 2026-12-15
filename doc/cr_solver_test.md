# CR solver experiments

The default remains Jiang & Oh. The [linear model](cr_flux_threshold.md) remains
the default for `streaming_closure = flux_threshold`. The switches below
are independent experiments in Newtonian MHD. Set them in the input file
before using command-line overrides.

The separate [comoving experiment](cr_comoving.md) retains a prescribed
diffusivity and uses different conserved variables. It requires a compatible
1-D problem generator and has its own test suite.

## Run the tests

```sh
python3 configure.py -b -cr --prob=cr_flux_test
make -j 3
python3 tst/cr_flux_threshold.py
python3 tst/cr_solver_experiments.py measurements
```

Use a clean serial, double precision build and Python 3 with NumPy.
The [driver](../tst/cr_solver_experiments.py) writes CSVs to the requested
directory. It includes negative controls. In the crossing test the original
component reconstruction can fail with a negative-energy diagnostic. The
driver records that failure and requires the protected RK2 runs to succeed.

An example for the dimensionless test deck, with gas feedback enabled, is

```ini
<time>
integrator = rk2
cr_xorder = 2
cfl_number = 0.3
<cr>
streaming_closure = flux_threshold
threshold_law = quadratic
nlld_prefactor = 1.0
characteristic_plm = false
wave_limiter = true
rk2_impulse_work = true
vs_flag = 1
src_flag = 1
vmax = 100
```

The value 1.0 is for exercising the code. Choose the prefactor from the
physical model in the simulation's code units. With prescribed gas use
`hydro/active=background`, `src_flag=0` and `rk2_impulse_work=false`.

## 1. Choose the scattering law

Let $h=4E/3$, $f=F_\parallel-hu_\parallel$, $H=hv_A$,
$d=\max(|f|-H,0)$, and $s=\mathrm{sgn}(f)$.
The linear choice gives $G_\parallel=s Kd$ with
$K=\sigma_{\rm diff,0}/c_*$. The quadratic choice gives

$$
G_\parallel=s C d^2,\quad
C=X\,v_A/\sqrt{P_g/\rho},\qquad Q=v_A |G_\parallel|.
$$

This is a local equilibrium approximation motivated by the two-wave equations
of [Thomas & Pfrommer](https://arxiv.org/abs/1805.11092). Take a wave energy
$W_s$ with force $\chi W_s(f-sH)$ and rate
$\dot W_s=\chi v_A W_s(sf-H)-\alpha W_s^2$. For positive seeds tending to
zero and the growing branch at equilibrium,
$W_s=\chi v_A d/\alpha$. If $\alpha=\alpha_0\sqrt{T/T_0}$ and
$T=T_{\rm unit}P_g/\rho$, set

$$X=\mathrm{nlld\_prefactor}=\chi^2/(\alpha_0\sqrt{T_{\rm unit}/T_0}).$$

The solver freezes the temperature from the stage primitives. Quadratic
parallel scattering ignores the supplied parallel opacity. It vanishes at
zero field. The two transverse opacities still apply. A user opacity callback
should supply valid values for all components. The equilibrium model omits
wave propagation, storage, finite growth times and residual counterpropagating
waves. It cannot represent the release of stored wave energy at a reversal.

**Implicit step.** For trial final energy $e$, use $h'=4e/3$,
$B=c_*^2+h'r$, $r=1/\rho$ with feedback and zero otherwise. Evaluate $d$ with
$h'$ and the provisional flux and velocity. The final excess $y$ and impulse
$J_\parallel$ satisfy

$$
y+B\Delta t\,C y^2=d,\qquad
y=\frac{2d}{1+\sqrt{1+4B\Delta t\,C d}},\qquad
J_\parallel=s\Delta t\,C y^2 .
$$

The energy Newton solve includes the derivative of this root. The diagnostic
equivalent opacity on the active branch is $c_* C y$. The linear law and
the transverse terms retain the previous solve. With fixed gas and a single
uniform active branch, $D=c_*^2-4(u_\parallel+s v_A)^2/3$ gives exact
continuous excess $d_0\exp(-KDt)$ or $d_0/(1+C D d_0 t)$. The driver checks
both the discrete implicit root and first-order convergence to these
continuous solutions. RK2 transport does not give second-order stiff sources.

## 2. Choose the spatial reconstruction

Both optional PLM switches require 1-D Cartesian coordinates, full signal
speeds and second-order CR reconstruction. Enable at most one.

- `characteristic_plm=true` limits the two characteristic fields
  $W_\pm=E\pm\sqrt{3}F_x/c_*$ separately. These are transport variables,
  unrelated to the physical wave energies above.
- `wave_limiter=true` starts from component PLM. For each cell and each
  characteristic field with a negative face extrapolation, reduce both
  moment slopes by a common factor. Use the minimum of 1 and
  $W_c/(W_c-\min(W_L,W_R))$ across the offending fields. A cell with
  admissible averages then has nonnegative face waves, preserving the
  average and the conservative shared face flux. Safe slopes are untouched.

For a uniform 1-D mesh with $W_\pm\ge0$, zero scattering and RK2, each
forward Euler transport step is an upwind update of those waves. The
outgoing face value is bounded by twice its cell average. Thus
$c_*\Delta t/(\sqrt3\Delta x)\le1/2$ suffices for nonnegativity, including
the RK2 convex combination, in exact arithmetic. This argument does not
cover VL2, arbitrary boundary fluxes, or general gas feedback. The
two-wave condition is specific to this model. It is stronger than
$|F|\le c_* E$.

## 3. Reconcile mechanical work in RK2

`rk2_impulse_work=true` requires RK2, energy evolution, gas feedback and
no orbital advection. In a uniform cell with initial momentum $m$ and
predictor impulse $J_1$, averaging total energy and momentum halfway
between the initial and predictor states produces an extra
$|J_1|^2/(8\rho)$ of internal energy. This occurs even for purely transverse
exchange with zero wave heating.

At the second stage let $j=J_1/2$ and let $m_*$ and $\rho_*$ include the
provisional transport updates. Replace the inherited half work by
$(m_*-j/2)\cdot j/\rho_*$ at fixed transport increments. Transfer the
difference between gas and CR energies with opposite signs before solving
for the second impulse. This retains the inherited half wave heat. It is a
choice of discrete work for nonuniform flows. It does not suppress ordinary
hydrodynamic dissipation.

For wave heat integrate `q_cr_gas_stream` with half a full timestep per
RK2 stage. The corrector `q_cr_gas_total` also contains the work adjustment.
Custom callbacks must preserve the first-stage exchange diagnostics until
the corrector.

## 4. Interpretation of the diagnostics

- `cone.csv` and `beams.csv` measure signed wave minima, energy failures
  and errors against two oppositely propagating Gaussian modes.
- `energy.csv` compares thermal gain with the impulse prediction, including
  a purely transverse control. `homogeneous.csv`, `material.csv` and `convergence.csv`
  probe source stiffness, coefficient scaling and time accuracy.
- `boost.csv` separates truncation error from a frame effect. Below threshold,
  after one box crossing the lab modes return to their initial position. A
  Newtonian translation by $uT$ would instead give a normalized Fourier
  difference $2|\sin(\pi u/a)|$, $a=c_*/\sqrt3$. Refining at fixed $c_*$
  cannot eliminate that difference.
- `diffusion.csv` uses an exact slow mode of
  $E_{tt}+c_*^2 K E_t=c_*^2 E_{xx}/3$ at zero field and zero flow.
  A damping ratio of one is exact. A stable solution can still be
  overdamped for large $c_* K\Delta x$. No optically thick flux correction
  is applied in these experiments.
