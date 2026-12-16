# Matching the longitudinal gas and CR dissipation

This is an opt-in experiment for the [comoving balance laws](cr_comoving.md).
The physical flux, scattering law, thermalization and time-step bound are unchanged.
Both flags default to false. The standard Jiang & Oh solver is unchanged.

## Configuration

Use a field-aligned, single-level, 1-D Cartesian MHD problem that initializes
$Z=E+uf/c^2$ and $f/c$. For the isothermal HLLD test use

```ini
<time>
integrator = rk2
cfl_number = 0.3
xorder = 2
cr_xorder = 2
<cr>
streaming_closure = comoving
streaming_dissipation = true
longitudinal_hll = true
full_signal_speed = true
rk2_impulse_work = false
src_flag = 1
vs_flag = 1
```

Specify `vmax` and `max_opacity` for the problem. With the default callback,
$\kappa_E=c/(3\,\mathrm{max\_opacity})$ multiplies $-\partial_x E$ in the
equilibrium flux. Keep $\kappa_E$ fixed when changing $c$. A custom callback
must supply `sigma_diff(0)` through the first ghost zone. The tests use
double precision and primitive PLM with matching orders. The paired switches
target a gas with momentum feedback. When feedback is disabled, the longitudinal
gas flux uses $c_i$ independently of the CR state.

For ideal adiabatic gas use the following CR settings. The longitudinal gas
solver is available only with isothermal HLLD.

```ini
<cr>
streaming_closure = comoving
streaming_dissipation = true
longitudinal_hll = false
full_signal_speed = true
```

In this configuration the correction acts only on the flux moment $f/c$.
The energy variable $Z$ keeps its full HLL dissipation. Streaming heating
changes the pressure response of an adiabatic wave, and applying the
isothermal compression relation to $Z$ can amplify short waves. Turning
`streaming_dissipation` off removes both extra face corrections. Scattering
and gas feedback have separate controls.

## Matching the two jumps in isothermal gas

Consider a smooth, active streaming branch near gas at rest. Use signed
$A=\mathrm{sgn}(f)|B_x|/\sqrt{\rho}$, $a=c/\sqrt{3}$, $P=E/3$ and
$q=4PA/c^2$ (momentum per volume). Across a reconstructed face write

$$
d=\Delta\rho/\bar\rho,\quad p=\Delta E/\bar E,\quad
h=p-\tfrac23d,\quad m=q(p-d/2),\quad D=\bar E-q(A+q/\bar\rho).
$$

Since $\delta A/A=-d/2$, the saturated flux has $\delta(f/c^2)=m$.
At large $|A|$ compared with the acoustic speed, a compression on the
streaming branch approximately follows $p=2d/3$. At finite $A$ the
departure $h$ can carry a physical phase shift. Full moment HLL applied to
the entire $E$ jump damps this compression on a much faster scale than
the gas density. In the coupled equations the resulting pressure phase
can drive the gas. Reducing both moment viscosities uniformly also
weakens the damping of the fast degrees of freedom.

For symmetric HLL write the flux as the centered value minus half a
dissipative jump. In the active, optically thick limit target the jumps

$$
{\cal D}_q=\lambda m,\qquad
{\cal D}_Z=\lambda\Delta Z+(a-\lambda)Dh .
$$

The gas mass and momentum use speed $\lambda$. In the frozen rest frame
take $X=(d,\Delta u+qh/\bar\rho,h)$. Combining the gas and CR momenta
and taking the energy combination $Z-Aq$ gives the same time matrix as in
the equilibrium equations applied to $\mathrm{diag}(\lambda,\lambda,a)X$.
This leaves fast damping on $h$. In the large-$c$ limit the symmetrizer in
these variables is proportional to
$\mathrm{diag}(c_i^2+2P/(3\rho),1,3P/(2\rho))$.
This argument is local to the active tangent with matching reconstructions.

The [face routine](../src/cr/integrators/cr_streaming_flux.hpp) adds a single
conservative correction to the HLL flux of $(Z,f/c)$, proportional to

$$
\frac{-s_Ls_R}{s_R-s_L}(1-\lambda/a)
\begin{pmatrix}
\Delta E-Dh+q\Delta u+\bar u m \\
c m
\end{pmatrix}.
$$

For ideal adiabatic gas the first component of this vector is zero.
The second component, the weight and the limiter still apply.
Here $s_L<0<s_R$ are the original moment bounds. This keeps the fast
dissipation of flux departures from saturation. A face limiter checks
the two modified HLL intermediate states against
$Z-u f/c^2\ge\sqrt3\,|f|/c$. This local test alone cannot guarantee
positivity after a complete time step.

The correction requires same-sign cell-center fluxes at or above the
streaming threshold to roundoff, nonzero field and positive scattering
depth. Its weight is

$$
\frac{4\rho_L\rho_R}{(\rho_L+\rho_R)^2}
\frac{4E_LE_R}{(E_L+E_R)^2}
\frac{\tau^2}{1+\tau^2},\qquad
\tau=\min_{L,R}(\sigma_{\rm diff}\Delta x).
$$

The weight, limiter and nonlinear extension away from the frozen tangent
are numerical design choices. Unsaturated plateaus and flux reversals
retain standard moment HLL. A pressure extremum need not coincide with
a flux reversal.

With `longitudinal_hll`, strictly longitudinal faces use an isothermal
HLL gas flux with constant normal magnetic stress. With both switches and
feedback, the same weight blends its viscosity from $c_i$ to
$\lambda=\min(a,\sqrt{c_i^2+2\bar E/(9\bar\rho)})$ when $a>c_i$.
The gas pressure flux still uses $c_i^2\rho$. Conventional isothermal
HLLD can damp longitudinal motion at the fast MHD speed even for a
purely parallel wave. With the longitudinal switch off, the CR routine
uses $\max(c_i,|A_L|,|A_R|)$ in isothermal runs, or the gas sound speed
in ideal adiabatic runs.

## Regression and an independent physical check

Build in separate clean directories, one per EOS.

```sh
python3 configure.py -b -cr --prob=cr_flux_test --eos=isothermal
make -j 3
python3 tst/cr_streaming_dissipation.py
```

Repeat with `--eos=adiabatic`. Both builds test conservation and compare a
single short step with the correction enabled and disabled. The test freezes
a nonuniform density profile at zero velocity and starts on the saturated
branch with uniform CR energy. Halving the step halves the leading change
in $f$. In isothermal gas it also halves the change in $Z$. In adiabatic
gas only indirect coupling changes $Z$, so that difference scales as
$\Delta t^2$.

The isothermal suite also checks both directions and finite diffusion.
For the latter take $\rho=c_i=1$, $b=P=5$, $A=10$, $c=300$,
$\kappa_E=0.05$, $k=64\pi$, and linearize the active side at $u=0$.
For $Y=(d,v,p,F)$, $v=\delta u$, $p=\delta P/P$, $F=\delta f$, use

$$
g=\frac{F-4bA(p-d/2)}{3\kappa_E},\qquad
\dot d=-ikv,\quad \dot v=-ikd+g,
$$
$$
3b\dot p=-ik(F+4bv)-Ag-q\dot v,\qquad
\dot F=-c^2[ik(bp+qv)+g].
$$

At $t=0.01$ the matrix exponential applied to
$(1,\pm\sqrt{1+2b/3},2/3,4bA/6)$ predicts density gains 2.313825 and
0.586874. A growing eigenmode has rate 78.93958 and phase speed 1.54457.
The seed excites several modes. Its finite-time density gain must be
computed from the initial value problem. Athena++ uses a small negative
background gradient, open boundaries and opposite seed amplitudes,
so the frozen result is an approximate reference. The test checks the
central Fourier coefficient at 32 cells per wavelength.

The 8-cell wave can be strongly overdamped. Resolve the wavelength,
check pressure phase, and repeat with smaller time steps. Large $A/c$,
nonlinear shocks, multiblock effects, oblique fields and long-term
adiabatic stability have no general guarantee here. The spherical wind
experiment is a separate driver. The Athena++ comoving option remains
Cartesian.
