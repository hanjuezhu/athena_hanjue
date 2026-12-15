# Linear flux-threshold scattering

See [the solver experiments](cr_solver_test.md) for the optional equilibrium
wave model, selective reconstruction limiter and RK2 work update.

This experimental closure evolves the lab-frame CR moments in Newtonian MHD.
The existing Jiang & Oh (JO) closure is the default. Select the new one with
`streaming_closure = flux_threshold` in the `<cr>` block.

## Run the periodic example

From a clean tree, build in double precision with the adiabatic EOS.

```sh
python3 configure.py -b -cr --prob=cr_flux_test
make -j 3
bin/athena -i inputs/cosmic_ray/athinput.cr_flux_test
python3 tst/cr_flux_threshold.py
```

The [input](../inputs/cosmic_ray/athinput.cr_flux_test) initializes a Gaussian
pressure maximum on a uniform background. The serial single-block example writes
`cr_flux_test.dat` at the end. Its three flux columns are physical lab fluxes.
The regression script also runs a pressure minimum, a four-cell mode, both
streaming directions, moving gas, rotated fields, zero and large opacities,
energy and momentum checks, and cases that must fail.

## Settings for other problem generators

```ini
<cr>
streaming_closure = flux_threshold
vmax = 100
vs_flag = 1
src_flag = 1
max_opacity = 50
```

Here the default opacity gives $K=0.5$ in code units.
Athena stores $F/c_*$, with $c_*=\mathrm{vmax}$. The parallel scattering input is
$\sigma_{\rm diff,0}=c_* K$. The diffusion coefficient multiplying
$-\nabla_\parallel E$ on an active equilibrium branch is $1/(3K)$.
Rescale the opacity if changing $c_*$ at fixed diffusivity.
The default opacity function fills all three directions with `max_opacity`.
An enrolled opacity callback supplies its own three nonnegative finite
`sigma_diff` values in field coordinates. It overrides that default.
The new paths of `testcr1` and `testcr2` use `max_opacity`.

Use `src_flag=0` for one-way coupling. This still updates both CR moments.
For a prescribed background, also set `hydro/active=background`.
The Athena `fixed` option bypasses the transport CFL and is rejected.
The threshold mode requires `full_signal_speed=true` (its default). This uses
the same HLLE formula with signal bounds $\pm c_*/\sqrt{3}$ on each axis.
It bypasses optical-depth reduction, `taucell`, and `vflx`. Subthreshold
parallel transport can be undamped even as $K$ becomes large.
Use `streaming_closure=jiang_oh` with `full_signal_speed=true` to isolate the
effect of these bounds. JO defaults to its original signal speeds.

## Local solve

The [source](../src/cr/integrators/cr_flux_threshold.cpp) projects the
post-transport velocity and physical flux onto the local magnetic basis.
For $P=E/3$, $h=4E/3$, $f=F_\parallel-hu_\parallel$ and $H=hv_A$, the force
on the gas and the wave heat per unit time are

$$
G_\parallel = K\,\mathrm{sgn}(f)\max(|f|-H,0),\qquad Q=v_A|G_\parallel|.
$$

A nonzero steady force $g=-\partial_\parallel P$ gives
$f=H\,\mathrm{sgn}(g)+g/K$. On a plateau all $|f|\le H$ are equilibria.
A superthreshold flux can scatter at zero pressure gradient. Neither the
force nor the wave direction takes a pressure gradient as input.
The two transverse forces relax toward $h u_\perp$ with their respective
$\sigma_{\rm diff}/c_*$. At zero field the basis defaults to the grid axes.

With impulse $J=\Delta t\,G$ and $r=1/\rho$ for gas feedback ($r=0$ otherwise),
the stage update uses

$$
F'=F-c_*^2 J,\quad u'=u+rJ,\quad
E'=E-u\cdot J-\tfrac12 r|J|^2-v_A |J_\parallel|.
$$

The gas receives $J$ and, for the energy-evolving EOS, $E-E'$.
The kinetic energy increment includes the quadratic term. There is no
additional transverse gradient work. The force is evaluated with $E',F',u'$.
For a trial $E'$, set $h'=4E'/3$. Choose the parallel branch by clipping
$F_\parallel-h'u_\parallel$ against $\pm h'v_A$. Set $J_\parallel=0$ inside
that interval. Otherwise use $w_\parallel=u_\parallel\pm v_A$ with the
selected sign. For transverse components $w_i=u_i$. The active impulses are

$$
J_i=\frac{F_i-h'w_i}{c_*^2+c_*/(\Delta t\,\sigma_i)+r h'}.
$$

Zero opacity gives zero impulse. Newton iteration solves the scalar energy
equation and rechecks the branch on every trial. The source fails explicitly
on an invalid state or failed solve. The transport step rejects negative CR
energy in this mode. The shared task list waits for both gas and CR stage
updates before applying CR feedback.

## Diagnostics and limits

- `q_cr_gas_stream` measures $v_A|J_\parallel|/\Delta t$ in this mode.
  JO retains its gradient proxy. `q_cr_gas_total` includes mechanical work
  and equals `q_cr_gas_implicit`. `q_cr_gas_ecsource` is zero.
- `cr_force_src` and `cr_dfc_dt_src` use the impulse directly. Prefer these
  to summing the two large canceling relaxation terms in stiff cells.
  Diagnostics describe the latest stage. With feedback disabled they describe
  the implied exchange. Integrals require the time integrator's stage weights.
- Custom streaming callbacks still run so they can impose face fluxes. The
  threshold solver ignores their `sigma_adv` and `v_adv`. Avoid overwriting
  the drift diagnostic from a custom opacity hook.
- The implementation checks $c_*>(4/\sqrt{3})\max_\pm|\mathbf u\pm v_A\hat b|$.
  This conservative guard follows from the frozen, uniform active-branch
  subcharacteristic condition. It gives no stability guarantee for full CR MHD.
- This model has no wave reservoir or wave growth delay. It retains finite
  reduced-speed frame errors. The local backward Euler step is first order.
  Tests use a 1-D Cartesian grid with VL2 and RK2. Multidimensional transport,
  mesh refinement, reflecting boundaries, and performance in optically thick
  cells require separate validation.
