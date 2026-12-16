"""Serial --prob=cr_flux_test -b -cr checks, with either --eos=isothermal
or --eos=adiabatic. Run this file in a fresh build. Requires NumPy.
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
exe = root / "bin/athena"
deck = root / "inputs/cosmic_ray/athinput.cr_flux_test"
iso = "isothermal" in subprocess.check_output([exe, "-c"], text=True)


def solve(on=True, parallel=False, n=128, c=60., sigma=1.e20, steps=100,
          method="vl2", order=2, end=1., opened=False, static=False,
          feedback=True, **initial):
    args = {"time/nlim": steps, "time/tlim": end, "time/integrator": method,
            "time/cr_xorder": order, "mesh/nx1": n, "cr/vmax": c,
            "cr/streaming_closure": "comoving", "cr/max_opacity": sigma,
            "cr/streaming_dissipation": int(on), "cr/longitudinal_hll": int(parallel),
            "problem/peak": 0.}
    if static:
        args["hydro/active"] = "background"
    if static or not feedback:
        args["cr/src_flag"] = 0
    if opened:
        args["mesh/ix1_bc"] = args["mesh/ox1_bc"] = "outflow"
    args.update({"problem/" + key: value for key, value in initial.items()})
    with tempfile.TemporaryDirectory() as folder:
        p = subprocess.run([exe, "-i", deck] + [f"{k}={v}" for k, v in args.items()],
                           cwd=folder, capture_output=True, text=True, timeout=90)
        data = Path(folder) / "cr_flux_test.dat"
        assert p.returncode == 0 and data.exists(), (args, p.stdout[-600:], p.stderr)
        a = np.loadtxt(data)
    assert a.shape == (n, 14) and np.isfinite(a).all()
    assert a[:, 1].min() > 0 and a[:, 5].min() > 0 and a[:, 10].min() >= 0
    return a


def controls():
    # Transparent gas, zero field, stationary plateau below saturation.
    for opts in [dict(sigma=0., rho_cos=.2, e_cos=.3, fx=1.),
                 dict(bx=0., rho_cos=.35, peak=.1, fx=.2),
                 dict(rho_cos=.3, fx=.25, static=True)]:
        old, new = [solve(on=on, **opts) for on in (False, True)]
        np.testing.assert_allclose(old, new, rtol=1.e-11, atol=1.e-11)
    # Prescribe the plateau gas because a density wave in isothermal gas
    # has a pressure gradient and would accelerate even with no CR force.
    # Nonconstant density, CR extrema, and signed streaming reversals.
    # Periodic boundaries. Integral momentum includes f/c^2.
    for method in ("vl2", "rk2"):
        for order in (1, 2):
            for polarity in (-1, 1):
                c = 60.
                q = solve(c=c, bx=polarity, rho_cos=.45, e_cos=.38, fx_sin=1.7,
                          steps=400, method=method, order=order, parallel=iso)
                total_p = q[:, 6] + q[:, 2]/c**2
                assert abs(total_p.mean()) < 2.e-12
                assert abs(q[:, 5].mean()-1) < 2.e-12
                if not iso:
                    etot = q[:, 9] + q[:, 1] + q[:, 6]*q[:, 2]/(q[:, 5]*c**2)
                    np.testing.assert_allclose(etot.mean(), 3., rtol=2.e-12)
                    assert np.min(q[:, 9]-.5*q[:, 6]**2/q[:, 5]-.5) > 0
                if polarity == -1:
                    ref = q
                else:
                    np.testing.assert_allclose(q, ref, atol=1.e-11, rtol=1.e-11)
    # A nonuniform state that actually changes with the option.
    opts = dict(rho_cos=.35, e_cos=.24, saturated=1, steps=5, parallel=iso)
    assert np.max(abs(solve(on=False, **opts)[:, 1]-solve(**opts)[:, 1])) > 1.e-10
    print("PASS transparent, zero field, plateau, signed extrema, conservation and activation")


def moment_corrections():
    # On a saturated branch at rest, Z = E. A density jump changes the
    # flux moment at O(dt). With adiabatic gas it changes Z only indirectly
    # at O(dt^2), whereas the isothermal face correction enters at O(dt).
    changes = []
    for dt in (2.e-5, 1.e-5):
        opts = dict(static=True, rho_cos=.25, saturated=1, n=32, sigma=32.,
                    c=60., order=1, steps=1, end=dt)
        off, on = (solve(on=flag, **opts) for flag in (False, True))
        changes.append(np.max(abs(on[:, 1:3]-off[:, 1:3]), axis=0))
    full, half = changes
    assert np.all(full > 1.e-12), changes
    np.testing.assert_allclose(half/full, [.5 if iso else .25, .5], rtol=.1)
    print("PASS energy and flux moment corrections", half/full)


def wave(n, enabled, side, diffusive=False):
    # Local isothermal response in a background with dP/dx < 0.
    # end is short, but the fast mode may sample the open boundaries.
    opts = dict(n=n, on=enabled, parallel=True, steps=-1, method="vl2", c=6000.,
                bx=100., e0=15., e_slope=-2., end=.002, opened=True,
                saturated=1, sound_direction=side)
    if diffusive:
        opts.update(c=300., bx=10., end=.01, method="rk2", sigma=300./(3*.05))
    eps = 1.e-7
    a, b = (solve(sound_seed=s*eps, **opts) for s in (1, -1))
    m = abs(a[:, 0]) < .125
    phi = (2*np.pi*32)*a[m, 0]
    z = np.hanning(m.sum())*np.exp(-1j*phi)
    dr = (a[m, 5]-b[m, 5])/(2*eps)
    dp = (a[m, 1]-b[m, 1])/((a[m, 1]+b[m, 1])*eps)
    gain = (dr@z)/(np.cos(phi)@z)
    # Use a short interval for speed. At t=.01 the inward wave can wrap.
    speed = -np.angle(gain)/(opts["end"]*2*np.pi*32)
    phase = np.angle((dp@z)/(dr@z), deg=True)
    print("cells/wavelength, diffusive, enabled, direction, gain, wrapped speed, pressure phase",
          n//32, diffusive, enabled, side, abs(gain), speed, phase)
    return abs(gain), speed, phase


if __name__ == "__main__":
    controls()
    moment_corrections()
    if iso:
        # Evolving the gas without CR feedback must give the same density and
        # momentum for different CR amplitudes, even on saturated faces.
        gas = [solve(parallel=True, feedback=False, rho_cos=.2, saturated=1,
                     e0=e, steps=25)[:, 5:9] for e in (1., 9.)]
        np.testing.assert_allclose(*gas, rtol=1.e-12, atol=1.e-12)
        print("PASS evolving gas without CR feedback")
        for n in (256, 512):
            base = wave(n, False, 1)
            out = wave(n, True, 1)
            inward = wave(n, True, -1)
            assert out[1] > 0 > inward[1]
            assert .6 < out[0] < 1.1 and .5 < inward[0] < 1.2
            if n == 256:
                assert base[0] > 1.1 and abs(out[2]) < .6*abs(base[2])
            else:
                assert abs(out[0]-1) < .12 and abs(out[1]-2.) < .3
        print("PASS two directions and two resolutions")
        # Finite-time response of the frozen, active initial value problem,
        # not exp(gamma*t) for a single eigenmode. See doc/cr_streaming_dissipation.md.
        out = wave(1024, True, 1, diffusive=True)
        inward = wave(1024, True, -1, diffusive=True)
        assert abs(out[0]/2.313825-1) < .1 and abs(out[2]-45.066) < 6.
        assert abs(inward[0]/.586874-1) < .1
        print("PASS finite diffusion retains outward growth and inward damping")
