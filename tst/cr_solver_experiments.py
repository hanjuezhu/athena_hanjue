"""Run the experimental 1-D CR tests. Requires NumPy and a cr_flux_test build.

From the repository root run python3 tst/cr_solver_experiments.py OUTPUT_DIRECTORY.
The old cr_flux_threshold.py tests still apply with all experiments disabled.
"""
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
deck = root / 'inputs/cosmic_ray/athinput.cr_flux_test'
exe = root / 'bin/athena'
gamma = 4 / 3
k = 2 * np.pi


def run(n=32, c=10., cfl=.3, integ='rk2', steps=1, end=1., feedback=0,
        sigma=0., law='linear', pref=0., char=False, work=False, order=2,
        limited=False, allow_failure=False, closure='flux_threshold', **params):
    settings = {'mesh/nx1': n, 'cr/vmax': c, 'time/cfl_number': cfl,
                'time/integrator': integ, 'time/cr_xorder': order,
                'time/nlim': steps, 'time/tlim': end, 'cr/src_flag': feedback,
                'hydro/active': 'true' if feedback else 'background',
                'cr/max_opacity': sigma, 'cr/threshold_law': law,
                'cr/streaming_closure': closure,
                'cr/nlld_prefactor': pref, 'cr/characteristic_plm': int(char),
                'cr/wave_limiter': int(limited),
                'cr/rk2_impulse_work': int(work), 'problem/peak': 0}
    settings.update({'problem/' + name: val for name, val in params.items()})
    args = [exe, '-i', deck] + [f'{key}={val}' for key, val in settings.items()]
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(args, cwd=tmp, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=60)
        output = Path(tmp) / 'cr_flux_test.dat'
        if proc.returncode or not output.exists():
            if allow_failure and 'Negative or invalid CR energy' in proc.stdout:
                return None
            raise RuntimeError((settings, proc.stdout[-900:]))
        q = np.loadtxt(output)
    assert q.shape == (n, 14) and np.isfinite(q).all()
    assert min(q[:, 1]) >= 0 and min(q[:, 10]) >= 0
    return q


def close(a, b, tol=3.e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=tol)


def homogeneous():
    # Exact discrete root, then convergence against the continuous ODE.
    c, dt = 10., .3 / 320
    for law in ('linear', 'quadratic'):
        for sign in (-1., 1.):
            for d0 in (.01, .5, 3.):
                for z in (1.e-6, 1., 1.e4, 1.e10):
                    u = -1.5 * sign
                    w = u + sign
                    D = c*c - gamma*w*w
                    f = gamma*w + sign*d0
                    rate = z/(dt*D)
                    quad = law == 'quadratic'
                    # In this test P_g/rho = v_A = 1.
                    row = run(law=law, ux=u, fx=f, bx=-1, sigma=0 if quad else c*rate,
                              pref=rate/d0 if quad else 0)[0]
                    d1 = 2*d0/(1+math.sqrt(1+4*z)) if quad else d0/(1+z)
                    impulse = sign*(d0-d1)/D
                    close(row[1], 1 - w*impulse)
                    close(row[2], f - c*c*impulse)
                    close(row[10], abs(impulse)/dt)
                    close(row[11], impulse/dt)
                    yield [law, sign, d0, z, abs(row[2] - (f-c*c*impulse))]


def material():
    # P_g = 1. Vary T at fixed v_A and vary v_A at fixed T. This checks
    # both factors in the NLLD rate and its independence of sigma_parallel.
    c, dt, pref, d0 = 10., .3/320, 1.75, .5
    for rho in (.25, 1., 4.):
        for va in (.25, 1., 2.):
            C = pref*va*math.sqrt(rho)
            D = c*c-gamma*va*va
            y = 2*d0/(1+math.sqrt(1+4*dt*D*C*d0))
            for sigma in (0., 1.e10):
                row = run(law='quadratic', rho=rho, bx=va*math.sqrt(rho),
                          fx=gamma*va+d0, pref=pref, sigma=sigma)[0]
                observed = row[2]-gamma*va*row[1]
                close(observed, y)
                close(row[10], va*C*y*y)
                yield [rho, va, sigma, C, observed, y]


def convergence():
    c, u, end, d0 = 10., .25, 1/128, .5
    D = c*c - gamma*(u+1)**2
    for law in ('linear', 'quadratic'):
        quad = law == 'quadratic'
        rate = 2/(end*D)
        exact = 1/3 if quad else math.exp(-2)
        for integ in ('rk2', 'vl2'):
            err = []
            for steps in (4, 8, 16, 32, 64):
                row = run(cfl=c*32*end/steps, integ=integ, steps=steps, law=law,
                          ux=u, fx=gamma*(u+1)+d0, sigma=0 if quad else c*rate,
                          pref=rate/d0 if quad else 0)[0]
                ratio = (row[2]-gamma*(u+1)*row[1])/d0
                err.append(abs(ratio-exact))
                yield [law, integ, steps, ratio, exact, err[-1]]
            assert all(a > b for a, b in zip(err, err[1:]))
            assert 1.8 < err[-2]/err[-1] < 2.1


def energy():
    # Uniform cells with feedback. For the oblique problem, only the parallel
    # impulse heats. Changing the field sign must give the same lab solution.
    for law in ('linear', 'quadratic'):
        for fx, fy in ((0., 3.), (3., 0.), (-3., 1.)):
            for integ, work in (('rk2', False), ('rk2', True), ('vl2', False)):
                def solve(b):
                    return run(integ=integ, law=law, work=work, feedback=1, fx=fx,
                               fy=fy, bx=b, pref=1.e5, sigma=1.e10)[0]
                row = solve(1.)
                close(row, solve(-1.))
                close(row[1]+row[9], 3.)
                close(row[6:9]+row[2:5]/100, [fx/100, fy/100, 0])
                internal = row[9]-2-.5*np.dot(row[6:9], row[6:9])
                error = internal-abs(row[6])
                if work or integ == 'vl2':
                    close(error, 0.)
                if fx == 0 and integ == 'rk2' and not work:
                    assert error > 1.e-4
                yield [law, fx, fy, integ, work, internal, abs(row[6]), error]


def cone():
    for integ in ('rk2', 'vl2'):
        for cfl in (.1, .3, .6, .8):
            for recon in ('component', 'characteristic', 'limited'):
                q = run(integ=integ, cfl=cfl, char=recon == 'characteristic',
                        limited=recon == 'limited', cone_test=1)
                minimum = np.min(q[:, 1]-np.sqrt(3)*np.abs(q[:, 2])/10)
                if recon != 'component' and integ == 'rk2':
                    assert minimum >= -1.e-13
                if recon == 'component' and integ == 'rk2' and cfl == .3:
                    assert minimum < -.01
                yield [integ, cfl, recon, minimum]


def beams():
    def pulse(x, center):
        dx = (x-center+.5) % 1 - .5
        return np.exp(-.5*(dx/.028)**2)
    for integ in ('rk2', 'vl2'):
        for n in (64, 128, 256, 512):
            for cfl in (.3, .8):
                for recon in ('component', 'characteristic', 'limited'):
                    q = run(n=n, steps=-1, end=.32*np.sqrt(3)/10, cfl=cfl,
                            integ=integ, char=recon == 'characteristic',
                            limited=recon == 'limited', crossing_beams=1, allow_failure=True)
                    if q is None:
                        assert not (integ == 'rk2' and recon != 'component')
                        yield [integ, n, cfl, recon, 'negative_E', '', '', '']
                        continue
                    x, e, f = q[:, 0], q[:, 1], q[:, 2]
                    exact = 1.e-9 + pulse(x, .16) + .7*pulse(x, -.16)
                    close(e.sum(), exact.sum())
                    cone_min = np.min(e-np.sqrt(3)*abs(f)/10)
                    if recon != 'component' and integ == 'rk2':
                        assert cone_min >= -1.e-12
                    yield [integ, n, cfl, recon, 'ok', e.min(), cone_min,
                           abs(e-exact).sum()/exact.sum()]

def boost():
    # After one crossing both homogeneous lab modes return to their origin.
    # A Newtonian boost of the rest solution would instead translate by u*T.
    for n in (64, 128, 256, 512):
        for a in (10., 20., 40.):
            c, eps = a*np.sqrt(3), .01
            for u in (0., 1., 2.):
                q = run(n=n, c=c, steps=-1, end=1/a, ux=u, e_cos=eps,
                        fx=gamma*u, fx_cos=gamma*u*eps, sigma=1.e6, char=True)
                close(q[:, 10], 0.)
                amp = 2*np.mean((q[:, 1]-1)*np.exp(-1j*k*q[:, 0]))/eps
                shifted = np.exp(-1j*k*u/a)
                if n == 512:
                    assert abs(amp-1) < .001
                yield [n, a, u, abs(amp-1), abs(amp-shifted), abs(1-shifted)]


def diffusion():
    # Zero B, zero gas speed, linear force. Initialize the exact slow mode
    # of E_tt + c^2 K E_t = c^2 E_xx/3. Use a stable form of the slow root.
    c, t, eps = 100., .1, .01
    for K in (.1, 1., 10., 100.):
        rate = (2*k*k/3)/(K+np.sqrt(K*K - 4*k*k/(3*c*c)))
        for n in (64, 128, 256):
            for order, char in ((1, False), (2, False), (2, True)):
                q = run(n=n, c=c, bx=0., steps=-1, end=t, sigma=c*K, order=order,
                        char=char, e_cos=eps, fx_sin=eps*rate/k)
                amp = 2*np.mean((q[:, 1]-1)*np.cos(k*q[:, 0]))/eps
                assert 0 < amp <= 1
                ratio = -math.log(amp)/(rate*t)
                yield [K, n, order, char, c*K/n, amp, math.exp(-rate*t), ratio]


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    tests = [
        (homogeneous, 'law sign excess stiffness abs_F_error'),
        (material, 'rho va sigma prefactor_C final_excess expected'),
        (convergence, 'law integrator steps excess_ratio exact abs_error'),
        (energy, 'law fx fy integrator work delta_internal expected error'),
        (cone, 'integrator cfl reconstruction min_wave'),
        (beams, 'integrator n cfl reconstruction status min_E min_wave relative_L1'),
        (boost, 'n a u lab_error boost_error continuum_boost_error'),
        (diffusion, 'K n order char tau amp exact_amp damping_ratio'),
    ]
    for trial, header in tests:
        with (output / (trial.__name__+'.csv')).open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header.split())
            rows = list(trial())
            writer.writerows(rows)
            print(trial.__name__, len(rows), 'cases', flush=True)
    for option in ({'law': 'quadratic'}, {'work': True}, {'char': True, 'limited': True}):
        try:
            run(**option)
        except RuntimeError as exc:
            assert any(tag in str(exc) for tag in ('nlld_prefactor in code units',
                       'rk2_impulse_work requires', 'Choose at most one'))
        else:
            raise AssertionError(option)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
