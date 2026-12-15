"""Field-aligned two-moment verification. Build as for tst/cr_flux_threshold.py."""
import csv
import sys
from pathlib import Path

import numpy as np

from cr_solver_experiments import run, k, gamma, close


def solve(**kw):
    return run(closure='comoving', **kw)


def amplitude(rows, eps=.01):
    return 2*np.mean((rows[:, 1]-1)*np.exp(-1j*k*rows[:, 0]))/eps


def boost():
    # Both intrinsic waves return to the same point in the gas frame.
    a, eps = 10., .01
    for n in (64, 128, 256, 512):
        for u in (0., 1., 2., -3., 13.):
            common = dict(n=n, ux=u, c=a*np.sqrt(3), end=1/a, steps=-1,
                          e_cos=eps, sigma=1.e6, char=True)
            target = np.exp(-1j*k*u/a)
            for model in ('comoving', 'flux_threshold'):
                if model == 'flux_threshold' and abs(u) > 3:
                    continue  # outside lab source speed bound
                f = 0. if model == 'comoving' else gamma*u
                rows = run(closure=model, fx=f, fx_cos=f*eps, **common)
                close(rows[:, 10], 0.)
                z = amplitude(rows)
                if n == 512:
                    assert abs(z-(target if model == 'comoving' else 1)) < .001
                yield [model, n, u, abs(z-target), abs(z-1)]


def source():
    # In a uniform live cell, the integrated heat is A |Delta q|.
    c = 10.
    for sign in (-1., 1.):
        for K in (1.e-5, 1., 1.e4, 1.e10):
            for u in (0., -3., 3., 6.):
                for f in (1., 3.):
                    row = solve(c=c, ux=u, fx=sign*f, sigma=c*K, bx=-1.,
                                feedback=1, work=True)[0]
                    e, f1, rho, m, eg = row[[1, 2, 5, 6, 9]]
                    J = (sign*f-f1)/c**2
                    dm = m+f1/c**2 - (u+sign*f/c**2)
                    dT = eg+e+(m/rho)*f1/c**2 - (3.+.5*u*u+u*sign*f/c**2)
                    dq = eg-.5*m*m/rho-2.-abs(J)
                    close([dm, dT, dq], 0.)
                    if f == 1.:
                        close([e, f1, row[10]], [1., sign*f, 0.])
                    else:
                        # RK2 stage 2 carries half of stage 1. Solve the
                        # scalar residual independently by bisection.
                        dt = .3/(32*max(c, abs(u)+c/np.sqrt(3)))
                        def residual(j):
                            ep = 1-(1+f/c**2)*j+.5*j*j
                            return f-c*c*j-gamma*ep
                        lo, hi = 0., f/c**2
                        for _ in range(70):
                            mid = .5*(lo+hi)
                            if dt*K*residual(mid) > mid:
                                lo = mid
                            else:
                                hi = mid
                        close(abs(J), lo)
                    yield [sign, K, u, f, J, dm, dT, dq]


def active():
    # A signed, nonzero gradient maintains an active branch. Only use
    # the central interval before the periodic boundary jump can arrive.
    c, t, K = 10., .012, 2.
    for s in (-1., 1.):
        v, b, slope = s/(1-gamma/c**2), s*gamma, -.25*s
        delta = -(1/3-b*v/c**2)*slope/K
        for u in (-2., 0., 2.):
            for n in (128, 256, 512):
                q = solve(n=n, c=c, ux=u, sigma=c*K, steps=-1, end=t, limited=True,
                          e_slope=slope, fx=b+delta, fx_slope=b*slope)
                q = q[np.abs(q[:, 0]) < .12]
                e = 1+slope*(q[:, 0]-(u+v)*t)
                err = np.max(abs(q[:, 1]-e))
                wave = np.max(abs(q[:, 10]-K*abs(delta)))
                assert err < 1.e-8 and wave < 1.e-7
                yield [n, s, u, v, err, np.max(abs(q[:, 2]-b*e-delta)), wave]


def expansion():
    # Uniform gas expansion u=h*x/L with D_t u=0 and L=1+h*t.
    # This probes the compression law independently of any scattering.
    h, t = 5., .02
    L = 1+h*t
    for n in (128, 256, 512):
        q = solve(n=n, c=10., ux_slope=h, fx=.8, end=t, steps=-1,
                  feedback=1, work=True, limited=True, sigma=1.e4)
        q = q[np.abs(q[:, 0]) < .12]
        e, f = q[:, 1], q[:, 2]
        assert max(abs(f-.8/L)) < 1.e-4 and max(abs(e-L**(-gamma))) < 1.e-4
        yield [n, L, e.mean(), f.mean(), L**(-gamma), .8/L, .8/L**2,
               max(abs(e-L**(-gamma))), max(abs(f-.8/L))]


def diffusion():
    # Exact slow-mode decay of the gas-frame telegraph equation.
    c, t = 100., .1
    for K in (1., 100.):
        rate = (2*k*k/3)/(K+np.sqrt(K*K-4*k*k/(3*c*c)))
        for u in (0., 2.):
            for n in (64, 128, 256):
                q = solve(c=c, n=n, ux=u, bx=0., sigma=c*K, end=t, steps=-1,
                          e_cos=.01, fx_sin=.01*rate/k, limited=True)
                z = amplitude(q)*np.exp(1j*k*u*t)
                ratio = -np.log(abs(z))/(rate*t)
                assert ratio > 0 and (n < 256 or abs(ratio-1) < .05)
                yield [K, u, n, rate, ratio, np.angle(z)]


def live():
    # Gas response and switching in a periodic CR peak. Translate the
    # boosted solution back by an integer number of cells.
    for n in (128, 256, 512):
        for u in (0., 2., -2.):
            c, t = 10., 1/16
            q = solve(c=c, n=n, ux=u, peak=1.5, sigma=c*5, end=t, steps=-1,
                      feedback=1, work=True, limited=True)
            x, e, f, rho, m, eg = q[:, [0, 1, 2, 5, 6, 9]].T
            E0 = 1 + 1.5*np.exp(-40*x*x)
            response = np.max(abs(m/rho-u))
            assert response > .001 and np.max(eg-.5-.5*m*m/rho) > 1.501
            dm = (m+f/c**2).mean()-u
            dT = (eg+e+(m/rho)*f/c**2-E0).mean()-(2.+.5*u*u)
            close([dm, dT], 0.)
            if not u:
                ref = e
            err = np.mean(abs(np.roll(e, -round(n*u*t))-ref))/ref.mean()
            if n == 512:
                assert err < .002
            yield [n, u, err, dm, dT, e.min(), min(eg-.5-.5*m*m/rho), response]


def main(path):
    path.mkdir(parents=True, exist_ok=True)
    for func, names in (
            (source, 'sign K u abs_f J momentum_error energy_error heat_error'),
            (active, 'n sign u V E_error f_error heat_error'),
            (expansion, 'n L E f E_exact f_exact f_TP max_E_error max_f_error'),
            (live, 'n u relative_L1 momentum_error energy_error min_E min_gas_internal max_dv'),
            (boost, 'model n u shifted_error stationary_error'),
            (diffusion, 'K u n rate damping_ratio phase_error')):
        rows = list(func())
        with (path/(func.__name__+'.csv')).open('w', newline='') as out:
            writer = csv.writer(out)
            writer.writerow(names.split())
            writer.writerows(rows)
        print(func.__name__, len(rows), 'cases', rows[-1], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
