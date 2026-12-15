"""Regression checks for a serial, double precision --prob=cr_flux_test -b -cr build."""
from math import exp, fsum, isclose, isfinite, sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
exe = root / "bin/athena"
deck = root / "inputs/cosmic_ray/athinput.cr_flux_test"
c = 100.0
dt = 0.3 / (128 * c)


def run(steps=1, peak=0, options=(), expect_error=None, **problem):
    args = [exe, "-i", deck, f"time/nlim={steps}", f"problem/peak={peak}", *options]
    args.extend(f"problem/{key}={value}" for key, value in problem.items())
    with TemporaryDirectory() as tmp:
        proc = subprocess.run(args, cwd=tmp, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=30)
        if expect_error:
            # Athena can return status zero for a caught initialization error.
            assert expect_error in proc.stdout, proc.stdout
            assert not (Path(tmp) / "cr_flux_test.dat").exists()
            return
        assert proc.returncode == 0, proc.stdout
        lines = (Path(tmp) / "cr_flux_test.dat").read_text().splitlines()[1:]
        rows = [list(map(float, line.split())) for line in lines]
    assert len(rows) == 128
    assert all(len(row) == 14 and all(map(isfinite, row)) for row in rows)
    assert all(row[1] > 0 and row[10] >= 0 for row in rows)
    return rows


def close(a, b, tol=3.e-12):
    assert isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def uniform():
    # Parallel plateau, both thresholds, transverse advection, transparent gas.
    for flux in (0., 2/3, -2/3, 4/3, -4/3):
        row = run(fx=flux, uy=0.3, fy=0.4)[0]
        for a, b in zip(row[1:], [1, flux, .4, 0, 1, 0, .3, 0, 2.045, 0, 0, 0, 0]):
            close(a, b)
    close(run(fx=3., options=["cr/max_opacity=0"])[0][2], 3.)
    # VL2 corrector of a spatially uniform state is a single implicit solve.
    for sign in (-1, 1):
        for sigma in (10., 1.e10, 1.e30):
            for speed in (0., -2.):
                # Include a case where the lab flux and the excess disagree.
                flux = 4*speed/3 + sign*2
                row = run(fx=flux, ux=speed, options=["cr/src_flag=0",
                          "hydro/active=background", f"cr/max_opacity={sigma}"])[0]
                w = speed + sign
                impulse = sign*(2 - 4/3)/(c*c - 4*w*w/3 + c/(dt*sigma))
                close(row[1], 1 - w*impulse)
                close(row[2], flux - c*c*impulse)
                close(row[6], speed)
                close(row[10], abs(impulse)/dt)
                close(row[11], impulse/dt)


def feedback():
    # Rotating or reversing B must leave the physical heating unchanged.
    for axis in ((1, 0, 0), (0, 0, 1), (.36, .48, .8)):
        for sign in (-1, 1):
            bx, by, bz = (sign*d for d in axis)
            flux = [3*d for d in axis]
            v = [-.25, .5, .125]
            sigma = 500.
            row = run(bx=bx, by=by, bz=bz, ux=v[0], uy=v[1], uz=v[2],
                      fx=flux[0], fy=flux[1], fz=flux[2],
                      options=[f"cr/max_opacity={sigma}"])[0]
            impulse = [row[6+n] - v[n] for n in range(3)]
            for n, j in enumerate(impulse):
                close(j, (flux[n] - row[2+n])/c**2)
                close(j, dt*row[11+n])
                target = 4*row[1]*(row[6+n] + axis[n])/3
                close(j, dt*sigma/c*(row[2+n] - target))
            heat = abs(sum(j*d for j, d in zip(impulse, axis)))
            assert heat > 0
            close(dt*row[10], heat)
            close(row[9] + row[1], 3 + .5*sum(a*a for a in v))
            close(row[9] - .5*sum(a*a for a in row[6:9]) - 2, heat)


def spatial():
    eps = 1.e-7
    rows = run(quad=eps, options=["time/cr_xorder=1", "cr/src_flag=0"])
    gain = fsum((1 if i % 4 < 2 else -1)*(row[1]-1)
                for i, row in enumerate(rows)) / (128*eps)
    close(gain, 1 - .3/sqrt(3), 2.e-8)
    for peak in (-.6, .6):
        for integrator in ("vl2", "rk2"):
            rows = run(steps=200, peak=peak, options=[f"time/integrator={integrator}"])
            initial = fsum(3 + peak*exp(-40*row[0]**2) for row in rows)
            close(fsum(row[1] + row[9] for row in rows), initial)
            close(fsum(row[6] + row[2]/c**2 for row in rows), 0)
            for left, right in zip(rows, reversed(rows)):
                close(left[1], right[1])
                close(left[2], -right[2], 1.e-10)


if __name__ == "__main__":
    uniform()
    feedback()
    spatial()
    run(options=["cr/streaming_closure=unknown"], expect_error="Unknown cr/")
    run(options=["cr/vmax=2"], expect_error="Check vmax")
    run(options=["cr/vs_flag=0"], expect_error="requires Newtonian MHD")
    run(options=["cr/full_signal_speed=false"], expect_error="full_signal_speed=true")
    print("Passed flux-threshold source, feedback, transport and input checks.")
