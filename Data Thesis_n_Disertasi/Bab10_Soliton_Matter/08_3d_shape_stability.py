#!/usr/bin/env python3
"""Evolve a mildly deformed single soliton in 3D and monitor shape, E, and Q.

This is a finite-box nonlinear perturbation test, not a proof of stability.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from bab10_common import load_branch, select_profile


def lap3(u, dx):
    return sum(np.roll(u, 1, axis=i) + np.roll(u, -1, axis=i) - 2 * u
               for i in range(3)) / dx**2


def gradients(u, dx):
    return [(np.roll(u, -1, axis=i) - np.roll(u, 1, axis=i)) / (2 * dx)
            for i in range(3)]


def diagnostics(psi, pi, chi, chidot, xyz, dx, p):
    m, alpha, beta, Mchi, lam, g = p
    gp = gradients(psi, dx)
    gh = gradients(chi, dx)
    s = np.abs(psi)**2
    V = (m*m*s - alpha*s**2 + beta*s**3 + 0.5*Mchi**2*chi**2
         + 0.25*lam*chi**4 + g*chi*s)
    rho = (np.abs(pi)**2 + sum(np.abs(x)**2 for x in gp) + 0.5*chidot**2
           + 0.5*sum(x*x for x in gh) + V)
    j0 = np.real(1j*(np.conj(psi)*pi - psi*np.conj(pi)))
    E = float(np.sum(rho)*dx**3)
    Q = float(np.sum(j0)*dx**3)
    norm = max(float(np.sum(s)), 1e-30)
    moments = [float(np.sum(s*x*x)/norm) for x in xyz]
    axes = [math.sqrt(max(v, 0.0)) for v in moments]
    shape = max(axes)/max(min(axes), 1e-30)
    return E, Q, axes, shape


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", type=Path, default=here/"output/profile_branch.npz")
    ap.add_argument("--omega", type=float, default=0.89)
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--dx", type=float, default=0.6)
    ap.add_argument("--deformation", type=float, default=0.05,
                    help="Small x-axis stretch; y and z are compressed to preserve volume approximately.")
    ap.add_argument("--tmax", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--output-dir", type=Path, default=here/"output/shape_stability")
    a = ap.parse_args()
    if a.grid < 12 or a.dx <= 0 or a.dt <= 0 or a.tmax <= 0 or abs(a.deformation) >= 0.25:
        raise SystemExit("Gunakan grid>=12, dx/dt/tmax positif, dan |deformation|<0.25.")

    branch = load_branch(a.profile)
    prof = select_profile(branch, a.omega)
    p = np.asarray(branch["params"], float)
    n = a.grid
    coord = (np.arange(n) - n//2) * a.dx
    X, Y, Z = np.meshgrid(coord, coord, coord, indexing="ij")
    stretch = 1 + a.deformation
    compress = 1 / math.sqrt(stretch)
    radius = np.sqrt((X/stretch)**2 + (Y/compress)**2 + (Z/compress)**2)
    f = np.interp(radius, prof["r"], prof["f"], left=prof["f"][0], right=0.0)
    h = np.interp(radius, prof["r"], prof["h"], left=prof["h"][0], right=0.0)
    psi = f.astype(complex)
    pi = -1j * prof["omega"] * psi
    chi = h.astype(float)
    chidot = np.zeros_like(chi)
    dt = min(a.dt, 0.12*a.dx)
    steps = int(math.ceil(a.tmax/dt))
    dt = a.tmax/steps
    stride = max(1, steps//100)

    def accel(z, c):
        s = np.abs(z)**2
        az = lap3(z, a.dx) - (p[0]**2 - 2*p[1]*s + 3*p[2]*s*s + p[5]*c)*z
        ac = lap3(c, a.dx) - (p[3]**2*c + p[4]*c**3 + p[5]*s)
        return az, ac

    rows = []
    for k in range(steps + 1):
        if k % stride == 0 or k == steps:
            E, Q, axes, shape = diagnostics(psi, pi, chi, chidot,
                                             (X, Y, Z), a.dx, p)
            rows.append([k*dt, E, Q, *axes, shape])
        if k == steps:
            break
        ap0, ac0 = accel(psi, chi)
        ph = pi + 0.5*dt*ap0
        ch = chidot + 0.5*dt*ac0
        pn = psi + dt*ph
        cn = chi + dt*ch
        ap1, ac1 = accel(pn, cn)
        pi = ph + 0.5*dt*ap1
        chidot = ch + 0.5*dt*ac1
        psi, chi = pn, cn

    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out/"shape_stability.csv").open("w", newline="", encoding="utf-8") as fo:
        wr = csv.writer(fo)
        wr.writerow(["time", "energy", "charge", "rms_x", "rms_y", "rms_z", "axis_ratio"])
        wr.writerows(rows)
    arr = np.asarray(rows)
    summary = {
        "profile_omega": prof["omega"], "profile_index": prof["index"],
        "grid": n, "dx": a.dx, "dt": dt, "periodic_box_length": float(n*a.dx),
        "half_box_extent": float(abs(coord[0])),
        "deformation": a.deformation, "tmax": a.tmax, "steps": steps,
        "relative_energy_drift": float(np.max(np.abs(arr[:, 1]-arr[0, 1]))/max(abs(arr[0, 1]), 1e-30)),
        "relative_charge_drift": float(np.max(np.abs(arr[:, 2]-arr[0, 2]))/max(abs(arr[0, 2]), 1e-30)),
        "axis_ratio_initial": float(arr[0, 6]), "axis_ratio_final": float(arr[-1, 6]),
        "axis_ratio_range": [float(arr[:, 6].min()), float(arr[:, 6].max())],
        "boundary": "periodic cubic box; repeat with larger box and finer dx/dt to check wraparound and discretization",
        "interpretation": "A single finite-time 3D deformation run is a nonlinear shape-response test, not a proof of stability or physical matter."
    }
    (out/"shape_stability_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out), **summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
