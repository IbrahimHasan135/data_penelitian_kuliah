"""Shared utilities for the Bab 10 exploratory soliton simulations."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
from scipy.integrate import trapezoid


def load_branch(path: Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File profil tidak ditemukan: {path}. Jalankan 01_solve_profiles.py dahulu.")
    with np.load(path) as data:
        required = {"omega", "r", "f", "h", "E", "Q", "success"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"File profil tidak memiliki field: {sorted(missing)}")
        out = {k: np.array(data[k]) for k in data.files}
    # Older profile archives marked the nearly-zero vacuum solution as successful.
    # Apply the same nontrivial-profile filter when reading both old and new files.
    core = np.max(np.where(np.isfinite(out["f"]), np.abs(out["f"]), 0.0), axis=1)
    physical = np.isfinite(core) & (core >= 1e-4)
    physical &= np.isfinite(out["E"]) & np.isfinite(out["Q"])
    out["success"] = out["success"].astype(bool) & physical
    valid = np.flatnonzero(out["success"].astype(bool))
    if valid.size == 0:
        raise ValueError("Tidak ada profil sukses di arsip. Periksa parameter, rentang omega, dan output solver.")
    return out


def select_profile(branch, omega: float):
    idxs = np.flatnonzero(branch["success"].astype(bool))
    idx = int(idxs[np.argmin(np.abs(branch["omega"][idxs] - omega))])
    return {
        "index": idx,
        "omega": float(branch["omega"][idx]),
        "r": np.asarray(branch["r"][idx], float),
        "f": np.asarray(branch["f"][idx], float),
        "h": np.asarray(branch["h"][idx], float),
        "E": float(branch["E"][idx]),
        "Q": float(branch["Q"][idx]),
    }


def radial_laplacian(u: np.ndarray, dr: float) -> np.ndarray:
    """3D radial Laplacian with regular origin and a fixed outer boundary."""
    out = np.zeros_like(u)
    out[0] = 6.0 * (u[1] - u[0]) / dr**2
    i = np.arange(1, len(u) - 1)
    r = i * dr
    out[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dr**2 + (u[2:] - u[:-2]) / (dr*r)
    out[-1] = 0.0
    return out


def compute_energy_charge(r, psi, pi, chi, chidot, p):
    dr = float(r[1] - r[0])
    dpsi = np.gradient(psi, dr, edge_order=2)
    dchi = np.gradient(chi, dr, edge_order=2)
    s = np.abs(psi)**2
    U = p.m**2*s - p.alpha*s**2 + p.beta*s**3
    Vchi = 0.5*p.Mchi**2*chi**2 + 0.25*p.lambdachi*chi**4
    density = (np.abs(pi)**2 + np.abs(dpsi)**2 + 0.5*chidot**2 + 0.5*dchi**2
               + U + Vchi + p.g*chi*s)
    j0 = np.real(1j*(np.conj(psi)*pi - psi*np.conj(pi)))
    w = 4*np.pi*r**2
    return float(trapezoid(density*w, r)), float(trapezoid(j0*w, r))


def write_json(path: Path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
