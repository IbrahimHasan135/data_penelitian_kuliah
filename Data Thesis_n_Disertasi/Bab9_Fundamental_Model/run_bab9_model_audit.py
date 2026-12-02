#!/usr/bin/env python3
"""Analytical screening for the p4-q6 scalar matter-sector candidate.

This is a Bab 9 preflight, not a simulation of the four interactions and not
proof of a complete master model. It symbolically derives the canonical
complex-scalar field equation and checks the p4-q6 potential's basic analytic
gates. All generated files are written inside this folder by default.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import sympy as sp

DEFAULT_M = 1.0
DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 0.5
DEFAULT_OMEGA = 0.8860132205511224
DEFAULT_SCAN_MAX = 5.0
DEFAULT_SCAN_SAMPLES = 501
TOL = 1e-12


def parse_args() -> argparse.Namespace:
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=float, default=DEFAULT_M, help="Linear mass parameter in model units.")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Quartic coefficient.")
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Sextic coefficient.")
    parser.add_argument(
        "--omega", type=float, default=DEFAULT_OMEGA,
        help="Reference frequency to check against the analytic Q-ball window.",
    )
    parser.add_argument(
        "--s-max", type=float, default=DEFAULT_SCAN_MAX,
        help="Maximum s=|Psi|^2 in the potential scan.",
    )
    parser.add_argument("--samples", type=int, default=DEFAULT_SCAN_SAMPLES, help="Number of scan rows.")
    parser.add_argument(
        "--output-dir", type=Path, default=folder / "output",
        help="Output directory. Default: output/ inside this Bab 9 folder.",
    )
    return parser.parse_args()


def potential_value(s: float, m: float, alpha: float, beta: float) -> float:
    return m * m * s - alpha * s * s + beta * s * s * s


def minimum_ratio(m2: float, alpha: float, beta: float) -> tuple[float | None, float | None]:
    """Return min_{s>=0} U(s)/s and its location for the p4-q6 potential."""
    if beta > TOL:
        s_star = max(0.0, alpha / (2.0 * beta))
        value = m2 - alpha * s_star + beta * s_star * s_star
        return value, s_star
    if abs(beta) <= TOL and alpha <= TOL:
        return m2, 0.0
    # For beta < 0, or beta == 0 with alpha > 0, the ratio falls without bound.
    return None, None


def potential_gates(m: float, alpha: float, beta: float, omega: float | None) -> dict[str, Any]:
    m2 = m * m
    bounded = beta > TOL or (abs(beta) <= TOL and alpha <= TOL)
    ratio_min, s_at_min = minimum_ratio(m2, alpha, beta)

    vacuum_global = (
        bounded
        and ratio_min is not None
        and ratio_min >= -TOL
        and m2 >= -TOL
    )
    qball_window_exists = (
        ratio_min is not None
        and ratio_min > TOL
        and ratio_min < m2 - TOL
        and m2 > TOL
    )
    omega_lower = math.sqrt(ratio_min) if ratio_min is not None and ratio_min >= 0.0 else None
    omega_upper = math.sqrt(m2) if m2 >= 0.0 else None
    omega_in_window = (
        omega is not None
        and qball_window_exists
        and omega_lower is not None
        and omega_upper is not None
        and omega_lower < omega < omega_upper
    )

    if not bounded:
        status = "FAIL: potential is not bounded below for s >= 0."
    elif not vacuum_global:
        status = "FAIL: s=0 is not a global non-negative vacuum."
    elif not qball_window_exists:
        status = "NO Q-BALL WINDOW: the necessary analytic condition is not met."
    elif omega is not None and not omega_in_window:
        status = "CHECK OMEGA: reference frequency is outside the analytic window."
    else:
        status = "PASS SCREEN: passed initial analytic screening; no solution is proven."

    return {
        "potential_bounded_below_for_s_nonnegative": bool(bounded),
        "s_zero_is_global_vacuum_minimum": bool(vacuum_global),
        "min_U_over_s": ratio_min,
        "s_at_min_U_over_s": s_at_min,
        "qball_necessary_frequency_window_exists": bool(qball_window_exists),
        "omega_lower_bound": omega_lower,
        "omega_upper_bound": omega_upper,
        "reference_omega": omega,
        "reference_omega_inside_window": bool(omega_in_window),
        "screening_status": status,
    }


def derive_symbolic_equations() -> dict[str, str]:
    """Derive the canonical field equations from two real field components."""
    m, alpha, beta = sp.symbols("m alpha beta", real=True)
    phi1, phi2 = sp.symbols("phi_1 phi_2", real=True)
    box1, box2 = sp.symbols("Box_phi_1 Box_phi_2", real=True)
    s = (phi1**2 + phi2**2) / 2
    U = m**2 * s - alpha * s**2 + beta * s**3

    # Derivatives are taken with s=(phi_1^2+phi_2^2)/2 already substituted.
    grad1 = sp.factor(sp.diff(U, phi1))
    grad2 = sp.factor(sp.diff(U, phi2))
    eom1 = sp.factor(box1 + grad1)
    eom2 = sp.factor(box2 + grad2)
    mass2 = sp.simplify(sp.diff(U, phi1, 2).subs({phi1: 0, phi2: 0}))

    s_symbol = sp.symbols("s", nonnegative=True)
    U_of_s = m**2 * s_symbol - alpha * s_symbol**2 + beta * s_symbol**3
    dU_ds_general = sp.factor(sp.diff(U_of_s, s_symbol))

    # With delta(Psi)=-i*epsilon*Psi, this convention gives positive
    # j^0=2*omega*|Psi|^2 for Psi=f(r) exp(-i*omega*t).
    return {
        "potential": sp.sstr(U_of_s),
        "dU_ds": sp.sstr(dU_ds_general),
        "complex_field_equation": (
            "Box(Psi) + (m^2 - 2*alpha*|Psi|^2 + 3*beta*|Psi|^4)*Psi = 0"
        ),
        "real_component_equation_phi1": sp.sstr(eom1) + " = 0",
        "real_component_equation_phi2": sp.sstr(eom2) + " = 0",
        "linearized_vacuum_mass_squared": sp.sstr(mass2),
        "linearized_vacuum_dispersion_natural_units": "omega_k^2 = |k|^2 + m^2",
        "global_u1_current_convention": (
            "j^mu = i*(Psi_conj*d^mu(Psi) - Psi*d^mu(Psi_conj)); "
            "this is a model Noether charge, not yet identified with electric charge"
        ),
        "stress_energy_tensor_form": (
            "T_munu = d_mu(Psi_conj)*d_nu(Psi) + d_nu(Psi_conj)*d_mu(Psi) "
            "- eta_munu*(d_a(Psi_conj)*d^a(Psi) - U)"
        ),
        "canonical_lagrangian": (
            "L = d_mu(Psi_conj)*d^mu(Psi) "
            "- (m^2*s - alpha*s^2 + beta*s^3), s=|Psi|^2"
        ),
    }


def write_potential_scan(path: Path, m: float, alpha: float, beta: float, s_max: float, samples: int) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["s", "U_s", "U_over_s"])
        writer.writeheader()
        for i in range(samples):
            s = s_max * i / (samples - 1)
            u = potential_value(s, m, alpha, beta)
            writer.writerow({
                "s": f"{s:.12g}",
                "U_s": f"{u:.12g}",
                "U_over_s": "" if s == 0.0 else f"{u / s:.12g}",
            })


def write_markdown(path: Path, summary: dict[str, Any], equations: dict[str, str]) -> None:
    p = summary["parameters"]
    g = summary["analytic_gates"]
    lines = [
        "# Bab 9 — Audit Awal Model Medan",
        "",
        "> Hasil ini hanya menyaring sektor materi skalar p4-q6. Ini belum merupakan Lagrangian induk lengkap dan belum menurunkan empat gaya fundamental.",
        "",
        "## Parameter",
        "",
        f"- m = {p['m']}",
        f"- alpha = {p['alpha']}",
        f"- beta = {p['beta']}",
        f"- omega referensi = {p['omega']}",
        "",
        "## Persamaan yang diturunkan",
        "",
        f"- Potensial: U(s) = {equations['potential']}",
        f"- Turunan: dU/ds = {equations['dU_ds']}",
        f"- Persamaan medan kompleks: {equations['complex_field_equation']}",
        f"- Limit vakum: {equations['linearized_vacuum_dispersion_natural_units']}",
        f"- Arus Noether: {equations['global_u1_current_convention']}",
        "",
        "## Gerbang analitik awal",
        "",
        f"- Potensial bounded below: {g['potential_bounded_below_for_s_nonnegative']}",
        f"- Vakum s=0 minimum global: {g['s_zero_is_global_vacuum_minimum']}",
        f"- min U(s)/s: {g['min_U_over_s']}",
        f"- Jendela frekuensi Q-ball perlu: ({g['omega_lower_bound']}, {g['omega_upper_bound']})",
        f"- omega referensi berada di jendela: {g['reference_omega_inside_window']}",
        f"- Status: **{g['screening_status']}**",
        "",
        "## Batas interpretasi",
        "",
        "- Q Noether berasal dari simetri fase global model; belum sama dengan muatan listrik.",
        "- Potensial p4-q6 menguji penguncian soliton; belum memuat dinamika respons indeks vakum.",
        "- Kode ini tidak menguji gravitasi, elektromagnetisme, gaya kuat, gaya lemah, maupun kestabilan PDE penuh.",
        "- Lolos jendela analitik adalah syarat perlu, bukan bukti bahwa solusi soliton stabil ada.",
        "",
        "## File keluaran",
        "",
        "- summary.json: parameter, persamaan, dan status gerbang.",
        "- model_equations.md: ringkasan ini.",
        "- potential_scan.csv: nilai U(s) dan U(s)/s untuk s yang dipindai.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.m <= 0:
        raise SystemExit("--m harus positif.")
    if args.s_max <= 0:
        raise SystemExit("--s-max harus positif.")
    if args.samples < 2:
        raise SystemExit("--samples minimal 2.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    equations = derive_symbolic_equations()
    gates = potential_gates(args.m, args.alpha, args.beta, args.omega)
    summary: dict[str, Any] = {
        "title": "Bab 9 initial analytical screening",
        "scope": "canonical complex scalar p4-q6 matter sector only",
        "not_a_full_master_model": True,
        "four_interactions_derived": False,
        "units": "dimensionless/naturalized model units; no SI mapping",
        "parameters": {
            "m": args.m,
            "alpha": args.alpha,
            "beta": args.beta,
            "omega": args.omega,
        },
        "analytic_gates": gates,
        "equations": equations,
        "interpretation": (
            "This screening cannot establish a stable soliton or derive the four interactions. "
            "It checks whether the selected potential is analytically eligible for a later "
            "profile/evolution calculation."
        ),
    }

    write_potential_scan(
        output_dir / "potential_scan.csv",
        args.m, args.alpha, args.beta, args.s_max, args.samples,
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(output_dir / "model_equations.md", summary, equations)

    print(json.dumps({
        "screening_status": gates["screening_status"],
        "qball_frequency_window": [gates["omega_lower_bound"], gates["omega_upper_bound"]],
        "reference_omega_inside_window": gates["reference_omega_inside_window"],
        "output_dir": str(output_dir),
        "files": ["summary.json", "model_equations.md", "potential_scan.csv"],
        "scope_warning": "Candidate-sector screening only; no four-force derivation.",
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
