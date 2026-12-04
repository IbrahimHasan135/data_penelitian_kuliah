#!/usr/bin/env python3
"""Audit boundedness and the vacuum of the coupled p4-q6/Psi-chi potential.

The analytic lower bound is sufficient, not necessary. A failed bound means
"not certified by this bound"; it does not itself prove the potential is bad.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def chi_minimum(s: float, mchi: float, lam: float, g: float) -> float:
    """Unique minimizer in chi when mchi>0 and lambda_chi>=0."""
    if s == 0 or g == 0:
        return 0.0
    derivative = lambda chi: mchi * mchi * chi + lam * chi**3 + g * s
    bound = max(1.0, abs(g * s) / (mchi * mchi))
    while derivative(-bound) * derivative(bound) > 0:
        bound *= 2.0
    return float(brentq(derivative, -bound, bound, xtol=1e-13))


def potential(s: float, chi: float, p: dict[str, float], sign: float = 1.0) -> float:
    return (p["m"]**2*s - p["alpha"]*s**2 + p["beta"]*s**3
            + 0.5*p["Mchi"]**2*chi**2 + 0.25*p["lambdachi"]*chi**4
            + sign*p["g"]*chi*s)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--Mchi", type=float, default=0.8)
    ap.add_argument("--lambdachi", type=float, default=0.1)
    ap.add_argument("--g", type=float, default=0.05)
    ap.add_argument("--output-dir", type=Path, default=here/"output/potential_audit")
    ap.add_argument("--scan-maxima", default="8,16,32,64,128")
    ap.add_argument("--scan-points", type=int, default=4001)
    ap.add_argument("--bab10-source", type=Path,
                    default=here.parent/"Bab10_Soliton_Matter"/"01_solve_profiles.py")
    a = ap.parse_args()
    p = vars(a).copy()
    p = {k: float(p[k]) for k in ("m", "alpha", "beta", "Mchi", "lambdachi", "g")}
    if p["m"] <= 0 or p["Mchi"] <= 0 or p["beta"] <= 0 or p["lambdachi"] < 0:
        raise SystemExit("Audit ini memerlukan m>0, Mchi>0, beta>0, lambda_chi>=0.")
    if a.scan_points < 101:
        raise SystemExit("--scan-points minimal 101.")

    # Complete the chi mass term's square. This gives a rigorous sufficient
    # nonnegativity criterion for every s>=0 when lambda_chi>=0.
    alpha_eff = p["alpha"] + p["g"]**2/(2*p["Mchi"]**2)
    analytic_bound = max(alpha_eff, 0.0)**2 <= 4*p["beta"]*p["m"]**2
    maxima = [float(x) for x in a.scan_maxima.split(",") if x.strip()]
    rows = []
    for smax in maxima:
        svals = np.linspace(0.0, smax, a.scan_points)
        vmin, s_at, chi_at = 0.0, 0.0, 0.0
        # For lambda>=0 the chi potential is strictly convex, so this is its
        # global minimum at each sampled s. The s scan remains a diagnostic.
        for s in svals:
            chi = chi_minimum(float(s), p["Mchi"], p["lambdachi"], p["g"])
            val = potential(float(s), chi, p)
            if val < vmin:
                vmin, s_at, chi_at = val, float(s), chi
        rows.append({"s_max": smax, "sample_count": len(svals),
                     "minimum_V_sampled": vmin, "s_at_minimum": s_at,
                     "chi_at_minimum": chi_at,
                     "minimum_for_minus_g_same_with_chi_reflection": True})

    source_text = ""
    if a.bab10_source.exists():
        source_text = a.bab10_source.read_text(encoding="utf-8", errors="replace")
    code_plus = ("p.g*h" in source_text and "p.g*f*f" in source_text)
    sign_note = ("Bab10 profile equations use the +g*chi*|Psi|^2 potential convention. "
                 "The Bab9 written convention has the opposite sign; with an even chi "
                 "self-potential and no other odd-chi terms, chi -> -chi maps the two "
                 "conventions into each other. Keep one convention consistent in prose, "
                 "equations, initial data, and code.") if source_text and code_plus else (
                 "Bab10 source was not found or the coupling convention was not recognized; "
                 "check the equations against the source manually.")

    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out/"potential_expanding_scan.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = {
        "parameters": p,
        "analytic_sufficient_bound": {
            "formula": "V >= m^2*s - (alpha + g^2/(2*Mchi^2))*s^2 + beta*s^3",
            "alpha_effective": alpha_eff,
            "criterion": "beta>0, m>0, Mchi>0, lambda_chi>=0, max(alpha_effective,0)^2 <= 4*beta*m^2",
            "certifies_V_nonnegative_and_vacuum_global": bool(analytic_bound),
            "interpretation": "sufficient global bound; false means this bound did not certify, not that V is unbounded"
        },
        "expanding_box_scan": rows,
        "code_convention_audit": {
            "bab10_plus_g_convention_detected": bool(code_plus),
            "interpretation": sign_note
        },
        "limitations": [
            "The numerical scan is not a proof; global claims rely on the stated analytic sufficient bound.",
            "This audit does not establish soliton stability or physical meaning of chi.",
            "A change chi -> -chi also changes the reported sign of the response profile."
        ]
    }
    (out/"potential_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out),
                      "sufficient_bound_certifies_global_nonnegative_potential": analytic_bound,
                      "minimum_on_largest_scan": rows[-1],
                      "bab10_plus_g_convention_detected": code_plus,
                      "warning": summary["limitations"][0]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
