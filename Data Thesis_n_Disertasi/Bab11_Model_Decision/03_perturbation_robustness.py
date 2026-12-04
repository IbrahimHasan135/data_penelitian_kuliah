#!/usr/bin/env python3
"""Run a small family of Bab10 radial evolutions around one reference profile.

These runs probe dependence on perturbation type/amplitude. They do not span
all initial data and cannot establish nonlinear stability.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


CASES = [
    ("control", "none", 0.0),
    ("scale_plus_0p005", "scale_plus", 0.005),
    ("scale_plus_0p01", "scale_plus", 0.01),
    ("scale_plus_0p05", "scale_plus", 0.05),
    ("scale_minus_0p01", "scale_minus", 0.01),
    ("phase_bump_0p01", "phase_bump", 0.01),
    ("smooth_noise_0p01", "noise", 0.01),
]


def main() -> None:
    here = Path(__file__).resolve().parent
    bab10 = here.parent/"Bab10_Soliton_Matter"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", type=Path, required=True,
                    help="Bab10 profile_branch.npz for the selected coupled model.")
    ap.add_argument("--omega", type=float, default=0.879090909090909)
    ap.add_argument("--tmax", type=float, default=20.0)
    ap.add_argument("--points", type=int, default=900)
    ap.add_argument("--output-dir", type=Path, default=here/"output/perturbation_suite")
    a = ap.parse_args()
    if not a.profile.exists():
        raise SystemExit(f"Profil tidak ditemukan: {a.profile}")
    solver = bab10/"04_dynamic_stability.py"
    if not solver.exists():
        raise SystemExit(f"Solver dinamika Bab10 tidak ditemukan: {solver}")
    out = a.output_dir.expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, perturb, amplitude in CASES:
        run_dir = out/label
        cmd = [sys.executable, str(solver), "--profile", str(a.profile.resolve()),
               "--omega", str(a.omega), "--tmax", str(a.tmax),
               "--points", str(a.points), "--perturb", perturb,
               "--amplitude", str(amplitude), "--output-dir", str(run_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        (run_dir).mkdir(parents=True, exist_ok=True)
        (run_dir/"stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (run_dir/"stderr.txt").write_text(proc.stderr, encoding="utf-8")
        summary_path = run_dir/"dynamic_summary.json"
        row = {"case": label, "perturbation": perturb, "amplitude": amplitude,
               "exit_code": proc.returncode, "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
               "summary_file": str(summary_path)}
        if proc.returncode == 0 and summary_path.exists():
            result = json.loads(summary_path.read_text(encoding="utf-8"))
            row.update({k: result.get(k) for k in (
                "relative_energy_drift", "relative_charge_drift", "radius_ratio",
                "center_ratio", "dt", "dr", "rmax", "steps", "boundary")})
        else:
            row["error"] = proc.stderr[-1200:]
        rows.append(row)
        print(json.dumps({"case": label, "status": row["status"],
                          "energy_drift": row.get("relative_energy_drift"),
                          "radius_ratio": row.get("radius_ratio")}, ensure_ascii=False))

    with (out/"perturbation_robustness.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["case", "perturbation", "amplitude", "status", "exit_code",
                "relative_energy_drift", "relative_charge_drift", "radius_ratio",
                "center_ratio", "dt", "dr", "rmax", "steps", "summary_file"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    summary = {
        "profile": str(a.profile.resolve()), "omega_target": a.omega,
        "tmax": a.tmax, "points": a.points, "cases": rows,
        "completed_case_count": sum(x["status"] == "COMPLETED" for x in rows),
        "interpretation": "Finite set of radial perturbation tests. Periodic conclusions do not follow; the solver uses a finite radial box and boundary assumptions. This is not a proof of stability.",
        "output": "perturbation_robustness.csv"
    }
    (out/"perturbation_robustness_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out),
                      "completed_case_count": summary["completed_case_count"],
                      "case_count": len(rows)}, indent=2, ensure_ascii=False))
    if not summary["completed_case_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
