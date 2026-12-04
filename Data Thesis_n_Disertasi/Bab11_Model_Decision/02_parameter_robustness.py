#!/usr/bin/env python3
"""Run one-at-a-time parameter scans using the Bab10 radial BVP solver.

This is a sensitivity study on a chosen numerical model, not parameter fitting
or evidence that the parameters are physical constants.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


DEFAULTS = {
    "m": ("1.0", "0.9,1.0,1.1"),
    "alpha": ("1.0", "0.9,1.0,1.1"),
    "beta": ("0.5", "0.4,0.5,0.6"),
    "Mchi": ("0.8", "0.6,0.8,1.0"),
    "lambdachi": ("0.1", "0.0,0.1,0.2"),
    "g": ("0.05", "0,0.025,0.05,0.075,0.1"),
}


def safe_value(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def read_metrics(npz_path: Path, m: float) -> dict:
    with np.load(npz_path) as data:
        w = np.asarray(data["omega"], float)
        energy = np.asarray(data["E"], float)
        charge = np.asarray(data["Q"], float)
        accepted = np.asarray(data["success"], bool)
    idx = np.flatnonzero(accepted & np.isfinite(energy) & np.isfinite(charge))
    ratios = energy[idx]/np.maximum(np.abs(charge[idx]), 1e-30)
    return {
        "accepted_profile_count": int(len(idx)),
        "omega_min_accepted": float(w[idx].min()) if len(idx) else None,
        "omega_max_accepted": float(w[idx].max()) if len(idx) else None,
        "profiles_below_free_threshold_count": int(np.count_nonzero(ratios < m)),
        "minimum_E_over_absQ": float(ratios.min()) if len(idx) else None,
        "omega_at_minimum_E_over_absQ": float(w[idx[np.argmin(ratios)]]) if len(idx) else None,
        "interpretation": "Finite scan of accepted BVP profiles; not a stability verdict."
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    bab10 = here.parent/"Bab10_Soliton_Matter"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parameter", choices=DEFAULTS, default="g")
    ap.add_argument("--values", default=None,
                    help="Comma-separated values; default is a one-parameter scan around the working value.")
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--Mchi", type=float, default=0.8)
    ap.add_argument("--lambdachi", type=float, default=0.1)
    ap.add_argument("--g", type=float, default=0.05)
    ap.add_argument("--omega-min", type=float, default=0.72)
    ap.add_argument("--omega-max", type=float, default=0.97)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--rmax", type=float, default=30.0)
    ap.add_argument("--points", type=int, default=500)
    ap.add_argument("--output-dir", type=Path, default=here/"output/parameter_sweep")
    a = ap.parse_args()
    if not (bab10/"01_solve_profiles.py").exists():
        raise SystemExit(f"Solver Bab10 tidak ditemukan: {bab10/'01_solve_profiles.py'}")
    defaults = DEFAULTS[a.parameter]
    values = [float(x) for x in (a.values or defaults[1]).split(",") if x.strip()]
    if not values:
        raise SystemExit("Daftar --values kosong.")
    base = {k: float(getattr(a, k)) for k in DEFAULTS}
    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for value in values:
        params = dict(base); params[a.parameter] = value
        run_dir = out/f"{a.parameter}_{safe_value(value)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(bab10/"01_solve_profiles.py"),
               "--m", str(params["m"]), "--alpha", str(params["alpha"]),
               "--beta", str(params["beta"]), "--Mchi", str(params["Mchi"]),
               "--lambdachi", str(params["lambdachi"]), "--g", str(params["g"]),
               "--omega-min", str(a.omega_min), "--omega-max", str(a.omega_max),
               "--count", str(a.count), "--rmax", str(a.rmax),
               "--points", str(a.points), "--output-dir", str(run_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        (run_dir/"solver_stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (run_dir/"solver_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        row = {"parameter": a.parameter, "value": value,
               "parameters": params, "exit_code": proc.returncode,
               "profile_file": str(run_dir/"profile_branch.npz")}
        if proc.returncode == 0 and (run_dir/"profile_branch.npz").exists():
            row.update(read_metrics(run_dir/"profile_branch.npz", params["m"]))
            row["status"] = "PROFILE_SCAN_COMPLETED"
        else:
            row.update({"status": "SOLVER_FAILED", "error": proc.stderr[-1200:]})
        rows.append(row)
        print(json.dumps({"parameter": a.parameter, "value": value,
                          "status": row["status"],
                          "accepted_profile_count": row.get("accepted_profile_count")},
                         ensure_ascii=False))

    with (out/"parameter_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        keys = ["parameter", "value", "status", "exit_code", "accepted_profile_count",
                "omega_min_accepted", "omega_max_accepted",
                "profiles_below_free_threshold_count", "minimum_E_over_absQ",
                "omega_at_minimum_E_over_absQ", "profile_file"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    summary = {
        "scanned_parameter": a.parameter,
        "values": values,
        "fixed_parameters": base,
        "scan_settings": {"omega_min": a.omega_min, "omega_max": a.omega_max,
                          "count": a.count, "rmax": a.rmax, "points": a.points},
        "runs": rows,
        "successful_run_count": sum(x["status"] == "PROFILE_SCAN_COMPLETED" for x in rows),
        "interpretation": "One-at-a-time numerical sensitivity scan. It does not prove global parameter robustness or physical validity.",
        "output": "parameter_sweep.csv"
    }
    (out/"parameter_sweep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out),
                      "successful_run_count": summary["successful_run_count"],
                      "scan_count": len(rows)}, indent=2, ensure_ascii=False))
    if not summary["successful_run_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
