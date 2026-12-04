#!/usr/bin/env python3
"""Repeat Bab10's 3D shape test at several deformation amplitudes.

This tests a finite family of nonspherical initial data in a periodic box; it
does not establish stability for arbitrary perturbations or box sizes.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def safe_value(v: float) -> str:
    return f"{v:g}".replace("-", "m").replace(".", "p")


def main() -> None:
    here = Path(__file__).resolve().parent
    bab10 = here.parent/"Bab10_Soliton_Matter"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--omega", type=float, default=0.879090909090909)
    ap.add_argument("--deformations", default="0,0.025,0.05,0.1")
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--dx", type=float, default=0.6)
    ap.add_argument("--tmax", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--output-dir", type=Path, default=here/"output/shape_sweep")
    a = ap.parse_args()
    solver = bab10/"08_3d_shape_stability.py"
    if not solver.exists():
        raise SystemExit(f"Solver bentuk 3D Bab10 tidak ditemukan: {solver}")
    if not a.profile.exists():
        raise SystemExit(f"Profil tidak ditemukan: {a.profile}")
    values = [float(x) for x in a.deformations.split(",") if x.strip()]
    if not values:
        raise SystemExit("Daftar --deformations kosong.")
    out = a.output_dir.expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for deformation in values:
        label = f"deformation_{safe_value(deformation)}"
        run_dir = out/label
        cmd = [sys.executable, str(solver), "--profile", str(a.profile.resolve()),
               "--omega", str(a.omega), "--grid", str(a.grid), "--dx", str(a.dx),
               "--deformation", str(deformation), "--tmax", str(a.tmax),
               "--dt", str(a.dt), "--output-dir", str(run_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir/"stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (run_dir/"stderr.txt").write_text(proc.stderr, encoding="utf-8")
        summary_path = run_dir/"shape_stability_summary.json"
        row = {"case": label, "deformation": deformation,
               "exit_code": proc.returncode, "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
               "summary_file": str(summary_path)}
        if proc.returncode == 0 and summary_path.exists():
            result = json.loads(summary_path.read_text(encoding="utf-8"))
            row.update({k: result.get(k) for k in (
                "axis_ratio_initial", "axis_ratio_final", "axis_ratio_range",
                "relative_energy_drift", "relative_charge_drift", "grid", "dx",
                "dt", "tmax", "boundary")})
        else:
            row["error"] = proc.stderr[-1200:]
        rows.append(row)
        print(json.dumps({"case": label, "status": row["status"],
                          "axis_ratio_final": row.get("axis_ratio_final"),
                          "energy_drift": row.get("relative_energy_drift")}, ensure_ascii=False))

    with (out/"shape_deformation_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["case", "deformation", "status", "exit_code", "axis_ratio_initial",
                  "axis_ratio_final", "axis_ratio_range", "relative_energy_drift",
                  "relative_charge_drift", "grid", "dx", "dt", "tmax", "summary_file"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    summary = {
        "profile": str(a.profile.resolve()), "omega_target": a.omega,
        "deformations": values, "grid": a.grid, "dx": a.dx, "tmax": a.tmax,
        "cases": rows,
        "completed_case_count": sum(x["status"] == "COMPLETED" for x in rows),
        "interpretation": "Finite set of 3D shape deformations in a periodic cubic box; repeat at finer grids and larger boxes before drawing stability conclusions.",
        "output": "shape_deformation_sweep.csv"
    }
    (out/"shape_deformation_sweep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out),
                      "completed_case_count": summary["completed_case_count"],
                      "case_count": len(rows)}, indent=2, ensure_ascii=False))
    if not summary["completed_case_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
