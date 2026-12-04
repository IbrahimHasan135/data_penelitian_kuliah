#!/usr/bin/env python3
"""Assemble Bab11 evidence into a review worksheet, not an automatic verdict."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True,
                    help="Bab11 run folder containing the potential, parameter, perturbation, and shape outputs.")
    a = ap.parse_args()
    root = a.run_dir.expanduser().resolve()
    potential = load(root/"01_potential"/"potential_audit_summary.json")
    sweep = load(root/"02_parameter_sweep"/"parameter_sweep_summary.json")
    dynamics = load(root/"03_perturbations"/"perturbation_robustness_summary.json")
    shapes = load(root/"04_shape_sweep"/"shape_deformation_sweep_summary.json")

    rows = []
    if potential:
        bound = potential["analytic_sufficient_bound"]
        rows.append({"question": "Potensial terbatas dan vakum", 
                     "evidence": "Sufficient global lower bound certifies V>=0" if bound["certifies_V_nonnegative_and_vacuum_global"] else "Sufficient bound did not certify; inspect scan and derive a sharper bound",
                     "status": "CERTIFIED_BY_SUFFICIENT_BOUND" if bound["certifies_V_nonnegative_and_vacuum_global"] else "NOT_CERTIFIED_BY_THIS_BOUND",
                     "limit": "A finite numerical scan alone is not a global proof."})
        conv = potential["code_convention_audit"]
        rows.append({"question": "Konsistensi tanda kopling", 
                     "evidence": conv["interpretation"],
                     "status": "CHECK_CONVENTION" if conv["bab10_plus_g_convention_detected"] else "MANUAL_CHECK_REQUIRED",
                     "limit": "Keep equations, Lagrangian, and code convention aligned; chi reflection may map sign conventions."})
    else:
        rows.append({"question": "Potensial terbatas dan vakum", "evidence": "Audit output missing", "status": "NOT_RUN", "limit": "Run 01_global_potential_audit.py."})

    if sweep:
        good = [r for r in sweep["runs"] if r["status"] == "PROFILE_SCAN_COMPLETED"]
        counts = [r.get("accepted_profile_count", 0) for r in good]
        rows.append({"question": "Ketahanan profil terhadap parameter", 
                     "evidence": f"{len(good)}/{len(sweep['runs'])} scans completed; accepted profile counts={counts}",
                     "status": "PROFILES_FOUND_IN_SCANNED_REGION" if any(counts) else "NO_ACCEPTED_PROFILE_IN_SCANS",
                     "limit": "One parameter varied at a time; a finite scan does not map the full parameter space."})
    else:
        rows.append({"question": "Ketahanan profil terhadap parameter", "evidence": "Parameter sweep output missing", "status": "NOT_RUN", "limit": "Run 02_parameter_robustness.py."})

    if dynamics:
        completed = [r for r in dynamics["cases"] if r["status"] == "COMPLETED"]
        rows.append({"question": "Evolusi di bawah gangguan", 
                     "evidence": f"{len(completed)}/{len(dynamics['cases'])} finite-time radial cases completed",
                     "status": "FINITE_PERTURBATION_SET_RECORDED" if completed else "NO_COMPLETED_CASES",
                     "limit": "Finite perturbation family and duration; not a proof of nonlinear or nonspherical stability."})
    else:
        rows.append({"question": "Evolusi di bawah gangguan", "evidence": "Perturbation suite output missing", "status": "NOT_RUN", "limit": "Run 03_perturbation_robustness.py with a profile_branch.npz."})

    if shapes:
        completed = [r for r in shapes["cases"] if r["status"] == "COMPLETED"]
        ratios = [{"deformation": r["deformation"], "initial": r.get("axis_ratio_initial"),
                   "final": r.get("axis_ratio_final")} for r in completed]
        rows.append({"question": "Respons bentuk nonsferis 3D", 
                     "evidence": f"{len(completed)}/{len(shapes['cases'])} finite-time cases completed; axis ratios={ratios}",
                     "status": "FINITE_3D_DEFORMATION_SET_RECORDED" if completed else "NO_COMPLETED_CASES",
                     "limit": "One grid, finite periodic box, and finite deformation set; not a full nonspherical spectrum or proof of stability."})
    else:
        rows.append({"question": "Respons bentuk nonsferis 3D", "evidence": "3D shape sweep output missing", "status": "NOT_RUN", "limit": "Run 03_shape_deformation_sweep.py with a profile_branch.npz."})

    report = {
        "chapter": 11,
        "purpose": "Decision support for retaining, revising, or eliminating the candidate model.",
        "evidence_matrix": rows,
        "current_scope": "At most, the tested equations and parameter points support a provisional classical soliton candidate. These simulations do not establish physical matter, electric charge, refractive index, gravity, or the four fundamental interactions.",
        "decision": "HUMAN_REVIEW_REQUIRED",
        "decision_options": [
            "RETAIN as a classical candidate if unresolved theoretical and numerical checks are acceptable.",
            "REVISE the model/conventions and repeat affected audits if results depend on a modeling or implementation issue.",
            "ELIMINATE this candidate if required properties fail under corrected, converged tests."
        ],
        "outputs": ["decision_matrix.csv", "decision_report.json", "decision_report.md"]
    }
    with (root/"decision_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["question", "evidence", "status", "limit"])
        w.writeheader(); w.writerows(rows)
    (root/"decision_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    md = ["# Bab 11 — Lembar Keputusan Model", "",
          "Skrip ini menyusun bukti untuk ditinjau; skrip tidak memutuskan kebenaran teori secara otomatis.",
          "", "| Pertanyaan | Bukti | Status | Batas |", "|---|---|---|---|"]
    for row in rows:
        vals = [str(row[k]).replace("|", "\\|").replace("\n", " ") for k in ("question", "evidence", "status", "limit")]
        md.append("| " + " | ".join(vals) + " |")
    md += ["", "## Ruang lingkup kesimpulan", "", report["current_scope"], "",
           "## Pilihan keputusan", ""]
    md += [f"- {x}" for x in report["decision_options"]]
    (root/"decision_report.md").write_text("\n".join(md)+"\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(root), "decision": report["decision"],
                      "evidence_rows": len(rows),
                      "scope": report["current_scope"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
