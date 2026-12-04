#!/usr/bin/env python3
"""Generate a figure pack from a run_all_bab10 output directory."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bab10_common import load_branch, select_profile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, path, captions, caption):
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    captions.append((path.name, caption))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path, help="Folder full_run_... created by run_all_bab10.sh")
    ap.add_argument("--output-dir", type=Path, default=None)
    a = ap.parse_args()
    run = a.run_dir.expanduser().resolve()
    if not run.is_dir():
        raise SystemExit(f"Folder run tidak ditemukan: {run}")
    out = a.output_dir.expanduser().resolve() if a.output_dir else run/"figures"
    out.mkdir(parents=True, exist_ok=True)
    captions = []

    # 1. Static matter and response profiles.
    pfile = run/"01_profile_main/profile_branch.npz"
    if pfile.is_file():
        branch = load_branch(pfile)
        dyn = read_json(run/"04_dynamics/dynamic_summary.json") or {}
        omega = float(dyn.get("profile_omega", 0.89))
        q = select_profile(branch, omega)
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        ax.plot(q["r"], q["f"], lw=2.1, color="#1769aa", label=r"$f(r)=|\Psi|$")
        ax.set(xlabel="Radius r (normalized units)", ylabel=r"Field amplitude $f(r)$",
               title=f"Profil radial, omega={q['omega']:.5f}")
        ax.grid(alpha=.25)
        ax2 = ax.twinx()
        ax2.plot(q["r"], q["h"], lw=1.9, ls="--", color="#c44e52", label=r"$\chi(r)$")
        ax2.set_ylabel(r"Response field $\chi(r)$")
        lines = ax.get_lines()+ax2.get_lines()
        ax.legend(lines, [line.get_label() for line in lines], loc="upper right")
        save(fig, out/"01_profile_and_response.png", captions,
             "Profil radial medan materi f(r) dan medan respons chi(r) pada satu frekuensi cabang.")

    # 2. E, Q, and E/|Q| along the accepted branch.
    rows = read_csv(run/"02_energy_charge/energy_charge_audit.csv")
    if rows:
        w = np.array([float(x["omega"]) for x in rows])
        E = np.array([float(x["E_recomputed"]) for x in rows])
        Q = np.array([float(x["Q_recomputed"]) for x in rows])
        ratio = E/np.maximum(np.abs(Q), 1e-30)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        axes[0].plot(w, E, "o-", label="E")
        axes[0].plot(w, Q, "s-", label="Q")
        axes[0].set(xlabel="Frekuensi omega", ylabel="Nilai (satuan model)", title="Energi dan muatan")
        axes[0].legend(); axes[0].grid(alpha=.25)
        axes[1].plot(w, ratio, "o-", color="#4c72b0")
        axes[1].axhline(1, color="#c44e52", ls="--", label="m=1: ambang kuanta bebas")
        axes[1].set(xlabel="Frekuensi omega", ylabel="E/|Q|", title="Pemeriksaan ambang energi")
        axes[1].legend(); axes[1].grid(alpha=.25)
        save(fig, out/"02_energy_charge_branch.png", captions,
             "Cabang energi dan muatan serta rasio E/|Q|; garis m menandai ambang kuanta bebas dalam satuan model.")

    # 3. Sampled radial linear spectrum.
    eig = read_csv(run/"03_linear_stability/linear_stability_eigenvalues.csv")
    if eig:
        re = np.array([float(x["growth_rate_real"]) for x in eig])
        im = np.array([float(x["frequency_imag"]) for x in eig])
        fig, ax = plt.subplots(figsize=(6.6, 4.5))
        ax.scatter(re, im, s=42, color="#4c72b0", edgecolor="white", linewidth=.5)
        ax.axvline(0, color="#c44e52", ls="--")
        ax.set(xlabel="Bagian real lambda (laju tumbuh tersampel)", ylabel="Bagian imajiner lambda",
               title="Spektrum radial yang dicuplik")
        ax.grid(alpha=.25)
        save(fig, out/"03_sampled_linear_spectrum.png", captions,
             "Mode spektrum radial yang dicuplik; pencuplikan terbatas ini bukan bukti kestabilan penuh.")

    # 4. Nonlinear radial evolution diagnostics.
    rows = read_csv(run/"04_dynamics/dynamic_diagnostics.csv")
    if rows:
        t = np.array([float(x["time"]) for x in rows])
        keys = ["energy", "charge", "rms_radius", "center_amplitude"]
        labels = ["E/E0", "Q/Q0", "R/R0", "|Psi(0)|/A0"]
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2))
        for ax, key, label in zip(axes.flat, keys, labels):
            y = np.array([float(x[key]) for x in rows]); y /= y[0]
            ax.plot(t, y, lw=1.8); ax.set(xlabel="Waktu t", ylabel=label); ax.grid(alpha=.25)
        fig.suptitle("Evolusi setelah gangguan radial")
        save(fig, out/"04_radial_dynamics.png", captions,
             "Energi, muatan, radius RMS, dan amplitudo inti setelah gangguan radial 1%.")

    # 5. Relative phase diagnostics and the short 3D pair evolutions.
    pair = read_json(run/"05_phase_polarity/phase_polarity_summary.json")
    if pair:
        cases = pair.get("pair_cases", [])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
        for polarity, marker, label in [(1, "o", "Muatan sejenis"), (-1, "s", "Muatan berlawanan")]:
            group = [c for c in cases if int(c["second_lump_polarity"]) == polarity]
            if group:
                x = np.array([float(c["relative_phase_rad"]) for c in group])/np.pi
                y = np.array([float(c["initial_energy"]) for c in group])
                axes[0].plot(x, y, marker+"-", label=label)
        axes[0].set(xlabel="Fase relatif / pi", ylabel="Energi awal pasangan", title="Energi awal vs fase")
        axes[0].legend(); axes[0].grid(alpha=.25)
        for case in pair.get("pair_cases", []):
            name = case["name"]
            data = read_csv(run/"05_phase_polarity"/f"phase_pair_{name}.csv")
            if data:
                t = np.array([float(x["time"]) for x in data])
                width = np.array([float(x["x_rms_about_centroid"]) for x in data])
                axes[1].plot(t, width/width[0], lw=1.2, label=name.replace("_", " "))
        axes[1].set(xlabel="Waktu t", ylabel="Lebar RMS / awal", title="Evolusi pasangan 3D")
        axes[1].legend(fontsize=7); axes[1].grid(alpha=.25)
        save(fig, out/"05_phase_pair_diagnostics.png", captions,
             "Ketergantungan energi awal pada fase relatif dan perubahan lebar konfigurasi pasangan selama evolusi 3D singkat.")

    # 6. Probe scattering from the response field.
    rows = read_csv(run/"06_medium_response/medium_probe.csv")
    if rows:
        freq = np.array([float(x["probe_frequency"]) for x in rows])
        phase = np.array([float(x["s_wave_phase_shift_rad"]) for x in rows])
        xs = np.array([float(x["s_wave_cross_section_model_units"]) for x in rows])
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
        axes[0].plot(freq, phase, "o-", color="#4c72b0")
        axes[0].set(xlabel="Frekuensi probe", ylabel="Pergeseran fase (rad)", title="Pergeseran fase s-wave")
        axes[1].semilogy(freq, np.maximum(xs, 1e-30), "s-", color="#55a868")
        axes[1].set(xlabel="Frekuensi probe", ylabel="Cross section (satuan model)", title="Cross section model")
        for ax in axes: ax.grid(alpha=.25)
        save(fig, out/"06_medium_scattering.png", captions,
             "Hamburan probe linear pada profil chi; hasil ini bukan penetapan indeks gravitasi.")

    # 7. Relative errors from separate resolution and domain comparisons.
    audit_files = [("Resolusi", run/"07_resolution/audit/resolution_comparison.csv"),
                   ("Domain", run/"07_domain/audit/resolution_comparison.csv")]
    present = [(label, read_csv(path)) for label, path in audit_files if path.is_file()]
    if present:
        metric_keys = ["relative_E_to_reference", "relative_Q_to_reference",
                       "relative_L2_f_to_reference", "relative_L2_h_to_reference"]
        metric_labels = ["Energi", "Muatan", "Profil f", "Profil chi"]
        fig, axes = plt.subplots(1, len(present), figsize=(5.2*len(present), 4.3), squeeze=False)
        for ax, (label, data) in zip(axes.flat, present):
            if not data: continue
            vals = [max(abs(float(data[0][key])), 1e-16) for key in metric_keys]
            ax.bar(metric_labels, vals, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
            ax.set_yscale("log"); ax.set_title(f"Uji {label.lower()}")
            ax.set_ylabel("Selisih relatif dari referensi")
            ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=.25)
        save(fig, out/"07_convergence.png", captions,
             "Selisih relatif energi, muatan, dan profil pada uji resolusi serta ukuran domain.")

    # 8. Optional 3D shape-response comparisons from script 08.
    shape_specs = [("08_shape_stability/deformed_base", "Deformasi 5%, dasar"),
                   ("08_shape_stability/control", "Kontrol 0%"),
                   ("08_shape_stability/fine", "Deformasi 5%, kisi halus"),
                   ("08_shape_stability/large_box", "Deformasi 5%, kotak besar")]
    fig, ax = plt.subplots(figsize=(7.4, 4.5)); found = 0
    for rel, label in shape_specs:
        data = read_csv(run/rel/"shape_stability.csv")
        if data:
            t = np.array([float(x["time"]) for x in data])
            y = np.array([float(x["axis_ratio"]) for x in data])
            ax.plot(t, y, lw=1.7, label=label); found += 1
    if found:
        ax.axhline(1.0, color="black", ls=":", lw=1)
        ax.set(xlabel="Waktu t", ylabel="Rasio sumbu RMS", title="Respons bentuk dalam evolusi 3D")
        ax.grid(alpha=.25); ax.legend(fontsize=8)
        save(fig, out/"08_3d_shape_response.png", captions,
             "Perubahan rasio bentuk setelah deformasi; hasil kontrol, kisi halus, dan kotak besar ditampilkan bila tersedia.")
    else:
        plt.close(fig)

    if not captions:
        raise SystemExit("Belum ada keluaran yang dapat diplot. Pastikan RUN_DIR berasal dari run_all_bab10.sh.")
    lines = ["# Paket gambar Bab 10", "", f"Sumber data: `{run}`", ""]
    for filename, caption in captions:
        lines += [f"## {filename}", "", f"**Keterangan:** {caption}", ""]
    (out/"figure_captions.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"run_dir": str(run), "figure_dir": str(out),
                      "figure_count": len(captions), "figures": [x[0] for x in captions],
                      "caption_file": str(out/"figure_captions.md")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
