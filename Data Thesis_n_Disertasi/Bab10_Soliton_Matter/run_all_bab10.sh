#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$SCRIPT_DIR/output/full_run_$STAMP"
LOG="$RUN_DIR/run.log"
STATUS_FILE="$RUN_DIR/run_status.txt"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$LOG") 2>&1

if [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/venv/bin/python"
elif [[ -x "$REPO_ROOT/venv/bin/python3" ]]; then
    PYTHON="$REPO_ROOT/venv/bin/python3"
else
    PYTHON="${PYTHON:-python3}"
fi

FAILED=()
OMEGA_TARGET="0.89"
OMEGA_MATCHED="0.879090909090909"
MAIN_PROFILE="$RUN_DIR/01_profile_main/profile_branch.npz"

run_step() {
    local label="$1"
    shift
    echo
    echo "===== $label ====="
    if "$PYTHON" "$@"; then
        echo "STATUS: PASS — $label"
        return 0
    else
        local code=$?
        echo "STATUS: FAIL (exit $code) — $label"
        FAILED+=("$label (exit $code)")
        return 1
    fi
}

skip_step() {
    local label="$1"
    echo "STATUS: SKIPPED — $label"
    FAILED+=("$label (prerequisite failed)")
}

echo "Bab 10 full run"
echo "Python: $PYTHON"
echo "Output: $RUN_DIR"
echo "Log: $LOG"

if run_step "01 — profil soliton utama" "$SCRIPT_DIR/01_solve_profiles.py" \
    --output-dir "$RUN_DIR/01_profile_main"; then
    run_step "02 — audit energi dan muatan" "$SCRIPT_DIR/02_energy_charge_audit.py" \
        --profile "$MAIN_PROFILE" --output-dir "$RUN_DIR/02_energy_charge" || true
    run_step "03 — spektrum kestabilan radial" "$SCRIPT_DIR/03_linear_stability.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --output-dir "$RUN_DIR/03_linear_stability" || true
    run_step "04 — evolusi radial terganggu" "$SCRIPT_DIR/04_dynamic_stability.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --tmax 20 --points 900 \
        --perturb scale_plus --amplitude 0.01 --output-dir "$RUN_DIR/04_dynamics" || true
    run_step "05 — fase, muatan, dan evolusi pasangan 3D" "$SCRIPT_DIR/05_phase_polarity.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --execute \
        --grid 48 --dx 0.6 --separation 12 --tmax 3 --dt 0.05 \
        --output-dir "$RUN_DIR/05_phase_polarity" || true
    run_step "06 — respons gelombang pada chi" "$SCRIPT_DIR/06_medium_response.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --probe-min 1.05 \
        --probe-max 2.0 --count 12 --output-dir "$RUN_DIR/06_medium_response" || true
else
    for label in "02 — audit energi dan muatan" "03 — spektrum kestabilan radial" \
        "04 — evolusi radial terganggu" "05 — fase, muatan, dan evolusi pasangan 3D" \
        "06 — respons gelombang pada chi"; do skip_step "$label"; done
fi

# Compare resolution at fixed domain and domain at approximately fixed spacing.
if run_step "07a — profil resolusi rendah (R=30)" "$SCRIPT_DIR/01_solve_profiles.py" \
    --points 350 --rmax 30 --count 12 --output-dir "$RUN_DIR/07_resolution/coarse"; then
    if run_step "07b — profil resolusi tinggi (R=30)" "$SCRIPT_DIR/01_solve_profiles.py" \
        --points 700 --rmax 30 --count 12 --output-dir "$RUN_DIR/07_resolution/fine"; then
        run_step "07c — perbandingan resolusi" "$SCRIPT_DIR/07_convergence_audit.py" \
            "$RUN_DIR/07_resolution/coarse/profile_branch.npz" \
            "$RUN_DIR/07_resolution/fine/profile_branch.npz" --omega "$OMEGA_MATCHED" \
            --output-dir "$RUN_DIR/07_resolution/audit" || true
    else
        skip_step "07c — perbandingan resolusi"
    fi
else
    skip_step "07b — profil resolusi tinggi (R=30)"
    skip_step "07c — perbandingan resolusi"
fi

if run_step "07d — profil domain pendek (R=24)" "$SCRIPT_DIR/01_solve_profiles.py" \
    --points 400 --rmax 24 --count 12 --output-dir "$RUN_DIR/07_domain/short"; then
    if run_step "07e — profil domain panjang (R=36)" "$SCRIPT_DIR/01_solve_profiles.py" \
        --points 600 --rmax 36 --count 12 --output-dir "$RUN_DIR/07_domain/long"; then
        run_step "07f — perbandingan ukuran domain" "$SCRIPT_DIR/07_convergence_audit.py" \
            "$RUN_DIR/07_domain/short/profile_branch.npz" \
            "$RUN_DIR/07_domain/long/profile_branch.npz" --omega "$OMEGA_MATCHED" \
            --dr-relative-tolerance 0.002 --output-dir "$RUN_DIR/07_domain/audit" || true
    else
        skip_step "07f — perbandingan ukuran domain"
    fi
else
    skip_step "07e — profil domain panjang (R=36)"
    skip_step "07f — perbandingan ukuran domain"
fi

# 08. Nonradial nonlinear shape response: control, base, finer grid, larger box.
if [[ -f "$MAIN_PROFILE" ]]; then
    run_step "08a — respons bentuk 3D (deformasi 5%)" "$SCRIPT_DIR/08_3d_shape_stability.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --deformation 0.05 \
        --grid 40 --dx 0.6 --tmax 5 --output-dir "$RUN_DIR/08_shape_stability/deformed_base" || true
    run_step "08b — kontrol bentuk 3D (tanpa deformasi)" "$SCRIPT_DIR/08_3d_shape_stability.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --deformation 0 \
        --grid 40 --dx 0.6 --tmax 5 --output-dir "$RUN_DIR/08_shape_stability/control" || true
    run_step "08c — bentuk 3D pada kisi lebih halus" "$SCRIPT_DIR/08_3d_shape_stability.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --deformation 0.05 \
        --grid 60 --dx 0.4 --tmax 5 --output-dir "$RUN_DIR/08_shape_stability/fine" || true
    run_step "08d — bentuk 3D pada kotak lebih besar" "$SCRIPT_DIR/08_3d_shape_stability.py" \
        --profile "$MAIN_PROFILE" --omega "$OMEGA_TARGET" --deformation 0.05 \
        --grid 48 --dx 0.6 --tmax 5 --output-dir "$RUN_DIR/08_shape_stability/large_box" || true
else
    for label in "08a — respons bentuk 3D (deformasi 5%)" "08b — kontrol bentuk 3D (tanpa deformasi)" \
        "08c — bentuk 3D pada kisi lebih halus" "08d — bentuk 3D pada kotak lebih besar"; do skip_step "$label"; done
fi

# Plot every available result into a figure pack for the thesis chapter.
run_step "09 — paket gambar Bab 10" "$SCRIPT_DIR/09_plot_bab10_results.py" \
    "$RUN_DIR" --output-dir "$RUN_DIR/figures" || true

{
    echo "Output directory: $RUN_DIR"
    if ((${#FAILED[@]} == 0)); then
        echo "Overall status: ALL REQUESTED RUNS COMPLETED"
    else
        echo "Overall status: SOME RUNS FAILED OR WERE SKIPPED"
        printf ' - %s\n' "${FAILED[@]}"
    fi
} | tee "$STATUS_FILE"

echo
echo "Ringkasan status: $STATUS_FILE"
echo "Log lengkap: $LOG"
echo "Folder hasil: $RUN_DIR"
if ((${#FAILED[@]} > 0)); then exit 1; fi
