#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
BAB10_DIR="$SCRIPT_DIR/../Bab10_Soliton_Matter"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$SCRIPT_DIR/output/full_run_$STAMP"
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/run.log"
exec > >(tee -a "$LOG") 2>&1

if [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/venv/bin/python"
elif [[ -x "$REPO_ROOT/venv/bin/python3" ]]; then
    PYTHON="$REPO_ROOT/venv/bin/python3"
else
    PYTHON="${PYTHON:-python3}"
fi

FAILED=()
run_step() {
    local label="$1"; shift
    echo; echo "===== $label ====="
    if "$@"; then
        echo "STATUS: PASS — $label"
    else
        local code=$?
        echo "STATUS: FAIL (exit $code) — $label"
        FAILED+=("$label (exit $code)")
    fi
}

echo "Bab 11 decision-support suite"
echo "Python: $PYTHON"
echo "Output: $RUN_DIR"
echo "Log: $LOG"

run_step "01 — audit batas bawah potensial dan konvensi tanda" \
    "$PYTHON" "$SCRIPT_DIR/01_global_potential_audit.py" \
    --output-dir "$RUN_DIR/01_potential"

run_step "02 — sensitivitas profil terhadap kopling g" \
    "$PYTHON" "$SCRIPT_DIR/02_parameter_robustness.py" \
    --parameter g --values "0,0.025,0.05,0.075,0.1" \
    --output-dir "$RUN_DIR/02_parameter_sweep"

REFERENCE_PROFILE="$RUN_DIR/02_parameter_sweep/g_0p05/profile_branch.npz"
if [[ -f "$REFERENCE_PROFILE" ]]; then
    run_step "03 — evolusi untuk beberapa tipe dan amplitudo gangguan" \
        "$PYTHON" "$SCRIPT_DIR/03_perturbation_robustness.py" \
        --profile "$REFERENCE_PROFILE" --omega 0.879090909090909 \
        --tmax 20 --points 900 --output-dir "$RUN_DIR/03_perturbations"
else
    echo "STATUS: SKIPPED — 03 — profil g=0.05 tidak tersedia"
    FAILED+=("03 — perturbation suite (profile missing)")
fi

if [[ -f "$REFERENCE_PROFILE" ]]; then
    run_step "03b — uji deformasi bentuk nonsferis 3D" \
        "$PYTHON" "$SCRIPT_DIR/03_shape_deformation_sweep.py" \
        --profile "$REFERENCE_PROFILE" --omega 0.879090909090909 \
        --deformations "0,0.025,0.05,0.1" --grid 32 --dx 0.6 --tmax 5 \
        --output-dir "$RUN_DIR/04_shape_sweep"
else
    echo "STATUS: SKIPPED — 03b — profil g=0.05 tidak tersedia"
    FAILED+=("03b — 3D shape sweep (profile missing)")
fi

run_step "04 — susun matriks bukti untuk keputusan" \
    "$PYTHON" "$SCRIPT_DIR/04_decision_report.py" --run-dir "$RUN_DIR"

printf '%s\n' "Output directory: $RUN_DIR"
printf '%s\n' "Log lengkap: $LOG"
if ((${#FAILED[@]})); then
    printf '%s\n' "Overall status: SOME STEPS FAILED OR WERE SKIPPED"
    printf ' - %s\n' "${FAILED[@]}"
    exit 1
fi
printf '%s\n' "Overall status: ALL STEPS COMPLETED"
printf '%s\n' "Decision worksheet: $RUN_DIR/decision_report.md"
