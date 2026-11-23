#!/usr/bin/env bash
# Regenerate the BaTiO3 directional-response figures used by the documentation.
# Usage: ./tools/generate_batio3_directional_plots.sh [output-directory]

set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repository_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
output_dir=${1:-"$repository_dir/docs/source/_static/piezoelectric"}
python_bin=${PYTHON:-python3}
piezo_dir="$output_dir/piezo"
bec_dir="$output_dir/bec"
logs_dir="$output_dir/logs"
log_file="$logs_dir/generate-batio3-directional-plots.log"

# These limits are the maxima of the bundled tensors.  Keeping them fixed lets
# the figures be compared directly and makes the checked-in documentation
# images reproducible.
piezo_max_abs=${PIEZO_MAX_ABS:-0.03045916672405}
bec_max_abs=${BEC_MAX_ABS:-7.034}

mkdir -p "$piezo_dir" "$bec_dir" "$logs_dir"
cd "$repository_dir"

exec > >(tee -a "$log_file") 2>&1
echo
echo "Generating BaTiO3 directional-response plots"
echo "Output directory: $output_dir"
echo "Log file: $log_file"

phase_inputs=(cubic tetragonal orthorombic rhombohedral)
phase_labels=(cubic tetragonal orthorhombic rhombohedral)

is_selected_phase() {
    [[ -z ${PLOT_PHASES:-} || " $PLOT_PHASES " == *" $1 "* ]]
}

if [[ ${PLOT_PIEZO:-1} == 1 ]]; then
    for index in "${!phase_inputs[@]}"; do
        phase_input=${phase_inputs[$index]}
        phase_label=${phase_labels[$index]}
        if ! is_selected_phase "$phase_label"; then
            continue
        fi
        tensor="examples/BaTiO3-piezo-clamped/$phase_input/piezoelectric/proper-piezoelectric.txt"

        "$python_bin" -m fd2bec.cli.general.plot_piezoelectric \
            -i "$tensor" \
            -o "$piezo_dir/batio3-$phase_label.png" \
            --unit "e/Angstrom^2" \
            --max-abs "$piezo_max_abs"
        "$python_bin" -m fd2bec.cli.general.plot_piezoelectric \
            -i "$tensor" \
            -o "$piezo_dir/batio3-$phase_label-response-components.png" \
            --unit "e/Angstrom^2" \
            --max-abs "$piezo_max_abs" \
            --response all
    done
fi

if [[ ${PLOT_BEC:-1} == 1 ]]; then
    for index in "${!phase_inputs[@]}"; do
        phase_input=${phase_inputs[$index]}
        phase_label=${phase_labels[$index]}
        if ! is_selected_phase "$phase_label"; then
            continue
        fi
        bec_structure="examples/domains/structures/$phase_input.extxyz"

        "$python_bin" -m fd2bec.cli.general.plot_bec \
            -i "$bec_structure" \
            -k MACE_BEC \
            --all-atoms \
            -o "$bec_dir/batio3-$phase_label-bec-response-components.png" \
            --max-abs "$bec_max_abs"
        "$python_bin" -m fd2bec.cli.general.export_bec_visualization \
            -i "$bec_structure" \
            -k MACE_BEC \
            -o "$bec_dir/batio3-$phase_label-bec-responses-z.extxyz" \
            --direction 0 0 1
    done
fi
