"""Optimize the Novec 649 pure-impulse axial turbine and generate an HTML report.

Run directly with Python (no CLI flags required):
    poetry run python demos/novec649_case/run_novec649_axial.py

Edit ``case_novec649_axial.yaml`` and re-run this script to optimize a modified
design and automatically regenerate the interactive Plotly HTML report.
"""

from pathlib import Path
import sys

# Allow running directly from a source checkout without installing TurboDash.
CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
sys.path.insert(0, str(CASE_DIR))

from report_utils import check_fluid_backends, generate_html_report
from turbodash.optimization import (
    load_case,
    optimize_turbine,
    save_optimization_results,
)

CASE_PATH = CASE_DIR / "case_novec649_axial.yaml"
OUTPUT_DIR = CASE_DIR / "output"
REPORT_PATH = OUTPUT_DIR / "novec649_optimization_report.html"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    case = load_case(CASE_PATH)

    # 1. Check CoolProp (HEOS) vs REFPROP on the baseline design.
    print("=" * 76)
    print(f"STEP 1: Baseline {case['inputs']['fluid_name']} check — HEOS vs REFPROP")
    print("=" * 76)
    backend_checks = check_fluid_backends(case)

    # 2. Run constrained SLSQP optimization and save YAML/text reports.
    print("\n" + "=" * 76)
    print("STEP 2: Constrained turbine optimization")
    print("=" * 76)
    result = optimize_turbine(case)
    save_optimization_results(result, OUTPUT_DIR)
    result.optimizer.print_optimization_report(
        include_design_variables=True,
        include_constraints=True,
        include_kkt_conditions=True,
        include_multipliers=True,
        width=120,
        savefile=True,
        filename="optimization_report.txt",
        output_dir=OUTPUT_DIR,
        to_console=True,
    )

    # 3. Generate the self-contained interactive Plotly HTML report.
    report_path = generate_html_report(
        case, backend_checks, result, REPORT_PATH, case_path=CASE_PATH
    )
    print("\n" + "=" * 76)
    print(f"Interactive HTML report saved to:\n  {report_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
