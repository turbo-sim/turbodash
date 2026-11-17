"""Generate the documented cut-off meshes and engineering SVGs from Python.

Run from the repository root. --regenerate rebuilds the saved Gmsh meshes;
otherwise existing meshes in output/cutoff_mesh_note are reused for plotting.
The checked-in reference JSON retains the complete geometry and mesh inputs.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEST = Path(__file__).parent / "parametrization_figures"
OUTPUT = Path(__file__).parent / "output/cutoff_mesh_note"
REFERENCE = DEST / "cutoff_mesh_reference.json"
NAMES = ("legacy", "refined", "transition")
TITLES = ("Previous sizing", "Local cap refinement", "Refinement + transition")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LogNorm
import numpy as np

from turbodash.visualization.matplotlib_style import set_plot_options


def generate(reference):
    import gmsh
    from turbodash.geometry.impeller.meshing import (
        build_design,
        _configuration_for_design,
    )
    from turbodash.meshing.kernel.meshing import mesh_3d, cutoff
    from turbodash.meshing.kernel.meshing.quality import edge_topology

    records = []
    original_apply = cutoff.apply
    for name in NAMES:
        options = dict(
            reference["mesh_options"], cutoff_resolution=0 if name == "legacy" else 8
        )
        design = build_design(deepcopy(reference["geometry_config"]), options=options)
        configuration, resolved = _configuration_for_design(design)
        patch_times = []

        def measured(*args):
            start = perf_counter()
            result = (
                original_apply(*args)
                if name != "refined"
                else {"policy": "comparison-without-coordinate-transition"}
            )
            patch_times.append(perf_counter() - start)
            return result

        cutoff.apply = measured
        gmsh.initialize(["cutoff_note", "-v", "2"], readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            start = perf_counter()
            section = mesh_3d.generate_section(
                design.blade, design.curves, configuration["mesh"]["numerics"]
            )
            seconds = perf_counter() - start
            xy, blocks = section["xy"], section["cells"]
            index = design.blade["cutoff_cap_index"]
            cap = design.blade["boundary_splines"][index]([0.0, 1.0])
            width = float(np.linalg.norm(cap[1] - cap[0]))
            tangent = (cap[1] - cap[0]) / width
            contour = np.column_stack(
                (design.blade["blade_curve"]["x"], design.blade["blade_curve"]["y"])
            )
            signed = np.sum(
                contour[:-1, 0] * contour[1:, 1] - contour[:-1, 1] * contour[1:, 0]
            )
            normal = np.sign(signed) * np.array([tangent[1], -tangent[0]])
            area, skew, centers, _ = cutoff._areas_skew(xy, blocks)
            near = np.linalg.norm(centers - cap.mean(axis=0), axis=1) <= 3 * width
            owners = edge_topology(
                [cell for block in blocks.values() for cell in block]
            )
            pairs = np.array(
                [[v[0][0], v[1][0]] for v in owners.values() if len(v) == 2], int
            ).reshape(-1, 2)
            ratio = np.maximum(
                area[pairs[:, 0]] / area[pairs[:, 1]],
                area[pairs[:, 1]] / area[pairs[:, 0]],
            )
            cell_ratio = np.ones(len(area))
            for side in (0, 1):
                np.maximum.at(cell_ratio, pairs[:, side], ratio)
            local_ratio = ratio[near[pairs].any(axis=1)]
            record = dict(
                name=name,
                seconds=seconds,
                patch_seconds=sum(patch_times),
                nodes=len(xy),
                cells=len(area),
                cap_elements=sum(
                    len(v) // 2 for v in gmsh.model.mesh.getElements(1, index + 1)[2]
                ),
                cap_width_mm=width,
                cap_points=cap.tolist(),
                outward_normal=normal.tolist(),
                first_height_mm=section["profile"]["heights"][0],
                stack_thickness_mm=section["profile"]["stack_thickness"],
                skewness_p95=float(np.quantile(skew[near], 0.95)),
                skewness_max=float(skew[near].max()),
                neighboring_area_ratio_max=float(local_ratio.max()),
                summary=section["summary"],
                transition=section["transition"],
                resolved_options=design.options,
                resolved_controls=resolved,
            )
            np.savez_compressed(
                OUTPUT / f"{name}.npz",
                xy=xy,
                contour=contour,
                cell_ratio=cell_ratio,
                **{f"cells_{k}": v for k, v in blocks.items()},
            )
            records.append(record)
            print(f"{name}: {len(area):,} cells; {seconds:.2f} s", flush=True)
        finally:
            gmsh.finalize()
            cutoff.apply = original_apply
    reference["mesh_options"] = dict(records[-1]["resolved_options"])
    reference["mesh_options"].pop("cutoff_resolution")
    reference.update(
        cases=records,
        gmsh_version=gmsh.__version__,
        source_sha256={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(mesh_3d.__file__),
                Path(cutoff.__file__),
                ROOT / "turbodash/geometry/impeller/meshing.py",
            )
        },
    )
    REFERENCE.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    return records


def draw(records):
    set_plot_options(fontsize=13, grid=False, minor_ticks=False)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
            "svg.fonttype": "none",
            "svg.hashsalt": "turbodash-cutoff-mesh-v1",
            "axes.labelcolor": "black",
            "text.color": "black",
            "xtick.color": "black",
            "ytick.color": "black",
        }
    )
    for colored, filename in (
        (False, "cutoff_mesh_comparison"),
        (True, "cutoff_mesh_area_ratios"),
    ):
        fig, axes = plt.subplots(
            1, 3, figsize=(14.2, 6.1), sharex=True, sharey=True, layout="constrained"
        )
        for ax, record, title in zip(axes, records, TITLES):
            data = np.load(OUTPUT / f"{record['name']}.npz")
            cap = np.array(record["cap_points"])
            width, center = record["cap_width_mm"], cap.mean(axis=0)
            basis = np.column_stack(
                ((cap[1] - cap[0]) / width, record["outward_normal"])
            )
            local = (data["xy"] - center) @ basis / width
            contour = (data["contour"] - center) @ basis / width
            ax.fill(contour[:, 0], contour[:, 1], color="#dce0e3", zorder=0)
            cells = [
                c for k in (2, 3) if f"cells_{k}" in data for c in data[f"cells_{k}"]
            ]
            # Keep only the actual polygons meeting the common zoom box.
            visible = np.array(
                [
                    i
                    for i, c in enumerate(cells)
                    if np.all(local[c].max(axis=0) >= [-3, -1])
                    and np.all(local[c].min(axis=0) <= [3, 7])
                ]
            )
            polygons = [local[cells[i]] for i in visible]
            if colored:
                collection = PolyCollection(
                    polygons,
                    cmap="cividis",
                    norm=LogNorm(1, 16),
                    edgecolors="#364049",
                    linewidths=0.25,
                    rasterized=False,
                )
                collection.set_array(data["cell_ratio"][visible])
                ax.add_collection(collection)
            else:
                edges = {
                    tuple(sorted((int(a), int(b))))
                    for i in visible
                    for a, b in zip(cells[i], np.roll(cells[i], -1))
                }
                ax.add_collection(
                    LineCollection(
                        local[np.array(sorted(edges))],
                        colors="#424b52",
                        linewidths=0.45,
                    )
                )
            plotted_cap = (cap - center) @ basis / width
            ax.plot(*plotted_cap.T, color="#0072b2", lw=2.4)
            ax.set(
                xlim=(-3, 3),
                ylim=(7, -1),
                aspect="equal",
                xlabel="Tangential distance / cap width",
                title=f"{title}\n{record['cap_elements']} cap elements; {record['cells']:,} cells",
            )
            ax.tick_params(top=True, right=True, direction="in")
        axes[0].set_ylabel("Downstream distance / cap width")
        if colored:
            colorbar = fig.colorbar(
                collection,
                ax=axes,
                shrink=0.78,
                pad=0.025,
                ticks=[1, 2, 4, 8, 16],
                extend="max",
            )
            colorbar.ax.set_yticklabels(["1", "2", "4", "8", "16"])
            colorbar.set_label("Largest adjacent-cell area ratio")
        fig.savefig(DEST / f"{filename}.svg", metadata={"Date": None})
        svg_path = DEST / f"{filename}.svg"
        svg_path.write_text(
            "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
            encoding="utf-8",
        )
        fig.savefig(OUTPUT / f"{filename}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if REFERENCE.exists():
        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    else:
        from turbodash.apps.app_impeller.model import default_config

        reference = dict(
            geometry_config=default_config(),
            mesh_options={},
            purpose="Same geometry and reference controls; only cap treatment changes",
        )
    if args.regenerate or not all((OUTPUT / f"{name}.npz").exists() for name in NAMES):
        records = generate(reference)
    else:
        records = reference["cases"]
    draw(records)
    print(f"Generated mesh SVGs in {DEST}")


if __name__ == "__main__":
    main()
