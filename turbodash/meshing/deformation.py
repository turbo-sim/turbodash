"""Reusable residual displacement methods on a shared reference mesh.

Every method imposes the same full collar and passage boundary coordinates.
No post-deformation repair, remeshing or quality optimization is hidden here.
"""

from time import perf_counter
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial.distance import cdist
from turbodash.meshing.kernel.meshing.mesh_3d import _mean_value_adjacency
from turbodash.meshing.residual_elasticity import assemble_stiffness
from dataclasses import dataclass
from types import MappingProxyType

DEFAULT_METHOD = "rbf_tps"
POLICY_VERSION = "meridional-residual-v1"


@dataclass(frozen=True)
class DeformationMethod:
    label: str
    description: str


METHODS = MappingProxyType(
    {
        "elastic": DeformationMethod(
            "Linear elasticity with collar stiffening",
            "Fast sparse alternative with a smooth stiff band around the inflation collars. It balanced quality and cost well in the original turbine/splitter benchmark, but inverted free-core cells in the additional rounded-edge integration case.",
        ),
        "harmonic": DeformationMethod(
            "Mean-value harmonic",
            "Fast global displacement averaging. Inexpensive, but the tested impeller had larger distortion and neighboring-volume jumps than elasticity.",
        ),
        "elastic_uniform": DeformationMethod(
            "Linear elasticity with uniform stiffness",
            "Coupled elastic displacement with constant stiffness. A useful comparison with collar-stiffened elasticity.",
        ),
        "biharmonic": DeformationMethod(
            "Graph biharmonic",
            "Smooth squared graph-Laplacian displacement. It gave good turbine quality but inverted an impeller cell in the benchmark; inspect the resulting volume.",
        ),
        "rbf_tps": DeformationMethod(
            "Global thin-plate radial basis functions",
            "Recommended default: globally supported displacement interpolation with an affine tail. It kept the additional rounded-edge integration case valid where the tested elastic methods inverted free-core cells. Dense setup and memory cost are higher than sparse elasticity.",
        ),
        "rbf_wendland": DeformationMethod(
            "Compact Wendland C2 radial basis functions",
            "Displacement interpolation with a three-pitch kernel radius and an affine tail. The current implementation uses dense algebra; it was slower without a consistent quality advantage.",
        ),
    }
)


def resolve_method(name=None):
    name = DEFAULT_METHOD if name is None else name
    if not isinstance(name, str) or name not in METHODS:
        raise ValueError(
            "Unknown mesh deformation method. Choose: " + ", ".join(METHODS)
        )
    return name


LABELS = {
    "harmonic": "Mean-value harmonic",
    "elastic": "Linear elasticity, collar stiffening",
    "elastic_uniform": "Linear elasticity, uniform stiffness",
    "biharmonic": "Graph biharmonic",
    "rbf_tps": "Global thin-plate RBF",
    "rbf_wendland": "Compact Wendland C2 RBF",
}


def edges(section):
    return np.unique(
        np.sort(
            np.concatenate(
                [
                    np.stack((block, np.roll(block, -1, axis=1)), axis=-1).reshape(
                        -1, 2
                    )
                    for block in section["cells"].values()
                    if len(block)
                ]
            ),
            axis=1,
        ),
        axis=0,
    )


def kernel(distance, name):
    if name == "rbf_tps":
        result = np.zeros_like(distance)
        positive = distance > 0
        result[positive] = distance[positive] ** 2 * np.log(distance[positive])
        return result
    t = distance / 3.0
    return np.maximum(1 - t, 0) ** 4 * (4 * t + 1)


class Extension:
    def __init__(self, name, section, collar, pitch):
        started = perf_counter()
        self.name = name = resolve_method(name)
        self.reference = section["xy"]
        boundary = np.unique(
            np.concatenate([x.ravel() for x in section["boundaries"].values()])
        )
        self.fixed = np.union1d(boundary, collar)
        self.free = np.setdiff1d(np.arange(len(self.reference)), self.fixed)
        self.info = {
            "method": name,
            "fixed_nodes": len(self.fixed),
            "free_nodes": len(self.free),
            "boundary_policy": "Identical meridional full collar and all exact passage cuts",
            "repairs": 0,
            "quality_optimization": False,
        }
        if name in ("elastic", "elastic_uniform"):
            K, description = assemble_stiffness(
                self.reference,
                section["cells"],
                collar,
                pitch,
                radius_factor=0.5,
                strength=3.0,
                nu=0.45,
                mode="distance" if name == "elastic" else "constant",
            )
            fixed = (2 * self.fixed[:, None] + [0, 1]).ravel()
            free = (2 * self.free[:, None] + [0, 1]).ravel()
            self.factor = splu(K[free][:, free].tocsc())
            self.coupling = K[free][:, fixed]
            self.info.update(description, operator_nonzeros=K.nnz)
        elif name in ("harmonic", "biharmonic"):
            adjacency = _mean_value_adjacency(self.reference, section["cells"])
            degree = np.asarray(adjacency.sum(1)).ravel()
            K = diags(degree) - adjacency
            if name == "biharmonic":
                L = diags(1 / degree) @ K
                K = L.T @ L
            self.factor = splu(K[self.free][:, self.free].tocsc())
            self.coupling = K[self.free][:, self.fixed].tocsc()
            self.info.update(
                operator_nonzeros=K.nnz,
                formulation=(
                    "Squared row-normalized graph Laplacian, not continuum FEM biharmonic"
                    if name == "biharmonic"
                    else "Positive mean-value graph weights"
                ),
            )
        else:
            mesh_edges = edges(section)
            fixed_edge = np.isin(mesh_edges, self.fixed)
            crossing = fixed_edge.any(1) & (~fixed_edge).any(1)
            front = np.unique(mesh_edges[crossing][fixed_edge[crossing]])
            self.controls = np.union1d(front, boundary)
            self.coordinates = (self.reference - self.reference.mean(0)) / pitch
            locations = self.coordinates[self.controls]
            polynomial = np.column_stack((np.ones(len(locations)), locations))
            matrix = np.zeros((len(locations) + 3, len(locations) + 3))
            matrix[:-3, :-3] = kernel(cdist(locations, locations), name)
            matrix[np.arange(len(locations)), np.arange(len(locations))] += 1e-12
            matrix[:-3, -3:] = polynomial
            matrix[-3:, :-3] = polynomial.T
            self.factor = lu_factor(matrix, check_finite=False)
            self.evaluation = np.column_stack(
                (
                    kernel(cdist(self.coordinates[self.free], locations), name),
                    np.ones(len(self.free)),
                    self.coordinates[self.free],
                )
            )
            self.info.update(
                controls=len(self.controls),
                support_pitch=3.0 if name == "rbf_wendland" else None,
                interpolation_matrix_mib=matrix.nbytes / 1024**2,
                evaluation_map_mib=self.evaluation.nbytes / 1024**2,
                interpolation_ridge=1e-12,
                polynomial_tail="Affine",
                implementation="Dense LU and cached dense evaluation, including for compact kernel",
            )
        self.info["setup_seconds"] = perf_counter() - started

    def solve(self, backgrounds, targets):
        if self.name.startswith("rbf_"):
            rhs = np.zeros((len(self.controls) + 3, 2 * len(targets)))
            rhs[:-3] = np.concatenate(
                [
                    t[self.controls] - b[self.controls]
                    for b, t in zip(backgrounds, targets)
                ],
                axis=1,
            )
            coefficient = lu_solve(self.factor, rhs, check_finite=False)
            predicted = self.evaluation @ coefficient
            result = backgrounds.copy()
            for i in range(len(targets)):
                result[i, self.free] += predicted[:, 2 * i : 2 * i + 2]
            result[:, self.fixed] = targets[:, self.fixed]
            return result
        result = []
        for background, target in zip(backgrounds, targets):
            q = background.copy()
            delta = target[self.fixed] - background[self.fixed]
            if self.name.startswith("elastic"):
                free_delta = self.factor.solve(-self.coupling @ delta.ravel()).reshape(
                    -1, 2
                )
            else:
                free_delta = self.factor.solve(-self.coupling @ delta)
            q[self.free] += free_delta
            q[self.fixed] = target[self.fixed]
            result.append(q)
        return np.asarray(result)


class MeridionalDeformation:
    """One meridional correspondence and cached residual operator per mesh.

    All methods use the same prescribed collars and passage cuts. Failed
    deformation remains a failed result; no silent method fallback or repair.
    """

    def __init__(self, design, section, numerics, method=DEFAULT_METHOD):
        from .meridional import MeridionalCorrespondence

        self.method = resolve_method(method)
        self.design, self.section = design, section
        self.correspondence = MeridionalCorrespondence(design, section, numerics)
        self.operator = Extension(
            self.method, section, self.correspondence.collar, design.mapping.pitch
        )

    def deform(self, eta):
        if abs(float(eta) - self.design.reference_span) < 1e-14:
            return self.section["xy"].copy()
        background = self.correspondence.background(float(eta))
        target = self.correspondence.prescribed(float(eta), background)
        result = self.operator.solve(background[None], target[None])[0]
        return self.design._deformation._validate(result, self.design.mapping.pitch)

    def diagnostics(self):
        return {
            "method": METHODS[self.method].label,
            "method_id": self.method,
            "policy_version": POLICY_VERSION,
            "coordinate_basis": "annular_conformal_reference_mm",
            "coordinate_correspondence": "Normalized physical meridional distance",
            "wall_names": list(self.section["wall_names"]),
            "fixed_nodes": len(self.operator.fixed),
            "free_nodes": len(self.operator.free),
            "operator": self.operator.info,
            "quality_optimization": False,
            "repairs": [],
            "normal_spacing": "Reference-chart offsets; physical 3D wall-normal spacing is measured separately",
        }
