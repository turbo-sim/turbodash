"""Sparse P1 vector elasticity for residual passage-mesh displacement."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

def _triangles(cells):
    parts = []
    for block in cells.values():
        parts.append(block[:, :3])
        if block.shape[1] == 4:
            parts.append(block[:, [0, 2, 3]])
    return np.concatenate(parts)

def assemble_stiffness(xy, cells, collar, pitch, *, radius_factor=1., strength=10., nu=.3, mode="distance"):
    """P1 plane strain; inverse-area, constant or smooth collar-distance E."""
    triangles = _triangles(cells)
    p = xy[triangles]
    a, b = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
    twice = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    if np.any(twice == 0):
        raise ValueError("A reference triangle is degenerate.")
    area = .5*np.abs(twice)
    dx = (np.roll(p[:, :, 1], -1, axis=1)-np.roll(p[:, :, 1], -2, axis=1))/twice[:, None]
    dy = (np.roll(p[:, :, 0], -2, axis=1)-np.roll(p[:, :, 0], -1, axis=1))/twice[:, None]
    B = np.zeros((len(p), 3, 6))
    B[:, 0, 0::2], B[:, 1, 1::2] = dx, dy
    B[:, 2, 0::2], B[:, 2, 1::2] = dy, dx
    D = np.array([[1-nu, nu, 0], [nu, 1-nu, 0], [0, 0, (1-2*nu)/2]])/((1+nu)*(1-2*nu))
    distance = cKDTree(xy[collar]).query(p.mean(axis=1))[0]
    if mode == "constant":
        E = np.ones(len(p))
    elif mode == "area":
        E = np.clip(np.median(area)/area, .1, 1000.)
    elif mode == "distance":
        # Smooth compact stiff region: radius is in reference chart units.
        s = np.clip(1-distance/(radius_factor*pitch), 0, 1)
        E = 1+strength*s*s*(3-2*s)
    else:
        raise ValueError("mode must be constant, area or distance")
    Ke = np.einsum("eai,ab,ebj,e->eij", B, D, B, area*E, optimize=True)
    dofs = (2*triangles[:, :, None]+[0, 1]).reshape(-1, 6)
    K = coo_matrix((Ke.ravel(), (np.repeat(dofs, 6, axis=1).ravel(), np.tile(dofs, (1, 6)).ravel())),
                   shape=(2*len(xy), 2*len(xy))).tocsc()
    return K, {"formulation": "P1 plane-strain elasticity on reference quad diagonals(0,2)",
               "mode": mode, "poisson_ratio": nu, "stiffness_radius_pitch": radius_factor,
               "stiffness_radius_mm": radius_factor*pitch, "stiffness_strength": strength,
               "young_modulus_min": float(E.min()), "young_modulus_max": float(E.max()),
               "distance_definition": "distance from reference triangle centroid to nearest protected collar node"}
