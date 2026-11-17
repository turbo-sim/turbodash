"""Actual shared/periodic/slab neighbor expansion measurements."""
import numpy as np

def distribution(x):
    x=np.asarray(x);return {"count":x.size,"min":float(x.min()),"median":float(np.median(x)),"p95":float(np.quantile(x,.95)),"p99":float(np.quantile(x,.99)),"max":float(x.max())}

def reference_neighbor_pairs(section):
    """Unique physical and periodic cell neighbors on one reference section."""
    from turbodash.meshing.kernel.meshing.mesh_2d import edge_topology
    cells = [cell for kind in sorted(section["cells"]) for cell in section["cells"][kind]]
    owners = edge_topology(cells)
    interior = np.asarray([[items[0][0], items[1][0]] for items in owners.values() if len(items) == 2], dtype=int)
    mapping = dict(zip(section["slave"].tolist(), section["master"].tolist()))
    periodic = []
    for edge in section["boundaries"]["periodic_right"]:
        target = tuple(sorted(mapping[int(node)] for node in edge))
        periodic.append([owners[tuple(sorted(map(int, edge)))][0][0], owners[target][0][0]])
    return interior, np.asarray(periodic, dtype=int)

def volume_neighbor_measurements(section, volume):
    """True 3D volume ratios across shared and periodic faces, not area proxies.

    The same reference graph is swept through every layer. In-plane and
    span-direction ratios are separated because span clustering intentionally
    changes cell volumes. Ratios of an invalid volume use absolute values for
    diagnostic display; validity is reported independently and takes priority.
    """
    interior, periodic = reference_neighbor_pairs(section)
    pairs = np.concatenate((interior, periodic))
    v = np.abs(np.asarray(volume, dtype=float))
    floor = np.finfo(float).tiny
    v = np.maximum(v, floor)
    def ratio(a, b):
        return np.maximum(a / b, b / a)
    in_plane = ratio(v[:, pairs[:, 0]], v[:, pairs[:, 1]])
    periodic_values = ratio(v[:, periodic[:, 0]], v[:, periodic[:, 1]])
    along_span = ratio(v[:-1], v[1:])
    maximum = np.ones_like(v)
    for layer in range(len(v)):
        np.maximum.at(maximum[layer], pairs[:, 0], in_plane[layer])
        np.maximum.at(maximum[layer], pairs[:, 1], in_plane[layer])
    maximum[:-1] = np.maximum(maximum[:-1], along_span)
    maximum[1:] = np.maximum(maximum[1:], along_span)
    all_values = np.concatenate((in_plane.ravel(), along_span.ravel()))
    return {"all_shared_and_periodic_faces": distribution(all_values),
            "in_plane_faces_including_periodic": distribution(in_plane),
            "span_direction_faces": distribution(along_span),
            "periodic_faces": distribution(periodic_values),
            "equivalent_linear_ratio": distribution(np.cbrt(all_values)),
            "internal_section_pairs": len(interior), "periodic_section_pairs": len(periodic),
            "definition": "max(abs(Vi)/abs(Vj),abs(Vj)/abs(Vi)) across actual shared/periodic cell faces; cube root is equivalent isotropic linear ratio",
            "cell_maximum_ratio": maximum}
