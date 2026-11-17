"""Immutable, verified impeller reference artifacts shared by isolated jobs."""

from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import time
import uuid

REFERENCE_REVISION = "impeller-reference-v2-backend-signatures"
FILES = (
    "reference_mesh.msh",
    "reference_mesh.npz",
    "reference_definition.json",
    "reference_summary.json",
    "reference_report.json",
    "reference_cell_data.npz",
)
VOLUME_OPTIONS = {
    "deformation_method",
    "span_layers",
    "span_stretch",
    "spanwise_distribution",
}


def backend_signature():
    """Read the actual external 2D policy sources, including editable installs."""
    result = {}
    for name in ("scamesh_roberto", "scamesh"):
        spec = find_spec(name)
        if spec is None:
            result[name] = None
            continue
        root = Path(next(iter(spec.submodule_search_locations)))
        result[name] = {
            str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*.py"))
        }
    return result


def fingerprint(config, options):
    """New/unclassified options invalidate safely; only known 3D options drop out."""
    root = Path(__file__).resolve().parents[1]
    sources = [
        root / "geometry/impeller/meshing.py",
        root / "geometry/impeller/splitter_meshing.py",
        root / "geometry/impeller/mesh_domain.py",
        root / "meshing/controls.py",
    ]
    sources += sorted((root / "geometry/impeller").glob("*.py"))
    sources += sorted((root / "geometry/blade_parametrization").glob("*.py"))
    sources += sorted((root / "meshing/kernel/meshing").glob("*.py"))
    policy = {
        str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
        for path in sorted(set(sources))
    }
    reference_options = {
        key: value
        for key, value in options.items()
        if key not in VOLUME_OPTIONS and not key.startswith("endwall_")
    }
    backend = (
        backend_signature()
        if options.get("core_quality_optimization", True)
        and options.get("recombine", True)
        else None
    )
    versions = {name: version(name) for name in ("gmsh", "numpy", "scipy")}
    payload = [REFERENCE_REVISION, versions, policy, backend, config, reference_options]
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def restore(root, key, destination, *, retention_seconds=86400):
    """Return provenance only when all published bytes are present and verified."""
    if (
        not isinstance(key, str)
        or len(key) != 64
        or any(c not in "0123456789abcdef" for c in key)
    ):
        return None
    root, destination = Path(root).resolve(), Path(destination)
    entry = root / key
    if entry.is_symlink() or entry.resolve().parent != root:
        return None
    try:
        record = json.loads((entry / "cache.json").read_text(encoding="utf-8"))
        if record["key"] != key or time.time() - record["created"] > retention_seconds:
            return None
        for name in FILES:
            source = entry / name
            if (
                source.is_symlink()
                or sha256(source.read_bytes()).hexdigest() != record["sha256"][name]
            ):
                return None
        for name in FILES:
            shutil.copyfile(entry / name, destination / name)
        return {
            "hit": True,
            "key": key,
            "created": record["created"],
            "sha256": record["sha256"],
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


def publish(root, key, source):
    """Publish a complete reference atomically; cancelled/partial jobs cannot hit."""
    if (
        not isinstance(key, str)
        or len(key) != 64
        or any(c not in "0123456789abcdef" for c in key)
    ):
        return False
    root, source = Path(root).resolve(), Path(source)
    root.mkdir(parents=True, exist_ok=True)
    if not all((source / name).is_file() for name in FILES):
        return False
    entry = root / key
    if entry.exists():
        return False
    staging = root / (key + ".tmp-" + uuid.uuid4().hex)
    staging.mkdir()
    try:
        hashes = {}
        for name in FILES:
            shutil.copyfile(source / name, staging / name)
            hashes[name] = sha256((staging / name).read_bytes()).hexdigest()
        (staging / "cache.json").write_text(
            json.dumps(
                {
                    "key": key,
                    "created": time.time(),
                    "sha256": hashes,
                    "revision": REFERENCE_REVISION,
                }
            ),
            encoding="utf-8",
        )
        try:
            staging.rename(entry)
        except FileExistsError:
            return False  # Another worker published the same immutable key.
        return True
    finally:
        if (
            staging.exists()
            and staging.resolve().parent == root
            and not staging.is_symlink()
        ):
            shutil.rmtree(staging)


def cleanup(root, *, retention_seconds=86400):
    """Remove only expired entries directly within the dedicated reference cache."""
    root = Path(root).resolve()
    if not root.is_dir():
        return
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or entry.resolve().parent != root:
            continue
        if len(entry.name) < 64 or any(
            c not in "0123456789abcdef" for c in entry.name[:64]
        ):
            continue
        try:
            if time.time() - entry.stat().st_mtime > retention_seconds:
                shutil.rmtree(entry)
        except OSError:
            pass
