"""Manifest-driven pair loading. All files remain local."""
import hashlib
import json
from pathlib import Path

from .geometry import binary_array
from .io import load_nifti


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _safe_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("manifest path must be a local file under manifest root")
    return path


def read_manifest(path):
    """Verify source terms, file digests, group split and local paths before opening volumes."""
    manifest = json.loads(Path(path).read_text())
    if not manifest.get("source") or not manifest.get("license") or not manifest.get("terms_confirmed"):
        raise ValueError("source, license and terms confirmation required")
    roles = {"train", "validation", "test"}
    seen_ids, groups, images = set(), {}, {}
    result = []
    root = Path(path).resolve().parent
    for entry in manifest["cases"]:
        cid, group, role = entry["id"], entry["group"], entry["split"]
        if not cid or not group or cid in seen_ids or role not in roles:
            raise ValueError("invalid case or split")
        if group in groups and groups[group] != role:
            raise ValueError("group overlaps splits")
        seen_ids.add(cid)
        groups[group] = role
        image, label = [_safe_path(root, entry[k]) for k in ("image", "mask")]
        for name, f in [("image", image), ("mask", label)]:
            if file_sha256(f) != entry[name + "_sha256"]:
                raise ValueError("digest mismatch")
        digest = entry["image_sha256"]
        if digest in images and images[digest] != role:
            raise ValueError("duplicate image content crosses split")
        images[digest] = role
        result.append((cid, role, image, label))
    if set(groups.values()) != roles:
        raise ValueError("train, validation and test must all be present")
    return manifest, result


def load_pair(entry):
    cid, role, image_path, mask_path = entry
    image = load_nifti(image_path, max_voxels=20_000_000)
    mask = load_nifti(mask_path, max_voxels=20_000_000)
    binary_array(mask.data)
    if not image.aligned(mask):
        raise ValueError("image/mask physical geometry mismatch")
    if image.data.size > 20_000_000:
        raise ValueError("volume exceeds pilot voxel budget; use documented physical-space crop")
    return cid, role, image, mask
