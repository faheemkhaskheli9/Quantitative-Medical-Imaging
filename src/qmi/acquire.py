"""Pinned public research datasets; no images or derived private metadata in git."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import random
import re
import tarfile
import tempfile
from urllib.request import urlopen

from .datasets import read_manifest


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    md5: str
    license: str
    max_bytes: int


def digests(path):
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            md5.update(block)
            sha.update(block)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest(), "bytes": size}


def verify(path, source):
    result = digests(path)
    if result["md5"] != source.md5 or not 0 < result["bytes"] <= source.max_bytes:
        raise ValueError("publisher checksum or size mismatch")
    return result


def acquire(source, directory, *, local_file=None, terms_confirmed=False):
    if not terms_confirmed:
        raise ValueError("review dataset terms and explicitly confirm before acquisition")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.filename
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / source.filename
            if local_file is not None:
                verify(local_file, source)
                shutil.copyfile(local_file, staged)
            else:
                with urlopen(source.url, timeout=60) as response, staged.open("wb") as out:
                    size = 0
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        size += len(block)
                        if size > source.max_bytes:
                            raise ValueError("download exceeds size limit")
                        out.write(block)
            verify(staged, source)
            # Atomic no-overwrite publication on the same filesystem.
            target.hardlink_to(staged)
    metadata = {"source": source.url, "license": source.license,
                "terms_confirmed": True, **verify(target, source)}
    return target, metadata


SOURCES = {"msd-spleen": Source("Task09_Spleen.tar",
    "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar",
    "410d4a301da4e5b2f6f86ec3ddba524e", "CC BY-SA 4.0", 2_000_000_000)}


def make_manifest(archive, output, *, expected_cases=41):
    """Extract only matched labelled pairs; no archive-supplied paths are used for writes."""
    output = Path(output)
    with tarfile.open(archive, "r:*") as tar:
        members = {}
        for member in tar:
            path = PurePosixPath(member.name)
            parts = path.parts
            if len(parts) != 3 or parts[0] != "Task09_Spleen":
                continue
            if parts[1] not in ("imagesTr", "labelsTr") or not re.fullmatch(r"spleen_\d+\.nii\.gz", parts[2]):
                continue
            key = (parts[1], parts[2])
            if key in members or not member.isfile() or not 0 < member.size <= 200_000_000:
                raise ValueError("duplicate or unsafe labelled archive member")
            members[key] = member
        images = {name for role, name in members if role == "imagesTr"}
        labels = {name for role, name in members if role == "labelsTr"}
        if images != labels or len(images) != expected_cases or expected_cases < 3:
            raise ValueError("unexpected labelled case inventory")
        names = sorted(images)
        random.Random(17).shuffle(names)
        n_test = max(1, int(len(names) * .15))
        n_val = n_test
        output.mkdir(parents=True, exist_ok=False)
        cases = []
        for i, name in enumerate(names):
            split = "test" if i < n_test else "validation" if i < n_test + n_val else "train"
            entry = {"id": name.removesuffix(".nii.gz"), "group": name.removesuffix(".nii.gz"),
                     "split": split}
            for key, role in (("image", "imagesTr"), ("mask", "labelsTr")):
                rel = Path(role) / name
                dest = output / rel
                dest.parent.mkdir(exist_ok=True)
                with tar.extractfile(members[role, name]) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                entry[key] = rel.as_posix()
                entry[key + "_sha256"] = digests(dest)["sha256"]
            cases.append(entry)
        manifest = {"source": SOURCES["msd-spleen"].url, "license": SOURCES["msd-spleen"].license,
                    "terms_confirmed": True, "split_seed": 17,
                    "grouping": "case identifier proxy; patient identity unverified",
                    "cases": cases}
        path = output / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        return path


def inspect_dataset(name, path, metadata):
    output = path.parent / "labelled"
    manifest_path = output / "manifest.json"
    if not manifest_path.exists():
        make_manifest(path, output)
    manifest, cases = read_manifest(manifest_path)
    if len(cases) != 41 or manifest["source"] != SOURCES[name].url or manifest.get("split_seed") != 17:
        raise ValueError("existing manifest does not match pinned source contract")
    return {"status": "verified_case_manifest", "manifest": str(manifest_path),
            "labelled_cases": len(cases), "grouping": "case proxy, not verified patient-level"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(SOURCES))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--local-file", type=Path)
    parser.add_argument("--confirm-data-terms", action="store_true")
    args = parser.parse_args(argv)
    source = SOURCES[args.dataset]
    path, meta = acquire(source, args.data_dir / args.dataset, local_file=args.local_file,
                         terms_confirmed=args.confirm_data_terms)
    details = inspect_dataset(args.dataset, path, meta)
    print(json.dumps({"file": str(path), **meta, **details}, indent=2))


if __name__ == "__main__":
    main()
