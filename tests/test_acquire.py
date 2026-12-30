import hashlib
from pathlib import Path
import tempfile
import unittest

from qmi.acquire import Source, acquire


class AcquisitionTest(unittest.TestCase):
    def test_checksum_terms_and_existing_file(self):
        data = b"test data"
        src = Source("test.bin", "https://example.invalid/test.bin",
                     hashlib.md5(data, usedforsecurity=False).hexdigest(), "test", 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / "fixture"
            local.write_bytes(data)
            with self.assertRaises(ValueError):
                acquire(src, root / "out", local_file=local)
            good, meta = acquire(src, root / "out", local_file=local, terms_confirmed=True)
            self.assertEqual(good.read_bytes(), data)
            self.assertEqual(meta["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(acquire(src, root / "out", terms_confirmed=True)[0], good)
            good.write_bytes(b"corruption")
            with self.assertRaises(ValueError):
                acquire(src, root / "out", local_file=local, terms_confirmed=True)

    def test_bad_local_file_not_published(self):
        src = Source("test.bin", "https://example.invalid", "0" * 32, "test", 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / "fixture"
            local.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                acquire(src, root / "out", local_file=local, terms_confirmed=True)
            self.assertFalse((root / "out" / src.filename).exists())


class SpleenManifestTest(unittest.TestCase):
    def test_only_labelled_pairs_and_fixed_split(self):
        from io import BytesIO
        import tarfile

        from qmi.acquire import make_manifest
        from qmi.datasets import read_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "fixture.tar"
            with tarfile.open(archive, "w") as tar:
                paths = [f"Task09_Spleen/{role}/spleen_{i}.nii.gz"
                         for role in ("imagesTr", "labelsTr") for i in range(3)]
                paths.append("../unsafe")
                for path in paths:
                    data = path.encode()
                    member = tarfile.TarInfo(path)
                    member.size = len(data)
                    tar.addfile(member, BytesIO(data))
            manifest = make_manifest(archive, root / "out", expected_cases=3)
            _, pairs = read_manifest(manifest)
            self.assertEqual(len(pairs), 3)
            self.assertEqual({entry[1] for entry in pairs}, {"train", "validation", "test"})
            self.assertFalse((root / "unsafe").exists())
            with self.assertRaises(ValueError):
                make_manifest(archive, root / "bad", expected_cases=4)
