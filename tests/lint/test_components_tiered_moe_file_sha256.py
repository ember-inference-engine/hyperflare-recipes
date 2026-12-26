import ast
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

PACKER_PATH = (
    Path(__file__).resolve().parents[2]
    / "hyperflare_recipes"
    / "components"
    / "tiered_moe"
    / "packer.py"
)


def _load_file_sha256():
    tree = ast.parse(PACKER_PATH.read_text(encoding="utf-8"))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_FILE_SHA256_MAX_BYTES"
            for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "_file_sha256":
            selected.append(node)
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {
        "hashlib": hashlib,
        "os": os,
        "Path": Path,
        "stat": stat,
    }
    exec(
        compile(ast.fix_missing_locations(module), str(PACKER_PATH), "exec"),
        namespace,
    )
    return namespace["_file_sha256"], namespace


FILE_SHA256, _NAMESPACE = _load_file_sha256()


class TieredPackFileSha256Tests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.path = self.root / "segment.bin"
        self.data = b"tiered-moe-segment-payload" * 100
        self.path.write_bytes(self.data)

    def test_stable_regular_file_hashes_and_symlink_fails_closed(self):
        expected = hashlib.sha256(self.data).hexdigest()
        self.assertEqual(FILE_SHA256(self.path), expected)
        link = self.root / "segment.link"
        os.symlink(self.path.name, link)
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            FILE_SHA256(link)

    def test_present_non_regular_and_broken_symlink_paths_fail_closed(self):
        fifo = self.root / "fifo.bin"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(ValueError, "must be a regular file|cannot be opened"):
            FILE_SHA256(fifo)
        dangling = self.root / "dangling.bin"
        os.symlink("missing.bin", dangling)
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            FILE_SHA256(dangling)
        directory = self.root / "dir.bin"
        directory.mkdir()
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            FILE_SHA256(directory)
        missing = self.root / "missing.bin"
        with self.assertRaisesRegex(ValueError, "cannot be inspected"):
            FILE_SHA256(missing)

    def test_oversized_and_changing_size_files_fail_closed(self):
        with mock.patch.dict(_NAMESPACE, {"_FILE_SHA256_MAX_BYTES": 64}):
            with self.assertRaisesRegex(ValueError, "exceeds 64 bytes"):
                FILE_SHA256(self.path)
        self.assertGreaterEqual(_NAMESPACE["_FILE_SHA256_MAX_BYTES"], 4 << 30)

    def test_path_replacement_after_open_is_rejected(self):
        replacement = self.root / "replacement.bin"
        replacement.write_bytes(b"replacement-bytes")
        real_close = os.close
        swapped = False

        def close_then_swap(fd):
            nonlocal swapped
            if not swapped:
                swapped = True
                os.replace(replacement, self.path)
            return real_close(fd)

        with mock.patch.object(os, "close", close_then_swap):
            with self.assertRaisesRegex(ValueError, "changed while hashing"):
                FILE_SHA256(self.path)
        self.assertTrue(swapped)

    def test_symlink_input_is_rejected_before_open(self):
        first = self.root / "first.bin"
        first.write_bytes(b"first-target")
        link = self.root / "segment.link"
        os.symlink(first.name, link)
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            FILE_SHA256(link)

    def test_regular_to_symlink_same_inode_swap_is_rejected(self):
        real_close = os.close
        swapped = False

        def close_then_symlink(fd):
            nonlocal swapped
            if not swapped:
                swapped = True
                os.rename(self.path, self.root / "moved.bin")
                os.symlink("moved.bin", self.path)
            return real_close(fd)

        with mock.patch.object(os, "close", close_then_symlink):
            with self.assertRaisesRegex(ValueError, "changed while hashing"):
                FILE_SHA256(self.path)
        self.assertTrue(swapped)

    def test_same_inode_symlink_swap_between_stat_and_lstat_is_rejected(self):
        real_stat = os.stat
        swapped = False

        def stat_then_swap(target, *args, **kwargs):
            nonlocal swapped
            result = real_stat(target, *args, **kwargs)
            if not swapped and Path(target) == self.path:
                swapped = True
                os.rename(self.path, self.root / "moved.bin")
                os.symlink("moved.bin", self.path)
            return result

        with mock.patch.object(os, "stat", stat_then_swap):
            with self.assertRaisesRegex(ValueError, "changed while hashing"):
                FILE_SHA256(self.path)
        self.assertTrue(swapped)
        self.assertTrue(self.path.is_symlink())


if __name__ == "__main__":
    unittest.main()
