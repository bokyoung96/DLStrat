import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from stock.data.layout import Layout


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "input"
        self.root.mkdir()

    def snapshot(self, folder, marker):
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for name in (
            "price.parquet",
            "raw_close.csv",
            "universe_k200.parquet",
            "features/features_price.parquet",
        ):
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(marker.encode())
            files[name] = {
                "destination": name,
                "sha256": hashlib.sha256(marker.encode()).hexdigest(),
            }
        (folder / "manifest.json").write_text(json.dumps({"files": files}))
        return folder

    def test_publish_archives_active_and_never_changes_raw(self):
        old = self.snapshot(self.root / "data", "old")
        active = self.snapshot(self.root / "qw-new", "new")
        raw = self.root / "raw"
        raw.mkdir()
        (raw / "source.csv").write_text("source")
        result = Layout(self.root).publish(active)
        self.assertEqual(result, old.resolve())
        self.assertEqual((result / "price.parquet").read_text(), "new")
        archives = list((self.root / "old").iterdir())
        self.assertEqual(len(archives), 1)
        self.assertEqual((archives[0] / "price.parquet").read_text(), "old")
        self.assertEqual((raw / "source.csv").read_text(), "source")
        self.assertEqual(Layout(self.root).publish(result), result)

    def test_archive_collision_fails_before_moving_anything(self):
        self.snapshot(self.root / "data", "old")
        active = self.snapshot(self.root / "qw-new", "new")
        collision = self.root / "old" / ("a" * 12)
        collision.mkdir(parents=True)
        (collision / "keep.txt").write_text("preserve")
        with patch(
            "stock.data.layout.uuid4", return_value=SimpleNamespace(hex="a" * 32)
        ):
            with self.assertRaises(FileExistsError):
                Layout(self.root).publish(active)
        self.assertTrue(active.exists())
        self.assertEqual((self.root / "data/price.parquet").read_text(), "old")
        self.assertEqual((collision / "keep.txt").read_text(), "preserve")

    def test_failed_promotion_rolls_back_archival(self):
        self.snapshot(self.root / "data", "old")
        active = self.snapshot(self.root / "qw-new", "new")
        original = Path.rename

        def fail(source, destination):
            if source == active.resolve():
                raise OSError("injected promotion failure")
            return original(source, destination)

        with patch.object(Path, "rename", fail):
            with self.assertRaisesRegex(OSError, "injected"):
                Layout(self.root).publish(active)
        self.assertEqual((self.root / "data/price.parquet").read_text(), "old")
        self.assertEqual((active / "price.parquet").read_text(), "new")

    def test_outside_and_corrupt_snapshot_fail_without_moves(self):
        outside = self.snapshot(self.root.parent / "outside", "outside")
        with self.assertRaisesRegex(ValueError, "inside"):
            Layout(self.root).publish(outside)
        active = self.snapshot(self.root / "qw-new", "new")
        (active / "price.parquet").write_text("changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            Layout(self.root).publish(active)
        self.assertTrue(active.exists())
        self.assertFalse((self.root / "data").exists())

    def test_symlink_escape_fails_before_archiving(self):
        outside = self.snapshot(self.root.parent / "outside", "outside")
        link = self.root / "qw-link"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("Creating Windows symlinks requires privileges")
        with self.assertRaises(ValueError):
            Layout(self.root).publish(link)
        self.assertTrue((outside / "price.parquet").exists())

    def test_symlinked_parent_root_can_publish_without_weakening_inner_links(self):
        alias = self.root.parent / "alias"
        try:
            alias.symlink_to(self.root.parent, target_is_directory=True)
        except OSError:
            self.skipTest("Creating Windows symlinks requires privileges")
        root = alias / "input"
        self.snapshot(root / "data", "old")
        active = self.snapshot(root / "qw-new", "new")
        result = Layout(root).publish(active)
        self.assertEqual((result / "price.parquet").read_text(), "new")

        outside = self.snapshot(self.root.parent / "outside", "outside")
        link = root / "qw-link"
        link.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            Layout(root).publish(link)

    def test_organize_preserves_unknowns_and_archives_legacy_root(self):
        self.snapshot(self.root, "legacy")
        old_qw = self.snapshot(self.root / "qw-old", "previous")
        active = self.snapshot(self.root / "qw-new", "new")
        (self.root / "README.md").write_text("keep")
        (self.root / "unknown.bin").write_bytes(b"keep")
        (self.root / "raw").mkdir()
        result = Layout(self.root).organize(active)
        self.assertEqual(result, (self.root / "data").resolve())
        self.assertEqual((result / "price.parquet").read_text(), "new")
        self.assertFalse(old_qw.exists())
        self.assertFalse((self.root / "price.parquet").exists())
        markers = {
            path.read_text() for path in (self.root / "old").glob("*/price.parquet")
        }
        self.assertEqual(markers, {"legacy", "previous"})
        self.assertEqual((self.root / "README.md").read_text(), "keep")
        self.assertEqual((self.root / "unknown.bin").read_bytes(), b"keep")
        self.assertTrue((self.root / "raw").is_dir())

    def test_organize_root_active_moves_only_dataset_entries(self):
        self.snapshot(self.root, "legacy")
        (self.root / "README.md").write_text("keep")
        result = Layout(self.root).organize(self.root)
        self.assertEqual((result / "price.parquet").read_text(), "legacy")
        self.assertEqual((self.root / "README.md").read_text(), "keep")

    def test_organize_failure_rolls_back_root_files_and_existing_data(self):
        self.snapshot(self.root, "legacy")
        self.snapshot(self.root / "data", "old")
        original = Path.rename

        def fail(source, destination):
            if source == (self.root / "manifest.json").resolve():
                raise OSError("injected legacy failure")
            return original(source, destination)

        with patch.object(Path, "rename", fail):
            with self.assertRaisesRegex(OSError, "injected"):
                Layout(self.root).organize(self.root)
        self.assertEqual((self.root / "price.parquet").read_text(), "legacy")
        self.assertEqual(
            (self.root / "features/features_price.parquet").read_text(), "legacy"
        )
        self.assertEqual((self.root / "data/price.parquet").read_text(), "old")

    def test_invalid_archive_parent_fails_before_moving(self):
        self.snapshot(self.root / "data", "old")
        active = self.snapshot(self.root / "qw-new", "new")
        (self.root / "old").write_text("not a directory")
        with self.assertRaises((ValueError, NotADirectoryError)):
            Layout(self.root).publish(active)
        self.assertEqual((self.root / "data/price.parquet").read_text(), "old")
        self.assertTrue(active.exists())


if __name__ == "__main__":
    unittest.main()
