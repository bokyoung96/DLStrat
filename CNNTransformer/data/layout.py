"""Publish input/data and retain previous snapshots under input/old."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from ..core.path import Data


class Layout:
    """Move validated snapshots within one input root, with rollback on failure.

    Renames preserve files rather than copying or deleting them. Callers must
    serialize publications; this is not a concurrent-writer transaction service.
    Configuration changes remain the caller's responsibility.
    """

    def __init__(self, root):
        self.original_root = Path(root).expanduser()
        if not self.original_root.is_absolute():
            self.original_root = Path.cwd() / self.original_root
        self.root = self.original_root.resolve()

    def _inside(self, path):
        path = Path(path).expanduser()
        if not path.is_absolute():
            path = self.original_root / path
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Path must stay inside input root: {path}")
        for ancestor in (path, *path.parents):
            if ancestor == self.original_root:
                break
            if (
                ancestor.is_symlink()
                or getattr(ancestor, "is_junction", lambda: False)()
            ):
                raise ValueError(f"Linked paths cannot be moved: {path}")
            if ancestor.resolve() == self.root:
                break
        return resolved

    def _tree(self, path):
        path = self._inside(path)
        if path.is_dir():
            for child in path.rglob("*"):
                self._inside(child)
        return path

    def _verify(self, snapshot):
        manifest = self._inside(snapshot / "manifest.json")
        report = json.loads(manifest.read_text(encoding="utf-8-sig"))
        entries = report.get("files", {})
        if not isinstance(entries, dict):
            raise ValueError("Snapshot manifest files must be an object")
        required = {
            Data.PRICE.value,
            Data.FEATURES.value,
            Data.UNIVERSE.value,
            Data.RAW_CLOSE.value,
        }
        destinations = set()
        for entry in entries.values():
            destination = entry.get("destination", "")
            if not destination or Path(destination).is_absolute():
                raise ValueError("Snapshot manifest needs relative file destinations")
            file = self._inside(snapshot / destination)
            if not file.is_relative_to(snapshot) or file == snapshot:
                raise ValueError("Manifest files must stay inside their snapshot")
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != entry.get("sha256"):
                raise ValueError(f"Snapshot hash mismatch: {file}")
            destinations.add(destination)
        if required - destinations:
            raise ValueError(
                f"Snapshot manifest missing files: {sorted(required - destinations)}"
            )

    def _archive(self):
        target = self._inside(self.root / "old" / uuid4().hex[:12])
        if target.exists():
            raise FileExistsError(f"Archive destination already exists: {target}")
        return target

    def _move(self, source, target):
        source, target = self._inside(source), self._inside(target)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite: {target}")
        source.rename(target)

    def _execute(self, moves):
        # Check every source tree and destination before the first mutation.
        vacated: set[Path] = set()
        targets: set[Path] = set()
        for source, target in moves:
            source, target = self._tree(source), self._inside(target)
            if not source.exists():
                raise FileNotFoundError(source)
            cleared = any(target.is_relative_to(previous) for previous in vacated)
            if target in targets or (target.exists() and not cleared):
                raise FileExistsError(f"Refusing to overwrite: {target}")
            parent = target.parent
            while not parent.exists():
                parent = parent.parent
            if not parent.is_dir():
                raise NotADirectoryError(parent)
            if source.is_dir() and target.is_relative_to(source):
                raise ValueError("Cannot move a directory into itself")
            vacated.add(source)
            targets.add(target)
        completed, created = [], []
        try:
            for source, target in moves:
                missing, parent = [], target.parent
                while not parent.exists():
                    missing.append(self._inside(parent))
                    parent = parent.parent
                for folder in reversed(missing):
                    folder.mkdir()
                    created.append(folder)
                self._move(source, target)
                completed.append((source, target))
        except Exception as error:
            try:
                for source, target in reversed(completed):
                    if source in created and source.exists():
                        source.rmdir()
                    self._move(target, source)
                for folder in reversed(created):
                    if folder.exists() and not any(folder.iterdir()):
                        folder.rmdir()
            except Exception as rollback:
                raise RuntimeError(
                    f"Publish failed ({error}); rollback needs inspection: {rollback}"
                ) from error
            raise

    def _active(self, snapshot):
        active = self._inside(snapshot)
        for protected in (self.root / "raw", self.root / "old"):
            if active == protected or active.is_relative_to(self.root / "raw"):
                raise ValueError(
                    "Raw sources and the archive root cannot become active data"
                )
        if not active.is_dir():
            raise ValueError(f"Snapshot must be a directory: {active}")
        data = self._inside(self.root / "data")
        if active != data and active.is_relative_to(data):
            raise ValueError(
                "A snapshot cannot be nested inside the active data folder"
            )
        return active, data

    def publish(self, snapshot):
        active, data = self._active(snapshot)
        if active == data:
            return data
        if active == self.root:
            raise ValueError("Use organize() for a legacy root-level snapshot")
        self._verify(active)
        moves = [(data, self._archive())] if data.exists() else []
        moves.append((active, data))
        self._execute(moves)
        return data

    def organize(self, active):
        active, data = self._active(active)
        self._verify(active)
        names = {Path(kind.value).parts[0] for kind in Data} | {
            "manifest.json",
            "raw.csv",
        }
        legacy = [
            self.root / name for name in sorted(names) if (self.root / name).exists()
        ]
        moves = []
        if data.exists() and active != data:
            moves.append((data, self._archive()))
        if active != self.root and active != data:
            moves.append((active, data))
        for folder in sorted(self.root.glob("qw-*")):
            if folder != active and folder.is_dir():
                if active.is_relative_to(folder):
                    raise ValueError(
                        "Organize requires a snapshot outside other qw-* folders"
                    )
                moves.append((folder, self._archive()))
        if legacy:
            target = data if active == self.root else self._archive()
            moves.extend((source, target / source.name) for source in legacy)
        self._execute(moves)
        return data
