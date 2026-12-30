"""Checksum-verified staging and a bounded cache of immutable input blobs."""

import errno
import fcntl
import hashlib
import os
import re
import stat
from collections.abc import Callable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

from .artifacts import ExpectedFile

SHA256 = re.compile(r"[0-9a-f]{64}$")

# Verify if the file at path is same as expected[addedd the before and after read stat check to ensure file is normal file and not symlink
def verify_file(path: Path, expected: ExpectedFile) -> bool:
    try: fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError: return False
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size != expected.size: return False
        digest = hashlib.sha256()
        with os.fdopen(os.dup(fd), "rb") as stream:
            while chunk := stream.read(1024 * 1024): digest.update(chunk)
        after = os.fstat(fd)
        return (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) and digest.hexdigest() == expected.sha256
    finally: os.close(fd)

def stage_verified(chunks: Iterator[bytes], expected: ExpectedFile, destination: Path | None) -> None:
    digest, size = hashlib.sha256(), 0
    with NamedTemporaryFile(dir=destination.parent if destination else None) as temp:
        try:
            for block in chunks:
                size += len(block)
                if size > expected.size: raise ValueError("Transfer exceeded size limit")
                digest.update(block)
                if destination is not None: temp.write(block)
        finally:
            if hasattr(chunks, "close"): chunks.close()
        if size != expected.size or digest.hexdigest() != expected.sha256: raise ValueError("Transfer did not match checksum")
        if destination is not None:
            temp.flush()
            os.fsync(temp.fileno())
            destination.hardlink_to(temp.name)

class BlobCache:
    def __init__(self, root: Path, capacity: int):
        if capacity <= 0: raise ValueError("Cache capacity must be positive")
        self.root = root
        self.capacity = capacity

    # Ensure root exists
    def _prepare_root(self) -> None:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            metadata = os.fstat(fd)
            if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid(): raise ValueError("Blob cache dir mujst be owned by user")
            os.fchmod(fd, 0o700)
        finally:
            os.close(fd)

    def _entries(self):
        if self.root.is_dir():
            for entry in self.root.iterdir():
                if SHA256.fullmatch(entry.name) and not entry.is_symlink():
                    try: status = entry.stat()
                    except FileNotFoundError: continue
                    if stat.S_ISREG(status.st_mode) and status.st_uid == os.getuid(): yield entry, status

    def inventory(self, limit: int = 512) -> list[str]: self._prepare_root(); return [entry.name for entry, _ in  sorted(self._entries(), key=lambda entry: (-entry[1].st_mtime_ns, entry[0].name))[:limit]]

    def materialize(self, expected: ExpectedFile, destination: Path,read_source: Callable[[], Iterator[bytes]]) -> bool:
        self._prepare_root()
        fd = os.open(self.root / ".cache.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_nlink != 1:
            os.close(fd)
            raise ValueError("Blob cache lock must be owned by user")
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            path = self.root / expected.sha256
            try: cache_metadata = path.stat()
            except OSError: cache_metadata = None
            hit = (cache_metadata is not None and stat.S_ISREG(cache_metadata.st_mode) and cache_metadata.st_uid == os.getuid() and cache_metadata.st_mode & 0o077 == 0 and verify_file(path, expected))
            if not hit:
                if path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1: path.unlink()
                if path.exists() or path.is_symlink() or not self._make_room(expected.size):
                    stage_verified(read_source(), expected, destination)
                    return False
                stage_verified(read_source(), expected, path)
            try: destination.hardlink_to(path)
            except OSError as exc:
                if exc.errno != errno.EXDEV: raise
                with path.open("rb") as stream: stage_verified(iter(lambda: stream.read(1024**2), b""), expected, destination)
            os.utime(path, None)
            return hit

    def _make_room(self, size: int) -> bool:
        if size > self.capacity: return False
        entries = sorted(self._entries(), key=lambda entry: (entry[1].st_mtime_ns, entry[0].name))
        rem = self.capacity - sum(status.st_size for _, status in entries)
        for f, meta in entries:
            if rem >= size: break
            if meta.st_nlink == 1:
                f.unlink()
                rem += meta.st_size
        return rem >= size