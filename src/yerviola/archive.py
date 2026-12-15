""" Create portable archives of dirs """
import ctypes
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

MANIFEST = "YERVIOLA-MANIFEST.json"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024

def digest(path: Path) -> tuple[int, str]:
    """ Returns (size,hash) """
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024): 
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()

def files(archive_name: str, source: Path) -> list[tuple[str, Path]]:
    name = PurePosixPath(archive_name)
    if name.is_absolute() or not name.parts or any(part in {"", ".", ".."} for part in name.parts): raise ValueError(f"Unsafe archive name: {archive_name!r}")
    src = Path(os.path.abspath(source))
    if src.is_symlink() or not src.exists(): raise ValueError(f"Source must exis/not be symlink: {src}")
    if src.is_file(): return [(name.as_posix(), src)]
    if not src.is_dir(): raise ValueError(f"Selected src must be a normal file or dir: {src}")
    res = []
    for curr, dirs, files in os.walk(src, followlinks=False):
        curr = Path(curr)
        for child in dirs:
            path = curr / child
            if (path).is_symlink(): raise ValueError(f"Symlinks not included in archives: {path}")
        for f in files:
            path = curr / f
            if path.is_symlink() or not path.is_file(): raise ValueError(f"Only normal files are included in archives: {path}")
            rel = path.relative_to(src).as_posix()
            res.append((f"{name.as_posix()}/{rel}", path))
    return sorted(res)

