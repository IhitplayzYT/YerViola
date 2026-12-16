""" Create portable archives of dirs """
import ctypes
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
import shutil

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

def create_archive(output: Path, selections: list[tuple[str, Path]]) -> dict:
    """Create a gzip tarball; selections are (archive name, source path)."""
    if not selections: raise ValueError("Min of 1 file/dir required for archive")
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    seen = set()
    srcs = {}
    for name, src in selections:
        src_p = Path(src).absolute()
        if output == src_p or (src_p.is_dir() and output.is_relative_to(src_p)): raise ValueError("Output path should be outside src")
        for fname, path in files(name, src_p):
            if fname == MANIFEST or fname in seen: raise ValueError(f"Duplicate or reserved archive path: {fname}")
            seen.add(fname)
            size, cksm = digest(path)
            entries.append({"path": fname, "size": size, "sha256": cksm})
            srcs[fname] = path
    if not entries: raise ValueError("Selected paths have no files")
    for name in seen:
        parts = PurePosixPath(name).parts
        if any("/".join(parts[:index]) in seen for index in range(1, len(parts))): raise ValueError(f"Archive has fpath collisions: {name}")
    manifest = {"schema_version": 1, "algorithm": "sha256", "files": sorted(entries, key=lambda item: item["path"])}
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if len(encoded) > MAX_MANIFEST_BYTES: raise ValueError("Archive manifest exceeds size limit")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent,delete=False) as temp: temp = Path(temp.name)
        with tarfile.open(temp, "w:gz") as archive:
            info = tarfile.TarInfo(MANIFEST)
            info.size = len(encoded)
            info.mode = 0o600
            archive.addfile(info, io.BytesIO(encoded))
            for entry in manifest["files"]:
                path = srcs[entry["path"]]
                archive.add(path, arcname=entry["path"], recursive=False, filter=lambda x: cmp_safe_tar(x))
        _read_verified(temp)
        with temp.open("rb") as stream: os.fsync(stream.fileno())
        _rename_noreplace(temp, output)
        temp = None
        fd = os.open(output.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try: os.fsync(fd)
        finally: os.close(fd)
        return manifest
    finally:
        if temp is not None: temp.unlink(missing_ok=True)

def cmp_safe_tar(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode &= 0o777
    return info

def _read_verified_archive(archive: tarfile.TarFile) -> tuple[dict, dict[str, tarfile.TarInfo]]:
    members = archive.getmembers()
    if not members or members[0].name != MANIFEST or not members[0].isfile() or members[0].size > MAX_MANIFEST_BYTES: raise ValueError("Archive has no bounded manifest")
    manifest = archive.extractfile(members[0])
    if manifest is None: raise ValueError("Can't read mannifest")
    manifest = json.loads(manifest.read(MAX_MANIFEST_BYTES + 1))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("algorithm") != "sha256": raise ValueError("Unsupported manifest version/checksum")
    declared = manifest.get("files")
    if not isinstance(declared, list): raise ValueError("Manifest files has to be list")
    expected = {}
    for entry in declared:
        if (not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or type(entry.get("size")) is not int or entry["size"] < 0 or not isinstance(entry.get("sha256"), str) or len(entry["sha256"]) != 64 or any(character not in "0123456789abcdef" for character in entry["sha256"])): raise ValueError("Invalid/corrupted manifest")
        path = PurePosixPath(entry["path"])
        if (path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts) or entry["path"] == MANIFEST or entry["path"] in expected): raise ValueError("Unsafe/duplicate manifest")
        expected[entry["path"]] = entry
    for x in expected:
        parts = PurePosixPath(x).parts
        if any("/".join(parts[:index]) in expected for index in range(1, len(parts))): raise ValueError("Manifest has path collision")
    actual = {}
    for member in members[1:]:
        path = PurePosixPath(member.name)
        if (not member.isfile() or path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts) or member.name in actual): raise ValueError("Archive contains unsafe/duplicate/non-files")
        actual[member.name] = member
    if set(actual) != set(expected): raise ValueError("Archive members not match manifest")
    for name, member in actual.items():
        entry = expected[name]
        if member.size != entry["size"]: raise ValueError(f"Archive size mismatch: {name}")
        digest = hashlib.sha256()
        size = 0
        stream = archive.extractfile(member)
        if stream is None: raise ValueError(f"Archive member can't be read: {name}")
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
        if size != entry["size"] or digest.hexdigest() != entry["sha256"]: raise ValueError(f"Checksum mismatch: {name}")
    return manifest, actual

def _read_verified(archive_path: Path) -> tuple[dict, dict[str, tarfile.TarInfo]]:
    with tarfile.open(archive_path, "r:gz") as archive: return _read_verified_archive(archive)

def _rename_noreplace(source: Path, destination: Path) -> None:
    """Non replacing copy file/dir"""
    libc = ctypes.CDLL(None, use_errno=True)
    try: renameat2 = libc.renameat2
    except AttributeError as exc: raise OSError("Linux renameat2 required for race free publication") from exc
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    renameat2.restype = ctypes.c_int
    result = renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1)  # RENAME_NOREPLACE
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))

def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    _rename_noreplace(source, destination)

def verify_archive(archive_path: Path) -> dict:
    manifest, _ = _read_verified(Path(archive_path))
    return manifest

def restore_archive(archive_path: Path, dest: Path) -> dict:
    """Verify and restore archive"""
    archive_path, dest = Path(archive_path).absolute(), Path(dest).absolute()
    if dest.exists(): raise ValueError("Restore dest already exist")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            manifest, tree = _read_verified_archive(archive)
            if dest.exists(): raise ValueError("Restore dest must not already exist")
            for name, member in tree.items():
                rel = PurePosixPath(name)
                target = temp.joinpath(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                src = archive.extractfile(member)
                if src is None: raise ValueError(f"Archive member can't be read: {name}")
                with src, target.open("xb") as output:
                    while chunk := src.read(1024 * 1024): output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                target.chmod(0o755 if member.mode & 0o111 else 0o644)
        _rename_directory_noreplace(temp, dest)
    finally:
        if temp.exists(): shutil.rmtree(temp)
    return manifest
