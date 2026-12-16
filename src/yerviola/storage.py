""" HDFS and local fs abstractions """
import os
import re
import hashlib
import json
import selectors
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote, urlsplit
from uuid import uuid4
import tempfile

PATH_SEGMENT = re.compile(r"[A-Za-z0-9_.-]+")
CHUNK_BYTES = 1024 * 1024

# Validates hdfs url
def hdfs_uri(value: str) -> str:
    uri = urlsplit(value)
    if (uri.scheme != "hdfs" or not uri.hostname or uri.username or uri.password or uri.query or uri.fragment or not uri.path.startswith("/") or any(segment in {"", ".", ".."} or not PATH_SEGMENT.fullmatch(segment) for segment in uri.path.split("/")[1:]) or any(char.isspace() for char in uri.netloc)): raise ValueError("Use an absolute HDFS URI with literal, non-traversing path segments")
    _ = uri.port # AI told that urlsplit is lazy hence we do this to validate correct port
    return uri.geturl()

# Check if val has common suffix to root
def under_root(value: str, root: str) -> bool:
    path, prefix = dataset_uri(value), dataset_uri(root)
    if prefix.startswith("file:") and path.startswith("file:"): return local_path(path).resolve().is_relative_to(local_path(prefix).resolve())
    return path == prefix or path.startswith(f"{prefix}/")

# Validates local path
def local_path(value: str) -> Path:
    parsed = urlsplit(value)
    segments = unquote(parsed.path).split("/")[1:]
    if (parsed.scheme != "file" or parsed.netloc or parsed.query or parsed.fragment or not parsed.path.startswith("/") or not segments or any(not s or s in {".", ".."} or "\0" in s for s in segments)): raise ValueError("Use an absolute local file URI")
    return Path(unquote(parsed.path))

# Common helper for resolving paths
def dataset_uri(value: str) -> str: return local_path(value).as_uri() if urlsplit(value).scheme == "file" else hdfs_uri(value)

def dataset_backend(root: str) -> "HdfsStorage | LocalStorage": return LocalStorage(local_path(root)) if root.startswith("file:") else HdfsStorage()

# Checksum digest
def tree_fingerprint(root: str, *, max_files: int = 10_000,max_bytes: int = 10 * 1024**3) -> str: return tree_measure(root, max_files=max_files, max_bytes=max_bytes)[0]


def tree_measure(root: str, *, max_files: int = 10_000,max_bytes: int = 10 * 1024**3) -> tuple[str, int, int]:
    digest, tot, files = tree_manifest_measure(root, max_files=max_files, max_bytes=max_bytes)
    return digest, tot, len(files)

def tree_manifest_measure(root: str, *, max_files: int = 10_000,max_bytes: int = 10 * 1024**3) -> tuple[str, int, list[dict]]:
    root = dataset_uri(root)
    backend = dataset_backend(root)
    base = local_path(root) if root.startswith("file:") else urlsplit(root).path.rstrip("/")
    entries = []
    total = 0
    for item in sorted(backend.paths(root)):
        if root.startswith("file:"): rel = local_path(item).relative_to(base).as_posix()
        else:
            parsed = urlsplit(item)
            root = urlsplit(root)
            if parsed.netloc != root.netloc or not parsed.path.startswith(base + "/"): raise ValueError("File outside the dataset root")
            rel = parsed.path[len(base) + 1:]
        if not rel or rel.startswith("../") or rel in {".", ".."}: raise ValueError("Dataset contains an invalid relative fpath")
        file_hash = hashlib.sha256()
        size = 0
        for x in backend.chunks(item):
            size += len(x)
            total += len(x)
            if total > max_bytes: raise ValueError("Dataset exceeds the max byte limit")
            file_hash.update(x)
        entries.append({"path": rel, "size": size, "sha256": file_hash.hexdigest()})
        if len(entries) > max_files: raise ValueError("Dataset exceeds the max file limit")
    if not entries: raise ValueError("Cannot replicate an empty dataset")
    t = [(entry["path"], entry["size"], entry["sha256"]) for entry in entries]
    return hashlib.sha256(json.dumps(t, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest(), total, entries

class ReadStorage(Protocol):
    def paths(self, uri: str) -> Iterator[str]: ...
    def chunks(self, uri: str) -> Iterator[bytes]: ...

@dataclass(frozen=True)
class HdfsStorage:
    binary: str = "hdfs"
    idle_timeout: int = 30

    def _stream(self, *args: str) -> Iterator[bytes]:
        with subprocess.Popen([self.binary, "dfs", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            try:
                with selectors.DefaultSelector() as epoll:
                    epoll.register(proc.stdout, selectors.EVENT_READ)
                    while epoll.select(timeout=self.idle_timeout):
                        chunk = os.read(proc.stdout.fileno(), CHUNK_BYTES)
                        if not chunk: break
                        yield chunk
                    else: raise TimeoutError("No response from HDFS")
                if proc.wait(timeout=self.idle_timeout) != 0: raise OSError(f"HDFS {args[0]} failed")
            finally:
                if proc.poll() is None: proc.kill() # Killed before become zombie

    def paths(self, uri: str) -> Iterator[str]:
        root = hdfs_uri(uri)
        auth = urlsplit(root).netloc
        for line in self._read_listing(root).splitlines():
            l = line.decode("ascii")
            if l.startswith("/"): l = f"hdfs://{auth}{l}"
            if not under_root(l, root) or l == root: raise ValueError("HDFS had a path outside root dir")
            yield l

    # Read from uri
    def _read_listing(self, uri: str) -> bytes: return nread_chunks(self._stream("-ls", "-R", "-C", uri), 2 * CHUNK_BYTES)

    # Return chunked iter
    def chunks(self, uri: str) -> Iterator[bytes]: return self._stream("-cat", hdfs_uri(uri))

    def put(self, source: Path, dest: str, *, timeout: int = 120) -> None: subprocess.run([self.binary, "dfs", "-put", str(source.resolve()), hdfs_uri(dest)],check=True, timeout=timeout)

    def mkdir(self, uri: str) -> None: subprocess.run([self.binary, "dfs", "-mkdir", "-p", hdfs_uri(uri)], check=True, timeout=self.idle_timeout)

    def promote(self, src: str, dest: str) -> None:
        """Copy a dataset tree into controller publication space"""
        src, dest = hdfs_uri(src), hdfs_uri(dest)
        parent = dest.rsplit("/", 1)[0]
        self.mkdir(parent)
        present = subprocess.run([self.binary, "dfs", "-test", "-e", dest],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if not present:
            temp = f"{dest}.publish-{uuid4().hex}"
            try:
                subprocess.run([self.binary, "dfs", "-cp", src, temp], check=True,timeout=self.idle_timeout)
                subprocess.run([self.binary, "dfs", "-mv", temp, dest], check=True,timeout=self.idle_timeout)
            finally:
                subprocess.run([self.binary, "dfs", "-rm", "-r", "-f", temp],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        subprocess.run([self.binary, "dfs", "-chmod", "-R", "a-w", parent], check=True,timeout=self.idle_timeout)
        pub_root = parent.split("/published/", 1)[0] + "/published"
        job_root = parent.rsplit("/", 1)[0]
        for path in (pub_root, job_root): subprocess.run([self.binary, "dfs", "-chmod", "go-w", path], check=True,timeout=self.idle_timeout)

    def exists(self, uri: str) -> bool: return subprocess.run([self.binary, "dfs", "-test", "-e", hdfs_uri(uri)],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    def replicate(self, src: str, dest: str) -> None:
        """Copy a dataset tree with same permissions """
        src, dest = hdfs_uri(src), hdfs_uri(dest)
        if urlsplit(src).netloc != urlsplit(dest).netloc: raise ValueError("HDFS replication requires the same filesystem authority")
        if self.exists(dest): raise FileExistsError("Replica destination already exists")
        self.mkdir(dest.rsplit("/", 1)[0])
        temp = f"{dest}.replica-{uuid4().hex}"
        try:
            subprocess.run([self.binary, "dfs", "-cp", src, temp],check=True, timeout=120)
            subprocess.run([self.binary, "dfs", "-mv", temp, dest],check=True, timeout=120)
            try: self.seal_tree(dest)
            except Exception:
                self.remove_tree(dest)
                raise
        finally:
            subprocess.run([self.binary, "dfs", "-rm", "-r", "-f", temp],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def remove_tree(self, uri: str) -> None:
        subprocess.run([self.binary, "dfs", "-chmod", "-R", "u+w", hdfs_uri(uri)],check=False, timeout=self.idle_timeout,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([self.binary, "dfs", "-rm", "-r", "-f", hdfs_uri(uri)],check=False, timeout=self.idle_timeout,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def seal_tree(self, uri: str) -> None:
        """Make the dataset tree READONLY"""
        subprocess.run([self.binary, "dfs", "-chmod", "-R", "a-w", hdfs_uri(uri)],check=True, timeout=120)


@dataclass(frozen=True)
class LocalStorage:
    root: Path

    def _path(self, uri: str) -> Path:
        path = local_path(uri)
        if not path.resolve().is_relative_to(self.root.resolve()): raise ValueError("Local path is outside root")
        return path

    def paths(self, uri: str) -> Iterator[str]:
        dirs = self._path(uri)
        yield from (path.as_uri() for path in sorted(dirs.rglob("*")) if path.is_file())

    def chunks(self, uri: str) -> Iterator[bytes]:
        with self._path(uri).open("rb") as src:
            while chunk := src.read(CHUNK_BYTES): yield chunk

    def mkdir(self, uri: str) -> None: self._path(uri).mkdir(parents=True, exist_ok=True)

    def put(self, src: Path, dest: str) -> None:
        path = self._path(dest)
        with src.open("rb") as stream, NamedTemporaryFile(dir=path.parent) as temp:
            shutil.copyfileobj(stream, temp)
            temp.flush()
            os.fsync(temp.fileno())
            path.hardlink_to(temp.name)

    def exists(self, uri: str) -> bool: return self._path(uri).exists()

    def replicate(self, src: str, dest: str) -> None:
        """Repliciate without symlinks"""
        src, dst = self._path(src), self._path(dest)
        if src.is_symlink() or not src.is_dir(): raise ValueError("Only dataset dirs can be replicated")
        if dst == src or dst.is_relative_to(src) or src.is_relative_to(dst): raise ValueError("Replica src and dest must be disjoint")
        if dst.exists(): raise FileExistsError("Replica dest already exists")
        if any(path.is_symlink() for path in src.rglob("*")): raise ValueError("Dataset contains a symlink")
        dst.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=".replica-", dir=dst.parent))
        try:
            temp.rmdir()
            shutil.copytree(src, temp, symlinks=False)
            for path in temp.rglob("*"):
                if path.is_file():
                    with path.open("rb") as f:
                        os.fsync(f.fileno())
            try: os.rename(temp, dst)
            except FileExistsError: raise FileExistsError("Replica dest already exists") # This kinda error would be cuaght at start so not possible state
            try: self.seal_tree(dest)
            except Exception:
                self.remove_tree(dest)
                raise
        finally:
            if temp.exists(): shutil.rmtree(temp)

    def remove_tree(self, uri: str) -> None:
        path = self._path(uri)
        if path.is_dir():
            for child in sorted(path.rglob("*"), reverse=True): child.chmod(0o700 if child.is_dir() else 0o600)
            path.chmod(0o700)
            shutil.rmtree(path)
        else: path.unlink(missing_ok=True)

    def seal_tree(self, uri: str) -> None:
        path = self._path(uri)
        for child in sorted(path.rglob("*"), reverse=True): child.chmod(0o555 if child.is_dir() else 0o444)
        path.chmod(0o555)

    def promote(self, source: str, destination: str) -> None:
        """Copy and seal worker tree under a controller tree"""
        import stat
        src, dst = self._path(source), self._path(destination)
        if not dst.exists() and any(path.is_symlink() for path in src.rglob("*")): raise ValueError("Contains a symlink")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=".publish-", dir=dst.parent))
            try:
                shutil.rmtree(temporary)
                shutil.copytree(src, temporary, symlinks=False)
                for path in sorted(temporary.rglob("*"), reverse=True):
                    path.chmod(((path.stat().st_mode) & 0o555) | 0o444 if path.is_file() else 0o555)
                temporary.chmod(0o555)
                try: os.rename(temporary, dst)
                except FileExistsError:
                    if not dst.is_dir(): raise
            finally:
                if temporary.exists(): shutil.rmtree(temporary)
        for path in sorted(dst.rglob("*"), reverse=True):
            if path.is_symlink(): raise ValueError("Artifact contains a symlink")
            path.chmod(path.stat().st_mode & 0o555)
        dst.chmod(0o555)
        dst.parent.chmod(0o555)
        for parent in (dst.parent.parent, dst.parent.parent.parent):
            if parent.is_relative_to(self.root.resolve()): parent.chmod(parent.stat().st_mode & ~0o022)

def nread_chunks(chunks: Iterator[bytes], maximum: int) -> bytes:
    data = bytearray()
    try:
        for chunk in chunks:
            if len(data) + len(chunk) > maximum: raise ValueError("Storage exceed allowed size")
            data.extend(chunk)
    finally:
        if hasattr(chunks, "close"): chunks.close()
    return bytes(data)