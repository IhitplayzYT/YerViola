""" HDFS and local fs abstractions """
import os
import re
import hashlib
import json
import selectors
import shutil
import stat
import subprocess
from tempfile import NamedTemporaryFile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote, urlsplit
from uuid import uuid4
import tempfile
from .supervisor import workload_environment

PATH_SEGMENT = re.compile(r"[A-Za-z0-9_.-]+")
CHUNK_BYTES = 1024 * 1024
MAX_LOCAL_DIRECTORIES = 100_000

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

def _raise_walk_error(error: OSError) -> None: raise error

# Recursive fpath coroutine
def _local_tree_paths(root: Path, *, allow_symlinks: bool = False) -> Iterator[Path]:
    if root.is_symlink() or not root.is_dir(): raise ValueError("Local storage tree must be a dir")
    for curr, dirs, fnames in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        curr = Path(curr)
        for name in tuple(dirs):
            path = curr / name
            if path.is_symlink():
                if not allow_symlinks: raise ValueError("Local storage paths cannot contain symlinks")
                dirs.remove(name)
            elif not path.is_dir(): raise ValueError("Local storage tree contains a non-directory entry")
            yield path
        for name in fnames:
            path = curr / name
            if path.is_symlink():
                if not allow_symlinks: raise ValueError("Local storage paths cannot contain symlinks")
            elif not path.is_file(): raise ValueError("Local storage tree contains a non-file")
            yield path

# Checksum digest
def tree_fingerprint(root: str, *, max_files: int = 10_000,max_bytes: int = 10 * 1024**3) -> str: return tree_measure(root, max_files=max_files, max_bytes=max_bytes)[0]


def tree_measure(root: str, *, max_files: int = 10_000,max_bytes: int = 10 * 1024**3) -> tuple[str, int, int]:
    digest, tot, files = tree_manifest_measure(root, max_files=max_files, max_bytes=max_bytes)
    return digest, tot, len(files)

def tree_manifest_measure(root: str, *, max_files: int = 10_000,max_bytes: int = 10 * 1024**3) -> tuple[str, int, list[dict]]:
    if type(max_files) is not int or max_files < 1 or type(max_bytes) is not int or max_bytes < 0: raise ValueError("Dataset limits must be non-negative integers with at least one file")
    root = dataset_uri(root)
    backend = dataset_backend(root)
    base = local_path(root) if root.startswith("file:") else urlsplit(root).path.rstrip("/")
    entries = []
    total = 0
    paths = []
    for item in backend.paths(root):
        paths.append(item)
        if len(paths) > max_files: raise ValueError("Dataset exceeds the max file limit")
    for item in sorted(paths):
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
        with subprocess.Popen([self.binary, "dfs", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=workload_environment()) as proc:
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
            fields = line.split(maxsplit=7)
            if len(fields) < 8: continue
            if fields[0].startswith(b"d"): continue
            if fields[0].startswith(b"l"): raise ValueError("HDFS dataset contains a symlink")
            if not fields[0].startswith(b"-"): raise ValueError("HDFS listing contains an unknown file type")
            l = fields[-1].decode("ascii")
            if l.startswith("/"): l = f"hdfs://{auth}{l}"
            if not under_root(l, root) or l == root: raise ValueError("HDFS had a path outside root dir")
            yield l

    # Read from uri
    def _read_listing(self, uri: str) -> bytes: return nread_chunks(self._stream("-ls", "-R", uri), 2 * CHUNK_BYTES)

    # Return chunked iter
    def chunks(self, uri: str) -> Iterator[bytes]: return self._stream("-cat", hdfs_uri(uri))

    def put(self, source: Path, dest: str, *, timeout: int = 120) -> None: subprocess.run([self.binary, "dfs", "-put", str(source.resolve()), hdfs_uri(dest)],check=True, timeout=timeout, env=workload_environment())

    def mkdir(self, uri: str) -> None: subprocess.run([self.binary, "dfs", "-mkdir", "-p", hdfs_uri(uri)], check=True, timeout=self.idle_timeout, env=workload_environment())

    def promote(self, src: str, dest: str) -> None:
        """Copy a dataset tree into controller publication space"""
        src, dest = hdfs_uri(src), hdfs_uri(dest)
        parent = dest.rsplit("/", 1)[0]
        self.mkdir(parent)
        present = subprocess.run([self.binary, "dfs", "-test", "-e", dest],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=workload_environment()).returncode == 0
        if not present:
            temp = f"{dest}.publish-{uuid4().hex}"
            try:
                subprocess.run([self.binary, "dfs", "-cp", src, temp], check=True,timeout=self.idle_timeout, env=workload_environment())
                subprocess.run([self.binary, "dfs", "-mv", temp, dest], check=True,timeout=self.idle_timeout, env=workload_environment())
            finally:
                subprocess.run([self.binary, "dfs", "-rm", "-r", "-f", temp],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=workload_environment())

        subprocess.run([self.binary, "dfs", "-chmod", "-R", "a-w", parent], check=True,timeout=self.idle_timeout, env=workload_environment())
        pub_root = parent.split("/published/", 1)[0] + "/published"
        job_root = parent.rsplit("/", 1)[0]
        for path in (pub_root, job_root): subprocess.run([self.binary, "dfs", "-chmod", "go-w", path], check=True,timeout=self.idle_timeout, env=workload_environment())

    def exists(self, uri: str) -> bool: return subprocess.run([self.binary, "dfs", "-test", "-e", hdfs_uri(uri)],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=workload_environment()).returncode == 0

    def replicate(self, src: str, dest: str) -> None:
        """Copy a dataset tree with same permissions """
        src, dest = hdfs_uri(src), hdfs_uri(dest)
        if urlsplit(src).netloc != urlsplit(dest).netloc: raise ValueError("HDFS replication requires the same filesystem authority")
        if self.exists(dest): raise FileExistsError("Replica destination already exists")
        self.mkdir(dest.rsplit("/", 1)[0])
        temp = f"{dest}.replica-{uuid4().hex}"
        try:
            subprocess.run([self.binary, "dfs", "-cp", src, temp],check=True, timeout=120, env=workload_environment())
            subprocess.run([self.binary, "dfs", "-mv", temp, dest],check=True, timeout=120, env=workload_environment())
            try: self.seal_tree(dest)
            except Exception:
                self.remove_tree(dest)
                raise
        finally:
            subprocess.run([self.binary, "dfs", "-rm", "-r", "-f", temp],timeout=self.idle_timeout, check=False,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=workload_environment())

    def remove_tree(self, uri: str) -> None:
        subprocess.run([self.binary, "dfs", "-chmod", "-R", "u+w", hdfs_uri(uri)],check=False, timeout=self.idle_timeout,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=workload_environment())
        subprocess.run([self.binary, "dfs", "-rm", "-r", "-f", hdfs_uri(uri)],check=False, timeout=self.idle_timeout,stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=workload_environment())

    def seal_tree(self, uri: str) -> None:
        """Make the dataset tree READONLY"""
        subprocess.run([self.binary, "dfs", "-chmod", "-R", "a-w", hdfs_uri(uri)],check=True, timeout=120, env=workload_environment())


@dataclass(frozen=True)
class LocalStorage:
    root: Path

    def _path(self, uri: str) -> Path:
        root = Path(os.path.abspath(self.root))
        path = Path(os.path.abspath(local_path(uri)))
        if not path.is_relative_to(root) or root.is_symlink(): raise ValueError("Local path is outside root")
        curr = root
        for part in path.relative_to(root).parts:
            curr /= part
            if curr.is_symlink(): raise ValueError("Local storage paths cannot contain symlinks")
        if not path.resolve().is_relative_to(root.resolve()): raise ValueError("Local path is outside root")
        return path

    def paths(self, uri: str) -> Iterator[str]:
        dirs = self._path(uri)
        cnt = 0
        for path in _local_tree_paths(dirs):
            if path.is_dir():
                cnt += 1
                if cnt > MAX_LOCAL_DIRECTORIES: raise ValueError("Dataset exceeds the dir limit")
            elif path.is_file(): yield path.as_uri()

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
        for _ in _local_tree_paths(src): pass
        dst.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=".replica-", dir=dst.parent))
        try:
            temp.rmdir()
            shutil.copytree(src, temp, symlinks=False)
            for path in _local_tree_paths(temp):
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
        if path.is_symlink(): path.unlink()
        elif path.is_dir():
            for child in sorted(_local_tree_paths(path, allow_symlinks=True), key=lambda item: len(item.parts), reverse=True):
                mode = child.lstat().st_mode
                if stat.S_ISDIR(mode): child.chmod(0o700)
                elif stat.S_ISREG(mode): child.chmod(0o600)
            path.chmod(0o700)
            shutil.rmtree(path)
        else: path.unlink(missing_ok=True)

    def seal_tree(self, uri: str) -> None:
        path = self._path(uri)
        for child in sorted(_local_tree_paths(path), key=lambda item: len(item.parts), reverse=True): child.chmod(0o555 if child.is_dir() else 0o444)
        path.chmod(0o555)

    def promote(self, source: str, destination: str) -> None:
        """Copy and seal worker tree under a controller tree"""
        src, dst = self._path(source), self._path(destination)
        if src.is_symlink() or not src.is_dir(): raise ValueError("Publication source must be a real directory")
        for _ in _local_tree_paths(src): pass
        if dst.is_symlink(): raise ValueError("Publication destination cannot be a symlink")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=".publish-", dir=dst.parent))
            try:
                shutil.rmtree(temporary)
                shutil.copytree(src, temporary, symlinks=False)
                for path in sorted(_local_tree_paths(temporary), key=lambda item: len(item.parts), reverse=True):
                    path.chmod(((path.stat().st_mode) & 0o555) | 0o444 if path.is_file() else 0o555)
                temporary.chmod(0o555)
                try: os.rename(temporary, dst)
                except FileExistsError:
                    if not dst.is_dir(): raise
            finally:
                if temporary.exists(): shutil.rmtree(temporary)
        for path in sorted(_local_tree_paths(dst), key=lambda item: len(item.parts), reverse=True):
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