""" Database snapshots for SQLite and Postgres"""
import ctypes
import hashlib
import os
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

from sqlalchemy.engine import URL, make_url

def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024): value.update(chunk)
    return value.hexdigest()

def _rename_noreplace(source: Path, destination: Path) -> None:
    """ Rename the file but if another alreayd exists donot overwrite"""
    libc = ctypes.CDLL(None, use_errno=True)
    try: renameat2 = libc.renameat2
    except AttributeError as exc: raise OSError("Linux renameat2 is required for no-overwrite backup publication") from exc
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))

def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try: os.fsync(descriptor)
    finally: os.close(descriptor)

def _private_temporary(output: Path) -> Path:
    """ Make a temp file with only curr user rw perms"""
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(fd)
    os.chmod(name, 0o600)
    return Path(name)

def _sqlite_path(url: URL) -> Path:
    if url.drivername != "sqlite" or url.database in {None, "", ":memory:"} or url.query: raise ValueError("SQLite backup requires a file sqlite:/// URL without query options")
    path = Path(url.database)
    if not path.is_absolute(): path = Path.cwd() / path
    if path.is_symlink() or not path.is_file(): raise ValueError("SQLite path must be a regular file")
    return path.resolve(strict=True)

def _validate_destination(output: Path, source: Path | None = None) -> Path:
    output = Path(os.path.abspath(output))
    if output.exists() or output.is_symlink(): raise ValueError("Backup destination already exists")
    if source is not None and output.resolve(strict=False) == source.resolve(strict=True): raise ValueError("Backup dest must differ from source DB")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output

def _check_sqlite(path: Path) -> None:
    if path.is_symlink() or not path.is_file(): raise ValueError("SQLite snapshot must be a regular file")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        try: result = conn.execute("PRAGMA integrity_check").fetchone()
        except sqlite3.DatabaseError as exc: raise ValueError("SQLite snapshot failed PRAGMA integrity_check") from exc
        if result != ("ok",): raise ValueError("SQLite snapshot failed PRAGMA integrity_check")
    finally: conn.close()

def _pgpass_escape(value: str) -> str:
    if "\n" in value or "\r" in value: raise ValueError("PostgreSQL connection fields can't contain \\n / \\r\\n chars")
    return value.replace("\\", "\\\\").replace(":", "\\:")

def _pgpass_line(url: URL) -> str:
    vals = (url.host or "*", str(url.port) if url.port else "*", url.database or "*",url.username or "*", url.password or "")
    return ":".join(_pgpass_escape(v) for v in vals)

def _child_environment(passfile: Path | None = None) -> dict[str, str]:
    allowed = ("PATH", "HOME", "LANG", "LC_ALL", "PGPASSFILE", "PGSERVICEFILE", "PGSSLROOTCERT","PGSSLCERT", "PGSSLKEY", "PGSSLCRL", "PGSSLCRLDIR")
    env = {name: os.environ[name] for name in allowed if name in os.environ}
    env.setdefault("PATH", "/usr/bin:/bin")
    env["LC_ALL"] = "C"
    if passfile is not None: env["PGPASSFILE"] = str(passfile)
    return env 

def _run_local(command: list[str]) -> None:
    completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,stderr=subprocess.PIPE, env=_child_environment(), check=False)
    if completed.returncode:
        detail = completed.stderr.decode("utf-8", "replace")[-2000:].strip()
        raise ValueError(f"PostgreSQL archive verification failed ({Path(command[0]).name}): {detail}")

def _verify_postgres(path: Path, pg_restore_bin: str | Path | None = None) -> None:
    bin = str(pg_restore_bin) if pg_restore_bin else shutil.which("pg_restore")
    if not bin: raise ValueError("pg_restore is required to verify PostgreSQL snapshots")
    _run_local([bin, "--file=/dev/null", "--no-owner", "--no-privileges", str(path)])

def _backup_sqlite(url: URL, output: Path) -> dict:
    src = _sqlite_path(url)
    output = _validate_destination(output, src)
    temp = _private_temporary(output)
    try:
        src_conn = sqlite3.connect(f"{src.as_uri()}?mode=ro", uri=True)
        try:
            dst_conn = sqlite3.connect(temp)
            try:
                src_conn.backup(dst_conn)
                dst_conn.commit()
            finally: dst_conn.close()
        finally: src_conn.close()
        _check_sqlite(temp)
        os.chmod(temp, 0o600)
        with temp.open("rb") as stream: os.fsync(stream.fileno())
        _rename_noreplace(temp, output)
        _sync_directory(output.parent)
        return {"format": "sqlite", "bytes": output.stat().st_size, "sha256": _digest(output)}
    finally: temp.unlink(missing_ok=True)

def _backup_postgres(url: URL, output: Path, *, pg_dump_bin: str | Path | None,pg_restore_bin: str | Path | None) -> dict:
    if url.drivername.split("+", 1)[0] != "postgresql": raise ValueError("Database backup supports sqlite/postgresql URI")
    if {name.lower() for name in url.query} & {"password", "sslpassword"}: raise ValueError("Keep postgress passwords in URL userinfo or protected passfile, not URL query options")
    bin = str(pg_dump_bin) if pg_dump_bin else shutil.which("pg_dump")
    if not bin: raise ValueError("pg_dump is required for postgres snapshots")
    output = _validate_destination(output)
    temp = _private_temporary(output)
    passfile = None
    try:
        if url.password is not None:
            fd, name = tempfile.mkstemp(prefix=".yerviola-pgpass.", dir=output.parent)
            passfile = Path(name)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(_pgpass_line(url) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            except BaseException:
                try: os.close(fd)
                except OSError: pass
                raise
        url= URL.create("postgresql", username=url.username, host=url.host, port=url.port,database=url.database, query=url.query).render_as_string(hide_password=False)
        env = _child_environment(passfile)
        completed = subprocess.run([bin, "--format=custom", "--no-privileges", f"--file={temp}",f"--dbname={url}"],stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,env=env, check=False)
        if completed.returncode:
            detail = completed.stderr.decode("utf-8", "replace")[-2000:].strip()
            raise ValueError(f"pg_dump failed ({Path(bin).name}): {detail}")
        if temp.stat().st_size == 0: raise ValueError("pg_dump produced empty snapshot")
        _verify_postgres(temp, pg_restore_bin)
        os.chmod(temp, 0o600)
        with temp.open("rb") as stream: os.fsync(stream.fileno())
        _rename_noreplace(temp, output)
        _sync_directory(output.parent)
        return {"format": "postgresql-custom", "bytes": output.stat().st_size, "sha256": _digest(output)}
    finally:
        temp.unlink(missing_ok=True)
        if passfile is not None: passfile.unlink(missing_ok=True)

def backup_database(database_url: str, output: Path, *, pg_dump_bin: str | Path | None = None, pg_restore_bin: str | Path | None = None) -> dict:
    """Write a sqllite or postgress snapshot without overwriting an existing file"""
    url = make_url(database_url)
    if url.drivername == "sqlite": return _backup_sqlite(url, Path(output))
    if url.drivername.split("+", 1)[0] == "postgresql": return _backup_postgres(url, Path(output), pg_dump_bin=pg_dump_bin,pg_restore_bin=pg_restore_bin)
    raise ValueError("Database backup supports sqlite and postgresql URLs")

def restore_sqlite_backup(snapshot: Path, dest: Path) -> dict:
    """ Restore a sqlite snapshot into a new owner database file """
    snapshot = Path(snapshot)
    verify_database_backup(snapshot, "sqlite")
    src = _sqlite_path(URL.create("sqlite", database=str(snapshot.resolve(strict=True))))
    dest = _validate_destination(Path(dest), src)
    temp = _private_temporary(dest)
    try:
        src_conn = sqlite3.connect(f"{src.as_uri()}?mode=ro", uri=True)
        try:
            dest_conn = sqlite3.connect(temp)
            try:
                src_conn.backup(dest_conn)
                dest_conn.commit()
            finally: dest_conn.close()
        finally: src_conn.close()
        _check_sqlite(temp)
        os.chmod(temp, 0o600)
        with temp.open("rb") as stream: os.fsync(stream.fileno())
        _rename_noreplace(temp, dest)
        _sync_directory(dest.parent)
        return {"format": "sqlite", "bytes": dest.stat().st_size, "sha256": _digest(dest), "restored": True}
    finally: temp.unlink(missing_ok=True)

def verify_database_backup(path: Path, format: str, *,pg_restore_bin: str | Path | None = None) -> dict:
    path = Path(path)
    if path.is_symlink() or not path.is_file(): raise ValueError("Database snapshot must be regular file")
    if format == "sqlite": _check_sqlite(path)
    elif format == "postgresql-custom": _verify_postgres(path, pg_restore_bin)
    else: raise ValueError("Snapshot format must be sqlite or postgresql-custom")
    return {"format": format, "bytes": path.stat().st_size, "sha256": _digest(path), "verified": True}