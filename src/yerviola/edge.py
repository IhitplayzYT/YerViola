""" Bounded store and forward queue for small edge events """
import json
import os
import sqlite3
import stat
import zlib
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4

from .domain import EdgeEvent
from .worker import call, verify_endpoint

BATCH_MAX = 32
SQLITE_METADATA_FRACTION = 0.05
SQLITE_METADATA_MIN_BYTES = 64 * 1024

class EdgeSpool:
    def __init__(self, state_dir: Path, max_bytes: int = 8 * 1024**2):
        if type(max_bytes) is not int or max_bytes < 4096: raise ValueError("Edge spool budget must be at least 4096 bytes")
        self.max_bytes = max_bytes
        self.path = state_dir / "spool.db"
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        state_metadata = state_dir.lstat()
        if not stat.S_ISDIR(state_metadata.st_mode) or state_metadata.st_uid != os.getuid(): raise ValueError("Edge spool state path must be a real directory owned by the service user")
        os.chmod(state_dir, 0o700)
        fd = os.open(self.path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
        try:
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_nlink != 1: raise ValueError("Edge spool database must be a regular single-link file owned by the service user")
            os.fchmod(fd, 0o600)
        finally: os.close(fd)
        with closing(self.connect()) as db, db:
            db.execute( "CREATE TABLE IF NOT EXISTS events ( arrival INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,  size INTEGER NOT NULL, body BLOB NOT NULL, encoding INTEGER NOT NULL DEFAULT 0)")
            cols = {row[1] for row in db.execute("PRAGMA table_info(events)")}
            if "encoding" not in cols: db.execute("ALTER TABLE events ADD COLUMN encoding INTEGER NOT NULL DEFAULT 0")
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            self.max_database_bytes = max(max_bytes + max(SQLITE_METADATA_MIN_BYTES, int(max_bytes * SQLITE_METADATA_FRACTION)),page_size * 2,)
            self.max_pages = max(2, self.max_database_bytes // page_size)
            page_count = db.execute("PRAGMA page_count").fetchone()[0]
            configured_pages = db.execute(f"PRAGMA max_page_count = {self.max_pages}").fetchone()[0]
            if page_count > self.max_pages or configured_pages > self.max_pages: raise ValueError("Existing edge spool exceeds disk budget. Raise budget or archive and replace the spool")

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        if hasattr(self, "max_pages"):
            try:
                configured_pages = db.execute(f"PRAGMA max_page_count = {self.max_pages}").fetchone()[0]
                if configured_pages > self.max_pages: raise ValueError("Existing edge spool exceeds disk budget. Raise budget or archive and replace the spool")
            except BaseException:
                db.close()
                raise
        return db

    def enqueue(self, payload: dict, event_id: UUID | None = None) -> UUID:
        event = EdgeEvent(event_id=event_id or uuid4(), payload=payload)
        bytes = json.dumps(event.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        raw = bytes.encode("utf-8")
        if len(raw) > 4096: raise ValueError("Edge event exceeds 4 KiB in spool encoding")
        compressed = zlib.compress(raw)
        encoding, stored = (1, compressed) if len(compressed) < len(raw) else (0, raw)
        size = len(stored)
        try:
            with closing(self.connect()) as db, db: # 1 for python context closing other for sqlite ctx closing
                db.execute("BEGIN IMMEDIATE")
                previous = db.execute("SELECT body, encoding FROM events WHERE id = ?", (str(event.event_id),)).fetchone()
                if previous is not None:
                    if self._decode_event(*previous) != event.model_dump(mode="json"): raise ValueError("Event ID already exists with diff payload")
                else:
                    used = db.execute("SELECT COALESCE(SUM(size), 0) FROM events").fetchone()[0]
                    if size + used > self.max_bytes: raise ValueError("Edge spool is full")
                    db.execute("INSERT INTO events (id, size, body, encoding) VALUES (?, ?, ?, ?)",(str(event.event_id), size, stored, encoding))
        except sqlite3.OperationalError as exc:
            if "full" in str(exc).lower(): raise ValueError("Edge spool is full") from exc
            raise
        return event.event_id

    def deliver(self, endpoint: str, device_id: str, token: str) -> int:
        verify_endpoint(endpoint)
        with closing(self.connect()) as db,db:
            records = list(db.execute("SELECT body, id, encoding FROM events ORDER BY arrival LIMIT ?", (BATCH_MAX,)))
            pending = [self._decode_event(body, enc) for body, _, enc in records]
        if not pending: return 0
        resp = call(endpoint, f"/nodes/{device_id}/ingest", token, {"events": pending})
        expected = {event["event_id"] for event in pending}
        ack = resp.get("acknowledged") if isinstance(resp, dict) else None
        if not isinstance(ack, list) or not all(isinstance(item, str) for item in ack): raise ValueError("Controller returned invalid acknowledgement")
        if set(ack) != expected: raise ValueError("Controller did not acknowledge pending events")
        with closing(self.connect()) as db, db: db.executemany("DELETE FROM events WHERE body = ? AND id = ?",[(body, event_id) for body, event_id, _ in records])
        return len(pending)

    @staticmethod
    def _decode_event(body: str | bytes, encoding: int) -> dict:
        raw = body.encode("utf-8") if isinstance(body, str) else body
        if encoding == 1:
            decoder = zlib.decompressobj()
            try: raw = decoder.decompress(raw, 4097)
            except zlib.error as exc: raise ValueError("Compressed edge event is corrupt") from exc
            if len(raw) > 4096 or decoder.unconsumed_tail or decoder.unused_data or not decoder.eof: raise ValueError("Compressed edge event is invalid or exceeds 4 KiB")
        elif encoding != 0: raise ValueError("Edge spool contains unknown encoding")
        if len(raw) > 4096: raise ValueError("Edge spool event exceeds 4 KiB")
        return EdgeEvent.model_validate(json.loads(raw)).model_dump(mode="json")