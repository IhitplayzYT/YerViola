"""Shared database model base and control-plane errors."""

from sqlalchemy.orm import DeclarativeBase

class Base(DeclarativeBase):
    pass

class Rejected(Exception):
    def __init__(self, status: int, code: str, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.details = details or {}
