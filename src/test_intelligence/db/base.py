"""Shared declarative base. Every model in models.py inherits from this so they all
register onto the same `Base.metadata`, which is what both Alembic (schema diffing)
and `AsyncSession` (ORM operations) need to see the full picture of the schema.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
