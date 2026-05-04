"""
migrations/env.py
━━━━━━━━━━━━━━━━
Alembic migration environment for ConstructIQ.

Supports both offline (SQL generation) and online (live DB) migration modes.
Auto-detects the database URL from settings or environment variables.
"""

from __future__ import annotations

import sys
from pathlib import Path
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

# ── Ensure the project root is on sys.path ────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Import models so Alembic can detect schema changes ───────────────────────
from constructiq.core.models import Base
from constructiq.core.settings import get_settings

# ── Alembic Config object ─────────────────────────────────────────────────────
config = context.config

# ── Set the SQLAlchemy URL from our settings ──────────────────────────────────
settings = get_settings()
config.set_main_option("sqlalchemy.url", settings.database_url)

# ── Set up Python logging if an alembic.ini logging section exists ───────────
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """
    Run migrations in 'offline' mode.
    Generates SQL scripts without requiring a live DB connection.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url                     = url,
        target_metadata         = target_metadata,
        literal_binds           = True,
        dialect_opts            = {"paramstyle": "named"},
        compare_type            = True,
        compare_server_default  = True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    Run migrations in 'online' mode against a live database connection.
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix       = "sqlalchemy.",
        poolclass    = pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection              = connection,
            target_metadata         = target_metadata,
            compare_type            = True,
            compare_server_default  = True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
