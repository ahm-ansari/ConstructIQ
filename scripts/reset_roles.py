import sqlite3
import datetime

conn = sqlite3.connect('data/constructiq.db')
conn.execute("DELETE FROM audit_logs WHERE user_id IS NOT NULL")
conn.execute("DELETE FROM users")
conn.commit()

from constructiq.core.models import build_engine, make_session_factory, RoleEnum, User
from constructiq.api.rbac_system import UserService

session = make_session_factory(build_engine())()
us = UserService(session)
us.create('admin', 'admin@example.com', 'Admin', 'admin', RoleEnum.Admin)
print("Users cleared and Admin created")

conn.close()
session.close()
