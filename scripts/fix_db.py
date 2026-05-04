import sqlite3
import os

db_path = 'data/constructiq.db'
if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    # Fix empty roles
    conn.execute("UPDATE users SET role='Viewer' WHERE role='' OR role IS NULL")
    
    # Try creating an admin user if it doesn't exist
    from constructiq.core.models import build_engine, make_session_factory, RoleEnum, User
    from constructiq.api.rbac_system import UserService
    
    session = make_session_factory(build_engine())()
    us = UserService(session)
    user = session.query(User).filter_by(username='admin').first()
    if not user:
        us.create('admin', 'admin@example.com', 'Admin', 'admin', RoleEnum.Admin)
        print('admin created')
    else:
        # update admin password
        from constructiq.api.rbac_system import hash_password
        user.hashed_password = hash_password('admin')
        session.commit()
        print('admin exists, password updated to admin')
    conn.commit()
    conn.close()
    session.close()
else:
    print('DB not found')
