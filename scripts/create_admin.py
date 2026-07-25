

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from backend.db.database import _factory, get_user_by_username, create_user
from backend.core.auth   import hash_password

def main():
    print("=" * 50)
    print("  NeuroSim Lab — Create Admin User")
    print("=" * 50)
    username  = input("Username: ").strip()
    email     = input("Email: ").strip()
    full_name = input("Full name: ").strip()
    password  = input("Password (min 6 chars): ").strip()

    if len(password) < 6:
        print("❌ Password too short.")
        sys.exit(1)

    db = _factory()
    try:
        if get_user_by_username(db, username):
            print(f"❌ Username '{username}' already exists.")
            sys.exit(1)
        user = create_user(db, username, email, hash_password(password), full_name, role="admin")
        print(f"\n✅ Admin user '{user.username}' created successfully (ID={user.id})")
    finally:
        db.close()

if __name__ == "__main__":
    main()
