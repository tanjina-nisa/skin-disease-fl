"""Make a user an admin (or remove): python webapp\\make_admin.py email@example.com [--remove]"""
import os, sys, sqlite3
HERE = os.path.dirname(os.path.abspath(__file__))
db = os.environ.get("DB_PATH", os.path.join(HERE, "instance", "skincare.db"))
if len(sys.argv) < 2:
    sys.exit(__doc__)
email, val = sys.argv[1].strip().lower(), (0 if "--remove" in sys.argv else 1)
c = sqlite3.connect(db)
cols = [r[1] for r in c.execute("PRAGMA table_info(users)")]
if "is_admin" not in cols:
    c.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")
n = c.execute("UPDATE users SET is_admin=? WHERE email=?", (val, email)).rowcount
c.commit()
print(("Updated " + email) if n else "No user with that email.")
