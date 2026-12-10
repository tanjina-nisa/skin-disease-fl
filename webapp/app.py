"""
SkinCare AI - website for the thesis project
(Attention-based Federated Multi-modal Learning for Skin Disease Classification)

Run:   python webapp/app.py        (from the project folder)  ->  http://127.0.0.1:5000
"""
import io
import os
import re
import json
import time
import uuid
import sqlite3
import secrets
import logging
import threading
from datetime import datetime

from flask import (Flask, g, render_template, request, redirect, url_for, session,
                   abort, send_file, flash, jsonify)
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image, ImageOps

import i18n
import model_service as ms

HERE = os.path.dirname(os.path.abspath(__file__))
INSTANCE = os.path.join(HERE, "instance")
UPLOADS = os.path.join(HERE, "uploads")
DB_PATH = os.environ.get("DB_PATH", os.path.join(INSTANCE, "skincare.db"))
os.makedirs(INSTANCE, exist_ok=True)
os.makedirs(UPLOADS, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

MAX_IMG_BYTES = 8 * 1024 * 1024
MAX_SYMPTOM_CHARS = 500
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _secret():
    key = os.environ.get("SECRET_KEY")
    if key:
        return key
    p = os.path.join(INSTANCE, "secret.key")
    if not os.path.exists(p):
        with open(p, "w") as f:
            f.write(secrets.token_hex(32))
    with open(p) as f:
        return f.read().strip()


app = Flask(__name__)
app.config.update(
    SECRET_KEY=_secret(),
    MAX_CONTENT_LENGTH=MAX_IMG_BYTES + 512 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 7,
)

# ── model (loaded once at start-up) ──────────────────────────────────────────
PREDICTOR, LOAD_ERROR = ms.load_predictor()
PRED_LOCK = threading.Lock()

# ── database ─────────────────────────────────────────────────────────────────
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  pw_hash TEXT NOT NULL,
  created_at TEXT NOT NULL,
  is_admin INTEGER NOT NULL DEFAULT 0,
  is_active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS scans(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  image_file TEXT NOT NULL,
  symptoms TEXT NOT NULL,
  pred_class TEXT NOT NULL,
  confidence REAL NOT NULL,
  probs TEXT NOT NULL,
  model_name TEXT NOT NULL,
  is_demo INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scans_user ON scans(user_id, id DESC);
"""


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys=ON")
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d is not None:
        d.close()


with sqlite3.connect(DB_PATH) as _c:
    _c.executescript(SCHEMA)
    _cols = [r[1] for r in _c.execute("PRAGMA table_info(users)")]   # upgrade an older database
    if "is_admin" not in _cols:
        _c.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")
    if "is_active" not in _cols:
        _c.execute("ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
    _admins = [e.strip().lower() for e in os.environ.get("ADMIN_EMAILS", "").split(",") if e.strip()]
    for _e in _admins:
        _c.execute("UPDATE users SET is_admin=1 WHERE email=?", (_e,))

# ── helpers ──────────────────────────────────────────────────────────────────
def lang():
    return "bn" if session.get("lang") == "bn" else "en"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def current_user():
    uid = session.get("uid")
    if not uid:
        return None
    if "user" not in g:
        g.user = db().execute("SELECT id,name,email,is_admin,is_active FROM users WHERE id=?", (uid,)).fetchone()
        if g.user is None or not g.user["is_active"]:
            g.user = None
            session.clear()
    return g.user


def login_required(fn):
    from functools import wraps

    @wraps(fn)
    def w(*a, **k):
        if not current_user():
            return redirect(url_for("login", next=request.path))
        return fn(*a, **k)
    return w


def admin_required(fn):
    from functools import wraps

    @wraps(fn)
    def w(*a, **k):
        u = current_user()
        if not u:
            return redirect(url_for("login", next=request.path))
        if not u["is_admin"]:
            abort(404)          # hide that the admin area exists
        return fn(*a, **k)
    return w


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


def check_csrf():
    tok = request.form.get("csrf", "")
    if not tok or not secrets.compare_digest(tok, session.get("csrf", "")):
        return False
    return True


# login throttle (in memory, per email+ip)
_fails = {}


def _throttled(key):
    t = [x for x in _fails.get(key, []) if time.time() - x < 600]
    _fails[key] = t
    return len(t) >= 5


@app.context_processor
def inject():
    L = lang()
    return dict(
        t=lambda k: i18n.tr(L, k), L=L, user=current_user(), csrf=csrf_token,
        cname=lambda c: i18n.cname(L, c), demo=PREDICTOR.demo,
        model_name=PREDICTOR.name, malignant=ms.MALIGNANT,
    )


@app.after_request
def headers(r):
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["Referrer-Policy"] = "same-origin"
    r.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; script-src 'self'; form-action 'self'; frame-ancestors 'none'")
    if request.endpoint in ("scan_image",) or request.path.startswith(("/result", "/history", "/scan", "/admin")):
        r.headers["Cache-Control"] = "no-store"
    return r


# ── pages ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return redirect(url_for("scan") if current_user() else url_for("login"))


@app.route("/lang/<code>")
def set_lang(code):
    session["lang"] = "bn" if code == "bn" else "en"
    nxt = request.args.get("next", "/")
    if not nxt.startswith("/") or nxt.startswith("//"):
        nxt = "/"
    return redirect(nxt)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user():
        return redirect(url_for("scan"))
    err = None
    form = {}
    if request.method == "POST":
        form = {"name": request.form.get("name", "").strip()[:80], "email": request.form.get("email", "").strip().lower()[:120]}
        pw = request.form.get("password", "")
        if not check_csrf():
            err = "e_csrf"
        elif not form["name"] or not form["email"] or not pw:
            err = "e_fields"
        elif not EMAIL_RE.match(form["email"]):
            err = "e_email"
        elif len(pw) < 6:
            err = "e_pw"
        else:
            try:
                first = db().execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0   # first account = admin
                cur = db().execute("INSERT INTO users(name,email,pw_hash,created_at,is_admin) VALUES(?,?,?,?,?)",
                                   (form["name"], form["email"], generate_password_hash(pw), now(), 1 if first else 0))
                db().commit()
                session.clear()
                session["uid"] = cur.lastrowid
                session.permanent = True
                return redirect(url_for("scan"))
            except sqlite3.IntegrityError:
                err = "e_exists"
    return render_template("signup.html", err=err, form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user():
        return redirect(url_for("scan"))
    err = None
    form = {}
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()[:120]
        pw = request.form.get("password", "")
        form = {"email": email}
        key = f"{email}|{request.remote_addr}"
        if not check_csrf():
            err = "e_csrf"
        elif _throttled(key):
            err = "e_wait"
        elif not email or not pw:
            err = "e_fields"
        else:
            u = db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
            if u and check_password_hash(u["pw_hash"], pw) and not u["is_active"]:
                err = "e_blocked"
            elif u and check_password_hash(u["pw_hash"], pw):
                _fails.pop(key, None)
                lg = session.get("lang")
                session.clear()
                if lg:
                    session["lang"] = lg
                session["uid"] = u["id"]
                session.permanent = True
                nxt = request.args.get("next", "")
                if nxt.startswith("/") and not nxt.startswith("//"):
                    return redirect(nxt)
                return redirect(url_for("scan"))
            else:
                _fails.setdefault(key, []).append(time.time())
                err = "e_login"
    return render_template("login.html", err=err, form=form)


@app.route("/logout", methods=["POST"])
def logout():
    if check_csrf():
        lg = session.get("lang")
        session.clear()
        if lg:
            session["lang"] = lg
    return redirect(url_for("login"))


def _read_image(file):
    """Validate + normalise the upload. Returns PIL image or an i18n error key."""
    raw = file.read(MAX_IMG_BYTES + 1)
    if len(raw) > MAX_IMG_BYTES:
        return "e_big"
    try:
        Image.open(io.BytesIO(raw)).verify()
        img = Image.open(io.BytesIO(raw))
        if img.format not in ("JPEG", "PNG"):
            return "e_badimg"
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        return "e_badimg"
    img.thumbnail((2048, 2048))
    return img


@app.route("/scan", methods=["GET", "POST"])
@login_required
def scan():
    err = None
    sym = ""
    if request.method == "POST":
        sym = request.form.get("symptoms", "").strip()
        f = request.files.get("image")
        if not check_csrf():
            err = "e_csrf"
        elif not f or not f.filename:
            err = "e_noimg"
        elif not sym:
            err = "e_nosym"
        elif len(sym) > MAX_SYMPTOM_CHARS:
            err = "e_long"
        else:
            img = _read_image(f)
            if isinstance(img, str):
                err = img
            else:
                try:
                    with PRED_LOCK:
                        probs = PREDICTOR.predict(img, sym)
                except Exception:
                    logging.exception("prediction failed")
                    err = "e_fail"
                else:
                    uid = current_user()["id"]
                    d = os.path.join(UPLOADS, str(uid))
                    os.makedirs(d, exist_ok=True)
                    fname = f"{uuid.uuid4().hex}.jpg"
                    img.save(os.path.join(d, fname), "JPEG", quality=90)
                    top = max(range(len(probs)), key=lambda i: probs[i])
                    cur = db().execute(
                        "INSERT INTO scans(user_id,image_file,symptoms,pred_class,confidence,probs,model_name,is_demo,created_at)"
                        " VALUES(?,?,?,?,?,?,?,?,?)",
                        (uid, fname, sym, ms.CLASSES[top], float(probs[top]),
                         json.dumps([float(p) for p in probs]), PREDICTOR.name,
                         1 if PREDICTOR.demo else 0, now()))
                    db().commit()
                    return redirect(url_for("result", sid=cur.lastrowid))
    return render_template("scan.html", err=err, sym=sym)


def _own_scan(sid):
    row = db().execute("SELECT * FROM scans WHERE id=? AND user_id=?", (sid, current_user()["id"])).fetchone()
    if not row:
        abort(404)
    return row


@app.route("/result/<int:sid>")
@login_required
def result(sid):
    s = _own_scan(sid)
    probs = json.loads(s["probs"])
    rows = sorted(zip(ms.CLASSES, probs), key=lambda x: -x[1])
    return render_template("result.html", s=s, rows=rows, low=s["confidence"] < ms.LOW_CONF,
                           advice=i18n.advice(lang(), s["pred_class"]))


@app.route("/image/<int:sid>")
@login_required
def scan_image(sid):
    s = _own_scan(sid)
    p = os.path.join(UPLOADS, str(s["user_id"]), os.path.basename(s["image_file"]))
    if not os.path.isfile(p):
        abort(404)
    return send_file(p, mimetype="image/jpeg")


@app.route("/history")
@login_required
def history():
    q = request.args.get("q", "").strip()[:100]
    rows = db().execute("SELECT * FROM scans WHERE user_id=? ORDER BY id DESC", (current_user()["id"],)).fetchall()
    total = len(rows)
    if q:
        ql = q.lower()

        def hit(r):
            c = r["pred_class"]
            hay = " ".join([c, i18n.CLASS_NAMES[c][0], i18n.CLASS_NAMES[c][1], r["symptoms"], r["created_at"]]).lower()
            return ql in hay
        rows = [r for r in rows if hit(r)]
    return render_template("history.html", rows=rows, q=q, total=total)


@app.route("/scan/<int:sid>/delete", methods=["POST"])
@login_required
def delete_scan(sid):
    if not check_csrf():
        abort(400)
    s = _own_scan(sid)
    try:
        os.remove(os.path.join(UPLOADS, str(s["user_id"]), os.path.basename(s["image_file"])))
    except OSError:
        pass
    db().execute("DELETE FROM scans WHERE id=?", (sid,))
    db().commit()
    flash(i18n.tr(lang(), "deleted"))
    return redirect(url_for("history"))


# ── admin panel ──────────────────────────────────────────────────────────────
def _admin_count():
    return db().execute("SELECT COUNT(*) FROM users WHERE is_admin=1 AND is_active=1").fetchone()[0]


def _remove_scan_files(uid):
    import shutil
    shutil.rmtree(os.path.join(UPLOADS, str(uid)), ignore_errors=True)


@app.route("/admin")
@admin_required
def admin():
    d = db()
    one = lambda q, *a: d.execute(q, a).fetchone()[0]
    today = datetime.now().strftime("%Y-%m-%d")
    stats = dict(
        users=one("SELECT COUNT(*) FROM users"),
        scans=one("SELECT COUNT(*) FROM scans"),
        today=one("SELECT COUNT(*) FROM scans WHERE created_at LIKE ?", today + "%"),
        low=one("SELECT COUNT(*) FROM scans WHERE confidence < ?", ms.LOW_CONF),
        demo=one("SELECT COUNT(*) FROM scans WHERE is_demo=1"),
        avg=d.execute("SELECT AVG(confidence) FROM scans").fetchone()[0] or 0,
    )
    per = {r["pred_class"]: r["n"] for r in d.execute("SELECT pred_class, COUNT(*) n FROM scans GROUP BY pred_class")}
    dist = [(c, per.get(c, 0)) for c in ms.CLASSES]
    top = max([n for _, n in dist] + [1])
    recent = d.execute("SELECT s.*, u.name AS uname FROM scans s JOIN users u ON u.id=s.user_id ORDER BY s.id DESC LIMIT 8").fetchall()
    return render_template("admin.html", stats=stats, dist=dist, top=top, recent=recent, load_error=LOAD_ERROR)


@app.route("/admin/users")
@admin_required
def admin_users():
    q = request.args.get("q", "").strip()[:100]
    rows = db().execute(
        "SELECT u.*, (SELECT COUNT(*) FROM scans s WHERE s.user_id=u.id) AS n_scans,"
        " (SELECT MAX(created_at) FROM scans s WHERE s.user_id=u.id) AS last_scan FROM users u ORDER BY u.id").fetchall()
    if q:
        rows = [r for r in rows if q.lower() in (r["name"] + " " + r["email"]).lower()]
    return render_template("admin_users.html", rows=rows, q=q)


def _user_or_404(uid):
    u = db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    if not u:
        abort(404)
    return u


@app.route("/admin/users/<int:uid>/<action>", methods=["POST"])
@admin_required
def admin_user_action(uid, action):
    if not check_csrf():
        abort(400)
    u = _user_or_404(uid)
    me = current_user()
    L = lang()
    if action == "block":
        if u["id"] == me["id"]:
            flash(i18n.tr(L, "a_self"))
        else:
            if u["is_admin"] and _admin_count() <= 1 and u["is_active"]:
                flash(i18n.tr(L, "a_last"))
            else:
                db().execute("UPDATE users SET is_active=? WHERE id=?", (0 if u["is_active"] else 1, uid))
                db().commit()
                flash(i18n.tr(L, "a_done"))
    elif action == "admin":
        if u["id"] == me["id"] and u["is_admin"] and _admin_count() <= 1:
            flash(i18n.tr(L, "a_last"))
        else:
            db().execute("UPDATE users SET is_admin=? WHERE id=?", (0 if u["is_admin"] else 1, uid))
            db().commit()
            flash(i18n.tr(L, "a_done"))
    elif action == "reset":
        tmp = secrets.token_urlsafe(6)
        db().execute("UPDATE users SET pw_hash=? WHERE id=?", (generate_password_hash(tmp), uid))
        db().commit()
        flash(f"{i18n.tr(L, 'a_temp')} {u['email']}: {tmp}")
    elif action == "delete":
        if u["id"] == me["id"]:
            flash(i18n.tr(L, "a_self"))
        elif u["is_admin"] and _admin_count() <= 1:
            flash(i18n.tr(L, "a_last"))
        else:
            db().execute("DELETE FROM users WHERE id=?", (uid,))
            db().commit()
            _remove_scan_files(uid)
            flash(i18n.tr(L, "a_done"))
    else:
        abort(404)
    return redirect(url_for("admin_users"))


@app.route("/admin/scans")
@admin_required
def admin_scans():
    q = request.args.get("q", "").strip()[:100]
    cls = request.args.get("cls", "")
    low = request.args.get("low") == "1"
    rows = db().execute("SELECT s.*, u.name AS uname, u.email AS uemail FROM scans s JOIN users u ON u.id=s.user_id ORDER BY s.id DESC").fetchall()
    if cls in ms.CLASSES:
        rows = [r for r in rows if r["pred_class"] == cls]
    if low:
        rows = [r for r in rows if r["confidence"] < ms.LOW_CONF]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in " ".join([r["uname"], r["uemail"], r["symptoms"], r["created_at"], r["pred_class"],
                                                  i18n.CLASS_NAMES[r["pred_class"]][0], i18n.CLASS_NAMES[r["pred_class"]][1]]).lower()]
    total = len(rows)
    return render_template("admin_scans.html", rows=rows[:300], total=total, q=q, cls=cls, low=low, classes=ms.CLASSES)


def _any_scan(sid):
    row = db().execute("SELECT s.*, u.name AS uname, u.email AS uemail FROM scans s JOIN users u ON u.id=s.user_id WHERE s.id=?", (sid,)).fetchone()
    if not row:
        abort(404)
    return row


@app.route("/admin/scans/<int:sid>")
@admin_required
def admin_scan(sid):
    s = _any_scan(sid)
    probs = json.loads(s["probs"])
    rows = sorted(zip(ms.CLASSES, probs), key=lambda x: -x[1])
    return render_template("admin_scan.html", s=s, rows=rows)


@app.route("/admin/image/<int:sid>")
@admin_required
def admin_image(sid):
    s = _any_scan(sid)
    p = os.path.join(UPLOADS, str(s["user_id"]), os.path.basename(s["image_file"]))
    if not os.path.isfile(p):
        abort(404)
    return send_file(p, mimetype="image/jpeg")


@app.route("/admin/scans/<int:sid>/delete", methods=["POST"])
@admin_required
def admin_delete_scan(sid):
    if not check_csrf():
        abort(400)
    s = _any_scan(sid)
    try:
        os.remove(os.path.join(UPLOADS, str(s["user_id"]), os.path.basename(s["image_file"])))
    except OSError:
        pass
    db().execute("DELETE FROM scans WHERE id=?", (sid,))
    db().commit()
    flash(i18n.tr(lang(), "deleted"))
    return redirect(url_for("admin_scans"))


@app.route("/admin/export.csv")
@admin_required
def admin_export():
    import csv
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "user", "email", "date", "predicted_class", "confidence", "symptoms", "model", "demo"])
    for r in db().execute("SELECT s.*, u.name AS uname, u.email AS uemail FROM scans s JOIN users u ON u.id=s.user_id ORDER BY s.id"):
        w.writerow([r["id"], r["uname"], r["uemail"], r["created_at"], r["pred_class"], round(r["confidence"], 4),
                    r["symptoms"], r["model_name"], r["is_demo"]])
    from flask import Response
    return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=scans_export.csv"})


@app.route("/health")
def health():
    return jsonify(ok=True, demo=PREDICTOR.demo, model=PREDICTOR.name, load_error=LOAD_ERROR)


@app.errorhandler(404)
def nf(_):
    return render_template("404.html"), 404


@app.errorhandler(413)
def too_big(_):
    flash(i18n.tr(lang(), "e_big"))
    return redirect(url_for("scan"))


if __name__ == "__main__":
    print("\n  Model :", PREDICTOR.name, "(DEMO MODE)" if PREDICTOR.demo else "")
    if LOAD_ERROR:
        print("  Why   :", LOAD_ERROR)
    print("  Open  : http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False, threaded=True)
