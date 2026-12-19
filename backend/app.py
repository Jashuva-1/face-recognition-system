import csv
import hmac
import io
import json
import os
import re
import secrets
import threading
import time
from datetime import date, datetime
from functools import wraps

import numpy as np
from flask import (Flask, Response, jsonify, redirect, render_template,
                   request, session, url_for)
from PIL import UnidentifiedImageError
from sqlalchemy.orm import joinedload

from database import db, Student, OutingLog, init_db
from facerecognition import encode_faces, recognize_faces, invalidate_cache

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, 'frontend'),
            static_folder=os.path.join(BASE_DIR, 'frontend'))

# Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///students.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')

# ---------------------------------------------------------------------------
# Staff logins (security guard + administrator)
# Change the passwords by setting the ADMIN_PASSWORD / SECURITY_PASSWORD
# environment variables before starting the app.
# ---------------------------------------------------------------------------
USERS = {
    'admin': {'password': os.environ.get('ADMIN_PASSWORD', 'admin123'), 'role': 'admin'},
    'security': {'password': os.environ.get('SECURITY_PASSWORD', 'security123'), 'role': 'security'},
}

# ---------------------------------------------------------------------------
# "Scan each person once" settings
# A student is logged (OUT, then IN, then OUT ...) only when BOTH are true:
#   * they have been out of the camera's view for REARM_SECONDS, and
#   * at least MIN_GAP_SECONDS have passed since their previous log entry.
# So someone standing in front of the camera is never logged again and again.
# ---------------------------------------------------------------------------
REARM_SECONDS = 10
MIN_GAP_SECONDS = 30
PER_PAGE = 100  # rows per page on the admin outings table


def _load_secret_key():
    """Use SECRET_KEY if set, otherwise create one once and keep it in instance/."""
    key = os.environ.get('SECRET_KEY')
    if key:
        return key
    os.makedirs(app.instance_path, exist_ok=True)
    path = os.path.join(app.instance_path, 'secret_key')
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    key = secrets.token_hex(32)
    with open(path, 'w') as f:
        f.write(key)
    return key


app.secret_key = _load_secret_key()

# Initialize database
init_db(app)

# Ensure uploads folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

_scan_lock = threading.Lock()
_last_seen = {}  # student.id -> time.monotonic() of the last time the camera saw them


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def login_required(*roles):
    """Only let the given roles in. The admin can open every staff page."""
    allowed = set(roles) | {'admin'}

    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            role = session.get('role')
            if role in allowed:
                return view(*args, **kwargs)
            if request.path.startswith('/api/'):
                return jsonify({"message": "Please log in."}), 401 if role is None else 403
            need = 'admin' if 'security' not in roles else None
            return redirect(url_for('login', next=request.full_path.rstrip('?'), need=need))
        return wrapped
    return decorator


def _safe_next(target):
    """Only follow redirects to pages on this site."""
    if target and target.startswith('/') and not target.startswith('//'):
        return target
    return None


def fmt_dt(value):
    if not value:
        return '—'
    return f"{value.day} {value.strftime('%b %Y, ')}{value.strftime('%I:%M %p').lstrip('0')}"


def fmt_time(value):
    return value.strftime('%I:%M:%S %p').lstrip('0') if value else ''


def fmt_duration(delta):
    if delta is None:
        return ''
    minutes = int(delta.total_seconds() // 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours}h {minutes:02d}m"
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m"


app.jinja_env.filters['dt'] = fmt_dt
app.jinja_env.filters['duration'] = fmt_duration


def latest_log_per_student():
    """Query for each student's most recent gate event."""
    newest = db.select(db.func.max(OutingLog.id)).group_by(OutingLog.student_id)
    return OutingLog.query.filter(OutingLog.id.in_(newest))


def students_outside():
    """Logs of students whose last event was OUT (i.e. currently outside), oldest first."""
    return (latest_log_per_student()
            .filter(OutingLog.action == 'OUT')
            .options(joinedload(OutingLog.student))
            .order_by(OutingLog.timestamp)
            .all())


def _outing_row(student, out_time, in_time):
    return {
        'reg_no': student.reg_no, 'name': student.name, 'hostel_block': student.hostel_block,
        'room_no': student.room_no, 'branch': student.branch, 'phone': student.phone_number,
        'out_time': out_time, 'in_time': in_time,
        'duration': (in_time - out_time) if (out_time and in_time) else None,
        'search': (f"{student.name} {student.reg_no} {student.hostel_block} "
                   f"{student.room_no} {student.branch}").lower(),
    }


def build_outings():
    """Pair every OUT with the IN that follows it. Newest outing first."""
    logs = (OutingLog.query.options(joinedload(OutingLog.student))
            .order_by(OutingLog.timestamp, OutingLog.id).all())
    open_by_student = {}
    outings = []
    for log in logs:
        s = log.student
        if log.action == 'OUT':
            outing = _outing_row(s, log.timestamp, None)
            open_by_student[s.id] = outing
            outings.append(outing)
        else:
            outing = open_by_student.pop(s.id, None)
            if outing is None:  # an IN with no recorded OUT
                outings.append(_outing_row(s, None, log.timestamp))
            else:
                outing['in_time'] = log.timestamp
                outing['duration'] = log.timestamp - outing['out_time']
    outings.reverse()
    return outings


def _parse_date(value):
    try:
        return datetime.strptime(value, '%Y-%m-%d').date()
    except (TypeError, ValueError):
        return None


def filter_outings(outings, q, date_from, date_to, status):
    q = (q or '').strip().lower()
    result = []
    for o in outings:
        if status == 'out' and (o['in_time'] is not None or o['out_time'] is None):
            continue
        if status == 'returned' and o['in_time'] is None:
            continue
        day = (o['out_time'] or o['in_time']).date()
        if date_from and day < date_from:
            continue
        if date_to and day > date_to:
            continue
        if q and q not in o['search']:
            continue
        result.append(o)
    return result


def record_sighting(student):
    """Log this student OUT or IN, but only once per visit in front of the camera.

    Returns ('logged', log) when a new entry was written, or ('duplicate', last_log)
    when the student was already recorded and is still standing there / just came back.
    """
    now = datetime.now()
    mono = time.monotonic()
    with _scan_lock:  # one scan at a time, so two requests can't both write a log
        last_seen = _last_seen.get(student.id)
        _last_seen[student.id] = mono  # every sighting keeps the student "present"
        last = (OutingLog.query.filter_by(student_id=student.id)
                .order_by(OutingLog.timestamp.desc(), OutingLog.id.desc()).first())

        still_in_view = last_seen is not None and (mono - last_seen) < REARM_SECONDS
        too_soon = last is not None and (now - last.timestamp).total_seconds() < MIN_GAP_SECONDS
        if still_in_view or too_soon:
            return 'duplicate', last

        action = 'IN' if (last is not None and last.action == 'OUT') else 'OUT'
        log = OutingLog(student_id=student.id, action=action, timestamp=now)
        db.session.add(log)
        db.session.commit()
        return 'logged', log


# ---------------------------------------------------------------------------
# Public pages: scanner + registration
# ---------------------------------------------------------------------------
@app.route('/')
def home():
    """Render the scanner (kiosk) page."""
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Handle student registration."""
    if request.method == 'GET':
        return render_template('register.html')

    try:
        reg_no = request.form.get('reg_no')
        name = request.form.get('name')
        hostel_block = request.form.get('hostel_block')
        room_no = request.form.get('room_no')
        branch = request.form.get('branch')
        phone = request.form.get('phone')
        face_image = request.files.get('face_image')

        # Validate input fields
        if not all([reg_no, name, hostel_block, room_no, branch, phone, face_image]):
            return jsonify({"message": "All fields are required!"}), 400

        # Reject duplicate registration numbers
        if Student.query.filter_by(reg_no=reg_no).first():
            return jsonify({"message": f"Student with reg no {reg_no} is already registered."}), 400

        # Save face image
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{reg_no}.jpg")
        face_image.save(image_path)

        # Generate face encoding
        face_encoding = encode_faces(image_path)

        # NOTE: do not use "if not face_encoding" on a NumPy array
        if face_encoding is None or len(face_encoding) == 0:
            return jsonify({"message": "Error encoding face image. Ensure the image contains a clear face."}), 400

        # Convert to a plain list so it can be stored as JSON
        encoding = np.asarray(face_encoding)
        if encoding.ndim == 2:  # several faces returned, keep the first one
            encoding = encoding[0]
        face_encoding_json = json.dumps(encoding.tolist())

        # Add student to the database
        new_student = Student(
            reg_no=reg_no,
            name=name,
            hostel_block=hostel_block,
            room_no=room_no,
            branch=branch,
            phone_number=phone,
            face_encoding=face_encoding_json
        )
        db.session.add(new_student)
        db.session.commit()
        invalidate_cache()  # make the scanner pick up the new face

        return jsonify({"message": f"Student {name} registered successfully!"})
    except Exception as e:
        db.session.rollback()
        return jsonify({"message": f"An error occurred: {str(e)}"}), 500


@app.route('/scan', methods=['POST'])
def scan_face():
    """Called by the scanner page about once a second with the latest camera frame.

    Replies with one of:
      {"status": "no_face"}                      nobody in front of the camera
      {"status": "ok", "results": [...]}         one result per face:
            "logged"    -> a new OUT/IN entry was just written
            "duplicate" -> already recorded, ignore (person is still in view)
            "unknown"   -> face is not registered
    """
    face_image = request.files.get('face_image')
    if face_image is None:
        return jsonify({"status": "error", "message": "No face image received."}), 400

    try:
        matches = recognize_faces(face_image.stream)
    except (UnidentifiedImageError, OSError):
        return jsonify({"status": "error", "message": "Could not read the camera image."}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": f"An error occurred: {str(e)}"}), 500

    if not matches:
        return jsonify({"status": "no_face"})

    try:
        results = []
        handled = set()
        unknown = 0
        for student_id in matches:
            student = db.session.get(Student, student_id) if student_id is not None else None
            if student is None:
                unknown += 1
                continue
            if student.id in handled:  # same person matched twice in one frame
                continue
            handled.add(student.id)

            outcome, log = record_sighting(student)
            results.append({
                "status": outcome,
                "reg_no": student.reg_no,
                "name": student.name,
                "hostel_block": student.hostel_block,
                "room_no": student.room_no,
                "action": log.action if log else None,
                "time": fmt_time(log.timestamp) if log else "",
            })
        if unknown:
            results.append({"status": "unknown"})
        return jsonify({"status": "ok", "results": results})
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "error", "message": f"An error occurred: {str(e)}"}), 500


# ---------------------------------------------------------------------------
# Login / logout
# ---------------------------------------------------------------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    next_url = request.values.get('next', '')
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip().lower()
        password = request.form.get('password', '')
        user = USERS.get(username)
        if user and hmac.compare_digest(user['password'].encode(), password.encode()):
            session.clear()
            session['role'] = user['role']
            session['username'] = username
            default = url_for('admin') if user['role'] == 'admin' else url_for('security')
            return redirect(_safe_next(next_url) or default)
        error = "Wrong username or password."
    status = 401 if error else 200
    return render_template('login.html', error=error, next_url=next_url,
                           need=request.args.get('need')), status


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# ---------------------------------------------------------------------------
# Security page: live list of who is going out / coming in
# ---------------------------------------------------------------------------
@app.route('/security')
@login_required('security')
def security():
    return render_template('security.html', username=session.get('username'),
                           is_admin=session.get('role') == 'admin')


@app.route('/api/security/feed')
@login_required('security')
def security_feed():
    today_start = datetime.combine(date.today(), datetime.min.time())
    todays = OutingLog.query.filter(OutingLog.timestamp >= today_start)

    recent = (todays.options(joinedload(OutingLog.student))
              .order_by(OutingLog.timestamp.desc(), OutingLog.id.desc()).limit(100).all())
    outside = students_outside()
    now = datetime.now()

    response = jsonify({
        "events": [{
            "id": l.id, "action": l.action, "time": fmt_time(l.timestamp),
            "name": l.student.name, "reg_no": l.student.reg_no,
            "hostel_block": l.student.hostel_block, "room_no": l.student.room_no,
        } for l in recent],
        "outside": [{
            "name": l.student.name, "reg_no": l.student.reg_no,
            "hostel_block": l.student.hostel_block, "room_no": l.student.room_no,
            "since": fmt_time(l.timestamp),
            "elapsed": fmt_duration(now - l.timestamp),
        } for l in outside],
        "counts": {
            "outside_now": len(outside),
            "out_today": todays.filter(OutingLog.action == 'OUT').count(),
            "in_today": todays.filter(OutingLog.action == 'IN').count(),
        },
        "updated": fmt_time(now),
    })
    response.headers['Cache-Control'] = 'no-store'
    return response


# ---------------------------------------------------------------------------
# Admin page: every outing, every student
# ---------------------------------------------------------------------------
def _admin_filters():
    return {
        'q': request.args.get('q', '').strip(),
        'date_from': request.args.get('date_from', ''),
        'date_to': request.args.get('date_to', ''),
        'status': request.args.get('status', ''),
    }


@app.route('/admin')
@login_required()
def admin():
    view = 'students' if request.args.get('view') == 'students' else 'outings'
    filters = _admin_filters()

    all_outings = build_outings()
    today_start = datetime.combine(date.today(), datetime.min.time())
    outside = students_outside()
    stats = {
        'students': Student.query.count(),
        'outside_now': len(outside),
        'outings_today': sum(1 for o in all_outings if o['out_time'] and o['out_time'] >= today_start),
        'outings_total': sum(1 for o in all_outings if o['out_time']),
    }

    context = dict(view=view, filters=filters, stats=stats, username=session.get('username'))

    if view == 'outings':
        rows = filter_outings(all_outings, filters['q'], _parse_date(filters['date_from']),
                              _parse_date(filters['date_to']), filters['status'])
        pages = max(1, -(-len(rows) // PER_PAGE))
        page = min(max(request.args.get('page', 1, type=int), 1), pages)
        context.update(rows=rows[(page - 1) * PER_PAGE:page * PER_PAGE], total=len(rows),
                       page=page, pages=pages)
    else:
        latest = {l.student_id: l for l in latest_log_per_student().all()}
        counts = {}
        for o in all_outings:
            if o['out_time']:
                counts[o['reg_no']] = counts.get(o['reg_no'], 0) + 1
        q = filters['q'].lower()
        students = []
        for s in Student.query.order_by(Student.name).all():
            if q and q not in f"{s.name} {s.reg_no} {s.hostel_block} {s.room_no} {s.branch}".lower():
                continue
            last = latest.get(s.id)
            students.append({
                'reg_no': s.reg_no, 'name': s.name, 'hostel_block': s.hostel_block,
                'room_no': s.room_no, 'branch': s.branch, 'phone': s.phone_number,
                'outside': bool(last and last.action == 'OUT'),
                'last_event': last.timestamp if last else None,
                'outings': counts.get(s.reg_no, 0),
            })
        context.update(students=students, total=len(students))

    return render_template('admin.html', **context)


_FORMULA_START = re.compile(r'^[=@\t\r]')
_NUMBER_LIKE = re.compile(r'^[+-]?[\d\s().-]+$')


def _csv_safe(value):
    """Stop spreadsheet programs from running text such as '=cmd(...)' as a formula."""
    value = '' if value is None else str(value)
    if _FORMULA_START.match(value) or (value.startswith(('+', '-')) and not _NUMBER_LIKE.match(value)):
        return "'" + value
    return value


@app.route('/admin/export.csv')
@login_required()
def admin_export():
    filters = _admin_filters()
    rows = filter_outings(build_outings(), filters['q'], _parse_date(filters['date_from']),
                          _parse_date(filters['date_to']), filters['status'])

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(['Reg No', 'Name', 'Hostel Block', 'Room', 'Branch', 'Phone',
                     'Out Time', 'In Time', 'Duration (minutes)', 'Status'])
    for o in rows:
        minutes = int(o['duration'].total_seconds() // 60) if o['duration'] else ''
        writer.writerow([_csv_safe(v) for v in (
            o['reg_no'], o['name'], o['hostel_block'], o['room_no'], o['branch'], o['phone'],
            o['out_time'].strftime('%Y-%m-%d %H:%M:%S') if o['out_time'] else '',
            o['in_time'].strftime('%Y-%m-%d %H:%M:%S') if o['in_time'] else '',
            minutes, 'Returned' if o['in_time'] else 'Still out')])

    filename = f"outings-{date.today().isoformat()}.csv"
    return Response('\ufeff' + out.getvalue(), mimetype='text/csv',
                    headers={'Content-Disposition': f'attachment; filename={filename}'})


if __name__ == '__main__':
    if 'ADMIN_PASSWORD' not in os.environ or 'SECURITY_PASSWORD' not in os.environ:
        print("NOTE: using the default staff passwords (admin / admin123, security / security123).")
        print("      Set ADMIN_PASSWORD and SECURITY_PASSWORD environment variables to change them.")
    app.run(debug=True)
