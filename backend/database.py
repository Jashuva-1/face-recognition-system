from datetime import datetime

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def init_db(app):
    """Initialize database (creates any missing tables, keeps existing data)."""
    db.init_app(app)
    with app.app_context():
        db.create_all()


class Student(db.Model):
    """Student model."""
    id = db.Column(db.Integer, primary_key=True)
    reg_no = db.Column(db.String(20), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    hostel_block = db.Column(db.String(10), nullable=False)
    room_no = db.Column(db.String(10), nullable=False)
    branch = db.Column(db.String(50), nullable=False)
    phone_number = db.Column(db.String(15), nullable=False)
    face_encoding = db.Column(db.PickleType(), nullable=False)  # Stores face encodings


class OutingLog(db.Model):
    """One row per gate event: a student going OUT or coming back IN."""
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False, index=True)
    action = db.Column(db.String(3), nullable=False)  # 'OUT' or 'IN'
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.now, index=True)  # local time

    student = db.relationship('Student', backref='logs')
