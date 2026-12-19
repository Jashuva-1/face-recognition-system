import io
import json
import threading

import face_recognition
import numpy as np
from PIL import Image, ImageOps

from database import db, Student

# Lower tolerance = stricter matching (0.6 is the library default)
TOLERANCE = 0.5

# Camera frames are shrunk to this size before detection (much faster, same accuracy
# for a face close to the camera).
MAX_FRAME_SIZE = 640


def encode_faces(image_path):
    """Generate face encoding from an image."""
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) > 0:
        return encodings[0]  # Return the first face encoding
    return None


def _load_encoding(stored):
    """Convert the encoding stored in the database back into a float array."""
    if stored is None:
        return None
    if isinstance(stored, (bytes, bytearray)):
        stored = stored.decode("utf-8")
    if isinstance(stored, str):
        stored = json.loads(stored)  # JSON string -> list of numbers
    arr = np.asarray(stored, dtype=np.float64)
    if arr.shape != (128,):
        return None
    return arr


# ---------------------------------------------------------------------------
# Known-face cache. Scanning runs about once a second, so we avoid re-reading and
# re-parsing every student's encoding on every frame. Call invalidate_cache()
# whenever a student is added, changed or removed.
# ---------------------------------------------------------------------------
_cache_lock = threading.Lock()
_cache = {"ids": None, "encodings": None}


def invalidate_cache():
    with _cache_lock:
        _cache["ids"] = None
        _cache["encodings"] = None


def _known_faces():
    """Return (student_ids, encodings) for every registered student."""
    with _cache_lock:
        if _cache["ids"] is None:
            ids, encodings = [], []
            for student in Student.query.all():
                try:
                    encoding = _load_encoding(student.face_encoding)
                except (ValueError, TypeError):
                    continue  # Skip records with a corrupted encoding
                if encoding is not None:
                    ids.append(student.id)
                    encodings.append(encoding)
            _cache["ids"] = ids
            _cache["encodings"] = encodings
        return _cache["ids"], _cache["encodings"]


def _load_frame(file_obj):
    """Read an uploaded camera frame into an RGB numpy array, shrunk for speed."""
    image = Image.open(file_obj)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_FRAME_SIZE, MAX_FRAME_SIZE))
    return np.array(image)


def recognize_faces(file_obj):
    """Find every face in a camera frame and match each to a registered student.

    Returns a list with one entry per face found: the matching Student.id, or None
    when the face is not registered. An empty list means no face was in the frame.
    """
    frame = _load_frame(file_obj)

    locations = face_recognition.face_locations(frame)
    if not locations:
        return []

    encodings = face_recognition.face_encodings(frame, known_face_locations=locations)
    known_ids, known_encodings = _known_faces()

    matches = []
    for encoding in encodings:
        student_id = None
        if known_encodings:
            # Pick the closest registered face instead of the first one under the tolerance
            distances = face_recognition.face_distance(known_encodings, encoding)
            best = int(np.argmin(distances))
            if distances[best] <= TOLERANCE:
                student_id = known_ids[best]
        matches.append(student_id)
    return matches


def recognize_face(image_path):
    """Recognize one face from an image file. Returns a reg_no or None."""
    with open(image_path, "rb") as f:
        matches = recognize_faces(io.BytesIO(f.read()))
    for student_id in matches:
        if student_id is not None:
            student = db.session.get(Student, student_id)
            return student.reg_no if student else None
    return None
