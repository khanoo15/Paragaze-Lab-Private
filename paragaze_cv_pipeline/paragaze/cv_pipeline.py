"""
cv_pipeline.py - webcam -> per-frame "paragaze" signals.

Backends (picked automatically, best first):
  1. MediaPipe FaceLandmarker (tasks API): 478 landmarks incl. iris + blendshapes
     (eyeSquint ~ AU7 eyelid tightener, browDown ~ AU4 brow lowerer). The model file
     (face_landmarker.task, ~4 MB) is downloaded once into ./models/.
  2. OpenCV Haar fallback: coarse face box / eye state / dark-blob iris. Works with
     no downloads (used for demos and tests) but is much less accurate.

Every frame yields a dict with the keys in FRAME_COLUMNS.
"""
import os, time, math, urllib.request, threading
import numpy as np
import cv2

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")

FRAME_COLUMNS = ["t", "face", "ear_l", "ear_r", "ear", "iris_x", "iris_y",
                 "yaw", "pitch", "roll", "iris_ratio", "au7", "au4"]

# MediaPipe face-mesh indices (person's right eye appears on image-left)
R_EYE = [33, 160, 158, 133, 153, 144]    # outer, up1, up2, inner, low2, low1
L_EYE = [362, 385, 387, 263, 373, 380]   # inner, up1, up2, outer, low2, low1
R_IRIS, L_IRIS = 468, 473                # iris centres; ring = +1..+4 (L,T,R,B order differs, we use extents)
POSE_IDX = [1, 152, 33, 263, 61, 291]    # nose, chin, eye corners, mouth corners
# generic 3D head model (mm, y pointing DOWN like image coords => frontal pose = zero rotation)
MODEL_3D = np.array([[0, 0, 0], [0, 63.6, -12.5], [-43.3, -32.7, -26.0],
                     [43.3, -32.7, -26.0], [-28.9, 28.9, -24.1], [28.9, 28.9, -24.1]], dtype=np.float64)


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def eye_aspect_ratio(p):
    """p = 6 points [corner1, up1, up2, corner2, low2, low1]. Soukupova & Cech (2016) EAR."""
    return (_d(p[1], p[5]) + _d(p[2], p[4])) / (2.0 * _d(p[0], p[3]) + 1e-9)


def head_pose(img_pts, w, h):
    """Return yaw, pitch, roll in degrees from 6 image points (order = POSE_IDX)."""
    f = float(w)
    cam = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_3D, np.asarray(img_pts, dtype=np.float64), cam, None,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return float("nan"), float("nan"), float("nan")
    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw = math.degrees(math.atan2(-R[2, 0], sy))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return True
    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("[cv] downloading face_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        return os.path.getsize(MODEL_PATH) > 1_000_000
    except Exception as e:
        print("[cv] model download failed:", e)
        return False


class MediaPipeBackend:
    name = "mediapipe"

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        if not ensure_model():
            raise RuntimeError("face_landmarker.task unavailable")
        self.mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=True)
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ms = -1

    def process(self, bgr, t):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ms = int(t * 1000)
        if ms <= self._last_ms:
            ms = self._last_ms + 1
        self._last_ms = ms
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        out = dict.fromkeys(FRAME_COLUMNS, float("nan"))
        out["t"], out["face"] = t, 0
        overlay = []
        if not res.face_landmarks:
            return out, overlay
        lm = res.face_landmarks[0]
        P = np.array([[l.x * w, l.y * h] for l in lm])
        out["face"] = 1
        er = eye_aspect_ratio(P[R_EYE]); el = eye_aspect_ratio(P[L_EYE])
        out["ear_r"], out["ear_l"], out["ear"] = er, el, (er + el) / 2
        offs = []
        for eye, iris in ((R_EYE, R_IRIS), (L_EYE, L_IRIS)):
            c1, c2 = P[eye[0]], P[eye[3]]
            width = _d(c1, c2)
            cx = (c1 + c2) / 2
            vy = (P[eye[1]][1] + P[eye[2]][1] + P[eye[4]][1] + P[eye[5]][1]) / 4
            offs.append(((P[iris][0] - cx[0]) / width, (P[iris][1] - vy) / width))
            overlay.append(tuple(P[iris]))
        out["iris_x"], out["iris_y"] = float(np.mean([o[0] for o in offs])), float(np.mean([o[1] for o in offs]))
        # iris diameter / eye width (relative iris size - exploratory pupil proxy; NOT true pupil size)
        ratios = []
        for iris, eye in ((R_IRIS, R_EYE), (L_IRIS, L_EYE)):
            ring = P[iris + 1:iris + 5]
            diam = max(ring[:, 0]) - min(ring[:, 0])
            ratios.append(diam / (_d(P[eye[0]], P[eye[3]]) + 1e-9))
        out["iris_ratio"] = float(np.mean(ratios))
        out["yaw"], out["pitch"], out["roll"] = head_pose(P[POSE_IDX], w, h)
        if res.face_blendshapes:
            b = {c.category_name: c.score for c in res.face_blendshapes[0]}
            out["au7"] = (b.get("eyeSquintLeft", 0) + b.get("eyeSquintRight", 0)) / 2
            out["au4"] = (b.get("browDownLeft", 0) + b.get("browDownRight", 0)) / 2
        return out, overlay


class OpenCVBackend:
    """Dependency-light FALLBACK (demo/test quality only). Face box by Haar/LBP cascade (cv2 4.x or
    scikit-image), eyes located by face geometry, iris = darkest blob, blink = loss of dark eye-region extent."""
    name = "opencv-fallback"

    def __init__(self):
        self.cv_casc = None; self.sk_casc = None
        if hasattr(cv2, "CascadeClassifier"):
            self.cv_casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        else:
            from skimage import data as skd
            from skimage.feature import Cascade
            self.sk_casc = Cascade(skd.lbp_frontal_face_cascade_filename())
        self.box, self.n, self.ix, self.iy, self.ear_s, self.ref = None, 0, 0.0, 0.0, 0.3, None

    def _detect(self, gray):
        h, w = gray.shape; sc = 320.0 / w
        small = cv2.resize(gray, (320, int(h * sc)))
        if self.cv_casc is not None:
            r = self.cv_casc.detectMultiScale(small, 1.2, 5, minSize=(40, 40))
            boxes = [tuple(b) for b in r]
        else:
            r = self.sk_casc.detect_multi_scale(small, 1.2, 1.5, (40, 40), (300, 300), 3)
            boxes = [(d["c"], d["r"], d["width"], d["height"]) for d in r]
        if not boxes: return None
        x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
        return (x / sc, y / sc, bw / sc, bh / sc)

    def process(self, bgr, t):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        out = dict.fromkeys(FRAME_COLUMNS, float("nan")); out["t"], out["face"] = t, 0
        if self.n % 5 == 0 or self.box is None:
            b = self._detect(gray)
            if b is not None: self.box = b
            elif self.n % 15 == 0: self.box = None
        self.n += 1
        if self.box is None: return out, []
        x, y, fw, fh = [int(v) for v in self.box]; h, w = gray.shape
        out["face"] = 1
        out["yaw"] = ((x + fw / 2) / w - 0.5) * 60.0           # box-position proxies, not true rotation
        out["pitch"] = ((y + fh / 2) / h - 0.5) * 40.0; out["roll"] = 0.0
        overlay, offs, opens = [], [], []
        for (a, b2) in ((0.14, 0.46), (0.54, 0.86)):
            ex0, ex1 = x + int(a * fw), x + int(b2 * fw); ey0, ey1 = y + int(0.22 * fh), y + int(0.46 * fh)
            e = cv2.GaussianBlur(gray[max(ey0, 0):ey1, max(ex0, 0):ex1], (5, 5), 0)
            if e.size == 0: continue
            _, _, mn, _ = cv2.minMaxLoc(e)
            offs.append(((mn[0] - e.shape[1] / 2) / e.shape[1], (mn[1] - e.shape[0] / 2) / e.shape[1]))
            overlay.append((ex0 + mn[0], ey0 + mn[1]))
            dark = e < (np.percentile(e, 100) * 0.55 + np.percentile(e, 0) * 0.45)
            rows = np.where(dark.sum(1) > 2)[0]
            opens.append((rows.max() - rows.min() + 1) / e.shape[1] if len(rows) else 0.0)
        if offs:
            self.ix, self.iy = float(np.mean([o[0] for o in offs])), float(np.mean([o[1] for o in offs]))
            o = float(np.mean(opens)); self.ref = o if self.ref is None else max(0.995 * self.ref, o)
            self.ear_s = 0.5 * self.ear_s + 0.5 * (0.30 * o / (self.ref + 1e-6))
        out["ear"] = out["ear_l"] = out["ear_r"] = self.ear_s
        out["iris_x"], out["iris_y"] = self.ix, self.iy
        out["iris_ratio"] = out["au7"] = out["au4"] = float("nan")
        return out, overlay


def make_backend(prefer="auto"):
    if prefer in ("auto", "mediapipe"):
        try:
            return MediaPipeBackend()
        except Exception as e:
            print("[cv] MediaPipe backend unavailable (%s) -> OpenCV fallback" % e)
    return OpenCVBackend()


class Tracker(threading.Thread):
    """Captures frames, runs the backend, keeps latest frame + a growing list of rows."""

    def __init__(self, source=0, backend="auto", fps=30):
        super().__init__(daemon=True)
        self.source, self.fps = source, fps
        self.backend = make_backend(backend)
        self.cap = None
        self.running = True
        self.lock = threading.Lock()
        self.latest_jpeg, self.latest = None, None
        self.rows, self.recording = [], False
        self.phase, self.target = "idle", (float("nan"), float("nan"))
        self.is_file = isinstance(source, str)

    def start_recording(self):
        with self.lock:
            self.rows = []; self.recording = True

    def stop_recording(self):
        with self.lock:
            self.recording = False
            return list(self.rows)

    def set_phase(self, phase, tx=float("nan"), ty=float("nan")):
        self.phase, self.target = phase, (tx, ty)

    def run(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        period = 1.0 / self.fps
        nxt = time.time()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:                              # loop test videos
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                time.sleep(0.05); continue
            t = time.time()
            try:
                row, ov = self.backend.process(frame, t)
            except Exception as e:                           # never kill the capture loop
                row, ov = dict.fromkeys(FRAME_COLUMNS, float("nan")), []
                row["t"], row["face"] = t, 0
            row["phase"], row["tx"], row["ty"] = self.phase, *self.target
            for (px, py) in ov:
                cv2.circle(frame, (int(px), int(py)), 3, (0, 255, 0), -1)
            txt = "%s face=%d ear=%.2f" % (self.backend.name, row["face"], row["ear"] if row["ear"] == row["ear"] else -1)
            cv2.putText(frame, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with self.lock:
                self.latest_jpeg, self.latest = jpg.tobytes(), row
                if self.recording:
                    self.rows.append(row)
            nxt += period
            time.sleep(max(0.0, nxt - time.time()))
            if time.time() - nxt > 1: nxt = time.time()

    def stop(self):
        self.running = False
        if self.cap: self.cap.release()
