"""
app.py - ParaGaze Lab: run the interruption experiment AND the webcam eye-tracking pipeline together.

  python app.py                      # webcam 0, then open http://localhost:5000
  python app.py --source clip.mp4    # test with a video file instead of a webcam
  python app.py --demo               # short tasks (about 3 min) for trying things out

Writes one folder per participant in ./data/<id>/ : frames.csv (30 fps paragaze signals),
events.csv (notifications, probes, self-catches, activity, answers), meta.json.
"""
import argparse, json, os, time, threading, random, glob
import numpy as np, pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory

import features as F
from cv_pipeline import Tracker

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="0"); ap.add_argument("--backend", default="auto")
ap.add_argument("--port", type=int, default=5000); ap.add_argument("--data", default="data")
ap.add_argument("--demo", action="store_true")
args, _ = ap.parse_known_args()

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")
src = int(args.source) if args.source.isdigit() else args.source
tracker = Tracker(src, args.backend)
tracker.start()

S = dict(active=False, pid=None, events=[], meta={}, W=None, stats=None, open_ear=None, model=None)
lock = threading.Lock()
EXT_TYPES = ["slack", "email", "phone", "chat"]          # shown as generic Team chat / Mail / Phone alert / Chat ping


def log(typ, sub="", detail=""):
    with lock:
        S["events"].append((time.time(), typ, sub, detail))


def load_model():
    p = os.path.join(HERE, "models", "live_model.joblib")
    if os.path.exists(p):
        import joblib
        return joblib.load(p)
    return None


# ----------------------------------------------------------------- pages / video
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/video")
def video():
    def gen():
        last = None
        while True:
            with tracker.lock:
                j = tracker.latest_jpeg
            if j is not None and j is not last:
                last = j
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")


# ----------------------------------------------------------------- live metrics
def live_metrics():
    with tracker.lock:
        rows = list(tracker.rows[-1800:]) if tracker.recording else []
        cur = tracker.latest
    out = dict(backend=tracker.backend.name, face=0, recording=tracker.recording)
    if cur:
        out.update(face=int(cur["face"]), ear=cur["ear"], yaw=cur["yaw"], pitch=cur["pitch"])
    if len(rows) > 60:
        df = F.prepare_frames(pd.DataFrame(rows), S["W"], S["open_ear"])
        last60 = df[df.t0 > df.t0.iloc[-1] - 60]
        out["blinks_60s"] = len(F.blink_events(last60))
        w = df[df.t0 > df.t0.iloc[-1] - 5]
        out["gaze"] = [float(w.gx.iloc[-1]), float(w.gy.iloc[-1])]
        f = F.window_features(w)
        out["on_task_frac_5s"] = f["on_task_frac"]
        m = S["model"]
        if m is not None and S["stats"] is not None:
            fe = F.normalise(pd.DataFrame([f]), S["stats"])
            for name, key in (("distraction", "distraction"), ("job", "job")):
                if key in m:
                    X = fe[m["features"]].values
                    clf = m[key]
                    pr = clf.predict_proba(X)[0]
                    out["pred_" + name] = {c: float(p) for c, p in zip(clf.classes_, pr)}
    return out


@app.route("/api/live")
def api_live():
    try:
        return jsonify(live_metrics())
    except Exception as e:
        return jsonify(dict(error=str(e)))


# ----------------------------------------------------------------- session control
@app.route("/api/assign")
def assign():
    n = len(glob.glob(os.path.join(args.data, "*", "meta.json")))
    return jsonify(participant="P%02d" % (n + 1), group="A" if n % 2 == 0 else "B",
                   order=["reading", "planning"] if (n // 2) % 2 == 0 else ["planning", "reading"], demo=args.demo)


@app.route("/api/schedule")
def schedule():
    """Pre-generated, seeded interruption + probe schedule for one task (seconds from task start)."""
    group, sec, seed = request.args.get("group"), float(request.args.get("sec", 480)), request.args.get("seed", "1")
    rnd = random.Random(seed)
    ext, t = [], rnd.uniform(25, 45)
    if group == "B":
        while t < sec - 40:
            long_ = rnd.random() < .5
            ext.append(dict(at=round(t, 1), type=rnd.choice(EXT_TYPES), length="long" if long_ else "short", dur=18 if long_ else 6))
            t += rnd.uniform(45, 90) if not args.demo else rnd.uniform(25, 40)
    probes, t = [], rnd.uniform(180, 300) if not args.demo else rnd.uniform(50, 80)
    while t < sec - 30:
        if not any(abs(t - e["at"]) < 25 for e in ext): probes.append(round(t, 1))
        t += rnd.uniform(180, 300) if not args.demo else rnd.uniform(60, 90)
    return jsonify(ext=ext, probes=probes)


@app.route("/api/session/start", methods=["POST"])
def start():
    j = request.json
    pid = "".join(c for c in j["participant"] if c.isalnum() or c in "_-") or "P00"
    with lock:
        S.update(active=True, pid=pid, events=[], W=None, stats=None, open_ear=None, model=load_model(),
                 meta=dict(participant=pid, group=j["group"], task_order=j["order"], backend=tracker.backend.name,
                           demo=args.demo, started=time.strftime("%Y-%m-%d %H:%M:%S")))
    tracker.start_recording()
    log("session_start")
    return jsonify(ok=True, backend=tracker.backend.name)


@app.route("/api/phase", methods=["POST"])
def phase():
    j = request.json
    ph = j["phase"]
    prev = tracker.phase
    tracker.set_phase(ph, j.get("tx", float("nan")), j.get("ty", float("nan")))
    if ph != prev and ph not in ("calib_point",):
        log("phase", ph if ph != "calib_point" else "calib")
    if prev == "calib" and ph != "calib":                       # fit calibration as soon as it ends
        with tracker.lock:
            df = pd.DataFrame(tracker.rows)
        S["W"] = F.fit_gaze_map(df[df.phase == "calib"])
    if prev == "baseline" and ph != "baseline":                 # per-session normaliser for live predictions
        with tracker.lock:
            df = pd.DataFrame(tracker.rows)
        d = F.prepare_frames(df, S["W"])
        S["open_ear"], S["stats"] = float(d.open_ear.iloc[0]), F.baseline_stats(d)
    return jsonify(ok=True, calibrated=S["W"] is not None)


@app.route("/api/event", methods=["POST"])
def event():
    j = request.json
    log(j["type"], j.get("subtype", ""), json.dumps(j["detail"]) if isinstance(j.get("detail"), (dict, list)) else str(j.get("detail", "")))
    return jsonify(ok=True)


@app.route("/api/session/end", methods=["POST"])
def end():
    rows = tracker.stop_recording(); tracker.set_phase("idle")
    with lock:
        ev = list(S["events"]); meta = dict(S["meta"]); pid = S["pid"]; S["active"] = False
    d = os.path.join(args.data, pid); os.makedirs(d, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(d, "frames.csv"), index=False)
    pd.DataFrame(ev, columns=["t", "type", "subtype", "detail"]).to_csv(os.path.join(d, "events.csv"), index=False)
    meta.update(n_frames=len(rows), face_rate=float(np.mean([r["face"] for r in rows])) if rows else 0.0)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    return jsonify(ok=True, path=d, frames=len(rows), face_rate=meta["face_rate"])


if __name__ == "__main__":
    print("\n  ParaGaze Lab  ->  http://localhost:%d   (backend: %s)\n" % (args.port, tracker.backend.name))
    app.run(host="127.0.0.1", port=args.port, threaded=True)
