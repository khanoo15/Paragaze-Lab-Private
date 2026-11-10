"""
features.py - frame-level paragaze signals -> windowed, per-person-normalised features.
Used by the offline analysis AND by the live detector in the app.
"""
import numpy as np, pandas as pd

FPS = 30.0
FEATURES = [
    # gaze
    "gaze_dispersion", "gaze_stability", "on_task_frac", "gaze_shift_rate",
    # blink
    "blink_rate", "blink_dur", "blink_ibi_cv",
    # eyelid / brow (AU7 / AU4 proxies)
    "au7_mean", "au4_mean", "au7_onset", "au4_onset",
    # head
    "head_var", "offscreen_glances",
    # exploratory pupil proxy
    "iris_ratio",
]


# ---------- calibration: iris offset + head pose -> screen coordinates ----------
def fit_gaze_map(calib: pd.DataFrame, alpha=1.0):
    """Ridge regression from [iris_x, iris_y, yaw, pitch] to screen (tx, ty) in [0,1]."""
    c = calib.dropna(subset=["iris_x", "iris_y", "yaw", "pitch", "tx", "ty"])
    c = c[c.face == 1]
    if len(c) < 15:
        return None
    X = np.c_[c[["iris_x", "iris_y", "yaw", "pitch"]].values, np.ones(len(c))]
    Y = c[["tx", "ty"]].values
    A = X.T @ X + alpha * np.eye(X.shape[1]); A[-1, -1] -= alpha
    return np.linalg.solve(A, X.T @ Y)          # (5, 2)


def apply_gaze_map(df: pd.DataFrame, W):
    if W is None:                                 # crude uncalibrated default
        gx = 0.5 + 3.0 * df.iris_x.values + 0.01 * df.yaw.values
        gy = 0.5 + 3.0 * df.iris_y.values + 0.01 * df.pitch.values
    else:
        X = np.c_[df[["iris_x", "iris_y", "yaw", "pitch"]].values, np.ones(len(df))]
        g = X @ W
        gx, gy = g[:, 0], g[:, 1]
    return gx, gy


def prepare_frames(df: pd.DataFrame, W=None, open_ear=None):
    """Add gaze_x/gaze_y, blink flags and derivatives. df must be time-sorted."""
    df = df.sort_values("t").reset_index(drop=True).copy()
    df["t0"] = df.t - df.t.iloc[0]
    df["gx"], df["gy"] = apply_gaze_map(df.fillna({"iris_x": 0, "iris_y": 0, "yaw": 0, "pitch": 0}), W)
    # blink = EAR below 70% of this person's open-eye level for >= 2 frames
    if open_ear is None:
        open_ear = df.loc[(df.phase.isin(["baseline", "calib"])) & (df.face == 1), "ear"].median()
        if not np.isfinite(open_ear):
            open_ear = df.ear.quantile(0.8)
    df["open_ear"] = open_ear
    closed = ((df.ear < 0.7 * open_ear) & (df.face == 1)).values
    df["closed"] = closed
    return df


def blink_events(df):
    """Return list of (start_t, duration_s) for runs of closed frames of 1..20 frames (~40..800 ms)."""
    if len(df) < 2:
        return []
    c = df.closed.values.astype(int)
    d = np.diff(np.r_[0, c, 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    t0 = df.t0.values
    dt_med = float(np.median(np.diff(t0))) if len(t0) > 1 else (1.0 / FPS)
    ev = []
    for s, e in zip(starts, ends):
        n = e - s
        dur_s = (t0[min(e, len(t0) - 1)] - t0[s]) if e < len(t0) else n * dt_med
        if 1 <= n <= 20 and 0.04 <= dur_s <= 0.85:
            ev.append((t0[s], dur_s))
    return ev


def window_features(w: pd.DataFrame):
    """Features for one window of prepared frames. Returns dict (NaN where undefined)."""
    f = dict.fromkeys(FEATURES, np.nan)
    n = len(w)
    if n < 10:
        return f
    t0 = w.t0.values
    dur = float(t0[-1] - t0[0]) if t0[-1] > t0[0] else (n / FPS)
    eff_fps = (n - 1) / dur if dur > 0 else FPS
    face = w.face.values == 1
    f["on_task_frac"] = float(np.mean(face & (w.gx.values > -0.05) & (w.gx.values < 1.05)
                                      & (w.gy.values > -0.05) & (w.gy.values < 1.05)))
    g = w[face]
    if len(g) >= 5:
        gx, gy = g.gx.values, g.gy.values
        f["gaze_dispersion"] = float(np.sqrt(np.var(gx) + np.var(gy)))
        v = np.hypot(np.diff(gx), np.diff(gy)) * eff_fps        # screen-widths / s
        f["gaze_stability"] = float(1.0 / (1.0 + np.median(v)))
        f["gaze_shift_rate"] = float(np.sum(np.diff((v > 1.5).astype(int)) == 1) / dur)  # saccade-like onsets /s
        f["head_var"] = float(np.nanstd(g.yaw) + np.nanstd(g.pitch) + np.nanstd(g.roll))
        f["offscreen_glances"] = float(np.sum(np.diff((np.abs(g.yaw.values) > 25).astype(int)) == 1))
        for col, name in (("au7", "au7"), ("au4", "au4")):
            x = g[col].values
            if np.isfinite(x).any():
                f[name + "_mean"] = float(np.nanmean(x))
                f[name + "_onset"] = float(np.nanmax(np.diff(x)) * eff_fps) if len(x) > 2 else np.nan
        if np.isfinite(g.iris_ratio.values).any():
            f["iris_ratio"] = float(np.nanmean(g.iris_ratio))
    ev = blink_events(w)
    f["blink_rate"] = len(ev) / dur * 60.0
    if ev:
        f["blink_dur"] = float(np.mean([d for _, d in ev]))
    if len(ev) >= 3:
        ibi = np.diff([t for t, _ in ev])
        f["blink_ibi_cv"] = float(np.std(ibi) / (np.mean(ibi) + 1e-9))
    return f


def sliding(df, win_s, step_s):
    t0 = df.t0.values
    for s in np.arange(0, t0[-1] - win_s + 1e-6, step_s):
        m = (t0 >= s) & (t0 < s + win_s)
        yield s, df[m]


def baseline_stats(df, win_s=5.0):
    """Per-person mean/std of each feature over the neutral-baseline phase (the normaliser)."""
    b = df[df.phase == "baseline"]
    rows = []
    if len(b) > 25:
        b = b.copy(); b["t0"] = b.t - b.t.iloc[0]
        rows = [window_features(w) for _, w in sliding(b, win_s, win_s / 2)]
    if not rows:
        return None
    B = pd.DataFrame(rows)
    return B.mean(), B.std().replace(0, np.nan)


def normalise(feat: pd.DataFrame, stats):
    if stats is None:
        return feat
    mu, sd = stats
    out = feat.copy()
    for c in FEATURES:
        if c in out and c in mu.index:
            m = mu[c] if np.isfinite(mu[c]) else 0.0
            s = sd.get(c, np.nan)
            floor = max(0.2 * abs(m), 1e-3)            # shrink: a very calm baseline must not blow up z-scores
            s = max(s, floor) if np.isfinite(s) else max(1.0, floor)
            out[c] = (out[c] - m) / s
    return out
