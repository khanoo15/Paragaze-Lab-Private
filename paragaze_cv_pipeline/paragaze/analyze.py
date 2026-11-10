"""
analyze.py - offline analysis of recorded sessions (or simulated ones).
  python analyze.py --data data --out results
Definitions:
  - internal: on-screen notifications (slack, email, phone, chat pop-ups inside the app)
  - external: physical / real-world events (someone comes to talk, room / environment event)
  - none: focused on-task windows
Steps: calibration -> blink/gaze/head features -> per-person baseline normalisation ->
labelled windows (none / internal[notif_type] / external) -> leave-one-participant-out classifiers
(paragaze vs interaction-log-only vs both) for: distraction class, notification type, internal-vs-external,
and job (task) type -> event-locked curves -> mixed-effects models -> results/*.png, *.csv, results.md
"""
import argparse, glob, json, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
import features as F

warnings.filterwarnings("ignore")
WIN = 5.0
ACT = ["keys", "scrolls", "moves", "clicks"]
NOTIF_TYPES = ["slack", "email", "phone", "chat"]


# ------------------------------------------------------------------ loading
def load_all(root):
    P = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.exists(os.path.join(d, "frames.csv")):
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        fr = pd.read_csv(os.path.join(d, "frames.csv")); ev = pd.read_csv(os.path.join(d, "events.csv"))
        P.append((meta, fr, ev))
    return P


def activity_table(ev):
    a = ev[ev.type == "activity"].copy()
    if a.empty:
        return pd.DataFrame(columns=["t"] + ACT)
    j = a.detail.apply(lambda s: json.loads(s) if isinstance(s, str) else {})
    for c in ACT:
        a[c] = j.apply(lambda d: d.get(c, 0))
    return a[["t"] + ACT]


def prep_participant(meta, fr, ev):
    calib = fr[fr.phase == "calib"]
    W = F.fit_gaze_map(calib)
    df = F.prepare_frames(fr, W)
    t_ref = fr.sort_values("t").t.iloc[0]
    ev = ev.copy(); ev["t0"] = ev.t - t_ref
    stats = F.baseline_stats(df)
    return df, ev, stats


# ------------------------------------------------------------------ windows
def build_windows(P):
    rows = []
    for meta, fr, ev in P:
        df, ev, stats = prep_participant(meta, fr, ev)
        act = activity_table(ev); act["t0"] = act.t - fr.t.min()
        tasks = {}
        t_starts = list(ev[ev.type == "task_start"].iterrows())
        for idx_t, (_, r) in enumerate(t_starts):
            end = ev[(ev.type == "task_end") & (ev.subtype == r.subtype)].t0
            if len(end):
                tasks[r.subtype] = (r.t0, end.iloc[0])
            else:
                # Fallback if session was ended early before task_end
                nxt_t = t_starts[idx_t + 1][1].t0 if idx_t + 1 < len(t_starts) else float(df.t0.max())
                if nxt_t > r.t0 + WIN:
                    tasks[r.subtype] = (r.t0, nxt_t)

        # 1. INTERNAL = on-screen notifications (int_notif_start, or legacy ext_start with slack/email/phone/chat)
        notif_start = ev[ev.type.isin(["int_notif_start", "ext_start"]) & ev.subtype.isin(NOTIF_TYPES)]
        notif_end = ev[ev.type.isin(["int_notif_end", "ext_end"]) & ev.subtype.isin(NOTIF_TYPES)]
        notif_probes = ev[(ev.type == "probe") & (ev.detail == "internal_notif")]

        # 2. EXTERNAL = someone comes / real-world environment interruption
        ext_ev_start = ev[ev.type == "ext_event_start"]
        ext_ev_end = ev[ev.type == "ext_event_end"]
        ext_reports = ev[ev.type.isin(["self_catch"]) | ((ev.type == "probe") & (ev.detail.isin(["external_env", "env", "yes"])))]

        used = []                                            # (start, end, label, subtype, duration, ev_start, ev_end)
        for _, e in notif_start.iterrows():
            end = notif_end[(notif_end.t0 > e.t0) & (notif_end.subtype == e.subtype)].t0
            ev_end = end.iloc[0] if len(end) else e.t0 + 6
            used.append((e.t0 + .5, e.t0 + .5 + WIN, "internal", e.subtype, e.detail, e.t0, ev_end))
        for _, r in notif_probes.iterrows():
            used.append((r.t0 - 8, r.t0 - 8 + WIN, "internal", "notif_probe", "", r.t0 - 8, r.t0 - 3))

        for _, e in ext_ev_start.iterrows():
            end = ext_ev_end[ext_ev_end.t0 > e.t0].t0
            ev_end = end.iloc[0] if len(end) else e.t0
            if ev_end - e.t0 >= 3.0:
                # Active toggle during external interruption
                used.append((e.t0 + .5, e.t0 + .5 + WIN, "external", "person_or_room", "active", e.t0, ev_end))
            else:
                # Quick tap right after external interruption occurred
                used.append((e.t0 - 6, e.t0 - 6 + WIN, "external", "person_or_room", "tap", e.t0 - 6, e.t0 - 1))
        for _, r in ext_reports.iterrows():
            used.append((r.t0 - 8, r.t0 - 8 + WIN, "external", "person_or_room", "probe", r.t0 - 8, r.t0 - 3))

        blocked = [(u[5] - 8, u[6] + 12) for u in used]
        def task_of(t):
            for k, (a, b) in tasks.items():
                if a <= t < b: return k
            return None
        def add(s, label, sub, dur, evs, evend):
            w = df[(df.t0 >= s) & (df.t0 < s + WIN)]
            tk = task_of(s + WIN / 2)
            if tk is None or len(w) < 15 or (w.t0.iloc[-1] - w.t0.iloc[0]) < WIN * 0.5:
                return
            f = F.window_features(w); f.update(participant=meta["participant"], group=meta["group"], task=tk,
                                             label=label, ext_type=sub, duration=dur, start=s, event_start=evs, event_end=evend)
            a = act[(act.t0 >= s) & (act.t0 < s + WIN)]
            for c in ACT: f["log_" + c] = a[c].sum()
            f["tsk_pos"] = (s - tasks[tk][0])
            rows.append(f)
        for (s, e, label, sub, dur, evs, evend) in used: add(s, label, sub, dur, evs, evend)
        for tk, (a, b) in tasks.items():                      # calm windows
            for s in np.arange(a + 5, b - WIN, WIN):
                if not any(not (s + WIN < bl[0] or s > bl[1]) for bl in blocked):
                    add(s, "none", "", "", np.nan, np.nan)
        # per-person normalisation (rows of this participant only)
        idx = [i for i, r in enumerate(rows) if r["participant"] == meta["participant"]]
        sub = pd.DataFrame([rows[i] for i in idx])
        sub = F.normalise(sub, stats)
        for i, (_, r) in zip(idx, sub.iterrows()): rows[i] = r.to_dict()
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ classifiers
def lopo(X, y, groups, kind):
    imp = SimpleImputer(strategy="median")
    if kind == "lr":
        clf = make_pipeline(imp, StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=.5))
    else:
        clf = make_pipeline(imp, RandomForestClassifier(150, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=-1))
    logo = LeaveOneGroupOut()
    valid_lopo = len(np.unique(groups)) >= 2 and all(len(np.unique(y[tr])) >= 2 for tr, _ in logo.split(X, y, groups))
    if valid_lopo:
        return cross_val_predict(clf, X, y, groups=groups, cv=logo)
    min_class = int(pd.Series(y).value_counts().min())
    k = min(5, max(2, min_class))
    return cross_val_predict(clf, X, y, cv=StratifiedKFold(n_splits=k, shuffle=True, random_state=0))


def run_task(W, name, mask, target, featsets, out):
    d = W[mask].dropna(subset=[target]); d = d[d[target].astype(str) != ""]
    if d[target].nunique() < 2 or len(d) < 8 or d[target].value_counts().min() < 2:
        return []
    res, labels = [], sorted(d[target].unique())
    for fs_name, cols in featsets.items():
        for kind in ("lr", "rf"):
            pred = lopo(d[cols].values, d[target].values, d.participant.values, kind)
            res.append(dict(task=name, features=fs_name, model=kind, n=len(d), n_participants=d.participant.nunique(),
                            balanced_acc=balanced_accuracy_score(d[target], pred),
                            macro_f1=f1_score(d[target], pred, average="macro"),
                            chance=1 / len(labels)))
            if fs_name == "paragaze" and kind == "rf":
                cm = confusion_matrix(d[target], pred, labels=labels)
                fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
                ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
                for i in range(len(labels)):
                    for j in range(len(labels)): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
                ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(name + " (paragaze, RF)", fontsize=9)
                fig.tight_layout(); fig.savefig(os.path.join(out, "cm_%s.png" % "".join(ch if ch.isalnum() else "_" for ch in name)), dpi=130); plt.close(fig)
    return res


def classification(W, out):
    para = [c for c in F.FEATURES if W[c].notna().mean() > .5]
    logc = ["log_" + c for c in ACT]
    sets = {"paragaze": para, "interaction-log only": logc, "paragaze + log": para + logc}
    R = []
    W = W.copy()
    W["distraction"] = W.label
    R += run_task(W, "distraction class (none/internal/external)", W.label.notna(), "distraction", sets, out)
    R += run_task(W, "internal (notification) vs external (environment)", W.label.isin(["internal", "external"]), "label", sets, out)
    R += run_task(W, "internal notification type", (W.label == "internal") & (W.ext_type.isin(NOTIF_TYPES)), "ext_type", sets, out)
    R += run_task(W, "job type (reading vs planning)", W.label == "none", "task", sets, out)
    return pd.DataFrame(R), para


# ------------------------------------------------------------------ mixed-effects
def mixed_models(W, para):
    import statsmodels.formula.api as smf
    out = []
    calm = W[W.label == "none"]
    for f in para:
        d = calm.dropna(subset=[f])
        if d.participant.nunique() < 3: continue
        try:
            m = smf.mixedlm(f"{f} ~ C(group) * C(task)", d, groups=d.participant).fit(reml=True, method="lbfgs")
            for term in m.params.index:
                if term in ("Intercept", "Group Var"): continue
                out.append(dict(model="calm windows: feature ~ group*task + (1|participant)", feature=f, term=term,
                                coef=m.params[term], p=m.pvalues[term]))
        except Exception:
            pass
    notif = W[(W.label == "internal") & (W.ext_type.isin(NOTIF_TYPES))]
    for f in para:
        d = notif.dropna(subset=[f])
        if d.participant.nunique() < 2: continue
        try:
            m = smf.mixedlm(f"{f} ~ C(ext_type) + C(duration) + C(task)", d, groups=d.participant).fit(reml=True, method="lbfgs")
            for term in m.params.index:
                if term in ("Intercept", "Group Var"): continue
                out.append(dict(model="internal notification windows: feature ~ type + duration + task + (1|participant)", feature=f, term=term,
                                coef=m.params[term], p=m.pvalues[term]))
        except Exception:
            pass
    return pd.DataFrame(out)


# ------------------------------------------------------------------ event-locked curves
def event_locked(P, out):
    bins = np.arange(-10, 31)
    curves = {}
    for meta, fr, ev in P:
        df, ev, _ = prep_participant(meta, fr, ev)
        dt = np.diff(df.t0)
        eff_fps = 1.0 / np.median(dt) if len(dt) > 0 and np.median(dt) > 0 else F.FPS
        df["speed"] = np.r_[0, np.hypot(np.diff(df.gx), np.diff(df.gy))] * eff_fps
        df["blinkflag"] = df.closed & ~df.closed.shift(1, fill_value=False)
        df["yawabs"] = df.yaw.abs()
        sec = np.floor(df.t0).astype(int)
        g = df.groupby(sec).agg(speed=("speed", "mean"), blink=("blinkflag", "sum"), au4=("au4", "mean"), yawabs=("yawabs", "mean"))
        starts = []
        for _, e in ev[ev.type.isin(["int_notif_start", "ext_start"]) & ev.subtype.isin(NOTIF_TYPES)].iterrows():
            starts.append(("internal:" + e.subtype, e.t0))
        for _, e in ev[ev.type == "ext_event_start"].iterrows():
            starts.append(("external:person_or_room", e.t0))
        for _, r in ev[(ev.type == "self_catch") | ((ev.type == "probe") & (ev.detail.isin(["external_env", "env", "yes"])))].iterrows():
            starts.append(("external:person_or_room", r.t0 - 7))
        for lab, t in starts:
            idx = np.floor(t).astype(int) + bins
            if idx.min() < 0 or idx.max() > g.index.max(): continue
            curves.setdefault(lab, []).append(g.reindex(idx)[["speed", "blink", "au4", "yawabs"]].values)
    if not curves: return
    titles = dict(speed="gaze speed (screens/s)", blink="blinks per second", au4="AU4 brow-lowerer proxy", yawabs="|head yaw| (deg)")
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    for k, (c, ax) in enumerate(zip(["speed", "blink", "au4", "yawabs"], axs.ravel())):
        for lab, arr in sorted(curves.items()):
            A = np.stack(arr)[:, :, k]; ax.plot(bins, np.nanmean(A, 0), label="%s (n=%d)" % (lab, len(A)),
                                                lw=2 if lab.startswith("external") else 1.2,
                                                ls="--" if lab.startswith("external") else "-")
        ax.axvline(0, c="k", lw=.8); ax.set_title(titles[c], fontsize=10); ax.set_xlabel("seconds from interruption onset")
    axs[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(out, "event_locked.png"), dpi=130); plt.close(fig)


# ------------------------------------------------------------------ performance
def performance(P):
    rows = []
    for meta, fr, ev in P:
        t0 = fr.t.min(); ev = ev.copy(); ev["t0"] = ev.t - t0
        act = activity_table(ev); act["t0"] = act.t - t0
        for _, e in ev[ev.type.isin(["int_notif_end", "ext_end"]) & ev.subtype.isin(NOTIF_TYPES)].iterrows():
            a = act[(act.t0 > e.t0) & ((act["keys"] + act["scrolls"] + act["clicks"]) > 0)]
            lag = (a.t0.iloc[0] - e.t0) if len(a) else np.nan
            rows.append(dict(participant=meta["participant"], category="internal_notification", subtype=e.subtype, duration=e.detail, resumption_lag_s=lag))
        for _, e in ev[ev.type == "ext_event_end"].iterrows():
            a = act[(act.t0 > e.t0) & ((act["keys"] + act["scrolls"] + act["clicks"]) > 0)]
            lag = (a.t0.iloc[0] - e.t0) if len(a) else np.nan
            rows.append(dict(participant=meta["participant"], category="external_environment", subtype=e.detail, duration="active", resumption_lag_s=lag))
    return pd.DataFrame(rows)


def save_live_model(W, para, path):
    import joblib
    imp = lambda: SimpleImputer(strategy='median')
    mk = lambda: make_pipeline(imp(), RandomForestClassifier(200, class_weight='balanced', min_samples_leaf=2, random_state=0, n_jobs=-1))
    d = W.dropna(subset=['label']); m = {'features': para}
    if d.label.nunique() >= 2:
        m['distraction'] = mk().fit(d[para].values, d.label.values)
    j = W[W.label == 'none']
    if j.task.nunique() >= 2:
        m['job'] = mk().fit(j[para].values, j.task.values)
    os.makedirs(os.path.dirname(path), exist_ok=True); joblib.dump(m, path); print('saved live model ->', path)


def main(data, out, save_model=None, fast=False):
    os.makedirs(out, exist_ok=True)
    P = load_all(data)
    if not P: raise SystemExit("no sessions found in " + data)
    synthetic = any(m.get("synthetic") for m, _, _ in P)
    print("participants:", len(P), "(synthetic)" if synthetic else "")
    W = build_windows(P); W.to_csv(os.path.join(out, "windows.csv"), index=False)
    print(W.label.value_counts().to_dict())
    R, para = classification(W, out); R.to_csv(os.path.join(out, "classification.csv"), index=False)
    M = pd.DataFrame() if fast else mixed_models(W, para); M.to_csv(os.path.join(out, "mixed_models.csv"), index=False)
    event_locked(P, out)
    if save_model: save_live_model(W, para, save_model)
    perf = performance(P); perf.to_csv(os.path.join(out, "resumption_lag.csv"), index=False)
    # report
    L = ["# Paragaze analysis report", "",
         "- **Internal interruptions:** On-screen notifications (`slack`, `email`, `phone`, `chat`)",
         "- **External interruptions:** Physical / real-world events (someone comes / environment interruption)", ""]
    if synthetic:
        L += ["> **SYNTHETIC DATA** - generated by simulate.py with *assumed* effects. This run only demonstrates that the pipeline works; "
              "none of the numbers below are findings.", ""]
    L += ["Participants: %d  |  windows: %d (%s)" % (len(P), len(W), ", ".join("%s=%d" % kv for kv in W.label.value_counts().items())), "",
          "## Leave-one-participant-out classification", "",
          R.round(3).to_markdown(index=False) if not R.empty else "(not enough data - need at least 2 participants with multiple classes)", ""]
    if not M.empty:
        s = M[M.p < .05].sort_values("p")
        L += ["## Mixed-effects models (p < .05)", "", s.round(4).head(25).to_markdown(index=False), ""]
    if not perf.empty:
        L += ["## Resumption lag (s) after interruptions", "",
              perf.groupby(["category", "subtype", "duration"]).resumption_lag_s.agg(["count", "mean", "std"]).round(2).to_markdown(), ""]
    L += ["Figures: event_locked.png, cm_*.png"]
    open(os.path.join(out, "results.md"), "w").write("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--save-model", default=None, help="write models/live_model.joblib for the live detector")
    ap.add_argument("--fast", action="store_true", help="skip mixed-effects models")
    a = ap.parse_args(); main(a.data, a.out, a.save_model, a.fast)
