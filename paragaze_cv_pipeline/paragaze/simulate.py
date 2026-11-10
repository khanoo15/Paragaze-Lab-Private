"""
simulate.py - SYNTHETIC participants in exactly the same file format the real app writes.
Purpose: demonstrate/test the analysis + classifiers before real data exist.
Definitions:
  - internal: on-screen notifications (slack, email, phone, chat pop-ups inside the app)
  - external: physical / real-world events (someone comes to talk, head turns off-screen)
!! The effects below are ASSUMED; results obtained from this data are NOT scientific findings.
Usage: python simulate.py --n 24 --task-sec 240 --out data_sim
"""
import argparse, json, os
import numpy as np, pandas as pd

FPS = 30
NOTIF_TYPES = ["slack", "email", "phone", "chat"]       # on-screen notification types (internal)


def gen_participant(rng, pid, group, order, task_sec):
    ppl = dict(blink=rng.normal(0, 3), au7=rng.normal(0, .03), au4=rng.normal(0, .03),
               ear=rng.normal(.30, .02), hv=abs(rng.normal(1.5, .4)))
    events, plan = [], []     # plan: (t_start, t_end, kind, subtype)
    t = 0.0
    # --- calibration (5 targets x 2 s) then baseline 30 s
    calib_pts = [(.5, .5), (.1, .1), (.9, .1), (.1, .9), (.9, .9)]
    segs = []
    for (tx, ty) in calib_pts:
        segs.append(("calib", t, t + 2, tx, ty)); t += 2
    segs.append(("baseline", t, t + 30, .5, .5)); t += 30
    events.append((0.0, "session_start", "", ""))
    events.append((0.0, "phase", "calib", ""))
    events.append((10.0, "phase", "baseline", ""))
    task_seg = {}
    for task in order:
        segs.append((task, t, t + task_sec, np.nan, np.nan))
        events.append((t, "phase", task, "")); events.append((t, "task_start", task, ""))
        task_seg[task] = (t, t + task_sec)
        # external episodes (someone comes / room event - all participants)
        tt = t + 25
        while True:
            tt += rng.exponential(55)
            if tt > t + task_sec - 25: break
            dur_ext = rng.uniform(6, 11)
            plan.append((tt, tt + dur_ext, "external", "person_or_room"))
            events.append((tt, "ext_event_start", task, "person_or_room"))
            events.append((tt + dur_ext, "ext_event_end", task, "person_or_room"))
            tt += dur_ext + 15
        # internal episodes (on-screen notifications - group B)
        if group == "B":
            tt = t + 20
            while True:
                tt += rng.uniform(22, 40)
                if tt > t + task_sec - 30: break
                typ = NOTIF_TYPES[rng.integers(4)]
                long_ = rng.random() < .5
                d = 18 if long_ else 6
                if any(not (tt + d + 12 < a or tt > b + 12) for a, b, k, s in plan): continue
                plan.append((tt, tt + d, "internal", typ))
                events.append((tt, "int_notif_start", typ, "long" if long_ else "short"))
                events.append((tt + d, "int_notif_end", typ, "long" if long_ else "short"))
                tt += d
        t += task_sec
        events.append((t, "task_end", task, ""))
    total = t
    # ---- frame loop
    n = int(total * FPS)
    ts = np.arange(n) / FPS
    state = np.full(n, "on", dtype=object); sub = np.full(n, "", dtype=object)
    task_of = np.full(n, "", dtype=object); phase = np.full(n, "other", dtype=object)
    tx = np.full(n, np.nan); ty = np.full(n, np.nan)
    for ph, a, b, x, y in segs:
        m = (ts >= a) & (ts < b); phase[m] = ph; tx[m] = x; ty[m] = y
        if ph in ("reading", "planning"): task_of[m] = ph
    for a, b, k, s in plan:
        m = (ts >= a) & (ts < b); state[m] = k; sub[m] = s
        if k in ("internal", "external"):                    # 8 s recovery after return
            m2 = (ts >= b) & (ts < b + 8); state[m2] = "recover"
    gx = np.full(n, .5); gy = np.full(n, .5); yaw = np.zeros(n); pitch = np.zeros(n); roll = np.zeros(n)
    ear = np.zeros(n); au7 = np.zeros(n); au4 = np.zeros(n); iris = np.zeros(n)
    blink_left, cur = 0, (.5, .5)
    next_fix = 0.0
    for i in range(n):
        s, task, ph = state[i], task_of[i], phase[i]
        if ph == "calib":
            cur = (tx[i], ty[i]); gx[i], gy[i] = cur[0] + rng.normal(0, .01), cur[1] + rng.normal(0, .01)
            rate, a7, a4, hv, shift = 15, .15, .1, ppl["hv"] * .5, 0
        elif ph == "baseline":
            gx[i], gy[i] = .5 + rng.normal(0, .015), .5 + rng.normal(0, .015)
            rate, a7, a4, hv, shift = 16, .12, .08, ppl["hv"] * .5, 0
        else:
            read = task == "reading"
            rate = 15 if read else 10
            a7, a4 = (.15, .10) if read else (.25, .32)
            hv = ppl["hv"]; shift = .05 if read else .13
            fixdur = rng.exponential(.28 if read else .35)
            tgt = None
            if s == "external":                               # person comes / room event: turn head off-screen
                rate, a7, a4, shift, fixdur = rate * 1.3, a7 * .8, a4 * .8, .18, .6
                tgt = (1.35, .4)
                yaw[i] += 32; pitch[i] += 8; hv = hv * 3.5
            elif s == "internal":                             # on-screen notification pop-up
                shift, fixdur = .03, 1.0
                if sub[i] == "slack":    tgt, rate = (.88, .88), rate * 1.1
                elif sub[i] == "email":  tgt, rate, a4 = (.5, .45), rate * .8, a4 + .12
                elif sub[i] == "phone":  tgt, rate, hv = (.5, .10), rate * 1.3, hv * 2.0
                elif sub[i] == "chat":   tgt, rate = (.12, .9), rate * 1.5
            elif s == "recover":
                rate, a4, shift = rate * 1.5, a4 + .08, shift * .6
            if ts[i] >= next_fix:
                next_fix = ts[i] + fixdur
                base = tgt if tgt else (.5, .5)
                if tgt is None and read:                       # reading: scan lines left-right
                    base = (np.clip(cur[0] + rng.normal(.04, .05) if cur[0] < .8 else .15, .1, .9),
                            np.clip(cur[1] + (.03 if cur[0] >= .8 else 0), .15, .85))
                    cur = base
                else:
                    cur = (np.clip(base[0] + rng.normal(0, shift * 1.5), -.2, 1.5), np.clip(base[1] + rng.normal(0, shift * 1.5), -.2, 1.5))
            gx[i], gy[i] = cur[0] + rng.normal(0, .008), cur[1] + rng.normal(0, .008)
        yaw[i] += rng.normal(0, hv); pitch[i] += rng.normal(0, hv * .7); roll[i] = rng.normal(0, hv * .4)
        # blinks
        if blink_left == 0 and rng.random() < max(rate + ppl["blink"], 2) / 60 / FPS:
            blink_left = rng.integers(3, 9)
        if blink_left > 0:
            ear[i] = .08; blink_left -= 1
        else:
            ear[i] = ppl["ear"] + rng.normal(0, .008)
        au7[i] = max(0, a7 + ppl["au7"] + rng.normal(0, .02)); au4[i] = max(0, a4 + ppl["au4"] + rng.normal(0, .02))
        iris[i] = .42 + rng.normal(0, .01) + (.015 if task == "planning" else 0)
    df = pd.DataFrame(dict(t=1.7e9 + ts, face=1, ear_l=ear, ear_r=ear, ear=ear,
                           iris_x=(gx - .5) * .22 + rng.normal(0, .004, n) - yaw * .002,
                           iris_y=(gy - .5) * .14 + rng.normal(0, .004, n) - pitch * .0015,
                           yaw=yaw, pitch=pitch, roll=roll, iris_ratio=iris, au7=au7, au4=au4,
                           phase=phase, tx=tx, ty=ty))
    # sprinkle tracking dropouts
    drop = rng.random(n) < .002
    df.loc[drop, ["face"]] = 0
    # activity log (1 Hz): fewer keys during interruptions
    act = []
    for sec in range(int(total)):
        i = sec * FPS + 15
        s, task = state[i], task_of[i]
        if task == "":
            continue
        k = rng.poisson(0.2 if task == "reading" else 1.8) if s in ("on", "recover") else rng.poisson(.05)
        sc = rng.poisson(1.2 if task == "reading" else .3) if s in ("on", "recover") else rng.poisson(.05)
        mv = rng.poisson(5) if s in ("on", "recover") else rng.poisson(1 if s == "external" else 4)
        act.append((1.7e9 + sec, "activity", task, json.dumps(dict(keys=int(k), scrolls=int(sc), moves=int(mv), clicks=int(rng.poisson(.2))))))
    ev = pd.DataFrame([(1.7e9 + a, b, c, d) for a, b, c, d in events] + act, columns=["t", "type", "subtype", "detail"]).sort_values("t")
    meta = dict(participant=pid, group=group, task_order=order, backend="simulated", synthetic=True, task_sec=task_sec)
    return df, ev, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--task-sec", type=int, default=360)
    ap.add_argument("--out", default="data_sim"); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for i in range(a.n):
        pid = "S%02d" % (i + 1)
        group = "A" if i % 2 == 0 else "B"
        order = ["reading", "planning"] if (i // 2) % 2 == 0 else ["planning", "reading"]
        df, ev, meta = gen_participant(rng, pid, group, order, a.task_sec)
        d = os.path.join(a.out, pid); os.makedirs(d, exist_ok=True)
        df.to_csv(os.path.join(d, "frames.csv"), index=False); ev.to_csv(os.path.join(d, "events.csv"), index=False)
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        print(pid, group, order, len(df), "frames")
