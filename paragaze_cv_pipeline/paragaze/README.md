# ParaGaze Lab – webcam "paragaze" study of internal vs. external interruptions

Phase-1 deliverable: a running application of the idea (HCI project, based on Chen & Epps 2026, *The Eyes Show It*).

## What it does
* **CV pipeline** (`cv_pipeline.py`, `features.py`): 30 fps webcam -> MediaPipe FaceLandmarker (iris landmarks, eye-aspect-ratio blinks,
  head pose, blendshapes `eyeSquint` ~ AU7 and `browDown` ~ AU4) -> 5 s / 30 s window features (gaze dispersion/stability/on-task fraction/shift rate,
  blink rate/duration/inter-blink variability, AU7/AU4 level and onset speed, head-pose variance, off-screen glances, relative iris size),
  normalised per person against a 30 s neutral baseline. 5-point calibration maps iris offset + head pose to screen coordinates.
* **Experiment app** (`app.py` + `static/`): participant setup (Group A control / Group B interrupted, counter-balanced task order),
  calibration, baseline, **Task 1 reading+comprehension** (low load), **Task 2 multi-constraint trip planning** (higher load),
  **external interruptions** (Group B: team-chat toast, mail pop-up, phone-style alert with sound, chat ping; short non-blocking vs long blocking),
  **internal interruptions** (self-caught key F2 / button + randomised thought probes every 3-5 min), final load/emotion questionnaire
  (cognitive, perceptual, communicative, physical load + arousal/valence). Everything is time-stamped in one event log.
* **Researcher panel** (bottom-right of the page, F9 hides it): live camera with iris overlay, blink count, on-screen-gaze %, and - once a model is trained -
  live probabilities of *distraction type* and *job (task) type*.
* **Classification** (`analyze.py`): leave-one-participant-out logistic regression / random forest for
  (1) none vs internal vs external, (2) internal vs external, (3) external type (team-chat / mail / phone / ping), (4) job type (reading vs planning),
  each with paragaze-only, interaction-log-only and combined features. Also mixed-effects models, event-locked curves and resumption lag.

## Run
```
pip install -r requirements.txt
python app.py                  # webcam 0 -> open http://localhost:5000      (add --demo for 2.5-min tasks)
python app.py --source clip.mp4   # test with a video file
```
First start downloads `face_landmarker.task` (~4 MB) into `models/`. If you are offline, download it from
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task and put it in `models/`.
Without it the app falls back to a coarse OpenCV/scikit-image detector (demo quality only).
Data are written to `data/<participant>/{frames.csv, events.csv, meta.json}` (features only - raw video is never saved).

## Analyse
```
python simulate.py --n 24 --out data_sim            # SYNTHETIC participants, same format (pipeline test only!)
python analyze.py --data data_sim --out results_sim # or --data data for real sessions; --fast skips mixed models
python analyze.py --data data --out results --save-model models/live_model.joblib   # enables live predictions in the app
```
`results_sim/` contains a sample report from synthetic data. **Those numbers are not findings** - effects were assumed by the simulator.

## Edit the material
`static/content.js`: articles/questions and the planning rules. Use longer texts (about 8 min of reading) for the real study.

## Known limits
* Webcam iris size is only a coarse proxy for pupil size (exploratory). AU7/AU4 are blendshape proxies, not FACS-coded AUs.
* Needs steady front lighting, face roughly centred, no glasses glare; calibration drifts if the head moves a lot (re-calibrate between tasks if needed).
* Self-caught/probe labels give only approximate onset times for internal episodes (analysis uses the 5 s window ending ~3 s before the report).
