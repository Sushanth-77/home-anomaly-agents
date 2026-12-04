# Custom Footage Recording Protocol & Annotation Format

This document defines how custom home footage is recorded, split, stored, and annotated for HomeGuard evaluation.

---

## 1. Privacy & Storage Rules
- Store all raw videos under `data/videos/<camera_id>/` (git-ignored).
- **Never** commit video frames, clips, thumbnails, or identifiable faces to git.
- Do not upload real home footage to external cloud APIs unless explicitly testing opt-in cloud VLM verification on synthetic/staged clips.

---

## 2. Camera Setup & Recording Checklist
- **Mounts:** Fixed camera positions (gate, perimeter wall, garden, front/back doors). Do not move cameras between calibration and test recordings.
- **Format:** `.mp4` (H.264), ≥ 10 FPS native (HomeGuard downsamples to `target_fps: 5` on CPU).
- **Synchronisation:** Record UTC start timestamp for each clip (or use NTP-synced device clocks) so multi-camera clips align on the same timeline.
- **Calibration (normal-only) footage:**
  - Record uneventful normal activity across **both day and night** (`NightHours` window, e.g. `22:00`–`06:00`).
  - Include normal resident arrivals, deliveries, lighting changes, and empty scenes.
- **Evaluation (staged abnormal + soak) footage:**
  - **Soak test:** Multi-hour/multi-day uneventful footage to measure `FA/cam/day`.
  - **Staged incidents:** Loitering at gate, wall climbing, wrong-route entry, night presence, and multi-camera sequences (e.g. gate → wall → garden → door).
  - Staged abnormal clips are **for evaluation only** — never used to tune thresholds or train the normality model.

---

## 3. Time-Split & Threshold-Freeze Discipline
1. Split each camera's normal footage **chronologically** (never randomly):
   - First 70%: memory bank + contrastive head training/calibration.
   - Next 15%: normal validation split to fit `ScoreCalibrator` and freeze thresholds.
   - Final 15% + all staged abnormal clips: **held-out test set** (evaluated once).
2. Run `scripts/annotate_zones.py` on one frame per camera to generate normalised `[0, 1]` `zones` and `lines` in `configs/cameras.yaml`.

---

## 4. Ground-Truth Annotation Format (YAML / JSON)

Annotations are stored alongside evaluation clips (e.g. `data/annotations/session_01.yaml`) and loaded with `homeguard.eval.load_ground_truth()`. All timestamps **must be UTC-aware ISO-8601 strings** (`Z` or `+00:00`).

```yaml
events:
  - start: "2026-12-10T23:05:00Z"
    end: "2026-12-10T23:05:25Z"
    camera_id: "cam_front_door"
    label: "loitering"

  - start: "2026-12-10T23:05:30Z"
    end: "2026-12-10T23:05:45Z"
    camera_id: "cam_garden"
    label: "wall_climb"

incidents:
  - start: "2026-12-10T23:05:00Z"
    end: "2026-12-10T23:06:10Z"
    label: "staged_burglary"
```

- `events[].camera_id` is optional (`null` matches any camera).
- `incidents[].camera_id` is optional (`null` matches multi-camera incidents).
