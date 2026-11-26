# LumenLab — exhibition lighting design in the browser and in VR

LumenLab is a small research prototype for one question:

> **Does the way light is simulated change the way novices design lighting for an exhibition?**

It runs in any WebGL browser and in a VR headset through WebXR (Meta Quest Browser, Chrome + Link).
It comes with a study kit: an interaction logger in the app and a Python pipeline that turns logs into statistics and figures.

Author: Mayssae Belmiloudi (M2 Interactive Systems & AI, IMT Atlantique / ENIB) — personal project, November 2026.

## What you can do

| Feature | Details |
|---|---|
| Virtual gallery | 12 × 8 × 4 m room, 4 wall exhibits (oil painting, watercolour on paper, large canvas, textile) and 2 sculptures |
| Luminaires | Track spotlights: intensity in **candela**, colour temperature **2200–6500 K**, beam angle, edge softness, position on the track, aim target |
| 3 illumination models | **Direct** (local only) · **+ Shadows** (shadow maps) · **+ Indirect** (one bounce, virtual point lights placed where each beam hits the room) |
| Photometry | Live direct illuminance on every exhibit, `E = I·cos θ / d²` (lux), checked against conservation ranges (paper ≤ 50 lux, oil ≈ 150–200 lux, stone/metal ≤ 300 lux) |
| Study tasks | *Free design* and *Match reference*: the participant reproduces a reference lighting; the match score compares illuminance on all exhibits |
| Logging | Every selection, slider gesture, model change and task step, with timestamps, participant ID and condition; export as JSON |
| VR | Point at a luminaire with the controller, hold the trigger to slide it along the ceiling track, squeeze to switch illumination model |

## Run it

No build step. Serve the folder and open `index.html`:

```bash
python -m http.server 8000
# then open http://localhost:8000
```

WebXR needs HTTPS or `localhost`. For a Quest headset: host the folder on GitHub Pages and open the page in the Quest Browser, then press **Enter VR**.

## How the indirect model works

Real-time global illumination is expensive, so the third model uses an *instant radiosity* style approximation:

1. For each spotlight, cast `N` stratified rays inside the beam cone (golden-angle spiral).
2. Where a ray hits the floor, a wall or the ceiling, place a virtual point light (VPL) just in front of the surface.
3. Colour = light colour × surface albedo. Intensity = reflected flux of that ray sample / 2π (Lambertian hemisphere), where the beam flux is `Φ = I · 2π(1 − cos(θ/2))`.

With 12 VPLs it runs at headset frame rates and already produces wall glow and colour bleeding from the wooden floor, which is enough to test whether richer illumination changes design choices.

## Study kit (`analysis/`)

| File | Role |
|---|---|
| `STUDY_PROTOCOL.md` | Hypotheses, within-subjects design, Latin-square order, tasks, measures, questionnaires |
| `simulate_pilot.py` | Writes **synthetic** logs in the app's exact format, to test the pipeline before running real participants |
| `analyze.py` | Extracts trials, computes time / adjustments / match score, runs Friedman + Holm-corrected Wilcoxon tests with effect sizes, saves CSV, Markdown and figures |

```bash
cd analysis
pip install numpy pandas scipy matplotlib
python simulate_pilot.py --n 18 --out data/synthetic
python analyze.py data/synthetic --out results
```

`results/stats.md` and `results/figures/` currently hold the output on synthetic data. They demonstrate the pipeline and **are not findings**. Real logs from the app go in another folder and run through the same command.

## Limits and next steps

- One-bounce VPLs ignore occlusion of the indirect light (no VPL shadows) and glossy reflections.
- The match score uses illuminance at the centre of each exhibit, not the full luminance distribution; an image-based metric (e.g. SSIM on rendered views) would complement it.
- Next: a Unity (URP) version with baked and real-time GI as a fourth condition, and a pilot study with 6 participants.

## Stack

Three.js r128 · WebXR Device API · vanilla JS · Python (pandas, SciPy, Matplotlib)
