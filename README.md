# Motion Amplifier

Amplifies tiny (even sub-pixel) movements in a video so you can see them: machine vibration, a building swaying, a pipe resonating, breathing, a pulse in the neck.

## Setup

```
pip install numpy scipy opencv-python matplotlib
```

Optional but recommended: install **ffmpeg** and put it on your PATH. The tool will then write H.264 MP4s that play everywhere; without it, OpenCV's `mp4v` codec is used.

## Use

**GUI:** `python motion_amplify_gui.py` (keep both `.py` files in the same folder).

**Command line:**

```
python motion_amplify.py analyze input.mp4 --plot spectrum.png
python motion_amplify.py run input.mp4 out.mp4 --low 10 --high 14 --alpha 30 --speed 0.25 --compare
```

`python motion_amplify.py run -h` lists every option.

## Recommended workflow

1. **Film on a tripod.** Camera shake gets amplified along with everything else. Use good light (less sensor noise) and the highest frame rate you can.
2. **Analyse** to find the frequency of the motion. Then set the band about ±20% around the peak.
3. **Preview** a 3-second clip at reduced scale (0.5) to tune settings quickly.
4. **Render** the full video.

## Controls

| Control | What it does |
|---|---|
| **Method** | `phase` (default) amplifies motion with little noise and tolerates large factors. `linear` is the original Eulerian method; it is noisier but can also amplify colour changes. |
| **Alpha** | Amplification factor. Movement becomes about (1 + alpha)× larger. Try 10–50 for phase and 5–20 for linear. |
| **Low / High (Hz)** | Only motion in this frequency band is amplified. High must be below half the frame rate (e.g. under 15 Hz for 30 fps video). Set Low to 0 to amplify all slow motion. |
| **Filter order** | 1–4. Higher values give a sharper band edge but more ringing. |
| **Pyramid levels** | Number of spatial scales processed. 0 picks automatically. |
| **Sigma** (phase) | Spatial smoothing of the motion signal. Raise it to reduce shimmer; lower it for fine detail. |
| **Max phase shift** (phase) | Caps the amplified displacement per pixel. Set it to 2–3 if very high alpha produces ghosting or ringing. |
| **Cutoff wavelength** (linear) | Fine detail smaller than this gets reduced gain, which avoids artefacts. |
| **Colour amplification** (linear) | 0 = brightness only. Set it to 1 to also reveal colour change (e.g. use 0.8–1.5 Hz with alpha 50–100 for a pulse in a face). |
| **Speed** | Output playback speed. 0.25 = 4× slow motion. Every processed frame is kept, so this only changes the frame rate. |
| **Scale** | Downsizes before processing. 0.5 is about 4× faster. |
| **Start / End** | Time range in seconds. |
| **Drop warm-up** | The temporal filter needs a moment to settle. This drops the first N seconds of output. Around 2 / Low Hz works well. |
| **Side-by-side** | Writes the original and the magnified video next to each other. |

## Limits

* **Motion must be small to begin with.** Each method can only push an edge so far before it breaks up into ghosts and halos. In that case lower alpha or use Max phase shift.
* **Motion faster than half the frame rate can't be recovered.** For example, 50 Hz mains hum needs more than 100 fps footage (slow-mo phone modes work well).
* **Large motion in the scene** (people walking past) will produce artefacts in those areas.
* Processing is roughly real-time at 320×240 and slower for HD. Use Scale for quick iterations.

## Background

* Wu et al., *Eulerian Video Magnification for Revealing Subtle Changes in the World*, SIGGRAPH 2012
* Wadhwa et al., *Phase-Based Video Motion Processing*, SIGGRAPH 2013
* Wadhwa et al., *Riesz Pyramids for Fast Phase-Based Video Magnification*, ICCP 2014 (the method used for `phase` here)
