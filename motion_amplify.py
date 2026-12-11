#!/usr/bin/env python3
"""
motion_amplify.py - Video motion magnification (amplifies tiny, sub-pixel movements).

Two methods are implemented, both from MIT CSAIL's published research:

  phase   Phase-based magnification using a Riesz pyramid
          (Wadhwa, Rubinstein, Durand, Freeman - "Riesz Pyramids for Fast
          Phase-Based Video Magnification", ICCP 2014).
          Best for motion: much less noise amplification, supports larger
          amplification factors. Works on brightness only, keeps colour.

  linear  Linear Eulerian Video Magnification
          (Wu, Rubinstein, Shih, Guttag, Durand, Freeman - "Eulerian Video
          Magnification for Revealing Subtle Changes in the World", SIGGRAPH 2012).
          Simpler and faster; also amplifies colour changes (e.g. pulse in a face),
          but amplifies noise and breaks down at large factors.

How it works (both methods):
  1. Each frame is split into spatial frequency bands (a Laplacian pyramid).
  2. Each pixel in each band is treated as a signal over time and passed through
     a temporal band-pass filter, keeping only changes in the frequency range you
     choose (e.g. a 12 Hz vibration).
  3. That filtered signal - intensity for 'linear', local phase (i.e. position)
     for 'phase' - is multiplied by the amplification factor and added back.
  4. The bands are recombined into the output frame.

Everything streams frame by frame (causal IIR filters), so long or
high-resolution videos don't need to fit in memory.

Requirements:  pip install numpy scipy opencv-python
Optional:      ffmpeg on PATH (better H.264 output), matplotlib (spectrum plot)

Examples:
  # Find which frequencies are present first
  python motion_amplify.py analyze input.mp4

  # Amplify 2-8 Hz motion 20x, phase method, play back at quarter speed
  python motion_amplify.py run input.mp4 out.mp4 --low 2 --high 8 --alpha 20 --speed 0.25

  # Side-by-side comparison, half resolution, first 5 seconds only
  python motion_amplify.py run input.mp4 out.mp4 --low 10 --high 14 --alpha 30 \
         --scale 0.5 --end 5 --compare
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np
from scipy import signal

EPS = 1e-6


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass
class Settings:
    method: str = "phase"          # "phase" or "linear"
    alpha: float = 20.0            # amplification factor
    low: float = 0.5               # temporal pass-band low edge, Hz (0 = low-pass)
    high: float = 3.0              # temporal pass-band high edge, Hz
    order: int = 2                 # Butterworth filter order (higher = sharper band)
    levels: int = 0                # pyramid levels (0 = automatic)
    sigma: float = 2.0             # phase: spatial smoothing of phase signal (px per level)
    lambda_c: float = 16.0         # linear: cutoff wavelength (px); finer detail gets less gain
    chroma: float = 0.0            # linear: colour amplification relative to brightness (0..1)
    phase_clip: float = 0.0        # phase: max amplified phase shift in radians (0 = off)
    scale: float = 1.0             # resize factor before processing (0.5 = half size, 4x faster)
    start: float = 0.0             # start time in seconds
    end: float = 0.0               # end time in seconds (0 = to the end)
    speed: float = 1.0             # output playback speed (0.25 = 4x slow motion)
    out_fps: float = 0.0           # explicit output fps (overrides speed)
    in_fps: float = 0.0            # override input fps if the file reports it wrongly
    compare: bool = False          # write original | magnified side by side
    skip_warmup: float = 0.0       # drop first N seconds of output while filters settle
    crf: int = 18                  # H.264 quality when ffmpeg is used (lower = better)


# --------------------------------------------------------------------------- #
# Pyramids
# --------------------------------------------------------------------------- #
def auto_levels(h: int, w: int, min_size: int = 16, max_levels: int = 8) -> int:
    n = 0
    while min(h, w) / (2 ** (n + 1)) >= min_size and n < max_levels:
        n += 1
    return max(n, 1)


def build_laplacian(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """Laplacian pyramid: `levels` band-pass images (finest first) + low-pass residual."""
    pyr = []
    cur = img
    for _ in range(levels):
        down = cv2.pyrDown(cur)
        up = cv2.pyrUp(down, dstsize=(cur.shape[1], cur.shape[0]))
        pyr.append(cur - up)
        cur = down
    pyr.append(cur)
    return pyr


def collapse_laplacian(pyr: list[np.ndarray]) -> np.ndarray:
    cur = pyr[-1]
    for band in reversed(pyr[:-1]):
        cur = cv2.pyrUp(cur, dstsize=(band.shape[1], band.shape[0])) + band
    return cur


# --------------------------------------------------------------------------- #
# Streaming temporal band-pass filter (vectorised over every pixel)
# --------------------------------------------------------------------------- #
def design_filter(low: float, high: float, fs: float, order: int) -> np.ndarray:
    nyq = fs / 2.0
    if high <= 0:
        raise ValueError("High frequency must be > 0 Hz.")
    if high >= nyq:
        raise ValueError(
            f"High frequency {high} Hz must be below half the frame rate "
            f"({nyq:.2f} Hz for {fs:.2f} fps). Motion faster than that can't be "
            f"captured by this video (it aliases).")
    if low > 0 and low >= high:
        raise ValueError("Low frequency must be below high frequency.")
    if low > 0:
        return signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.butter(order, high, btype="lowpass", fs=fs, output="sos")


class StreamingSOS:
    """Second-order-sections IIR filter, one sample (= one frame) at a time."""

    def __init__(self, sos: np.ndarray, shape: tuple[int, ...]):
        self.sos = sos.astype(np.float64)
        self.z = np.zeros((len(sos), 2) + tuple(shape), dtype=np.float32)

    def step(self, x: np.ndarray) -> np.ndarray:
        for i, (b0, b1, b2, _a0, a1, a2) in enumerate(self.sos):
            z1, z2 = self.z[i, 0], self.z[i, 1]
            y = b0 * x + z1
            self.z[i, 0] = b1 * x - a1 * y + z2
            self.z[i, 1] = b2 * x - a2 * y
            x = y
        return x.astype(np.float32, copy=False)


# --------------------------------------------------------------------------- #
# Linear Eulerian magnification
# --------------------------------------------------------------------------- #
class LinearMagnifier:
    def __init__(self, shape_hw, fs, cfg: Settings, levels: int):
        self.cfg = cfg
        self.levels = levels
        self.sos = design_filter(cfg.low, cfg.high, fs, cfg.order)
        self.ref = {}
        self.filters = {}
        # Per-level gain, attenuated for fine levels where linear magnification breaks down.
        # Band k of a Laplacian pyramid has a representative wavelength of ~2^(k+2) px.
        # From Wu et al.: (1 + alpha) * delta < lambda / 8; with delta set by lambda_c.
        self.gains = []
        for k in range(levels):
            lam = 2.0 ** (k + 2)
            g = (lam * (1 + cfg.alpha) / max(cfg.lambda_c, EPS) - 1) * 2  # x2 as in MIT code
            self.gains.append(float(np.clip(g, 0, cfg.alpha)))

    def __call__(self, ycc: np.ndarray) -> np.ndarray:
        out = ycc.copy()
        factors = [1.0, self.cfg.chroma, self.cfg.chroma]
        for c, f in enumerate(factors):
            if f <= 0:
                continue
            pyr = build_laplacian(ycc[..., c], self.levels)
            if c not in self.ref:
                self.ref[c] = pyr
                self.filters[c] = [StreamingSOS(self.sos, b.shape) for b in pyr[:-1]]
            amp = []
            for k in range(self.levels):
                band = self.filters[c][k].step(pyr[k] - self.ref[c][k])
                amp.append(band * (self.gains[k] * f))
            amp.append(np.zeros_like(pyr[-1]))
            out[..., c] += collapse_laplacian(amp)
        return out


# --------------------------------------------------------------------------- #
# Phase-based magnification (Riesz pyramid)
# --------------------------------------------------------------------------- #
# 3-tap Riesz transform approximation from Wadhwa et al. 2014
_RX = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, -0.5], [0.0, 0.0, 0.0]], np.float32)
_RY = _RX.T.copy()


def riesz(band: np.ndarray):
    r1 = cv2.filter2D(band, -1, _RX, borderType=cv2.BORDER_REFLECT)
    r2 = cv2.filter2D(band, -1, _RY, borderType=cv2.BORDER_REFLECT)
    return r1, r2


class PhaseMagnifier:
    def __init__(self, shape_hw, fs, cfg: Settings, levels: int):
        self.cfg = cfg
        self.levels = levels
        self.sos = design_filter(cfg.low, cfg.high, fs, cfg.order)
        self.prev = None
        self.phase_cos = None
        self.phase_sin = None
        self.f_cos = None
        self.f_sin = None

    def __call__(self, ycc: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        y = ycc[..., 0]
        pyr = build_laplacian(y, self.levels)
        cur = [(b,) + riesz(b) for b in pyr[:-1]]

        if self.prev is None:
            self.prev = cur
            self.phase_cos = [np.zeros_like(b) for b in pyr[:-1]]
            self.phase_sin = [np.zeros_like(b) for b in pyr[:-1]]
            self.f_cos = [StreamingSOS(self.sos, b.shape) for b in pyr[:-1]]
            self.f_sin = [StreamingSOS(self.sos, b.shape) for b in pyr[:-1]]

        new_bands = []
        for k in range(self.levels):
            I, X, Y = cur[k]
            pI, pX, pY = self.prev[k]

            # Quaternionic phase difference between this frame and the previous one
            q_r = I * pI + X * pX + Y * pY
            q_x = -I * pX + pI * X
            q_y = -I * pY + pI * Y
            q_amp = np.sqrt(q_r * q_r + q_x * q_x + q_y * q_y) + EPS
            dphi = np.arccos(np.clip(q_r / q_amp, -1.0, 1.0))
            orient = np.sqrt(q_x * q_x + q_y * q_y) + EPS
            self.phase_cos[k] += dphi * (q_x / orient)
            self.phase_sin[k] += dphi * (q_y / orient)
            amplitude = np.sqrt(q_amp)

            # Temporal band-pass of accumulated phase
            pc = self.f_cos[k].step(self.phase_cos[k])
            ps = self.f_sin[k].step(self.phase_sin[k])

            # Amplitude-weighted spatial smoothing (reduces noise in flat areas)
            if cfg.sigma > 0:
                den = cv2.GaussianBlur(amplitude, (0, 0), cfg.sigma) + EPS
                pc = cv2.GaussianBlur(pc * amplitude, (0, 0), cfg.sigma) / den
                ps = cv2.GaussianBlur(ps * amplitude, (0, 0), cfg.sigma) / den

            pc = pc * cfg.alpha
            ps = ps * cfg.alpha

            # Phase shift the coefficient and keep its real part
            mag = np.sqrt(pc * pc + ps * ps) + EPS
            if cfg.phase_clip > 0:
                lim = np.minimum(mag, cfg.phase_clip) / mag
                pc, ps, mag = pc * lim, ps * lim, np.minimum(mag, cfg.phase_clip)
            s = np.sin(mag) / mag
            new_bands.append(I * np.cos(mag) - X * (pc * s) - Y * (ps * s))

        self.prev = cur
        new_bands.append(pyr[-1])
        out = ycc.copy()
        out[..., 0] = collapse_laplacian(new_bands)
        return out


# --------------------------------------------------------------------------- #
# Video I/O
# --------------------------------------------------------------------------- #
class VideoWriter:
    """Writes H.264 through ffmpeg if available, otherwise OpenCV's mp4v."""

    def __init__(self, path: str, w: int, h: int, fps: float, crf: int = 18):
        self.ff = None
        self.cv = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [ffmpeg, "-y", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps:.6f}", "-i", "-",
                   "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
            self.ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self.cv.isOpened():
                raise RuntimeError(f"Could not open output video {path}")

    def write(self, frame_bgr: np.ndarray):
        if self.ff:
            self.ff.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        else:
            self.cv.write(frame_bgr)

    def close(self):
        if self.ff:
            self.ff.stdin.close()
            self.ff.wait()
        elif self.cv:
            self.cv.release()


def open_video(path: str, cfg: Settings):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = cfg.in_fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(round(w0 * cfg.scale)) // 2 * 2   # even sizes for H.264
    h = int(round(h0 * cfg.scale)) // 2 * 2
    return cap, fps, n, w, h


def _label(img, text):
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Main processing
# --------------------------------------------------------------------------- #
def magnify_video(input_path: str, output_path: str, cfg: Settings,
                  progress: Optional[Callable[[int, int, float], None]] = None,
                  cancel: Optional[Callable[[], bool]] = None,
                  log: Callable[[str], None] = print) -> dict:
    cap, fps, n_total, w, h = open_video(input_path, cfg)
    first = int(round(cfg.start * fps))
    last = int(round(cfg.end * fps)) if cfg.end > 0 else (n_total if n_total > 0 else 10 ** 9)
    if n_total > 0:
        last = min(last, n_total)
    n_frames = max(last - first, 0)

    levels = cfg.levels or auto_levels(h, w)
    levels = min(levels, auto_levels(h, w, min_size=4, max_levels=12))
    Mag = PhaseMagnifier if cfg.method == "phase" else LinearMagnifier
    mag = Mag((h, w), fps, cfg, levels)

    out_fps = cfg.out_fps or fps * cfg.speed
    out_w = w * 2 if cfg.compare else w
    writer = VideoWriter(output_path, out_w, h, out_fps, cfg.crf)
    warm = int(round(cfg.skip_warmup * fps))

    log(f"Input: {input_path}  ({fps:.2f} fps, {n_total or '?'} frames)")
    log(f"Processing {w}x{h}, frames {first}-{last}, method={cfg.method}, "
        f"alpha={cfg.alpha}, band={cfg.low}-{cfg.high} Hz, levels={levels}")
    log(f"Output: {output_path}  ({out_w}x{h} @ {out_fps:.2f} fps, "
        f"{out_fps / fps:.3g}x speed)")

    # Skip to start
    if first > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != first:  # seeking unsupported
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for _ in range(first):
                cap.grab()

    t0 = time.time()
    i = 0
    try:
        while first + i < last:
            if cancel and cancel():
                log("Cancelled.")
                break
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != w or frame.shape[0] != h:
                interp = cv2.INTER_AREA if cfg.scale < 1 else cv2.INTER_LINEAR
                frame = cv2.resize(frame, (w, h), interpolation=interp)
            ycc = cv2.cvtColor(frame.astype(np.float32) / 255.0, cv2.COLOR_BGR2YCrCb)
            res = mag(ycc)
            res = cv2.cvtColor(res, cv2.COLOR_YCrCb2BGR)
            res = np.clip(res * 255.0 + 0.5, 0, 255).astype(np.uint8)

            if i >= warm:
                if cfg.compare:
                    a = frame.copy()
                    _label(a, "Original")
                    _label(res, f"Magnified x{cfg.alpha:g}  {cfg.low:g}-{cfg.high:g} Hz")
                    res = np.hstack([a, res])
                writer.write(res)
            i += 1
            if progress:
                progress(i, n_frames, time.time() - t0)
    finally:
        cap.release()
        writer.close()

    dt = time.time() - t0
    log(f"Done: {i} frames in {dt:.1f}s ({i / max(dt, 1e-9):.1f} fps)")
    return {"frames": i, "seconds": dt, "out_fps": out_fps, "levels": levels}


# --------------------------------------------------------------------------- #
# Frequency analysis - helps choose --low/--high
# --------------------------------------------------------------------------- #
def analyze_frequencies(path: str, cfg: Settings, max_seconds: float = 20.0,
                        work_width: int = 160, log: Callable[[str], None] = print):
    """Estimate which temporal frequencies are present (average spectrum of
    brightness changes at edges, where motion shows up)."""
    cap, fps, n_total, w, h = open_video(path, cfg)
    first = int(round(cfg.start * fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    limit = int(max_seconds * fps)
    if cfg.end > 0:
        limit = min(limit, int((cfg.end - cfg.start) * fps))
    ww = min(work_width, w)
    hh = max(int(round(h * ww / w)), 8)
    frames = []
    while len(frames) < limit:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        frames.append(cv2.resize(g, (ww, hh), interpolation=cv2.INTER_AREA))
    cap.release()
    if len(frames) < 16:
        raise RuntimeError("Need at least 16 frames to analyse.")
    v = np.stack(frames)                                   # T x H x W
    # Weight pixels by spatial gradient - flat areas show no motion
    grad = np.mean([cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))
                    for f in frames[::max(len(frames) // 8, 1)]], axis=0)
    wts = grad / (grad.sum() + EPS)
    v = signal.detrend(v, axis=0)
    win = np.hanning(len(v))[:, None, None]
    spec = np.abs(np.fft.rfft(v * win, axis=0)) ** 2
    power = (spec * wts[None]).sum(axis=(1, 2))
    freqs = np.fft.rfftfreq(len(v), 1.0 / fps)
    mask = freqs > max(2.0 * fps / len(v), 0.2)            # ignore DC / very slow drift
    f, p = freqs[mask], power[mask]
    peaks, _ = signal.find_peaks(p, distance=max(len(p) // 50, 1))
    top = peaks[np.argsort(p[peaks])[::-1][:6]] if len(peaks) else np.argsort(p)[::-1][:6]
    log(f"Analysed {len(v)} frames at {fps:.2f} fps (max detectable frequency {fps / 2:.2f} Hz)")
    log("Strongest frequencies (Hz -> relative strength):")
    pmax = p[top].max() if len(top) else 1
    for k in top:
        lo, hi = f[k] * 0.8, min(f[k] * 1.2, fps / 2 * 0.98)
        log(f"  {f[k]:7.2f} Hz   {p[k] / pmax:5.2f}   suggested band: --low {lo:.2f} --high {hi:.2f}")
    return f, p, [float(f[k]) for k in top]


def save_spectrum_plot(f, p, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.semilogy(f, p, lw=1.2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Motion energy")
    ax.set_title("Temporal frequency content")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_common(p):
    p.add_argument("--start", type=float, default=0.0, help="start time (s)")
    p.add_argument("--end", type=float, default=0.0, help="end time (s), 0 = whole video")
    p.add_argument("--scale", type=float, default=1.0, help="resize factor before processing")
    p.add_argument("--in-fps", type=float, default=0.0, help="override input frame rate")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Video motion magnification",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("Examples:")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="magnify a video")
    r.add_argument("input")
    r.add_argument("output")
    d = Settings()
    r.add_argument("--method", choices=["phase", "linear"], default=d.method)
    r.add_argument("--alpha", type=float, default=d.alpha, help="amplification factor")
    r.add_argument("--low", type=float, default=d.low, help="low cutoff Hz (0 = low-pass)")
    r.add_argument("--high", type=float, default=d.high, help="high cutoff Hz")
    r.add_argument("--order", type=int, default=d.order, help="Butterworth order (1-4)")
    r.add_argument("--levels", type=int, default=d.levels, help="pyramid levels, 0 = auto")
    r.add_argument("--sigma", type=float, default=d.sigma, help="[phase] phase smoothing")
    r.add_argument("--phase-clip", type=float, default=d.phase_clip,
                   help="[phase] cap amplified phase (radians, e.g. 3) to limit artefacts")
    r.add_argument("--lambda-c", type=float, default=d.lambda_c,
                   help="[linear] cutoff wavelength in px")
    r.add_argument("--chroma", type=float, default=d.chroma,
                   help="[linear] colour amplification 0..1 (e.g. 1 for pulse/colour change)")
    r.add_argument("--speed", type=float, default=d.speed,
                   help="output playback speed (0.25 = 4x slower)")
    r.add_argument("--out-fps", type=float, default=0.0, help="explicit output fps")
    r.add_argument("--compare", action="store_true", help="side-by-side with original")
    r.add_argument("--skip-warmup", type=float, default=0.0,
                   help="drop first N seconds while the filter settles")
    r.add_argument("--crf", type=int, default=d.crf, help="H.264 quality (ffmpeg only)")
    _add_common(r)

    a = sub.add_parser("analyze", help="find dominant motion frequencies")
    a.add_argument("input")
    a.add_argument("--seconds", type=float, default=20.0, help="how much video to analyse")
    a.add_argument("--plot", default="", help="save spectrum plot PNG here")
    _add_common(a)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "run":
            cfg = Settings(method=args.method, alpha=args.alpha, low=args.low, high=args.high,
                           order=args.order, levels=args.levels, sigma=args.sigma,
                           lambda_c=args.lambda_c, chroma=args.chroma,
                           phase_clip=args.phase_clip, scale=args.scale, start=args.start,
                           end=args.end, speed=args.speed, out_fps=args.out_fps,
                           in_fps=args.in_fps, compare=args.compare,
                           skip_warmup=args.skip_warmup, crf=args.crf)

            def prog(i, n, dt):
                if i % 10 == 0 or i == n:
                    rate = i / max(dt, 1e-9)
                    eta = (n - i) / rate if n and rate else 0
                    pct = f"{100 * i / n:5.1f}%" if n else ""
                    sys.stdout.write(f"\r  frame {i}/{n or '?'} {pct}  {rate:5.1f} fps  ETA {eta:5.0f}s ")
                    sys.stdout.flush()
            magnify_video(args.input, args.output, cfg, progress=prog,
                          log=lambda s: print("\n" + s if s.startswith("Done") else s))
        else:
            cfg = Settings(scale=args.scale, start=args.start, end=args.end, in_fps=args.in_fps)
            f, p, _ = analyze_frequencies(args.input, cfg, args.seconds)
            if args.plot:
                save_spectrum_plot(f, p, args.plot)
                print(f"Spectrum plot saved to {args.plot}")
    except (ValueError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
