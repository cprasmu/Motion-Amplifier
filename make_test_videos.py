#!/usr/bin/env python3
"""
make_test_videos.py - generate synthetic test clips for motion_amplify.py

Every clip has a static, textured background (should stay still after
magnification) plus objects that move by a known, sub-pixel amount at a
known frequency. Motion is rendered at 4x resolution and downsampled, so the
sub-pixel movement is physically correct, not rounded to whole pixels.

Usage:  python make_test_videos.py [output_folder]
Needs:  numpy, opencv-python  (ffmpeg on PATH gives near-lossless H.264;
        otherwise files are written with OpenCV's mp4v codec)
"""

import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

SS = 4  # supersampling factor
W, H = 640, 360
RNG = np.random.default_rng(1)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class Writer:
    def __init__(self, path, fps, w=W, h=H):
        ff = shutil.which("ffmpeg")
        self.p = self.cv = None
        if ff:
            self.p = subprocess.Popen(
                [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                 "-crf", "8", "-preset", "slow", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, f):
        if self.p:
            self.p.stdin.write(np.ascontiguousarray(f).tobytes())
        else:
            self.cv.write(f)

    def close(self):
        if self.p:
            self.p.stdin.close()
            self.p.wait()
        else:
            self.cv.release()


def texture(h, w, scale, lo=0.0, hi=1.0, seed=None):
    rng = np.random.default_rng(seed) if seed is not None else RNG
    t = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), scale)
    t = (t - t.min()) / (t.max() - t.min() + 1e-9)
    return lo + (hi - lo) * t


def colorize(gray, bgr):
    return np.dstack([gray * c for c in bgr]).astype(np.float32)


def background(seed=0):
    """Static textured wall + floor at supersampled size."""
    h, w = H * SS, W * SS
    wall = texture(h, w, 6 * SS, 0.45, 0.75, seed)
    # brick lines
    for y in range(0, h, 30 * SS):
        wall[y:y + SS, :] *= 0.6
        off = (y // (30 * SS)) % 2 * 30 * SS
        for x in range(off, w, 60 * SS):
            wall[y:y + 30 * SS, x:x + SS] *= 0.6
    bg = colorize(wall, (0.75, 0.82, 0.95))
    floor_y = int(h * 0.82)
    bg[floor_y:] = colorize(texture(h - floor_y, w, 3 * SS, 0.25, 0.4, seed + 1), (0.8, 0.8, 0.8))
    return bg


def shift(img, dx, dy):
    """Sub-pixel translate (dx, dy in OUTPUT pixels)."""
    M = np.float32([[1, 0, dx * SS], [0, 1, dy * SS]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def composite(base, layer, mask):
    m = mask[..., None]
    return base * (1 - m) + layer * m


def finish(frame_ss, noise=0.0):
    f = cv2.resize(frame_ss, (W, H), interpolation=cv2.INTER_AREA)
    if noise:
        f = f + RNG.normal(0, noise / 255.0, f.shape).astype(np.float32)
    return np.clip(f * 255 + 0.5, 0, 255).astype(np.uint8)


def label(img, text, x, y, size=0.5):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (30, 30, 30), 1, cv2.LINE_AA)


def make_object(kind, cx, cy, r, color, seed):
    """Textured object layer + soft mask at supersampled size."""
    h, w = H * SS, W * SS
    mask = np.zeros((h, w), np.float32)
    c, rr = (cx * SS, cy * SS), r * SS
    if kind == "disc":
        cv2.circle(mask, c, rr, 1.0, -1, cv2.LINE_AA)
    elif kind == "square":
        cv2.rectangle(mask, (c[0] - rr, c[1] - rr), (c[0] + rr, c[1] + rr), 1.0, -1)
    elif kind == "triangle":
        pts = np.array([[c[0], c[1] - rr], [c[0] - rr, c[1] + rr], [c[0] + rr, c[1] + rr]])
        cv2.fillPoly(mask, [pts], 1.0, cv2.LINE_AA)
    tex = colorize(texture(h, w, 2 * SS, 0.5, 1.0, seed), color)
    # dark outline for a crisp edge
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3 * SS, 3 * SS), np.uint8))
    tex *= (1 - 0.7 * np.clip(edge, 0, 1))[..., None]
    return tex, mask


# --------------------------------------------------------------------------- #
# scenes
# --------------------------------------------------------------------------- #
def scene_three_objects(path, fps=30, secs=8, noise=0.0, distractor=False):
    """Three objects at 2, 5, 9 Hz; everything else static."""
    bg = background(0)
    objs = [
        # kind, cx, cy, r, colour, freq Hz, amplitude px, direction
        ("disc", 140, 170, 55, (0.3, 0.5, 0.95), 2.0, 0.25, (1, 0)),
        ("square", 320, 170, 50, (0.4, 0.85, 0.4), 5.0, 0.20, (0, 1)),
        ("triangle", 500, 170, 60, (0.9, 0.5, 0.4), 9.0, 0.30, (0.707, 0.707)),
    ]
    layers = [make_object(k, x, y, r, c, 10 + i) + (f, a, d)
              for i, (k, x, y, r, c, f, a, d) in enumerate(objs)]
    ball = make_object("disc", 0, 300, 18, (0.2, 0.2, 0.2), 99) if distractor else None
    w = Writer(path, fps)
    for i in range(int(secs * fps)):
        t = i / fps
        fr = bg.copy()
        for tex, mask, f, a, (ux, uy) in layers:
            s = a * np.sin(2 * np.pi * f * t)
            fr = composite(fr, shift(tex, s * ux, s * uy), shift(mask, s * ux, s * uy))
        if ball is not None:   # large motion rolling across the floor
            x = -30 + (W + 60) * t / secs
            fr = composite(fr, shift(ball[0], x, 0), shift(ball[1], x, 0))
        out = finish(fr, noise)
        for (k, x, y, r, *_), (_, _, _, _, _, f, a, _) in zip(objs, objs):
            label(out, f"{f:g} Hz, {a:g} px", x - 45, y + r + 30)
        label(out, "static background", 10, 20)
        w.write(out)
    w.close()


def scene_cantilever(path, fps=30, secs=8):
    """Beam clamped to a wall, tip vibrating 0.4 px at 4 Hz (bending, not sliding)."""
    bg = background(3)
    h, w_ = H * SS, W * SS
    wall_x0, wall_x1 = 60 * SS, 110 * SS
    y0, L, th = 180 * SS, 470 * SS, 14 * SS
    clamp = colorize(texture(h, w_, 2 * SS, 0.3, 0.5, 4), (0.6, 0.6, 0.65))
    clamp_mask = np.zeros((h, w_), np.float32)
    cv2.rectangle(clamp_mask, (wall_x0, 60 * SS), (wall_x1, 300 * SS), 1.0, -1)
    bg = composite(bg, clamp, clamp_mask)
    # a static post on the right for reference
    cv2.rectangle(bg, (600 * SS, 120 * SS), (612 * SS, 296 * SS), (0.2, 0.2, 0.2), -1)
    beam_tex = colorize(texture(h, w_, 1.5 * SS, 0.55, 0.9, 5), (0.35, 0.65, 0.9))
    xs = np.linspace(0, 1, 200)
    shape = xs ** 2 * (3 - xs) / 2           # static cantilever deflection shape, tip = 1
    wr = Writer(path, fps)
    for i in range(int(secs * fps)):
        t = i / fps
        tip = 0.4 * np.sin(2 * np.pi * 4.0 * t) * SS
        top = [(wall_x1 + x * L, y0 - th / 2 + tip * s) for x, s in zip(xs, shape)]
        bot = [(wall_x1 + x * L, y0 + th / 2 + tip * s) for x, s in zip(xs, shape)][::-1]
        pts = np.round(np.array(top + bot) * 16).astype(np.int32)   # 4 bits sub-pixel
        mask = np.zeros((h, w_), np.float32)
        cv2.fillPoly(mask, [pts], 1.0, cv2.LINE_AA, shift=4)
        cv2.polylines(mask, [pts], True, 1.0, SS, cv2.LINE_AA, shift=4)
        fr = composite(bg, beam_tex * 0.95, mask)
        out = finish(fr)
        label(out, "beam tip: 4 Hz, 0.4 px  |  wall, clamp and post are static", 10, 20)
        wr.write(out)
    wr.close()


def scene_breathing_pulse(path, fps=30, secs=12):
    """Slow 'breathing' expansion (0.25 Hz, 0.3 px) + tiny colour pulse (1.2 Hz, 0.6%)."""
    bg = background(6)
    h, w_ = H * SS, W * SS
    cx, cy = 230 * SS, 190 * SS
    body_tex = colorize(texture(h, w_, 3 * SS, 0.55, 0.8, 7), (0.55, 0.65, 0.85))
    patch_c = (470 * SS, 170 * SS)
    patch_mask = np.zeros((h, w_), np.float32)
    cv2.ellipse(patch_mask, patch_c, (70 * SS, 90 * SS), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    patch_tex = colorize(texture(h, w_, 4 * SS, 0.7, 0.85, 8), (0.55, 0.65, 0.9))
    wr = Writer(path, fps)
    for i in range(int(secs * fps)):
        t = i / fps
        grow = 0.3 * np.sin(2 * np.pi * 0.25 * t)          # px change in radius
        mask = np.zeros((h, w_), np.float32)
        ax = (int((90 + grow) * SS * 16), int((120 + grow) * SS * 16))
        cv2.ellipse(mask, (cx * 16, cy * 16), ax, 0, 0, 360, 1.0, -1, cv2.LINE_AA, shift=4)
        fr = composite(bg, body_tex, mask)
        red = 1 + 0.006 * np.sin(2 * np.pi * 1.2 * t)       # 0.6 % redness pulse
        p = patch_tex.copy()
        p[..., 2] *= red
        p[..., 1] /= red ** 0.5
        fr = composite(fr, p, patch_mask)
        out = finish(fr, noise=0.5)
        label(out, "left: expands 0.3 px @ 0.25 Hz", 10, 20)
        label(out, "right: colour pulse 0.6% @ 1.2 Hz (use linear + colour)", 10, 40)
        wr.write(out)
    wr.close()


def scene_high_freq(path, fps=60, secs=6):
    """Plate buzzing at 22 Hz - only capturable because this clip is 60 fps."""
    bg = background(9)
    tex, mask = make_object("square", 320, 170, 70, (0.85, 0.75, 0.3), 12)
    wr = Writer(path, fps)
    for i in range(int(secs * fps)):
        t = i / fps
        s = 0.25 * np.sin(2 * np.pi * 22.0 * t)
        fr = composite(bg, shift(tex, s, 0), shift(mask, s, 0))
        out = finish(fr)
        label(out, "60 fps clip: plate vibrates 0.25 px @ 22 Hz", 10, 20)
        wr.write(out)
    wr.close()


SCENES = [
    ("01_three_objects_2_5_9Hz.mp4", scene_three_objects, {}),
    ("02_cantilever_beam_4Hz.mp4", scene_cantilever, {}),
    ("03_breathing_0.25Hz_pulse_1.2Hz.mp4", scene_breathing_pulse, {}),
    ("04_noisy_with_rolling_ball.mp4", scene_three_objects, {"noise": 3.0, "distractor": True}),
    ("05_60fps_22Hz_buzz.mp4", scene_high_freq, {}),
]

if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "test_videos"
    os.makedirs(out_dir, exist_ok=True)
    for name, fn, kw in SCENES:
        p = os.path.join(out_dir, name)
        print("writing", p)
        fn(p, **kw)
    print("done")
