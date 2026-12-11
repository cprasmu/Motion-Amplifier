#!/usr/bin/env python3
"""
motion_amplify_gui.py - simple desktop front-end for motion_amplify.py

Run:  python motion_amplify_gui.py
(Keep this file in the same folder as motion_amplify.py.)
"""

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motion_amplify as ma  # noqa: E402


def open_with_default_app(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:  # pragma: no cover
        messagebox.showinfo("Saved", f"Saved to:\n{path}\n\n({e})")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Motion Amplifier")
        self.minsize(620, 560)
        self.q = queue.Queue()
        self.cancel_flag = threading.Event()
        self.worker = None
        d = ma.Settings()

        self.v = {
            "input": tk.StringVar(), "output": tk.StringVar(),
            "method": tk.StringVar(value=d.method),
            "alpha": tk.DoubleVar(value=d.alpha),
            "low": tk.DoubleVar(value=d.low), "high": tk.DoubleVar(value=d.high),
            "order": tk.IntVar(value=d.order), "levels": tk.IntVar(value=d.levels),
            "sigma": tk.DoubleVar(value=d.sigma), "phase_clip": tk.DoubleVar(value=d.phase_clip),
            "lambda_c": tk.DoubleVar(value=d.lambda_c), "chroma": tk.DoubleVar(value=d.chroma),
            "scale": tk.DoubleVar(value=d.scale), "speed": tk.DoubleVar(value=d.speed),
            "start": tk.DoubleVar(value=0.0), "end": tk.DoubleVar(value=0.0),
            "compare": tk.BooleanVar(value=True), "skip_warmup": tk.DoubleVar(value=0.0),
        }
        self._build()
        self.after(100, self._poll)

    # ---------------- layout ----------------
    def _build(self):
        pad = dict(padx=6, pady=3)
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)

        r = 0
        for key, label, cmd in (("input", "Input video", self._pick_input),
                                ("output", "Output video", self._pick_output)):
            ttk.Label(root, text=label).grid(row=r, column=0, sticky="w", **pad)
            ttk.Entry(root, textvariable=self.v[key]).grid(row=r, column=1, sticky="ew", **pad)
            ttk.Button(root, text="Browse...", command=cmd).grid(row=r, column=2, **pad)
            r += 1

        nb = ttk.Notebook(root)
        nb.grid(row=r, column=0, columnspan=3, sticky="nsew", pady=8)
        root.rowconfigure(r, weight=1)
        r += 1

        # --- Effect tab
        t1 = ttk.Frame(nb, padding=8)
        nb.add(t1, text="Effect")
        t1.columnconfigure(1, weight=1)
        ttk.Label(t1, text="Method").grid(row=0, column=0, sticky="w", **pad)
        mf = ttk.Frame(t1)
        mf.grid(row=0, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(mf, text="Phase-based (motion, low noise)", value="phase",
                        variable=self.v["method"]).pack(side="left")
        ttk.Radiobutton(mf, text="Linear Eulerian (motion + colour)", value="linear",
                        variable=self.v["method"]).pack(side="left", padx=10)
        self._slider(t1, 1, "Amplification (alpha)", "alpha", 1, 200)
        self._slider(t1, 2, "Low frequency (Hz)", "low", 0, 60, res=0.05)
        self._slider(t1, 3, "High frequency (Hz)", "high", 0.1, 60, res=0.05)
        self._spin(t1, 4, "Filter order (sharpness)", "order", 1, 4)
        self._spin(t1, 5, "Pyramid levels (0 = auto)", "levels", 0, 10)
        ttk.Button(t1, text="Analyse video frequencies...", command=self.analyse) \
            .grid(row=6, column=0, columnspan=3, sticky="w", **pad)

        # --- Advanced tab
        t2 = ttk.Frame(nb, padding=8)
        nb.add(t2, text="Advanced")
        t2.columnconfigure(1, weight=1)
        self._slider(t2, 0, "[Phase] smoothing sigma", "sigma", 0, 6, res=0.1)
        self._slider(t2, 1, "[Phase] max phase shift (0=off)", "phase_clip", 0, 6.28, res=0.05)
        self._slider(t2, 2, "[Linear] cutoff wavelength px", "lambda_c", 1, 100, res=1)
        self._slider(t2, 3, "[Linear] colour amplification", "chroma", 0, 1, res=0.05)
        ttk.Label(t2, wraplength=520, foreground="#555", justify="left", text=(
            "Smoothing reduces shimmering noise in the phase method. Max phase shift "
            "limits artefacts when alpha is very high (try 2-3). For the linear method, "
            "a larger cutoff wavelength protects fine detail from over-amplification; "
            "set colour amplification to 1 to reveal colour changes such as a pulse.")
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=8)

        # --- Output tab
        t3 = ttk.Frame(nb, padding=8)
        nb.add(t3, text="Output")
        t3.columnconfigure(1, weight=1)
        self._slider(t3, 0, "Playback speed (x)", "speed", 0.05, 2, res=0.05)
        self._slider(t3, 1, "Processing scale", "scale", 0.1, 1, res=0.05)
        self._entry(t3, 2, "Start time (s)", "start")
        self._entry(t3, 3, "End time (s, 0 = end)", "end")
        self._entry(t3, 4, "Drop first N s (filter warm-up)", "skip_warmup")
        ttk.Checkbutton(t3, text="Side-by-side with original", variable=self.v["compare"]) \
            .grid(row=5, column=0, columnspan=2, sticky="w", **pad)
        self.speed_note = ttk.Label(t3, foreground="#555")
        self.speed_note.grid(row=6, column=0, columnspan=3, sticky="w", **pad)
        self.v["speed"].trace_add("write", lambda *_: self._update_note())
        self._update_note()

        # --- buttons + progress
        bf = ttk.Frame(root)
        bf.grid(row=r, column=0, columnspan=3, sticky="ew")
        self.btn_preview = ttk.Button(bf, text="Preview (3 s)", command=self.preview)
        self.btn_preview.pack(side="left")
        self.btn_run = ttk.Button(bf, text="Render", command=self.render)
        self.btn_run.pack(side="left", padx=6)
        self.btn_cancel = ttk.Button(bf, text="Cancel", command=self.cancel_flag.set,
                                     state="disabled")
        self.btn_cancel.pack(side="left")
        r += 1
        self.pb = ttk.Progressbar(root, mode="determinate")
        self.pb.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(8, 2))
        r += 1
        self.status = ttk.Label(root, text="Choose an input video.")
        self.status.grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        self.log = tk.Text(root, height=7, wrap="word", state="disabled")
        self.log.grid(row=r, column=0, columnspan=3, sticky="nsew", pady=4)

    def _slider(self, parent, row, label, key, lo, hi, res=0.5):
        var = self.v[key]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        s = tk.Scale(parent, from_=lo, to=hi, resolution=res, orient="horizontal",
                     variable=var, showvalue=False)
        s.grid(row=row, column=1, sticky="ew", padx=6)
        e = ttk.Entry(parent, textvariable=var, width=8)
        e.grid(row=row, column=2, padx=6)

    def _spin(self, parent, row, label, key, lo, hi):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        ttk.Spinbox(parent, from_=lo, to=hi, textvariable=self.v[key], width=6) \
            .grid(row=row, column=1, sticky="w", padx=6)

    def _entry(self, parent, row, label, key):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(parent, textvariable=self.v[key], width=10).grid(row=row, column=1, sticky="w", padx=6)

    def _update_note(self):
        try:
            s = float(self.v["speed"].get())
            txt = f"Output plays at {s:g}x speed" + (f" ({1 / s:.3g}x slow motion)" if s < 1 else "")
        except (tk.TclError, ValueError, ZeroDivisionError):
            txt = ""
        self.speed_note.config(text=txt)

    # ---------------- helpers ----------------
    def _pick_input(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.m4v *.wmv"),
                                                  ("All files", "*.*")])
        if p:
            self.v["input"].set(p)
            if not self.v["output"].get():
                base, _ = os.path.splitext(p)
                self.v["output"].set(base + "_amplified.mp4")
            self.status.config(text="Tip: click 'Analyse video frequencies' to find the band to amplify.")

    def _pick_output(self):
        p = filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4", "*.mp4")])
        if p:
            self.v["output"].set(p)

    def _settings(self, **over) -> ma.Settings:
        g = {k: v.get() for k, v in self.v.items() if k not in ("input", "output")}
        g.update(over)
        return ma.Settings(**{k: g[k] for k in g if k in ma.Settings.__dataclass_fields__})

    def _write_log(self, text):
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _busy(self, busy):
        st = "disabled" if busy else "normal"
        self.btn_run.config(state=st)
        self.btn_preview.config(state=st)
        self.btn_cancel.config(state="normal" if busy else "disabled")

    def _check_input(self):
        if not os.path.isfile(self.v["input"].get()):
            messagebox.showerror("No input", "Please choose an input video.")
            return False
        return True

    # ---------------- actions ----------------
    def analyse(self):
        if not self._check_input():
            return
        try:
            cfg = self._settings()
        except tk.TclError as e:
            messagebox.showerror("Invalid setting", str(e))
            return
        self._busy(True)
        self.status.config(text="Analysing frequencies...")

        def job():
            try:
                lines = []
                _, _, peaks = ma.analyze_frequencies(self.v["input"].get(), cfg, 20.0,
                                                     log=lines.append)
                self.q.put(("log", "\n".join(lines)))
                self.q.put(("peaks", peaks))
            except Exception as e:
                self.q.put(("error", str(e)))
            self.q.put(("idle", None))
        threading.Thread(target=job, daemon=True).start()

    def preview(self):
        self._start_render(preview=True)

    def render(self):
        self._start_render(preview=False)

    def _start_render(self, preview):
        if not self._check_input():
            return
        out = self.v["output"].get()
        if not out:
            messagebox.showerror("No output", "Please choose an output file.")
            return
        try:
            cfg = self._settings()
            if preview:
                base, ext = os.path.splitext(out)
                out = base + "_preview" + (ext or ".mp4")
                cfg.end = cfg.start + 3.0 + cfg.skip_warmup
            fps = ma.open_video(self.v["input"].get(), cfg)[1]
            ma.design_filter(cfg.low, cfg.high, fps, cfg.order)   # validate early
        except (tk.TclError, ValueError, RuntimeError) as e:
            messagebox.showerror("Invalid setting", str(e))
            return

        self.cancel_flag.clear()
        self._busy(True)
        self.pb["value"] = 0
        inp = self.v["input"].get()

        def prog(i, n, dt):
            self.q.put(("progress", (i, n, dt)))

        def job():
            try:
                ma.magnify_video(inp, out, cfg, progress=prog,
                                 cancel=self.cancel_flag.is_set,
                                 log=lambda s: self.q.put(("log", s)))
                if not self.cancel_flag.is_set():
                    self.q.put(("done", out))
            except Exception as e:
                self.q.put(("error", str(e)))
            self.q.put(("idle", None))
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self._write_log(val)
                elif kind == "progress":
                    i, n, dt = val
                    rate = i / max(dt, 1e-9)
                    if n:
                        self.pb["value"] = 100 * i / n
                        self.status.config(text=f"Frame {i}/{n}  -  {rate:.1f} fps  -  "
                                                f"ETA {(n - i) / max(rate, 1e-9):.0f} s")
                    else:
                        self.status.config(text=f"Frame {i}  -  {rate:.1f} fps")
                elif kind == "peaks" and val:
                    f = val[0]
                    if messagebox.askyesno("Frequency analysis",
                                           f"Strongest motion at about {f:.2f} Hz.\n\n"
                                           f"Set the band to {f * 0.8:.2f} - {f * 1.2:.2f} Hz?"):
                        self.v["low"].set(round(f * 0.8, 2))
                        self.v["high"].set(round(f * 1.2, 2))
                    self.status.config(text="Analysis done - see log for other peaks.")
                elif kind == "done":
                    self.pb["value"] = 100
                    self.status.config(text=f"Saved: {val}")
                    open_with_default_app(val)
                elif kind == "error":
                    messagebox.showerror("Error", val)
                    self.status.config(text="Error - see message.")
                elif kind == "idle":
                    self._busy(False)
        except queue.Empty:
            pass
        self.after(100, self._poll)


if __name__ == "__main__":
    App().mainloop()
