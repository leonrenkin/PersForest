"""Render the supplementary videos of the paper and their talk versions.

Outputs (next to this script):
    talk/talk_2d.mp4, talk/talk_3d.mp4   sweep only, for talks
    ESM_1.mp4 (2D), ESM_2.mp4 (3D)      title card + sweep

The filtration value t follows a hand-paced time warp (monotone cubic through
the `knots` below): a short run-in, slow while the shown cycles are born and
change rapidly, then a steady speed until the end.

Usage:
    python make_videos.py 2d|3d          render the sweep, then build ESM_n.mp4
    python make_videos.py title 2d|3d    only rebuild the title card + ESM_n.mp4
                                         (after editing TITLE/AUTHORS/... or a
                                         blurb below; takes a few seconds)
"""
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

import supp_video as sv
import matplotlib.pyplot as plt

FPS = 30
TITLE_SEC = 7.0
HOLD_START, HOLD_END = 1.5, 3.0
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
HERE = Path(__file__).resolve().parent
plt.rcParams["text.latex.preamble"] = r"\usepackage{amssymb}"  # \mathbb on the title card
X264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
        "-r", str(FPS)]

# ---------------------------------------------------------------------------
# Title card text (TeX). Lines are separated by \\ and laid out one by one.
TITLE = r"Cycle Progression Barcodes and Measurement Landscapes\\for Codimension-One Persistent Homology"
AUTHORS = r"Fabian Lenzen \quad and \quad Leon Renkin$^{*}$"
# Optional venue line under the authors, e.g. r"\textit{Journal name}";
# set the environment variable VIDEO_JOURNAL to fill it in.
JOURNAL = os.environ.get("VIDEO_JOURNAL", "")
CORRESP = (r"$^{*}$Corresponding author: Leon Renkin, renkin@mpi-cbg.de\\"
           r"Center for Systems Biology Dresden, 01307 Dresden, Germany\\"
           r"Max Planck Institute of Molecular Cell Biology and Genetics, 01307 Dresden, Germany\\"
           r"Faculty of Mathematics, Technische Universit\"at Dresden, 01062 Dresden, Germany")

VIDEOS = {
    "2d": dict(
        make=sv.example_2d, esm=1,
        # (video seconds, filtration value t); same shape of pacing as 3D
        knots=[(0, 0.0), (2, 0.9), (13, 3.0), (27, 8.4), (42, 15.0)],
        azim_rate=0.0,
        # Description at the bottom of the title card. LaTeX wraps the lines
        # itself (justified paragraph); \\ forces a line break.
        blurb=(r"A codimension-one cycle progression barcode and measurement profile of the enclosed area of a point cloud in $\mathbb{R}^2$.\\ "
               r"Left: The $\alpha$-filtration at filtration value $t$ with the $H_1$ cycle representatives of the six longest bars $I_1,\dots,I_6$, colored by bar.\\ "
               r"Right: The persistence forest (top) of the $\alpha$-filtration, with branches colored by their corresponding bar in the barcode (middle). "
               r"Rings mark the filtration values at which a cycle representative changes. "
               r"The measurement profile (bottom) tracks the enclosed area of the cycle representatives across filtration values for each bar in the barcode."),
    ),
    "3d": dict(
        make=sv.example_3d, esm=2,
        knots=[(0, 0.0), (2.5, 3.4), (14.5, 7.5), (30, 14.0), (38, 17.5)],
        azim_rate=2.5,  # degrees per second of video, view rotates continuously
        blurb=(r"A codimension-one cycle progression barcode and measurement profile "
               r"of the enclosed volume of a point cloud in $\mathbb{R}^3$ with six spherical voids.\\ "
               r"Left: The $H_2$ cycle representatives of the six longest bars $I_1,\dots,I_6$ in the $\alpha$-filtration at filtration value $t$, colored by bar.\\ "
               r"Right: The persistence forest (top) of the $\alpha$-filtration, with branches colored by their corresponding bar in the barcode (middle). "
               r"The measurement profile (bottom) tracks the enclosed volume of the cycle representatives across filtration values for each bar in the barcode."),
    ),
}


# ---------------------------------------------------------------------------
def _lines(fig, y, text, size, gap, color="black", x=0.5, ha="center"):
    """Place a multi-line string (lines separated by \\\\) line by line."""
    for k, line in enumerate(text.split(r"\\")):
        fig.text(x, y - k * gap, line.strip(), ha=ha, va="center", fontsize=size,
                 color=color)


def render_title(path, esm, blurb):
    fig = plt.figure(figsize=(sv.W_IN, sv.H_IN), dpi=sv.DPI)
    _lines(fig, 0.88, rf"Online Resource {esm}", 22, 0, color="0.35")
    _lines(fig, 0.75, TITLE, 34, 0.062)
    _lines(fig, 0.57, AUTHORS, 26, 0)
    if JOURNAL:
        _lines(fig, 0.505, JOURNAL, 24, 0)
    _lines(fig, 0.415, CORRESP, 17, 0.033, color="0.25")
    fig.add_artist(plt.Line2D([0.08, 0.92], [0.245, 0.245], color="0.75", lw=0.8))
    # Paragraph of fixed width: LaTeX does the line breaking (no hyphenation).
    fig.text(0.08, 0.222, r"\parbox{%.2fin}{\fontsize{17}{23}\selectfont\hyphenpenalty=10000 %s}"
             % (0.84 * sv.W_IN, blurb), ha="left", va="top", fontsize=17)
    fig.savefig(path, dpi=sv.DPI)
    plt.close(fig)


def schedule(cfg):
    """List of (t, azim) per frame, holds included."""
    ks, ts = np.array(cfg["knots"]).T
    warp = PchipInterpolator(ks, ts)
    n_anim = int(round(ks[-1] * FPS)) + 1
    t_list = ([ts[0]] * int(HOLD_START * FPS) + list(warp(np.arange(n_anim) / FPS))
              + [ts[-1]] * int(HOLD_END * FPS))
    azims = -60 + cfg["azim_rate"] * (np.arange(len(t_list)) / FPS)
    return [(float(t), float(a)) for t, a in zip(t_list, azims)]


EX = None


def _init(key):
    global EX
    EX = sv.prepare(VIDEOS[key]["make"]())


def _render(job):
    t, azim, path = job
    sv.render_frame(EX, t, path, azim=azim)


def render_talk(key):
    """Render the sweep frames in parallel and encode talk/talk_<key>.mp4."""
    work = HERE / f"_frames_{key}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    frames = schedule(VIDEOS[key])
    jobs, src = [], []
    seen = {}
    for t, a in frames:  # holds: render once, hard-link the repeats
        k = (round(t, 6), round(a, 6))
        if k not in seen:
            seen[k] = work / f"u_{len(jobs):05d}.png"
            jobs.append((t, a, seen[k]))
        src.append(seen[k])
    print(f"{key}: {len(jobs)} unique frames", flush=True)

    _init(key)
    _render(jobs[0])  # warm the TeX cache before going parallel
    with Pool(max(1, os.cpu_count() - 2), initializer=_init, initargs=(key,)) as pool:
        for n, _ in enumerate(pool.imap_unordered(_render, jobs[1:], chunksize=4), 2):
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)} frames", flush=True)

    for j, f in enumerate(src):
        os.link(f, work / f"f_{j:05d}.png")
    out = HERE / "talk" / f"talk_{key}.mp4"
    out.parent.mkdir(exist_ok=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", str(work / "f_%05d.png"), *X264, str(out)], check=True)
    shutil.rmtree(work)
    print("wrote", out, flush=True)


def build_esm(key):
    """Title card + talk video -> ESM_<n>.mp4 (no re-encoding of the sweep)."""
    cfg = VIDEOS[key]
    talk = HERE / "talk" / f"talk_{key}.mp4"
    tmp = HERE / f"_title_{key}"
    tmp.mkdir(exist_ok=True)
    png, clip, lst = tmp / "title.png", tmp / "title.mp4", tmp / "concat.txt"
    render_title(png, cfg["esm"], cfg["blurb"])
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-loop", "1",
                    "-framerate", str(FPS), "-i", str(png), "-t", str(TITLE_SEC),
                    *X264, str(clip)], check=True)
    lst.write_text(f"file '{clip}'\nfile '{talk}'\n")
    out = HERE / f"ESM_{cfg['esm']}.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)],
                   check=True)
    # Decode the whole file once to make sure the joined stream is valid.
    subprocess.run([FFMPEG, "-v", "error", "-xerror", "-i", str(out), "-f", "null", "-"],
                   check=True)
    shutil.rmtree(tmp)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "title":
        build_esm(sys.argv[2])
    else:
        render_talk(sys.argv[1])
        build_esm(sys.argv[1])
