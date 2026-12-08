"""Frames for the supplementary videos of the paper (Online Resources 1 and 2).

Layout (1920x1080): left = alpha-filtration at filtration value t with the cycle
representatives colored by bar; right column (shared filtration axis, one sweep
line) = persistence forest colored by bar, cycle progression barcode, and the
measurement profiles drawn up to t. The videos themselves are made by
make_videos.py.

Usage (single stills, written to ./frames):
        python supp_video.py still2d T [T ...]
        python supp_video.py still3d T [T ...]
"""
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# PersForest checkout: this file lives in PersForest/examples/supplementary_videos
# (or in a folder next to the PersForest clone).
_here = Path(__file__).resolve().parent
REPO = next(p for p in (_here.parents[1], _here.parent / "PersForest")
            if (p / "examples" / "point_cloud_sampling.py").exists())
sys.path.insert(0, str(REPO / "examples"))

from point_cloud_sampling import sample_points_without_balls  # noqa: E402
from persforest import PersistenceForest  # noqa: E402
from persforest.forest_landscapes import _build_step_function_data  # noqa: E402
from persforest.cycle_rep_vectorisations import (  # noqa: E402
    signed_chain_circularity_complement,
    signed_chain_interior_volume,
    signed_chain_volume,
)

OUT = Path(__file__).parent / "frames"  # stills from the command line

FONT = 15
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": FONT,
    "axes.labelsize": FONT,
    "xtick.labelsize": FONT - 2,
    "ytick.labelsize": FONT - 2,
    "axes.titlesize": FONT + 1,
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

W_IN, H_IN, DPI = 16.0, 9.0, 120  # 1920 x 1080
BAR_LW = 2.6  # same weight for forest branches and barcode bars


# --------------------------------------------------------------------------
# Measurement functionals (unsigned cycles, as in Figs 2 and 17)
def enclosed_volume(chain, P):
    """Enclosed area (2D) or volume (3D) of the cycle's interior."""
    return signed_chain_interior_volume(chain, P)


def non_circularity(chain, P):
    return signed_chain_circularity_complement(chain.unsigned(), P)


def non_sphericity(chain, P):
    """1 - 36 pi V^2 / A^3 (0 for a round sphere), 3D analogue of non-circularity."""
    unsigned = chain.unsigned()
    if not unsigned.signed_simplices:
        return 0.0
    area = signed_chain_volume(unsigned, P)
    vol = signed_chain_interior_volume(chain, P)
    if area <= 0:
        return 0.0
    return max(0.0, 1.0 - 36.0 * math.pi * vol**2 / area**3)


# --------------------------------------------------------------------------
# Examples
def example_2d():
    P = sample_points_without_balls(3000, dim=2, num_discs=6,
                                    radius_range=[0.09, 0.15], seed=5) * 100
    return dict(
        forest=PersistenceForest(P, compute_interior=True),
        dim=2,
        min_bar_length=2.0,
        t_max=15.0,
        func=enclosed_volume,
        func_label="enclosed area",
        hom_deg=1,
        show_events=True,       # a ring at every change of a cycle representative
    )


def example_3d():
    P = sample_points_without_balls(15000, dim=3, num_discs=6,
                                    radius_range=[0.12, 0.18], seed=5) * 100
    return dict(
        forest=PersistenceForest(P, compute_interior=True),
        dim=3,
        min_bar_length=3.0,
        t_max=17.5,
        func=enclosed_volume,
        func_label="enclosed volume",
        hom_deg=2,
        show_events=False,      # 3D: 15-80 changes per filtration unit, too dense
    )


# --------------------------------------------------------------------------
def prepare(ex):
    """Bars to show (longest first), colours, profiles."""
    F = ex["forest"]
    bars = [b for b in F.barcode if b.lifespan() >= ex["min_bar_length"]]
    # Order the barcode rows like the branches of the forest (bottom to top):
    # mean height of each bar's path in the forest layout.
    fig, ax = plt.subplots()
    _, meta = F.plot_persistence_forest(
        ax=ax, show=False, orientation="horizontal", coloring="bars",
        min_bar_length=ex["min_bar_length"], tree_gap=1, title="", nodes="none",
        ylabel=None, descending=False, return_layout=True)
    plt.close(fig)
    pos = meta["positions"]
    height = {b: np.mean([pos[i][1] for i in b._node_progression if i in pos])
              for b in bars}
    bars.sort(key=lambda b: height[b])
    colors = F._get_color_map(coloring="bars")
    profiles = {b: _build_step_function_data(F, b, ex["func"]) for b in bars}
    ymax = max(sf.vals.max() for sf in profiles.values())
    ex.update(bars=bars, colors=colors, profiles=profiles, prof_ymax=ymax)
    return ex


def profile_xy_until(sf, birth, death, t):
    """Step polyline of a measurement profile, truncated at t."""
    if t <= birth:
        return None
    xs, ys = [birth], [0.0]
    for s, e, v in zip(sf.starts, sf.ends, sf.vals):
        if s >= t:
            break
        xs += [s, min(e, t)]
        ys += [v, v]
    if t >= death:
        xs.append(death)
        ys.append(0.0)
    return np.array(xs), np.array(ys)


def profile_value(sf, t):
    i = np.searchsorted(sf.starts, t, side="right") - 1
    if i < 0 or t >= sf.ends[i]:
        return None
    return sf.vals[i]


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_forest_markers(ax, meta, ex, t):
    """Dots at every node of a bar's path (= filtration values where its cycle
    representative changes) and a larger dot where each live bar crosses t."""
    F, colors = ex["forest"], ex["colors"]
    pos, paths, routes = meta["positions"], meta["paths"], meta["edge_routes"]
    edge_path = {}
    for idx, path in enumerate(paths):
        for a, b in zip(path, path[1:]):
            edge_path[(a, b)] = idx
    for bar in ex["bars"]:
        if ex["show_events"]:
            xy = np.array([pos[i] for i in bar._node_progression if i in pos])
            ax.scatter(xy[:, 0], xy[:, 1], s=22, facecolors="white",
                       edgecolors=colors[bar], linewidths=1.2, zorder=3)
        # current position of the bar's cycle on its branch
        if not (bar.birth <= t < bar.death):
            continue
        for i in bar._node_progression:
            p = F.nodes[i].parent
            if p is None:
                continue
            lo, hi = F.nodes[p].filt_val, F.nodes[i].filt_val
            if lo <= t <= hi and (p, i) in edge_path:
                branch = routes[edge_path[(p, i)]].at(t)[0]
                ax.plot(t, branch, "o", ms=8, mfc=colors[bar], mec="white",
                        mew=1.2, zorder=5)
                break


def render_frame(ex, t, path, azim=None):
    F, dim = ex["forest"], ex["dim"]
    bars, colors, t_max = ex["bars"], ex["colors"], ex["t_max"]

    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)

    # ---------------- left: filtration snapshot ----------------
    if dim == 2:
        ax_c = fig.add_axes([0.02, 0.05, 0.495, 0.88])
        F.plot_at_filtration(
            filt_val=t, ax=ax_c, show=False, title="", coloring="bars",
            min_bar_length=ex["min_bar_length"], vertex_size=1.2, cycle_zorder=7,
            style_2d={"complex_face_alpha": 0.07, "complex_edge_width": 0.25,
                      "cycle_edge_width": 2.6, "point_alpha": 0.8,
                      "complex_edge_alpha": 0.4},
        )
        ax_c.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
        ax_c.set_axis_off()
    else:
        ax_c = fig.add_axes([0.0, 0.035, 0.54, 0.89], projection="3d")
        F.plot_at_filtration(
            filt_val=t, ax=ax_c, show=False, title="", coloring="bars",
            min_bar_length=ex["min_bar_length"], show_complex=False,
            vertex_size=0.35,
            style_3d={"point_alpha": 0.35, "point_color": "0.15",
                      "cycle_face_alpha": 0.32, "cycle_edge_width": 0.15,
                      "cycle_edge_alpha": 0.5},
        )
        # unit-cube wireframe for orientation
        c = np.array([0, 100])
        for a in c:
            for b in c:
                kw = dict(color="0.55", lw=0.8)
                ax_c.plot(c, [a, a], [b, b], **kw)
                ax_c.plot([a, a], c, [b, b], **kw)
                ax_c.plot([a, a], [b, b], c, **kw)
        ax_c.set(xlim=(0, 100), ylim=(0, 100), zlim=(0, 100))
        ax_c.set_box_aspect((1, 1, 1), zoom=ex.get("zoom3d", 1.08))
        ax_c.view_init(elev=22, azim=-60 + 4 * t if azim is None else azim)
        ax_c.set_axis_off()
    fig.text(0.03, 0.955, rf"$\alpha$-filtration and cycle representatives",
             fontsize=FONT + 2, ha="left", va="center")

    # ---------------- right column ----------------
    x0, w = 0.585, 0.395
    ax_f = fig.add_axes([x0, 0.655, w, 0.245])
    ax_b = fig.add_axes([x0, 0.395, w, 0.175], sharex=ax_f)
    ax_p = fig.add_axes([x0, 0.085, w, 0.24], sharex=ax_f)

    # persistence forest, coloured by bar (elder-rule decomposition)
    _, forest_meta = F.plot_persistence_forest(
        ax=ax_f, show=False, orientation="horizontal", coloring="bars",
        min_bar_length=ex["min_bar_length"], linewidth=BAR_LW, tree_gap=1,
        title="", nodes="none", ylabel=None, descending=False,
        return_layout=True,
    )
    ax_f.set_title(r"Persistence forest", loc="left")
    ax_f.set_xlabel("")
    ax_f.margins(y=0.12)
    ax_f.tick_params(labelbottom=False)

    # cycle progression barcode, I_1 = longest at the bottom (as in Fig. 2)
    for k, b in enumerate(bars):
        ax_b.hlines(k, b.birth, b.death, color=colors[b], lw=BAR_LW)
        ax_b.text(b.death + 0.12, k, rf"$I_{{{k + 1}}}$", color=colors[b],
                  va="center", ha="left", fontsize=FONT)
        if b.birth <= t < b.death:
            ax_b.plot(t, k, "o", ms=8, mfc=colors[b], mec="white", mew=1.2, zorder=5)
    ax_b.set_ylim(-0.7, len(bars) - 0.45)
    ax_b.set_yticks([])
    ax_b.spines["left"].set_visible(False)
    ax_b.set_title(rf"Cycle progression barcode ($H_{ex['hom_deg']}$)", loc="left", pad=2)
    ax_b.tick_params(labelbottom=False)

    # measurement profiles, drawn up to t
    for k, b in enumerate(bars):
        sf = ex["profiles"][b]
        xy = profile_xy_until(sf, b.birth, b.death, t)
        if xy is not None:
            ax_p.plot(*xy, color=colors[b], lw=2.0, solid_joinstyle="miter",
                      clip_on=False)
        v = profile_value(sf, t)
        if v is not None:
            ax_p.plot(t, v, "o", ms=8, mfc=colors[b], mec="white", mew=1.2, zorder=5)
    ax_p.set_ylim(0, 1.08 * ex["prof_ymax"])
    ax_p.set_ylabel(ex["func_label"])
    ax_p.set_xlabel(r"filtration value $t$")
    ax_p.set_title(rf"Measurement profiles $f\circ\gamma_{{I_j}}$, $f$ = {ex['func_label']}",
                   loc="left")

    ax_f.set_xlim(0, t_max)
    for ax in (ax_f, ax_b, ax_p):
        style_axis(ax)
        # sweep line, one segment per panel (gaps keep the titles clear)
        ax.axvline(t, color="0.15", lw=1.3, zorder=4)

    # t label above the sweep line, kept inside the frame near t_max
    x_fig = fig.transFigure.inverted().transform(ax_p.transData.transform((t, 0)))[0]
    fig.text(min(x_fig, 0.955), 0.965, rf"$t = {t:.2f}$", fontsize=FONT + 3,
             ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.4"))

    # Resolve the forest geometry at the final axis limits, then place markers.
    ax_f.set_ylim(ax_f.get_ylim())
    fig.canvas.draw()
    draw_forest_markers(ax_f, forest_meta, ex, t)

    fig.savefig(path, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    mode, *ts = sys.argv[1:]
    OUT.mkdir(exist_ok=True)
    ex = prepare(example_2d() if mode == "still2d" else example_3d())
    print("bars:", [(round(b.birth, 2), round(b.death, 2)) for b in ex["bars"]])
    for t in map(float, ts):
        render_frame(ex, t, OUT / f"{mode}_t{t:05.2f}.png")
