"""
generate_covers.py
==================
Book cover generator for "Mathematical Foundations of Trustworthy AI".

Outputs (all in the script's directory by default):
    front_cover_raw.pdf          Raw front cover (full vector, archival quality)
    back_cover_raw.pdf           Raw back cover
    print_cover_raw.pdf          Raw full wrap-around (back | spine | front + bleed)
    front_cover.pdf              Print-ready front cover (surfaces rasterised at 300 DPI)
    back_cover.pdf               Print-ready back cover
    print_cover.pdf              Print-ready full wrap-around
    print_cover_compatible.pdf   IngramSpark PDF/X-1a:2001 compliant cover (CMYK)
    background.pdf               Title-page background for main.tex (sky + faint art)

Raw PDFs keep full vector fidelity -- every polygon face is a separate PDF
path object, giving lossless quality but large files.

Print-ready PDFs use matplotlib's per-artist rasterisation: the mathematical
surface artwork (PolyCollection) is rendered as a 300 DPI embedded image
while all text, hairlines, and trim guides remain as sharp, selectable
vectors.  This gives a genuine size reduction suitable for IngramSpark / KDP
submission without any loss in text quality.

Dependencies:
    pip install numpy matplotlib Pillow pikepdf

    The PDF/X-1a compatible cover (print_cover_compatible.pdf) also requires
    a CMYK ICC profile on the system.  Any ONE of these will work:

    Windows:
        - Ghostscript  (https://ghostscript.com — its installer places ICC
          profiles under  C:\\Program Files\\gs\\gsX.XX\\iccprofiles\\)
        - Any .icc file with CMYK colour space copied to
          C:\\Windows\\System32\\spool\\drivers\\color\\

    Linux / macOS:
        - sudo apt install ghostscript          # Debian / Ubuntu
        - sudo apt install icc-profiles-free    # alternative
        - brew install ghostscript              # macOS

Usage:
    python generate_covers.py            # raw + print-ready (6 covers + background)
    python generate_covers.py --raw      # raw only (3 covers + background)
    python generate_covers.py --pages 365  # raw + print-ready with page-count dependent spine width
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import matplotlib.font_manager as _fm

# -- Palette ----------------------------------------------------------------

SKY_TOP, SKY_UPPER, SKY_MID = "#eef6ff", "#d6e9fa", "#bcdcf5"
SKY_LOWER, SKY_BOTTOM       = "#9ecaef", "#81b6e4"
INK_DEEP                     = "#0a2f63"

CY_STOPS = [
    (0.00, "#0a1a5e"), (0.10, "#1e3898"), (0.22, "#4835b0"),
    (0.34, "#7045c8"), (0.46, "#a458c0"), (0.58, "#d070a0"),
    (0.70, "#e89070"), (0.80, "#f0b068"), (0.90, "#e8c8b0"),
    (1.00, "#f0ece4"),
]

EN_STOPS = [
    (0.00, "#0c1545"), (0.14, "#1e3068"), (0.28, "#3e5890"),
    (0.42, "#6880a8"), (0.56, "#90a8c4"), (0.70, "#b8cade"),
    (0.84, "#d8e2ee"), (1.00, "#f0f4fa"),
]

DPI = 300
def _available(candidates, fallback):
    """Return only the fonts actually installed, preserving preference order."""
    installed = {f.name for f in _fm.fontManager.ttflist}
    found = [c for c in candidates if c in installed]
    return found or [fallback]

# Preference order: most elegant first, plus cross-platform fallbacks.
# Only installed fonts are kept, so matplotlib emits no "font not found" warnings.
SANS  = _available(
    ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "sans-serif",
)
SERIF = _available(
    ["STIX Two Text", "STIXGeneral", "Charter", "Palatino",
     "Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "serif",
)
# SANS  = ["DejaVu Sans", "Helvetica", "Arial", "Liberation Sans", "sans-serif"]
# SERIF = ["DejaVu Serif", "Times New Roman", "Liberation Serif", "serif"]
BARCODE_W, BARCODE_H = 0, 0 
# BARCODE_W, BARCODE_H = 1.75, 1.00 # ISBN Block, Open this line to see the reserved ISBN placeholder on the book cover's back. 

# -- Sky gradient -----------------------------------------------------------

def sky_cmap():
    return LinearSegmentedColormap.from_list("sky", [
        (0.00, SKY_BOTTOM), (0.40, SKY_LOWER), (0.65, SKY_MID),
        (0.85, SKY_UPPER), (1.00, SKY_TOP)], N=1024)

def cy_cmap():
    return LinearSegmentedColormap.from_list("cy", CY_STOPS, N=512)

def en_cmap():
    return LinearSegmentedColormap.from_list("en", EN_STOPS, N=512)


def fbm_field(shape, alpha=3.2, seed=0):
    ny, nx = shape
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(ny).reshape(-1, 1)
    kx = np.fft.fftfreq(nx).reshape(1, -1)
    k = np.sqrt(kx**2 + ky**2); k[0, 0] = 1.0
    amp = 1.0 / (k ** alpha); amp[0, 0] = 0.0
    phase = rng.uniform(0, 2*np.pi, size=shape)
    f = np.fft.ifft2(amp * (np.cos(phase) + 1j*np.sin(phase))).real
    return (f - f.mean()) / (f.std() + 1e-12)


def paint_sky(ax, x0, y0, w, h, *, seed=0, noise_eps=0.020, res_x=1100):
    res_y = max(int(res_x * (h / w)), 240)
    yy, _ = np.mgrid[0:1:res_y*1j, 0:1:res_x*1j]
    t = yy ** 0.95
    if noise_eps:
        t = t + noise_eps * fbm_field((res_y, res_x), seed=seed)
    t = np.clip((t - t.min()) / (t.max() - t.min() + 1e-12), 0, 1)
    ax.imshow(t, extent=(x0, x0+w, y0, y0+h), origin="lower",
              cmap=sky_cmap(), interpolation="bilinear", aspect="auto", zorder=1)

# -- 3D rotation ------------------------------------------------------------

def rotation_matrix(rx_deg, ry_deg, rz_deg):
    rx, ry, rz = np.deg2rad(rx_deg), np.deg2rad(ry_deg), np.deg2rad(rz_deg)
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    return Rz @ Ry @ Rx

# -- Mathematical surfaces --------------------------------------------------

def calabi_yau_mesh(n_deg=5, view_alpha=0.78, n_u=45, n_v=45,
                    rot_x=30.0, rot_y=45.0, rot_z=12.0):
    """Quad mesh for the Calabi-Yau quintic cross-section with 3D rotation."""
    n = n_deg
    R = rotation_matrix(rot_x, rot_y, rot_z)
    quads, depths, nzs = [], [], []
    u_vals = np.linspace(0.02, np.pi/2 - 0.02, n_u)
    v_vals = np.linspace(0.02, np.pi/2 - 0.02, n_v)

    for k1 in range(n):
        for k2 in range(n):
            phase1 = np.exp(2j * np.pi * k1 / n)
            phase2 = np.exp(2j * np.pi * k2 / n)
            U, V = np.meshgrid(u_vals, v_vals)
            z1 = phase1 * np.cos(U + 1j*V) ** (2.0/n)
            z2 = phase2 * np.sin(U + 1j*V) ** (2.0/n)
            X3, Y3 = z1.real, z2.real
            Z3 = z1.imag * np.cos(view_alpha) + z2.imag * np.sin(view_alpha)
            pts_r = R @ np.stack([X3.ravel(), Y3.ravel(), Z3.ravel()])
            X = pts_r[0].reshape(X3.shape)
            Y = pts_r[1].reshape(X3.shape)
            Z = pts_r[2].reshape(X3.shape)

            for i in range(n_v - 1):
                for j in range(n_u - 1):
                    q = np.array([[X[i,j],Y[i,j]], [X[i,j+1],Y[i,j+1]],
                                  [X[i+1,j+1],Y[i+1,j+1]], [X[i+1,j],Y[i+1,j]]])
                    if np.sqrt((q[2,0]-q[0,0])**2 + (q[2,1]-q[0,1])**2) < 1e-7:
                        continue
                    d = 0.25 * (Z[i,j]+Z[i,j+1]+Z[i+1,j+1]+Z[i+1,j])
                    e1 = [X[i,j+1]-X[i,j], Y[i,j+1]-Y[i,j], Z[i,j+1]-Z[i,j]]
                    e2 = [X[i+1,j]-X[i,j], Y[i+1,j]-Y[i,j], Z[i+1,j]-Z[i,j]]
                    nrm = np.cross(e1, e2)
                    quads.append(q); depths.append(d)
                    nzs.append(abs(nrm[2]) / (np.linalg.norm(nrm) + 1e-12))
    return quads, np.array(depths), np.array(nzs)


def enneper_mesh(n_u=70, n_v=70, u_max=1.9, v_max=1.9,
                 rot_x=0.0, rot_y=0.0, rot_z=0.0):
    """Quad mesh for the Enneper minimal surface with 3D rotation."""
    R = rotation_matrix(rot_x, rot_y, rot_z)
    U, V = np.meshgrid(np.linspace(-u_max, u_max, n_u),
                        np.linspace(-v_max, v_max, n_v))
    X3 = U - U**3/3 + U*V**2
    Y3 = V - V**3/3 + V*U**2
    Z3 = U**2 - V**2
    pts_r = R @ np.stack([X3.ravel(), Y3.ravel(), Z3.ravel()])
    X = pts_r[0].reshape(X3.shape)
    Y = pts_r[1].reshape(X3.shape)
    Z = pts_r[2].reshape(X3.shape)

    quads, depths, nzs = [], [], []
    for i in range(n_v - 1):
        for j in range(n_u - 1):
            q = np.array([[X[i,j],Y[i,j]], [X[i,j+1],Y[i,j+1]],
                          [X[i+1,j+1],Y[i+1,j+1]], [X[i+1,j],Y[i+1,j]]])
            d = 0.25*(Z[i,j]+Z[i,j+1]+Z[i+1,j+1]+Z[i+1,j])
            e1 = [X[i,j+1]-X[i,j], Y[i,j+1]-Y[i,j], Z[i,j+1]-Z[i,j]]
            e2 = [X[i+1,j]-X[i,j], Y[i+1,j]-Y[i,j], Z[i+1,j]-Z[i,j]]
            nrm = np.cross(e1, e2)
            quads.append(q); depths.append(d)
            nzs.append(abs(nrm[2]) / (np.linalg.norm(nrm) + 1e-12))
    return quads, np.array(depths), np.array(nzs)

# -- Surface renderer (painter's algorithm) ---------------------------------

def _draw_surface(ax, quads, depths, cx, cy, scale, cmap, *,
                  alpha_front=0.92, alpha_back=0.45, edge_alpha=0.12,
                  edge_lw=0.15, tilt_deg=0.0, clip_radius=None,
                  zorder=5, normal_zs=None, normal_mix=0.45,
                  rasterize=False):
    if not quads:
        return
    all_pts = np.concatenate(quads, axis=0)
    max_xy = max(np.max(np.abs(all_pts[:, 0])),
                 np.max(np.abs(all_pts[:, 1])), 1e-12)
    order = np.argsort(depths)
    d_min, d_max = depths.min(), depths.max()
    d_range = d_max - d_min + 1e-12
    ca, sa = (np.cos(np.deg2rad(tilt_deg)), np.sin(np.deg2rad(tilt_deg))) \
             if tilt_deg else (1.0, 0.0)
    verts, fc, ec = [], [], []
    for idx in order:
        q = quads[idx].copy()
        q[:, 0] = q[:, 0] / max_xy * scale
        q[:, 1] = q[:, 1] / max_xy * scale
        if tilt_deg:
            xr = ca*q[:,0] - sa*q[:,1]; yr = sa*q[:,0] + ca*q[:,1]
            q[:,0], q[:,1] = xr, yr
        q[:,0] += cx; q[:,1] += cy
        verts.append(q)
        t = (depths[idx] - d_min) / d_range
        t_mod = t*(1-normal_mix) + normal_zs[idx]*normal_mix if normal_zs is not None else t
        rgba = np.array(cmap(np.clip(t_mod, 0, 1)))
        rgba[3] = alpha_back + (alpha_front - alpha_back) * (0.3 + 0.7*t)
        fc.append(rgba)
        e = rgba.copy(); e[3] = edge_alpha * (0.2 + 0.8*t)
        ec.append(e)
    pc = PolyCollection(verts, facecolors=fc, edgecolors=ec,
                        linewidths=edge_lw, zorder=zorder, antialiaseds=True,
                        rasterized=rasterize)
    ax.add_collection(pc)
    if clip_radius is not None:
        from matplotlib.patches import Circle
        cc = Circle((cx, cy), clip_radius, transform=ax.transData,
                     fill=False, edgecolor="none")
        ax.add_patch(cc); cc.set_visible(False); pc.set_clip_path(cc)


def draw_calabi_yau_surface(ax, cx, cy, scale, **kw):
    d = dict(alpha_front=0.97, alpha_back=0.38, edge_lw=0.06, edge_alpha=0.05,
             n_deg=7, n_u=65, n_v=65, view_alpha=0.62,
             rot_x=40.0, rot_y=-30.0, rot_z=15.0,
             tilt_deg=0.0, clip_radius=None, zorder=5, normal_mix=0.50,
             rasterize=False)
    d.update(kw)
    mk = {k: d.pop(k) for k in ['n_deg','n_u','n_v','view_alpha','rot_x','rot_y','rot_z']}
    q, dp, nz = calabi_yau_mesh(**mk)
    _draw_surface(ax, q, dp, cx, cy, scale, cy_cmap(), normal_zs=nz, **d)


def draw_enneper_surface(ax, cx, cy, scale, **kw):
    d = dict(alpha_front=0.96, alpha_back=0.35, edge_lw=0.06, edge_alpha=0.05,
             n_u=80, n_v=80, u_max=1.9, v_max=1.9,
             rot_x=-25.0, rot_y=35.0, rot_z=10.0,
             tilt_deg=0.0, clip_radius=None, zorder=5, normal_mix=0.50,
             rasterize=False)
    d.update(kw)
    mk = {k: d.pop(k) for k in ['n_u','n_v','u_max','v_max','rot_x','rot_y','rot_z']}
    q, dp, nz = enneper_mesh(**mk)
    _draw_surface(ax, q, dp, cx, cy, scale, en_cmap(), normal_zs=nz, **d)

# -- Wireframe (title-page background only) --------------------------------

def enneper_curves(n_u=60, n_v=10, u_max=1.4, v_max=1.4):
    curves = []
    for v in np.linspace(-v_max, v_max, n_v):
        u = np.linspace(-u_max, u_max, n_u)
        curves.append((u - u**3/3 + u*v**2, v - v**3/3 + v*u**2, u**2 - v**2))
    for uf in np.linspace(-u_max, u_max, n_v):
        v = np.linspace(-v_max, v_max, n_u)
        curves.append((uf - uf**3/3 + uf*v**2, v - v**3/3 + v*uf**2, uf**2 - v**2))
    return curves


def _draw_curves_lc(ax, curves, cx, cy, scale, cmap, *,
                    alpha=0.80, alpha_back=None, lw=0.80, zorder=5, tilt_deg=0.0):
    if not curves: return
    max_xy = float(max(np.max(np.concatenate([np.abs(c[0]) for c in curves])),
                       np.max(np.concatenate([np.abs(c[1]) for c in curves])), 1e-12))
    all_z = np.concatenate([c[2] for c in curves])
    z_min, z_range = float(all_z.min()), float(all_z.max() - all_z.min() + 1e-12)
    ca, sa = (np.cos(np.deg2rad(tilt_deg)), np.sin(np.deg2rad(tilt_deg))) if tilt_deg else (1,0)
    if alpha_back is None: alpha_back = alpha
    segs, cols = [], []
    for x, y, z in curves:
        xs, ys = x/max_xy*scale, y/max_xy*scale
        if tilt_deg: xs, ys = ca*xs - sa*ys, sa*xs + ca*ys
        xs += cx; ys += cy
        pts = np.column_stack([xs, ys])
        seg = np.stack([pts[:-1], pts[1:]], axis=1)
        d = (0.5*(z[:-1]+z[1:]) - z_min) / z_range
        rgba = cmap(d); rgba[:, 3] = alpha_back + (alpha - alpha_back)*d
        segs.append(seg); cols.append(rgba)
    ax.add_collection(LineCollection(np.concatenate(segs), colors=np.concatenate(cols),
                                     linewidths=lw, capstyle="round", zorder=zorder))

# -- Typography -------------------------------------------------------------

def T(ax, x, y, s, *, size, color, weight="normal", style="normal",
      family="serif", ha="center", va="center", alpha=1.0, zorder=10):
    fam = SERIF if family == "serif" else SANS
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color,
                   fontweight=weight, fontstyle=style, family=fam,
                   alpha=alpha, zorder=zorder)

def hairline(ax, x1, x2, y, color=INK_DEEP, alpha=0.55, lw=0.7, zorder=10):
    ax.plot([x1, x2], [y, y], color=color, alpha=alpha, linewidth=lw, zorder=zorder)

def _wrap(s, width=56):
    out = []
    for para in s.split("\n"):
        if not para.strip(): out.append(""); continue
        words, cur = para.split(), ""
        for w in words:
            if len(cur)+len(w)+1 <= width: cur = (cur+" "+w).strip()
            else: out.append(cur); cur = w
        if cur: out.append(cur)
    return out

# -- Page layouts -----------------------------------------------------------

# -- Shared face / spine renderers (single source of truth) -----------------
#
# All formats (standalone front, standalone back, wrap-around print covers,
# and the PDF/X-1a compatible cover) render their front face / back face /
# spine through THESE helpers.  This guarantees figures, positions, font
# sizes, and patterns are identical across every PDF that the script emits.

def _render_front_content(ax, x0, y0, w, h, *, title_pre, title_main,
                          subtitle, author, rasterize=False):
    """Draw the front-face content (titles, central figure, author).

    Does NOT paint a sky background — the caller is responsible for that
    so the same helper can be reused on top of either a per-face sky
    (standalone) or a continuous wrap-around sky.
    """
    cx = x0 + w / 2.0
    # Title block nudged slightly DOWN (was 0.910/0.840/0.778/0.754) so it
    # sits a touch lower from the trim top for a more balanced, elegant feel.
    T(ax, cx, y0 + h * 0.890, title_pre,
      size=w * 2.55, color=INK_DEEP, style="italic")
    T(ax, cx, y0 + h * 0.820, title_main,
      size=w * 6.40, color=INK_DEEP, weight="bold")
    hairline(ax, x0 + w * 0.32, x0 + w * 0.68, y0 + h * 0.758,
             color=INK_DEEP, alpha=0.60)
    T(ax, cx, y0 + h * 0.734, subtitle,
      size=w * 1.65, color=INK_DEEP, style="italic")
    # Central Calabi-Yau — slightly smaller than before for a more
    # balanced front cover.
    draw_calabi_yau_surface(ax, cx, y0 + h * 0.40, w * 0.34,
                            tilt_deg=12.0, rasterize=rasterize)
    # Author nudged slightly UP (was 0.100) so the name sits a little higher,
    # decently above the trim and balancing the lowered title block.
    T(ax, cx, y0 + h * 0.120, author,
      size=w * 2.05, color=INK_DEEP, weight="bold")


def _render_back_content(ax, x0, y0, w, h, *, blurb, rasterize=False):
    """Draw the back-face content (title rule, Enneper, blurb, ISBN area)."""
    cx = x0 + w / 2.0
    # Full book name (title + subtitle) so the back cover matches the front
    # cover, copyright page, and PDF metadata.
    T(ax, cx, y0 + h * 0.928, "Mathematical Foundations of Trustworthy AI",
      size=w * 1.75, color=INK_DEEP, style="italic")
    T(ax, cx, y0 + h * 0.900, "Theory, Algorithms, and Engineering Principles",
      size=w * 1.18, color=INK_DEEP, style="italic", alpha=0.85)
    hairline(ax, x0 + w * 0.22, x0 + w * 0.78, y0 + h * 0.876,
             color=INK_DEEP, alpha=0.45, lw=0.6)
    draw_enneper_surface(ax, x0 + w * 0.65, y0 + h * 0.70, w * 0.26,
                         alpha_front=0.96, alpha_back=0.45, tilt_deg=8.0,
                         rasterize=rasterize)
    lines = _wrap(blurb, width=52)
    line_h = h * 0.0285
    start_y = y0 + h * 0.60
    for i, ln in enumerate(lines):
        T(ax, cx, start_y - i * line_h, ln,
          size=w * 1.45, color=INK_DEEP, ha="center", va="top")
    ax.add_patch(Rectangle((x0 + w - BARCODE_W - 0.30, y0 + 0.30),
                           BARCODE_W, BARCODE_H,
                           facecolor="white", edgecolor="none", zorder=15))


def _render_spine(ax, sx, y0, spine_w, trim_h, *,
                  title_pre, title_main, author):
    """Draw the spine text (US/UK convention: reads top-to-bottom).

    Layout keeps the pre-title and main title close together as a single
    visual block in the upper third of the spine, with the author near
    the foot — no awkward floating gap between the two title lines.
    All sizes scale with ``spine_w`` so the typography stays balanced
    regardless of page count.
    """
    if spine_w < 0.35:
        return
    cs = sx + spine_w / 2.0
    # (text, y-fraction along spine, size factor, weight, style)
    layout = [
        (title_pre,  0.800, 10.0, "bold", "italic"),
        (title_main, 0.580, 14.5, "bold", "normal"),
        (author,     0.140,  9.5, "bold", "normal"),
    ]
    for txt, yp, sz, wt, st in layout:
        t = ax.text(cs, y0 + trim_h * yp, txt,
                    ha="center", va="center",
                    fontsize=spine_w * sz, color=INK_DEEP,
                    fontweight=wt, fontstyle=st,
                    family=SERIF, zorder=10)
        t.set_rotation(270)
        t.set_rotation_mode("anchor")


def lay_front(ax, x0, y0, w, h, *, title_pre, title_main, subtitle, author,
              seed=11, rasterize=False):
    """Standalone front cover: per-face sky + shared front content."""
    paint_sky(ax, x0, y0, w, h, seed=seed)
    _render_front_content(ax, x0, y0, w, h,
                          title_pre=title_pre, title_main=title_main,
                          subtitle=subtitle, author=author,
                          rasterize=rasterize)


def lay_back(ax, x0, y0, w, h, *, blurb, seed=11, rasterize=False):
    """Standalone back cover: per-face sky + shared back content."""
    paint_sky(ax, x0, y0, w, h, seed=seed)
    _render_back_content(ax, x0, y0, w, h, blurb=blurb, rasterize=rasterize)

# -- PDF generation ---------------------------------------------------------

def _save_fig(out_path, trim_w, trim_h):
    """Create a new figure and axes at the given trim size."""
    fig = plt.figure(figsize=(trim_w, trim_h), dpi=DPI)
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(0, trim_w); ax.set_ylim(0, trim_h)
    ax.set_axis_off(); fig.patch.set_facecolor("white")
    return fig, ax


def make_front_cover(out_path, *, trim_w, trim_h, seed,
                     title_pre, title_main, subtitle, author,
                     rasterize=False):
    fig, ax = _save_fig(out_path, trim_w, trim_h)
    lay_front(ax, 0, 0, trim_w, trim_h, title_pre=title_pre,
              title_main=title_main, subtitle=subtitle, author=author,
              seed=seed, rasterize=rasterize)
    fig.savefig(str(out_path), format="pdf", dpi=DPI,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  -> {Path(out_path).name}")


def make_back_cover(out_path, *, trim_w, trim_h, seed, blurb,
                    rasterize=False):
    fig, ax = _save_fig(out_path, trim_w, trim_h)
    lay_back(ax, 0, 0, trim_w, trim_h, blurb=blurb,
             seed=seed, rasterize=rasterize)
    fig.savefig(str(out_path), format="pdf", dpi=DPI,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  -> {Path(out_path).name}")


def make_print_cover(out_path, *, trim_w, trim_h, spine_w, bleed, seed,
                     title_pre, title_main, subtitle, author, blurb,
                     rasterize=False):
    full_w = 2*trim_w + spine_w + 2*bleed
    full_h = trim_h + 2*bleed
    fig = plt.figure(figsize=(full_w, full_h), dpi=DPI)
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(0, full_w); ax.set_ylim(0, full_h)
    ax.set_axis_off(); fig.patch.set_facecolor("white")
    paint_sky(ax, 0, 0, full_w, full_h, seed=seed, res_x=1600)

    bx, sx, fx, y0 = bleed, bleed+trim_w, bleed+trim_w+spine_w, bleed

    # Front, back, and spine all go through the shared renderers so the
    # wrap-around is pixel-identical (modulo the continuous sky) to the
    # standalone front/back PDFs.
    _render_front_content(ax, fx, y0, trim_w, trim_h,
                          title_pre=title_pre, title_main=title_main,
                          subtitle=subtitle, author=author,
                          rasterize=rasterize)
    _render_back_content(ax, bx, y0, trim_w, trim_h,
                         blurb=blurb, rasterize=rasterize)
    _render_spine(ax, sx, y0, spine_w, trim_h,
                  title_pre=title_pre, title_main=title_main,
                  author=author)

    # Trim guides
    ax.add_patch(Rectangle((bleed, bleed), full_w-2*bleed, full_h-2*bleed,
                           fill=False, edgecolor=INK_DEEP, linewidth=0.20, alpha=0.15, zorder=20))
    for guide_x in (sx, fx):
        ax.plot([guide_x, guide_x], [bleed, full_h-bleed],
                color=INK_DEEP, linewidth=0.20, alpha=0.14, zorder=20)

    fig.savefig(str(out_path), format="pdf", dpi=DPI,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  -> {Path(out_path).name}  ({full_w:.3f}\" x {full_h:.3f}\","
          f" spine {spine_w:.3f}\")")


def make_title_background(out_path, *, trim_w, trim_h, seed):
    """Sky gradient + faint Enneper wireframe for the LaTeX title page."""
    fig, ax = _save_fig(out_path, trim_w, trim_h)
    paint_sky(ax, 0, 0, trim_w, trim_h, seed=seed+5, noise_eps=0.014)
    subtle = LinearSegmentedColormap.from_list("s", [
        (0,"#0c1545"),(0.3,"#3e5890"),(0.6,"#b8cade"),(1,"#f0f4fa")], N=256)
    _draw_curves_lc(ax, enneper_curves(), trim_w*0.50, trim_h*0.82,
                    trim_w*0.18, subtle, alpha=0.45, alpha_back=0.10,
                    lw=0.55, tilt_deg=10)
    fig.savefig(str(out_path), format="pdf", dpi=DPI,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  -> {Path(out_path).name}")

# -- Utilities --------------------------------------------------------------

def _filesize_str(path):
    size = Path(path).stat().st_size
    if size < 1024: return f"{size} B"
    if size < 1024**2: return f"{size/1024:.1f} KB"
    return f"{size/1024**2:.1f} MB"

# -- PDF/X-1a compliant cover (IngramSpark) ---------------------------------

def _ensure_pikepdf():
    """Import pikepdf, installing it first if necessary."""
    try:
        import pikepdf
        return pikepdf
    except ImportError:
        import subprocess, sys
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "pikepdf",
             "--break-system-packages", "-q"])
        import pikepdf
        return pikepdf


def _load_cmyk_icc():
    """Load a real CMYK ICC profile from standard system paths.

    Searches common locations on Windows, Linux, and macOS for a CMYK ICC
    profile (Ghostscript, TeX Live, system colour directories).  Returns
    ``(bytes, filename)`` so the profile can be embedded in the PDF
    OutputIntent.

    If no profile is found the function raises ``RuntimeError`` with
    install instructions.
    """
    import glob, sys

    candidates = []

    if sys.platform == "win32":
        # Ghostscript installs ICC profiles here (version varies)
        candidates += sorted(glob.glob(
            r"C:\Program Files\gs\*\iccprofiles\default_cmyk.icc"))
        candidates += sorted(glob.glob(
            r"C:\Program Files (x86)\gs\*\iccprofiles\default_cmyk.icc"))
        # Windows system colour profile directory
        candidates += sorted(glob.glob(
            r"C:\Windows\System32\spool\drivers\color\*CMYK*.icc"))
        candidates += sorted(glob.glob(
            r"C:\Windows\System32\spool\drivers\color\*cmyk*.icc"))
        # MiKTeX / TeX Live on Windows
        candidates += sorted(glob.glob(
            os.path.expandvars(
                r"%LOCALAPPDATA%\Programs\MiKTeX\tex\generic\colorprofiles\*cmyk*.icc"
            )))
        candidates += sorted(glob.glob(
            r"C:\texlive\*\texmf-dist\tex\generic\colorprofiles\FOGRA*.icc"))
    else:
        # Linux / macOS — Ghostscript
        candidates += [
            "/usr/share/color/icc/ghostscript/default_cmyk.icc",
            "/usr/share/color/icc/ghostscript/ps_cmyk.icc",
        ]
        # TeX Live
        candidates += sorted(glob.glob(
            "/usr/share/texlive/texmf-dist/tex/generic/colorprofiles/*cmyk*.icc"
        ))
        candidates += sorted(glob.glob(
            "/usr/share/texlive/texmf-dist/tex/generic/colorprofiles/FOGRA*.icc"
        ))
        candidates += sorted(glob.glob(
            "/usr/share/color/icc/**/*cmyk*.icc", recursive=True))
        # macOS Homebrew Ghostscript
        candidates += sorted(glob.glob(
            "/usr/local/share/ghostscript/*/iccprofiles/default_cmyk.icc"))
        candidates += sorted(glob.glob(
            "/opt/homebrew/share/ghostscript/*/iccprofiles/default_cmyk.icc"))

    for p in candidates:
        try:
            data = Path(p).read_bytes()
            # Quick sanity check: must have 'acsp' signature and CMYK space
            if len(data) > 128 and data[36:40] == b"acsp" and data[16:20] == b"CMYK":
                return data, Path(p).name
        except OSError:
            continue

    raise RuntimeError(
        "No CMYK ICC profile found on this system.\n"
        "Install Ghostscript to get one:\n"
        "  Windows : https://ghostscript.com  (the installer places ICC\n"
        "            profiles under C:\\Program Files\\gs\\<ver>\\iccprofiles\\)\n"
        "  Linux   : sudo apt install ghostscript\n"
        "  macOS   : brew install ghostscript"
    )


def make_print_cover_compatible(out_path, *, trim_w, trim_h, spine_w, bleed,
                                seed, title_pre, title_main, subtitle, author,
                                blurb):
    """Generate an IngramSpark PDF/X-1a:2001 compliant wrap-around cover.

    Key differences from :func:`make_print_cover`:

    * Fully rasterised at 300 DPI — no transparency, no un-embedded fonts.
    * Converted to CMYK colour space (via Pillow).
    * PDF built from scratch with pikepdf (proper Image XObject + FlateDecode).
    * Proper ``TrimBox`` / ``BleedBox`` metadata.
    * PDF/X-1a ``OutputIntent`` with a real system CMYK ICC profile.
    * Improved spine typography: both title lines are balanced in size.
    * No trim guides (clean for production).
    """
    import io, zlib
    from PIL import Image

    full_w = 2 * trim_w + spine_w + 2 * bleed
    full_h = trim_h + 2 * bleed

    # -- render the full cover with matplotlib (everything rasterised) ------
    fig = plt.figure(figsize=(full_w, full_h), dpi=DPI)
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, full_w); ax.set_ylim(0, full_h)
    ax.set_axis_off(); fig.patch.set_facecolor("white")

    paint_sky(ax, 0, 0, full_w, full_h, seed=seed, res_x=1600)

    bx, sx, fx, y0 = bleed, bleed + trim_w, bleed + trim_w + spine_w, bleed

    # Front, back, and spine all go through the same shared renderers as
    # the raw / print-ready covers, so the PDF/X-1a output is visually
    # identical to the rest of the wrap-around outputs.
    _render_front_content(ax, fx, y0, trim_w, trim_h,
                          title_pre=title_pre, title_main=title_main,
                          subtitle=subtitle, author=author,
                          rasterize=True)
    _render_back_content(ax, bx, y0, trim_w, trim_h,
                         blurb=blurb, rasterize=True)
    _render_spine(ax, sx, y0, spine_w, trim_h,
                  title_pre=title_pre, title_main=title_main,
                  author=author)

    # (no trim guides — clean production file)

    # -- rasterise to in-memory PNG -----------------------------------------
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI,
                facecolor="white", edgecolor="none")
    buf.seek(0)
    plt.close(fig)

    # -- convert RGB → CMYK via ICC colour management -------------------------
    #   Pillow's naive .convert("CMYK") produces washed-out colours because it
    #   uses a simple arithmetic transform.  Instead we use ImageCms with real
    #   ICC profiles (sRGB → CMYK) and a perceptual rendering intent to keep
    #   the cover vivid and true to the on-screen appearance.
    from PIL import ImageCms
    img_rgb = Image.open(buf).convert("RGB")
    icc_data, icc_name = _load_cmyk_icc()

    srgb_profile = ImageCms.createProfile("sRGB")
    cmyk_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_data))
    transform = ImageCms.buildTransform(
        srgb_profile, cmyk_profile, "RGB", "CMYK",
        renderingIntent=ImageCms.Intent.PERCEPTUAL,
    )
    img_cmyk = ImageCms.applyTransform(img_rgb, transform)
    w_px, h_px = img_cmyk.size

    # -- build PDF from scratch with pikepdf --------------------------------
    #    (avoids Pillow's limited PDF writer which causes OOM in Acrobat)
    pikepdf = _ensure_pikepdf()
    pdf = pikepdf.Pdf.new()

    # Compress the raw CMYK raster with zlib (FlateDecode)
    raw = img_cmyk.tobytes()
    compressed = zlib.compress(raw, 6)

    # Create the Image XObject
    img_stream = pikepdf.Stream(pdf, compressed)
    img_stream[pikepdf.Name("/Type")]             = pikepdf.Name("/XObject")
    img_stream[pikepdf.Name("/Subtype")]          = pikepdf.Name("/Image")
    img_stream[pikepdf.Name("/Width")]            = w_px
    img_stream[pikepdf.Name("/Height")]           = h_px
    img_stream[pikepdf.Name("/ColorSpace")]       = pikepdf.Name("/DeviceCMYK")
    img_stream[pikepdf.Name("/BitsPerComponent")] = 8
    img_stream[pikepdf.Name("/Filter")]           = pikepdf.Name("/FlateDecode")

    # Page dimensions in PDF points (72 pt/inch)
    w_pt = full_w * 72.0
    h_pt = full_h * 72.0
    b_pt = bleed * 72.0

    # Content stream: draw the image scaled to the full page
    content = f"q {w_pt:.4f} 0 0 {h_pt:.4f} 0 0 cm /Im0 Do Q"

    # Create page — use add_blank_page then populate it
    pdf.add_blank_page(page_size=(w_pt, h_pt))
    page = pdf.pages[0]
    page[pikepdf.Name("/MediaBox")] = pikepdf.Array([0, 0, w_pt, h_pt])
    page[pikepdf.Name("/BleedBox")] = pikepdf.Array([0, 0, w_pt, h_pt])
    page[pikepdf.Name("/TrimBox")]  = pikepdf.Array([b_pt, b_pt,
                                                      w_pt - b_pt,
                                                      h_pt - b_pt])
    page[pikepdf.Name("/Resources")] = pikepdf.Dictionary({
        "/XObject": pikepdf.Dictionary({
            "/Im0": img_stream,
        }),
    })
    page[pikepdf.Name("/Contents")] = pikepdf.Stream(
        pdf, content.encode("ascii"))

    # -- embed the same CMYK ICC profile in the OutputIntent -----------------
    #    (icc_data and icc_name were loaded earlier for the colour transform)
    icc_stream = pikepdf.Stream(pdf, icc_data)
    icc_stream[pikepdf.Name("/N")] = 4

    pdf.Root[pikepdf.Name("/OutputIntents")] = pikepdf.Array([
        pikepdf.Dictionary({
            "/Type":                      pikepdf.Name("/OutputIntent"),
            "/S":                         pikepdf.Name("/GTS_PDFX"),
            "/OutputConditionIdentifier": pikepdf.String("CGATS TR 001"),
            "/RegistryName":              pikepdf.String("http://www.color.org"),
            "/Info":                      pikepdf.String(icc_name),
            "/DestOutputProfile":         icc_stream,
        })
    ])

    # PDF/X-1a Info-dict entries
    if pikepdf.Name("/Info") not in pdf.trailer:
        pdf.trailer[pikepdf.Name("/Info")] = pdf.make_indirect(
            pikepdf.Dictionary())
    info = pdf.trailer[pikepdf.Name("/Info")]
    info[pikepdf.Name("/GTS_PDFXVersion")]     = pikepdf.String(
        "PDF/X-1a:2001")
    info[pikepdf.Name("/GTS_PDFXConformance")] = pikepdf.String(
        "PDF/X-1a:2001")
    info[pikepdf.Name("/Trapped")]             = pikepdf.Name("/False")
    info[pikepdf.Name("/Title")]               = pikepdf.String(
        "Mathematical Foundations of Trustworthy AI: "
        "Theory, Algorithms, and Engineering Principles")

    pdf.save(str(out_path))
    pdf.close()

    print(f"  -> {Path(out_path).name}  (PDF/X-1a:2001, CMYK, "
          f"{full_w:.3f}\" x {full_h:.3f}\", spine {spine_w:.3f}\","
          f" ICC: {icc_name})")


# -- Driver -----------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Generate covers for 'Mathematical Foundations of Trustworthy AI'.")
    p.add_argument("--trim", nargs=2, type=float, default=[7.0, 10.0], metavar=("W","H"),
                   help="Trim size in inches (default: 7 x 10, matching the book interior).")
    p.add_argument("--pages", type=int, default=300,
                   help="Interior page count, used only to size the wrap-around spine "
                        "(IngramSpark recomputes the final spine from page count + paper stock).")
    p.add_argument("--paper-thickness", type=float, default=0.00225)
    p.add_argument("--bleed", type=float, default=0.125)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--raw", "-r", action="store_true",
                   help="Only generate raw (full-vector) PDFs")
    args = p.parse_args()

    trim_w, trim_h = args.trim
    spine_w = max(0.08, args.pages * args.paper_thickness)
    out = args.out; out.mkdir(parents=True, exist_ok=True)

    title_pre  = "Mathematical Foundations of"
    title_main = "Trustworthy AI"
    subtitle   = "Theory, Algorithms, and Engineering Principles"
    author     = "Aizierjiang Aiersilan"
    blurb = (
        "As artificial intelligence enters domains where errors "
        "carry real consequences, the need for systems that are "
        "provably robust, fair, private, and interpretable has "
        "become urgent.\n\n"
        "This book provides a rigorous, self-contained treatment "
        "of the mathematical foundations underlying every major "
        "dimension of Trustworthy AI -- from statistical learning "
        "theory and adversarial robustness to causal inference, "
        "federated learning, and safe reinforcement learning.\n\n"
        "Every result is supported by detailed proofs, worked "
        "examples, algorithms, and exercises, making this work "
        "suitable as both a graduate textbook and a reference "
        "for researchers and practitioners."
    )

    cover_kw = dict(trim_w=trim_w, trim_h=trim_h, seed=args.seed,
                    title_pre=title_pre, title_main=title_main,
                    subtitle=subtitle, author=author)
    print_kw = dict(**cover_kw, spine_w=spine_w, bleed=args.bleed, blurb=blurb)

    mode = "raw only" if args.raw else "raw + print-ready"
    print(f"Generating covers ({mode})...")
    print(f"  trim: {trim_w:.3f}\" x {trim_h:.3f}\"  spine: {spine_w:.3f}\"  ({args.pages} pp)")

    # -- Raw PDFs (full vector, archival quality) --
    raw = {}
    raw["front"] = out / "front_cover_raw.pdf"
    make_front_cover(raw["front"], **cover_kw, rasterize=False)

    raw["back"] = out / "back_cover_raw.pdf"
    make_back_cover(raw["back"], trim_w=trim_w, trim_h=trim_h,
                    seed=args.seed, blurb=blurb, rasterize=False)

    raw["print"] = out / "print_cover_raw.pdf"
    make_print_cover(raw["print"], **print_kw, rasterize=False)

    make_title_background(out / "background.pdf",
                          trim_w=trim_w, trim_h=trim_h, seed=args.seed)

    print("\n  Raw sizes:")
    for fp in raw.values():
        print(f"    {fp.name:28s}  {_filesize_str(fp)}")

    # -- Print-ready PDFs (surfaces rasterised at 300 DPI, text stays vector) --
    if not args.raw:
        print("\n  Generating print-ready (rasterised surfaces, vector text)...")
        pr = {}
        pr["front"] = out / "front_cover.pdf"
        make_front_cover(pr["front"], **cover_kw, rasterize=True)

        pr["back"] = out / "back_cover.pdf"
        make_back_cover(pr["back"], trim_w=trim_w, trim_h=trim_h,
                        seed=args.seed, blurb=blurb, rasterize=True)

        pr["print"] = out / "print_cover.pdf"
        make_print_cover(pr["print"], **print_kw, rasterize=True)

        for key in ("front", "back", "print"):
            raw_sz = raw[key].stat().st_size
            cmp_sz = pr[key].stat().st_size
            ratio = f"  ({raw_sz/cmp_sz:.1f}x)" if cmp_sz else ""
            print(f"    {pr[key].name:28s}  {_filesize_str(pr[key])}{ratio}")

    # -- IngramSpark PDF/X-1a compliant cover --
    if not args.raw:
        print("\n  Generating IngramSpark PDF/X-1a compatible cover...")
        compat = out / "print_cover_compatible.pdf"
        make_print_cover_compatible(compat, **print_kw)
        print(f"    {compat.name:28s}  {_filesize_str(compat)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
