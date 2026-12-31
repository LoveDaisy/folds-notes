#!/usr/bin/env python3
"""Export exact archived folds .npz meshes + analytic curvature trio to OBJ,
and compose the 5 3D Cycles plates with configurable CJK fonts.

Usage:
  # Step 1: Export exact meshes & manifest for remote Blender Cycles rendering
  python code/compose_series_3d.py --export --folds-root FOLDS_CHECKOUT --staging-dir EXPORT_DIR

  # Step 2: Compose final 5 WebP plates from raw Cycles PNGs
  python code/compose_series_3d.py --compose --raw-dir RAW_DIR --out-dir OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FOLDS_ROOT: Path | None = None
OUT_3D_DIR: Path | None = None

# Wonderloom + Museum Studio Palette
BG_DARK = (14, 16, 20)        # #0e1014
BG_CARD = (18, 21, 27)        # #12151b
BORDER_DARK = (42, 48, 60)    # subtle dark hairline
TEXT_LIGHT = (242, 238, 230)  # warm ivory ink on dark
TEXT_MUTED = (168, 174, 186)  # secondary cool-warm gray
TEXT_GOLD = (228, 172, 72)    # #e4ac48 accent gold
TEXT_CORAL = (212, 102, 78)   # warm terracotta highlight
TEXT_BLUE = (118, 168, 214)   # soft Prussian highlight

PAPER_HEX = "#f8f6f1"
PAPER_RGB = (248, 246, 241)
INK_HEX = "#1a2230"
PRUSSIAN_HEX = "#1d3a5c"
VERMILION_HEX = "#b5412f"

SONGTI_PATH = "/System/Library/Fonts/Supplemental/Songti.ttc"
PINGFANG_PATH = "/System/Library/Fonts/PingFang.ttc"


def load_font(family: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load crisp macOS CJK font from TTC with exact face index."""
    if family == "song":
        # Songti.ttc: 0=SC Black, 1=SC Bold, 2=SC Light, 3=SC Regular (verify fallback)
        idx = 1 if bold else 3
        try:
            return ImageFont.truetype(SONGTI_PATH, size=size, index=idx)
        except Exception:
            return ImageFont.truetype(SONGTI_PATH, size=size, index=0)
    else:
        # PingFang.ttc: 0=Regular/Ultralight depending on macOS; let's probe cleanly
        idx = _pingfang_index(bold)
        return ImageFont.truetype(PINGFANG_PATH, size=size, index=idx)


_PF_CACHE: dict[bool, int] = {}


def _pingfang_index(bold: bool) -> int:
    if bold in _PF_CACHE:
        return _PF_CACHE[bold]
    target_styles = ("Semibold", "Medium", "Bold") if bold else ("Regular",)
    for idx in range(20):
        try:
            f = ImageFont.truetype(PINGFANG_PATH, size=24, index=idx)
            fam, style = f.getname()
            if "SC" in fam and any(t in style for t in target_styles):
                _PF_CACHE[bold] = idx
                return idx
        except Exception:
            break
    fallback = 0
    _PF_CACHE[bold] = fallback
    return fallback


# =============================================================================
# OBJ Geometry Helpers (Zero Fabrication — Exact Archived Vertices & Faces)
# =============================================================================

def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, face_groups: dict[str, np.ndarray] | None = None):
    """Write a clean Wavefront OBJ (1-indexed faces). Supports named usemtl groups."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Exported exact mesh for folds series 3D Cycles plates\n"]
    for v in verts:
        lines.append(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
    if face_groups is None:
        for f in faces:
            lines.append(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n")
    else:
        for mat_name, idxs in face_groups.items():
            if len(idxs) == 0:
                continue
            lines.append(f"usemtl {mat_name}\n")
            for fi in idxs:
                f = faces[fi]
                lines.append(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n")
    path.write_text("".join(lines), encoding="utf-8")


def build_tube_mesh(points: np.ndarray, radius: float, closed: bool = False, sides: int = 12):
    """Build a smooth 3D circular tube mesh along a 3D polyline using parallel-transport frames."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    assert n >= 2

    # Compute tangents
    tangents = np.zeros_like(pts)
    if closed:
        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    else:
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        if n > 2:
            tangents[1:-1] = pts[2:] - pts[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents /= np.maximum(norms, 1e-12)

    # Initial frame
    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(t0, ref)
    n0 /= np.linalg.norm(n0)
    b0 = np.cross(t0, n0)

    # Parallel transport frame along curve
    normals = np.zeros_like(pts)
    binormals = np.zeros_like(pts)
    normals[0] = n0
    binormals[0] = b0
    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        v = np.cross(t_prev, t_curr)
        s = np.linalg.norm(v)
        c = float(np.clip(np.dot(t_prev, t_curr), -1.0, 1.0))
        if s < 1e-10:
            normals[i] = normals[i - 1]
        else:
            axis = v / s
            angle = math.atan2(s, c)
            # Rodrigues rotation
            k = axis
            nv = normals[i - 1]
            normals[i] = (
                nv * math.cos(angle)
                + np.cross(k, nv) * math.sin(angle)
                + k * np.dot(k, nv) * (1.0 - math.cos(angle))
            )
            normals[i] -= np.dot(normals[i], t_curr) * t_curr
            normals[i] /= np.linalg.norm(normals[i])
        binormals[i] = np.cross(t_curr, normals[i])

    # If closed, distribute twist smoothly so start/end ring aligns seamlessly
    if closed:
        # Compare last transported frame rotated to t0 against normals[0]
        t_prev, t_curr = tangents[-1], tangents[0]
        v = np.cross(t_prev, t_curr)
        s = np.linalg.norm(v)
        c = float(np.clip(np.dot(t_prev, t_curr), -1.0, 1.0))
        n_end = normals[-1].copy()
        if s >= 1e-10:
            k = v / s
            ang = math.atan2(s, c)
            n_end = (
                n_end * math.cos(ang)
                + np.cross(k, n_end) * math.sin(ang)
                + k * np.dot(k, n_end) * (1.0 - math.cos(ang))
            )
        n_end -= np.dot(n_end, t0) * t0
        n_end /= np.linalg.norm(n_end)
        twist = math.atan2(np.dot(n_end, binormals[0]), np.dot(n_end, normals[0]))
        for i in range(n):
            phi = -twist * (i / float(n))
            cp, sp = math.cos(phi), math.sin(phi)
            ni = cp * normals[i] + sp * binormals[i]
            bi = -sp * normals[i] + cp * binormals[i]
            normals[i] = ni
            binormals[i] = bi

    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = []
    for i in range(n):
        for j in range(sides):
            offset = radius * (cos_a[j] * normals[i] + sin_a[j] * binormals[i])
            verts.append(pts[i] + offset)
    verts = np.asarray(verts, dtype=np.float64)

    faces = []
    n_seg = n if closed else n - 1
    for i in range(n_seg):
        i_next = (i + 1) % n
        row0 = i * sides
        row1 = i_next * sides
        for j in range(sides):
            j_next = (j + 1) % sides
            a = row0 + j
            b = row0 + j_next
            c = row1 + j_next
            d = row1 + j
            faces.append([a, b, c])
            faces.append([a, c, d])

    # End caps for open tubes
    if not closed:
        c0 = len(verts)
        c1 = c0 + 1
        verts = np.vstack([verts, pts[0:1], pts[-1:]])
        for j in range(sides):
            j_next = (j + 1) % sides
            faces.append([c0, j_next, j])
            base = (n - 1) * sides
            faces.append([c1, base + j, base + j_next])

    return verts, np.asarray(faces, dtype=np.int64)


def concat_meshes(mesh_list: list[tuple[np.ndarray, np.ndarray]]):
    all_v = []
    all_f = []
    offset = 0
    for v, f in mesh_list:
        all_v.append(v)
        all_f.append(f + offset)
        offset += len(v)
    return np.vstack(all_v), np.vstack(all_f)


def build_uv_sphere(center: np.ndarray, radius: float, n_u: int = 24, n_v: int = 16):
    verts = []
    for iv in range(n_v + 1):
        theta = math.pi * iv / n_v
        st, ct = math.sin(theta), math.cos(theta)
        for iu in range(n_u):
            phi = 2.0 * math.pi * iu / n_u
            verts.append(center + radius * np.array([st * math.cos(phi), st * math.sin(phi), ct]))
    verts = np.asarray(verts, dtype=np.float64)
    faces = []
    for iv in range(n_v):
        for iu in range(n_u):
            iu_next = (iu + 1) % n_u
            a = iv * n_u + iu
            b = iv * n_u + iu_next
            c = (iv + 1) * n_u + iu_next
            d = (iv + 1) * n_u + iu
            if iv > 0:
                faces.append([a, b, c])
            if iv < n_v - 1:
                faces.append([a, c, d])
    return verts, np.asarray(faces, dtype=np.int64)


# =============================================================================
# Analytic Curvature Trio (Exact Geodesics on Cylinder, Sphere, Saddle)
# =============================================================================

def generate_curvature_trio(out_dir: Path, r_geo: float = 0.46):
    """Generate 3 exact analytic differential-geometry specimens with identical geodesic radius r_geo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}

    # 1. Rolled Paper Cylinder (K = 0): isometric roll of rectangle u in [-0.74, 0.74], v in [-0.66, 0.66]
    R_cyl = 0.56
    nu, nv = 120, 100
    us = np.linspace(-0.74, 0.74, nu)
    vs = np.linspace(-0.66, 0.66, nv)
    U, V = np.meshgrid(us, vs, indexing="ij")
    theta = U / R_cyl
    X = R_cyl * np.sin(theta)
    Y = V
    Z = R_cyl * (np.cos(theta) - 1.0)
    Z -= 0.5 * (Z.min() + Z.max())
    z_shift_cyl = -0.5 * (R_cyl * (np.cos(0.74 / R_cyl) - 1.0) + 0.0)
    verts_cyl = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    faces_cyl = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j
            b = (i + 1) * nv + j
            c = (i + 1) * nv + (j + 1)
            d = i * nv + (j + 1)
            faces_cyl.append([a, b, c])
            faces_cyl.append([a, c, d])
    write_obj(out_dir / "curv_cyl_surface.obj", verts_cyl, np.asarray(faces_cyl, dtype=np.int64))

    def cyl_pt(u, v):
        th = u / R_cyl
        return np.array([R_cyl * math.sin(th), v, R_cyl * (math.cos(th) - 1.0) + z_shift_cyl])

    phis = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    cyl_circle = np.array([cyl_pt(r_geo * math.cos(p), r_geo * math.sin(p)) for p in phis])
    v_cc, f_cc = build_tube_mesh(cyl_circle, radius=0.0125, closed=True, sides=14)
    write_obj(out_dir / "curv_cyl_circle.obj", v_cc, f_cc)

    spokes = []
    for k in range(8):
        p = k * math.pi / 4.0
        ss = np.linspace(0.0, r_geo, 40)
        pts = np.array([cyl_pt(s * math.cos(p), s * math.sin(p)) for s in ss])
        spokes.append(build_tube_mesh(pts, radius=0.0092, closed=False, sides=10))
    v_sp, f_sp = concat_meshes(spokes)
    write_obj(out_dir / "curv_cyl_spokes.obj", v_sp, f_sp)
    v_pin, f_pin = build_uv_sphere(cyl_pt(0.0, 0.0), radius=0.026)
    write_obj(out_dir / "curv_cyl_pin.obj", v_pin, f_pin)
    c_cyl = float(np.linalg.norm(np.roll(cyl_circle, -1, axis=0) - cyl_circle, axis=1).sum())
    info["cylinder"] = {"circumference": c_cyl, "ratio": c_cyl / (2 * math.pi * r_geo)}

    # 2. Spherical Dome (K > 0): radius R_sph = 0.44, cap theta in [0, 1.48 rad]
    R_sph = 0.44
    th_max = 1.46
    nr, nphi = 64, 160
    ths = np.linspace(0.0, th_max, nr)
    phs = np.linspace(0.0, 2.0 * math.pi, nphi, endpoint=False)
    z_mid_sph = 0.5 * R_sph * (1.0 + math.cos(th_max))
    verts_sph = [[0.0, 0.0, R_sph - z_mid_sph]]
    for ir in range(1, nr):
        th = ths[ir]
        st, ct = math.sin(th), math.cos(th)
        for ip in range(nphi):
            ph = phs[ip]
            verts_sph.append([R_sph * st * math.cos(ph), R_sph * st * math.sin(ph), R_sph * ct - z_mid_sph])
    verts_sph = np.asarray(verts_sph, dtype=np.float64)
    faces_sph = []
    # Pole fan
    for ip in range(nphi):
        ip_next = (ip + 1) % nphi
        faces_sph.append([0, 1 + ip, 1 + ip_next])
    for ir in range(1, nr - 1):
        r0 = 1 + (ir - 1) * nphi
        r1 = 1 + ir * nphi
        for ip in range(nphi):
            ip_next = (ip + 1) % nphi
            a, b = r0 + ip, r0 + ip_next
            c, d = r1 + ip_next, r1 + ip
            faces_sph.append([a, d, c])
            faces_sph.append([a, c, b])
    write_obj(out_dir / "curv_sph_surface.obj", verts_sph, np.asarray(faces_sph, dtype=np.int64))

    def sph_pt(s, ph):
        th = s / R_sph
        return np.array([R_sph * math.sin(th) * math.cos(ph), R_sph * math.sin(th) * math.sin(ph), R_sph * math.cos(th) - z_mid_sph])

    sph_circle = np.array([sph_pt(r_geo, p) for p in phis])
    v_sc, f_sc = build_tube_mesh(sph_circle, radius=0.0125, closed=True, sides=14)
    write_obj(out_dir / "curv_sph_circle.obj", v_sc, f_sc)

    spokes = []
    for k in range(8):
        p = k * math.pi / 4.0
        ss = np.linspace(0.0, r_geo, 40)
        pts = np.array([sph_pt(s, p) for s in ss])
        spokes.append(build_tube_mesh(pts, radius=0.0092, closed=False, sides=10))
    v_sp, f_sp = concat_meshes(spokes)
    write_obj(out_dir / "curv_sph_spokes.obj", v_sp, f_sp)
    v_pin, f_pin = build_uv_sphere(sph_pt(0.0, 0.0), radius=0.026)
    write_obj(out_dir / "curv_sph_pin.obj", v_pin, f_pin)
    c_sph = float(np.linalg.norm(np.roll(sph_circle, -1, axis=0) - sph_circle, axis=1).sum())
    info["sphere"] = {"circumference": c_sph, "ratio": c_sph / (2 * math.pi * r_geo)}

    # 3. Hyperbolic Saddle (K < 0): z = a * (x^2 - y^2) parametrized by exact geodesic polar coords (s, phi)!
    a_sad = 1.15
    s_max = 0.68
    n_s_steps = 180
    n_phi_sad = 180
    n_r_rings = 60

    def sad_accel(x, y, vx, vy):
        fx = 2.0 * a_sad * x
        fy = -2.0 * a_sad * y
        denom = 1.0 + fx * fx + fy * fy
        q = (2.0 * a_sad * (vx * vx - vy * vy)) / denom
        return -fx * q, -fy * q

    def trace_geodesic(phi, s_end, n_steps):
        ds = s_end / n_steps
        x, y = 0.0, 0.0
        vx, vy = math.cos(phi), math.sin(phi)
        traj = np.zeros((n_steps + 1, 3), dtype=np.float64)
        for step in range(1, n_steps + 1):
            ax1, ay1 = sad_accel(x, y, vx, vy)
            x2, y2, vx2, vy2 = x + 0.5 * ds * vx, y + 0.5 * ds * vy, vx + 0.5 * ds * ax1, vy + 0.5 * ds * ay1
            ax2, ay2 = sad_accel(x2, y2, vx2, vy2)
            x3, y3, vx3, vy3 = x + 0.5 * ds * vx2, y + 0.5 * ds * vy2, vx + 0.5 * ds * ax2, vy + 0.5 * ds * ay2
            ax3, ay3 = sad_accel(x3, y3, vx3, vy3)
            x4, y4, vx4, vy4 = x + ds * vx3, y + ds * vy3, vx + ds * ax3, vy + ds * ay3
            ax4, ay4 = sad_accel(x4, y4, vx4, vy4)
            x += (ds / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
            y += (ds / 6.0) * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4)
            vx += (ds / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
            vy += (ds / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
            traj[step] = [x, y, a_sad * (x * x - y * y)]
        return traj

    # Rotate saddle so from camera (az=38, elev=39) the front valley opens toward the viewer,
    # keeping all 8 blue spokes and the entire 360° wavy vermilion circle 100% unobstructed!
    rot_ang = math.radians(128.0)
    Rz = np.array([
        [math.cos(rot_ang), -math.sin(rot_ang), 0.0],
        [math.sin(rot_ang),  math.cos(rot_ang), 0.0],
        [0.0, 0.0, 1.0],
    ])

    sample_idx = np.linspace(0, n_s_steps, n_r_rings + 1).round().astype(int)
    geo_step_r = int(round(n_s_steps * (r_geo / s_max)))

    verts_sad = [[0.0, 0.0, 0.0]]
    sad_circle = []
    ring_grid = np.zeros((n_r_rings, n_phi_sad, 3), dtype=np.float64)

    for ip in range(n_phi_sad):
        ph = 2.0 * math.pi * ip / n_phi_sad
        traj = trace_geodesic(ph, s_max, n_s_steps) @ Rz.T
        for ir in range(1, n_r_rings + 1):
            ring_grid[ir - 1, ip] = traj[sample_idx[ir]]
        sad_circle.append(traj[geo_step_r])

    for ir in range(n_r_rings):
        for ip in range(n_phi_sad):
            verts_sad.append(ring_grid[ir, ip])
    verts_sad = np.asarray(verts_sad, dtype=np.float64)

    faces_sad = []
    for ip in range(n_phi_sad):
        ip_next = (ip + 1) % n_phi_sad
        faces_sad.append([0, 1 + ip, 1 + ip_next])
    for ir in range(n_r_rings - 1):
        r0 = 1 + ir * n_phi_sad
        r1 = 1 + (ir + 1) * n_phi_sad
        for ip in range(n_phi_sad):
            ip_next = (ip + 1) % n_phi_sad
            a, b = r0 + ip, r0 + ip_next
            c, d = r1 + ip_next, r1 + ip
            faces_sad.append([a, d, c])
            faces_sad.append([a, c, b])
    write_obj(out_dir / "curv_sad_surface.obj", verts_sad, np.asarray(faces_sad, dtype=np.int64))

    sad_circle = np.asarray(sad_circle, dtype=np.float64)
    v_dc, f_dc = build_tube_mesh(sad_circle, radius=0.0125, closed=True, sides=14)
    write_obj(out_dir / "curv_sad_circle.obj", v_dc, f_dc)

    spokes = []
    for k in range(8):
        ph = k * math.pi / 4.0
        traj = trace_geodesic(ph, r_geo, 60) @ Rz.T
        spokes.append(build_tube_mesh(traj, radius=0.0092, closed=False, sides=10))
    v_sp, f_sp = concat_meshes(spokes)
    write_obj(out_dir / "curv_sad_spokes.obj", v_sp, f_sp)
    v_pin, f_pin = build_uv_sphere(np.array([0.0, 0.0, 0.0]), radius=0.026)
    write_obj(out_dir / "curv_sad_pin.obj", v_pin, f_pin)
    c_sad = float(np.linalg.norm(np.roll(sad_circle, -1, axis=0) - sad_circle, axis=1).sum())
    info["saddle"] = {"circumference": c_sad, "ratio": c_sad / (2 * math.pi * r_geo)}

    print("[export] Curvature trio verified:", json.dumps(info, indent=2))
    return info


# =============================================================================
# Step 1: Export Exact Archived .npz Meshes + Manifest for Blender Cycles
# =============================================================================

def export_all(staging_dir: Path):
    staging_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = staging_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    jobs = []

    # -------------------------------------------------------------------------
    # Plate 1: ep2_restarts (legacy beta=0.0002 g=0.03 frame 0 vs restart frame 2)
    # -------------------------------------------------------------------------
    d_leg = np.load(FOLDS_ROOT / "data/results/v1/legacy/beta-0.0002/history.npz")
    d_res = np.load(FOLDS_ROOT / "data/results/v1/diagnosis/restart-0.0002-0.03/history.npz")
    p1_files = []
    for tag, P, F in [
        ("p1_legacy", d_leg["P"][0], d_leg["F"]),
        ("p1_restart", d_res["P"][2], d_res["F"]),
    ]:
        out_obj = meshes_dir / f"{tag}.obj"
        write_obj(out_obj, P, F)
        p1_files.append(f"meshes/{tag}.obj")

    # Shared camera across both p1 meshes
    jobs.append({
        "group": "ep2_restarts",
        "res": [640, 560],
        "azimuth": 36.0,
        "elevation": 19.0,
        "lens": 55.0,
        "fill_ratio": 0.87,
        "thickness": 0.015,
        "subsurf": 1,
        "shader": "terracotta_porcelain",
        "items": [
            {"id": "p1_legacy", "mesh": "meshes/p1_legacy.obj"},
            {"id": "p1_restart", "mesh": "meshes/p1_restart.obj"},
        ],
    })

    # -------------------------------------------------------------------------
    # Plate 2: ep2_seeds (all 9 runs at g=0.18, frame 6, identical camera & z color)
    # -------------------------------------------------------------------------
    p2_items = []
    z_abs_max = 0.0
    for b in ["50u", "200u", "800u"]:
        for s in ["7", "19", "41"]:
            d = np.load(FOLDS_ROOT / f"experiments/ring/data/v1/runs/map-b{b}-s{s}/history.npz")
            P = d["P"][6]
            F = d["F"]
            z_abs_max = max(z_abs_max, float(np.abs(P[:, 2]).max()))
            tag = f"p2_b{b}_s{s}"
            write_obj(meshes_dir / f"{tag}.obj", P, F)
            p2_items.append({"id": tag, "mesh": f"meshes/{tag}.obj"})

    jobs.append({
        "group": "ep2_seeds",
        "res": [540, 390],
        "azimuth": 36.0,
        "elevation": 30.0,
        "lens": 55.0,
        "fill_ratio": 0.84,
        "thickness": 0.012,
        "subsurf": 1,
        "shader": "height_ceramic",
        "z_limit": round(z_abs_max * 0.96, 4),  # symmetric across all 9 cells
        "items": p2_items,
    })

    # -------------------------------------------------------------------------
    # Plate 3: ep2_fork_grid (edge & broad at q=0.06,0.08,0.10,0.12 -> frames 2,3,4,5)
    # -------------------------------------------------------------------------
    p3_items = []
    for arm in ["edge", "broad"]:
        d = np.load(FOLDS_ROOT / f"experiments/fork/data/v1/runs/{arm}/history.npz")
        X, F = d["X"], d["F"]
        n = 192
        inner_idx = int(np.argmin(np.abs(np.linalg.norm(X[::n], axis=1) - 0.8)))
        inner_vids = np.arange(inner_idx * n, (inner_idx + 1) * n)
        for fr in [2, 3, 4, 5]:
            P = d["P"][fr]
            tag = f"p3_{arm}_f{fr}"
            write_obj(meshes_dir / f"{tag}.obj", P, F)
            ring_pts = P[inner_vids]
            v_ring, f_ring = build_tube_mesh(ring_pts, radius=0.0124, closed=True, sides=14)
            write_obj(meshes_dir / f"{tag}_ring.obj", v_ring, f_ring)
            p3_items.append({
                "id": tag,
                "mesh": f"meshes/{tag}.obj",
                "overlays": [
                    {"mesh": f"meshes/{tag}_ring.obj", "shader": "inlaid_gold_bright"},
                ],
            })

    jobs.append({
        "group": "ep2_fork_grid",
        "res": [470, 360],
        "azimuth": 36.0,
        "elevation": 30.0,
        "lens": 55.0,
        "fill_ratio": 0.84,
        "thickness": 0.010,
        "subsurf": 1,
        "shader": "fork_height_ceramic",
        "lighting": "fork_raking",
        "z_limit": 0.20,
        "items": p3_items,
    })

    # -------------------------------------------------------------------------
    # Plate 4: ep3_refinement_detail (96x28 vs 144x42 at q=0.24 frame 7, r<0.22)
    # -------------------------------------------------------------------------
    center = np.array([-0.5676728540189356, 0.9117233056793821], dtype=np.float64)
    p4_items = []
    for tag, rel in [
        ("p4_coarse", "experiments/overfold/data/v3/narrow/history.npz"),
        ("p4_refined", "experiments/refinement/data/v1/narrow/history.npz"),
    ]:
        d = np.load(FOLDS_ROOT / rel)
        X, F, P = d["X"], d["F"], d["P"][7]
        fc = X[F].mean(axis=1)
        dist = np.linalg.norm(fc - center, axis=1)
        keep_idx = np.flatnonzero(dist < 0.22)

        # Remap vertices compactly to only those used by keep_idx
        sub_F_orig = F[keep_idx]
        used_verts, inv = np.unique(sub_F_orig.ravel(), return_inverse=True)
        sub_P = P[used_verts]
        sub_F = inv.reshape(-1, 3)

        # Face normals on actual deformed 3D patch
        tri = sub_P[sub_F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        is_down = nrm[:, 2] < 0.0
        is_core = dist[keep_idx] < 0.06

        # Material groups matching exact physical definition
        grp_core_up = np.flatnonzero(is_core & (~is_down))
        grp_core_down = np.flatnonzero(is_core & is_down)
        grp_ctx_up = np.flatnonzero((~is_core) & (~is_down))
        grp_ctx_down = np.flatnonzero((~is_core) & is_down)

        write_obj(
            meshes_dir / f"{tag}.obj",
            sub_P,
            sub_F,
            face_groups={
                "core_gold_up": grp_core_up,
                "core_gold_down": grp_core_down,
                "ctx_slate_up": grp_ctx_up,
                "ctx_coral_down": grp_ctx_down,
            },
        )
        p4_items.append({"id": tag, "mesh": f"meshes/{tag}.obj"})

    jobs.append({
        "group": "ep3_refinement_detail",
        "res": [860, 650],
        "azimuth": 32.0,
        "elevation": 18.0,
        "lens": 55.0,
        "fill_ratio": 0.78,
        "thickness": 0.0032,
        "subsurf": 0,
        "edge_split_deg": 30.0,
        "shader": "refinement_multi",
        "shared_world_origin": True,
        "items": p4_items,
    })

    # -------------------------------------------------------------------------
    # Plate 5: ep4_curvature_trio (Cylinder K=0, Sphere K>0, Saddle K<0)
    # -------------------------------------------------------------------------
    curv_info = generate_curvature_trio(meshes_dir, r_geo=0.46)
    (staging_dir / "curvature_info.json").write_text(json.dumps(curv_info, indent=2), encoding="utf-8")
    jobs.append({
        "group": "ep4_curvature_trio",
        "res": [680, 560],
        "azimuth": 38.0,
        "elevation": 39.0,
        "lens": 55.0,
        "fill_ratio": 0.81,
        "thickness": 0.016,
        "subsurf": 0,
        "shader": "cream_porcelain",
        "items": [
            {
                "id": "p5_cylinder",
                "mesh": "meshes/curv_cyl_surface.obj",
                "overlays": [
                    {"mesh": "meshes/curv_cyl_circle.obj", "shader": "inlaid_vermilion"},
                    {"mesh": "meshes/curv_cyl_spokes.obj", "shader": "inlaid_prussian"},
                    {"mesh": "meshes/curv_cyl_pin.obj", "shader": "inlaid_gold"},
                ],
            },
            {
                "id": "p5_sphere",
                "mesh": "meshes/curv_sph_surface.obj",
                "overlays": [
                    {"mesh": "meshes/curv_sph_circle.obj", "shader": "inlaid_vermilion"},
                    {"mesh": "meshes/curv_sph_spokes.obj", "shader": "inlaid_prussian"},
                    {"mesh": "meshes/curv_sph_pin.obj", "shader": "inlaid_gold"},
                ],
            },
            {
                "id": "p5_saddle",
                "mesh": "meshes/curv_sad_surface.obj",
                "overlays": [
                    {"mesh": "meshes/curv_sad_circle.obj", "shader": "inlaid_vermilion"},
                    {"mesh": "meshes/curv_sad_spokes.obj", "shader": "inlaid_prussian"},
                    {"mesh": "meshes/curv_sad_pin.obj", "shader": "inlaid_gold"},
                ],
            },
        ],
    })

    manifest = {"jobs": jobs}
    manifest_path = staging_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(len(j["items"]) for j in jobs)
    print(f"[export] Wrote {total} render items across {len(jobs)} plates to {manifest_path}")


# =============================================================================
# Step 2: Compose 5 Museum-Grade WebP Plates Locally on Mac
# =============================================================================

def paste_rgba_on_dark(canvas: Image.Image, png_path: Path, box: tuple[int, int, int, int], glow: bool = True):
    """Composite a transparent Cycles RGBA PNG cleanly into box=(x0, y0, w, h) with subtle studio vignette."""
    x0, y0, w, h = box
    if glow:
        # Whisper-soft radial studio highlight behind specimen
        yy, xx = np.mgrid[0:h, 0:w]
        nx = (xx - 0.5 * w) / (0.48 * w)
        ny = (yy - 0.5 * h) / (0.48 * h)
        r2 = nx * nx + ny * ny
        falloff = np.exp(-1.9 * r2)
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        for c, (base, boost) in enumerate(zip(BG_DARK, (14, 17, 23))):
            bg[:, :, c] = np.clip(base + falloff * boost, 0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(bg, mode="RGB"), (x0, y0))

    im = Image.open(png_path).convert("RGBA")
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    canvas.paste(im, (x0, y0), im)


def draw_centered(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font, fill):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw // 2, y), text, font=font, fill=fill)


def save_webp(img: Image.Image, out_path: Path, quality: int = 92):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="WEBP", quality=quality, method=6)
    kb = out_path.stat().st_size / 1024.0
    if kb > 395.0:
        img.save(out_path, format="WEBP", quality=86, method=6)
        kb = out_path.stat().st_size / 1024.0
    print(f"[compose] Saved {out_path.name} ({img.size[0]}x{img.size[1]}, {kb:.1f} KB)")


def render_restarts_curve_panel(width: int, height: int) -> Image.Image:
    """Render exact outer-rim height curve on Wonderloom paper #f8f6f1 via matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Match the configured composition font files, including on non-macOS systems.
    font_manager.fontManager.addfont(PINGFANG_PATH)
    font_manager.fontManager.addfont(SONGTI_PATH)
    sans_fam = font_manager.FontProperties(fname=PINGFANG_PATH).get_name()
    serif_fam = font_manager.FontProperties(fname=SONGTI_PATH).get_name()

    d_leg = np.load(FOLDS_ROOT / "data/results/v1/legacy/beta-0.0002/history.npz")
    d_res = np.load(FOLDS_ROOT / "data/results/v1/diagnosis/restart-0.0002-0.03/history.npz")

    bo_l = d_leg["boundary_outer"]
    th_l = d_leg["material_angles"][bo_l]
    z_l = d_leg["P"][0, bo_l, 2]
    ord_l = np.argsort(th_l)
    th_l = np.r_[th_l[ord_l], th_l[ord_l[0]] + 2.0 * math.pi]
    z_l = np.r_[z_l[ord_l], z_l[ord_l[0]]]

    bo_r = d_res["boundary_outer"]
    th_r = d_res["material_angles"][bo_r]
    z_r = d_res["P"][2, bo_r, 2]
    ord_r = np.argsort(th_r)
    th_r = np.r_[th_r[ord_r], th_r[ord_r[0]] + 2.0 * math.pi]
    z_r = np.r_[z_r[ord_r], z_r[ord_r[0]]]

    dpi = 200
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor(PAPER_HEX)
    ax.set_facecolor(PAPER_HEX)

    # Zero reference line & grid
    ax.axhline(0.0, color="#1a2230", alpha=0.14, lw=0.9, zorder=1)
    ax.grid(True, color="#1a2230", alpha=0.09, lw=0.7, linestyle="-")

    # Curves
    ax.fill_between(th_r, 0.0, z_r, color=VERMILION_HEX, alpha=0.10, zorder=2)
    ax.plot(th_l, z_l, color="#6b7482", lw=1.7, linestyle="--", dashes=(5, 3.5), label="原路径近乎平坦", zorder=3)
    ax.plot(th_r, z_r, color=VERMILION_HEX, lw=2.35, label="轻推重松弛 · 五波", zorder=4)

    ax.set_xlim(0.0, 2.0 * math.pi)
    ax.set_ylim(-0.054, 0.060)
    ax.set_xticks([0, math.pi / 2, math.pi, 1.5 * math.pi, 2.0 * math.pi])
    ax.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"], fontsize=9.8, color=INK_HEX, fontfamily=sans_fam)
    ax.set_yticks([-0.04, -0.02, 0.0, 0.02, 0.04])
    ax.set_yticklabels(["-0.04", "-0.02", "0.00", "+0.02", "+0.04"], fontsize=9.3, color=INK_HEX, fontfamily=sans_fam)

    ax.set_xlabel("原始材料角（弧度）", fontsize=10.5, color=INK_HEX, fontfamily=sans_fam, labelpad=8)
    ax.set_ylabel("外缘高度 / 初始外半径", fontsize=10.2, color=INK_HEX, fontfamily=sans_fam, labelpad=8)
    ax.set_title("外缘真实高度剖面（无透视）", fontsize=13.5, color=INK_HEX, fontfamily=serif_fam, fontweight="bold", pad=14)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#1a2230")
        ax.spines[spine].set_alpha(0.32)
        ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(colors=INK_HEX, width=0.8, length=4)

    leg = ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#f8f6f1",
        edgecolor="#d5d0c6",
        framealpha=0.96,
        prop={"family": sans_fam, "size": 9.2},
        borderpad=0.55,
        handlelength=2.1,
    )
    for txt in leg.get_texts():
        txt.set_color(INK_HEX)

    # Subtle RMS callout at bottom-left (cleanly inside axes, zero edge clipping)
    ax.text(
        0.50,
        0.035,
        "RMS：0.000025 → 0.0238（约 950×）",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=PRUSSIAN_HEX,
        fontfamily=sans_fam,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#efeae0", edgecolor="#d5cfc3", lw=0.7),
    )

    fig.subplots_adjust(left=0.26, right=0.95, top=0.85, bottom=0.17)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    im = Image.fromarray(buf[:, :, :3].copy(), mode="RGB")
    plt.close(fig)
    if im.size != (width, height):
        im = im.resize((width, height), Image.Resampling.LANCZOS)
    return im


def compose_ep2_restarts(raw_dir: Path):
    W, H = 1800, 720
    left_w = 1140
    right_w = W - left_w

    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font("song", 28, bold=True)
    f_sub = load_font("sans", 16, bold=False)
    f_cap = load_font("sans", 19, bold=True)
    f_cap_sub = load_font("sans", 15, bold=False)

    # Header on dark left side
    draw.text((38, 28), "同一载荷下的“假平衡”与重松弛分岔", font=f_title, fill=TEXT_LIGHT)
    draw.text((38, 68), "β = 0.0002，g = 0.03 · 统一三维视角与 1:1 真实高度比例", font=f_sub, fill=TEXT_MUTED)

    # Two 3D renders side-by-side
    cell_w, cell_h = 540, 472
    y_img = 112
    x1 = 26
    x2 = x1 + cell_w + 16
    paste_rgba_on_dark(canvas, raw_dir / "p1_legacy.png", (x1, y_img, cell_w, cell_h))
    paste_rgba_on_dark(canvas, raw_dir / "p1_restart.png", (x2, y_img, cell_w, cell_h))

    # Subtle vertical divider between the two 3D cells
    mx = x1 + cell_w + 8
    draw.line([(mx, y_img + 36), (mx, y_img + cell_h - 24)], fill=(36, 42, 54), width=1)

    # Cell captions
    draw_centered(draw, x1 + cell_w // 2, 610, "原路径停机（近乎平坦）", f_cap, TEXT_LIGHT)
    draw_centered(draw, x1 + cell_w // 2, 642, "外缘 RMS = 0.000025 · 仍停在未失稳鞍点附近", f_cap_sub, TEXT_MUTED)

    draw_centered(draw, x2 + cell_w // 2, 610, "同载荷轻推后重松弛（5 道波浪）", f_cap, TEXT_GOLD)
    draw_centered(draw, x2 + cell_w // 2, 642, "外缘 RMS = 0.0238 · 振幅 ±0.0339 · 能量显著下降", f_cap_sub, TEXT_MUTED)

    # Right Wonderloom curve panel
    curve_im = render_restarts_curve_panel(right_w, H)
    canvas.paste(curve_im, (left_w, 0))
    # Crisp seam border between dark studio & warm paper
    draw.line([(left_w, 0), (left_w, H)], fill=(54, 60, 72), width=2)

    save_webp(canvas, OUT_3D_DIR / "ep2_restarts.webp")


def compose_ep2_seeds(raw_dir: Path):
    W, H = 1800, 1420
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font("song", 32, bold=True)
    f_sub = load_font("sans", 17, bold=False)
    f_row = load_font("song", 24, bold=True)
    f_row_note = load_font("sans", 14, bold=False)
    f_cap = load_font("sans", 17, bold=True)
    f_cap_sub = load_font("sans", 14, bold=False)
    f_cbar = load_font("sans", 13, bold=False)

    # Top header
    draw.text((44, 28), "同条件多种子对照：规则相同，波数仍可能分岔", font=f_title, fill=TEXT_LIGHT)
    draw.text((44, 72), "g = 0.18 · 9 组实测网格统一三维尺度与相机视角 · 颜色对应真实外缘高度 z", font=f_sub, fill=TEXT_MUTED)

    # Compact horizontal height colorbar on top-right
    cb_x, cb_y, cb_w, cb_h = 1430, 48, 310, 16
    stops = [
        (0.00, np.array([41, 86, 128])),
        (0.25, np.array([75, 128, 171])),
        (0.50, np.array([236, 230, 218])),
        (0.75, np.array([216, 123, 84])),
        (1.00, np.array([196, 71, 48])),
    ]
    for dx in range(cb_w):
        t = dx / float(cb_w - 1)
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if t0 <= t <= t1:
                u = (t - t0) / (t1 - t0)
                col = tuple(int(round(v)) for v in (c0 * (1 - u) + c1 * u))
                draw.line([(cb_x + dx, cb_y), (cb_x + dx, cb_y + cb_h)], fill=col)
                break
    draw.rectangle([cb_x, cb_y, cb_x + cb_w, cb_y + cb_h], outline=(80, 88, 102), width=1)
    draw.text((cb_x, cb_y - 22), "真实高度 z（低谷 → 中面 → 波峰）", font=f_cbar, fill=TEXT_MUTED)
    draw.text((cb_x - 4, cb_y + cb_h + 6), "−0.27", font=f_cbar, fill=TEXT_BLUE)
    draw_centered(draw, cb_x + cb_w // 2, cb_y + cb_h + 6, "0.00", f_cbar, TEXT_LIGHT)
    draw.text((cb_x + cb_w - 36, cb_y + cb_h + 6), "+0.27", font=f_cbar, fill=TEXT_CORAL)

    draw.line([(44, 108), (W - 44, 108)], fill=BORDER_DARK, width=1)

    rows_meta = [
        ("50u", "β = 0.00005", "种子分岔：4 波 vs 3 波", True, [
            ("7", "种子 7 · 4 波", "RMS = 0.1408", True),
            ("19", "种子 19 · 3 波", "RMS = 0.1941", False),
            ("41", "种子 41 · 3 波", "RMS = 0.1941", False),
        ]),
        ("200u", "β = 0.0002", "三组均稳定停在 5 波", False, [
            ("7", "种子 7 · 5 波", "RMS = 0.1054", False),
            ("19", "种子 19 · 5 波", "RMS = 0.1054", False),
            ("41", "种子 41 · 5 波", "RMS = 0.1054", False),
        ]),
        ("800u", "β = 0.0008", "三组均停在 3 波（差相位）", False, [
            ("7", "种子 7 · 3 波", "RMS = 0.1608", False),
            ("19", "种子 19 · 3 波", "RMS = 0.1608", False),
            ("41", "种子 41 · 3 波", "RMS = 0.1608", False),
        ]),
    ]

    left_margin = 210
    top_start = 122
    row_h = 424
    col_w = (W - left_margin - 44) // 3  # ~515
    img_w, img_h = 490, 354

    for ri, (b_tag, b_label, b_note, is_split_row, cells) in enumerate(rows_meta):
        ry = top_start + ri * row_h
        if ri > 0:
            draw.line([(44, ry - 4), (W - 44, ry - 4)], fill=(30, 35, 45), width=1)

        # Row label on left
        cy = ry + row_h // 2 - 22
        draw.text((44, cy), b_label, font=f_row, fill=TEXT_GOLD if is_split_row else TEXT_LIGHT)
        draw.text((44, cy + 36), b_note, font=f_row_note, fill=TEXT_GOLD if is_split_row else TEXT_MUTED)

        for ci, (s_tag, title_txt, rms_txt, highlight) in enumerate(cells):
            cx0 = left_margin + ci * col_w
            ix = cx0 + (col_w - img_w) // 2
            iy = ry + 6
            paste_rgba_on_dark(canvas, raw_dir / f"p2_b{b_tag}_s{s_tag}.png", (ix, iy, img_w, img_h))

            # Highlight subtle gold frame on the 4-wave outlier cell (b50u s7)
            if highlight:
                draw.rounded_rectangle(
                    [ix + 6, iy + 4, ix + img_w - 6, ry + row_h - 10],
                    radius=10,
                    outline=(180, 134, 56),
                    width=2,
                )

            draw_centered(draw, cx0 + col_w // 2, iy + img_h + 4, title_txt, f_cap, TEXT_GOLD if highlight else TEXT_LIGHT)
            draw_centered(draw, cx0 + col_w // 2, iy + img_h + 29, rms_txt, f_cap_sub, TEXT_MUTED)

    save_webp(canvas, OUT_3D_DIR / "ep2_seeds.webp")


def compose_ep2_fork_grid(raw_dir: Path):
    W, H = 2000, 960
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font("song", 30, bold=True)
    f_sub = load_font("sans", 16, bold=False)
    f_col = load_font("sans", 18, bold=True)
    f_row = load_font("song", 22, bold=True)
    f_row_sub = load_font("sans", 15, bold=False)
    f_badge = load_font("sans", 15, bold=True)

    # Header
    draw.text((44, 24), "宽波上如何长出细褶：同一起点后的两套生长分布", font=f_title, fill=TEXT_LIGHT)
    draw.text((44, 66), "统一三维尺度与相机视角 · 高度着色对应真实 z 值，嵌金圈锁定同一内圈材料圆（r ≈ 0.804）", font=f_sub, fill=TEXT_MUTED)

    # Compact horizontal height colorbar on top-right
    f_cbar = load_font("sans", 13, bold=False)
    cb_x, cb_y, cb_w, cb_h = 1650, 44, 300, 15
    stops = [
        (0.00, np.array([44, 84, 122])),
        (0.25, np.array([82, 126, 165])),
        (0.50, np.array([210, 203, 192])),
        (0.75, np.array([204, 122, 89])),
        (1.00, np.array([190, 82, 56])),
    ]
    for dx in range(cb_w):
        t = dx / float(cb_w - 1)
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if t0 <= t <= t1:
                u = (t - t0) / (t1 - t0)
                col = tuple(int(round(v)) for v in (c0 * (1 - u) + c1 * u))
                draw.line([(cb_x + dx, cb_y), (cb_x + dx, cb_y + cb_h)], fill=col)
                break
    draw.rectangle([cb_x, cb_y, cb_x + cb_w, cb_y + cb_h], outline=(80, 88, 102), width=1)
    draw.text((cb_x, cb_y - 21), "真实高度 z（低谷 → 中面 → 波峰）", font=f_cbar, fill=TEXT_MUTED)
    draw.text((cb_x - 4, cb_y + cb_h + 5), "−0.20", font=f_cbar, fill=TEXT_BLUE)
    draw_centered(draw, cb_x + cb_w // 2, cb_y + cb_h + 5, "0.00", f_cbar, TEXT_LIGHT)
    draw.text((cb_x + cb_w - 36, cb_y + cb_h + 5), "+0.20", font=f_cbar, fill=TEXT_CORAL)

    draw.line([(44, 102), (W - 44, 102)], fill=BORDER_DARK, width=1)

    left_margin = 230
    col_w = (W - left_margin - 36) // 4  # 433
    img_w, img_h = 420, 322

    col_headers = ["q = +6%（共同起点）", "q = +8%", "q = +10%", "q = +12%"]
    for ci, ch in enumerate(col_headers):
        cx = left_margin + ci * col_w + col_w // 2
        draw_centered(draw, cx, 118, ch, f_col, TEXT_GOLD if ci == 0 else TEXT_LIGHT)

    rows = [
        ("edge", "上排：后段集中窄边", "分布 ρ³²（贴近外缘）", True, [
            (2, "内 4 / 外 4 峰", False),
            (3, "内 4 / 外 16 峰", True),
            (4, "内 4 / 外 16 峰", True),
            (5, "内 4 / 外 16 峰", True),
        ]),
        ("broad", "下排：后段继续宽带", "分布 ρ³（全盘铺开）", False, [
            (2, "内 4 / 外 4 峰", False),
            (3, "内 4 / 外 4 峰", False),
            (4, "内 4 / 外 4 峰", False),
            (5, "内 4 / 外 4 峰", False),
        ]),
    ]

    row_starts = [156, 558]
    for ri, (arm, r_title, r_sub, is_edge, cols) in enumerate(rows):
        ry = row_starts[ri]
        if ri == 1:
            draw.line([(44, ry - 12), (W - 44, ry - 12)], fill=(34, 40, 52), width=1)

        # Row title block on left
        cy = ry + 130
        draw.text((40, cy), r_title, font=f_row, fill=TEXT_GOLD if is_edge else TEXT_LIGHT)
        draw.text((40, cy + 34), r_sub, font=f_row_sub, fill=TEXT_MUTED)
        # Small gold swatch reminder in row 1
        if ri == 0:
            draw.ellipse([42, cy + 72, 54, cy + 84], fill=(224, 164, 59))
            draw.text((62, cy + 68), "金圈 = 内圈材料圆", font=load_font("sans", 14), fill=TEXT_GOLD)

        for ci, (fr, badge_txt, is_fine) in enumerate(cols):
            cx0 = left_margin + ci * col_w
            ix = cx0 + (col_w - img_w) // 2
            iy = ry
            paste_rgba_on_dark(canvas, raw_dir / f"p3_{arm}_f{fr}.png", (ix, iy, img_w, img_h))

            # Subtle pill badge below each specimen
            cx = cx0 + col_w // 2
            by = iy + img_h + 10
            pill_bg = (46, 36, 22) if is_fine else (24, 28, 36)
            pill_edge = (182, 134, 56) if is_fine else (52, 60, 74)
            pill_fg = TEXT_GOLD if is_fine else TEXT_MUTED
            bbox = draw.textbbox((0, 0), badge_txt, font=f_badge)
            pw = (bbox[2] - bbox[0]) + 28
            ph = 30
            draw.rounded_rectangle([cx - pw // 2, by, cx + pw // 2, by + ph], radius=15, fill=pill_bg, outline=pill_edge, width=1)
            draw_centered(draw, cx, by + 5, badge_txt, f_badge, pill_fg)

    save_webp(canvas, OUT_3D_DIR / "ep2_fork_grid.webp")


def compose_ep3_refinement_detail(raw_dir: Path):
    W, H = 1800, 860
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font("song", 30, bold=True)
    f_sub = load_font("sans", 16, bold=False)
    f_panel = load_font("sans", 19, bold=True)
    f_panel_sub = load_font("sans", 15, bold=False)
    f_leg = load_font("sans", 15, bold=False)

    # Header
    draw.text((44, 24), "加密网格反例：同一材料区从急折变圆，极值迁至别处", font=f_title, fill=TEXT_LIGHT)
    draw.text((44, 66), "q = +24%（窄边高载荷）· 相同世界坐标相机与 1:1 比例 · 提取旧急折中心 r ≤ 0.22 实际三角片", font=f_sub, fill=TEXT_MUTED)
    draw.line([(44, 102), (W - 44, 102)], fill=BORDER_DARK, width=1)

    # Two side-by-side large renders
    pw, ph = 840, 610
    y_img = 114
    x1, x2 = 44, 916
    paste_rgba_on_dark(canvas, raw_dir / "p4_coarse.png", (x1, y_img, pw, ph))
    paste_rgba_on_dark(canvas, raw_dir / "p4_refined.png", (x2, y_img, pw, ph))

    # Subtle vertical hairline
    draw.line([(W // 2, y_img + 20), (W // 2, y_img + ph - 10)], fill=(38, 44, 56), width=1)

    # Panel captions
    draw_centered(draw, x1 + pw // 2, 732, "96×28 网格｜旧急折处（r ≤ 0.06 金色区）最大折角 135.66°", f_panel, TEXT_CORAL)
    draw_centered(draw, x1 + pw // 2, 762, "局部仅 21 块三角面承接急折，呈现尖锐硬折痕", f_panel_sub, TEXT_MUTED)

    draw_centered(draw, x2 + pw // 2, 732, "144×42 加密网格｜同一材料区变圆至 49.25°", f_panel, TEXT_GOLD)
    draw_centered(draw, x2 + pw // 2, 762, "同一 r ≤ 0.06 金色核心已显著圆滑（全片新极值 135.74° 迁至别处）", f_panel_sub, TEXT_MUTED)

    # Bottom legend strip
    draw.line([(44, 800), (W - 44, 800)], fill=(30, 35, 46), width=1)
    legend_items = [
        ((223, 160, 56), "固定材料核心（r ≤ 0.06，旧急折所在区）"),
        ((186, 196, 210), "周边正向面（nz ≥ 0，0.06 < r ≤ 0.22）"),
        ((199, 84, 56), "周边翻折底面（nz < 0，过折翻转区）"),
    ]
    lx = 240
    ly = 818
    for col, label in legend_items:
        draw.rounded_rectangle([lx, ly + 2, lx + 20, ly + 18], radius=4, fill=col)
        draw.text((lx + 28, ly - 1), label, font=f_leg, fill=TEXT_LIGHT)
        bbox = draw.textbbox((0, 0), label, font=f_leg)
        lx += (bbox[2] - bbox[0]) + 76

    save_webp(canvas, OUT_3D_DIR / "ep3_refinement_detail.webp")


def compose_ep4_curvature_trio(raw_dir: Path):
    W, H = 2100, 820
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font("song", 32, bold=True)
    f_sub = load_font("sans", 16, bold=False)
    f_card_t = load_font("song", 25, bold=True)
    f_card_s = load_font("sans", 16, bold=False)
    f_leg = load_font("sans", 14, bold=False)

    # Header
    draw.text((48, 24), "高斯绝妙定理：只用表面自带的尺子，就能量出内禀曲率 K", font=f_title, fill=TEXT_LIGHT)
    draw.text((48, 68), "三张曲面共享同一三维尺度，从金点出发沿蓝色测地线走相同表面距离 r，围出的朱红测地圆周长 C 截然不同", font=f_sub, fill=TEXT_MUTED)
    draw.line([(48, 106), (W - 48, 106)], fill=BORDER_DARK, width=1)

    panels = [
        ("p5_cylinder", "柱面 · K = 0", "纸卷成筒，表面距离不变（C = 2πr · 实测 1.00×）", TEXT_LIGHT),
        ("p5_sphere",   "球面 · K > 0", "表面向内收拢，周长偏短（C < 2πr · 实测 0.83×）", TEXT_BLUE),
        ("p5_saddle",   "马鞍面 · K < 0", "表面向外舒张，周长富余（C > 2πr · 实测 1.12×）", TEXT_CORAL),
    ]

    pw, ph = 650, 536
    gap = 27
    x_start = (W - (3 * pw + 2 * gap)) // 2
    y_img = 120

    for i, (tag, title_txt, sub_txt, title_col) in enumerate(panels):
        px = x_start + i * (pw + gap)
        paste_rgba_on_dark(canvas, raw_dir / f"{tag}.png", (px, y_img, pw, ph))
        if i > 0:
            vx = px - gap // 2
            draw.line([(vx, y_img + 32), (vx, y_img + ph - 20)], fill=(34, 40, 52), width=1)

        cx = px + pw // 2
        draw_centered(draw, cx, y_img + ph + 16, title_txt, f_card_t, title_col)
        draw_centered(draw, cx, y_img + ph + 54, sub_txt, f_card_s, TEXT_MUTED)

    # Compact legend footer
    draw.line([(48, 766), (W - 48, 766)], fill=(28, 33, 44), width=1)
    leg_items = [
        ((201, 68, 46), "朱红圈：等测地半径 r 的表面测地圆（周长 C）"),
        ((58, 114, 168), "蓝线：8 条等长测地辐条（长度皆为 r）"),
        ((224, 164, 59), "金点：测地圆心"),
    ]
    lx = 360
    ly = 782
    for col, txt in leg_items:
        draw.rounded_rectangle([lx, ly + 2, lx + 18, ly + 16], radius=4, fill=col)
        draw.text((lx + 26, ly - 1), txt, font=f_leg, fill=TEXT_MUTED)
        bbox = draw.textbbox((0, 0), txt, font=f_leg)
        lx += (bbox[2] - bbox[0]) + 68

    save_webp(canvas, OUT_3D_DIR / "ep4_curvature_trio.webp")


def compose_all(raw_dir: Path):
    OUT_3D_DIR.mkdir(parents=True, exist_ok=True)
    compose_ep2_restarts(raw_dir)
    compose_ep2_seeds(raw_dir)
    compose_ep2_fork_grid(raw_dir)
    compose_ep3_refinement_detail(raw_dir)
    compose_ep4_curvature_trio(raw_dir)


def main():
    global FOLDS_ROOT, OUT_3D_DIR, SONGTI_PATH, PINGFANG_PATH
    dispatch = {
        "ep2_restarts": compose_ep2_restarts,
        "ep2_seeds": compose_ep2_seeds,
        "ep2_fork_grid": compose_ep2_fork_grid,
        "ep3_refinement_detail": compose_ep3_refinement_detail,
        "ep4_curvature_trio": compose_ep4_curvature_trio,
    }
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="Export exact meshes & manifest.json (all 5 groups)")
    p.add_argument("--compose", action="store_true", help="Compose final WebP plates from Cycles PNGs")
    p.add_argument("--only", choices=dispatch, help="Single plate to compose; export always exports all groups")
    p.add_argument("--folds-root", type=Path, help="Read-only folds research checkout")
    p.add_argument("--staging-dir", type=Path, help="New mesh export directory")
    p.add_argument("--raw-dir", type=Path, help="Existing textless Cycles PNG directory")
    p.add_argument("--out-dir", type=Path, help="New composed WebP output directory")
    p.add_argument("--serif-font", type=Path, help="CJK serif TTF/OTF/TTC (default: macOS Songti)")
    p.add_argument("--sans-font", type=Path, help="CJK sans TTF/OTF/TTC (default: macOS PingFang)")
    args = p.parse_args()
    if not args.export and not args.compose:
        p.error("Specify --export and/or --compose")
    if args.only and not args.compose:
        p.error("--only applies to --compose; --export exports all groups")
    if args.export and args.staging_dir is None:
        p.error("--export requires --staging-dir")
    if args.compose and (args.raw_dir is None or args.out_dir is None):
        p.error("--compose requires --raw-dir and --out-dir")
    needs_data = args.export or (args.compose and args.only in (None, "ep2_restarts"))
    if needs_data and args.folds_root is None:
        p.error("This operation requires --folds-root")
    FOLDS_ROOT = args.folds_root.resolve() if args.folds_root else None
    outputs = [d.resolve() for d in (args.staging_dir if args.export else None,
                                    args.out_dir if args.compose else None) if d is not None]
    for out in outputs:
        if FOLDS_ROOT and (out == FOLDS_ROOT or FOLDS_ROOT in out.parents):
            p.error("Output directories must be outside the read-only research checkout")
        if out.exists():
            p.error("Output directories must not already exist")
    if args.serif_font:
        SONGTI_PATH = str(args.serif_font.resolve())
    if args.sans_font:
        PINGFANG_PATH = str(args.sans_font.resolve())
    if args.export:
        export_all(args.staging_dir.resolve())
    if args.compose:
        OUT_3D_DIR = args.out_dir.resolve()
        OUT_3D_DIR.mkdir(parents=True)
        for name in ([args.only] if args.only else dispatch):
            dispatch[name](args.raw_dir.resolve())


if __name__ == "__main__":
    main()
