"""Dark robotics-lab 3D isometric renderer (Pillow + NumPy)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ._output import output_path, save_image
from .kinematics import ArmTrace
from .presets import (
    HANDOVER_HALF_WIDTH,
    PRESET_LIST,
    Scenario,
    handover_anchor,
    simulate,
    telemetry,
)

SS = 2  # supersampling factor
BG_TOP = (9, 13, 22)
BG_BOT = (16, 22, 36)


def _font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSansMono.ttf", "DejaVuSans.ttf"]
    for n in names:
        for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
            p = Path(root + n)
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


class Camera:
    def __init__(self, azimuth: float, pitch: float, scale: float, cx: float, cy: float, center=(0.25, 0.0, 0.35)):
        a, e = math.radians(azimuth), math.radians(pitch)
        self.right = np.array([-math.sin(a), math.cos(a), 0.0])
        self.up = np.array([-math.cos(a) * math.sin(e), -math.sin(a) * math.sin(e), math.cos(e)])
        self.fwd = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        self.scale, self.cx, self.cy = scale, cx, cy
        self.center = np.asarray(center, dtype=float)

    def project(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float)) - self.center
        x = self.cx + (p @ self.right) * self.scale
        y = self.cy - (p @ self.up) * self.scale
        return np.stack([x, y], axis=1)

    def depth(self, pts: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(pts) - self.center) @ self.fwd


def _lerp(c1, c2, t):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2, strict=True))


def _background(w: int, h: int) -> Image.Image:
    g = np.linspace(0, 1, h)[:, None, None]
    arr = np.array(BG_TOP)[None, None, :] * (1 - g) + np.array(BG_BOT)[None, None, :] * g
    return Image.fromarray(np.repeat(arr.astype(np.uint8), w, axis=1), "RGB")


def _draw_floor(draw: ImageDraw.ImageDraw, cam: Camera, dual: bool) -> None:
    ext = 1.25
    step = 0.2
    for v in np.arange(-ext, ext + 1e-6, step):
        fade = 1.0 - abs(v) / (ext * 1.3)
        col = _lerp((22, 30, 46), (44, 62, 92), fade)
        a = cam.project([[-ext, v, 0.0], [ext, v, 0.0]])
        b = cam.project([[v, -ext, 0.0], [v, ext, 0.0]])
        draw.line([tuple(a[0]), tuple(a[1])], fill=col, width=SS)
        draw.line([tuple(b[0]), tuple(b[1])], fill=col, width=SS)
    # work table / cell pad
    if dual:
        pass


def _shadow(img: Image.Image, pts: np.ndarray, cam: Camera, width: float) -> None:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    sh = pts.copy()
    sh[:, 2] = 0.0
    p = cam.project(sh)
    d.line([tuple(x) for x in p], fill=(0, 0, 0, 120), width=int(width * 1.1), joint="curve")
    layer = layer.filter(ImageFilter.GaussianBlur(4 * SS))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))


def _cylinder(draw, cam: Camera, p0, p1, radius: float, base=(120, 132, 150)) -> None:
    a = cam.project([p0])[0]
    b = cam.project([p1])[0]
    w = max(2, int(2 * radius * cam.scale))
    d = b - a
    n = np.array([-d[1], d[0]])
    ln = np.linalg.norm(n)
    n = n / ln if ln > 1e-6 else np.array([1.0, 0.0])
    # metallic shading: dark edges, bright off-centre highlight
    steps = max(3, w // 2)
    outline = tuple(int(c * 0.22) for c in base)
    draw.line([tuple(a), tuple(b)], fill=outline, width=w + 3 * SS)
    for pnt in (a, b):
        rr = w / 2 + 1.5 * SS
        draw.ellipse([pnt[0] - rr, pnt[1] - rr, pnt[0] + rr, pnt[1] + rr], fill=outline)
    for k in range(steps, -1, -1):
        t = k / steps
        shade = 0.35 + 0.65 * (1 - t) ** 0.7
        col = tuple(int(c * shade) for c in base)
        off = n * (t * w / 2)
        for sgn in (1, -1):
            o = off * sgn * (1.0 if (n[1] * sgn) < 0 or True else 1.0)
            draw.line([tuple(a + o), tuple(b + o)], fill=col, width=3 * SS if steps > 4 else 2)
    hl = n * (-w * 0.18 if n[1] > 0 else w * 0.18)
    draw.line([tuple(a + hl), tuple(b + hl)], fill=(225, 232, 242), width=max(1, w // 7))
    for p in (a, b):
        r = w / 2
        draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=tuple(int(c * 0.8) for c in base))


def _glow_joint(img: Image.Image, cam: Camera, p, radius_px: float, color) -> None:
    c = cam.project([p])[0]
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    R = radius_px * 2.4
    g.ellipse([c[0] - R, c[1] - R, c[0] + R, c[1] + R], fill=(*color, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(radius_px * 0.9))
    img.paste(Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB"))
    d = ImageDraw.Draw(img)
    r = radius_px
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(28, 34, 46), outline=(200, 210, 225), width=SS)
    ri = r * 0.62
    d.ellipse([c[0] - ri, c[1] - ri, c[0] + ri, c[1] + ri], fill=color)
    rh = ri * 0.35
    d.ellipse([c[0] - ri * 0.5 - rh, c[1] - ri * 0.5 - rh, c[0] - ri * 0.5 + rh, c[1] - ri * 0.5 + rh], fill=(255, 255, 255))


def _torque_color(load: float):
    load = float(np.clip(load, 0, 1))
    if load < 0.5:
        return _lerp((40, 220, 255), (255, 210, 70), load * 2)
    return _lerp((255, 210, 70), (255, 70, 70), (load - 0.5) * 2)


def _ribbon(img: Image.Image, cam: Camera, pts: np.ndarray, upto: int, accent, width: float, sparks: bool) -> None:
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    core = ImageDraw.Draw(img)
    proj = cam.project(pts)
    n = len(proj)
    for i in range(1, n):
        future = i > upto
        a = 40 if future else 120
        g.line([tuple(proj[i - 1]), tuple(proj[i])], fill=(*accent, a), width=int(width * 3.2))
    glow = glow.filter(ImageFilter.GaussianBlur(width * 1.2))
    img.paste(Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB"))
    core = ImageDraw.Draw(img)
    for i in range(1, n):
        future = i > upto
        col = _lerp(accent, (20, 26, 40), 0.55) if future else accent
        core.line([tuple(proj[i - 1]), tuple(proj[i])], fill=col, width=int(width if not future else max(1, width * 0.6)))
    if 0 <= upto < n:
        c = proj[upto]
        r = width * 1.6
        core.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(255, 255, 255))
        if sparks:
            rng = np.random.default_rng(upto)
            for _ in range(14):
                ang = rng.uniform(0, 2 * np.pi)
                L = rng.uniform(r * 1.5, r * 5)
                e = c + np.array([np.cos(ang), np.sin(ang) * 0.8 - 0.3]) * L
                core.line([tuple(c), tuple(e)], fill=_lerp((255, 240, 160), (255, 140, 30), rng.uniform(0, 1)), width=SS)


def _payload_box(draw, cam: Camera, p, size: float, color) -> None:
    s = size
    x, y, z = p
    z = z - s
    corners = np.array([[x + sx * s, y + sy * s, z + sz * s] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    pr = cam.project(corners)
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    order = sorted(faces, key=lambda f: cam.depth(corners[list(f)]).mean())
    for f in order:
        shade = 0.6 + 0.4 * (order.index(f) / max(len(order) - 1, 1))
        draw.polygon([tuple(pr[i]) for i in f], fill=tuple(int(c * shade) for c in color), outline=(20, 24, 32))


def _arm_geometry(trace: ArmTrace, k: int):
    from .kinematics import fk_frames

    f = fk_frames(trace.model, trace.q[k])
    return [fr[:3, 3] for fr in f], trace.points[k]


def render_frame(
    scn: Scenario,
    k: int,
    width: int = 960,
    height: int = 600,
    hud: bool = True,
    torque_strip: bool = True,
) -> Image.Image:
    p = scn.preset
    W, H = width * SS, height * SS
    img = _background(W, H)
    dual = len(scn.arms) > 1
    scale = min(W, H * 1.5) * (0.50 if dual else 0.56)
    cam = Camera(p.azimuth, p.pitch, scale, W * 0.5, H * (0.60 if hud else 0.56), center=(0.05 if not dual else 0.0, 0.0, 0.36))
    d = ImageDraw.Draw(img)
    _draw_floor(d, cam, dual)
    lw = max(3.0, width / 300) * SS

    # pedestals
    for arm in scn.arms:
        b = np.array(arm.model.base_offset)
        top = b + np.array([0, 0, 0.05])
        _cylinder(d, cam, b, top, 0.13 if not dual else 0.1, base=(70, 80, 100))

    for arm in scn.arms:
        _shadow(img, arm.points[k], cam, 10 * SS * width / 960)
    d = ImageDraw.Draw(img)

    # full planned path (targets) faint + traced ribbon
    for arm in scn.arms:
        _ribbon(img, cam, arm.target, k, p.accent, lw, p.sparks and k > 0)

    peak = max(float(np.abs(a.torque).max()) for a in scn.arms) or 1.0
    items = []
    for arm in scn.arms:
        frames, pts = _arm_geometry(arm, k)
        items.append((cam.depth([arm.model.base_offset])[0], arm, frames, pts))
    items.sort(key=lambda x: x[0])
    for _, arm, frames, pts in items:
        d = ImageDraw.Draw(img)
        rad = 0.055 if arm.model.name.startswith("industrial") else 0.04
        base_col = (150, 160, 178) if arm.model.name.startswith("industrial") else (185, 190, 200)
        _cylinder(d, cam, pts[0], pts[1], rad * 1.25, base=(90, 100, 120))
        _cylinder(d, cam, pts[1], pts[2], rad, base=base_col)
        _cylinder(d, cam, pts[2], pts[3], rad * 0.85, base=base_col)
        _cylinder(d, cam, pts[3], pts[4], rad * 0.65, base=(110, 120, 140))
        _cylinder(d, cam, pts[4], pts[5], rad * 0.5, base=(80, 90, 110))
        tq = np.abs(arm.torque[k])
        joints = [pts[1], pts[2], pts[3], frames[4], pts[4]]
        for j, jp in enumerate(joints):
            _glow_joint(img, cam, jp, rad * cam.scale * 0.78, _torque_color(tq[min(j + 1, 5)] / peak))
        d = ImageDraw.Draw(img)
        # gripper
        ee = pts[5]
        if arm.payload[k] > 0:
            col = (70, 200, 120) if p.key == "optimus-reach" else (210, 170, 80)
            anchor = handover_anchor(arm, k) if dual else ee
            _payload_box(d, cam, anchor, HANDOVER_HALF_WIDTH if dual else 0.045, col)
        c = cam.project([ee])[0]
        rr = rad * cam.scale * 0.5
        d.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], outline=(230, 240, 255), width=SS)

    if torque_strip:
        _torque_strip(img, scn, k, width, height)
    if hud:
        _hud(img, scn, k, width, height)
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _torque_strip(img, scn: Scenario, k: int, width: int, height: int) -> None:
    d = ImageDraw.Draw(img)
    s = SS
    arms = scn.arms
    peak = max(float(np.abs(a.torque).max()) for a in arms) or 1.0
    bw, gap = 14 * s, 6 * s
    n = 6 * len(arms)
    total = n * bw + (n - 1) * gap + (len(arms) - 1) * gap * 2
    x0 = width * SS - total - 22 * s
    maxh = height * SS * 0.20
    base_y = height * SS * (0.40 if len(scn.arms) > 1 else 0.64)
    f = _font(int(10 * s))
    x = x0
    for arm in arms:
        for j in range(6):
            v = abs(float(arm.torque[k, j]))
            h = max(2 * s, maxh * v / peak)
            col = _torque_color(v / peak)
            d.rectangle([x, base_y - maxh, x + bw, base_y], fill=(24, 32, 48))
            d.rectangle([x, base_y - h, x + bw, base_y], fill=col)
            d.text((x + bw / 2, base_y + 4 * s), f"J{j + 1}", fill=(150, 170, 200), font=f, anchor="ma")
            x += bw + gap
        x += gap * 2
    d.text((width * SS - 22 * s, base_y - maxh - 16 * s), f"JOINT TORQUE · peak {peak:.0f} N·m", fill=(170, 190, 215), font=f, anchor="ra")


def _hud(img, scn: Scenario, k: int, width: int, height: int) -> None:
    d = ImageDraw.Draw(img)
    s = SS * width / 960
    p = scn.preset
    ft = _font(int(24 * s), bold=True)
    fs = _font(int(12 * s))
    fm = _font(int(13 * s))
    d.text((22 * s, 16 * s), p.title.upper(), fill=(235, 242, 250), font=ft)
    d.text((22 * s, 48 * s), p.tagline, fill=p.accent, font=fs)
    d.text((width * SS - 22 * s, 20 * s), "robotarm · 6-DOF IK", fill=(120, 140, 170), font=fs, anchor="ra")

    arm = scn.arms[0]
    ee = arm.ee[k]
    t = telemetry(scn)
    angles = [np.degrees(a.rotation_error_rad[k]) for a in scn.arms if a.rotation_error_rad is not None]
    cells = [
        ("TOOL 1 XYZ" if len(scn.arms) > 1 else "END-EFFECTOR XYZ", f"{ee[0]:+.3f}  {ee[1]:+.3f}  {ee[2]:+.3f} m"),
        ("MAX POSITION ERROR", f"{max(a.error_mm[k] for a in scn.arms):.3f} mm"),
        ("MAX ANGLE ERROR", f"{max(angles):.2f} deg" if angles else "n/a"),
        ("PEAK TORQUE", f"{t['peak_torque_nm']:.1f} N·m"),
        ("TOTAL POWER", f"{sum(a.power[k] for a in scn.arms):.1f} W"),
    ]
    y0 = height * SS - 58 * s
    d.rectangle([0, y0 - 8 * s, width * SS, height * SS], fill=(8, 12, 20))
    d.line([0, y0 - 8 * s, width * SS, y0 - 8 * s], fill=(40, 56, 84), width=int(s))
    cw = width * SS / len(cells)
    for i, (lab, val) in enumerate(cells):
        x = i * cw + 18 * s
        d.text((x, y0), lab, fill=(120, 145, 180), font=_font(int(10 * s)))
        d.text((x, y0 + 16 * s), val, fill=(230, 238, 248), font=fm)
        if i:
            d.line([i * cw, y0, i * cw, height * SS - 10 * s], fill=(36, 50, 76), width=int(s))


def render_preset(
    key: str,
    output: str | Path,
    frame: float = 0.62,
    width: int = 960,
    height: int = 600,
    *,
    overwrite: bool = True,
    **kw,
) -> Path:
    out = output_path(output, ".png", overwrite=overwrite)
    if not math.isfinite(frame):
        raise ValueError("Frame position must be finite")
    scn = simulate(key, **kw)
    k = int(round(min(max(frame, 0.0), 1.0) * (scn.frames - 1)))
    img = render_frame(scn, k, width, height)
    save_image(img, out, overwrite=overwrite)
    return out


def render_proof_sheet(
    output: str | Path = "docs/proof-sheet.png", frames: int = 60, *, overwrite: bool = True
) -> Path:
    out = output_path(output, ".png", overwrite=overwrite)
    tw, th = 640, 400
    cols, rows = 3, 2
    pad, header = 16, 64
    W = cols * tw + (cols + 1) * pad
    H = header + rows * th + (rows + 1) * pad
    sheet = _background(W, H)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 14), "robotarm v1.0.0 — 6-DOF Inverse Kinematics · Minimum-Jerk Trajectories · Torque Telemetry", fill=(236, 242, 250), font=_font(24, bold=True))
    d.text((pad + 4, 42), "Damped least-squares IK · DH forward kinematics · manipulability monitoring · MIT license", fill=(130, 155, 190), font=_font(14))
    moments = {"optimus-reach": 0.55, "welding-arc": 0.6, "pick-and-place": 0.3, "singularity-dodge": 0.5, "figure-eight": 0.7, "dual-arm-handover": 0.5}
    for i, p in enumerate(PRESET_LIST):
        scn = simulate(p.key, frames=frames)
        k = int(round(moments.get(p.key, 0.6) * (frames - 1)))
        tile = render_frame(scn, k, tw, th)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(40, 56, 84), width=1)
    save_image(sheet, out, overwrite=overwrite)
    return out


def render_demo_gif(
    output: str | Path = "docs/demo.gif",
    presets: tuple[str, ...] | None = None,
    frames_per: int = 16,
    *,
    overwrite: bool = True,
) -> Path:
    out = output_path(output, ".gif", overwrite=overwrite)
    keys = presets or tuple(p.key for p in PRESET_LIST)
    imgs = []
    for key in keys:
        scn = simulate(key, frames=frames_per)
        for k in range(frames_per):
            imgs.append(render_frame(scn, k, 480, 270))
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    save_image(
        pal[0], out, overwrite=overwrite, save_all=True, append_images=pal[1:],
        duration=100, loop=0, optimize=True,
    )
    return out
