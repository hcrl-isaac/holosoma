"""Videos of T2 box motions with the gate's per-frame flags: a kinematic clip alone, or a reference beside its sim."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cafe_mpc.robots import ROBOTS

FLAGS = {
    "robot_res": ("robot force", 0.25),
    "box_res": ("box force", 0.25),
    "free": ("box unheld", 0.5),
    "slip": ("grip slip", 0.3),
    "torque": ("torque > limit", 1.0),
}
"""Gate frame arrays shown on the video: label and the level above which a frame is flagged."""
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _scene(size: np.ndarray, px: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ROBOTS["t2"].xml))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = px, px
    spec.add_texture(
        name="chk",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.75, 0.78, 0.82],
        rgb2=[0.6, 0.64, 0.7],
        width=300,
        height=300,
    )
    mat = spec.add_material(name="chk", texrepeat=[2, 2], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "chk"
    g = spec.geom("ground")
    g.material, g.rgba, g.size = "chk", [1, 1, 1, 1], [50, 50, 0.1]
    spec.worldbody.add_light(
        pos=[0, 0, 6], dir=[0.2, 0.2, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7] * 3
    )
    b = spec.worldbody.add_body(name="box")
    b.add_freejoint(name="box")
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size / 2, mass=1, rgba=[0.8, 0.55, 0.3, 1])
    return spec.compile()


def render(
    qpos: np.ndarray, fps: float, size: np.ndarray, title: str, out: str, ref: np.ndarray | None = None, flags=None
) -> None:
    """Write an mp4 of ``qpos`` (MuJoCo order, box last), with ``ref`` on the left when given.

    Args:
        qpos: (T, nq) motion; fps: its rate; size: full box size (m).
        flags: gate frame arrays by name; frames above a ``FLAGS`` level are captioned in red.
    """
    px = 640
    model = _scene(np.asarray(size), px)
    data = mujoco.MjData(model)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    r = mujoco.Renderer(model, px, px)
    font = ImageFont.truetype(FONT, 18)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.0, -12, 130
    flags = flags or {}

    def frame(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        r.update_scene(data, cam, opt)
        return r.render()

    def text(d: ImageDraw.ImageDraw, at: tuple[int, int], s: str, fill=(255, 255, 255)) -> None:
        d.text(at, s, font=font, fill=fill, stroke_width=2, stroke_fill=(0, 0, 0))

    step = max(1, round(fps / 30))
    w = imageio.get_writer(
        out, fps=fps / step, codec="libx264", quality=7, macro_block_size=16, ffmpeg_params=["-movflags", "+faststart"]
    )
    look = qpos[0, :2].copy()
    for t in range(0, len(qpos), step):
        look += 0.08 * (qpos[t, :2] - look)
        cam.lookat[:] = [*look, 0.8]
        img = frame(qpos[t]) if ref is None else np.hstack([frame(ref[min(t, len(ref) - 1)]), frame(qpos[t])])
        pic = Image.fromarray(img)
        d = ImageDraw.Draw(pic)
        text(d, (10, 8), f"{title}   {t / fps:.2f}s")
        if ref is not None:
            text(d, (10, 32), "reference")
            text(d, (px + 10, 32), "CAFE-MPC sim")
        y = 56
        for k, (label, level) in FLAGS.items():
            if k in flags and t < len(flags[k]) and flags[k][t] > level:
                text(d, (px + 10 if ref is not None else 10, y), f"{label} {flags[k][t]:.2f}", (255, 60, 60))
                y += 22
        w.append_data(np.asarray(pic))
    w.close()
    r.close()
