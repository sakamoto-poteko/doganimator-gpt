
"""
motion_video.py
----------------
Create a movie by moving an object image over a background image per a JSON plan.

Install:
    pip install pillow moviepy numpy

Public API:
    - animate(bg_path, obj_path, plan, out_path, fps=None, size=None, quality="medium", verbose=False)
      plan can be a dict or a path to a JSON file.

CLI:
    python -m motion_video --bg background.jpg --obj sprite.png --plan plan.json --out out.mp4 --fps 30 --size 1920x1080
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional

import numpy as np
from PIL import Image, ImageOps
from moviepy.editor import VideoClip


# ---------------------------- Data structures ----------------------------

@dataclass
class Keyframe:
    t: float
    x: float
    y: float
    scale: float = 1.0
    rot: float = 0.0
    alpha: float = 1.0

@dataclass
class Plan:
    duration: float
    fps: int = 30
    motion: List[Keyframe] = None  # type: ignore


# ---------------------------- Helpers ----------------------------

def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def _shortest_angle_lerp(a_deg: float, b_deg: float, t: float) -> float:
    """Interpolate angles in degrees using the shortest path."""
    delta = (b_deg - a_deg + 180.0) % 360.0 - 180.0
    return a_deg + delta * t

def _pil_resize_quality(quality: str):
    q = (quality or "medium").lower()
    if q == "low":
        return Image.NEAREST
    if q == "high":
        return Image.LANCZOS
    return Image.BICUBIC

def _fill_missing_fields(motion: List[Dict]) -> List[Dict]:
    """Propagate last known values for missing fields."""
    last = {"x": None, "y": None, "scale": 1.0, "rot": 0.0, "alpha": 1.0}
    out = []
    for kf in motion:
        cur = dict(last)
        for k in ("x", "y", "scale", "rot", "alpha"):
            if k in kf:
                cur[k] = kf[k]
        cur["t"] = float(kf.get("t", 0.0))
        if cur["x"] is None: cur["x"] = 0.0
        if cur["y"] is None: cur["y"] = 0.0
        out.append(cur)
        last = cur
    return out

def _find_segment(motion: List[Dict], t: float):
    """Return (kf0, kf1, u) where u in [0,1] is interpolation factor for time t."""
    if t <= motion[0]["t"]:
        return motion[0], motion[0], 0.0
    if t >= motion[-1]["t"]:
        return motion[-1], motion[-1], 0.0
    for i in range(len(motion) - 1):
        a, b = motion[i], motion[i + 1]
        if a["t"] <= t <= b["t"]:
            dt = b["t"] - a["t"]
            u = 0.0 if dt == 0 else (t - a["t"]) / dt
            return a, b, u
    return motion[-1], motion[-1], 0.0

def _composite_frame(bg_img: Image.Image,
                     obj_base: Image.Image,
                     state: Dict,
                     canvas_size: Tuple[int, int],
                     resize_filter) -> np.ndarray:
    """Draw a single frame and return an RGB ndarray for MoviePy."""
    W, H = canvas_size
    # Letterbox background to canvas
    if bg_img.size != (W, H):
        bg = Image.new("RGB", (W, H), (0, 0, 0))
        bg_fit = ImageOps.contain(bg_img, (W, H), method=resize_filter)
        bx = (W - bg_fit.width) // 2
        by = (H - bg_fit.height) // 2
        bg.paste(bg_fit, (bx, by))
    else:
        bg = bg_img.convert("RGB")

    # Prepare object
    scale = float(state["scale"])
    rot = float(state["rot"])
    alpha = float(state["alpha"])

    obj = obj_base
    new_w = max(1, int(round(obj.width * scale)))
    new_h = max(1, int(round(obj.height * scale)))
    obj_s = obj.resize((new_w, new_h), resample=resize_filter)
    # PIL rotates counter-clockwise; positive 'rot' should be clockwise -> negate
    obj_r = obj_s.rotate(-rot, resample=resize_filter, expand=True)

    if alpha < 1.0:
        if obj_r.mode != "RGBA":
            obj_r = obj_r.convert("RGBA")
        r, g, b, a = obj_r.split()
        a = a.point(lambda v: int(v * alpha))
        obj_r = Image.merge("RGBA", (r, g, b, a))

    cx = float(state["x"])
    cy = float(state["y"])
    tl_x = int(round(cx - obj_r.width / 2))
    tl_y = int(round(cy - obj_r.height / 2))

    frame = bg.convert("RGBA")
    frame.alpha_composite(obj_r, (tl_x, tl_y))
    return np.array(frame.convert("RGB"))

# ---------------------------- Public API ----------------------------

def animate(bg_path: Union[str, Path],
            obj_path: Union[str, Path],
            plan: Union[str, Path, Dict],
            out_path: Union[str, Path],
            fps: Optional[int] = None,
            size: Optional[str] = None,
            quality: str = "medium",
            verbose: bool = False) -> None:
    """
    Render a video by moving an object image over a background per the plan.
    - bg_path: path to background image
    - obj_path: path to object image (PNG with alpha preferred)
    - plan: dict or path to JSON containing {"duration": float, "fps": int, "motion": [keyframes...]}
            Each keyframe fields: {"t": sec, "x": px, "y": px, "scale": 1.0, "rot": deg, "alpha": 1.0}
    - out_path: output video path (e.g. out.mp4)
    - fps: overrides plan fps if provided
    - size: output WxH string; if omitted uses background size
    - quality: "low" | "medium" | "high" (resample filter)
    - verbose: print extra info
    """
    # Load plan
    if isinstance(plan, (str, Path)):
        with Path(plan).open("r", encoding="utf-8") as f:
            plan_dict = json.load(f)
    else:
        plan_dict = dict(plan)

    if "motion" not in plan_dict or not isinstance(plan_dict["motion"], list) or len(plan_dict["motion"]) == 0:
        raise ValueError("Plan must include a non-empty 'motion' array of keyframes.")
    motion = sorted(plan_dict["motion"], key=lambda kf: float(kf.get("t", 0.0)))
    motion = _fill_missing_fields(motion)

    duration = float(plan_dict.get("duration", motion[-1]["t"]))
    if duration <= 0:
        raise ValueError("Plan 'duration' must be > 0.")

    plan_fps = int(plan_dict.get("fps", 30))
    if fps is not None:
        plan_fps = int(fps)
    if plan_fps <= 0:
        raise ValueError("FPS must be > 0.")

    # Load images
    bg_img = Image.open(bg_path)
    obj_img = Image.open(obj_path)
    if obj_img.mode != "RGBA":
        obj_img = obj_img.convert("RGBA")

    # Canvas size
    if size:
        try:
            W, H = map(int, size.lower().split("x"))
        except Exception:
            raise ValueError("--size must be in the form WxH, e.g., 1920x1080")
        canvas_size = (W, H)
    else:
        canvas_size = bg_img.size

    resize_filter = _pil_resize_quality(quality)

    if verbose:
        print(f"Canvas: {canvas_size[0]}x{canvas_size[1]}")
        print(f"Duration: {duration}s  FPS: {plan_fps}  Frames: {int(duration*plan_fps)}")
        print("Keyframes:")
        for k in motion:
            print(f"  t={k['t']:.3f}  x={k['x']}  y={k['y']}  scale={k['scale']}  rot={k['rot']}  alpha={k['alpha']}")

    def state_at(time_s: float) -> Dict:
        k0, k1, u = _find_segment(motion, time_s)
        if k0 is k1:
            return dict(k0)
        return {
            "t": time_s,
            "x": _lerp(k0["x"], k1["x"], u),
            "y": _lerp(k0["y"], k1["y"], u),
            "scale": _lerp(float(k0["scale"]), float(k1["scale"]), u),
            "rot": _shortest_angle_lerp(float(k0["rot"]), float(k1["rot"]), u),
            "alpha": _lerp(float(k0["alpha"]), float(k1["alpha"]), u),
        }

    def make_frame(t: float):
        s = state_at(t)
        return _composite_frame(bg_img, obj_img, s, canvas_size, resize_filter)

    clip = VideoClip(make_frame, duration=duration)
    clip.write_videofile(
        str(out_path),
        fps=plan_fps,
        codec="libx264",
        audio=False,
        preset="medium",
        bitrate=None,
        threads=4,
        verbose=verbose,
        logger=None if not verbose else "bar"
    )

# ---------------------------- CLI ----------------------------

def _parse_cli():
    import argparse
    p = argparse.ArgumentParser(description="Animate object over background")
    p.add_argument("--bg", required=True, help="Background image path")
    p.add_argument("--obj", required=True, help="Object image path (PNG with alpha preferred)")
    p.add_argument("--plan", required=True, help="JSON plan path")
    p.add_argument("--out", required=True, help="Output video path (e.g., out.mp4)")
    p.add_argument("--fps", type=int, default=None, help="Frames per second (overrides plan.fps if given)")
    p.add_argument("--size", type=str, default=None, help="Force output size WxH (e.g., 1920x1080)")
    p.add_argument("--quality", type=str, default="medium", choices=["low", "medium", "high"], help="Resize filter quality for the object")
    p.add_argument("--verbose", action="store_true", help="Print debug info")
    return p.parse_args()

def _main():
    args = _parse_cli()
    animate(args.bg, args.obj, args.plan, args.out, fps=args.fps, size=args.size, quality=args.quality, verbose=args.verbose)

if __name__ == "__main__":
    _main()
