#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
animodule.py — A reusable module to render a video by animating one or more
object images over a background image according to a JSON plan.

Key features
-----------
- Multiple objects, each with its own `id`, image, and motion keyframes.
- Animated GIF support for objects (loops by default). Each object can have a
  playback rate multiplier.
- Linear interpolation of position (x,y), scale, rotation, and alpha per object.
- Clockwise-positive rotation convention.
- Background can be any static image; canvas defaults to background size.
- High-quality compositing using Pillow + MoviePy.

Dependencies
------------
    pip install pillow moviepy numpy

Plan format (example)
---------------------
{
  "fps": 30,
  "duration": 5.0,
  "background": "path/to/bg.jpg",  # or pass programmatically
  "objects": [
    {
      "id": "cat",
      "image": "path/to/cat.gif",  # GIF or PNG
      "gif_rate": 1.0,               # optional playback speed multiplier
      "z": 0,                        # optional z-index; higher draws later
      "motion": [                    # keyframes sorted by t, seconds
        {"t": 0.0, "x": 120, "y": 480, "scale": 1.0, "rot": 0, "alpha": 1.0},
        {"t": 2.0, "x": 600, "y": 500, "rot": 15},
        {"t": 5.0, "x": 1100, "y": 520, "alpha": 0.0}
      ]
    },
    {
      "id": "ball",
      "image": "path/to/ball.png",
      "z": 1,
      "motion": [
        {"t": 0.0, "x": 300, "y": 300, "scale": 0.6},
        {"t": 5.0, "x": 900, "y": 650, "scale": 1.2}
      ]
    }
  ]
}

Usage (programmatic)
--------------------
from animodule import Animator, load_plan
plan = load_plan("plan.json")
anim = Animator(background_path=plan.get("background"), canvas_size=None, quality="high")
# Optionally override fps/duration here:
anim.render_to(plan=plan, output_path="out.mp4", fps_override=None)

This module intentionally exposes just the reusable bits; build your CLI separately.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import json
import math
import numpy as np
from PIL import Image, ImageOps, ImageSequence
from moviepy.editor import VideoClip

# -------------------------------------------
# Utilities
# -------------------------------------------

ResizeQuality = {
    "low": Image.NEAREST,
    "medium": Image.BICUBIC,
    "high": Image.BICUBIC,
}


def _resize_filter(quality: str):
    return ResizeQuality.get(quality, Image.BICUBIC)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def shortest_angle_lerp(a_deg: float, b_deg: float, t: float) -> float:
    """Interpolate angles in degrees using the shortest path."""
    delta = (b_deg - a_deg + 180.0) % 360.0 - 180.0
    return a_deg + delta * t


# -------------------------------------------
# GIF handling
# -------------------------------------------

@dataclass
class GifData:
    frames: List[Image.Image]  # RGBA frames
    durations: List[float]     # per-frame duration in seconds
    total: float               # total loop duration in seconds


def _load_image_or_gif(path: Path) -> Tuple[bool, Image.Image | None, GifData | None]:
    """Load an image. If animated GIF, return (True, None, GifData).
    Otherwise return (False, PIL.Image, None). All images are converted to RGBA for compositing.
    """
    img = Image.open(path)
    fmt = (getattr(img, "format", "") or "").upper()
    if fmt == "GIF" and getattr(img, "is_animated", False):
        frames: List[Image.Image] = []
        durations: List[float] = []
        for frame in ImageSequence.Iterator(img):
            # Convert each frame to RGBA to preserve transparency
            frames.append(frame.convert("RGBA"))
            # Duration in milliseconds; default to 40ms if missing
            d = frame.info.get("duration", img.info.get("duration", 40))
            durations.append(max(1, int(d)) / 1000.0)
        total = sum(durations) if durations else 0.04 * len(frames)
        return True, None, GifData(frames, durations, total)
    # Static image (PNG/JPG/etc.)
    return False, img.convert("RGBA"), None


def _gif_frame_at(gif: GifData, t: float, rate: float = 1.0) -> Image.Image:
    """Pick the GIF frame at absolute time `t` (seconds), looping with optional rate multiplier."""
    if gif.total <= 0 or not gif.frames:
        return gif.frames[0]
    # Effective time with playback rate and looping
    loop_t = (t * rate) % gif.total
    acc = 0.0
    for i, d in enumerate(gif.durations):
        if loop_t < acc + d:
            return gif.frames[i]
        acc += d
    return gif.frames[-1]


# -------------------------------------------
# Motion & objects
# -------------------------------------------

@dataclass
class Keyframe:
    t: float
    x: float
    y: float
    scale: float
    rot: float
    alpha: float


@dataclass
class AnimObject:
    id: str
    z: int
    static_img: Optional[Image.Image]  # RGBA for static images
    gif: Optional[GifData]
    gif_rate: float
    motion: List[Keyframe]


@dataclass
class Plan:
    fps: int
    duration: float
    background: Optional[str]
    objects: List[AnimObject]


DEFAULT_KEY = {"x": 0.0, "y": 0.0, "scale": 1.0, "rot": 0.0, "alpha": 1.0}


def _normalize_keyframes(raw_keys: List[Dict[str, Any]]) -> List[Keyframe]:
    if not raw_keys:
        raise ValueError("Each object must provide at least one keyframe in 'motion'.")
    # Sort by time and forward-fill missing fields
    raw_keys = sorted(raw_keys, key=lambda k: float(k.get("t", 0.0)))
    last = DEFAULT_KEY.copy()
    out: List[Keyframe] = []
    for rk in raw_keys:
        cur = {**last, **{k: rk[k] for k in ("x", "y", "scale", "rot", "alpha") if k in rk}}
        t = float(rk.get("t", 0.0))
        out.append(Keyframe(t=t, x=float(cur["x"]), y=float(cur["y"]),
                            scale=float(cur["scale"]), rot=float(cur["rot"]), alpha=float(cur["alpha"])) )
        last = cur
    return out


def _interp_key(motion: List[Keyframe], t: float) -> Keyframe:
    if t <= motion[0].t:
        return motion[0]
    if t >= motion[-1].t:
        return motion[-1]
    # binary search could be used; linear scan is fine for modest key counts
    for i in range(len(motion) - 1):
        a, b = motion[i], motion[i + 1]
        if a.t <= t <= b.t:
            dt = b.t - a.t
            u = 0.0 if dt == 0 else (t - a.t) / dt
            return Keyframe(
                t=t,
                x=lerp(a.x, b.x, u),
                y=lerp(a.y, b.y, u),
                scale=lerp(a.scale, b.scale, u),
                rot=shortest_angle_lerp(a.rot, b.rot, u),
                alpha=lerp(a.alpha, b.alpha, u),
            )
    return motion[-1]


# -------------------------------------------
# Animator
# -------------------------------------------

class Animator:
    def __init__(
        self,
        background_path: Optional[str] = None,
        canvas_size: Optional[Tuple[int, int]] = None,
        quality: str = "medium",
        bg_fill: Tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        """Initialize the animator.

        - background_path: optional path to a static background image. You can
          also pass one later in `render_to` via the plan dict.
        - canvas_size: if None, uses background image size; otherwise WxH.
        - quality: one of {"low","medium","high"} controlling resize filters.
        - bg_fill: RGB fill used if letterboxing occurs.
        """
        self._bg_path = Path(background_path) if background_path else None
        self._canvas_size = canvas_size
        self._resize_filter = _resize_filter(quality)
        self._bg_fill = bg_fill

    # ----------------
    # Public API
    # ----------------
    def render_to(
        self,
        plan: Dict[str, Any] | Plan,
        output_path: str,
        fps_override: Optional[int] = None,
        threads: int = 4,
        codec: str = "libx264",
        audio: bool = False,
        verbose: bool = False,
    ) -> None:
        """Render a video to `output_path` following `plan`.

        `plan` may be a dict (as loaded from JSON) or a prebuilt Plan.
        """
        if isinstance(plan, dict):
            plan_obj = self._build_plan(plan)
        else:
            plan_obj = plan

        # Background
        bg_path = Path(plan_obj.background) if plan_obj.background else self._bg_path
        if not bg_path:
            raise ValueError("No background image specified (plan.background or Animator(background_path)).")
        bg_img = Image.open(bg_path).convert("RGB")

        # Canvas size
        if self._canvas_size is None:
            canvas_size = bg_img.size
        else:
            canvas_size = self._canvas_size

        # Frame generator
        def make_frame(t: float):
            return self._compose_frame(t, bg_img, canvas_size, plan_obj)

        fps = fps_override if fps_override else plan_obj.fps
        duration = plan_obj.duration

        clip = VideoClip(make_frame, duration=duration)
        clip.write_videofile(
            str(output_path),
            fps=int(fps),
            codec=codec,
            audio=audio,
            preset="medium",
            threads=max(1, int(threads)),
            verbose=verbose,
        )

    # ----------------
    # Internals
    # ----------------
    def _build_plan(self, plan_dict: Dict[str, Any]) -> Plan:
        fps = int(plan_dict.get("fps", 30))
        duration = float(plan_dict.get("duration", 0))
        if duration <= 0:
            # If not given, infer from max keyframe time among objects
            duration = 0.0
            for obj in plan_dict.get("objects", []):
                keys = obj.get("motion", [])
                if keys:
                    tmax = max(float(k.get("t", 0.0)) for k in keys)
                    duration = max(duration, tmax)
            if duration == 0.0:
                raise ValueError("Plan must specify a positive 'duration' or include keyframes with 't'.")
        bg = plan_dict.get("background") or (str(self._bg_path) if self._bg_path else None)
        objects: List[AnimObject] = []
        for obj in plan_dict.get("objects", []):
            oid = str(obj.get("id"))
            if not oid:
                raise ValueError("Each object must have an 'id'.")
            ipath = Path(obj.get("image"))
            if not ipath.exists():
                raise FileNotFoundError(f"Object '{oid}' image not found: {ipath}")
            is_gif, static_img, gif_data = _load_image_or_gif(ipath)
            gif_rate = float(obj.get("gif_rate", 1.0))
            z = int(obj.get("z", 0))
            motion = _normalize_keyframes(obj.get("motion", []))
            objects.append(AnimObject(id=oid, z=z,
                                      static_img=None if is_gif else static_img,
                                      gif=gif_data if is_gif else None,
                                      gif_rate=gif_rate,
                                      motion=motion))
        # Sort by z (stable sort keeps source order within equal z)
        objects.sort(key=lambda o: o.z)
        return Plan(fps=fps, duration=duration, background=bg, objects=objects)

    def _compose_frame(self, t: float, bg_img: Image.Image,
                        canvas_size: Tuple[int, int], plan: Plan) -> np.ndarray:
        W, H = canvas_size
        # Prepare background letterboxed to canvas
        if bg_img.size != (W, H):
            bg_canvas = Image.new("RGB", (W, H), self._bg_fill)
            bg_fit = ImageOps.contain(bg_img, (W, H), method=self._resize_filter)
            bx = (W - bg_fit.width) // 2
            by = (H - bg_fit.height) // 2
            bg_canvas.paste(bg_fit, (bx, by))
        else:
            bg_canvas = bg_img

        frame = bg_canvas.convert("RGBA")

        # Draw each object in z-order
        for obj in plan.objects:
            k = _interp_key(obj.motion, t)
            # Choose source image (GIF frame or static)
            if obj.gif is not None:
                src = _gif_frame_at(obj.gif, t, rate=obj.gif_rate)
            else:
                # Static object
                src = obj.static_img
            if src is None:
                continue
            # Transform: scale then rotate
            new_w = max(1, int(round(src.width * k.scale)))
            new_h = max(1, int(round(src.height * k.scale)))
            src_s = src.resize((new_w, new_h), resample=self._resize_filter)
            # PIL rotates counter-clockwise; we define clockwise-positive
            src_r = src_s.rotate(-k.rot, resample=self._resize_filter, expand=True)
            # Alpha multiply
            if k.alpha < 1.0:
                r, g, b, a = src_r.split()
                a = a.point(lambda v: int(v * k.alpha))
                src_r = Image.merge("RGBA", (r, g, b, a))
            # Paste by center
            tl_x = int(round(k.x - src_r.width / 2))
            tl_y = int(round(k.y - src_r.height / 2))
            frame.alpha_composite(src_r, (tl_x, tl_y))

        return np.array(frame.convert("RGB"))


# -------------------------------------------
# JSON loader (convenience)
# -------------------------------------------

def load_plan(path: str | Path) -> Dict[str, Any]:
    """Load and minimally validate a JSON plan dict.
    Does not resolve images; Animator._build_plan does that.
    """
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    if not isinstance(plan.get("objects"), list) or not plan["objects"]:
        raise ValueError("Plan must include a non-empty 'objects' array.")
    # Sort each object's keyframes by time to be nice
    for o in plan["objects"]:
        if isinstance(o.get("motion"), list):
            o["motion"] = sorted(o["motion"], key=lambda kf: float(kf.get("t", 0.0)))
    return plan
