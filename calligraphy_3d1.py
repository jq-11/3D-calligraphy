"""Pressure-inspired 3D Chinese calligraphy and two GIFs per character.

Install: pip install numpy scipy pillow scikit-image plotly kaleido imageio trimesh
Chrome/Chromium is required by Kaleido for GIF rendering.

Examples:
 python calligraphy_3d.py character.png --out results
 python calligraphy_3d.py scans/ --out results --frames 48
 python calligraphy_3d.py character.png --strokes strokes.json --out results

Optional strokes.json format (coordinates in the ORIGINAL input image, pixels):
{"strokes": [
  {"points": [[120, 90], [150, 100], [220, 110]], "start_tip": "concealed", "end_tip": "exposed"},
  {"points": [[180, 50], [180, 140], [180, 230]], "start_tip": "exposed", "end_tip": "concealed"}
]}
Stroke paths must follow the center of each brushstroke, in writing order. Stroke
segmentation at intersections is approximate. If paths are not supplied, the
writing animation is a directional reveal, NOT inferred traditional stroke order.
"""
from __future__ import annotations
import argparse
import json
from io import BytesIO
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage import filters, measure, morphology, transform
import plotly.graph_objects as go
import trimesh


def prepare_image(path: Path, size=220, padding=14, min_ink=0.11):
    """Return ink mask, darkness, and original-to-canvas coordinate mapping."""
    gray = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('L'), dtype=np.float32) / 255
    background = gaussian_filter(gray, sigma=max(8, min(gray.shape) / 18))
    darkness = np.clip(1 - gray / np.maximum(background, 0.15), 0, 1)
    threshold = max(min_ink, float(filters.threshold_otsu(darkness)))
    mask = darkness > threshold
    mask = morphology.remove_small_objects(mask, min_size=max(8, mask.size // 16000))
    if not mask.any():
        raise ValueError(f'No ink found in {path}')
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - padding), min(mask.shape[0], int(ys.max()) + padding + 1)
    x0, x1 = max(0, int(xs.min()) - padding), min(mask.shape[1], int(xs.max()) + padding + 1)
    crop_mask, crop_dark = mask[y0:y1, x0:x1], darkness[y0:y1, x0:x1]
    scale = (size - 2 * padding) / max(crop_mask.shape)
    shape = tuple(max(1, round(s * scale)) for s in crop_mask.shape)
    resized_mask = transform.resize(crop_mask.astype(float), shape, order=0, preserve_range=True) > .5
    resized_dark = transform.resize(crop_dark, shape, order=1, preserve_range=True, anti_aliasing=True)
    oy, ox = (size - shape[0]) // 2, (size - shape[1]) // 2
    canvas = np.zeros((size, size), bool)
    shades = np.zeros((size, size), np.float32)
    canvas[oy:oy + shape[0], ox:ox + shape[1]] = resized_mask
    shades[oy:oy + shape[0], ox:ox + shape[1]] = resized_dark
    def map_points(points):
        p = np.asarray(points, dtype=float)
        return np.column_stack(((p[:, 0] - x0) * scale + ox,
                                (p[:, 1] - y0) * scale + oy))
    return canvas, shades, map_points


def make_height(mask, darkness, base_height=2.5, relief=13, pressure_power=.72,
                ink_effect=.22, flying_white=True, tip_paths=None, tip_strength=.55):
    """Pressure proxy from local half-width, ink variation, and optional tip shaping."""
    ink = mask.copy()
    if not flying_white:
        ink = morphology.binary_closing(ink, morphology.disk(2))
    dist = gaussian_filter(distance_transform_edt(ink).astype(np.float32), .7)
    typical = max(float(np.percentile(dist[ink], 95)), 1)
    pressure = np.clip(dist / typical, 0, 1.7) ** pressure_power
    shade = gaussian_filter(darkness, .75)
    height = base_height + relief * pressure * (1 - ink_effect + ink_effect * shade)
    # Local modifications near annotated stroke ends: pointed tips taper faster,
    # concealed tips retain a rounder end. This changes height, not historical ink.
    if tip_paths:
        yy, xx = np.indices(mask.shape)
        for stroke in tip_paths:
            pts = np.asarray(stroke['points'], float)
            if len(pts) < 2:
                continue
            for point, neighbor, style in ((pts[0], pts[1], stroke.get('start_tip', 'natural')),
                                           (pts[-1], pts[-2], stroke.get('end_tip', 'natural'))):
                if style not in ('exposed', 'concealed'):
                    continue
                radius = max(3., float(np.linalg.norm(point - neighbor)) * .8)
                radial = np.hypot(xx - point[0], yy - point[1])
                influence = np.exp(-.5 * (radial / radius) ** 2)
                if style == 'exposed':
                    height *= 1 - tip_strength * influence
                else:
                    height += base_height * .22 * influence
    return np.where(ink, np.maximum(height, .5), 0).astype(np.float32), ink
