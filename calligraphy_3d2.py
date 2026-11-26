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


def sculpt_mesh(mask, darkness, relief=13, z_layers=48, pressure_power=.72,
                ink_effect=.22, flying_white=True, tip_paths=None):
    height, ink = make_height(mask, darkness, relief=relief,
                             pressure_power=pressure_power, ink_effect=ink_effect,
                             flying_white=flying_white, tip_paths=tip_paths)
    z_values = np.linspace(-2, float(height.max() + 3), z_layers, dtype=np.float32)
    volume = ((z_values[:, None, None] >= 0) &
              (z_values[:, None, None] <= height[None, :, :])).astype(np.float32)
    # Small blur rounds the mesh but preserves most dry-brush voids.
    volume = gaussian_filter(volume, sigma=(.65, .48, .48))
    verts, faces, _, _ = measure.marching_cubes(
        volume, .48, spacing=(float(z_values[1] - z_values[0]), 1, 1))
    xyz = np.column_stack((verts[:, 2] - mask.shape[1] / 2,
                           mask.shape[0] / 2 - verts[:, 1], verts[:, 0] + z_values[0]))
    mesh = trimesh.Trimesh(vertices=xyz, faces=faces, process=True)
    mesh.fix_normals()
    # Interpolate ink darkness onto vertices for the interactive rendering.
    yy = np.clip(np.rint(verts[:, 1]).astype(int), 0, mask.shape[0] - 1)
    xx = np.clip(np.rint(verts[:, 2]).astype(int), 0, mask.shape[1] - 1)
    tone = np.clip(darkness[yy, xx], 0, 1)
    return mesh, tone


def plotly_figure(mesh, tone=None, eye=None, title='Sculpted Brushwork — 3D Calligraphy',
                  show_ink_density=True):
    v, f = mesh.vertices, mesh.faces
    kwargs = dict(x=v[:, 0], y=v[:, 1], z=v[:, 2],
                  i=f[:, 0], j=f[:, 1], k=f[:, 2],
                  flatshading=False, hoverinfo='skip', showscale=False,
                  lighting=dict(ambient=.53, diffuse=.8, specular=.55,
                                roughness=.38, fresnel=.12),
                  lightposition=dict(x=250, y=-300, z=450))
    if show_ink_density and tone is not None:
        # Per-vertex dark charcoal -> softer gray, based on photographed ink.
        kwargs['intensity'] = tone
        kwargs['intensitymode'] = 'vertex'
        kwargs['colorscale'] = [[0, '#7e8289'], [.35, '#535761'], [1, '#11151e']]
        kwargs['cmin'], kwargs['cmax'] = 0, 1
    else:
        kwargs['color'] = '#20232c'
    fig = go.Figure(go.Mesh3d(**kwargs))
    fig.update_layout(title=dict(text=title, x=.5), paper_bgcolor='#f5f1e9',
                      margin=dict(l=0, r=0, t=55, b=0),
                      scene=dict(bgcolor='#f5f1e9',
                                 xaxis=dict(visible=False), yaxis=dict(visible=False),
                                 zaxis=dict(visible=False), aspectmode='data',
                                 camera=dict(eye=eye or dict(x=1.45, y=-1.7, z=1.65),
                                             up=dict(x=0, y=0, z=1))),
                      showlegend=False)
    return fig


def render(fig, width):
    """Render Plotly with Kaleido, or fall back to Matplotlib (no Chrome needed)."""
    try:
        return np.asarray(Image.open(BytesIO(fig.to_image(
            format='png', width=width, height=width, scale=1))).convert('RGB'))
    except Exception:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        trace = fig.data[0]
        verts = np.column_stack([trace.x, trace.y, trace.z])
        faces = np.column_stack([trace.i, trace.j, trace.k]).astype(int)
        # Draw a representative sample of triangles to keep animation practical.
        if len(faces) > 12000:
            faces = faces[np.linspace(0, len(faces)-1, 12000).astype(int)]
        fig_m = plt.figure(figsize=(width / 100, width / 100), dpi=100)
        fig_m.patch.set_facecolor('#f5f1e9')
        ax = fig_m.add_subplot(111, projection='3d')
        ax.set_facecolor('#f5f1e9')
        colors = None
        if getattr(trace, 'intensity', None) is not None:
            import matplotlib.colors as mcolors
            tone = np.asarray(trace.intensity)
            levels = tone[faces].mean(axis=1)
            cmap = mcolors.LinearSegmentedColormap.from_list(
                'ink', ['#7e8289', '#535761', '#11151e'])
            colors = cmap(np.clip(levels, 0, 1))
        collection = Poly3DCollection(verts[faces], linewidths=0,
                                      facecolors=colors if colors is not None else '#20232c')
        ax.add_collection3d(collection)
        span = max(np.ptp(verts[:, 0]), np.ptp(verts[:, 1])) * .58
        cx, cy = np.mean([verts[:, 0].min(), verts[:, 0].max()]), np.mean([verts[:, 1].min(), verts[:, 1].max()])
        ax.set(xlim=(cx-span, cx+span), ylim=(cy-span, cy+span),
               zlim=(min(0, verts[:, 2].min()), max(18, verts[:, 2].max())))
        ax.set_box_aspect((1, 1, .28))
        camera = fig.layout.scene.camera.eye
        elev = np.degrees(np.arctan2(camera.z, np.hypot(camera.x, camera.y)))
        azim = np.degrees(np.arctan2(camera.y, camera.x))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        fig_m.subplots_adjust(left=0, right=1, bottom=0, top=1)
        buf = BytesIO()
        fig_m.savefig(buf, format='png', facecolor=fig_m.get_facecolor())
        plt.close(fig_m)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert('RGB'))


def save_spin_gif(mesh, tone, path, frames=36, width=720, duration=.09, show_ink_density=True):
    fig = plotly_figure(mesh, tone, show_ink_density=show_ink_density)
    images = []
    for t in np.linspace(0, 2 * np.pi, frames, endpoint=False):
        fig.update_layout(scene_camera=dict(eye=dict(x=1.95 * np.cos(t),
                                                     y=1.95 * np.sin(t), z=1.4),
                                            up=dict(x=0, y=0, z=1)))
        images.append(render(fig, width))
    imageio.mimsave(path, images, duration=duration, loop=0)


def progress_maps(mask, strokes, frames):
    """Reveal ink following supplied centerlines; fallback is directional reveal."""
    h, w = mask.shape
    if not strokes:
        # Directional reveal is deliberately NOT presented as correct stroke order.
        yy, xx = np.indices(mask.shape)
        order = (.78 * xx / max(w - 1, 1) + .22 * yy / max(h - 1, 1))
        return [(mask & (order <= t)) for t in np.linspace(.001, 1.01, frames)]
    yy, xx = np.indices(mask.shape)
    # For each ink pixel, find nearest point along each annotated stroke path.
    # Assign it to the closest stroke (handles intersections approximately).
    nearest_dist = np.full(mask.shape, np.inf, dtype=np.float32)
    order = np.full(mask.shape, np.inf, dtype=np.float32)
    n = len(strokes)
    for si, stroke in enumerate(strokes):
        pts = np.asarray(stroke['points'], float)
        if len(pts) < 2:
            continue
        segments = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cumulative = np.r_[0, np.cumsum(segments)]
        total = max(cumulative[-1], 1e-6)
        samples = []
        for j, length in enumerate(segments):
            count = max(2, int(np.ceil(length / 1.5)))
            for t in np.linspace(0, 1, count, endpoint=False):
                samples.append((pts[j] * (1 - t) + pts[j + 1] * t,
                                (cumulative[j] + t * length) / total))
        samples.append((pts[-1], 1.))
        local_dist = np.full(mask.shape, np.inf, dtype=np.float32)
        local_progress = np.zeros(mask.shape, dtype=np.float32)
        for point, fraction in samples:
            d = (xx - point[0]) ** 2 + (yy - point[1]) ** 2
            better = d < local_dist
            local_dist[better] = d[better]
            local_progress[better] = fraction
        better = local_dist < nearest_dist
        nearest_dist[better] = local_dist[better]
        order[better] = (si + local_progress[better]) / n
    # Pixels not near a stroke path are still revealed by their nearest path;
    # users should trace all strokes for best results.
    return [(mask & (order <= t)) for t in np.linspace(.001, 1.01, frames)]


def save_writing_gif(mask, darkness, strokes, path, frames=36, width=720,
                     duration=.10, relief=13, show_ink_density=True,
                     flying_white=True, pressure_power=.72, ink_effect=.22):
    """Show successive partial 3D meshes, with a fixed oblique camera."""
    images = []
    last = None
    for partial in progress_maps(mask, strokes, frames):
        if partial.sum() < 8:
            images.append(np.full((width, width, 3), [245, 241, 233], dtype=np.uint8))
            continue
        try:
            mesh, tone = sculpt_mesh(partial, darkness, relief=relief,
                                    pressure_power=pressure_power,
                                    ink_effect=ink_effect, flying_white=flying_white,
                                    tip_paths=None)  # Don't distort temporary reveal boundaries.
            fig = plotly_figure(mesh, tone, eye=dict(x=1.2, y=-1.55, z=1.75),
                                title='Brushstroke Formation — 3D Calligraphy',
                                show_ink_density=show_ink_density)
            # Lock bounds across frames to prevent the model from jumping/zooming.
            span = mask.shape[0] / 2
            fig.update_layout(scene=dict(aspectmode='manual', aspectratio=dict(x=1, y=1, z=.24),
                                         xaxis=dict(visible=False, range=[-span, span]),
                                         yaxis=dict(visible=False, range=[-span, span]),
                                         zaxis=dict(visible=False, range=[-3, relief + 9])))
            last = render(fig, width)
            images.append(last)
        except ValueError:
            images.append(last if last is not None else
                          np.full((width, width, 3), [245, 241, 233], dtype=np.uint8))
    imageio.mimsave(path, images, duration=duration, loop=0)


def load_strokes(path, mapper):
    if path is None:
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    strokes = data['strokes']
    for stroke in strokes:
        if len(stroke['points']) < 2:
            raise ValueError('Each stroke must contain at least two [x,y] points')
        stroke['points'] = mapper(stroke['points']).tolist()
        for key in ('start_tip', 'end_tip'):
            if stroke.get(key, 'natural') not in ('natural', 'concealed', 'exposed'):
                raise ValueError(f'{key} must be natural, concealed, or exposed')
    return strokes


def process_one(path, out, args):
    out.mkdir(parents=True, exist_ok=True)
    mask, darkness, mapper = prepare_image(path, args.size, min_ink=args.min_ink)
    strokes = load_strokes(args.strokes, mapper)
    Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).save(out / 'cleaned_character.png')
    mesh, tone = sculpt_mesh(mask, darkness, relief=args.relief,
                            pressure_power=args.pressure_power,
                            ink_effect=args.ink_effect,
                            flying_white=not args.fill_dry_brush,
                            tip_paths=strokes)
    mesh.export(out / 'calligraphy_3d.obj')
    plotly_figure(mesh, tone, show_ink_density=not args.uniform_ink).write_html(
        str(out / 'calligraphy_3d.html'), include_plotlyjs=True)
    print(f'[{path.name}] Saved cleaned image, interactive HTML and OBJ to {out}', flush=True)
    if args.no_gif:
        return
    jobs = [
        ('calligraphy_spin.gif', lambda p: save_spin_gif(
            mesh, tone, p, args.frames, args.width, args.duration,
            not args.uniform_ink)),
        ('calligraphy_writing.gif', lambda p: save_writing_gif(
            mask, darkness, strokes, p, args.frames, args.width,
            args.duration, args.relief, not args.uniform_ink,
            not args.fill_dry_brush, args.pressure_power, args.ink_effect)),
    ]
    for filename, job in jobs:
        try:
            job(out / filename)
            print(f'[{path.name}] Saved {filename}', flush=True)
        except Exception as exc:
            print(f'[{path.name}] Could not generate {filename}: {exc}', flush=True)
            print('Check Chrome/Chromium and compatible Plotly/Kaleido installation.', flush=True)
    if strokes is None:
        print('NOTE: Writing GIF uses approximate directional reveal; supply --strokes for stroke order.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('image', type=Path, help='Single image, or folder of character images')
    p.add_argument('--out', type=Path, default=Path('calligraphy_output'))
    p.add_argument('--strokes', type=Path, help='Optional JSON of ordered stroke centerlines, original-image coordinates')
    p.add_argument('--size', type=int, default=220)
    p.add_argument('--relief', type=float, default=13)
    p.add_argument('--pressure-power', type=float, default=.72)
    p.add_argument('--ink-effect', type=float, default=.22)
    p.add_argument('--min-ink', type=float, default=.11)
    p.add_argument('--frames', type=int, default=36)
    p.add_argument('--width', type=int, default=720)
    p.add_argument('--duration', type=float, default=.10)
    p.add_argument('--fill-dry-brush', action='store_true', help='Close tiny white ink gaps (off by default)')
    p.add_argument('--uniform-ink', action='store_true', help='Disable ink-density coloring')
    p.add_argument('--no-gif', action='store_true')
    args = p.parse_args()
    if args.image.is_dir():
        if args.strokes:
            p.error('--strokes is supported for a single image only')
        paths = sorted(x for x in args.image.iterdir() if x.suffix.lower() in
                       {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'})
        if not paths:
            p.error('No image files in directory')
        for path in paths:
            process_one(path, args.out / path.stem, args)
    else:
        process_one(args.image, args.out, args)


if __name__ == '__main__':
    main()
