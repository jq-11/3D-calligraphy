"""Free-standing cylindrical 3D Chinese calligraphy and two GIFs per character.

Install: pip install numpy scipy pillow scikit-image plotly kaleido imageio trimesh
Chrome/Chromium is required by Kaleido for GIF rendering.

Examples:
 python calligraphy_3d.py character.png --out results
 python calligraphy_3d.py scans/ --out results --frames 48
 python calligraphy_3d.py character.png --strokes strokes.json --out results

Arguments:
Parameter	            Default	    Purpose
    -size	            220	        Image-processing resolution
    -relief	            13	        Overall cylindrical thickness
    -pressure-power	    0.72	    Relationship between stroke width and radius
    -min-ink	        0.11	    Minimum ink-detection threshold
    -frames	            36	        Number of GIF frames
    -width	            720	        GIF image resolution
    -duration	        0.10	    Duration passed to GIF encoder
    -fill-dry-brush	    Off	        Close small gaps in the ink
    -uniform-ink	    Off	        Disable ink-density coloration
    -strokes	        None	    Supply annotated stroke paths
    -no-gif	            Off	        Skip animation generation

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
import time
from datetime import datetime
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage import filters, measure, morphology, transform
import plotly.graph_objects as go
import trimesh


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


@contextmanager
def timed(label):
    start = time.perf_counter()
    log(f"START {label}")
    try:
        yield
    finally:
        log(f"DONE  {label} | {time.perf_counter() - start:.2f}s")


def frame_progress(label, index, total, started):
    # Report the first frame, every ~10%, and the last frame.
    interval = max(1, total // 10)
    if index == 1 or index % interval == 0 or index == total:
        elapsed = time.perf_counter() - started
        eta = elapsed / index * (total - index)
        log(f"{label}: frame {index}/{total} ({index / total:.0%}) | "
            f"elapsed {elapsed:.1f}s | ETA {eta:.1f}s")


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
    """Build a free-standing network of rounded, variable-radius 3D tubes.

    The 2D skeleton is the tube centerline; local half-width estimates radius.
    X = horizontal, Z = vertical (character stays upright), Y = tube depth.
    This is not a flat extrusion and has no back plate.
    """
    ink = mask.copy()
    if not flying_white:
        ink = morphology.binary_closing(ink, morphology.disk(2))
    if not ink.any():
        raise ValueError('Empty ink mask')
    skeleton = morphology.skeletonize(ink)
    if not skeleton.any():
        raise ValueError('Could not skeletonize the character')
    widths = distance_transform_edt(ink).astype(np.float32)
    # Radius is inferred from the original brush footprint. Keep this in
    # approximately the same scale as the photographed stroke widths.
    radius_at_skeleton = np.maximum(widths, .8) ** pressure_power
    radius_at_skeleton *= np.maximum(np.median(widths[skeleton]), 1.) ** (1-pressure_power)
    radius_at_skeleton *= max(relief, .1) / 13.
    if tip_paths:
        yy, xx = np.indices(mask.shape)
        for stroke in tip_paths:
            pts = np.asarray(stroke['points'], float)
            for point, neighbor, key in ((pts[0], pts[1], 'start_tip'),
                                         (pts[-1], pts[-2], 'end_tip')):
                style = stroke.get(key, 'natural')
                if style == 'natural':
                    continue
                radius = max(2., np.linalg.norm(point-neighbor)*.8)
                influence = np.exp(-.5*((xx-point[0])**2+(yy-point[1])**2)/radius**2)
                if style == 'exposed':
                    radius_at_skeleton *= (1-.7*influence)
                elif style == 'concealed':
                    radius_at_skeleton *= (1+.12*influence)
    # For each XY location, find its closest centerline point and that point's
    # radius. Each depth slice forms a circular tube section around the skeleton.
    distance, indices = distance_transform_edt(~skeleton, return_indices=True)
    radii = radius_at_skeleton[indices[0], indices[1]]
    max_radius = float(np.max(radius_at_skeleton[skeleton]))
    depth_extent = int(np.ceil(max_radius + 3))
    depth = np.arange(-depth_extent, depth_extent+1, dtype=np.float32)
    # Volume axes: image-row, depth, image-column.
    field = (radii[:, None, :]**2 - distance[:, None, :]**2 - depth[None, :, None]**2)
    volume = gaussian_filter((field >= 0).astype(np.float32), sigma=(.45, .5, .45))
    # Add a one-voxel border for marching cubes to close every surface.
    volume = np.pad(volume, 1)
    verts, faces, _, _ = measure.marching_cubes(volume, level=.45)
    # Image top is positive world Z. Depth is world Y.
    xyz = np.column_stack((verts[:, 2]-1-mask.shape[1]/2,
                           verts[:, 1]-1-depth_extent,
                           mask.shape[0]/2-(verts[:, 0]-1)))
    mesh = trimesh.Trimesh(vertices=xyz, faces=faces, process=True)
    mesh.fix_normals()
    yy = np.clip(np.rint(verts[:, 0]-1).astype(int), 0, mask.shape[0]-1)
    xx = np.clip(np.rint(verts[:, 2]-1).astype(int), 0, mask.shape[1]-1)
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
                                 camera=dict(eye=eye or dict(x=.35, y=-2.3, z=.32),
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
        span = max(np.ptp(verts[:, 0]), np.ptp(verts[:, 2])) * .60
        cx, cy = np.mean([verts[:, 0].min(), verts[:, 0].max()]), np.mean([verts[:, 1].min(), verts[:, 1].max()])
        ax.set(xlim=(cx-span, cx+span), ylim=(-span, span),
               zlim=(-span, span))
        ax.set_box_aspect((1, 1, 1))
        camera = fig.layout.scene.camera.eye
        elev = np.degrees(np.arctan2(camera.z, np.hypot(camera.x, camera.y)))
        azim = np.degrees(np.arctan2(camera.y, camera.x))
        ax.view_init(elev=elev, azim=azim, vertical_axis="z")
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
    started = time.perf_counter()
    for i, t in enumerate(np.linspace(0, 2 * np.pi, frames, endpoint=False), 1):
        fig.update_layout(scene_camera=dict(eye=dict(x=2.5 * np.sin(t),
                                                     y=-2.5 * np.cos(t), z=.22),
                                            up=dict(x=0, y=0, z=1)))
        images.append(render(fig, width))
        frame_progress("Spinning GIF", i, frames, started)
    with timed("Encode spinning GIF"):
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
    with timed("Compute writing reveal sequence"):
        partial_maps = progress_maps(mask, strokes, frames)
    started = time.perf_counter()
    for i, partial in enumerate(partial_maps, 1):
        if partial.sum() < 8:
            images.append(np.full((width, width, 3), [245, 241, 233], dtype=np.uint8))
            frame_progress("Writing GIF", i, frames, started)
            continue
        try:
            mesh, tone = sculpt_mesh(partial, darkness, relief=relief,
                                    pressure_power=pressure_power,
                                    ink_effect=ink_effect, flying_white=flying_white,
                                    tip_paths=None)  # Don't distort temporary reveal boundaries.
            fig = plotly_figure(mesh, tone, eye=dict(x=.4, y=-2.0, z=.28),
                                title='Brushstroke Formation — 3D Calligraphy',
                                show_ink_density=show_ink_density)
            # Lock bounds across frames to prevent the model from jumping/zooming.
            span = mask.shape[0] / 2
            fig.update_layout(scene=dict(aspectmode='cube',
                                         xaxis=dict(visible=False, range=[-span, span]),
                                         yaxis=dict(visible=False, range=[-span, span]),
                                         zaxis=dict(visible=False, range=[-span, span])))
            last = render(fig, width)
            images.append(last)
        except ValueError:
            images.append(last if last is not None else
                          np.full((width, width, 3), [245, 241, 233], dtype=np.uint8))
        frame_progress("Writing GIF", i, frames, started)
    with timed("Encode writing GIF"):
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
    overall = time.perf_counter()
    log(f"Processing {path.name} -> {out}")
    try:
        with timed("Create output directory"):
            out.mkdir(parents=True, exist_ok=True)
        with timed("[1/6] Preprocess image and load stroke paths"):
            mask, darkness, mapper = prepare_image(path, args.size, min_ink=args.min_ink)
            strokes = load_strokes(args.strokes, mapper)
            Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).save(
                out / 'cleaned_character.png')
        with timed("[2/6] Build cylindrical 3D mesh"):
            mesh, tone = sculpt_mesh(mask, darkness, relief=args.relief,
                                    pressure_power=args.pressure_power,
                                    ink_effect=args.ink_effect,
                                    flying_white=not args.fill_dry_brush,
                                    tip_paths=strokes)
            log(f"Mesh: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")
        with timed("[3/6] Export interactive HTML and OBJ"):
            mesh.export(out / 'calligraphy_3d.obj')
            plotly_figure(mesh, tone, show_ink_density=not args.uniform_ink).write_html(
                str(out / 'calligraphy_3d.html'), include_plotlyjs=True)
        log(f"Saved cleaned image, interactive HTML and OBJ to {out}")
        if args.no_gif:
            log("Skipping GIFs (--no-gif)")
            return
        jobs = [
            ('[4/6] Render spinning GIF', 'calligraphy_spin.gif', lambda p: save_spin_gif(
                mesh, tone, p, args.frames, args.width, args.duration,
                not args.uniform_ink)),
            ('[5/6] Render writing GIF', 'calligraphy_writing.gif', lambda p: save_writing_gif(
                mask, darkness, strokes, p, args.frames, args.width,
                args.duration, args.relief, not args.uniform_ink,
                not args.fill_dry_brush, args.pressure_power, args.ink_effect)),
        ]
        for label, filename, job in jobs:
            try:
                with timed(label):
                    job(out / filename)
                log(f"Saved {out / filename}")
            except Exception as exc:
                log(f"ERROR generating {filename}: {exc}")
                log("Check Chrome/Chromium and compatible Plotly/Kaleido installation.")
        if strokes is None:
            log("NOTE: Writing GIF uses approximate directional reveal; supply --strokes for stroke order.")
        with timed("[6/6] Verify output files"):
            for filename in ('cleaned_character.png', 'calligraphy_3d.html',
                             'calligraphy_3d.obj', 'calligraphy_spin.gif',
                             'calligraphy_writing.gif'):
                target = out / filename
                log(f"{'OK' if target.exists() else 'MISSING'} {filename}"
                    + (f" ({target.stat().st_size / 1024:.1f} KiB)" if target.exists() else ''))
    finally:
        log(f"TOTAL {path.name}: {time.perf_counter() - overall:.2f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('image', type=Path, help='Single image, or folder of character images')
    p.add_argument('--out', type=Path, default=Path('calligraphy_output'))
    p.add_argument('--strokes', type=Path, help='Optional JSON of ordered stroke centerlines, original-image coordinates')
    p.add_argument('--size', type=int, default=220)
    p.add_argument('--relief', type=float, default=13, help='Tube diameter scale: 13=natural, 18=thicker, 8=thinner')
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
    batch_started = time.perf_counter()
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
    log(f"ALL DONE | total runtime {time.perf_counter() - batch_started:.2f}s")


if __name__ == '__main__':
    main()
