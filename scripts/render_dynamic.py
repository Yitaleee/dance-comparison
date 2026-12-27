#!/usr/bin/env python3
"""Synchronized side-by-side dance comparison with optional per-frame pan tracking.

Both panels end up exactly the same size: (2 * panel_width) x (body_height + band).
Each side: crop (fixed, or panning in x from a track) -> isotropic scale to panel
width -> centred in the shared body height -> one top label band. No bottom bar.

Example:
  python3 render_dynamic.py me.mp4 teacher.mp4 --lag 0.08 --duration 60.5 \
      --me-crop 660:1088:0:660 --me-track me_track.json \
      --teacher-crop 988:1628:1526:528 \
      --panel-width 680 --body-height 1120 --band 64 --fps 25 \
      --output out/Ditto

Track JSON: [[t_seconds, x_source_pixels], ...] where x is the crop's left edge
in the source frame (times relative to the trimmed clip start). x is clamped to
[0, source_width - crop_width] and quantised to even pixels; t is linearly
interpolated per frame.

Requires ffmpeg (libx264, drawtext, sendcmd) and ffprobe on PATH.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_crop(spec):
    parts = spec.split(':')
    if len(parts) != 4:
        raise SystemExit(f'crop must be w:h:x:y in source pixels, got {spec!r}')
    w, h, x, y = (int(v) for v in parts)
    if w % 2 or h % 2:
        raise SystemExit(f'crop width/height must be even: {spec}')
    return w, h, x, y


def probe_size(path, ffmpeg):
    try:
        out = subprocess.check_output(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(path)],
            stderr=subprocess.DEVNULL, text=True).strip().splitlines()[0]
        w, h = out.split(',')[:2]
        return int(w), int(h)
    except Exception:
        pass
    p = subprocess.run([ffmpeg, '-hide_banner', '-i', str(path)],
                       capture_output=True, text=True)
    m = re.search(r'Video:.*?(\d{2,5})x(\d{2,5})', p.stderr)
    if not m:
        raise SystemExit(f'cannot probe video size of {path}')
    return int(m.group(1)), int(m.group(2))


def load_track(path):
    pts = json.loads(Path(path).read_text())
    if not isinstance(pts, list) or not pts:
        raise SystemExit(f'track must be a non-empty [[t, x], ...] list: {path}')
    pts = sorted((float(t), float(x)) for t, x in pts)
    return [p[0] for p in pts], [p[1] for p in pts]


def interp(ts, xs, t):
    if t <= ts[0]:
        return xs[0]
    if t >= ts[-1]:
        return xs[-1]
    lo, hi = 0, len(ts) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ts[mid] <= t:
            lo = mid
        else:
            hi = mid
    if ts[hi] == ts[lo]:
        return xs[hi]
    return xs[lo] + (xs[hi] - xs[lo]) * (t - ts[lo]) / (ts[hi] - ts[lo])


def track_to_cmds(track_path, crop_w, fallback_x, src_w, dur, fps, name, cmd_path):
    ts, xs = load_track(track_path)
    hi = src_w - crop_w
    if hi < 0:
        raise SystemExit(f'crop width {crop_w} exceeds source width {src_w}')
    n = int(round(dur * fps)) + 1
    lines = []
    for i in range(n):
        t = i / fps
        x = interp(ts, xs, t) if ts else fallback_x
        x = int(round(max(0.0, min(float(hi), x)) / 2.0)) * 2
        lines.append(f'{t:.3f} crop@{name} x {x};')
    Path(cmd_path).write_text('\n'.join(lines) + '\n')
    return lines[0].split()[-1].rstrip(';'), lines[-1].split()[-1].rstrip(';')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('me')
    ap.add_argument('teacher')
    ap.add_argument('--lag', type=float, required=True,
                    help='seconds; positive trims teacher, negative trims Me')
    ap.add_argument('--duration', type=float, required=True)
    ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--me-crop', required=True, help='w:h:x:y source pixels')
    ap.add_argument('--teacher-crop', required=True, help='w:h:x:y source pixels')
    ap.add_argument('--me-track', help='JSON [[t, x], ...] panning the Me crop left edge')
    ap.add_argument('--teacher-track', help='JSON [[t, x], ...] panning the Teacher crop left edge')
    ap.add_argument('--panel-width', type=int, default=680)
    ap.add_argument('--body-height', type=int, default=1120)
    ap.add_argument('--band', type=int, default=64)
    ap.add_argument('--fps', type=int, default=25)
    ap.add_argument('--audio', choices=['me', 'teacher'], default='me')
    ap.add_argument('--font', help='font file for the Me/Teacher labels (default: ffmpeg default)')
    ap.add_argument('--crf', type=int, default=18)
    ap.add_argument('--preset', default='fast')
    ap.add_argument('--ffmpeg', default='ffmpeg')
    ap.add_argument('--output', required=True,
                    help='output path; original speed gets .mp4, 0.75x gets _slow.mp4')
    a = ap.parse_args()

    panel_w, body_h, band = a.panel_width, a.body_height, a.band
    for label, v in (('panel-width', panel_w), ('body-height', body_h), ('band', band)):
        if v % 2 or v <= 0:
            raise SystemExit(f'--{label} must be a positive even number, got {v}')
    if body_h <= 0 or panel_w <= 0:
        raise SystemExit('panel size must be positive')

    sides = [('me', a.me, a.me_crop, a.me_track, 0),
             ('teacher', a.teacher, a.teacher_crop, a.teacher_track, 1)]
    parsed, sizes = {}, {}
    for name, path, crop, track, idx in sides:
        w, h, x, y = parse_crop(crop)
        sw, sh = probe_size(path, a.ffmpeg)
        sizes[name] = (sw, sh)
        if x < 0 or y < 0 or x + w > sw or y + h > sh:
            raise SystemExit(f'{name} crop {crop} does not fit in {sw}x{sh}')
        if w != 2 * round(w / 2):
            raise SystemExit(f'{name} crop width must be even')
        parsed[name] = (w, h, x, y)

    with tempfile.TemporaryDirectory(prefix='dance_cmp_') as tmp:
        tmp = Path(tmp)
        filters = []
        for name, path, crop, track, idx in sides:
            w, h, x, y = parsed[name]
            sw, sh = sizes[name]
            lead = ''
            if track:
                cmd = tmp / f'track_{name}.txt'
                x_first, x_last = track_to_cmds(track, w, x, sw, a.duration, a.fps, name, cmd)
                print(f'{name}: tracked pan x {x_first}..{x_last} (crop {w}x{h}, source {sw}x{sh})')
                lead = f'sendcmd=f={cmd},'
            label = 'Me' if name == 'me' else 'Teacher'
            font = f'fontfile={a.font}:' if a.font else ''
            vf = (
                f'[{idx}:v]{lead}crop@{name}={w}:{h}:{x}:{y},'
                f'scale={panel_w}:-2,setsar=1,'
                f'pad={panel_w}:{body_h}:(ow-iw)/2:(oh-ih)/2:black,'
                f'pad=iw:ih+{band}:0:{band}:black,'
                f'drawtext={font}text={label}:fontcolor=white:fontsize=32:'
                f'x=(w-tw)/2:y=({band}-th)/2,'
                f'trim=duration={a.duration},setpts=(PTS-STARTPTS)/{{speed}},fps={a.fps}[v{idx}]'
            )
            filters.append(vf)
        filters.append('[v0][v1]hstack=inputs=2[v]')
        ai = 0 if a.audio == 'me' else 1
        filters.append(
            f'[{ai}:a]atrim=duration={a.duration},asetpts=PTS-STARTPTS,atempo={{speed}}[a]')

        for speed, suffix in ((1, ''), (0.75, '_slow')):
            chain = [f.format(speed=speed) if '{speed}' in f else f for f in filters]
            out = Path(a.output + suffix + '.mp4')
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                a.ffmpeg, '-hide_banner', '-y',
                '-ss', str(a.start + max(0.0, -a.lag)), '-i', a.me,
                '-ss', str(a.start + max(0.0, a.lag)), '-i', a.teacher,
                '-filter_complex_threads', '2', '-filter_complex', ';'.join(chain),
                '-map', '[v]', '-map', '[a]',
                '-c:v', 'libx264', '-crf', str(a.crf), '-preset', a.preset,
                '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
                '-movflags', '+faststart', '-shortest', str(out),
            ]
            print(f'rendering {out} ({2 * panel_w}x{body_h + band})', flush=True)
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
