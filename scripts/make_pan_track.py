#!/usr/bin/env python3
"""Turn a raw dancer track (centre-x per frame) into a pan track for render_dynamic.py.

Steps: fill coast frames by linear interpolation -> median filter (drop spikes) ->
gaussian smooth (no camera jitter) -> resample on the output frame grid (t0 + k/fps)
-> optional speed limit -> centre the crop on the dancer -> clamp to the source
-> quantise x to even pixels.

Input track JSON: [[t, cx], ...] or [[t, cx, ...extra], ...] (t in seconds, cx in
pixels of a frame whose width is --track-width, default 960).
Output track JSON: [[t_out, x_left], ...] ready for render_dynamic.py --me-track /
--teacher-track (t_out = 0, 1/fps, ... relative to the start of the output clip).
"""
import argparse
import json
import math
import statistics


def load_track(path, cx_scale):
    raw = json.load(open(path))
    pts = []
    for row in raw:
        t = float(row[0])
        cx = row[1]
        if cx is None:
            pts.append((t, None))
        else:
            pts.append((t, float(cx) * cx_scale))
    return pts


def fill_gaps(pts):
    """Linear interpolation over None entries; nearest value at the ends."""
    out = [p[1] for p in pts]
    ts = [p[0] for p in pts]
    n = len(out)
    last = None
    for i in range(n):
        if out[i] is not None:
            last = i
            continue
        nxt = None
        for j in range(i + 1, n):
            if out[j] is not None:
                nxt = j
                break
        if last is None and nxt is None:
            raise SystemExit("track has no valid positions at all")
        if last is None:
            out[i] = out[nxt]
        elif nxt is None:
            out[i] = out[last]
        else:
            w = (ts[i] - ts[last]) / (ts[nxt] - ts[last])
            out[i] = out[last] * (1 - w) + out[nxt] * w
    return out


def median_filter(vals, k):
    if k <= 1:
        return vals[:]
    half = k // 2
    n = len(vals)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(statistics.median(vals[lo:hi]))
    return out


def gaussian_smooth(ts, vals, sigma_s):
    if sigma_s <= 0:
        return vals[:]
    n = len(vals)
    out = []
    for i in range(n):
        wsum = 0.0
        acc = 0.0
        ti = ts[i]
        for j in range(n):
            dt = ts[j] - ti
            if abs(dt) > 3.5 * sigma_s:
                continue
            w = math.exp(-0.5 * (dt / sigma_s) ** 2)
            acc += vals[j] * w
            wsum += w
        out.append(acc / wsum)
    return out


def interp_at(ts, vals, t):
    if t <= ts[0]:
        return vals[0]
    if t >= ts[-1]:
        return vals[-1]
    lo, hi = 0, len(ts) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ts[mid] <= t:
            lo = mid
        else:
            hi = mid
    span = ts[hi] - ts[lo]
    if span <= 0:
        return vals[lo]
    w = (t - ts[lo]) / span
    return vals[lo] * (1 - w) + vals[hi] * w


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track")
    ap.add_argument("--crop-w", type=float, required=True, help="crop width (source px)")
    ap.add_argument("--src-w", type=float, default=3840, help="source frame width (px)")
    ap.add_argument("--track-width", type=float, default=960,
                    help="frame width the track coordinates were measured on")
    ap.add_argument("--t0", type=float, default=0.0,
                    help="source time (s) that becomes output t=0 for this clip")
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--median", type=int, default=3, help="median filter width (frames)")
    ap.add_argument("--sigma", type=float, default=0.15, help="gaussian sigma (seconds)")
    ap.add_argument("--max-speed", type=float, default=4000.0,
                    help="max pan speed in source px/s (0 = unlimited)")
    ap.add_argument("--fixed-x", type=float, default=None,
                    help="ignore the track and hold this x (source px)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    n_out = int(round(a.duration * a.fps)) + 1
    times = [k / a.fps for k in range(n_out)]

    if a.fixed_x is not None:
        xs = [a.fixed_x] * n_out
    else:
        cx_scale = a.src_w / a.track_width
        pts = load_track(a.track, cx_scale)
        ts = [p[0] for p in pts]
        filled = fill_gaps(pts)
        med = median_filter(filled, a.median)
        sm = gaussian_smooth(ts, med, a.sigma)

        max_x = a.src_w - a.crop_w
        xs = []
        prev = None
        for t in times:
            cx = interp_at(ts, sm, a.t0 + t)
            x = cx - a.crop_w / 2.0
            if a.max_speed > 0 and prev is not None:
                step = a.max_speed / a.fps
                x = min(max(x, prev - step), prev + step)
            x = min(max(x, 0.0), max_x)
            x = 2.0 * round(x / 2.0)  # even pixels
            xs.append(int(x))
            prev = x

    json.dump([[round(t, 2), x] for t, x in zip(times, xs)], open(a.output, "w"))
    print(json.dumps({
        "output": a.output, "frames": n_out, "fps": a.fps,
        "x_min": min(xs), "x_max": max(xs),
        "travel_px": max(xs) - min(xs),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
