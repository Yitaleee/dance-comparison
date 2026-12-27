#!/usr/bin/env python3
"""Track one dancer through a clip after the user marks them on a single frame.

No face recognition and no ML: the clicked box gives a colour model, and the
dancer is followed frame to frame by continuity (predicted position + search
window + column-profile centroid). Frames where the dancer cannot be found are
"coast" frames (velocity prediction) and are flagged, so the caller can review
them before trusting the track.

Output track JSON: [[t, cx, conf, coast], ...]
  t     seconds (frame k at --fps)
  cx    dancer centre x, expressed in a --out-width-wide frame (default 960)
  conf  0..1 share of the anchor's colour mass found in the tracked column run
  coast 1 when this frame was extrapolated (position not observed)

Dependency-free (stdlib + ffmpeg), so it runs anywhere the render script runs.
"""
import argparse
import json
import math
import subprocess
import sys


def probe_size(video, ffmpeg, ffprobe):
    """Width/height of the first video stream (ffprobe when present, else ffmpeg -i)."""
    try:
        probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width,height", "-of", "csv=p=0", video],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        sw, sh = [int(x) for x in probe.stdout.decode().strip().split(",")[:2]]
        return sw, sh
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", video], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    text = p.stderr.decode("utf-8", "ignore")
    import re as _re
    m = _re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", text)
    if not m:
        raise SystemExit("cannot read video size from %s" % video)
    return int(m.group(1)), int(m.group(2))


def read_band_frames(video, ffmpeg, ffprobe, width, fps, band):
    """Decode the clip at a small analysis size and keep only the body band."""
    sw, sh = probe_size(video, ffmpeg, ffprobe)
    scale = width / float(sw)
    W = width
    H = max(2, int(round(sh * scale / 2.0)) * 2)
    band_s = [max(0, int(round(band["y0"] * scale))),
              min(H, int(round(band["y1"] * scale)))]
    if band_s[1] - band_s[0] < 8:
        raise SystemExit("body band is too thin after scaling")

    cmd = [ffmpeg, "-v", "error", "-i", video, "-an",
           "-vf", "fps=%s,scale=%d:%d" % (fps, W, H),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    rowbytes = W * 3
    frames = []
    while True:
        buf = proc.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        frames.append(buf[band_s[0] * rowbytes: band_s[1] * rowbytes])
    proc.wait()
    return frames, W, band_s[0], scale


def build_model(band_bytes, W, band_y0, box_band, bits=2):
    """Colour model of the anchor box, minus colours that also dominate its surround."""
    x0, y0, x1, y1 = box_band
    nrows = len(band_bytes) // (W * 3)
    shift = 8 - bits
    nbins = 1 << (3 * bits)
    hist = [0] * nbins
    total = 0
    for y in range(y0, y1):
        base = (y - band_y0) * W * 3
        row = band_bytes[base:base + W * 3]
        for x in range(x0, x1):
            r = row[x * 3] >> shift
            g = row[x * 3 + 1] >> shift
            b = row[x * 3 + 2] >> shift
            hist[(r << (2 * bits)) | (g << bits) | b] += 1
            total += 1
    if total == 0:
        raise SystemExit("anchor box is empty")
    # surrounding ring = padded box minus box, used as a background estimate
    m = max(3, int(round(0.3 * min(x1 - x0, y1 - y0))))
    rx0, ry0 = max(0, x0 - m), max(0, y0 - m)
    rx1, ry1 = min(W, x1 + m), min(nrows + band_y0, y1 + m)
    ring = [0] * nbins
    rtotal = 0
    for y in range(ry0, ry1):
        base = (y - band_y0) * W * 3
        row = band_bytes[base:base + W * 3]
        for x in range(rx0, rx1):
            if x0 <= x < x1 and y0 <= y < y1:
                continue
            r = row[x * 3] >> shift
            g = row[x * 3 + 1] >> shift
            b = row[x * 3 + 2] >> shift
            ring[(r << (2 * bits)) | (g << bits) | b] += 1
            rtotal += 1
    rtotal = max(rtotal, 1)
    table = bytearray(nbins)
    anchor_mass = 0
    for i, c in enumerate(hist):
        if c < max(3, 0.03 * total):
            continue
        p_in = c / float(total)
        p_ring = ring[i] / float(rtotal)
        if p_in > 1.6 * p_ring:  # must be clearly more common on the dancer
            table[i] = 1
            anchor_mass += c
    if anchor_mass < 0.08 * total:
        raise SystemExit("anchor box does not give a usable colour model — "
                         "draw a tighter box on the dancer's clothes")
    return table, anchor_mass, (x1 - x0)


def frame_cols(frame, W, nrows, x0, x1, table):
    """Column profile of model-matching pixels inside the window."""
    cols = [0] * (x1 - x0)
    for y in range(nrows):
        base = y * W * 3
        row = frame[base:base + W * 3]
        for idx, x in enumerate(range(x0, x1)):
            r = row[x * 3] >> 6
            g = row[x * 3 + 1] >> 6
            b = row[x * 3 + 2] >> 6
            if table[(r << 4) | (g << 2) | b]:
                cols[idx] += 1
    return cols


def find_runs(cols, x0):
    """Contiguous runs of the smoothed column profile -> [(cx, mass, width)]."""
    n = len(cols)
    if n < 5:
        return []
    k = 5
    cs = []
    for i in range(n):
        lo = max(0, i - k // 2)
        hi = min(n, i + k // 2 + 1)
        cs.append(sum(cols[lo:hi]) / float(hi - lo))
    peak = max(cs)
    if peak <= 1.2:
        return []
    thr = max(0.25 * peak, 1.0)
    runs = []
    i = 0
    while i < n:
        if cs[i] <= thr:
            i += 1
            continue
        j = i
        while j + 1 < n and cs[j + 1] > thr:
            j += 1
        w = cs[i:j + 1]
        wsum = sum(w)
        if wsum > 0:
            cx = sum((x0 + i + t) * v for t, v in enumerate(w)) / wsum
            mass = sum(cols[i:j + 1])
            runs.append((cx, mass, j - i + 1))
        i = j + 1
    return runs


def track(frames, W, band_y0, model, anchor_box, k0, fps, out_scale,
          win, anchor_mass, anchor_w, min_fill):
    table = model
    bx0, by0, bx1, by1 = anchor_box
    n = len(frames)
    res = [None] * n
    half = (bx1 - bx0) / 2.0
    nrows = len(frames[0]) // (W * 3)

    def step(k, px, v):
        pred = px + v
        x0 = max(0, int(round(pred - win)))
        x1 = min(W, int(round(pred + win)))
        cols = frame_cols(frames[k], W, nrows, x0, x1, table)
        best = None
        for cx, mass, runw in find_runs(cols, x0):
            if not (0.4 * anchor_w <= runw <= 1.9 * anchor_w):
                continue
            if mass < 0.28 * anchor_mass:
                continue
            # prefer the blob closest to the prediction, not the tallest one
            d = abs(cx - pred) / max(1.0, float(win) * 0.55)
            score = mass * math.exp(-0.5 * d * d)
            if best is None or score > best[0]:
                best = (score, cx, mass)
        if best is not None:
            _, cx, mass = best
            conf = max(0.0, min(1.0, mass / float(anchor_mass)))
            nv = 0.6 * v + 0.4 * (cx - px)
            return cx, nv, conf, 0
        nv = 0.65 * v
        return px + v, nv, 0.0, 1

    px, v = anchor_box[0] + half, 0.0
    for k in range(k0, n):
        cx, v, conf, coast = step(k, px, v)
        res[k] = (cx, conf, coast)
        px = cx
    px, v = anchor_box[0] + half, 0.0
    for k in range(k0 - 1, -1, -1):
        cx, v, conf, coast = step(k, px, v)
        res[k] = (cx, conf, coast)
        px = cx

    out = []
    for k in range(n):
        cx, conf, coast = res[k]
        out.append([round(k / fps, 2), round(cx * out_scale, 1), round(conf, 2), coast])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--time", type=float, required=True, help="anchor frame time (s)")
    ap.add_argument("--box", required=True, help="x0,y0,x1,y1 around the dancer on the anchor frame (source px)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--width", type=int, default=320, help="analysis frame width (default 320)")
    ap.add_argument("--fps", type=float, default=12.5, help="analysis frame rate (default 12.5)")
    ap.add_argument("--out-width", type=float, default=960,
                    help="coordinate width of the output track (default 960)")
    ap.add_argument("--window", type=float, default=42,
                    help="search half-width in output px (default 42)")
    ap.add_argument("--pad", type=float, default=0.22,
                    help="vertical band padding around the anchor box (fraction of box height)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    bx0, by0, bx1, by1 = [float(v) for v in a.box.split(",")]
    sw, sh = probe_size(a.video, a.ffmpeg, a.ffprobe)
    bh = by1 - by0
    band = {"y0": max(0.0, by0 - a.pad * bh), "y1": min(float(sh), by1 + a.pad * bh)}

    frames, W, band_y0, scale = read_band_frames(a.video, a.ffmpeg, a.ffprobe,
                                                 a.width, a.fps, band)
    if not frames:
        raise SystemExit("no frames decoded")
    k0 = int(round(a.time * a.fps))
    k0 = min(max(k0, 0), len(frames) - 1)
    box_band = [int(round(bx0 * scale)), int(round(by0 * scale)),
                int(round(bx1 * scale)), int(round(by1 * scale))]
    table, anchor_mass, anchor_w = build_model(frames[k0], W, band_y0, box_band)
    win = int(round(a.window / a.out_width * W))
    out_scale = a.out_width / float(W)
    track_json = track(frames, W, band_y0, table, box_band, k0, a.fps, out_scale,
                       win, anchor_mass, anchor_w, 0.2)
    json.dump(track_json, open(a.output, "w"))

    coast = [r for r in track_json if r[3]]
    low = [r for r in track_json if (not r[3]) and r[2] < 0.35]
    cxs = [r[1] for r in track_json]
    summary = {
        "frames": len(track_json),
        "fps": a.fps,
        "anchor_frame": k0,
        "anchor_cx": track_json[k0][1],
        "coast_frames": len(coast),
        "coast_times": [r[0] for r in coast][:40],
        "low_conf_frames": len(low),
        "low_conf_times": [r[0] for r in low][:40],
        "cx_min": min(cxs), "cx_max": max(cxs),
        "confidence_median": sorted(r[2] for r in track_json)[len(track_json) // 2],
        "output": a.output,
    }
    print(json.dumps(summary, ensure_ascii=False))
    if len(coast) > 0.12 * len(track_json):
        print("WARNING: more than 12% of frames are coasting — review the track "
              "against a contact sheet before rendering.", file=sys.stderr)


if __name__ == "__main__":
    main()
