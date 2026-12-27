#!/usr/bin/env python3
"""Find where the dancing actually starts in a clip, so the comparison can open
on the dance instead of on the standing / walking-around pre-roll.

How it works: decode the clip at a small analysis size, build a frame-to-frame
motion curve, and look for the first *sustained* dance segment (a window of
several seconds where most frames move clearly). Short pre-roll actions
(stepping into place, fixing hair, a stray arm wave) never cover the whole
window, so they do not trigger it. Stdlib + ffmpeg only.

Usage:
  python3 find_onset.py me.mp4 [teacher.mp4] [--lag L] [--margin 0.3]
                              [--ffmpeg F] [--fps 12.5] [--width 320]
                              [--window 3.0] [--frac 0.85] [--k 0.30]

Prints JSON:
  me / teacher : {"onset": s, "base": .., "high": .., "threshold": .., "window_fill": ..}
  suggested_start : renderer --start on the aligned timeline. With both clips,
                    null unless both onsets agree with the supplied audio lag.
                    With only Me, a candidate in the source timeline.
  lag_check : when both clips are supplied, reports whether their detected
              onsets agree with the audio lag within 0.35 seconds.
"""
import argparse
import json
import re
import subprocess
from operator import sub


def probe_size(video, ffmpeg):
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", video],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", p.stderr.decode("utf-8", "ignore"))
    if not m:
        raise SystemExit("cannot read video size from %s" % video)
    return int(m.group(1)), int(m.group(2))


def pct(values, q):
    s = sorted(values)
    i = min(len(s) - 1, max(0, int(len(s) * q)))
    return s[i]


def motion_curve(video, ffmpeg, fps, width):
    """Mean absolute grey-level change between consecutive frames."""
    sw, sh = probe_size(video, ffmpeg)
    h = max(2, int(round(sh * width / float(sw) / 2.0)) * 2)
    cmd = [ffmpeg, "-v", "error", "-i", video, "-an",
           "-vf", "fps=%s,scale=%d:%d" % (fps, width, h),
           "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    size = width * h
    n = len(raw) // size
    if n < 8:
        raise SystemExit("too few frames decoded from %s" % video)
    frames = [raw[i * size:(i + 1) * size:4] for i in range(n)]  # every 4th pixel is plenty
    out = []
    for i in range(1, n):
        a, b = frames[i - 1], frames[i]
        out.append(sum(map(abs, map(sub, a, b))) / float(len(a)))
    return out


def find_onset(m, fps, window, frac, k):
    """First moment of a sustained motion segment, or None."""
    if len(m) < 4:
        return None
    base = pct(m, 0.15)
    high = pct(m, 0.70)
    if high - base < 0.8:          # clip is essentially static throughout
        return None
    thr = base + k * (high - base)
    w = max(2, int(round(window * fps)))
    for i in range(0, max(1, len(m) - w + 1)):
        seg = m[i:i + w]
        fill = sum(1 for v in seg if v > thr) / float(len(seg))
        if fill >= frac:
            return {"onset": round(i / float(fps), 2),
                    "base": round(base, 2), "high": round(high, 2),
                    "threshold": round(thr, 2),
                    "window_fill": round(fill, 2)}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("me")
    ap.add_argument("teacher", nargs="?")
    ap.add_argument("--lag", type=float, default=None,
                    help="sync_offset lag: me[t] matches teacher[t + lag]")
    ap.add_argument("--margin", type=float, default=0.3,
                    help="lead-in seconds kept before the onset (default 0.3)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--window", type=float, default=3.0,
                    help="sustained-motion window in seconds (default 3.0)")
    ap.add_argument("--frac", type=float, default=0.85,
                    help="share of frames that must move in the window (default 0.85)")
    ap.add_argument("--k", type=float, default=0.30,
                    help="threshold between base and high motion (default 0.30)")
    a = ap.parse_args()

    res = {"me": find_onset(motion_curve(a.me, a.ffmpeg, a.fps, a.width),
                            a.fps, a.window, a.frac, a.k)}
    res["suggested_start"] = None
    me_onset = res["me"]
    if not a.teacher:
        if me_onset is None:
            res["error"] = "no sustained motion found in me clip"
        elif a.lag is None:
            res["suggested_start"] = round(max(0.0, me_onset["onset"] - a.margin), 2)
        else:
            res["error"] = "include the teacher clip to check the supplied audio lag"
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 2 if "error" in res else 0

    teacher_onset = find_onset(motion_curve(a.teacher, a.ffmpeg, a.fps, a.width),
                               a.fps, a.window, a.frac, a.k)
    res["teacher"] = teacher_onset
    if a.lag is None or me_onset is None or teacher_onset is None:
        res["lag_check"] = {
            "verdict": "check",
            "note": "Audio lag and both onset candidates are needed. Confirm the opening on frames.",
        }
    else:
        measured = teacher_onset["onset"] - me_onset["onset"]
        diff = measured - a.lag
        agrees = abs(diff) <= 0.35
        res["lag_check"] = {
            "offset_measured_from_motion": round(measured, 2),
            "offset_from_sync_script": a.lag,
            "difference": round(diff, 2),
            "verdict": "ok" if agrees else "check",
            "note": ("Confirm the opening on frames before trimming." if agrees else
                     "Motion and audio offsets disagree. Check frames and choose the start manually."),
        }
        if agrees:
            # Each renderer adds its own clip's alignment trim to --start.
            me_trim = max(0.0, -a.lag)
            teacher_trim = max(0.0, a.lag)
            aligned_onset = min(me_onset["onset"] - me_trim,
                                teacher_onset["onset"] - teacher_trim)
            res["suggested_start"] = round(max(0.0, aligned_onset - a.margin), 2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
