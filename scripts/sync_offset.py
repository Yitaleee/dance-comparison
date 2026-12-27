#!/usr/bin/env python3
"""Estimate the music-time offset between the Me and Teacher clips.

Pipeline: ffmpeg -> mono PCM -> amplitude envelope (100 Hz) -> multi-window
normalised correlation -> consensus lag -> fine waveform refinement.

Output: single JSON line on stdout (and a readable summary on stderr).

Convention (same as render_dynamic.py --lag):
  lag = seconds to trim from Me when lag < 0   (Me content occurs later in its file)
  lag = seconds to trim from Teacher when lag > 0
  i.e. lag = s where me[t] matches teacher[t + s]
"""
import argparse
import array
import json
import math
import subprocess
import sys

SR = 8000
HOP = 80  # 10 ms -> 100 Hz envelope


def read_pcm(path, ffmpeg):
    cmd = [ffmpeg, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
           "-f", "s16le", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    pcm = array.array("h")
    pcm.frombytes(raw[: len(raw) - len(raw) % 2])
    return pcm


def envelope(pcm):
    n = len(pcm) // HOP
    env = [0.0] * n
    for i in range(n):
        s = 0.0
        base = i * HOP
        for j in range(base, base + HOP):
            v = pcm[j]
            s += v * v
        env[i] = math.sqrt(s / HOP)
    # light smoothing (3 frames = 30 ms)
    out = env[:]
    for i in range(1, n - 1):
        out[i] = (env[i - 1] + 2.0 * env[i] + env[i + 1]) / 4.0
    return out


def zscores(seg):
    m = sum(seg) / len(seg)
    var = sum((v - m) ** 2 for v in seg) / len(seg)
    sd = math.sqrt(var) or 1.0
    return [(v - m) / sd for v in seg]


def corr_at(a, b, start_b, length):
    """Pearson correlation of a[0:length] with b[start_b:start_b+length]."""
    seg = b[start_b:start_b + length]
    if len(seg) < length:
        return 0.0, -1.0
    ma = sum(a[:length]) / length
    mb = sum(seg) / length
    num = 0.0
    da = 0.0
    db = 0.0
    for i in range(length):
        x = a[i] - ma
        y = seg[i] - mb
        num += x * y
        da += x * x
        db += y * y
    den = math.sqrt(da * db)
    if den <= 1e-9:
        return 0.0, -1.0
    return num / den, mb


def best_lag_window(me, te, w_start, w_len, max_shift):
    """Search shift s (frames at 100 Hz): me[t] aligns with te[t + s].
    Positive s => Me is earlier than Teacher."""
    a = me[w_start:w_start + w_len]
    if len(a) < w_len:
        return None
    best = (-2.0, 0)
    runner = -2.0
    scores = []
    for s in range(-max_shift, max_shift + 1):
        b0 = w_start + s
        if b0 < 0 or b0 + w_len > len(te):
            continue
        c, _ = corr_at(a, te, b0, w_len)
        scores.append((c, s))
        if c > best[0]:
            best = (c, s)
    if not scores:
        return None
    scores.sort(reverse=True)
    for c, s in scores[1:]:
        if abs(s - best[1]) > 25:  # >250 ms away counts as an independent peak
            runner = c
            break
    return {"corr": round(best[0], 4), "shift_s": best[1] / 100.0,
            "runner_up": round(runner, 4), "margin": round(best[0] - runner, 4)}


def refine_waveform(me_pcm, te_pcm, coarse_s):
    """Refine around coarse lag with raw-waveform correlation (±60 ms)."""
    n = min(len(me_pcm), len(te_pcm))
    if coarse_s >= 0:
        shift = int(coarse_s * SR)  # me earlier: me[t] == te[t + shift]
        a = me_pcm[: n - shift]
        b = te_pcm[shift:n]
    else:
        shift = int(-coarse_s * SR)  # te earlier: me[t + shift] == te[t]
        a = me_pcm[shift:n]
        b = te_pcm[: n - shift]
    # work on a centre excerpt to keep it cheap
    span = int(8.0 * SR)
    mid = len(a) // 2
    a0 = max(0, mid - span // 2)
    a1 = min(len(a), a0 + span)
    seg = a[a0:a1]
    base = a0
    win = int(0.06 * SR)
    best = (-2.0, 0)
    for d in range(-win, win + 1, 8):
        s = base + d
        if s < 0 or s + len(seg) > len(b):
            continue
        num = 0.0
        da = 0.0
        db = 0.0
        step = 4
        for i in range(0, len(seg), step):
            x = seg[i]
            y = b[s + i]
            num += x * y
            da += x * x
            db += y * y
        den = math.sqrt(da * db) or 1.0
        c = num / den
        if c > best[0]:
            best = (c, d)
    fine = best[1] / SR
    return round(coarse_s + fine, 3), round(best[0], 4)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("me")
    p.add_argument("teacher")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--max-lag", type=float, default=8.0,
                   help="search radius in seconds (default 8)")
    p.add_argument("--window", type=float, default=10.0,
                   help="correlation window length in seconds (default 10)")
    p.add_argument("--windows", type=int, default=5,
                   help="number of evenly spaced windows (default 5)")
    p.add_argument("--json", action="store_true", help="only print JSON")
    a = p.parse_args()

    me_pcm = read_pcm(a.me, a.ffmpeg)
    te_pcm = read_pcm(a.teacher, a.ffmpeg)
    me = envelope(me_pcm)
    te = envelope(te_pcm)
    dur_me, dur_te = len(me_pcm) / SR, len(te_pcm) / SR
    max_shift = int(a.max_lag * 100)
    w_len = int(a.window * 100)

    # usable span where both envelopes overlap for any shift within range
    lo = max_shift
    hi = min(len(me), len(te) - max_shift)
    if hi - lo < w_len:
        w_len = max(200, (hi - lo) // 2)
        if w_len < 200:
            raise SystemExit("audio too short for the requested search radius")

    results = []
    if a.windows == 1:
        starts = [(lo + hi - w_len) // 2]
    else:
        last = hi - w_len
        starts = [lo + int((last - lo) * k / (a.windows - 1)) for k in range(a.windows)]

    for st in starts:
        r = best_lag_window(me, te, st, w_len, max_shift)
        if r:
            r["window_start"] = round(st / 100.0, 2)
            results.append(r)

    if not results:
        raise SystemExit("no overlapping window found")

    shifts = sorted(r["shift_s"] for r in results)
    mid = shifts[len(shifts) // 2]
    spread = max(abs(s - mid) for s in shifts)
    # shift s means me[t] == teacher[t + s]:
    #   s < 0 -> Me content occurs later -> trim Me by -s  (lag = s)
    #   s > 0 -> Teacher content occurs later -> trim Teacher by s
    coarse_lag = mid
    fine_lag, wave_corr = refine_waveform(me_pcm, te_pcm, coarse_lag)
    if wave_corr < 0.15:  # waveform refinement unreliable -> keep coarse value
        fine_lag = round(coarse_lag, 2)

    best_corr = max(r["corr"] for r in results)
    worst_margin = min(r["margin"] for r in results)

    if spread <= 0.05 and best_corr >= 0.45 and worst_margin >= 0.03:
        verdict, confidence = "ok", "high"
    elif spread <= 0.12 and best_corr >= 0.30:
        verdict, confidence = "check", "medium"
    else:
        verdict, confidence = "unsafe", "low"

    out = {
        "lag": fine_lag if verdict != "unsafe" else None,
        "coarse_lag": coarse_lag,
        "offset_note": ("negative: trim Me by -lag; positive: trim Teacher by lag"
                        if fine_lag < 0 else
                        "positive: trim Teacher by lag"),
        "confidence": confidence,
        "verdict": verdict,
        "spread_s": round(spread, 3),
        "best_corr": best_corr,
        "min_margin": worst_margin,
        "wave_corr": wave_corr,
        "duration": {"me": round(dur_me, 3), "teacher": round(dur_te, 3)},
        "windows": results,
    }
    if a.json:
        print(json.dumps(out, ensure_ascii=False))
        return
    print(json.dumps(out, ensure_ascii=False))
    print("\n--- summary ---", file=sys.stderr)
    print("lag: %s s  (confidence=%s, verdict=%s)" % (out["lag"], confidence, verdict),
          file=sys.stderr)
    for r in results:
        print("  window %5.1fs  shift=%+.2fs  corr=%.3f  margin=%.3f"
              % (r["window_start"], r["shift_s"], r["corr"], r["margin"]), file=sys.stderr)
    if verdict == "unsafe":
        print("WARNING: windows disagree or correlation is weak — do not trust this number; "
              "ask the user for a manual anchor beat.", file=sys.stderr)


if __name__ == "__main__":
    main()
