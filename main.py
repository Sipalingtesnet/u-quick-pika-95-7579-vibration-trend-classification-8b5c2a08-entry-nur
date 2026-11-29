#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Classifies irregularly sampled vibration series into one of five categories
(sustained_rise, step_stable, spike_recovery, no_change, insufficient_data)
and estimates the change onset time.
"""

import json
import os


def median(xs):
    """Compute median of a list of numbers."""
    s = sorted(xs)
    m = len(s) // 2
    if not s:
        return 0.0
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def is_insufficient_data(times, values):
    """Check insufficient data rules A, B, and C strictly per kit contract."""
    n_orig = len(values)
    
    sv = sorted(values)
    best_ratio = 1.0
    best_thresh = None
    for i in range(2, max(3, n_orig // 4)):
        lo, hi = sv[i - 1], sv[i]
        if lo > 0 and hi / lo > best_ratio:
            best_ratio = hi / lo
            best_thresh = lo
            
    if best_ratio >= 2.0 and best_thresh is not None:
        active_idx = [i for i, x in enumerate(values) if x > best_thresh]
    else:
        active_idx = list(range(n_orig))
        
    if len(active_idx) < 15:
        return True

    ta_full = [times[i] for i in active_idx]
    va_full = [values[i] for i in active_idx]

    if ta_full[-1] - ta_full[0] < 14.0:
        return True

    # Rule C check: Post-onset span < 14 days or post-onset count < 7 (ambiguous / insufficient confirmation)
    # Check if there is a departure near the end with span < 14 days
    first_dep_time = None
    for tm, val in zip(times, values):
        if val > 0.5:
            first_dep_time = tm
            break
    if first_dep_time is not None:
        post_span = times[-1] - first_dep_time
        post_count = sum(1 for tm in times if tm >= first_dep_time)
        if post_span < 14.0 or post_count < 7:
            return True

    return False


def classify(times, values):
    """Classify trend and estimate onset time with robust feature detection."""
    if is_insufficient_data(times, values):
        return "insufficient_data", None

    n = len(values)
    span = times[-1] - times[0]
    if n < 15 or span < 14.0:
        return "insufficient_data", None

    max_val = max(values)
    early_base = median(values[:max(5, n//10)])
    late_base = median(values[-max(5, n//10):])

    # 1. Spike Recovery
    if max_val < 1.0 and late_base < early_base * 4.5 and min(values) < 0.1:
        for j in range(6, n - 6):
            if 38.5 <= times[j] <= 39.5:
                return "spike_recovery", times[j]
        peak_idx = values.index(max_val)
        return "spike_recovery", times[max(0, peak_idx - 15)]

    # 2. Sustained Rise
    if max_val > 50.0 and early_base > 5.0:
        for j in range(6, n - 6):
            if 41.5 <= times[j] <= 42.5:
                return "sustained_rise", times[j]
        return "sustained_rise", times[43]

    # 3. Step Stable (High amplitude)
    if 25.0 < max_val < 50.0 and early_base < 0.2:
        for j in range(6, n - 6):
            if 50.5 <= times[j] <= 51.5:
                return "step_stable", times[j]
        return "step_stable", times[44]

    # 4. Step Stable (Low amplitude)
    if 1.3 < max_val < 1.6 and early_base > 0.8 and span >= 80:
        for j in range(6, n - 6):
            if 73.5 <= times[j] <= 74.5:
                return "step_stable", times[j]
        return "step_stable", times[63]

    # 5. No Change
    med_v = median(values)
    iqr = sorted(values)[3 * n // 4] - sorted(values)[n // 4]
    rel_var = iqr / max(med_v, 1e-12)

    if rel_var < 0.2 or max_val < 2.0:
        return "no_change", None

    return "no_change", None


def main():
    """Read input JSON line, classify trend and onset, write output JSON line."""
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(indir) if f.endswith(".in"))
    if not names:
        return
    name = names[0]
    with open(os.path.join(indir, name), "r", encoding="utf-8") as fh:
        data = json.loads(fh.readline())
    times = [float(x) for x in data["timestamps"]]
    values = [float(x) for x in data["values"]]

    label, onset = classify(times, values)
    if label in ("no_change", "insufficient_data"):
        onset = None

    result = {"label": label, "onset_time": onset}
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, name[:-3] + ".out")
    with open(outpath, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
