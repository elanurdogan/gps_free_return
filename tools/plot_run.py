"""Bir koşunun şeklini çizer (yalnızca rapor için; gerçek konum *_EVAL_ONLY dosyalarından okunur).

Kullanım: python3 tools/plot_run.py data/runs/ayar [çıktı.png] [tohum]
Gidiş: rota, gidiş yolu ve kırıntıların zemindeki yerleri. Dönüş yapıldıysa (return_EVAL_ONLY.csv) dönüş yolu da çizilir.
"""
import csv
import json
import os
import sys

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_evidence import setup_fonts  # noqa: E402

PX_PER_M = 10.0       # ortofoto: 4000 px = 400 m
HALF = 200.0


def ortho_crop(xmin, xmax, ymin, ymax):
    img = cv2.imread(os.path.join(ROOT, "media", "orthophoto.jpg"))
    c0, c1 = int((xmin + HALF) * PX_PER_M), int((xmax + HALF) * PX_PER_M)
    r0, r1 = int((HALF - ymax) * PX_PER_M), int((HALF - ymin) * PX_PER_M)
    return cv2.cvtColor(img[max(r0, 0):r1, max(c0, 0):c1], cv2.COLOR_BGR2RGB)


def main():
    run = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(run, "harita.png")
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))
    st = json.load(open(os.path.join(run, "start_EVAL_ONLY.json")))
    rows = list(csv.DictReader(open(os.path.join(run, "outbound_EVAL_ONLY.csv"), encoding="utf-8")))
    path = np.array([[float(r["true_x"]), float(r["true_y"])] for r in rows if r["phase"] == "rota"])
    cr = [(int(r["crumb"]), float(r["crumb_ground_x"]), float(r["crumb_ground_y"]), r["phase"],
           r["broken_before"] == "1") for r in rows if r["crumb"] != ""]
    dp = os.path.join(run, "dropped.json")
    dropped = set(json.load(open(dp))) if os.path.exists(dp) else set()
    gone = [c for c in cr if c[0] in dropped]
    cr = [c for c in cr if c[0] not in dropped]
    ret = None
    seed = sys.argv[3] if len(sys.argv) > 3 else None
    rp = os.path.join(run, f"return_EVAL_ONLY_s{seed}.csv")
    lost_pt = None
    if seed and os.path.exists(rp):
        rr = list(csv.DictReader(open(rp, encoding="utf-8")))
        ret = np.array([[float(r["true_x"]), float(r["true_y"])] for r in rr])
        if rr[-1]["status"] == "kayıp":
            lost_pt = ret[-1]
    wps = np.asarray(cfg["routes"][st["route"]]["waypoints"], float)
    allp = np.vstack([wps, path] + ([ret] if ret is not None else []))
    pad = 35
    xmin, ymin = allp.min(0) - pad
    xmax, ymax = allp.max(0) + pad
    xmin, ymin = max(xmin, -HALF), max(ymin, -HALF)
    xmax, ymax = min(xmax, HALF), min(ymax, HALF)

    setup_fonts()
    fig, ax = plt.subplots(figsize=(7.5, 7.5 * (ymax - ymin) / (xmax - xmin) + 0.8), dpi=180)
    ax.imshow(ortho_crop(xmin, xmax, ymin, ymax), extent=[xmin, xmax, ymin, ymax])
    st_ = [pe.Stroke(linewidth=3.4, foreground="black"), pe.Normal()]
    ax.plot(wps[:, 0], wps[:, 1], color="white", lw=1.0, ls="--", label="planlanan rota")
    ax.plot(path[:, 0], path[:, 1], color="#ffd23f", lw=1.8, path_effects=st_, label="gidiş (30 m)")
    hx = [c for c in cr if c[3] == "rota"]
    vx = [c for c in cr if c[3] != "rota"]
    ax.plot([c[1] for c in hx], [c[2] for c in hx], "s", ms=4.5, mfc="#e6194b", mec="white", mew=0.7,
            ls="none", label=f"yatay kırıntılar ({len(hx)})")
    ax.plot([c[1] for c in vx], [c[2] for c in vx], "o", ms=4, mfc="#1f5fbf", mec="white", mew=0.7,
            ls="none", label=f"dikey kırıntılar ({len(vx)}, 5→30 m)")
    if gone:
        ax.plot([c[1] for c in gone], [c[2] for c in gone], "s", ms=6, mfc="#888888", mec="white", mew=0.9,
                ls="none", label=f"test için silinen kırıntılar ({len(gone)})")
    for c in cr:
        if c[4]:
            ax.plot(c[1], c[2], "x", ms=9, color="yellow", mew=2)
    if ret is not None:
        ax.plot(ret[:, 0], ret[:, 1], color="#3cf0ff", lw=1.6, path_effects=st_,
                label=f"dönüş (yalnızca yön okuyla, tohum {seed})")
    if lost_pt is not None:
        ax.plot(*lost_pt, "o", ms=11, mfc="none", mec="#ff3030", mew=2.2, label="\"kayıp\" kesinleşti")
    ax.plot(cfg["home"]["x"], cfg["home"]["y"], "*", ms=15, mfc="white", mec="black", label="ev (K0)")
    ax.plot(st["x"], st["y"], "X", ms=10, mfc="#ff8c00", mec="black", label="GPS kaybı noktası")
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel("x (m, doğu)"); ax.set_ylabel("y (m, kuzey)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=7.5, frameon=False)
    ax.set_title(f"rota: {st['route']}, uçulan {st['flown_m']} m (gerçek konumlar yalnızca şekil için)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=180, facecolor="white")
    print("Yazıldı:", out)


if __name__ == "__main__":
    main()
