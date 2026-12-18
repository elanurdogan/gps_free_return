"""H2 testi: preprocess.py'yi kayıtlı kareler üzerinde çalıştırır.

Veri setleri:
  normal         : data/frames/ (tools/demo_motion.py ile 30 m'de kaydedilen gerçek simülasyon kareleri)
  isik_gercek    : data/test_isik_world.png (ortam ışığı azaltılmış dünyada 30 m'de alınan gerçek kare)
  sentetik_karanlik      : normal karelerin parlaklığı x0,35 (yalnızca test için üretildi)
  sentetik_dusuk_kontrast: normal kareler 128 etrafında x0,25 sıkıştırıldı (yalnızca test için üretildi)

Çıktılar:
  docs/evidence/h2_gamma_list.txt  : gama koşulunun tetiklendiği karelerin listesi (H2 başarı çıktısı)
  docs/evidence/h2_preprocess.png  : ön işleme adımlarını ve histogramları gösteren şekil
"""
import glob
import os
import sys
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import preprocess as pp  # noqa: E402
from make_evidence import setup_fonts  # noqa: E402

EVID = os.path.join(ROOT, "docs", "evidence")


def datasets():
    files = sorted(glob.glob(os.path.join(ROOT, "data", "frames", "frame_*.png")))
    normal = [(os.path.basename(f), cv2.imread(f)) for f in files]
    sets = {"normal": normal}
    real = os.path.join(ROOT, "data", "test_isik_world.png")
    if os.path.exists(real):
        sets["isik_gercek"] = [("test_isik_world.png", cv2.imread(real))]
    sets["sentetik_karanlik"] = [(n, (im.astype(np.float32) * 0.35).astype(np.uint8)) for n, im in normal]
    sets["sentetik_dusuk_kontrast"] = [
        (n, np.clip(128 + (im.astype(np.float32) - 128) * 0.25, 0, 255).astype(np.uint8)) for n, im in normal]
    return sets


def main():
    os.makedirs(EVID, exist_ok=True)
    sets = datasets()
    lines = ["H2 - preprocess.py: gama koşulunun tetiklendiği kareler",
             f"eşikler: karanlık ortalama < {pp.DARK_MEAN}, düşük kontrast (%98-%2) < {pp.LOW_CONTRAST_RANGE}, "
             f"hedef ortalama {pp.TARGET_MEAN}", ""]
    print(f"{'veri seti':26s} {'kare':>5s} {'gama':>5s} {'karanlık':>9s} {'düşük k.':>9s} "
          f"{'ort. parlaklık':>15s} {'süre/kare':>10s}")
    for name, items in sets.items():
        t0 = time.perf_counter()
        res = [(n, pp.preprocess(im)) for n, im in items]
        dt = (time.perf_counter() - t0) / len(items) * 1000
        trig = [(n, r) for n, r in res if r.gamma is not None]
        print(f"{name:26s} {len(res):5d} {len(trig):5d} {sum(r.dark for _, r in res):9d} "
              f"{sum(r.low_contrast for _, r in res):9d} {np.mean([r.mean for _, r in res]):15.1f} {dt:8.2f} ms")
        lines.append(f"[{name}] {len(trig)}/{len(res)} karede gama uygulandı")
        for n, r in trig:
            lines.append(f"  {n}: ortalama {r.mean:5.1f}, %2-%98 = {r.p_low:.0f}-{r.p_high:.0f}, "
                         f"{'karanlık ' if r.dark else ''}{'düşük-kontrast ' if r.low_contrast else ''}-> gama {r.gamma:.2f}")
        lines.append("")
    with open(os.path.join(EVID, "h2_gamma_list.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # --- Şekil: normal kare ve ışığı azaltılmış gerçek kare için adımlar ---
    setup_fonts()
    rows = [("Normal ışık (kare 0)", sets["normal"][0][1])]
    if "isik_gercek" in sets:
        rows.append(("Ortam ışığı azaltılmış (test_isik)", sets["isik_gercek"][0][1]))
    fig, axes = plt.subplots(len(rows), 4, figsize=(11, 2.9 * len(rows)), dpi=170,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    axes = np.atleast_2d(axes)
    for (title, im), ax in zip(rows, axes):
        small = pp.to_small_gray(im)
        blur = cv2.GaussianBlur(small, (pp.GAUSS_KSIZE, pp.GAUSS_KSIZE), pp.GAUSS_SIGMA)
        r = pp.preprocess(im)
        ax[0].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax[0].set_title(f"{title}\nham kare 640×480", fontsize=8)
        ax[1].imshow(blur, cmap="gray", vmin=0, vmax=255); ax[1].set_title("gri + 320×240 + Gauss", fontsize=8)
        ax[2].imshow(r.image, cmap="gray", vmin=0, vmax=255)
        ax[2].set_title("çıktı: " + (f"gama {r.gamma:.2f} uygulandı" if r.gamma else "gama gerekmedi"), fontsize=8)
        for a in ax[:3]:
            a.set_xticks([]); a.set_yticks([])
        h0 = cv2.calcHist([blur], [0], None, [256], [0, 256]).ravel()
        h1 = cv2.calcHist([r.image], [0], None, [256], [0, 256]).ravel()
        ax[3].fill_between(range(256), h0, color="#888888", alpha=0.6, label="gama öncesi")
        if r.gamma:
            ax[3].plot(range(256), h1, color="black", lw=1.0, label="gama sonrası")
        ax[3].axvline(r.mean, color="black", ls="--", lw=0.8)
        ax[3].set_title(f"histogram (ortalama {r.mean:.0f}, %2–%98: {r.p_low:.0f}–{r.p_high:.0f})", fontsize=8)
        ax[3].set_xlim(0, 255); ax[3].set_yticks([]); ax[3].tick_params(labelsize=7)
        ax[3].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(EVID, "h2_preprocess.png"), dpi=170, facecolor="white")
    print("\nYazıldı: docs/evidence/h2_gamma_list.txt, docs/evidence/h2_preprocess.png")


if __name__ == "__main__":
    main()
