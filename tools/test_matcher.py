"""H2 testi: elle seçilen bir kırıntının kayıtlı karelerde bulunması (matcher.py).

Bölüm A - ardışık kareler (data/frames, 30 m, 1 m adım):
  Kırıntı kare 0'da elle seçilen bir noktadan kesilir ve sonraki 74 karede aranır.
  Beklenen konum, YALNIZCA bu testte doğruluğu ölçmek için gerçek konumdan (poses_EVAL_ONLY.csv) hesaplanır.
  Kırıntı görüntüdeyken doğru yerde "bulundu", görüntüden çıktıktan sonra "güvenilmez" demesi beklenir
  (yanlış kilitlenme olmamalı).
Bölüm B - burun yönü ve irtifa değişimi (data/variations, tools/capture_variations.py):
  Aynı kırıntı burnu -15..+15 derece dönmüş ve 25..37,5 m irtifadaki karelerde aranır; bulunan açı ve ölçek
  beklenenle karşılaştırılır.

Çıktılar: docs/evidence/h2_matcher.txt, docs/evidence/h2_matcher.png
"""
import csv
import glob
import math
import os
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import matcher as mt  # noqa: E402
import preprocess as pp  # noqa: E402
from make_evidence import setup_fonts  # noqa: E402

EVID = os.path.join(ROOT, "docs", "evidence")
CX, CY = 135, 100          # elle seçilen kırıntı merkezi (kare 0, 320x240): ortadaki evin çatı mahyası
SIZE, SOURCE = 48, 96      # kırıntı 48x48, döndürme için 96x96 kaynak parça
M_PER_PX = 50.24 / 320     # 30 m'de 320 genişlikte piksel boyu (Şekil 2 ölçümü)
W, H = 320, 240


def crop(img, cx, cy, n):
    return img[cy - n // 2:cy + n // 2, cx - n // 2:cx + n // 2]


def part_a(bank, lines):
    files = sorted(glob.glob(os.path.join(ROOT, "data", "frames", "frame_*.png")))
    poses = list(csv.DictReader(open(os.path.join(ROOT, "data", "frames", "poses_EVAL_ONLY.csv"))))
    e0, n0 = float(poses[0]["true_x"]), float(poses[0]["true_y"])
    rows = []
    for f, p in zip(files, poses):
        r = mt.match(pp.preprocess(cv2.imread(f)).image, bank)
        ex = CX - (float(p["true_x"]) - e0) / M_PER_PX      # doğu -> görüntüde sola
        ey = CY + (float(p["true_y"]) - n0) / M_PER_PX      # kuzey -> görüntüde aşağı
        inside = SIZE / 2 <= ex <= W - SIZE / 2 and SIZE / 2 <= ey <= H - SIZE / 2
        err = math.hypot(r.x - ex, r.y - ey)
        rows.append((int(p["frame"]), r, ex, ey, inside, err))
    ins = [x for x in rows if x[4]]
    outs = [x for x in rows if not x[4]]
    ok = [x for x in ins if x[1].reliable and x[5] <= 3]
    near = [x for x in rows if x[1].reliable and 3 < x[5] <= SIZE / 4]
    wrong = [x for x in rows if x[1].reliable and x[5] > SIZE / 4]
    lines += ["[Bölüm A - ardışık kareler, 30 m, 1 m adım]",
              f"kırıntı: kare 0, merkez ({CX},{CY}), {SIZE}x{SIZE} piksel (320x240'ta) = "
              f"{SIZE * M_PER_PX:.1f} m x {SIZE * M_PER_PX:.1f} m zemin",
              f"kırıntı görüntüdeyken: {len(ins)} kare -> doğru yerde 'bulundu': {len(ok)}/{len(ins)}",
              f"  konum hatası: ortalama {np.mean([x[5] for x in ins]):.2f} piksel, en çok "
              f"{max(x[5] for x in ins):.2f} piksel (= {max(x[5] for x in ins) * M_PER_PX * 100:.0f} cm)",
              f"  puan: en düşük {min(x[1].score for x in ins):.3f}, fark (1.-2. tepe) en düşük "
              f"{min(x[1].margin for x in ins):.3f}",
              f"kırıntı görüntüden çıktıktan sonra: {len(outs)} kare -> 'güvenilmez': "
              f"{sum(not x[1].reliable for x in outs)}/{len(outs)}",
              f"kenarda kısmen görünürken 3-{SIZE // 4} piksel hatayla 'bulundu': "
              + (", ".join(f"kare {x[0]} ({x[5]:.1f} px = {x[5] * M_PER_PX * 100:.0f} cm)" for x in near) or "yok"),
              f"yanlış kilitlenme (güvenilir dendi ama {SIZE // 4} pikselden, yani "
              f"{SIZE / 4 * M_PER_PX:.1f} m'den uzak): {len(wrong)}",
              f"süre: kare başına ortalama {np.mean([x[1].elapsed_ms for x in rows]):.1f} ms, en çok "
              f"{max(x[1].elapsed_ms for x in rows):.1f} ms (35 şablon)", ""]
    return rows


def part_b(bank, lines):
    idx = os.path.join(ROOT, "data", "variations", "index.csv")
    if not os.path.exists(idx):
        lines.append("[Bölüm B] data/variations yok; önce tools/capture_variations.py çalıştırılmalı\n")
        return []
    rows = []
    for row in csv.DictReader(open(idx)):
        im = cv2.imread(os.path.join(ROOT, "data", "variations", row["file"]))
        r = mt.match(pp.preprocess(im).image, bank)
        d = math.radians(float(row["yaw_offset_deg"]))
        s = float(row["expected_scale"])
        u, v = CX - W / 2, CY - H / 2
        # burun +d (yukarıdan bakınca saat yönünün tersi) dönünce zemin görüntüde saat yönünde d kadar döner
        ex = W / 2 + s * (u * math.cos(d) - v * math.sin(d))
        ey = H / 2 + s * (u * math.sin(d) + v * math.cos(d))
        rows.append((row["file"], float(row["yaw_offset_deg"]), s, r, math.hypot(r.x - ex, r.y - ey)))
    good = [x for x in rows if x[3].reliable and x[4] <= 4]
    lines += ["[Bölüm B - burun dönmesi -15..+15 derece, irtifa 25..37,5 m (ölçek 1,2..0,8)]",
              f"doğru yerde 'bulundu': {len(good)}/{len(rows)}",
              f"  açı hatası (bulunan açı = -burun dönmesi): en çok "
              f"{max(abs(x[3].angle + x[1]) for x in rows):.0f} derece",
              f"  ölçek hatası: en çok {max(abs(x[3].scale - x[2]) for x in rows):.2f}",
              f"  konum hatası: ortalama {np.mean([x[4] for x in rows]):.2f}, en çok {max(x[4] for x in rows):.2f} piksel",
              f"  puan: en düşük {min(x[3].score for x in rows):.3f}", ""]
    for f, d, s, r, e in rows:
        lines.append(f"  {f}: beklenen açı {-d:+.0f}, ölçek {s:.2f} -> bulunan {r.angle:+.0f}, {r.scale:.1f}; "
                     f"puan {r.score:.3f}, fark {r.margin:.3f}, hata {e:.1f} px, {r.status}")
    lines.append("")
    return rows


def draw(ax, img, r, title, color="#e6194b"):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if r is not None:
        c = np.vstack([mt.box_corners(r), mt.box_corners(r)[:1]])
        ax.plot(c[:, 0], c[:, 1], color=color if r.reliable else "#999999", lw=1.6)
        ax.plot(r.x, r.y, "+", color=color, ms=8)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    lines = ["H2 - matcher.py testi", ""]
    f0 = pp.preprocess(cv2.imread(os.path.join(ROOT, "data", "frames", "frame_0000.png"))).image
    source = crop(f0, CX, CY, SOURCE)
    bank = mt.build_bank(source, SIZE)
    lines.append(f"şablon bankası: {len(bank)} şablon (7 açı x 5 ölçek), eşikler: puan >= {mt.MIN_SCORE}, "
                 f"fark >= {mt.MIN_MARGIN}")
    lines.append("")
    a = part_a(bank, lines)
    b = part_b(bank, lines)
    txt = "\n".join(lines)
    open(os.path.join(EVID, "h2_matcher.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)

    setup_fonts()
    fig = plt.figure(figsize=(11, 6.4), dpi=170)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.85])
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(crop(f0, CX, CY, SIZE), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"elle seçilen kırıntı ({SIZE}×{SIZE} px,\n≈{SIZE * M_PER_PX:.1f} m × {SIZE * M_PER_PX:.1f} m)", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    for k, col in zip((0, 12), (1, 2)):
        fr = pp.preprocess(cv2.imread(os.path.join(ROOT, "data", "frames", f"frame_{k:04d}.png"))).image
        r = a[k][1]
        draw(fig.add_subplot(gs[0, col]), fr, r, f"kare {k}: {r.status}, puan {r.score:.2f}")
    if b:
        f, d, s, r, e = max(b, key=lambda x: abs(x[1]) + abs(x[2] - 1) * 50)
        im = pp.preprocess(cv2.imread(os.path.join(ROOT, "data", "variations", f))).image
        draw(fig.add_subplot(gs[0, 3]), im, r,
             f"burun {d:+.0f}°, ölçek {s:.1f}: bulunan açı {r.angle:+.0f}°,\nölçek {r.scale:.1f}, puan {r.score:.2f}")
    ax = fig.add_subplot(gs[1, :])
    ks = [x[0] for x in a]
    inside = np.array([x[4] for x in a])
    ax.fill_between(ks, 0, 1, where=inside, color="#e8e8e8", step="mid", label="kırıntı görüntüde")
    ax.plot(ks, [x[1].score for x in a], color="black", lw=1.4, label="en iyi tepe")
    ax.plot(ks, [x[1].second for x in a], color="#888888", lw=1.2, ls="--", label="ikinci tepe")
    ax.axhline(mt.MIN_SCORE, color="#e6194b", lw=0.9, ls=":", label=f"puan eşiği {mt.MIN_SCORE}")
    ax.set_xlim(0, ks[-1]); ax.set_ylim(0, 1.02)
    ax.set_xlabel("kare numarası (1 m adım)"); ax.set_ylabel("TM_CCOEFF_NORMED puanı")
    ax.legend(fontsize=7.5, ncol=4, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(EVID, "h2_matcher.png"), dpi=170, facecolor="white")
    print("Yazıldı: docs/evidence/h2_matcher.txt, docs/evidence/h2_matcher.png")


if __name__ == "__main__":
    main()
