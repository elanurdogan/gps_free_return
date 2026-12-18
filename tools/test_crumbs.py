"""H2 testi: crumbs.py - kırıntı seçimi, düz bölge reddi, yatay ve dikey zincir.

Bölüm A (çevrimdışı): data/frames (ayar rotası 1. bacağı, 30 m, 1 m adım) üzerinde HorizontalRecorder.
         Kare 0'daki kırıntı K0 sayılır; tetik kuralıyla alınan kırıntılar işaretli karelerde gösterilir.
Bölüm B (Gazebo): düz çim alanının ortasında (-40, 100) 30 m'den alınan kare -> kırıntı reddedilmeli.
Bölüm C (Gazebo): ev noktasında 5 m'den 30 m'ye %2'lik adımlarla tırmanış -> VerticalRecorder.

Kullanım: python3 tools/test_crumbs.py            (Gazebo açıksa A+B+C)
          python3 tools/test_crumbs.py --offline  (yalnızca A)
Çıktılar: docs/evidence/h2_crumbs.txt, h2_crumbs_horizontal.png, h2_crumbs_vertical.png, h2_crumbs_flat.png
"""
import glob
import math
import os
import sys

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import crumbs as cr  # noqa: E402
import preprocess as pp  # noqa: E402
from make_evidence import setup_fonts  # noqa: E402

EVID = os.path.join(ROOT, "docs", "evidence")
RED, BLUE, GRAY = "#e6194b", "#1f5fbf", "#999999"


def box(ax, cx, cy, n, color, lw=1.5, ls="-"):
    h = n / 2
    ax.plot([cx - h, cx + h, cx + h, cx - h, cx - h], [cy - h, cy - h, cy + h, cy + h, cy - h], color=color, lw=lw, ls=ls)


def show(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.add_patch(plt.Circle((cr.W / 2, cr.H / 2), cr.R, fill=False, color="white", lw=0.8, ls="--"))
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def part_a(lines):
    files = sorted(glob.glob(os.path.join(ROOT, "data", "frames", "frame_*.png")))
    imgs = [pp.preprocess(cv2.imread(f)).image for f in files]
    chain = cr.CrumbChain()
    cand = cr.select_crumb(imgs[0])
    chain.add(imgs[0], cand, "dikey", 0)          # K0: dikey zincirin tepesi = yatay zincirin başı
    rec = cr.HorizontalRecorder(chain)
    events = [None]
    for k in range(1, len(imgs)):
        events.append(rec.update(imgs[k], k))
    def best_d(img):
        e = (cr.edge_map(img) > 0).astype(np.float32)
        d = cv2.boxFilter(e, -1, (cr.SIZE, cr.SIZE), borderType=cv2.BORDER_CONSTANT)
        yy, xx = np.mgrid[0:cr.H, 0:cr.W]
        return float(d[(xx - cr.W // 2) ** 2 + (yy - cr.H // 2) ** 2 <= cr.R ** 2].max())
    dens = [best_d(im) for im in imgs]
    lines += ["[Bölüm A - yatay zincir, ayar rotası 1. bacak, 30 m, 1 m adım, 75 kare]",
              f"parametreler: kırıntı {cr.SIZE} px, merkezi pencere yarıçapı R={cr.R} px, tetik {cr.TRIGGER_PX} px, "
              f"Canny {cr.CANNY_LOW}/{cr.CANNY_HIGH}, en düşük kenar yoğunluğu {cr.MIN_EDGE_DENSITY}",
              f"zincir kuralı: {cr.TRIGGER_PX} + {cr.R} + {cr.SIZE // 2} = {cr.TRIGGER_PX + cr.R + cr.SIZE // 2} "
              f"< {min(cr.W, cr.H) // 2} (kısa kenarın yarısı)",
              f"kaydedilen kırıntı: {len(chain)} (K0 + {len(chain) - 1} yatay), kopma: "
              f"{sum(c.broken_before for c in chain.crumbs)}",
              f"seçilen kırıntıların kenar yoğunluğu: {min(c.density for c in chain.crumbs):.3f} - "
              f"{max(c.density for c in chain.crumbs):.3f}; 75 karede merkezi penceredeki en iyi yoğunluk en düşük "
              f"{min(dens):.3f} (düz sayılan kare: {sum(d < cr.MIN_EDGE_DENSITY for d in dens)})"]
    for c in chain.crumbs:
        ev = events[c.frame_no]
        lines.append(f"  K{c.idx}: kare {c.frame_no}, merkez ({c.cx},{c.cy}), yoğunluk {c.density:.3f}"
                     + (f" - {ev.note}, puan {ev.last_match.score:.3f}" if ev else " - zincirin başı (K0)"))
    # dönüşte zincirin kullanılabilirliği: her kırıntının kaydedildiği karede bir önceki kırıntı bulunuyor mu?
    import matcher as mt
    ok = 0
    for c in chain.crumbs[1:]:
        r = mt.match(imgs[c.frame_no], chain[c.idx - 1].bank())
        ok += r.reliable
    lines += [f"kontrol: her kırıntının kaydedildiği karede bir önceki kırıntı 'bulundu': {ok}/{len(chain) - 1}", ""]

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4), dpi=170)
    shown = chain.crumbs[:4]
    for ax, c in zip(axes[0], shown):
        im = imgs[c.frame_no]
        show(ax, im, f"kare {c.frame_no}: K{c.idx} kaydedildi\n(kenar yoğunluğu {c.density:.2f})")
        box(ax, c.cx, c.cy, cr.SIZE, RED)
        ev = events[c.frame_no]
        if ev and ev.last_match:
            m = ev.last_match
            box(ax, m.x, m.y, m.size, BLUE, lw=1.2, ls="--")
            ax.annotate("", xy=(c.cx, c.cy), xytext=(m.x, m.y),
                        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    for ax, c in zip(axes[1], shown):
        e = cv2.Canny(imgs[c.frame_no], cr.CANNY_LOW, cr.CANNY_HIGH)
        ax.imshow(e, cmap="gray"); box(ax, c.cx, c.cy, cr.SIZE, RED)
        ax.add_patch(plt.Circle((cr.W / 2, cr.H / 2), cr.R, fill=False, color="yellow", lw=0.8, ls="--"))
        ax.set_title("Canny kenar haritası", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.5, 0.005, "kırmızı: yeni kırıntı · mavi kesikli: önceki kırıntının bu karedeki yeri · "
             "kesikli daire: merkezi pencere", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.5)
    fig.savefig(os.path.join(EVID, "h2_crumbs_horizontal.png"), dpi=170, facecolor="white")
    plt.close(fig)


def gazebo_parts(lines):
    from sim_bridge import SimBridge
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))
    h, fg = cfg["home"], cfg["world"]["flat_grass"]
    yaw = math.radians(h["yaw_deg"])
    b = SimBridge(world=cfg["world"]["name"])
    b.wait_first_frame()

    # --- B: düz çim ---
    gx, gy = fg["center"]
    flat = pp.preprocess(b.set_pose(gx, gy, 30.0, yaw).image).image
    normal = pp.preprocess(b.set_pose(h["x"], h["y"], 30.0, yaw).image).image
    cf, cn = cr.select_crumb(flat), cr.select_crumb(normal)

    def best_density(img):
        e = (cr.edge_map(img) > 0).astype(np.float32)
        d = cv2.boxFilter(e, -1, (cr.SIZE, cr.SIZE), borderType=cv2.BORDER_CONSTANT)
        return float(d[cr.H // 2 - cr.R:cr.H // 2 + cr.R, cr.W // 2 - cr.R:cr.W // 2 + cr.R].max())
    lines += ["[Bölüm B - düz bölge reddi, 30 m]",
              f"düz çim alanı ({gx}, {gy}): merkezi penceredeki en yüksek kenar yoğunluğu {best_density(flat):.3f} -> "
              + ("REDDEDİLDİ (kırıntı alınmadı)" if cf is None else f"kırıntı alındı ({cf.density:.3f})  << BEKLENMİYOR"),
              f"ev noktası: {best_density(normal):.3f} -> " + ("reddedildi" if cn is None else "kırıntı alındı"), ""]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.5), dpi=170)
    for (im, c, t), axp in zip(((normal, cn, "ev noktası"), (flat, cf, "düz çim alanı")), (axes[:2], axes[2:])):
        show(axp[0], im, f"{t}, 30 m: " + ("kırıntı alındı" if c else "düz bölge, kırıntı yok"))
        if c:
            box(axp[0], c.cx, c.cy, cr.SIZE, RED)
        axp[1].imshow(cr.edge_map(im), cmap="gray"); axp[1].set_xticks([]); axp[1].set_yticks([])
        axp[1].set_title(f"Canny: en yüksek yoğunluk {best_density(im):.3f} (eşik {cr.MIN_EDGE_DENSITY})", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(EVID, "h2_crumbs_flat.png"), dpi=170, facecolor="white")
    plt.close(fig)

    # --- C: dikey zincir ---
    chain = cr.CrumbChain()
    vr = cr.VerticalRecorder(chain)
    z, k, alts, frames = h["takeoff_alt_m"], 0, [], []
    while True:
        img = pp.preprocess(b.set_pose(h["x"], h["y"], z, yaw).image).image
        top = z >= h["cruise_alt_m"] - 1e-6
        ev = vr.update(img, k, force=top)
        alts.append(z); frames.append(img)
        if ev.recorded:
            lines.append(f"  V{ev.recorded.idx}: {z:5.2f} m (kare {k}) - {ev.note}")
        if top:
            break
        z = min(z * 1.02, h["cruise_alt_m"]); k += 1
    b.set_pose(h["x"], h["y"], h["cruise_alt_m"], yaw)
    rec_alts = [alts[c.frame_no] for c in chain.crumbs]
    ratios = [rec_alts[i] / rec_alts[i + 1] for i in range(len(rec_alts) - 2)]
    lines[len(lines) - len(chain):len(lines) - len(chain)] = [
        "[Bölüm C - dikey zincir, ev noktası, 5 m -> 30 m, her adımda irtifa x1,02]",
        f"{k + 1} kare, {len(chain)} dikey kırıntı (sonuncusu 30 m'deki K0), kopma: "
        f"{sum(c.broken_before for c in chain.crumbs)}",
        f"ardışık kırıntı irtifa oranı (alt/üst): {min(ratios):.3f} - {max(ratios):.3f} (hedef ~{cr.VERT_SCALE_TRIGGER})"]
    lines.append("")

    n = len(chain)
    cols = min(n, 6)
    pick = sorted(set(np.linspace(0, n - 1, cols).round().astype(int)))
    fig, axes = plt.subplots(2, len(pick), figsize=(11, 4.4), dpi=170)
    for j, i in enumerate(pick):
        c = chain[i]
        show(axes[0, j], frames[c.frame_no], f"V{i}: {alts[c.frame_no]:.1f} m")
        box(axes[0, j], c.cx, c.cy, cr.SIZE, RED)
        axes[1, j].imshow(c.patch, cmap="gray", vmin=0, vmax=255)
        axes[1, j].set_title(f"kırıntı V{i} (48×48)", fontsize=8)
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(EVID, "h2_crumbs_vertical.png"), dpi=170, facecolor="white")
    plt.close(fig)


def main():
    setup_fonts()
    lines = ["H2 - crumbs.py testi", ""]
    part_a(lines)
    if "--offline" not in sys.argv:
        gazebo_parts(lines)
    txt = "\n".join(lines)
    open(os.path.join(EVID, "h2_crumbs.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
