"""1. hafta rapor şekillerini ve ölçümlerini üretir (docs/evidence/).

    Şekil 1  fig1_world_overview.png : 350 m'deki genel görünüm kamerası + rotalar, ev, açıklama kutusu
    Şekil 2  fig2_frame_30m.png      : aşağı bakan kameradan 30 m'de ham kare (işaretsiz, 640x480)
    Şekil 3  fig3_sequence.png       : tools/demo_motion.py'nin kaydettiği ardışık karelerden 4 tanesi (2x2)
    measurements.txt                 : kamera, zemin genişliği, dünya, rota uzunlukları, örtüşme ölçümleri

Kullanım (Gazebo çalışırken; önce tools/demo_motion.py çalıştırılmış olmalı):
    python3 tools/make_evidence.py
    python3 tools/make_evidence.py --offline    # yalnızca Şekil 3 ve rota ölçümleri (Gazebo gerekmez)

Not: Şekil 1'deki genel görünüm kamerası ("overview_camera_figure_only") YALNIZCA bu şekil içindir.
Buradaki ölçek/örtüşme ölçümleri de yalnızca kanıt içindir; görüntü işleme hattının parçası değildir.
"""
import argparse
import math
import os
import sys
import threading

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EVID = os.path.join(ROOT, "docs", "evidence")
FRAMES = os.path.join(ROOT, "data", "frames")

# Kamera sabitleri (models/quad_down_cam/model.sdf ve worlds/test_world.sdf ile aynı)
CAM_W, CAM_H, CAM_HFOV = 640, 480, 1.3962634
OV_N, OV_HFOV, OV_ALT = 1600, 1.15, 350.0
ORTHO_RES = 0.1        # m / piksel
ORTHO_HALF = 200.0     # dünya yarı genişliği (m)

ROUTE_STYLE = {        # sade, birbirinden ayrılan renkler
    "ayar":          ("#ffffff", "Ayar"),
    "test_yerlesim": ("#f2c200", "Test 1 – yerleşim"),
    "test_yol":      ("#00b4d8", "Test 2 – yol boyu"),
    "test_karisik":  ("#ff7f2a", "Test 3 – karışık alan"),
    "test_isik":     ("#e040fb", "Test 4 – ışık değişimi"),
    "sinir_cim":     ("#7CFC00", "Sınır – düz çim"),
}


def setup_fonts():
    for p in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf",
              "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"):
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
    names = {f.name for f in font_manager.fontManager.ttflist}
    fam = "Arial" if "Arial" in names else ("Liberation Sans" if "Liberation Sans" in names else "DejaVu Sans")
    plt.rcParams.update({"font.family": fam, "font.size": 9, "axes.edgecolor": "black",
                         "axes.linewidth": 0.8, "savefig.facecolor": "white", "figure.facecolor": "white"})
    return fam


def load_cfg():
    return yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))


def route_length(wps):
    w = np.asarray(wps, float)
    return float(np.sum(np.linalg.norm(np.diff(w, axis=0), axis=1)))


def grab_topic(topic, timeout=30.0):
    from gz.msgs10.image_pb2 import Image
    from gz.transport13 import Node
    ev, box = threading.Event(), {}

    def cb(m):
        if not ev.is_set():
            box["m"] = m
            ev.set()
    node = Node()
    node.subscribe(Image, topic, cb)
    if not ev.wait(timeout):
        raise TimeoutError(topic)
    m = box["m"]
    rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- Şekil 1
def fig1(cfg, overview_bgr):
    W = 2 * OV_ALT * math.tan(OV_HFOV / 2)  # zeminde görülen genişlik (m)
    fig, ax = plt.subplots(figsize=(7.2, 8.1), dpi=200)
    ax.imshow(cv2.cvtColor(overview_bgr, cv2.COLOR_BGR2RGB), extent=[-W / 2, W / 2, -W / 2, W / 2],
              interpolation="lanczos")
    stroke = [pe.Stroke(linewidth=3.2, foreground="black"), pe.Normal()]
    handles = []
    for name, (col, label) in ROUTE_STYLE.items():
        w = np.asarray(cfg["routes"][name]["waypoints"], float)
        L = route_length(w)
        h, = ax.plot(w[:, 0], w[:, 1], color=col, lw=1.8, path_effects=stroke,
                     label=f"{label} ({L:.0f} m)", solid_capstyle="round")
        ax.plot(w[1:, 0], w[1:, 1], "o", ms=3.2, mfc=col, mec="black", mew=0.6)
        handles.append(h)
    g = cfg["world"]["flat_grass"]
    cx, cy = g["center"]
    sx, sy = g["size_m"]
    rect = plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fill=False, ec="white", lw=1.0, ls="--")
    ax.add_patch(rect)
    ax.text(cx, cy + sy / 2 + 4, "Düz çim bölgesi", ha="center", va="bottom", color="white", fontsize=7.5,
            path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    hx, hy = cfg["home"]["x"], cfg["home"]["y"]
    hh, = ax.plot(hx, hy, marker="*", ms=14, mfc="white", mec="black", mew=1.0, ls="none",
                  label="Ev / kalkış noktası (K0)")
    handles.append(hh)
    # Dünya sınırı ve ölçek çubuğu
    ax.add_patch(plt.Rectangle((-ORTHO_HALF, -ORTHO_HALF), 2 * ORTHO_HALF, 2 * ORTHO_HALF,
                               fill=False, ec="black", lw=0.6))
    x0, y0 = -190, -192
    ax.plot([x0, x0 + 100], [y0, y0], color="black", lw=3, solid_capstyle="butt")
    ax.plot([x0, x0 + 100], [y0, y0], color="white", lw=1.2, solid_capstyle="butt")
    ax.text(x0 + 50, y0 + 4, "100 m", ha="center", va="bottom", fontsize=8, color="white",
            path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    ax.annotate("K", xy=(188, 192), xytext=(188, 165), ha="center", va="center", fontsize=9,
                color="white", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.4),
                path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    ax.set_xlim(-ORTHO_HALF, ORTHO_HALF)
    ax.set_ylim(-ORTHO_HALF, ORTHO_HALF)
    ax.set_xlabel("x (m, doğu)")
    ax.set_ylabel("y (m, kuzey)")
    ax.set_xticks(range(-200, 201, 100))
    ax.set_yticks(range(-200, 201, 100))
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=3,
                    fontsize=7.6, frameon=True, edgecolor="black", fancybox=False, borderpad=0.5,
                    handlelength=2.2, columnspacing=1.2)
    leg.get_frame().set_linewidth(0.6)
    fig.tight_layout()
    out = os.path.join(EVID, "fig1_world_overview.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- Şekil 3
def fig3(idx):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.9), dpi=200)
    for ax, i in zip(axes.ravel(), idx):
        im = cv2.imread(os.path.join(FRAMES, f"frame_{i:04d}.png"))
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        ax.set_xlabel(f"Kare {i}", fontsize=9, labelpad=3)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    out = os.path.join(EVID, "fig3_sequence.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- ölçümler (yalnızca kanıt)
def fit_ground_scale(frame_bgr, x, y):
    """30 m karesini ortofotoyla çok ölçekli NCC ile hizalayıp zemin piksel boyutunu ölçer.
    YALNIZCA ölçek doğrulaması içindir (gerçek konum biliniyor); görüntü işleme hattının parçası değildir."""
    ortho = cv2.imread(os.path.join(ROOT, "media", "orthophoto.jpg"), cv2.IMREAD_GRAYSCALE)
    c, r = int(round((x + ORTHO_HALF) / ORTHO_RES)), int(round((ORTHO_HALF - y) / ORTHO_RES))
    win = ortho[r - 400:r + 400, c - 450:c + 450]
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    best = (-1, None, None)
    for s in np.arange(0.70, 0.90, 0.0025):
        t = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = t.shape
        t = t[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]
        res = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best[0]:
            best = (mv, s, ml)
    score, s, _ = best
    m_per_px = s * ORTHO_RES
    return m_per_px, score


def frame_shift(a, b):
    """İki kare arasındaki kaymayı (piksel) NCC ile bulur: a'nın merkez parçası b'de aranır. Yalnızca kanıt."""
    ga, gb = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (a, b))
    t = ga[140:340, 220:420]
    res = cv2.matchTemplate(gb, t, cv2.TM_CCOEFF_NORMED)
    _, mv, _, ml = cv2.minMaxLoc(res)
    return ml[0] - 220, ml[1] - 140, mv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--every", type=int, default=10, help="Şekil 3'te kaç karede bir")
    a = ap.parse_args()
    os.makedirs(EVID, exist_ok=True)
    fam = setup_fonts()
    cfg = load_cfg()
    lines = [f"Yazı tipi: {fam}", ""]

    # Kamera ve dünya
    gw = 2 * 30.0 * math.tan(CAM_HFOV / 2)
    lines += ["[Kamera]", f"çözünürlük: {CAM_W}x{CAM_H}",
              f"yatay görüş açısı: {math.degrees(CAM_HFOV):.1f} derece ({CAM_HFOV:.3f} rad)",
              f"dikey görüş açısı: {math.degrees(2 * math.atan(math.tan(CAM_HFOV / 2) * CAM_H / CAM_W)):.1f} derece",
              f"30 m'de zemin genişliği (hesap): {gw:.2f} m x {gw * CAM_H / CAM_W:.2f} m, "
              f"{gw / CAM_W * 100:.2f} cm/piksel", ""]
    lines += ["[Dünya]", f"boyut: {2 * ORTHO_HALF:.0f} m x {2 * ORTHO_HALF:.0f} m, ortofoto 4000x4000 piksel, "
              f"{ORTHO_RES * 100:.0f} cm/piksel", ""]

    # Rotalar
    lines.append("[Rotalar]")
    hm = cfg["world"]["margin_m"]
    lim = ORTHO_HALF - hm
    for name in ROUTE_STYLE:
        w = np.asarray(cfg["routes"][name]["waypoints"], float)
        inside = bool(np.all(np.abs(w) <= lim))
        lines.append(f"{name:14s} uzunluk {route_length(w):6.1f} m, {len(w) - 1} bölüm, "
                     f"|x|,|y| <= {lim:.0f} m: {'evet' if inside else 'HAYIR'}")
    lines.append("")

    if not a.offline:
        from sim_bridge import SimBridge
        b = SimBridge(world=cfg["world"]["name"])
        b.wait_first_frame()
        h = cfg["home"]
        f = b.set_pose(h["x"], h["y"], h["cruise_alt_m"], math.radians(h["yaw_deg"]))
        p2 = os.path.join(EVID, "fig2_frame_30m.png")
        cv2.imwrite(p2, f.image)
        m_per_px, score = fit_ground_scale(f.image, h["x"], h["y"])
        lines += ["[Şekil 2 - 30 m ölçek doğrulaması]",
                  f"kare: {f.image.shape[1]}x{f.image.shape[0]}, irtifa {h['cruise_alt_m']:.0f} m, "
                  f"konum (x={h['x']}, y={h['y']}), burun kuzey",
                  f"ortofotoyla çok ölçekli NCC (puan {score:.3f}): {m_per_px * 100:.2f} cm/piksel, "
                  f"zemin genişliği {m_per_px * CAM_W:.2f} m", ""]
        ov = grab_topic("/figure_only/overview_camera")
        cv2.imwrite(os.path.join(EVID, "overview_raw.png"), ov)
        fig1(cfg, ov)

    # Şekil 3
    n = len([x for x in os.listdir(FRAMES) if x.startswith("frame_")])
    idx = [i * a.every for i in range(4)]
    if idx[-1] >= n:
        raise SystemExit(f"data/frames içinde yeterli kare yok ({n}); önce tools/demo_motion.py")
    fig3(idx)
    lines.append("[Şekil 3 - ardışık kareler]")
    lines.append(f"toplam kare: {n}, gösterilen: {idx}")
    ims = [cv2.imread(os.path.join(FRAMES, f"frame_{i:04d}.png")) for i in idx]
    for i in range(3):
        dx, dy, sc = frame_shift(ims[i], ims[i + 1])
        ov_frac = max(0.0, (CAM_W - abs(dx)) / CAM_W) * max(0.0, (CAM_H - abs(dy)) / CAM_H)
        lines.append(f"kare {idx[i]} -> {idx[i + 1]}: görüntü kayması dx={dx:+d}, dy={dy:+d} piksel "
                     f"(NCC {sc:.3f}), örtüşen alan ~%{ov_frac * 100:.0f}")
    d1 = [frame_shift(cv2.imread(os.path.join(FRAMES, f"frame_{i:04d}.png")),
                      cv2.imread(os.path.join(FRAMES, f"frame_{i + 1:04d}.png"))) for i in range(n - 1)]
    lines.append(f"ardışık (1 adım) kareler: ortalama kayma {np.mean([math.hypot(d[0], d[1]) for d in d1]):.1f} "
                 f"piksel, en düşük NCC {min(d[2] for d in d1):.3f}")

    txt = "\n".join(lines)
    open(os.path.join(EVID, "measurements.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
