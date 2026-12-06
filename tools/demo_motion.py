"""1. hafta gösterimi: modeli ayar rotasının ilk bölümünde 30 m'de adım adım ilerletip kare kaydeder.

Script burada uçuş kontrolcüsünün yerine geçer ve GİDİŞ davranışını taklit eder:
önceden belirlenmiş rotayı (config/routes.yaml) küçük adımlarla izler. Görüntü işleme yoktur.

Kullanım (Gazebo çalışırken):
    python3 tools/demo_motion.py [--step 1.0] [--route ayar] [--segment 0] [--out data/frames]

Çıktı:
    data/frames/frame_0000.png, frame_0001.png, ...   (ham 640x480 BGR kareler)
    data/frames/poses_EVAL_ONLY.csv                    (gerçek konum; yalnızca kanıt/değerlendirme içindir,
                                                        görüntü işleme kodu bu dosyayı okumaz)
"""
import argparse
import csv
import math
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim_bridge import SimBridge  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="ayar")
    ap.add_argument("--segment", type=int, default=0, help="kaçıncı rota bölümü (0 = evden ilk dönüm noktasına)")
    ap.add_argument("--step", type=float, default=1.0, help="adım uzunluğu (m)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "frames"))
    a = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))
    home = cfg["home"]
    wps = np.array(cfg["routes"][a.route]["waypoints"], float)
    p0, p1 = wps[a.segment], wps[a.segment + 1]
    z = float(home["cruise_alt_m"])
    yaw = math.radians(home["yaw_deg"])

    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):
        if f.startswith("frame_") and f.endswith(".png"):
            os.remove(os.path.join(a.out, f))

    seg_len = float(np.linalg.norm(p1 - p0))
    n = int(math.floor(seg_len / a.step))
    d = (p1 - p0) / seg_len * a.step  # dünya çerçevesinde sabit adım (gidiş: rota biliniyor)

    b = SimBridge(world=cfg["world"]["name"])
    b.wait_first_frame()
    fr = b.set_pose(p0[0], p0[1], z, yaw)

    rows = []
    for i in range(n + 1):
        if i > 0:
            fr = b.step_move(d[0], d[1], 0.0)
        path = os.path.join(a.out, f"frame_{i:04d}.png")
        cv2.imwrite(path, fr.image)
        tp = b.get_true_pose()
        rows.append([i, f"{fr.stamp:.3f}", fr.seq, *(f"{v:.3f}" for v in tp)])
    with open(os.path.join(a.out, "poses_EVAL_ONLY.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "sim_time_s", "bridge_seq", "true_x", "true_y", "true_z", "true_yaw"])
        w.writerows(rows)
    print(f"{a.route} rotası, bölüm {a.segment}: {seg_len:.1f} m, {a.step} m adım, "
          f"{n + 1} kare -> {a.out}")


if __name__ == "__main__":
    main()
