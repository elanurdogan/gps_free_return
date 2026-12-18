"""H2 testi için Gazebo'dan burun yönü ve irtifası değiştirilmiş kareler kaydeder.

Model aynı noktada (ayar rotasının başı, ev noktası) dururken burun yönü -15..+15 derece ve irtifa
25..37,5 m arasında değiştirilir. 30 m'de kaydedilen bir kırıntı bu karelerde
  * burun dönmesi kadar dönmüş,
  * 30/irtifa kadar büyümüş ya da küçülmüş (0,8 - 1,2)
görünür. matcher.py'nin 7 açı x 5 ölçek aramasının bunu yakalayıp yakalamadığı tools/test_matcher.py'de ölçülür.

Kullanım (Gazebo çalışırken):  python3 tools/capture_variations.py
Çıktı: data/variations/yaw{+00}_z{30.0}.png ve data/variations/index.csv
"""
import csv
import math
import os
import sys

import cv2
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim_bridge import SimBridge  # noqa: E402

YAW_OFFSETS = (-15, -10, -5, 0, 5, 10, 15)          # derece
ALTITUDES = (37.5, 33.3, 30.0, 27.3, 25.0)          # 30/z = 0,8 0,9 1,0 1,1 1,2


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))
    h = cfg["home"]
    out = os.path.join(ROOT, "data", "variations")
    os.makedirs(out, exist_ok=True)
    b = SimBridge(world=cfg["world"]["name"])
    b.wait_first_frame()
    rows = []
    for z in ALTITUDES:
        for d in YAW_OFFSETS:
            f = b.set_pose(h["x"], h["y"], z, math.radians(h["yaw_deg"] + d))
            name = f"yaw{d:+03d}_z{z:04.1f}.png"
            cv2.imwrite(os.path.join(out, name), f.image)
            rows.append([name, d, z, round(30.0 / z, 3)])
            print(f"  {name}", flush=True)
    with open(os.path.join(out, "index.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "yaw_offset_deg", "altitude_m", "expected_scale"])
        w.writerows(rows)
    b.set_pose(h["x"], h["y"], h["cruise_alt_m"], math.radians(h["yaw_deg"]))
    print(f"{len(rows)} kare -> {out}")


if __name__ == "__main__":
    main()
