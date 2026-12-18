"""run_outbound.py - Gidiş uçuşu ve kırıntı kaydı (H2).

Bu script uçuş kontrolcüsünün yerine geçer: gidiş rotasını bilir ve modeli sim_bridge.set_pose ile küçük
adımlarla taşır (gerçek bir İHA'da rotayı otopilot izler). Görüntü sistemi ise YALNIZCA kırıntı kaydeder:
  1) Evde 5 m'den 30 m'ye tırmanış (her adımda irtifa x1,02) -> dikey kırıntı zinciri (crumbs.VerticalRecorder)
  2) 30 m'de rota boyunca 1 m'lik adımlar, burun yönü sabit -> yatay kırıntı zinciri (crumbs.HorizontalRecorder)
  3) GPS kaybı: rotanın --loss-frac oranındaki noktada gidiş biter; dönüş (run_return.py) buradan başlar.

Kırıntı kararları yalnızca kamera görüntüsünden verilir. Gerçek konum görüntü işlemeye GİRMEZ; yalnızca başarıyı
ölçmek için ayrı bir dosyaya (outbound_EVAL_ONLY.csv) yazılır.

Kullanım:  python3 run_outbound.py --route ayar [--loss-frac 1.0] [--show] [--save-frames]
Çıktı:     data/runs/<ad>/crumbs.npz, crumbs.json, outbound_EVAL_ONLY.csv, start.json, outbound_frames/ (isteğe bağlı)
"""
import argparse
import csv
import json
import math
import os
import time

import cv2
import numpy as np
import yaml

import crumbs as cr
import draw
import preprocess as pp
from sim_bridge import SimBridge

ROOT = os.path.dirname(os.path.abspath(__file__))
CLIMB_FACTOR = 1.02      # tırmanışta her adımda irtifa çarpanı
STEP_M = 1.0             # 30 m'de yatay adım (30 m'de ~6,4 piksel)


def route_points(wps, frac, step):
    """Rota üzerinde 'step' aralıklı noktalar; rotanın 'frac' oranında biter (GPS kaybı noktası)."""
    w = np.asarray(wps, float)
    seg = np.linalg.norm(np.diff(w, axis=0), axis=1)
    total = seg.sum() * frac
    pts, s = [], step
    while s <= total + 1e-9:
        k = int(np.searchsorted(np.cumsum(seg), s))
        k = min(k, len(seg) - 1)
        s0 = s - (np.cumsum(seg)[k] - seg[k])
        pts.append(w[k] + (w[k + 1] - w[k]) * (s0 / seg[k]))
        s += step
    return pts, total


def annotate(raw, img, ev, phase, chain, extra=""):
    out = draw.base(raw)
    if ev is not None and ev.last_match is not None:
        r = ev.last_match
        draw.match_box(out, r, draw.COL["iz"] if r.reliable else draw.COL["güvenilmez"],
                       f"son kirinti {r.score:.2f}")
    if ev is not None and ev.recorded is not None:
        c = ev.recorded
        draw.square(out, c.cx, c.cy, cr.SIZE, draw.COL["kayıt"], f"YENI {chain.label(c)}")
    draw.header(out, [f"GIDIS - {phase}   kirinti sayisi: {len(chain)}",
                      (ev.note if ev is not None else "") + extra])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="ayar")
    ap.add_argument("--loss-frac", type=float, default=1.0, help="GPS kaybının olduğu rota oranı (0-1)")
    ap.add_argument("--name", default=None, help="çıktı klasörü adı (varsayılan: rota adı)")
    ap.add_argument("--show", action="store_true", help="işaretli kamera görüntüsünü canlı göster")
    ap.add_argument("--save-frames", action="store_true", help="işaretli kareleri kaydet")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))
    home, route = cfg["home"], cfg["routes"][a.route]
    yaw = math.radians(home["yaw_deg"])
    out_dir = os.path.join(ROOT, "data", "runs", a.name or a.route)
    fr_dir = os.path.join(out_dir, "outbound_frames")
    os.makedirs(out_dir, exist_ok=True)
    if a.save_frames:
        os.makedirs(fr_dir, exist_ok=True)

    b = SimBridge(world=cfg["world"]["name"])
    b.wait_first_frame()
    chain = cr.CrumbChain()
    vrec, hrec = cr.VerticalRecorder(chain), cr.HorizontalRecorder(chain)
    eval_rows = []          # yalnızca değerlendirme: her karede gerçek konum + kayıt olayı
    times = []
    k = 0

    def step(x, y, z, phase, recorder, force=False):
        nonlocal k
        f = b.set_pose(x, y, z, yaw)                      # uçuş kontrolcüsü: modeli bir sonraki noktaya taşı
        t0 = time.perf_counter()
        img = pp.preprocess(f.image).image                # --- görüntü işleme: yalnızca kamera karesi ---
        ev = recorder.update(img, k, force=force) if recorder is vrec else recorder.update(img, k)
        times.append((time.perf_counter() - t0) * 1000)
        tx, ty, tz, tyaw = b.get_true_pose()             # --- yalnızca değerlendirme dosyası için ---
        rec = ev.recorded
        gx = gy = ""
        if rec is not None:                              # kırıntının zemindeki gerçek yeri (yalnızca şekil/ölçüm)
            mpp = 2 * tz * math.tan(1.3962634 / 2) / cr.W
            gx, gy = tx + (rec.cx - cr.W / 2) * mpp, ty - (rec.cy - cr.H / 2) * mpp
            print(f"  [{phase}] kare {k:4d}  {chain.label(rec):<4s} {ev.note}", flush=True)
        eval_rows.append([k, phase, f"{tx:.3f}", f"{ty:.3f}", f"{tz:.3f}", f"{tyaw:.4f}",
                          rec.idx if rec is not None else "", f"{gx:.3f}" if gx != "" else "",
                          f"{gy:.3f}" if gy != "" else "", int(rec.broken_before) if rec is not None else "",
                          f"{times[-1]:.1f}"])
        if a.show or a.save_frames:
            vis = annotate(f.image, img, ev, phase, chain)
            if a.show:
                cv2.imshow("Gidis - asagi bakan kamera", vis)
                cv2.waitKey(1)
            if a.save_frames:
                cv2.imwrite(os.path.join(fr_dir, f"{k:04d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        k += 1
        return ev

    print(f"Gidiş: rota '{a.route}', GPS kaybı rotanın %{a.loss_frac * 100:.0f} noktasında")
    # 1) dikey: 5 m -> 30 m
    z = home["takeoff_alt_m"]
    while True:
        top = z >= home["cruise_alt_m"] - 1e-6
        step(home["x"], home["y"], z, "tırmanış", vrec, force=top)
        if top:
            break
        z = min(z * CLIMB_FACTOR, home["cruise_alt_m"])
    n_vert = len(chain)
    # 2) yatay: rota boyunca 30 m
    pts, dist = route_points(route["waypoints"], a.loss_frac, STEP_M)
    for p in pts:
        step(p[0], p[1], home["cruise_alt_m"], "rota", hrec)

    chain.save(out_dir)
    tx, ty, tz, _ = b.get_true_pose()
    with open(os.path.join(out_dir, "outbound_EVAL_ONLY.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "phase", "true_x", "true_y", "true_z", "true_yaw", "crumb", "crumb_ground_x",
                    "crumb_ground_y", "broken_before", "ip_ms"])
        w.writerows(eval_rows)
    # dönüşün başlayacağı nokta (GPS kaybı). run_return.py bunu yalnızca modeli oraya koymak için kullanır;
    # dönüş algoritmasına girdi olarak verilmez.
    json.dump({"route": a.route, "loss_frac": a.loss_frac, "flown_m": round(dist, 1),
               "x": tx, "y": ty, "z": tz, "yaw": yaw}, open(os.path.join(out_dir, "start_EVAL_ONLY.json"), "w"))
    broken = sum(c.broken_before for c in chain.crumbs)
    print(f"\nBitti: {k} kare, {len(chain)} kırıntı ({n_vert} dikey + {len(chain) - n_vert} yatay), "
          f"kopma {broken}, uçulan rota {dist:.1f} m")
    print(f"Görüntü işleme süresi: kare başına ort. {np.mean(times):.1f} ms, en çok {np.max(times):.1f} ms")
    print(f"Kayıt: {out_dir}")
    if a.show:
        cv2.waitKey(1500)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
