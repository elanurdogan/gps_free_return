"""run_return.py - Kapalı döngü dönüş (H3).

İki ayrı parça vardır ve birbirine karışmaz:
  * GÖRÜNTÜ SİSTEMİ (homing.py): yalnızca kamera karesini ve gidişte kaydedilen kırıntıları görür. Rotayı, konumu
    ve irtifayı bilmez. Her karede bir yön oku, adım oranı ve "alçal" komutu üretir.
  * UÇUŞ / FİZİK BENZETİMİ (bu dosya): uçuş kontrolcüsünün ve havanın yerine geçer. Oku gövde çerçevesinde bir
    adıma çevirir ve modeli taşır; her karede rastgele sapmalar ekler:
      - rüzgâr: her karede ±0,3 m (birikir; GPS'siz İHA yerinde duramaz, beklerken de kayar)
      - burun: ±2° (birikmez: pusula GPS'siz çalışır, kontrolcü burnu tutar)
      - irtifa: ±0,3 m (birikmez: barometre GPS'siz çalışır, kontrolcü irtifayı tutar)
    Bu parça modeli taşımak için kendi iç durumunu tutar; bu durum görüntü sistemine verilmez.

Eve ulaşıldıktan sonra (V0, 5 m): görüntüsüz dikey iniş. Model rüzgâr altında 5 m'den yere iner;
temas anındaki yatay hata yalnızca değerlendirme için kaydedilir.

Gerçek konum yalnızca return_EVAL_ONLY.csv / return_summary_EVAL_ONLY.json dosyalarına yazılır.

Kullanım: python3 run_return.py --run data/runs/ayar --seed 11 [--show] [--save-frames]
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
import homing
import preprocess as pp
from sim_bridge import SimBridge

ROOT = os.path.dirname(os.path.abspath(__file__))
MAX_STEP_M = 1.0          # tam adım (gidişteki adımla aynı)
WIND_M = 0.3              # her karede rüzgâr sapması (her eksende ±)
YAW_NOISE_DEG = 2.0
ALT_NOISE_M = 0.3
DESCEND_FACTOR = 0.98     # alçalma komutu: irtifa x0,98 (tırmanışın tersi)
LAND_STEP_M = 0.5         # görüntüsüz son iniş: her karede 0,5 m
MAX_FRAMES = 3000


def annotate(raw, dec: homing.Decision, k):
    out = draw.base(raw)
    col = draw.COL.get(dec.status, (255, 255, 255))
    if dec.match is not None and dec.match.score > 0:
        draw.match_box(out, dec.match, col if dec.step > 0 or dec.status != "güvenilmez" else draw.COL["güvenilmez"],
                       f"{dec.target} {dec.match.score:.2f}")
    if dec.step > 0:
        dx, dy = dec.arrow
        draw.arrow(out, dx, dy)
    draw.header(out, [f"DONUS  kare {k}   hedef: {dec.target}   durum: {dec.status.upper()}", dec.note], col)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="data/runs/ayar")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save-frames", action="store_true")
    a = ap.parse_args()
    run = os.path.join(ROOT, a.run) if not os.path.isabs(a.run) else a.run
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))
    home = cfg["home"]
    rng = np.random.default_rng(a.seed)
    fr_dir = os.path.join(run, f"return_frames_s{a.seed}")
    if a.save_frames:
        os.makedirs(fr_dir, exist_ok=True)

    chain = cr.CrumbChain.load(run)                 # görüntü sistemine verilen TEK bilgi: kırıntılar
    hm = homing.Homing(chain)

    # --- fizik benzetimi: başlangıç = GPS kaybı noktası (yalnızca modeli oraya koymak için) ---
    st = json.load(open(os.path.join(run, "start_EVAL_ONLY.json")))
    x, y, z_nom, yaw_nom = st["x"], st["y"], st["z"], st["yaw"]
    b = SimBridge(world=cfg["world"]["name"])
    b.wait_first_frame()

    rows, times = [], []
    k0_err = home_err = touch_err = None
    result = "kare sınırı"
    for k in range(MAX_FRAMES):
        z = z_nom + rng.uniform(-ALT_NOISE_M, ALT_NOISE_M)
        yaw = yaw_nom + math.radians(rng.uniform(-YAW_NOISE_DEG, YAW_NOISE_DEG))
        f = b.set_pose(x, y, z, yaw)

        t0 = time.perf_counter()
        img = pp.preprocess(f.image).image          # --- görüntü sistemi ---
        dec = hm.update(img)
        times.append((time.perf_counter() - t0) * 1000)

        tx, ty, tz, tyaw = b.get_true_pose()       # --- yalnızca değerlendirme ---
        herr = math.hypot(tx - home["x"], ty - home["y"])
        if dec.event == "K0":
            k0_err = herr
        if dec.event == "ev":
            home_err = herr
        m = dec.match
        rows.append([k, f"{tx:.3f}", f"{ty:.3f}", f"{tz:.3f}", f"{math.degrees(tyaw):.2f}", dec.phase, dec.status,
                     dec.target, f"{m.score:.3f}" if m else "", f"{m.second:.3f}" if m else "",
                     f"{m.x:.1f}" if m else "", f"{m.y:.1f}" if m else "", f"{m.angle:.0f}" if m else "",
                     f"{m.scale:.2f}" if m else "", int(m.reliable) if m else "", f"{dec.step:.3f}",
                     int(dec.descend), dec.event, f"{herr:.3f}", f"{times[-1]:.1f}"])
        if a.show or a.save_frames:
            vis = annotate(f.image, dec, k)
            if a.show:
                cv2.imshow("Donus - asagi bakan kamera", vis)
                cv2.waitKey(1)
            if a.save_frames:
                cv2.imwrite(os.path.join(fr_dir, f"{k:04d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if k % 25 == 0 or dec.event or dec.done:
            print(f"  kare {k:4d}  {dec.phase:8s} {dec.status:12s} hedef {dec.target:4s} {dec.note}", flush=True)
        if dec.done:
            result = dec.status
            break

        # --- uçuş kontrolcüsü: oku gövde çerçevesinde adıma çevir (görüntü üstü = burun, sağı = gövdenin sağı) ---
        dx_img, dy_img = dec.arrow
        n = math.hypot(dx_img, dy_img)
        if dec.step > 0 and n > 0:
            fwd, left = -dy_img / n, -dx_img / n
            s = dec.step * MAX_STEP_M
            c_, s_ = math.cos(yaw), math.sin(yaw)       # İHA o anki gerçek burun yönüne göre hareket eder
            x += s * (c_ * fwd - s_ * left)
            y += s * (s_ * fwd + c_ * left)
        if dec.descend:
            z_nom *= DESCEND_FACTOR
        # --- hava: rüzgâr her karede (beklerken de) ---
        x += rng.uniform(-WIND_M, WIND_M)
        y += rng.uniform(-WIND_M, WIND_M)

    # --- görüntüsüz dikey iniş (yalnızca eve ulaşıldıysa) ---
    if result == "eve ulaşıldı":
        zz = z_nom
        while zz > 0.3:
            zz = max(zz - LAND_STEP_M, 0.3)
            x += rng.uniform(-WIND_M, WIND_M)
            y += rng.uniform(-WIND_M, WIND_M)
            b.set_pose(x, y, zz, yaw_nom)
        tx, ty, _, _ = b.get_true_pose()
        touch_err = math.hypot(tx - home["x"], ty - home["y"])
        print(f"  görüntüsüz iniş tamam: temas yatay hatası {touch_err:.2f} m")

    with open(os.path.join(run, f"return_EVAL_ONLY_s{a.seed}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "true_x", "true_y", "true_z", "true_yaw_deg", "phase", "status", "target", "score",
                    "second", "mx", "my", "angle", "scale", "reliable", "step", "descend", "event", "home_dist_m",
                    "ip_ms"])
        w.writerows(rows)
    summ = {"run": a.run, "seed": a.seed, "result": result, "frames": len(rows),
            "k0_error_m": k0_err, "home_5m_error_m": home_err, "touchdown_error_m": touch_err,
            "ip_ms_mean": float(np.mean(times)), "ip_ms_max": float(np.max(times)),
            "statuses": {s: sum(r[6] == s for r in rows) for s in
                         ("bulundu", "güvenilmez", "kayıp", "alçalıyor", "eve ulaşıldı")}}
    json.dump(summ, open(os.path.join(run, f"return_summary_EVAL_ONLY_s{a.seed}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nSONUÇ: {result} | {len(rows)} kare | K0 üstünde (30 m) hata: "
          f"{'-' if k0_err is None else f'{k0_err:.2f} m'} | 5 m hata: "
          f"{'-' if home_err is None else f'{home_err:.2f} m'} | temas: "
          f"{'-' if touch_err is None else f'{touch_err:.2f} m'}")
    print(f"Görüntü işleme: ort. {np.mean(times):.1f} ms, en çok {np.max(times):.1f} ms; durumlar: {summ['statuses']}")
    if a.show:
        cv2.waitKey(1500)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
