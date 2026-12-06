"""Işık ayarı değiştirilmiş bir dünya dosyası üretir (test_isik rotası, 4. hafta).

Gazebo Harmonic'te güneşin yönü ve şiddeti çalışma sırasında sim_bridge.set_lighting()
ile değiştirilebilir; sahnenin ortam ışığı (<scene><ambient>) ise değiştirilemez.
Bu script <scene><ambient>, güneş <direction> ve <diffuse> değerleri değiştirilmiş bir kopya yazar.

Kullanım:
    python3 tools/make_light_variant.py                  # config/routes.yaml'daki test_isik ayarları
    python3 tools/make_light_variant.py --ambient 0.25 --sun 0.75 -0.25 -0.45 --diffuse 0.45
Çıktı: worlds/test_world_isik.sdf (aynı klasörde; göreli doku yolları geçerli kalır)
"""
import argparse
import os
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_variant(src, dst, ambient, sun_direction, sun_diffuse, sun_specular):
    s = open(src, encoding="utf-8").read()
    a = f"{ambient:.3f} {ambient:.3f} {ambient:.3f} 1"
    s, n1 = re.subn(r"<ambient>[^<]*</ambient>(\s*<background>)", rf"<ambient>{a}</ambient>\1", s, 1)
    sun = re.search(r'<light type="directional" name="sun">.*?</light>', s, re.S)
    block = sun.group(0)
    d = " ".join(f"{v:.3f}" for v in sun_direction)
    block = re.sub(r"<direction>[^<]*</direction>", f"<direction>{d}</direction>", block)
    block = re.sub(r"<diffuse>[^<]*</diffuse>", f"<diffuse>{sun_diffuse:.3f} {sun_diffuse:.3f} {sun_diffuse:.3f} 1</diffuse>", block)
    block = re.sub(r"<specular>[^<]*</specular>", f"<specular>{sun_specular:.3f} {sun_specular:.3f} {sun_specular:.3f} 1</specular>", block)
    s = s[:sun.start()] + block + s[sun.end():]
    if n1 != 1:
        raise RuntimeError("<scene><ambient> bulunamadı")
    open(dst, "w", encoding="utf-8").write(s)
    return dst


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "routes.yaml"), encoding="utf-8"))
    L = cfg["routes"]["test_isik"]["lighting_before_return"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--ambient", type=float, default=L["scene_ambient"])
    ap.add_argument("--sun", type=float, nargs=3, default=L["sun_direction"])
    ap.add_argument("--diffuse", type=float, default=L["sun_diffuse"])
    ap.add_argument("--specular", type=float, default=L["sun_specular"])
    ap.add_argument("--out", default=os.path.join(ROOT, "worlds", "test_world_isik.sdf"))
    a = ap.parse_args()
    out = make_variant(os.path.join(ROOT, "worlds", "test_world.sdf"), a.out,
                       a.ambient, a.sun, a.diffuse, a.specular)
    print("Yazıldı:", out)


if __name__ == "__main__":
    main()
