"""media/orthophoto.jpg dosyasını swisstopo'dan yeniden üretir (isteğe bağlı; dosya depoda zaten var).

Kaynak: swisstopo SWISSIMAGE 10 cm (ch.swisstopo.swissimage-dop10), 2024 çekimi,
karo 2582-1198 (LV95, 1 km x 1 km, 10000 x 10000 piksel, Cloud Optimized GeoTIFF, ~64 MB).
Kesit: LV95 E 2582450-2582850, N 1198600-1199000 -> 4000 x 4000 piksel (400 m x 400 m, 10 cm/piksel).
Ortofoto: (c) swisstopo, SWISSIMAGE 10 cm. Açık veri; kaynak gösterilerek ücretsiz kullanılabilir.

Kullanım:
    python3 tools/fetch_orthophoto.py [--keep-tif]
"""
import argparse
import os
import tempfile
import urllib.request

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YEAR, TILE_E, TILE_N = 2024, 2582, 1198          # karo: sol-alt köşe km cinsinden (E, N)
E0, E1, N0, N1 = 2582450, 2582850, 1198600, 1199000
RES = 0.1
URL = ("https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10/"
       f"swissimage-dop10_{YEAR}_{TILE_E}-{TILE_N}/swissimage-dop10_{YEAR}_{TILE_E}-{TILE_N}_0.1_2056.tif")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-tif", action="store_true")
    a = ap.parse_args()
    tmp = os.path.join(tempfile.gettempdir(), os.path.basename(URL))
    if not os.path.exists(tmp):
        print("İndiriliyor:", URL)
        urllib.request.urlretrieve(URL, tmp)
    tile = cv2.imread(tmp, cv2.IMREAD_COLOR)
    if tile is None or tile.shape[:2] != (10000, 10000):
        raise SystemExit("Karo okunamadı ya da boyutu beklenenden farklı")
    # Karonun sol-üst köşesi: (E = TILE_E*1000, N = (TILE_N+1)*1000); satır kuzeyden güneye artar.
    c0 = int(round((E0 - TILE_E * 1000) / RES))
    c1 = int(round((E1 - TILE_E * 1000) / RES))
    r0 = int(round(((TILE_N + 1) * 1000 - N1) / RES))
    r1 = int(round(((TILE_N + 1) * 1000 - N0) / RES))
    crop = tile[r0:r1, c0:c1]
    out = os.path.join(ROOT, "media", "orthophoto.jpg")
    cv2.imwrite(out, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Yazıldı: {out} ({crop.shape[1]}x{crop.shape[0]})")
    if not a.keep_tif:
        os.remove(tmp)


if __name__ == "__main__":
    main()
