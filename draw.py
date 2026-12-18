"""draw.py - Kamera karesi üzerine çıktı çizimi (gidiş ve dönüş için ortak).

Çizilenler: merkezi pencere, bulunan kırıntının kutusu, yön oku, kırıntı numarası, eşleşme puanı ve durum.
Çizim 320x240 ön işlenmiş kare koordinatlarından 640x480 görüntüye 2 kat büyütülerek yapılır.
"""
import cv2
import numpy as np

import crumbs as cr
import matcher as mt

K = 2   # 320x240 -> 640x480
COL = {"bulundu": (60, 200, 60), "güvenilmez": (0, 200, 255), "kayıp": (60, 60, 230), "alçalıyor": (255, 180, 0),
       "eve ulaşıldı": (255, 255, 255), "kayıt": (75, 25, 230), "iz": (230, 120, 30)}

# OpenCV putText Türkçe karakter çizemez; ekrandaki yazılar ASCII'ye çevrilir
_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _t(img, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    """Koyu yarı saydam şerit üzerine tek kat yazı (okunaklı olsun diye)."""
    text = text.translate(_TR)
    (w, h), base_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    x0, y0, x1, y1 = max(x - 3, 0), max(y - h - 4, 0), min(x + w + 3, img.shape[1]), min(y + base_ + 2, img.shape[0])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(img.dtype)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def base(bgr_or_gray):
    img = bgr_or_gray if bgr_or_gray.ndim == 3 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2BGR)
    if img.shape[1] != cr.W * K:
        img = cv2.resize(img, (cr.W * K, cr.H * K))
    img = img.copy()
    cv2.circle(img, (cr.W * K // 2, cr.H * K // 2), cr.R * K, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(img, (cr.W * K // 2, cr.H * K // 2), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
    return img


def match_box(img, r: mt.MatchResult, color, label=None):
    pts = (mt.box_corners(r) * K).astype(np.int32)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
    if label:
        _t(img, label, (int(pts[:, 0].min()), int(pts[:, 1].min()) - 6), color)


def square(img, cx, cy, n, color, label=None):
    h = n * K // 2
    cv2.rectangle(img, (cx * K - h, cy * K - h), (cx * K + h, cy * K + h), color, 2, cv2.LINE_AA)
    if label:
        _t(img, label, (cx * K - h, cy * K - h - 6), color)


def arrow(img, dx, dy, color=(0, 255, 255)):
    """Görüntü merkezinden (dx, dy) yönünde (320x240 pikseli) ok."""
    c = np.array([cr.W * K // 2, cr.H * K // 2])
    e = c + np.array([dx, dy]) * K
    cv2.arrowedLine(img, tuple(int(v) for v in c), tuple(int(v) for v in e), color, 3, cv2.LINE_AA, tipLength=0.2)


def header(img, lines, color=(255, 255, 255)):
    for i, s in enumerate(lines):
        _t(img, s, (10, 24 + 22 * i), color)
