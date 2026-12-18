"""matcher.py - Kırıntı arama (H2).

Soru: "Aradığım kırıntı bu karenin neresinde?"

  * Yöntem: cv2.matchTemplate ile normalize korelasyon (TM_CCOEFF_NORMED). Puan -1..+1 arasıdır;
    şablon ve görüntü penceresinin ortalaması çıkarılıp normlarına bölündüğü için doğrusal
    parlaklık ve kontrast farklarını tolere eder.
  * Çok açılı ve çok ölçekli arama: kırıntı 7 açıda (-15..+15 derece, 5 derece adım) ve 5 ölçekte
    (0,8 - 1,2) döndürülüp ölçeklenerek aranır (ölçek piramidi / kayan pencere mantığı). Böylece
    burun yönündeki ve yükseklikteki küçük farklar karşılanır. En iyi ölçek, dikey zincirde
    sıradaki kırıntıya geçiş kararını da verir.
  * Belirsizlik kontrolü: en iyi tepenin bulunduğu korelasyon haritasında tepenin çevresi bastırılır
    ve ikinci en yüksek tepe bulunur. Puan düşükse ya da iki tepe arasındaki fark azsa sonuç
    "güvenilmez" sayılır (ör. tekrarlayan doku, çim, kırıntının görüntüden çıkması).

Döndürülmüş şablonun köşelerinde boşluk kalmaması için kırıntı, kendisinden büyük bir kaynak parçayla
birlikte saklanır (crumbs.py): kaynak parça döndürülüp ölçeklenir, ortasından şablon boyutu kesilir.
Tüm koordinatlar ön işlenmiş 320x240 karededir.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# --- Parametreler (eşikler yalnızca ayar rotasında ayarlanır) ---
ANGLES = (-15, -10, -5, 0, 5, 10, 15)          # derece
SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
WIDE_ANGLES = tuple(range(-30, 31, 5))          # kayıp kuralı 1. adım: daha geniş arama
WIDE_SCALES = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
MIN_SCORE = 0.85        # en iyi tepe bunun altındaysa güvenilmez (ayar rotası: doğru eşleşme >= 0,93, yanlış <= 0,82)
MIN_MARGIN = 0.10       # en iyi - ikinci tepe farkı bunun altındaysa güvenilmez
SUPPRESS_FRAC = 0.5     # ikinci tepe ararken bastırılan yarıçap = şablon boyu x bu oran


@dataclass
class Template:
    image: np.ndarray       # şablon (kare, gri)
    angle: float            # derece
    scale: float


@dataclass
class MatchResult:
    reliable: bool          # True -> "bulundu", False -> "güvenilmez"
    score: float            # en iyi tepe (TM_CCOEFF_NORMED)
    second: float           # bastırma sonrası ikinci tepe
    x: float                # kırıntı merkezinin karedeki konumu (320x240 piksel)
    y: float
    angle: float            # en iyi açı (derece)
    scale: float            # en iyi ölçek (>1: kırıntı kaydedildiğinden büyük görünüyor = daha alçakta)
    size: int               # eşleşen şablonun kenar uzunluğu (piksel)
    elapsed_ms: float = 0.0

    @property
    def margin(self) -> float:
        return self.score - self.second

    @property
    def status(self) -> str:
        return "bulundu" if self.reliable else "güvenilmez"


def make_template(source: np.ndarray, size: int, angle: float, scale: float) -> np.ndarray:
    """Kaynak parçayı merkezinde döndürüp ölçekler ve ortasından (size*scale) boyutunda kare keser."""
    h, w = source.shape
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle, scale)
    warped = cv2.warpAffine(source, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    s = int(round(size * scale))
    x0 = int(round(c[0] - s / 2.0))
    y0 = int(round(c[1] - s / 2.0))
    return warped[y0:y0 + s, x0:x0 + s]


def build_bank(source: np.ndarray, size: int, angles=ANGLES, scales=SCALES) -> list[Template]:
    """Bir kırıntı için tüm açı x ölçek şablonlarını bir kez üretir (her karede yeniden üretilmez)."""
    need = int(math.ceil(size * max(scales) * math.sqrt(2))) + 2
    if min(source.shape) < need:
        raise ValueError(f"kaynak parça en az {need} piksel olmalı (şu an {source.shape})")
    return [Template(make_template(source, size, a, s), float(a), float(s)) for s in scales for a in angles]


def _second_peak(res: np.ndarray, loc, radius: int) -> float:
    r = res.copy()
    x, y = loc
    r[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = -1.0
    return float(r.max())


def match(frame: np.ndarray, bank: list[Template], min_score: float = MIN_SCORE,
          min_margin: float = MIN_MARGIN) -> MatchResult:
    """Ön işlenmiş karede (240x320 gri) kırıntıyı tüm şablonlarla arar, en iyi sonucu döndürür."""
    t0 = cv2.getTickCount()
    best = None
    for t in bank:
        th, tw = t.image.shape
        if th >= frame.shape[0] or tw >= frame.shape[1]:
            continue
        res = cv2.matchTemplate(frame, t.image, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if best is None or mv > best[0]:
            best = (mv, ml, t, res)
    score, loc, t, res = best
    size = t.image.shape[0]
    second = _second_peak(res, loc, max(2, int(round(size * SUPPRESS_FRAC))))
    reliable = score >= min_score and (score - second) >= min_margin
    ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
    return MatchResult(reliable, float(score), second, loc[0] + size / 2.0, loc[1] + size / 2.0,
                       t.angle, t.scale, size, ms)


def box_corners(r: MatchResult) -> np.ndarray:
    """Eşleşen (dönük) kutunun 4 köşesi, çizim için (320x240 koordinatında)."""
    return cv2.boxPoints(((r.x, r.y), (r.size, r.size), -r.angle))
