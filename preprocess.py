"""preprocess.py - Ön işleme (H2).

Her kamera karesini eşleştirmeye hazırlar. Sıra:
  1. Gri tona çevirme        : korelasyon tek kanalda yapılır; eşleşmede belirleyici olan renk değil yapıdır.
  2. 640x480 -> 320x240      : çok ölçekli ve çok açılı aramanın kare başına 100 ms içinde kalması için.
  3. Hafif Gauss filtresi    : kamera gürültüsünü ve küçük titreşimleri yumuşatır, korelasyon puanını kararlı kılar.
  4. Histogram analizi       : karenin karanlık ya da düşük kontrastlı olup olmadığına karar verir.
  5. Koşullu gama düzeltmesi : YALNIZCA karanlık ya da düşük kontrastlı karelere uygulanır.

Her karede histogram eşitleme YAPILMAZ: global eşitleme aynı zemini farklı karelerde (görüş alanına giren
içeriğe göre) farklı dönüştürür ve eşleşmeyi bozar. Normalize korelasyon (TM_CCOEFF_NORMED) doğrusal
parlaklık/kontrast farklarını zaten tolere eder; gama yalnızca karanlıkta sıkışan ayrıntıyı açmak içindir.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# --- Parametreler (eşikler yalnızca ayar rotasında ayarlanır) ---
WORK_SIZE = (320, 240)        # (genişlik, yükseklik)
GAUSS_KSIZE = 5               # hafif Gauss: 5x5 çekirdek
GAUSS_SIGMA = 1.0
DARK_MEAN = 70.0              # ortalama parlaklık bunun altındaysa kare "karanlık"
LOW_CONTRAST_RANGE = 60.0     # %2-%98 yüzdelikleri arası fark bunun altındaysa "düşük kontrast"
TARGET_MEAN = 115.0           # gama ile ortalama parlaklığın taşınacağı hedef
GAMMA_MIN, GAMMA_MAX = 0.35, 2.5


@dataclass
class Preprocessed:
    image: np.ndarray          # 240x320 uint8, eşleştirmeye hazır gri kare
    mean: float                # histogramdan ortalama parlaklık (gama öncesi)
    p_low: float               # %2 yüzdelik
    p_high: float              # %98 yüzdelik
    dark: bool
    low_contrast: bool
    gamma: float | None        # uygulanan gama; uygulanmadıysa None


def to_small_gray(bgr: np.ndarray) -> np.ndarray:
    """Adım 1-2: gri ton ve 320x240'a küçültme (alan ortalamalı, örtüşme bozulması olmadan)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.resize(gray, WORK_SIZE, interpolation=cv2.INTER_AREA)


def histogram_stats(gray: np.ndarray):
    """Adım 4: 256 kutulu histogramdan ortalama ve %2/%98 yüzdelikleri."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    n = hist.sum()
    levels = np.arange(256, dtype=np.float64)
    mean = float((hist * levels).sum() / n)
    cdf = np.cumsum(hist) / n
    p_low = float(np.searchsorted(cdf, 0.02))
    p_high = float(np.searchsorted(cdf, 0.98))
    return mean, p_low, p_high


def gamma_for(mean: float) -> float:
    """Ortalama parlaklığı TARGET_MEAN'e taşıyan gama: 255*(m/255)^g = hedef  =>  g = ln(h/255)/ln(m/255)."""
    m = min(max(mean, 1.0), 254.0) / 255.0
    g = np.log(TARGET_MEAN / 255.0) / np.log(m)
    return float(np.clip(g, GAMMA_MIN, GAMMA_MAX))


def apply_gamma(gray: np.ndarray, g: float) -> np.ndarray:
    """Adım 5: yoğunluk dönüşümü s = 255 * (r/255)^g, 256 girişli arama tablosuyla (LUT)."""
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def preprocess(bgr: np.ndarray) -> Preprocessed:
    """Tam ön işleme hattı. Girdi: 480x640x3 BGR kare. Çıktı: 240x320 gri kare + histogram kararı."""
    small = to_small_gray(bgr)
    blurred = cv2.GaussianBlur(small, (GAUSS_KSIZE, GAUSS_KSIZE), GAUSS_SIGMA)
    mean, p_low, p_high = histogram_stats(blurred)
    dark = mean < DARK_MEAN
    low_contrast = (p_high - p_low) < LOW_CONTRAST_RANGE
    g = None
    out = blurred
    if dark or low_contrast:
        g = gamma_for(mean)
        out = apply_gamma(blurred, g)
    return Preprocessed(out, mean, p_low, p_high, dark, low_contrast, g)
