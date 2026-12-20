"""crumbs.py - Kırıntı seçimi ve kırıntı zinciri (H2).

Kırıntı: gidişte kameradan kesilip saklanan küçük, ayırt edici bir zemin parçası (48x48 piksel, 320x240 karede).
Dönüşte bu parçalar ters sırayla aranır (matcher.py, homing.py).

1) Kırıntı seçimi (select_crumb)
   * Ön işlenmiş karede Canny kenar haritası çıkarılır.
   * Görüntünün MERKEZİ PENCERESİNDEKİ (merkezden en çok R piksel uzakta) her aday nokta için, o noktayı ortalayan
     48x48 kutudaki kenar yoğunluğu (kenar pikseli oranı) hesaplanır; en yüksek olan seçilir.
   * Kenar yoğunluğu MIN_EDGE_DENSITY'nin altındaysa bölge "düz" sayılır ve kırıntı alınmaz (çim, düz alan):
     orada eşleştirme güvenilmez olurdu.
   * Ayırt edicilik: aday, kendi karesinde aranır; matcher'daki iki tepe kontrolünün aynısıyla ikinci tepe
     yüksekse (çit, yol çizgisi gibi kendini tekrar eden yapı) reddedilir, sıradaki aday denenir.
   * Kırıntı, dönmüş/ölçeklenmiş şablon üretmek için 96x96'lık kaynak parçayla birlikte saklanır.

2) Yatay zincir (HorizontalRecorder) - rota boyunca 30 m'de
   * Her karede SON kırıntı matcher ile aranır. Kırıntı görüntü merkezinden TRIGGER_PX kadar uzaklaştığında
     merkezi pencereden yeni kırıntı alınır. Karar tamamen görüntüden verilir: konum, hız ya da yol tahmini yoktur.
   * Zincir kuralı: TRIGGER_PX + R + SIZE/2 < görüntünün yarı boyu (320x240'ta kısa kenarın yarısı = 120).
     Böylece dönüşte bir kırıntının üstüne gelindiğinde bir önceki kırıntı, hangi yönde olursa olsun,
     görüntünün içinde kalır.
   * Tetik geldiğinde merkezi pencere düzse beklenir; bu arada son kırıntı MAX_LINK_PX'i (72 px) geçerse zincir
     kuralı bozulmuş olur ve yeni kırıntı "zincir koptu" diye işaretlenir.
   * Son kırıntı tetikten önce kaybolursa (güvenilmez) hemen yeni kırıntı alınır ve "zincir koptu" işaretlenir;
     dönüşte bu noktada kayıp kuralı devreye girer.

3) Dikey zincir (VerticalRecorder) - evde 5 m'den 30 m'ye tırmanırken
   * 5 m'de ilk kırıntı alınır. Tırmanırken son kırıntı küçülür; ölçeği ~0,83'e inince yeni kırıntı alınır.
   * Tırmanışta burun yönü sabit olduğundan yalnızca 0 derece ve ince ölçek adımları (0,80-1,00) kullanılır.
   * Dönüşte tersi: alçalırken kırıntı ~1,2 kat büyüyünce bir alttakine geçilir (homing.py).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

import matcher as mt

# --- Parametreler (320x240 ön işlenmiş karede, piksel) ---
W, H = 320, 240
SIZE = 48                    # kırıntı kenarı (30 m'de ~7,5 m zemin)
SOURCE = 96                  # döndürme/ölçekleme için saklanan kaynak parça kenarı
R = 24                       # merkezi pencere yarıçapı (kırıntı merkezi en çok bu kadar uzakta olabilir)
TRIGGER_PX = 60              # yatay tetik uzaklığı (30 m'de ~9,4 m)
CANNY_LOW, CANNY_HIGH = 15, 45      # ayar rotasında ölçüldü: 40/120 alçak irtifada ve tarlada kenar bulamıyordu
MIN_EDGE_DENSITY = 0.04      # 48x48 kutuda kenar pikseli oranı bunun altındaysa bölge düz -> reddet
MIN_SELF_MARGIN = 0.15      # aday kendi karesinde: 1 - ikinci tepe bunun altındaysa ayırt edici değil
MAX_CANDIDATES = 12          # en çok bu kadar aday denenir
CAND_SPACING = 8             # denenen adaylar arasında en az bu kadar piksel
VERT_SCALE_TRIGGER = 0.83    # dikey zincir: son kırıntı bu ölçeğe küçülünce yeni kırıntı
VERT_SCALES = (0.80, 0.83, 0.86, 0.90, 0.95, 1.00)

MAX_LINK_PX = min(W, H) // 2 - R - SIZE // 2   # = 72: zincir kuralının izin verdiği en büyük kırıntı aralığı
assert TRIGGER_PX < MAX_LINK_PX, "zincir kuralı sağlanmıyor"
assert SOURCE // 2 + R <= H // 2, "kaynak parça merkezi pencereden kesilirken görüntüden taşar"
_yy, _xx = np.mgrid[0:H, 0:W]
_WINDOW_POINTS = [(int(x), int(y)) for y, x in zip(*np.nonzero((_xx - W // 2) ** 2 + (_yy - H // 2) ** 2 <= R * R))]


@dataclass
class Candidate:
    cx: int
    cy: int
    density: float           # seçilen kutunun kenar yoğunluğu
    edges: np.ndarray        # Canny kenar haritası (çizim için)


@dataclass
class Crumb:
    idx: int                 # zincirdeki sıra (0 = 5 m'deki ev kırıntısı)
    kind: str                # "dikey" ya da "yatay"
    source: np.ndarray       # SOURCE x SOURCE kaynak parça
    density: float
    frame_no: int            # kaydedildiği kare (yalnızca kayıt/şekil için)
    cx: int                  # kaydedildiği karedeki merkez (yalnızca kayıt/şekil için)
    cy: int
    broken_before: bool = False   # bu kırıntıdan önce zincir koptu mu
    note_top: bool = False        # dikey zincirin tepesi (K0)
    _bank: list | None = field(default=None, repr=False)
    _vbank: list | None = field(default=None, repr=False)
    _wbank: list | None = field(default=None, repr=False)     # kayıp kuralı: geniş arama bankası

    @property
    def patch(self) -> np.ndarray:
        c, h = SOURCE // 2, SIZE // 2
        return self.source[c - h:c + h, c - h:c + h]

    def bank(self) -> list:
        """7 açı x 5 ölçek şablon bankası (bir kez üretilir)."""
        if self._bank is None:
            self._bank = mt.build_bank(self.source, SIZE)
        return self._bank

    def vertical_bank(self) -> list:
        """Dikey zincir takibi için yalnızca 0 derece, ince ölçek adımları."""
        if self._vbank is None:
            self._vbank = mt.build_bank(self.source, SIZE, angles=(0,), scales=VERT_SCALES)
        return self._vbank


def edge_map(img: np.ndarray) -> np.ndarray:
    return cv2.Canny(img, CANNY_LOW, CANNY_HIGH)


def select_crumb(img: np.ndarray) -> Candidate | None:
    """Merkezi pencerede kenar yoğunluğu yüksek ve AYIRT EDİCİ SIZE x SIZE bölge. Düzse ya da hiçbiri
    ayırt edici değilse None.

    Adaylar kenar yoğunluğuna göre sıralanır; her aday kendi karesinde aranır (iki tepe kontrolü, matcher ile
    aynı mantık): bastırma sonrası ikinci tepe ile fark MIN_SELF_MARGIN'den küçükse aday reddedilir
    (çit, yol çizgisi gibi kendini tekrar eden yapılar). Kabul edilen ilk aday kırıntı olur.
    """
    edges = edge_map(img)
    # her pikselde, onu ortalayan SIZE x SIZE kutudaki kenar oranı (kutu filtresi = integral görüntü)
    dens = cv2.boxFilter((edges > 0).astype(np.float32), -1, (SIZE, SIZE), normalize=True,
                         borderType=cv2.BORDER_CONSTANT)
    cands = [(float(dens[y, x]), x, y) for (x, y) in _WINDOW_POINTS]
    cands.sort(reverse=True)
    if cands[0][0] < MIN_EDGE_DENSITY:
        return None
    tried = []
    for d, x, y in cands:
        if d < MIN_EDGE_DENSITY or len(tried) >= MAX_CANDIDATES:
            break
        if any(abs(x - px) < CAND_SPACING and abs(y - py) < CAND_SPACING for px, py in tried):
            continue          # komşu noktalar neredeyse aynı parça: aralıklı dene
        tried.append((x, y))
        if self_margin(img, x, y) >= MIN_SELF_MARGIN:
            return Candidate(int(x), int(y), d, edges)
    return None


def self_margin(img: np.ndarray, x: int, y: int) -> float:
    """Aday parçayı kendi karesinde arar: 1 - (tepe çevresi bastırıldıktan sonraki ikinci tepe)."""
    h = SIZE // 2
    patch = img[y - h:y + h, x - h:x + h]
    res = cv2.matchTemplate(img, patch, cv2.TM_CCOEFF_NORMED)
    rad = int(SIZE * mt.SUPPRESS_FRAC)
    lx, ly = x - h, y - h
    res[max(0, ly - rad):ly + rad + 1, max(0, lx - rad):lx + rad + 1] = -1.0
    return 1.0 - float(res.max())


def cut_source(img: np.ndarray, cx: int, cy: int) -> np.ndarray:
    h = SOURCE // 2
    return img[cy - h:cy + h, cx - h:cx + h].copy()


class CrumbChain:
    """Gidişte kaydedilen kırıntı listesi (0 = evdeki 5 m kırıntısı ... son = rotanın sonu)."""

    def __init__(self):
        self.crumbs: list[Crumb] = []
        self.n_vertical = 0          # ilk n_vertical kırıntı dikey zincirdir; sonuncusu K0 (30 m, ev üstü)

    def add(self, img, cand: Candidate, kind: str, frame_no: int, broken_before=False) -> Crumb:
        c = Crumb(len(self.crumbs), kind, cut_source(img, cand.cx, cand.cy), cand.density, frame_no,
                  cand.cx, cand.cy, broken_before)
        self.crumbs.append(c)
        if kind == "dikey":
            self.n_vertical += 1
        return c

    def label(self, c: "Crumb") -> str:
        """Formdaki adlandırma: dikey zincir V0 (5 m), V1, ...; evin üstündeki 30 m kırıntısı K0;
        rota boyunca K1, K2, ... (K0 dikey zincirin tepesidir)."""
        if c.kind == "dikey":
            return "K0" if c.note_top else f"V{c.idx}"
        return f"K{c.idx - self.n_vertical + 1}"

    def __len__(self):
        return len(self.crumbs)

    def __getitem__(self, i):
        return self.crumbs[i]

    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(os.path.join(folder, "crumbs.npz"),
                            sources=np.stack([c.source for c in self.crumbs]))
        meta = {"n_vertical": self.n_vertical, "size": SIZE, "source": SOURCE,
                "crumbs": [{"idx": c.idx, "kind": c.kind, "density": round(c.density, 4), "frame_no": c.frame_no,
                            "cx": c.cx, "cy": c.cy, "broken_before": c.broken_before, "top": c.note_top} for c in self.crumbs]}
        with open(os.path.join(folder, "crumbs.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, folder: str) -> "CrumbChain":
        ch = cls()
        meta = json.load(open(os.path.join(folder, "crumbs.json"), encoding="utf-8"))
        src = np.load(os.path.join(folder, "crumbs.npz"))["sources"]
        for m, s in zip(meta["crumbs"], src):
            ch.crumbs.append(Crumb(m["idx"], m["kind"], s, m["density"], m["frame_no"], m["cx"], m["cy"],
                                   m["broken_before"], m.get("top", False)))
        ch.n_vertical = meta["n_vertical"]
        return ch


@dataclass
class RecorderEvent:
    recorded: Crumb | None     # bu karede kaydedilen kırıntı
    last_match: mt.MatchResult | None   # son kırıntının bu karedeki eşleşmesi
    note: str                  # durum açıklaması


class VerticalRecorder:
    """Evde 5 m'den 30 m'ye tırmanırken dikey kırıntı zinciri."""

    def __init__(self, chain: CrumbChain):
        self.chain = chain

    def update(self, img, frame_no: int, force: bool = False) -> RecorderEvent:
        """force=True: tırmanış bitti (30 m), K0 kırıntısını her durumda al."""
        if len(self.chain) == 0 or force:
            cand = select_crumb(img)
            if cand is None:
                return RecorderEvent(None, None, "uygun kırıntı yok: dikey kırıntı alınamadı")
            c = self.chain.add(img, cand, "dikey", frame_no)
            c.note_top = force
            return RecorderEvent(c, None, "K0 (30 m) kırıntısı" if force else "ilk (5 m) kırıntı")
        last = self.chain[-1]
        r = mt.match(img, last.vertical_bank())
        if not r.reliable:
            cand = select_crumb(img)
            if cand is None:
                return RecorderEvent(None, r, "son kırıntı kayboldu ve uygun kırıntı yok")
            c = self.chain.add(img, cand, "dikey", frame_no, broken_before=True)
            return RecorderEvent(c, r, "son kırıntı kayboldu: zincir koptu, yeni kırıntı")
        if r.scale <= VERT_SCALE_TRIGGER:
            cand = select_crumb(img)
            if cand is None:
                return RecorderEvent(None, r, f"ölçek {r.scale:.2f}: uygun kırıntı yok, bekleniyor")
            c = self.chain.add(img, cand, "dikey", frame_no)
            return RecorderEvent(c, r, f"ölçek {r.scale:.2f} <= {VERT_SCALE_TRIGGER}: yeni dikey kırıntı")
        return RecorderEvent(None, r, f"ölçek {r.scale:.2f}")


class HorizontalRecorder:
    """30 m'de rota boyunca yatay kırıntı zinciri. Zincirin ilk elemanı K0 (dikey zincirin tepesi) olmalı."""

    def __init__(self, chain: CrumbChain):
        self.chain = chain

    def update(self, img, frame_no: int) -> RecorderEvent:
        last = self.chain[-1]
        r = mt.match(img, last.bank())
        if r.reliable:
            dist = float(np.hypot(r.x - W / 2, r.y - H / 2))
            if dist < TRIGGER_PX:
                return RecorderEvent(None, r, f"son kırıntı merkezden {dist:.0f} px")
            cand = select_crumb(img)
            if cand is None:
                return RecorderEvent(None, r, f"tetik ({dist:.0f} px) ama uygun kırıntı yok: bekleniyor")
            broken = dist > MAX_LINK_PX
            c = self.chain.add(img, cand, "yatay", frame_no, broken_before=broken)
            return RecorderEvent(c, r, f"tetik: son kırıntı {dist:.0f} px uzakta -> yeni kırıntı"
                                 + (f" (> {MAX_LINK_PX} px: zincir koptu)" if broken else ""))
        cand = select_crumb(img)
        if cand is None:
            return RecorderEvent(None, r, "son kırıntı kayboldu ve uygun kırıntı yok (düz ya da tekrarlı): zincir kopuk")
        c = self.chain.add(img, cand, "yatay", frame_no, broken_before=True)
        return RecorderEvent(c, r, "son kırıntı kayboldu: zincir koptu, yeni kırıntı")
