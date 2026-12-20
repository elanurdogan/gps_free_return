"""homing.py - Dönüş mantığı (H3).

Gidişte kaydedilen kırıntı zinciri ters sırayla izlenir. Sistem konum, hız ya da yol tahmini yapmaz: her karede
yalnızca hedef kırıntının görüntüdeki yerine bakar ve görüntü merkezinden kırıntıya bir YÖN OKU üretir.
Kamera gövdeye sabit olduğundan ok, gövdeye göre gidilecek yönü doğrudan verir.

Aşamalar
  1) Yatay takip (30 m): hedef = son kaydedilen kırıntı. Ok, kırıntının bulunduğu yerden gidişte KAYDEDİLDİĞİ
     görüntü konumuna doğrudur; kırıntı kayıt yerine (ARRIVE_PX) gelince İHA kırıntının kaydedildiği noktadadır
     ve bir öncekine geçilir. (K0'da bu nokta evin üstüdür.)
     Zincir kuralı sayesinde bir kırıntının üstündeyken bir öncekisi görüntüdedir.
  2) Alçalma: K0'a (evin üstündeki 30 m kırıntısı) ulaşınca dikey zincir izlenir. Kırıntı merkezi pencere içindeyken
     her karede hem alçalınır hem okla ortalanır; kırıntı merkezden uzaklaşırsa alçalma durur, önce ortalanır.
     En iyi eşleşen ölçek ~1,2'ye çıkınca (kırıntı büyüdü = alçalındı) bir alttaki dikey kırıntıya geçilir.
  3) Varış: 5 m'deki V0, ölçek >= 1,0 iken son 15 karenin her birinde güvenilir bulunur ve bu karelerdeki okların
     ortalaması ±ARRIVE_HOME_PX içindeyse "eve ulaşıldı" (rüzgârın rastgele itmeleri ortalamada birbirini götürür).

Belirsizlik ve kayıp kuralı ("emin değilse hareket etmez")
  * Eşleşme güvenilmezse (puan düşük ya da iki tepe yakın) o karede hareket komutu verilmez: "güvenilmez".
  * 3 ardışık güvenilmez kareden sonra üç adımlı kayıp kuralı:
      1. Geniş arama: hedef kırıntı daha geniş açı (±30°) ve ölçek (0,7-1,3) aralığında aranır.
      2. Az önce ulaşılan kırıntıya ortalanma: bulunamazsa son ulaşılan kırıntıya dönülüp üstüne ortalanılır
         (rüzgârla kaymış olabilir), sonra hedef yeniden aranır.
      3. Yerinde bekleme ve "kayıp" bildirimi: hiçbir şey bulunamazsa hareket komutu verilmez; LOST_WAIT_FRAMES kare
         boyunca her karede hedef ve son ulaşılan kırıntı geniş aramayla aranmaya devam eder. Biri bulunursa dönüş
         sürer; bulunmazsa "kayıp" kesinleşir ve dönüş biter (sonrası uçuş kontrolcüsünün failsafe'idir).

Çıktı (Decision): durum, hedef kırıntı adı, eşleşme (kutu, puan), yön oku (piksel), adım oranı (0-1), alçal komutu.
Adım oranı metre değildir: run_return.py bunu en büyük adım boyuyla çarpar (uçuş kontrolcüsünün işi).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import crumbs as cr
import matcher as mt

# --- Parametreler (ayar rotasında ayarlanır) ---
ARRIVE_PX = 6            # yatay takipte kırıntı merkeze bu kadar yaklaşınca ulaşıldı (30 m'de ~1 m)
FULL_STEP_PX = 20        # ok bu kadar ya da daha uzunsa tam adım; kısaysa orantılı küçük adım
BAD_FRAMES = 3           # bu kadar ardışık güvenilmez kareden sonra kayıp kuralı
LOST_WAIT_FRAMES = 45    # 3. adımda bekleme süresi (15 Hz'de 3 s)
DESCEND_SWITCH_SCALE = 1.2   # alçalırken kırıntı bu ölçeğe büyüyünce bir alttakine geç
ARRIVE_HOME_PX = 4       # 5 m'de V0'ın kayıt yerine ortalama uzaklığı en çok bu kadar (~10 cm)
ARRIVE_HOME_FRAMES = 15  # ... son 15 karenin (15 Hz'de 1 s) ortalamasında; her karede güvenilir bulunmalı


@dataclass
class Decision:
    status: str                    # bulundu / güvenilmez / kayıp / alçalıyor / eve ulaşıldı
    target: str                    # hedef kırıntının adı (K12, K0, V3 ...)
    match: mt.MatchResult | None   # hedefin (ya da ortalanılan kırıntının) bu karedeki eşleşmesi
    arrow: tuple[float, float]     # görüntü merkezinden kırıntıya ok (320x240 piksel); (0, 0) = hareket yok
    step: float                    # adım oranı 0-1 (0 = hareket komutu yok)
    descend: bool                  # bu karede alçal
    note: str                      # açıklama (kayıt ve ekran için)
    done: bool = False             # dönüş bitti (eve ulaşıldı ya da kayıp kesinleşti)
    phase: str = ""
    event: str = ""                # "K0": K0'a ulaşıldı (değerlendirme bu anda 30 m hatasını ölçer)


def _arrow(r: mt.MatchResult, c: cr.Crumb):
    """Yön oku: kırıntının bu karede bulunduğu yer - gidişte kaydedildiği görüntü konumu.

    Kırıntı kaydedildiği yere gelince İHA, kırıntının kaydedildiği noktadadır (K0'da: evin üstü).
    Farklı irtifada (alçalma) ve küçük burun dönmesinde kayıt konumunun merkezden uzaklığı, bulunan ölçek ve
    açıyla birlikte dönüp ölçeklenir. Hepsi görüntü pikselidir; metreye çevrilmez."""
    u, v = c.cx - cr.W / 2, c.cy - cr.H / 2
    a = math.radians(r.angle)
    tx = cr.W / 2 + r.scale * (u * math.cos(a) + v * math.sin(a))
    ty = cr.H / 2 + r.scale * (-u * math.sin(a) + v * math.cos(a))
    return r.x - tx, r.y - ty


class Homing:
    def __init__(self, chain: cr.CrumbChain):
        self.ch = chain
        self.top = chain.n_vertical - 1            # K0'ın zincirdeki sırası
        self.target = len(chain) - 1               # dönüşte ilk hedef: son kaydedilen kırıntı
        self.last_reached: int | None = None       # az önce ulaşılan kırıntı
        self.phase = "yatay" if self.target > self.top else "alçalma"
        self.bad = 0
        self.lost_step = 0                         # 0: normal, 2: son kırıntıya ortalanma, 3: bekleme
        self.lost_wait = 0
        self.home_ok = 0
        self.home_hist: list[tuple[float, float]] = []   # V0'ın son karelerdeki oku (varış ortalaması için)
        self.done = False
        for c in chain.crumbs:                     # şablon bankaları dönüş başlamadan bir kez üretilir
            c.bank()
            if c.kind == "dikey":
                c.vertical_bank()

    # ------------------------------------------------------------ yardımcılar
    def label(self, i):
        return self.ch.label(self.ch[i])

    def _level(self, i):
        """Dikey zincirde K0'a göre irtifa oranı (~0,83^seviye). Adım oranını alçakta küçültmek için;
        piksel->metre dönüşümü değildir, yalnızca zincirdeki sıradan gelir."""
        if self.phase != "alçalma":
            return 1.0
        return cr.VERT_SCALE_TRIGGER ** (self.top - i)

    def _step(self, r, i):
        dx, dy = _arrow(r, self.ch[i])
        d = math.hypot(dx, dy)
        return min(1.0, d / FULL_STEP_PX) * self._level(i)

    def _wide(self, i):
        c = self.ch[i]
        if c._wbank is None:
            c._wbank = mt.build_bank(c.source, cr.SIZE, angles=mt.WIDE_ANGLES, scales=mt.WIDE_SCALES)
        return c._wbank

    def _move_to(self, r, i, status, note, descend=False):
        return Decision(status, self.label(i), r, _arrow(r, self.ch[i]), self._step(r, i), descend, note,
                        phase=self.phase)

    def _hold(self, status, note, r=None, i=None, done=False):
        return Decision(status, self.label(self.target if i is None else i), r, (0.0, 0.0), 0.0, False, note,
                        done, self.phase)

    # ------------------------------------------------------------ ana döngü
    def update(self, img) -> Decision:
        if self.done:
            return self._hold("eve ulaşıldı" if self.home_ok else "kayıp", "bitti", done=True)
        if self.lost_step:
            return self._lost(img)
        r = mt.match(img, self.ch[self.target].bank())
        if not r.reliable:
            self.bad += 1
            self.home_hist.clear()
            if self.bad >= BAD_FRAMES:
                return self._lost(img, start=True)
            return self._hold("güvenilmez", f"puan {r.score:.2f}, fark {r.margin:.2f}: hareket yok "
                              f"({self.bad}/{BAD_FRAMES})", r)
        self.bad = 0
        return self._tracked(img, r)

    def _tracked(self, img, r):
        """Hedef güvenilir bulundu: aşamaya göre ok / geçiş / alçalma."""
        dx, dy = _arrow(r, self.ch[self.target])
        d = math.hypot(dx, dy)
        t = self.target
        if self.phase == "yatay":
            if d > ARRIVE_PX:
                return self._move_to(r, t, "bulundu", f"{self.label(t)}: {d:.0f} px")
            self.last_reached = t
            if t == self.top:                  # K0'a (evin üstü, 30 m) ulaşıldı -> alçalma başlar
                self.phase = "alçalma"
                return Decision("bulundu", "K0", r, (dx, dy), 0.0, False,
                                "K0'a ulaşıldı: alçalma başlıyor", phase=self.phase, event="K0")
            self.target = t - 1
            return Decision("bulundu", self.label(t), r, (dx, dy), 0.0, False,
                            f"{self.label(t)} kayıt yerine geldi -> sıradaki {self.label(self.target)}", phase=self.phase)
        # --- alçalma ---
        if t == 0:                                     # V0: 5 m'ye in ve ortalan
            rv = mt.match(img, self.ch[0].vertical_bank())
            at5 = rv.reliable and rv.scale >= 1.0 - 1e-6
            if at5:
                self.home_hist.append((dx, dy))
                self.home_hist = self.home_hist[-ARRIVE_HOME_FRAMES:]
            else:
                self.home_hist.clear()
            if len(self.home_hist) == ARRIVE_HOME_FRAMES:
                mx = sum(p[0] for p in self.home_hist) / ARRIVE_HOME_FRAMES
                my = sum(p[1] for p in self.home_hist) / ARRIVE_HOME_FRAMES
                if math.hypot(mx, my) <= ARRIVE_HOME_PX:
                    self.done, self.home_ok = True, 1
                    return Decision("eve ulaşıldı", "V0", r, (dx, dy), 0.0, False,
                                    f"V0 son {ARRIVE_HOME_FRAMES} karenin ortalamasında kayıt yerinde "
                                    f"({math.hypot(mx, my):.1f} px), ölçek {rv.scale:.2f}", True, self.phase, event="ev")
            return self._move_to(r, t, "alçalıyor", f"V0: {d:.0f} px, ölçek {rv.scale:.2f}",
                                 descend=(not at5) and d <= cr.R)
        if r.scale >= DESCEND_SWITCH_SCALE - 1e-6 and d <= cr.R:
            self.last_reached = t
            self.target = t - 1
            return Decision("alçalıyor", self.label(t), r, (dx, dy), 0.0, False,
                            f"{self.label(t)} ölçek {r.scale:.1f} -> sıradaki {self.label(self.target)}",
                            phase=self.phase)
        return self._move_to(r, t, "alçalıyor", f"{self.label(t)}: {d:.0f} px, ölçek {r.scale:.1f}",
                             descend=d <= cr.R)

    def _lost(self, img, start=False):
        t = self.target
        # 1) geniş arama (her kayıp karesinde önce hedef geniş aramayla denenir)
        rw = mt.match(img, self._wide(t))
        if rw.reliable:
            self.bad, self.lost_step, self.lost_wait = 0, 0, 0
            dec = self._tracked(img, rw)
            dec.note = "geniş arama buldu: " + dec.note
            return dec
        j = self.last_reached
        rl = mt.match(img, self._wide(j)) if j is not None else None
        off = rl is not None and rl.reliable and math.hypot(*_arrow(rl, self.ch[j])) > ARRIVE_PX
        # 2) az önce ulaşılan kırıntıya ortalanma
        if self.lost_step != 3:
            if off:
                self.lost_step = 2
                return self._move_to(rl, j, "güvenilmez",
                                     f"kayıp kuralı 2: {self.label(t)} yok, {self.label(j)} kırıntısına ortalanıyor")
            self.lost_step, self.lost_wait = 3, 0      # ortalandı (ya da son kırıntı da görünmüyor) -> 3. adım
        # 3) yerinde bekleme ve kayıp bildirimi: sayaç yalnızca hedef bulunursa sıfırlanır
        self.lost_wait += 1
        if self.lost_wait >= LOST_WAIT_FRAMES:
            self.done = True
            return self._hold("kayıp", f"{LOST_WAIT_FRAMES} kare boyunca bulunamadı: KAYIP kesinleşti", rw, done=True)
        if off:                                        # rüzgâr kaydırdı, son kırıntı görünüyor: üstünde kal
            dec = self._move_to(rl, j, "kayıp", f"kayıp kuralı 3: bekleniyor ({self.lost_wait}/{LOST_WAIT_FRAMES}); "
                                f"rüzgâra karşı {self.label(j)} üstünde kalınıyor")
            return dec
        return self._hold("kayıp", f"kayıp kuralı 3: bekleniyor, aranıyor ({self.lost_wait}/{LOST_WAIT_FRAMES})", rw)
