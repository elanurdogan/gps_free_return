# gps_free_return

**Uydu Konumlama Olmadan Döner Kanatlı İnsansız Hava Araçlarının Görsel Kırıntılarla Kalkış Noktasına Dönüşü**

YZM209 Sayısal Görüntü İşleme dersi (Samsun Üniversitesi, 2026-2027 Güz) bireysel projesi.

## Proje özeti

GPS kullanılamadığında döner kanatlı bir İHA'nın **yalnızca aşağı bakan kamerasının görüntüleriyle** gittiği yoldan
kalkış noktasına dönmesi ve 5 m'ye kadar alçalması. GPS, harita, işaret ve eğitim kullanılmaz.

* **Gidiş:** Görüntü merkezine yakın bölgeden ayırt edici küçük parçalar ("kırıntı") kesilip kaydedilir.
* **Dönüş:** Kırıntılar ters sırayla aranır. Kırıntı, gidişte kaydedildiği görüntü konumuna getirildiğinde İHA yine
  kırıntının kaydedildiği yerin üstündedir.
  Koordinat, hız ya da yükseklik hesaplanmaz; her karede yalnızca "aradığım parça bu karenin neresinde?" sorusu cevaplanır.
* **Burun dönmez:** Kamera gövdeye sabit olduğu için görüntüdeki yön oku doğrudan gövdeye göre gidilecek yönü verir.

Görüntü işleme hattı yalnızca derste işlenen yöntemleri kullanır: gri ton, küçültme, Gauss filtresi, histogram analizi ve
koşullu gama, Canny ile kırıntı seçimi, `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) ile 7 açı x 5 ölçek arama,
iki tepe karşılaştırmasıyla belirsizlik kontrolü.

## Kullanım senaryosu

Deprem gibi bir afetten sonra döner kanatlı bir İHA, hasar tespiti için yerleşim alanı ve yollar üzerinde önceden
planlanmış bir keşif uçuşu yapar. Görev sırasında GPS sinyali karıştırılır ya da kesilir. İHA görevi bırakır ve
gittiği yoldan, yalnızca aşağı bakan kamerasıyla, operatörün bulunduğu kalkış noktasına döner ve 5 m'ye alçalır.
Ayırt edici özelliği olmayan bir alanın (ör. düz çim) üstündeyse yanlış yere gitmez; yerinde bekler ve "kayıp" bildirir.

**Neden gerekli?** Bugün yaygın uçuş yazılımlarında GPS ya da konum kestirimi kaybedildiğinde İHA çoğunlukla bulunduğu
yere iner (failsafe iniş) ya da rüzgârla sürüklenir; araç bilinmeyen, belki ulaşılamayan bir yere iner ya da kaybolur.
Bu proje bunun yerine İHA'nın gittiği yoldan, yalnızca görüntüyle kalkış noktasına dönmesini hedefler.

**Varsayımlar:**
* GPS kaybını algılamak bu projenin işi değildir; kayıp uçuş kontrolcüsü tarafından bildirilmiş kabul edilir
  (simülasyonda bu olayı script verir).
* Görev boyunca burun yönü sabit tutulur. Döner kanatlı İHA her yöne burnunu çevirmeden gidebildiği için bu mümkündür;
  böylece kırıntılar dönüşte de kayıt edildikleri açıyla görünür.

Bu proje yalnızca dönüşün görüntü işlemesini kapsar. Hasar tespitinin kendisi (görüntülerin incelenmesi) kapsam dışıdır.

## Simülasyon düzeneği

* Ortam: **Gazebo Harmonic** (gz-sim 8). PX4/ArduPilot kullanılmaz; konu uçuş kontrolü değil görüntü işlemedir.
* Python scripti yalnızca **uçuş kontrolcüsünün yerine** geçer ve modeli `set_pose` servisiyle küçük adımlarla taşır.
  * Gidişte önceden belirlenmiş rotayı izler; görüntü sistemi bu sırada yalnızca kırıntı kaydeder.
  * Dönüşte rotayı bilmez ve modelin konumunu okumaz; her karede yalnızca görüntü sisteminin yön okuna göre adım atar.
* Simülatörün gerçek konumu **hiçbir zaman** görüntü işleme koduna girdi olmaz; yalnızca `evaluate.py` başarı ölçümünde kullanır.

### Test dünyası (`worlds/test_world.sdf`)

| Öğe | Değer |
|---|---|
| Zemin | swisstopo SWISSIMAGE 10 cm ortofoto, 400 m x 400 m düz zemine albedo dokusu olarak kaplı (4000 x 4000 piksel, 1 piksel = 10 cm) |
| Bölge | Ferenbalm (Bern kantonu, İsviçre); LV95 E 2582450–2582850, N 1198600–1199000; merkez ≈ 46.94006° K, 7.21077° D |
| Koordinatlar | x = doğu, y = kuzey (m); dünya merkezi (0, 0) = kesitin merkezi |
| 3B modeller | 4 bina (House 1: 7,69 m, House 2: 7,23 m; hepsi ≤ 8 m), 5 araç, 5 ağaç; Gazebo Fuel, CC0 |
| Düz çim bölgesi | 60 m x 60 m, merkez (−40, 100); tek tip, neredeyse ayrıntısız yeşil doku (`media/flat_grass.png`) |
| Işık | `sun` adlı yönlü güneş ışığı (gölgeli) + sahne ortam ışığı 0,45 |
| Eklentiler | Physics, UserCommands, SceneBroadcaster, **Sensors (`gz-sim-sensors-system`, ogre2)** |

Modeller ortofotodaki gerçek binaların üstüne değil, boş tarla ve çayır alanlarına konmuştur.
Kaynaklar ve lisanslar: [`ATTRIBUTION.md`](ATTRIBUTION.md).

### Quadcopter modeli (`models/quad_down_cam/`)

* Gövde + dört kol + pervane diskleri; fizik ayrıntısı yok. Gövde linkinde `<gravity>false</gravity>`, çarpışma geometrisi
  yok; model yalnızca `set_pose` ile taşınır ve düşmez.
* Modelin gölgesi gerçekte olduğu gibi zemine düşer. Gölge görüntüde zeminle birlikte kaymadığı için kırıntı seçimini
  ve eşleştirmeyi etkileyebilir. Varsayılan güneşte (yükseklik ≈55°) gölge İHA'nın altından irtifanın ≈0,7 katı
  uzağa düşer (30 m'de ≈21 m). Bu uzaklık da piksel boyutu da irtifayla orantılı olduğu için gölge her irtifada
  karenin aynı yerinde, sol üstte (≈x=155, y=30 piksel) görünür; boyutu 30 m'de ≈10, 5 m'de ≈55 pikseldir.
  Merkezi pencerenin dışındadır. test_isik'teki alçak güneşte (≈30°) gölge karenin dışında kalır.
* **Aşağı bakan kamera:** 640 x 480, yatay görüş açısı 80° (1,396 rad), 15 Hz, RGB, konu `/quad/down_camera`.
  Görüntünün üstü gövdenin burnunu gösterir. Varsayılan burun yönü kuzeydir (yaw = 90°).
* 30 m'de zemin izi: hesap 50,35 m x 37,76 m (7,87 cm/piksel); Gazebo karesinde ortofotoyla ölçülen 50,24 m (7,85 cm/piksel).

### Yalnızca şekil için genel görünüm kamerası

Dünyada `overview_camera_figure_only` adlı, 350 m'den aşağı bakan ikinci bir kamera vardır (konu
`/figure_only/overview_camera`). **Bu kamera yalnızca rapor şekli (Şekil 1) için kullanılır. Projedeki aşağı bakan
kamera ve görüntü işleme kodu bu kamerayı asla kullanmaz.** Abone olunmadığı sürece görüntü üretmez.

## Kurulum (Ubuntu 24.04 / WSL2)

```bash
# Gazebo Harmonic: https://gazebosim.org/docs/harmonic/install_ubuntu
sudo apt install gz-harmonic python3-gz-transport13 python3-gz-msgs10
gz sim --version            # Gazebo Sim, version 8.x

# Python paketleri (sanal ortam gz bağlantılarını görsün diye --system-site-packages)
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt
```

İlk çalıştırmada araç ve ağaç modelleri Gazebo Fuel'den indirilir (internet gerekir, sonra önbellekten yüklenir).

## Çalıştırma

```bash
bash tools/start_sim.sh              # grafik arayüzüyle
bash tools/start_sim.sh --headless   # arayüzsüz (yalnızca sunucu + kamera)

# başka bir terminalde:
python3 tools/test_camera.py         # Python'dan kamera konusuna abone olup tek kare alma testi
python3 sim_bridge.py                # modeli taşıma + kare kaydetme denemesi (data/bridge_test_*.png)
python3 tools/demo_motion.py         # ayar rotasının ilk bölümünde 30 m'de 1 m adımlarla ilerleyip kare kaydeder
python3 tools/make_evidence.py       # docs/evidence/ altındaki şekiller ve measurements.txt

# H2 - ön işleme, eşleştirme ve gidiş kaydı
python3 tools/test_preprocess.py     # koşullu gama testi (docs/evidence/h2_preprocess.png, h2_gamma_list.txt)
python3 tools/capture_variations.py  # burun -15..+15°, irtifa 25..37,5 m kareleri (Gazebo açık olmalı)
python3 tools/test_matcher.py        # elle seçilen kırıntının aranması (h2_matcher.png/.txt)
python3 tools/test_crumbs.py         # kırıntı seçimi, düz bölge reddi, dikey/yatay zincir (h2_crumbs_*)
python3 run_outbound.py --route ayar --show          # gidiş: dikey + yatay kırıntı zinciri -> data/runs/ayar/

# H3 - kapalı döngü dönüş
python3 run_return.py --run data/runs/ayar --seed 11 --show   # yalnızca yön okuyla dönüş, 5 m, görüntüsüz iniş
python3 tools/plot_run.py data/runs/ayar harita.png 11        # dönüş haritası (gerçek konum yalnızca şekil için)
python3 tools/make_broken_chain.py data/runs/ayar data/runs/ayar_kopuk 14 15 16   # kayıp kuralı testi için kopuk zincir
```

### Dönüş kuralları (`homing.py`)

| Durum | Ne zaman | Hareket |
|---|---|---|
| `bulundu` | Hedef kırıntı güvenilir bulundu (puan ≥ 0,85, iki tepe farkı ≥ 0,10) | Ok yönünde, oka orantılı adım (en çok 1 m) |
| `güvenilmez` | Puan düşük ya da iki tepe yakın | Hareket yok |
| `kayıp` | 3 ardışık güvenilmez kareden sonra: geniş arama (±30°, 0,7-1,3) → son ulaşılan kırıntıya ortalanma → 45 kare bekleme | Yalnızca son ulaşılan kırıntının üstünde kalmak için |
| `alçalıyor` | K0'a ulaşıldı; dikey zincir izleniyor, kırıntı ~1,2 kat büyüyünce bir alttakine geçilir | Ortalanırken irtifa x0,98 |
| `eve ulaşıldı` | V0 (5 m) son 15 karenin ortalamasında kayıt yerinde (±4 piksel) | Görüntüsüz dikey iniş |

Ok = kırıntının bu karede bulunduğu yer − gidişte kaydedildiği görüntü konumu (piksel; metreye çevrilmez).
Dönüşteki sapmalar (`run_return.py`): rüzgâr her karede ±0,3 m (birikir), burun ±2° ve irtifa ±0,3 m (birikmez).
Gerçek konum yalnızca `*_EVAL_ONLY` dosyalarına yazılır; görüntü işleme koduna girdi değildir.

## Depo yapısı

```
config/routes.yaml        ev noktası, 6 rota (ayar, 4 test, sınır), test_isik ışık ayarları, tohumlar
worlds/test_world.sdf     test dünyası
models/quad_down_cam/     aşağı bakan kameralı quadcopter
models/house_*_pbr/       Fuel House 1/2 (CC0), malzemesi Harmonic için PBR'ye çevrilmiş kopya
media/                    ortofoto dokusu, düz çim dokusu
sim_bridge.py             Gazebo ile TEK iletişim noktası (get_frame, set_pose, step_move, get_true_pose, save_frame, set_lighting)
preprocess.py             gri ton, 320x240, Gauss, histogram analizi, koşullu gama (H2)
matcher.py                TM_CCOEFF_NORMED, 7 açı x 5 ölçek, iki tepe belirsizlik kontrolü (H2)
crumbs.py                 Canny kenar yoğunluğuyla kırıntı seçimi, düz bölge reddi, dikey/yatay zincir (H2)
run_outbound.py           gidiş uçuşu ve kırıntı kaydı (H2)
homing.py                 dönüş mantığı: yön oku, alçalma, belirsizlik, kayıp kuralı (H3)
run_return.py             kapalı döngü dönüş, sapmalar, görüntüsüz son iniş (H3)
draw.py                   karelere kutu, ok, kırıntı adı, puan ve durum çizimi
evaluate.py               4. hafta
tools/                    start_sim.sh, test_*.py, capture_variations.py, plot_run.py, make_broken_chain.py,
                          demo_motion.py, make_evidence.py, fetch_orthophoto.py, make_light_variant.py
docs/evidence/            rapor şekilleri ve ölçümler
```

## `sim_bridge.py`

| Fonksiyon | Açıklama |
|---|---|
| `get_frame()` | Son kamera karesi, numpy BGR, 480 x 640 x 3 |
| `set_pose(x, y, z, yaw)` | `/world/test_world/set_pose/blocking` ile modeli taşır; ardından zaman damgası servis yanıtından sonra olan kareyi bekler (eski kare dönmez) |
| `step_move(dx, dy, dz, dyaw=0, frame="world"/"body")` | Komut edilen konuma göre küçük adım. Bu iç durum yalnızca hareketi uygulamak içindir; görüntü işleme koduna verilmez |
| `get_true_pose()` | Simülatörün gerçek konumu. **Yalnızca değerlendirme (`*_EVAL_ONLY` dosyaları, evaluate.py) içindir; görüntü işleme koduna girdi değildir.** |
| `save_frame(path)` | Son kareyi diske yazar |
| `set_lighting(sun_direction, diffuse, specular)` | Güneşin yönünü ve şiddetini çalışma sırasında değiştirir (`/world/test_world/light_config`) |

Doğrulama: `set_pose` sonrası dönen kare, 1 s sonra alınan kareyle piksel piksel aynıdır (ortalama fark 0,00);
1 m'lik bir adım ortalama ~70 ms sürer.

## Rotalar (`config/routes.yaml`)

Ev (K0): (24, −48), bina köşesi ve yol yakını; kalkış 5 m, seyir 30 m, burun kuzey.
Tüm dönüm noktaları |x|, |y| ≤ 175 m'dedir (400 m'lik dünyada 30 m'deki görüş alanı için 25 m pay).

| Rota | Amaç | Uzunluk |
|---|---|---|
| `ayar` | Eşik ayarı (yalnızca burada) | 257,8 m |
| `test_yerlesim` | Yerleşim alanı | 200,1 m |
| `test_yol` | Yol boyu | 197,1 m |
| `test_karisik` | Karışık alan | 257,6 m |
| `test_isik` | Dönüşten önce güneş açısı değişir, ortam ışığı azalır | 247,7 m |
| `sinir_cim` | Düz çimde biter; "kayıp" beklenir | 180,2 m |

## Işık ayarı (test_isik, 4. hafta)

* **Güneş yönü ve şiddeti** çalışma sırasında değiştirilir:
  `SimBridge().set_lighting(sun_direction=(0.75, -0.25, -0.45), diffuse=0.45, specular=0.10)`.
  Varsayılana dönmek için `set_lighting()`.
* **Ortam ışığı** (`<scene><ambient>`) Gazebo Harmonic'te çalışma sırasında değiştirilemez. SDF'de
  `worlds/test_world.sdf` içindeki `<scene><ambient>0.45 0.45 0.45 1</ambient>` satırı değiştirilir ya da
  `python3 tools/make_light_variant.py` ile `worlds/test_world_isik.sdf` üretilir (ambient 0,25, alçak güneş);
  dönüş bu dünya ile yeniden başlatılarak, gidişin bittiği noktadan (rota sonu) başlatılır.
* Sınırlama: ortofotodaki gölgeler fotoğrafa işlenmiştir, güneş yönüyle değişmez; yalnızca 3B modellerin gölgeleri değişir.
  Güneşin şiddeti ve ortam ışığı ise tüm sahnenin parlaklığını değiştirir.

## Ortofoto kaynağı

Ortofoto: © swisstopo, SWISSIMAGE 10 cm (2024, karo 2582-1198). Açık veri; kaynak gösterilerek ücretsiz kullanılabilir.
https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10. Dosya depoda JPEG olarak bulunur (5,7 MB);
`tools/fetch_orthophoto.py` aynı dosyayı swisstopo'dan yeniden üretir.

## Lisans

Kod: MIT (`LICENSE`). Ortofoto ve 3B modeller: [`ATTRIBUTION.md`](ATTRIBUTION.md).
