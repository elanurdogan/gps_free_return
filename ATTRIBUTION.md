# Kaynaklar ve lisanslar

Bu depodaki kod MIT lisanslıdır (`LICENSE`). Aşağıdaki üçüncü taraf veriler kendi koşullarına tabidir.

## Ortofoto (zemin dokusu)

**Ortofoto: © swisstopo, SWISSIMAGE 10 cm**

| Alan | Değer |
|---|---|
| Ürün | SWISSIMAGE 10 cm (`ch.swisstopo.swissimage-dop10`), sayısal renkli ortofoto mozaiği |
| Üretici | Federal Office of Topography swisstopo, https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10 |
| Koşullar | Açık veri (Open Government Data). Kaynak gösterilerek ücretsiz kullanılabilir. |
| Çekim yılı | 2024 |
| Karo | `swissimage-dop10_2024_2582-1198_0.1_2056.tif` (LV95 / EPSG:2056, 1 km x 1 km) |
| Kullanılan kesit (LV95) | E 2 582 450 – 2 582 850, N 1 198 600 – 1 199 000 (400 m x 400 m) |
| Kesit (WGS84, yaklaşık) | GB köşe 46.93826° K, 7.20815° D; KD köşe 46.94186° K, 7.21339° D; merkez 46.94006° K, 7.21077° D |
| Yer | Ferenbalm belediyesi, Bern kantonu, İsviçre |
| Dosya | `media/orthophoto.jpg`, 4000 x 4000 piksel, 10 cm/piksel, JPEG kalite 90 (kırpma dışında değişiklik yok) |
| Yeniden üretim | `tools/fetch_orthophoto.py` |

## 3B modeller (Gazebo Fuel, https://app.gazebosim.org)

Tümü Open Robotics tarafından yayımlanmış, **Creative Commons Zero v1.0 Universal (CC0 1.0)** lisanslıdır.
Yükseklikler mesh sınır kutusundan (birim ve ölçek uygulanarak) ölçülmüştür.

| Model (Fuel adı) | Sürüm | Dünyadaki adı | Yükseklik | Lisans | Not |
|---|---|---|---|---|---|
| OpenRobotics/House 1 | 3 | building_1, building_4 | 7,69 m | CC0 1.0 | Yerel kopya `models/house_1_pbr/`: malzeme PBR'ye çevrildi* |
| OpenRobotics/House 2 | 3 | building_2, building_3 | 7,23 m | CC0 1.0 | Yerel kopya `models/house_2_pbr/`: malzeme PBR'ye çevrildi* |
| OpenRobotics/Hatchback | 3 | car_hatchback | 1,57 m | CC0 1.0 | Fuel'den çalışma anında |
| OpenRobotics/Hatchback blue | 5 | car_hatchback_blue | 1,57 m | CC0 1.0 | Fuel'den çalışma anında |
| OpenRobotics/Hatchback red | 4 | car_hatchback_red | 1,57 m | CC0 1.0 | Fuel'den çalışma anında |
| OpenRobotics/SUV | 4 | car_suv | 2,16 m | CC0 1.0 | Fuel'den çalışma anında |
| OpenRobotics/Pickup | 4 | car_pickup | 1,87 m | CC0 1.0 | Fuel'den çalışma anında |
| OpenRobotics/Oak tree | 7 | tree_oak_1, tree_oak_2 | 6,60 m | CC0 1.0 | Fuel'den çalışma anında |
| OpenRobotics/Pine Tree | 6 | tree_pine_1..3 | 5,08 m | CC0 1.0 | Fuel'den çalışma anında |

\* Fuel'deki House 1/2 modelleri Ogre malzeme betiği kullanır; Gazebo Harmonic bunu desteklemediği için
binalar siyah görünüyordu. Mesh ve doku dosyaları değiştirilmeden kopyalandı, yalnızca `model.sdf`'teki malzeme
PBR `albedo_map` olarak yeniden yazıldı. House 3 (9,17 m) 8 m sınırını aştığı için kullanılmadı.

## Projeye ait dosyalar

* `media/flat_grass.png`: düz çim dokusu, bu proje için üretildi (tek renk yeşil + çok zayıf gürültü). MIT.
* `models/quad_down_cam/`: bu proje için yazıldı. MIT.
