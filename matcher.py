"""matcher.py - 2. hafta (H2). Henüz kod yok.

Kırıntıyı cv2.matchTemplate (TM_CCOEFF_NORMED) ile arar; 7 açı (±15°, 5° adım) x 5 ölçek (0,8-1,2)
çok ölçekli arama yapar. En yüksek tepeyi, çevresi bastırıldıktan sonraki ikinci tepeyle karşılaştırarak
belirsizlik kontrolü yapar; fark azsa ya da puan düşükse sonuç "güvenilmez" sayılır.
"""
