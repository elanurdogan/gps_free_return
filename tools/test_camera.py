"""İş 1 testi: Python'dan (gz.transport13 + gz.msgs10) bir kamera konusuna abone olup tek kare almak.

Kullanım (Gazebo çalışırken):
    python3 tools/test_camera.py [--topic /quad/down_camera] [--out data/test_frame.png]
"""
import argparse
import threading
import time

import cv2
import numpy as np
from gz.msgs10.image_pb2 import Image
from gz.transport13 import Node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/quad/down_camera")
    ap.add_argument("--out", default="data/test_frame.png")
    ap.add_argument("--timeout", type=float, default=15.0)
    args = ap.parse_args()

    got = threading.Event()
    box = {}

    def on_image(msg: Image):
        if not got.is_set():
            box["msg"] = msg
            got.set()

    node = Node()
    if not node.subscribe(Image, args.topic, on_image):
        raise SystemExit(f"Abone olunamadı: {args.topic}")
    print(f"Abone olundu: {args.topic}, kare bekleniyor...")
    t0 = time.time()
    if not got.wait(args.timeout):
        raise SystemExit("Zaman aşımı: kare gelmedi. Gazebo çalışıyor mu (-r ile)?")
    msg = box["msg"]
    rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
    cv2.imwrite(args.out, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
    print(f"Kare alındı: {msg.width}x{msg.height}, piksel biçimi={msg.pixel_format_type}, "
          f"sim zamanı={stamp:.3f} s, bekleme={time.time() - t0:.2f} s -> {args.out}")


if __name__ == "__main__":
    main()
