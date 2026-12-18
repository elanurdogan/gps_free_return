"""sim_bridge.py - Gazebo Harmonic ile TEK iletişim noktası.

Görüntü işleme modülleri (preprocess, crumbs, matcher, homing) Gazebo'yu hiç bilmez;
yalnızca bu modülün get_frame() ile verdiği numpy BGR karesini görür.

Bu modül uçuş kontrolcüsünün yerine geçer: modeli /world/<dünya>/set_pose servisiyle
küçük adımlarla kinematik olarak taşır. PX4/ArduPilot/MAVLink/ROS kullanılmaz.

Önemli ayrım:
  * self._cmd_pose  : step_move'un adımı uygulamak için tuttuğu iç durum (komut edilen konum).
                      YALNIZCA hareketi uygulamak içindir; görüntü işleme koduna asla verilmez.
  * get_true_pose() : Simülatörün bildirdiği gerçek konum. YALNIZCA evaluate.py kullanır.

Gereken paketler: python3-gz-transport13, python3-gz-msgs10 (Ubuntu), numpy, opencv-python.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.image_pb2 import Image
from gz.msgs10.light_pb2 import Light
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node

FRAME_W, FRAME_H = 640, 480


@dataclass
class Frame:
    image: np.ndarray  # 480x640x3 BGR
    stamp: float       # simülasyon zamanı (s)
    seq: int           # köprü içindeki kare sayacı


def _yaw_to_quat(yaw: float):
    return math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)  # w, x, y, z


def _quat_to_yaw(w, x, y, z) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class SimBridge:
    """Gazebo ile kare alma ve modeli taşıma köprüsü."""

    def __init__(self, world: str = "test_world", model: str = "quad",
                 camera_topic: str = "/quad/down_camera",
                 service_timeout_ms: int = 3000):
        self.world = world
        self.model = model
        self.camera_topic = camera_topic
        self.timeout_ms = service_timeout_ms
        self._node = Node()
        self._cv = threading.Condition()
        self._frame: Frame | None = None
        self._seq = 0
        self._sim_time = 0.0
        self._true_pose = None  # (x, y, z, yaw) simülatörden
        self._cmd_pose = None   # (x, y, z, yaw) komut edilen; yalnızca hareket için

        ok = self._node.subscribe(Image, camera_topic, self._on_image)
        ok &= self._node.subscribe(Clock, f"/world/{world}/clock", self._on_clock)
        ok &= self._node.subscribe(Pose_V, f"/world/{world}/pose/info", self._on_pose_info)
        if not ok:
            raise RuntimeError("gz-transport aboneliği başarısız. Gazebo çalışıyor mu?")

    # ------------------------------------------------------------------ abonelikler
    def _on_image(self, msg: Image):
        rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with self._cv:
            self._seq += 1
            self._frame = Frame(bgr, stamp, self._seq)
            self._cv.notify_all()

    def _on_clock(self, msg: Clock):
        self._sim_time = msg.sim.sec + msg.sim.nsec * 1e-9

    def _on_pose_info(self, msg: Pose_V):
        for p in msg.pose:
            if p.name == self.model:
                o = p.orientation
                self._true_pose = (p.position.x, p.position.y, p.position.z,
                                   _quat_to_yaw(o.w, o.x, o.y, o.z))
                break

    # ------------------------------------------------------------------ kare
    def wait_first_frame(self, timeout: float = 20.0) -> Frame:
        with self._cv:
            if not self._cv.wait_for(lambda: self._frame is not None, timeout):
                raise TimeoutError(f"{self.camera_topic} konusundan kare gelmedi "
                                   "(Gazebo -r ile çalışıyor mu?)")
            return self._frame

    def _wait_frame_after(self, sim_time: float, timeout: float = 5.0) -> Frame:
        """Zaman damgası sim_time'dan büyük olan ilk kareyi bekler (eski kare dönmez)."""
        with self._cv:
            if not self._cv.wait_for(
                    lambda: self._frame is not None and self._frame.stamp > sim_time, timeout):
                raise TimeoutError("set_pose sonrası yeni kare gelmedi")
            return self._frame

    def get_frame_info(self) -> Frame:
        """Son kare + zaman damgası + sayaç."""
        f = self.wait_first_frame()
        return Frame(f.image.copy(), f.stamp, f.seq)

    def get_frame(self) -> np.ndarray:
        """Son kamera karesini numpy BGR dizisi (480x640x3, uint8) olarak döndürür."""
        return self.get_frame_info().image

    def save_frame(self, path: str) -> str:
        """Son kareyi diske kaydeder (PNG önerilir, kayıpsız)."""
        if not cv2.imwrite(path, self.get_frame()):
            raise IOError(f"Kaydedilemedi: {path}")
        return path

    # ------------------------------------------------------------------ hareket
    def set_pose(self, x: float, y: float, z: float, yaw: float) -> Frame:
        """Modeli (x, y, z) metre ve yaw radyan konumuna taşır.

        /world/<dünya>/set_pose/blocking servisini kullanır. Servis yanıtından sonra
        simülasyon saati okunur ve zaman damgası bu andan SONRA olan kare gelene kadar
        beklenir; böylece eski konumdan kalan kare asla döndürülmez.
        Yeni konumdaki kareyi döndürür.
        """
        req = Pose()
        req.name = self.model
        req.position.x, req.position.y, req.position.z = float(x), float(y), float(z)
        w, qx, qy, qz = _yaw_to_quat(float(yaw))
        req.orientation.w, req.orientation.x = w, qx
        req.orientation.y, req.orientation.z = qy, qz
        ok, rep = self._node.request(f"/world/{self.world}/set_pose/blocking", req,
                                     Pose, Boolean, self.timeout_ms)
        if not ok or not rep.data:
            raise RuntimeError("set_pose servisi başarısız")
        t_after = self._sim_time
        self._cmd_pose = (float(x), float(y), float(z), float(yaw))
        f = self._wait_frame_after(t_after)
        return Frame(f.image.copy(), f.stamp, f.seq)

    def step_move(self, dx: float, dy: float, dz: float = 0.0, dyaw: float = 0.0,
                  frame: str = "world") -> Frame:
        """Modeli bulunduğu (komut edilen) konuma göre küçük bir adım kaydırır.

        frame="world": dx doğu, dy kuzey (m).
        frame="body" : dx burun yönü (ileri), dy gövdenin solu (m) - dönüşte yön oku
                       gövdeye göre olduğu için bu kullanılır.
        dyaw: isteğe bağlı küçük burun dönmesi (rad), ör. 3. haftadaki bozucu etki.

        Komut edilen konum (self._cmd_pose) yalnızca adımı uygulamak için tutulur;
        görüntü işleme koduna asla verilmez.
        """
        if self._cmd_pose is None:
            raise RuntimeError("Önce set_pose ile başlangıç konumu verilmeli")
        x, y, z, yaw = self._cmd_pose
        if frame == "body":
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = c * dx - s * dy, s * dx + c * dy
        elif frame != "world":
            raise ValueError("frame 'world' ya da 'body' olmalı")
        return self.set_pose(x + dx, y + dy, z + dz, yaw + dyaw)

    # ------------------------------------------------------------------ değerlendirme
    def get_true_pose(self):
        """Simülatörün bildirdiği gerçek konumu döndürür: (x, y, z, yaw).

        YALNIZCA değerlendirme içindir (evaluate.py ve *_EVAL_ONLY dosyaları); görüntü işleme koduna girdi değildir.
        """
        t0 = time.time()
        while self._true_pose is None and time.time() - t0 < 5.0:
            time.sleep(0.02)
        return self._true_pose

    # ------------------------------------------------------------------ ışık (test_isik)
    def set_lighting(self, sun_direction=(-0.35, 0.45, -0.82), diffuse: float = 0.85,
                     specular: float = 0.2, cast_shadows: bool = True,
                     light_name: str = "sun") -> bool:
        """Güneş ışığının yönünü ve şiddetini çalışma sırasında değiştirir.

        /world/<dünya>/light_config servisini kullanır. Sahnenin ortam ışığı
        (<scene><ambient>) Gazebo Harmonic'te çalışma sırasında değiştirilemez;
        ortam ışığını azaltmak için README.md "Işık ayarı" bölümüne bakın.
        """
        msg = Light()
        msg.name = light_name
        msg.type = Light.DIRECTIONAL
        msg.cast_shadows = cast_shadows
        msg.diffuse.r = msg.diffuse.g = msg.diffuse.b = float(diffuse)
        msg.diffuse.a = 1.0
        msg.specular.r = msg.specular.g = msg.specular.b = float(specular)
        msg.specular.a = 1.0
        d = np.asarray(sun_direction, float)
        d = d / np.linalg.norm(d)
        msg.direction.x, msg.direction.y, msg.direction.z = map(float, d)
        msg.pose.position.z = 300.0
        msg.pose.orientation.w = 1.0
        msg.intensity = 1.0
        msg.range = 1000.0
        msg.attenuation_constant = 1.0
        msg.is_light_off = False
        msg.visualize_visual = False
        ok, rep = self._node.request(f"/world/{self.world}/light_config/blocking", msg,
                                     Light, Boolean, self.timeout_ms)
        return bool(ok and rep.data)


if __name__ == "__main__":
    # Hızlı deneme: modeli evin 30 m üstüne taşı, kare kaydet, 5 m kuzeye kaydır, tekrar kaydet.
    b = SimBridge()
    b.wait_first_frame()
    f0 = b.set_pose(24.0, -48.0, 30.0, math.pi / 2)
    cv2.imwrite("data/bridge_test_0.png", f0.image)
    f1 = b.step_move(0.0, 5.0, 0.0)
    cv2.imwrite("data/bridge_test_1.png", f1.image)
    print("kare 0:", f0.stamp, f0.seq, " kare 1:", f1.stamp, f1.seq)
