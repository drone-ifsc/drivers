#!/usr/bin/env python3
"""Driver de camera ROS 2 (Jazzy).

Porta nativa do antigo camera_host_server.py (ROS 1 / rospypi-simple) para
ROS 2 usando rclpy. Le quadros MJPEG da camera CSI via rpicam-vid e publica
CompressedImage e/ou Image em topicos ROS 2.

Diferencas em relacao a versao ROS 1:
    - rclpy em vez de rospy (sem o pacote rospypi/simple).
    - Parametros declarados via node.declare_parameter (sem "~").
    - Timestamps via self.get_clock().now().to_msg().
    - frame_id configuravel no header.

Execucao:
    ros2 run drivers camera_driver.py
    # ou diretamente:
    ./camera_driver.py --ros-args -p framerate:=10 -p quality:=40

Parametros:
    publish_raw    bool  - publicar Image decodificada       (default False)
    publish_jpeg   bool  - publicar CompressedImage          (default True)
    width          int   - largura                           (default 1640)
    height         int   - altura                            (default 1232)
    framerate      int   - fps                               (default 5)
    quality        int   - qualidade JPEG 1-100              (default 30)
    undistort      bool  - corrigir distorcao de lente       (default True)
    calib_file     str   - caminho para ost.yaml             (default: camera_correction/imx219_3280x2464/ost.yaml)
    hsv_correct    bool  - aplicar correcao HSV              (default True)
    hsv_h_shift    float - deslocamento de matiz [-180..180] (default 0.0)
    hsv_s_gain     float - ganho de saturacao [0..3]         (default 0.8)
    hsv_v_gain     float - ganho de valor/brilho [0..3]      (default 0.8)
    frame_id       str   - frame_id do header                (default "camera")
"""
import os
import signal
import subprocess

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image



def scale_K(K, w_calib, h_calib, w_actual, h_actual):
    """Escala a matriz K se a resolucao atual difere da da calibracao."""
    if (w_actual, h_actual) == (w_calib, h_calib):
        return K
    sx = w_actual / w_calib
    sy = h_actual / h_calib
    K = K.copy()
    K[0, 0] *= sx; K[0, 2] *= sx
    K[1, 1] *= sy; K[1, 2] *= sy
    return K


def build_undistort_maps(K, D, w_actual, h_actual):
    """Cria maps para cv2.remap (K ja escalada para a resolucao atual)."""
    map1, map2 = cv2.initUndistortRectifyMap(
        K, D, None, K, (w_actual, h_actual), cv2.CV_16SC2
    )
    return map1, map2


def build_camera_info(width, height, frame_id):
    """Monta CameraInfo (plumb_bob) a partir de K/D ja escalados."""
    info = CameraInfo()
    info.header.frame_id = frame_id
    info.width = int(width)
    info.height = int(height)
    return info


def apply_hsv_correction(img_bgr, h_shift, s_gain, v_gain):
    """Aplica correcao HSV. h_shift em [-180..180], gains > 0."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    if h_shift != 0:
        h = ((h.astype(np.int16) + int(h_shift / 2)) % 180).astype(np.uint8)
    if s_gain != 1.0:
        s = np.clip(s.astype(np.float32) * s_gain, 0, 255).astype(np.uint8)
    if v_gain != 1.0:
        v = np.clip(v.astype(np.float32) * v_gain, 0, 255).astype(np.uint8)
    hsv = cv2.merge([h, s, v])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)



class CameraDriver(Node):
    def __init__(self):
        super().__init__("camera_driver_desktop")

        self.cam = cv2.VideoCapture(0)

        self.publish_raw = self.declare_parameter("publish_raw", True).value
        self.publish_jpeg = self.declare_parameter("publish_jpeg", True).value
        self.width = self.declare_parameter("width", self.cam.get(cv2.CAP_PROP_FRAME_WIDTH)).value
        self.height = self.declare_parameter("height", self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT)).value
        self.framerate = self.declare_parameter("framerate", self.cam.get(cv2.CAP_PROP_FPS)).value
        self.quality = self.declare_parameter("quality", 30).value
        self.hsv_correct = self.declare_parameter("hsv_correct", False).value
        self.hsv_h_shift = float(self.declare_parameter("hsv_h_shift", 0.0).value)
        self.hsv_s_gain = float(self.declare_parameter("hsv_s_gain", 0.8).value)
        self.hsv_v_gain = float(self.declare_parameter("hsv_v_gain", 0.8).value)
        self.frame_id = self.declare_parameter("frame_id", "camera_laptop").value

        if self.hsv_correct:
            self.get_logger().info(
                "HSV correction ativado: h_shift=%.1f s_gain=%.2f v_gain=%.2f"
                % (self.hsv_h_shift, self.hsv_s_gain, self.hsv_v_gain)
            )
        self.camera_info = None
        self.camera_info = build_camera_info(self.width, self.height, self.frame_id
                )


        if not (self.publish_raw or self.publish_jpeg):
            self.get_logger().fatal(
                "publish_raw=False e publish_jpeg=False - nada para publicar"
            )
            raise SystemExit(1)

        self.pub_jpeg = (
            self.create_publisher(CompressedImage, "/camera/image_raw/compressed", 1)
            if self.publish_jpeg else None
        )
        self.pub_raw = (
            self.create_publisher(Image, "/camera/image_raw", 1)
            if self.publish_raw else None
        )
        self.pub_info = (
            self.create_publisher(CameraInfo, "/camera/camera_info", 1)
            if self.camera_info is not None else None
        )


    def stop_camera(self):
            try:
                self.cam.release()
            except Exception:
                pass

    def spin_capture(self):
        """Loop de leitura do rpicam-vid; bloqueante, sem callbacks ROS."""


        while rclpy.ok():

            ret, frame = self.cam.read()
            stamp = self.get_clock().now().to_msg()

            if self.pub_info is not None:
                self.camera_info.header.stamp = stamp
                self.pub_info.publish(self.camera_info)

            if self.pub_jpeg is not None:
                msg = CompressedImage()
                msg.header.stamp = stamp
                msg.header.frame_id = self.frame_id
                msg.format = "jpeg"
                ok, jpg_enc = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality]
                )
                if not ok:
                    continue
                msg.data = jpg_enc.tobytes()
                self.pub_jpeg.publish(msg)

            if self.pub_raw is not None:
                raw = Image()
                raw.header.stamp = stamp
                raw.header.frame_id = self.frame_id
                raw.height = frame.shape[0]
                raw.width = frame.shape[1]
                raw.encoding = "bgr8"
                raw.is_bigendian = 0
                raw.step = frame.shape[1] * 3
                raw.data = frame.tobytes()
                self.pub_raw.publish(raw)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CameraDriver()
        node.spin_capture()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if node is not None:
            node.stop_camera()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
