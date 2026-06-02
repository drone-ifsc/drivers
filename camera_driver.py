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
from sensor_msgs.msg import CompressedImage, Image


def default_calib_path():
    """Resolve a calibracao na share dir do pacote (ros2 run); fallback p/ src."""
    rel = "camera_correction/imx219_3280x2464/ost.yaml"
    try:
        return os.path.join(get_package_share_directory("drivers"), rel)
    except PackageNotFoundError:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel)


def load_calibration(path):
    """Le ost.yaml e devolve (K, D, w_calib, h_calib)."""
    with open(path) as f:
        data = yaml.safe_load(f)
    K = np.array(data["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    D = np.array(data["distortion_coefficients"]["data"], dtype=np.float64).flatten()
    w = int(data["image_width"])
    h = int(data["image_height"])
    return K, D, w, h


def build_undistort_maps(K, D, w_calib, h_calib, w_actual, h_actual):
    """Cria maps para cv2.remap. Escala K se resolucao atual difere da calibracao."""
    if (w_actual, h_actual) != (w_calib, h_calib):
        sx = w_actual / w_calib
        sy = h_actual / h_calib
        K = K.copy()
        K[0, 0] *= sx; K[0, 2] *= sx
        K[1, 1] *= sy; K[1, 2] *= sy
    map1, map2 = cv2.initUndistortRectifyMap(
        K, D, None, K, (w_actual, h_actual), cv2.CV_16SC2
    )
    return map1, map2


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


def build_camera_cmd(width, height, framerate, quality):
    return [
        "rpicam-vid",
        "-t", "0",
        "--mode", f"{width}:{height}",
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(framerate),
        "--buffer-count", "1",
        "--codec", "mjpeg",
        "--quality", str(quality),
        "--shutter", "3000",     # obturador fixo em microssegundos
        "--gain", "1.0",         # analog gain fixo
        "--awb", "daylight",
        "--inline",
        "-o", "-",
    ]


class CameraDriver(Node):
    def __init__(self):
        super().__init__("camera_driver")

        default_calib = default_calib_path()

        self.publish_raw = self.declare_parameter("publish_raw", False).value
        self.publish_jpeg = self.declare_parameter("publish_jpeg", True).value
        self.width = self.declare_parameter("width", 1640).value
        self.height = self.declare_parameter("height", 1232).value
        self.framerate = self.declare_parameter("framerate", 5).value
        self.quality = self.declare_parameter("quality", 30).value
        self.undistort = self.declare_parameter("undistort", True).value
        self.calib_file = self.declare_parameter("calib_file", default_calib).value
        self.hsv_correct = self.declare_parameter("hsv_correct", True).value
        self.hsv_h_shift = float(self.declare_parameter("hsv_h_shift", 0.0).value)
        self.hsv_s_gain = float(self.declare_parameter("hsv_s_gain", 0.8).value)
        self.hsv_v_gain = float(self.declare_parameter("hsv_v_gain", 0.8).value)
        self.frame_id = self.declare_parameter("frame_id", "camera").value

        if self.hsv_correct:
            self.get_logger().info(
                "HSV correction ativado: h_shift=%.1f s_gain=%.2f v_gain=%.2f"
                % (self.hsv_h_shift, self.hsv_s_gain, self.hsv_v_gain)
            )

        if not (self.publish_raw or self.publish_jpeg):
            self.get_logger().fatal(
                "publish_raw=False e publish_jpeg=False - nada para publicar"
            )
            raise SystemExit(1)

        # Calibracao: carrega uma vez, gera maps de remap
        self.map1 = self.map2 = None
        if self.undistort:
            try:
                K, D, w_calib, h_calib = load_calibration(self.calib_file)
                self.map1, self.map2 = build_undistort_maps(
                    K, D, w_calib, h_calib, self.width, self.height
                )
                self.get_logger().info(
                    "Undistort ativado. Calib: %s (calib %dx%d -> atual %dx%d)"
                    % (self.calib_file, w_calib, h_calib, self.width, self.height)
                )
            except Exception as e:
                self.get_logger().fatal(
                    "Falha ao carregar calibracao %s: %s" % (self.calib_file, e)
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

        cmd = build_camera_cmd(self.width, self.height, self.framerate, self.quality)
        self.get_logger().info("Starting: %s" % " ".join(cmd))

        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        self.get_logger().info(
            "Camera up. publish_jpeg=%s publish_raw=%s"
            % (self.publish_jpeg, self.publish_raw)
        )

    def stop_camera(self):
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=2)
            except Exception:
                pass

    def spin_capture(self):
        """Loop de leitura do rpicam-vid; bloqueante, sem callbacks ROS."""
        buf = bytearray()
        READ = 65536
        SOI = b"\xff\xd8"
        EOI = b"\xff\xd9"

        while rclpy.ok():
            chunk = self.proc.stdout.read(READ)
            if not chunk:
                self.get_logger().warn("rpicam-vid stdout closed")
                break
            buf.extend(chunk)

            # Extrai todos os JPEGs completos do buffer
            while True:
                soi = buf.find(SOI)
                eoi = buf.find(EOI, soi + 2) if soi != -1 else -1
                if soi == -1 or eoi == -1:
                    break
                jpg = bytes(buf[soi:eoi + 2])
                del buf[:eoi + 2]

                stamp = self.get_clock().now().to_msg()

                # Decodifica somente quando precisa (raw OU undistort OU hsv)
                needs_decode = (
                    self.pub_raw is not None or self.undistort or self.hsv_correct
                )
                img = None
                if needs_decode:
                    arr = np.frombuffer(jpg, np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    if self.undistort:
                        img = cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)
                    if self.hsv_correct:
                        img = apply_hsv_correction(
                            img, self.hsv_h_shift, self.hsv_s_gain, self.hsv_v_gain
                        )

                # Re-encode JPEG apenas se a imagem foi modificada
                modified = self.undistort or self.hsv_correct

                if self.pub_jpeg is not None:
                    msg = CompressedImage()
                    msg.header.stamp = stamp
                    msg.header.frame_id = self.frame_id
                    msg.format = "jpeg"
                    if modified:
                        ok, jpg_enc = cv2.imencode(
                            ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality]
                        )
                        if not ok:
                            continue
                        msg.data = jpg_enc.tobytes()
                    else:
                        msg.data = jpg
                    self.pub_jpeg.publish(msg)

                if self.pub_raw is not None:
                    raw = Image()
                    raw.header.stamp = stamp
                    raw.header.frame_id = self.frame_id
                    raw.height = img.shape[0]
                    raw.width = img.shape[1]
                    raw.encoding = "bgr8"
                    raw.is_bigendian = 0
                    raw.step = img.shape[1] * 3
                    raw.data = img.tobytes()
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
