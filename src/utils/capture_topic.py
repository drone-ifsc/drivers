#!/usr/bin/env python3
"""Captura de quadros de um topico de imagem ROS 2.

Porta nativa do capture_topic.py (ROS 1 / rospy) para rclpy. Lista os
topicos de imagem disponiveis, deixa escolher um (raw ou compressed),
mostra o stream numa janela OpenCV e salva quadros em disco ao apertar
SPACE.

Uso:
    ros2 run drivers capture_topic.py
    # ou direto:
    ./capture_topic.py
    # diretorio de saida (default ~/captures):
    ./capture_topic.py --ros-args -p output_dir:=/tmp/shots

Teclas na janela:
    SPACE  - salva o quadro atual
    Q      - sai
"""
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image

RAW_TYPE = "sensor_msgs/msg/Image"
COMPRESSED_TYPE = "sensor_msgs/msg/CompressedImage"


def discover_image_topics(node):
    """Devolve [(topic, proto)] a partir dos tipos publicados (proto: raw/compressed)."""
    found = []
    for name, types in node.get_topic_names_and_types():
        if COMPRESSED_TYPE in types:
            found.append((name, "compressed"))
        elif RAW_TYPE in types:
            found.append((name, "raw"))
    return sorted(found)


def pick(label, options):
    print(f"\n{label}")
    for i, (name, proto) in enumerate(options):
        print(f"  {i + 1}. {name}  [{proto}]")
    print("  0. Enter manually")
    while True:
        try:
            return int(input("Choice: "))
        except ValueError:
            pass


def stamp_to_sec(stamp):
    """builtin_interfaces/Time -> segundos (float)."""
    return stamp.sec + stamp.nanosec * 1e-9


def main():
    print("=== ROS 2 Image Capture ===")

    rclpy.init()
    node = Node("capture_topic")

    # Da um instante para o discovery popular a lista de topicos.
    end = time.time() + 2.0
    topics = []
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        topics = discover_image_topics(node)
        if topics:
            break

    if topics:
        choice = pick("Available topics:", topics)
    else:
        print("No topics found.")
        choice = 0

    if choice == 0:
        topic = input("Topic: ").strip()
        print("Protocol:")
        print("  1. raw  (sensor_msgs/Image)")
        print("  2. compressed  (sensor_msgs/CompressedImage)")
        proto = "compressed" if input("Choice [1/2]: ").strip() == "2" else "raw"
    else:
        topic, proto = topics[choice - 1]

    output_dir = node.declare_parameter(
        "output_dir", os.path.join(os.path.expanduser("~"), "captures")
    ).value
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nConnecting to '{topic}' [{proto}]...")
    print(f"Saving to: {output_dir}")
    print("SPACE - capture frame | Q - quit\n")

    bridge = CvBridge()
    frame_holder = {"img": None, "stamp": None}

    def cb_raw(msg):
        try:
            frame_holder["img"] = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            frame_holder["stamp"] = msg.header.stamp
        except Exception as e:
            node.get_logger().error(f"CvBridge error: {e}", throttle_duration_sec=5)

    def cb_compressed(msg):
        try:
            arr = np.frombuffer(msg.data, np.uint8)
            frame_holder["img"] = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            frame_holder["stamp"] = msg.header.stamp
        except Exception as e:
            node.get_logger().error(f"Decode error: {e}", throttle_duration_sec=5)

    if proto == "compressed":
        node.create_subscription(
            CompressedImage, topic, cb_compressed, qos_profile_sensor_data
        )
    else:
        node.create_subscription(Image, topic, cb_raw, qos_profile_sensor_data)

    window = f"{topic} [{proto}]"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    count = 0

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)

            img = frame_holder["img"]
            stamp = frame_holder["stamp"]

            if img is not None:
                display = img.copy()
                if stamp is not None:
                    delay = time.time() - stamp_to_sec(stamp)
                    cv2.putText(display, f"delay: {delay * 1000:.0f}ms",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(display, f"saved: {count} | SPACE=capture Q=quit",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                cv2.imshow(window, display)
            else:
                blank = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.putText(blank, "Waiting for frames...",
                            (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1)
                cv2.imshow(window, blank)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" ") and frame_holder["img"] is not None:
                filename = os.path.join(output_dir, f"capture_{int(time.time() * 1000)}.jpg")
                cv2.imwrite(filename, frame_holder["img"])
                count += 1
                print(f"Saved [{count}]: {os.path.basename(filename)}")
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
