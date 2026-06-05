#!/usr/bin/env python3
"""Aanalogo ROS 2 do classico apm.launch do MAVROS (ArduPilot).

Sobe o mavros_node carregando os configs de APM que ja vem com o proprio
pacote mavros (apm_config.yaml + apm_pluginlists.yaml), e expoe os
argumentos mais usados.

Uso:
    ros2 launch drivers apm.launch.py \
        fcu_url:=/dev/ttyACM0:57600 \
        gcs_url:=udp://@192.168.0.10

Argumentos:
    fcu_url        conexao com a controladora (serial/udp/tcp)  (default /dev/ttyACM0:57600)
    gcs_url        bridge para a estacao de solo (ex. QGC)      (default vazio)
    tgt_system     MAVLink target system id                     (default 1)
    tgt_component  MAVLink target component id                  (default 1)
    fcu_protocol   versao do protocolo MAVLink (v1.0/v2.0)      (default v2.0)
    namespace      namespace do node                            (default mavros)
    log_output     destino dos logs (screen/log)                (default screen)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    fcu_url = LaunchConfiguration("fcu_url")
    gcs_url = LaunchConfiguration("gcs_url")
    tgt_system = LaunchConfiguration("tgt_system")
    tgt_component = LaunchConfiguration("tgt_component")
    fcu_protocol = LaunchConfiguration("fcu_protocol")
    namespace = LaunchConfiguration("namespace")
    log_output = LaunchConfiguration("log_output")

    mavros_share = FindPackageShare("mavros")
    pluginlists = PathJoinSubstitution([mavros_share, "launch", "apm_pluginlists.yaml"])
    config = PathJoinSubstitution([mavros_share, "launch", "apm_config.yaml"])

    return LaunchDescription([
        # NOTE: libmavconn nesta versao valida o baud do serial como porta de rede
        # (faixa 1..65535), entao baud > 65535 (115200/230400/921600) quebra com
        # "invalid port value". Use baud <= 57600 aqui, ou faca bridge via UDP.
        DeclareLaunchArgument("fcu_url", default_value="serial:///dev/ttyAMA0:57600"),
        DeclareLaunchArgument("gcs_url", default_value=""),
        DeclareLaunchArgument("tgt_system", default_value="1"),
        DeclareLaunchArgument("tgt_component", default_value="1"),
        DeclareLaunchArgument("fcu_protocol", default_value="v2.0"),
        DeclareLaunchArgument("namespace", default_value="mavros"),
        DeclareLaunchArgument("log_output", default_value="screen"),

        Node(
            package="mavros",
            executable="mavros_node",
            namespace=namespace,
            output=log_output,
            parameters=[
                pluginlists,
                config,
                {
                    "fcu_url": fcu_url,
                    "gcs_url": gcs_url,
                    "fcu_protocol": fcu_protocol,
                    "tgt_system": ParameterValue(tgt_system, value_type=int),
                    "tgt_component": ParameterValue(tgt_component, value_type=int),
                },
            ],
        ),
    ])
