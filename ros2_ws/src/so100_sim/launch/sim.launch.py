"""Bring up the MuJoCo backend, optionally with the VR view and leader-arm teleop.

    ros2 launch so100_sim sim.launch.py                       # headless, cameras + joint states
    ros2 launch so100_sim sim.launch.py vr:=true teleop:=true # in the headset, driven by the leader

teleop:=true only starts the relay /leader/joint_states -> /joint_command; the leader driver
itself comes from so100_telemetry (dual_arm.launch.py).

The sim node needs mujoco/pyopenxr from the venv, so it is started with that interpreter. For
VR on this desktop the usual env applies (docs/desktop-setup.md: PRIME offload, DISPLAY).
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_python = os.environ.get('SO100_PYTHON', os.path.expanduser('~/venvs/so100/bin/python'))
    return LaunchDescription([
        DeclareLaunchArgument('vr', default_value='false'),
        DeclareLaunchArgument('teleop', default_value='false'),
        DeclareLaunchArgument('floor', default_value='mat', description='black | mat (the real bench mat) | scene'),
        DeclareLaunchArgument('block_area', default_value='[0.17, 0.30, -0.05, 0.20]',
                              description='[x min, x max, y min, y max] (m) the block resets inside, the real expert\'s reset area; all zero: scene position +- block_pos_range'),
        DeclareLaunchArgument('look', default_value='bench',
                              description='how the cameras see the scene (so100_sim/look.py): bench (matched to the real bench) | bench_dark (and the wrist camera darkened to the real one) | scene (the scene file as it is) | a look spec'),
        DeclareLaunchArgument('max_velocity', default_value='1.5',
                              description='rad/s the actuator setpoint moves towards the command, as the real driver on the bench (dual_arm.launch.py max_velocity:=1.5); 0: no limit'),
        DeclareLaunchArgument('max_lag', default_value='0.2',
                              description='rad the actuator setpoint may lead the measured joint, as the real driver; 0: no limit'),
        DeclareLaunchArgument('python', default_value=default_python),
        DeclareLaunchArgument('block_pos_range', default_value='0.02',
                              description='half-width (m) of the random XY offset applied to the block on reset'),
        DeclareLaunchArgument('block_yaw', default_value='1000.0',
                              description='degrees; below 1000 fixes the block yaw on reset (diagnostics)'),
        DeclareLaunchArgument('block_side', default_value='false',
                              description='lay the block on a long side on reset'),
        ExecuteProcess(
            cmd=[LaunchConfiguration('python'), '-u', '-m', 'so100_sim.sim_node', '--ros-args',
                 '-p', ['vr:=', LaunchConfiguration('vr')],
                 '-p', ['floor:=', LaunchConfiguration('floor')],
                 '-p', ['look:=', LaunchConfiguration('look')],
                 '-p', ['max_velocity:=', LaunchConfiguration('max_velocity')],
                 '-p', ['max_lag:=', LaunchConfiguration('max_lag')],
                 '-p', ['block_pos_range:=', LaunchConfiguration('block_pos_range')],
                 '-p', ['block_area:=', LaunchConfiguration('block_area')],
                 '-p', ['block_yaw:=', LaunchConfiguration('block_yaw')],
                 '-p', ['block_side:=', LaunchConfiguration('block_side')]],
            output='screen'),
        Node(package='so100_sim', executable='teleop_relay', output='screen',
             condition=IfCondition(LaunchConfiguration('teleop'))),
    ])
