"""Leader-arm teleoperation of the real follower: relay + torque on.

    ros2 launch so100_lerobot teleop_real.launch.py              # relay leader -> follower, enable torque
    ros2 launch so100_lerobot teleop_real.launch.py enable:=false

Needs dual_arm.launch.py drive:=true running (both drivers). The relay copies
/leader/joint_states onto /follower/joint_command; the follower driver only acts on it once its
torque is on, which this launch switches on after two seconds via /follower/enable. The driver
then moves towards the leader at no more than its max_velocity (0.5 rad/s), so bring the leader
roughly to the follower's pose before launching. Ctrl-C stops the relay and leaves torque on
(the follower holds where it is); switch it off with
    ros2 service call /follower/enable std_srvs/srv/SetBool "{data: false}"
after parking the arm, since it drops when torque goes.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('enable', default_value='true', description='switch the follower torque on'),
        Node(package='so100_sim', executable='teleop_relay', output='screen',
             remappings=[('/joint_command', '/follower/joint_command')]),
        TimerAction(period=2.0, actions=[ExecuteProcess(
            # bounded: a call that gets no answer used to stay behind after the launch was stopped (three in a
            # day of hands-free runs, 10 Dec 2026), and a late "torque on" is not wanted
            cmd=['timeout', '-k', '2', '8', 'ros2', 'service', 'call', '/follower/enable', 'std_srvs/srv/SetBool', '{data: true}'],
            output='screen', condition=IfCondition(LaunchConfiguration('enable')))]),
    ])
