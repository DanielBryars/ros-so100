import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'so100_lerobot'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='danb',
    maintainer_email='daniel@bryars.com',
    description='LeRobot recorder (and later the policy node) for the SO-100 pipeline.',
    license='MIT',
    entry_points={
        'console_scripts': [
            # The recorder needs lerobot, which lives in the venv: run it with that interpreter
            # (tools/record.sh does), not through this entry point.
            'recorder_node = so100_lerobot.recorder_node:main',
            'policy_node = so100_lerobot.policy_node:main',
            'auto_episode_node = so100_lerobot.auto_episode_node:main',
        ],
    },
)
