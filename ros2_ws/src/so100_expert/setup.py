from setuptools import find_packages, setup

package_name = 'so100_expert'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Daniel Bryars',
    maintainer_email='daniel@bryars.com',
    description='Scripted pick-and-place expert on the SO-100 topic contract.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'expert_node = so100_expert.expert_node:main',
        ],
    },
)
