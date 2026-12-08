from glob import glob

from setuptools import setup

package_name = "g1_policy_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mohamed Eyad",
    description="Unitree G1 walking policy as a ROS 2 controller",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sim_node = g1_policy_ros.sim_node:main",
            "policy_node = g1_policy_ros.policy_node:main",
            "drive_test = g1_policy_ros.drive_test:main",
        ],
    },
)
