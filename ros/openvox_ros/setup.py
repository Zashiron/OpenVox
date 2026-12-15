from glob import glob

from setuptools import setup

package_name = "openvox_ros"

setup(
    name=package_name,
    version="2.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 node for the OpenVox offline voice stack",
    license="Zashiron-1.2",
    entry_points={"console_scripts": ["openvox_node = openvox_ros.node:main"]},
)
