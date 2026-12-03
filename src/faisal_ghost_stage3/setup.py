from setuptools import setup

package = 'faisal_ghost_stage3'
setup(
    name=package,
    version='8.0.0',
    packages=[package],
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + package]),
                ('share/' + package, ['package.xml'])],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Faisal Zahid',
    maintainer_email='faisal@example.invalid',
    description='Ghost V8: sensor-only Stage 3 controller (own map, min-curvature line, delay-aware LQR)',
    license='MIT',
    entry_points={'console_scripts': ['controller = faisal_ghost_stage3.node:main']},
)
