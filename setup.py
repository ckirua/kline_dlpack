# setup.py
from pybind11 import get_cmake_dir
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
import sys

ext_modules = [
    Pybind11Extension(
        "pykline",
        ["src/bindings.cpp", "src/kline.cpp", "src/indicators.cpp"],
        include_dirs=["include"],
        cxx_std=17,
        extra_compile_args=["-O3", "-march=native", "-ffast-math"] 
        if sys.platform != "win32" else ["/O2", "/arch:AVX2"],
    ),
]

setup(
    name="pykline",
    version="1.0.0",
    author="Your Name",
    description="High-performance kline/candlestick data structure with DLPack support",
    long_description="",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.7",
    install_requires=[
        "pybind11>=2.6.0",
        "numpy>=1.19.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS :: MacOS X",
        "Operating System :: Microsoft :: Windows",
        "Topic :: Scientific/Engineering",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
)