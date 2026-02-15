# Install pybind11 first
pip install pybind11

# Build in development mode
pip install -e .

# Or build directly
python setup.py build_ext --inplace