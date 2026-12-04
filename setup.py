import sysconfig
import numpy as np
from Cython.Build import cythonize
from setuptools import setup, Extension, find_packages


import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

extensions = [
    Extension(
        "cython_wrapper.wrapper_utils",
        ["src/cython_wrapper/wrapper_utils.pyx"],
    ),
    Extension(
        "cython_wrapper.taxonomy_validator",
        ["src/cython_wrapper/taxonomy_validator.pyx"],
    ),
    Extension(
        "cython_wrapper.medcouple_fast",
        ["src/cython_wrapper/medcouple_fast.pyx"],
        include_dirs=[np.get_include()],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    ),
]

setup(
    ext_modules=cythonize(extensions, compiler_directives={"language_level": "3"}),
    zip_safe=False,
)