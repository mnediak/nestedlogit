import pathlib
import re

from setuptools import setup

CODE = pathlib.Path(__file__).parent / "nestedlogit" / "__init__.py"

setup(
    name="nestedlogit",
    version=re.search(r'__version__ = "(.+)"', CODE.read_text())[1],
    description="Logit and nested logit choice models, for teaching",
    url="https://github.com/mnediak/nestedlogit",
    project_urls={"Original": "https://github.com/lnediak/nestedlogit"},
    author="lnediak",
    maintainer="mnediak",
    license="EPL-2.0",
    packages=["nestedlogit"],
    package_data={"nestedlogit": ["travel.csv"]},
    python_requires=">=3.9",
    # the oldest versions that the tests were run with
    install_requires=[
        "casadi>=3.6.3",
        "numpy>=1.26",
        "pandas>=2.0.3",
        "scipy>=1.11.1",
    ],
    extras_require={
        "test": ["jinja2", "openpyxl", "pytest", "statsmodels>=0.14"],
        "examples": ["scikit-learn>=1.3", "statsmodels>=0.14"],
        # to download and read the public data
        "notebooks": ["pooch>=1.8", "rdata>=0.11.2"],
    },
)
