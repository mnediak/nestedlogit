from setuptools import setup

setup(
    name="nestedlogit",
    version="0.0",
    description="TODO",
    url="https://github.com/lnediak/nestedlogit",
    author="lnediak",
    license="EPL",
    packages=["nestedlogit"],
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
