from setuptools import setup, find_packages

setup(
    name="py_grama",
    author="Zachary del Rosario",
    author_email="zdelrosario@outlook.com",
    version="0.3.8",
    packages=[
        "grama",
        "grama.data",
        "grama.dfply",
        "grama.eval",
        "grama.fit",
        "grama.models",
        "grama.tran",
        "grama.psdr",
        "grama.psdr.domains",
        "grama.psdr.geometry",
    ],
    package_data={"grama.data": ["*.csv"]},
    license="MIT",
    url="https://github.com/zdelrosario/py_grama",
    description="A grammar of model analysis",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=[
        "matplotlib",
        "numpy>=1.15",
        "scipy>=1.10",
        "pandas",
        "plotnine>=0.15",
        "scipy",
        "toolz",
        "networkx",
    ],
    extras_require={
        "matminer": ["pymatgen", "matminer"],
        "sklearn": ["scikit-learn"],
        "statsmodels": ["statsmodels"],
        "pyDOE3": ["pyDOE3"],
        "pyDOE2": ["pyDOE3"], # Legacy name; pyDOE2 is unmaintained
        "umap": ["umap-learn"],
        # NOTE: matminer is omitted from dev; it pins pandas<3 and is
        # not exercised by the test suite
        "dev": [
            "scikit-learn",
            "statsmodels",
            "pyDOE3",
            "umap-learn",
        ],
    }
)
