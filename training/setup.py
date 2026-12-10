from pathlib import Path
from typing import List, Tuple

from setuptools import setup, find_packages


NAME = "organct"
VERSION = "0.1.0"
DESCRIPTION = "CT representation learning with DINOv3 continued pretraining."
AUTHOR = "Organct authors"
REQUIRES_PYTHON = ">=3.11.0"
HERE = Path(__file__).parent


try:
    with open(HERE / "README.md", encoding="utf-8") as f:
        long_description = "\n" + f.read()
except FileNotFoundError:
    long_description = DESCRIPTION


def get_requirements(path: Path) -> Tuple[List[str], List[str]]:
    requirements = []
    extra_indices = []
    with open(path, encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("--extra-index-url "):
                extra_indices.append(line[18:])
                continue
            requirements.append(line)
    return requirements, extra_indices


requirements, extra_indices = get_requirements(HERE / "requirement.txt")


setup(
    name=NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=long_description,
    long_description_content_type="text/markdown",
    author=AUTHOR,
    python_requires=REQUIRES_PYTHON,
    packages=find_packages(
        include=[
            "organct",
            "organct.*",
            "dinov2",
            "dinov2.*",
            "dinov3",
            "dinov3.*",
        ]
    ),
    package_data={
        "dinov2": [
            "configs/*.yaml",
            "configs/**/*.yaml",
        ],
        "dinov3": [
            "configs/*.yaml",
            "configs/**/*.yaml",
        ],
    },
    install_requires=requirements,
    dependency_links=extra_indices,
    include_package_data=True,
    license="Apache-2.0 AND LicenseRef-DINOv3",
    license_files=("LICENSE", "DINOV3_LICENSE.md"),
    classifiers=[
        # Trove classifiers: https://github.com/pypa/trove-classifiers/blob/main/src/trove_classifiers/__init__.py
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
)
