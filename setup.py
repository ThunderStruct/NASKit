import re
from setuptools import setup, find_packages

REPO = "https://github.com/ThunderStruct/NASKit"
RAW = "https://raw.githubusercontent.com/ThunderStruct/NASKit/main"

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# PyPI does not resolve relative links, so point them to the repository
# (nor does it support links to a section of the page)
long_description = re.sub(r'(src|srcset)="(?!https?:)',
                          rf'\1="{RAW}/', long_description)
long_description = re.sub(r'href="(?=#)', f'href="{REPO}', long_description)
long_description = re.sub(r'href="(?!https?:)',
                          f'href="{REPO}/blob/main/', long_description)
long_description = re.sub(r"\]\((?=#)", f"]({REPO}", long_description)
long_description = re.sub(r"\]\((?!https?:)",
                          f"]({REPO}/blob/main/", long_description)

setup(
    name="naskit-torch",
    version="0.1.1",
    author="Mohamed Shahawy",
    author_email="envious-citizen.0s@icloud.com",
    description="A modular research toolkit for Neural Architecture Search",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url=REPO,
    packages=find_packages(include=["naskit", "naskit.*"]),
    license="MIT",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.7.0",
        "torchvision>=0.8.0",
        "numpy>=1.19.0",
        "matplotlib>=3.3.0",
        "networkx>=2.5",
        "scipy>=1.8.0",
        "pandas>=1.2.0",
        "Pillow>=8.0.0",
        "psutil>=5.8.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "black>=20.8b1",
            "isort>=5.7.0",
            "flake8>=3.9.0",
            "sphinx>=5.0.0",
            "furo",
            "sphinx-copybutton",
            "sphinx-design",
        ],
        "nasbench": [
            "nasbenchapi>=1.0.6",
        ],
    }
)
