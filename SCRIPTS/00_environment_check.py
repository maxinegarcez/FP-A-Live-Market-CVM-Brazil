# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 08:17:35 2026

@author: maxin
"""

# -*- coding: utf-8 -*-
"""
============================================================
PROJECT: FP&A LIVE MARKET - CVM BRAZIL
SCRIPT: 00 - ENVIRONMENT CHECK

PURPOSE:
    Validate Python environment, dependencies,
    project directories and graphics backend.
============================================================
"""

import sys
import platform
import importlib
import importlib.metadata as metadata
from pathlib import Path
from datetime import datetime


# ==========================================================
# 01. PROJECT CONFIGURATION
# ==========================================================

PROJECT_NAME = "FP&A Live Market - CVM Brazil"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DIRECTORIES = {
    "CONFIG": PROJECT_ROOT / "CONFIG",
    "INPUT": PROJECT_ROOT / "INPUT",
    "SCRIPTS": PROJECT_ROOT / "SCRIPTS",
    "OUTPUT": PROJECT_ROOT / "OUTPUT",
    "PLOTS": PROJECT_ROOT / "OUTPUT" / "PLOTS",
    "REPORTS": PROJECT_ROOT / "OUTPUT" / "REPORTS",
    "MODELS": PROJECT_ROOT / "OUTPUT" / "MODELS"
}


# ==========================================================
# 02. SYSTEM INFORMATION
# ==========================================================

print("=" * 85)
print(PROJECT_NAME.upper())
print("SCRIPT 00 - ENVIRONMENT CHECK")
print("=" * 85)

print(f"Execution date : {datetime.now():%Y-%m-%d %H:%M:%S}")
print(f"Python version : {sys.version.split()[0]}")
print(f"Python path    : {sys.executable}")
print(f"Environment    : {sys.prefix}")
print(f"OS             : {platform.platform()}")
print(f"Architecture   : {platform.machine()}")
print(f"Project root   : {PROJECT_ROOT}")


# ==========================================================
# 03. DIRECTORY VALIDATION
# ==========================================================

print("\n" + "=" * 85)
print("PROJECT DIRECTORY VALIDATION")
print("=" * 85)

missing_directories = []

for name, path in DIRECTORIES.items():

    if path.is_dir():
        status = "OK"

    else:
        status = "NOT FOUND"
        missing_directories.append(name)

    print(f"{name:<15} {status:<15} {path}")


# ==========================================================
# 04. LIBRARY CONFIGURATION
# ==========================================================

LIBRARIES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "requests": "requests",
    "yfinance": "yfinance",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "scikit-learn": "sklearn",
    "statsmodels": "statsmodels",
    "xgboost": "xgboost",
    "dash": "dash",
    "openpyxl": "openpyxl",
    "pyarrow": "pyarrow",
    "spyder-kernels": "spyder_kernels"
}


# ==========================================================
# 05. DEPENDENCY VALIDATION
# ==========================================================

print("\n" + "=" * 85)
print("PYTHON LIBRARY VALIDATION")
print("=" * 85)

print(f"{'LIBRARY':<22} {'VERSION':<18} {'STATUS'}")
print("-" * 85)

installed = []
missing = []
failed = []

for package, module in LIBRARIES.items():

    try:

        version = metadata.version(package)

    except metadata.PackageNotFoundError:

        missing.append(package)

        print(
            f"{package:<22} "
            f"{'-':<18} "
            "NOT INSTALLED"
        )

        continue

    try:

        importlib.import_module(module)

        installed.append(package)

        print(
            f"{package:<22} "
            f"{version:<18} "
            "OK"
        )

    except Exception as error:

        failed.append(package)

        print(
            f"{package:<22} "
            f"{version:<18} "
            f"IMPORT ERROR: {error}"
        )


# ==========================================================
# 06. GRAPHICS BACKEND
# ==========================================================

print("\n" + "=" * 85)
print("GRAPHICS CONFIGURATION")
print("=" * 85)

try:

    import matplotlib

    print(f"Matplotlib version : {matplotlib.__version__}")
    print(f"Graphics backend   : {matplotlib.get_backend()}")
    print(f"Plots directory    : {DIRECTORIES['PLOTS']}")

except Exception as error:

    print(f"Graphics validation error: {error}")


# ==========================================================
# 07. EXECUTION SUMMARY
# ==========================================================

print("\n" + "=" * 85)
print("ENVIRONMENT VALIDATION SUMMARY")
print("=" * 85)

print(f"Libraries validated : {len(LIBRARIES)}")
print(f"Libraries available : {len(installed)}")
print(f"Libraries missing   : {len(missing)}")
print(f"Import errors       : {len(failed)}")
print(f"Missing directories : {len(missing_directories)}")

if missing:

    print("\nMISSING LIBRARIES:")

    for package in missing:
        print(f"  - {package}")

if failed:

    print("\nLIBRARIES WITH IMPORT ERRORS:")

    for package in failed:
        print(f"  - {package}")

if missing_directories:

    print("\nMISSING DIRECTORIES:")

    for directory in missing_directories:
        print(f"  - {directory}")

if not missing and not failed and not missing_directories:

    print("\nSTATUS: ENVIRONMENT VALIDATED")

else:

    print("\nSTATUS: REVIEW REQUIRED")

print("\nNo libraries installed or updated.")
print("No project files modified.")
print("No external data downloaded.")

print("=" * 85)
print("SCRIPT 00 - COMPLETED")
print("=" * 85)