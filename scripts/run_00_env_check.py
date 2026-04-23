#!/usr/bin/env python3
"""Environment sanity check — run first, must pass before anything else."""
import sys
import importlib


def check(name: str, attr: str | None = None, min_version: str | None = None) -> None:
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "unknown")
        if attr:
            version = getattr(mod, attr, version)
        status = "OK"
        if min_version and version != "unknown":
            from packaging.version import Version
            if Version(str(version)) < Version(min_version):
                status = f"WARN (need >={min_version})"
        print(f"  {name:<30} {str(version):<15} {status}")
    except ImportError:
        print(f"  {name:<30} {'MISSING':<15} FAIL")
        return False
    return True


print("\n=== MDCA Environment Check ===\n")
print(f"  {'Package':<30} {'Version':<15} Status")
print(f"  {'-'*58}")

ok = True
ok &= check("torch")
ok &= check("pytorch_lightning")
ok &= check("torch_geometric")
ok &= check("cvxpy")
ok &= check("cvxpylayers")
ok &= check("omegaconf")
ok &= check("numpy")
ok &= check("pandas")
ok &= check("transformers")
ok &= check("sklearn", "sklearn.__version__")
ok &= check("rich")

import torch
print(f"\n  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA device:    {torch.cuda.get_device_name(0)}")
    print(f"  CUDA version:   {torch.version.cuda}")

print()
if ok:
    print("All packages found. Ready to proceed.")
    sys.exit(0)
else:
    print("Some packages missing. Run: pip install -r requirements.txt")
    sys.exit(1)
