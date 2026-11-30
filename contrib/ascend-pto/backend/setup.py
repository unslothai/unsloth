from pathlib import Path
from setuptools import Distribution, setup


class PlatformDistribution(Distribution):
    def has_ext_modules(self):
        return True


pkg = Path("src/unsloth_pto_backend")
files = [str(p.relative_to(pkg)) for p in (pkg / "entry").rglob("*") if p.is_file()]
setup(
    name = "unsloth-pto-decoder-local",
    version = "0.0.1.dev96+owned.4.h16.p05.scope2.reloc2",
    packages = ["unsloth_pto_backend"],
    package_dir = {"": "src"},
    package_data = {"unsloth_pto_backend": files},
    distclass = PlatformDistribution,
    python_requires = ">=3.11,<3.12",
    install_requires = [
        "unsloth-pto-tokens==0.0.1.dev96+owned.4",
        "torch==2.6.0",
        "torch-npu==2.6.0.post3",
        "transformers==4.56.2",
        "peft==0.18.0",
        "safetensors==0.8.0",
    ],
)
