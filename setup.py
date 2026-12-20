#!/usr/bin/env python3
"""Setup script for torch_gmm CUDA extension."""

import os
import setuptools


def _print_no_cuda_notice(reason):
    print(f"[torch_gmm] CUDA extension not built: {reason}")
    print("[torch_gmm] Falling back to PyTorch implementation for pairing ops.")
    print("[torch_gmm] To enable CUDA extension, install CUDA-enabled PyTorch and run: pip install -e .")


def get_build_ext_modules():
    try:
        import torch
        import torch.utils.cpp_extension as torch_cpp_ext
    except ImportError as exc:
        raise RuntimeError(
            "torch_gmm requires PyTorch to be installed before build. "
            "Please install PyTorch first, then run: pip install -e ."
        ) from exc

    if torch.backends.cuda.is_built() and torch.cuda.is_available():
        compile_args = {"cxx": ["-O3"], "nvcc": ["-O3", "--use_fast_math"]}
        if os.environ.get("CC", None) is not None:
            compile_args["nvcc"] = ["-ccbin", os.environ["CC"]] + compile_args["nvcc"]
        return [
            torch_cpp_ext.CUDAExtension(
                "torch_gmm._C",
                [
                    "csrc/torch_gmm.cpp",
                    "csrc/torch_gmm_kernel.cu",
                    "csrc/torch_gmm_local_agg.cu",
                    "csrc/torch_gof_local_agg.cu",
                    "csrc/torch_sqmm_local_agg.cu",
                ],
                extra_compile_args=compile_args,
            )
        ]

    if not torch.backends.cuda.is_built():
        _print_no_cuda_notice("installed PyTorch is CPU-only (no CUDA support)")
    elif not torch.cuda.is_available():
        _print_no_cuda_notice("CUDA runtime/GPU is not available in current environment")
    else:
        _print_no_cuda_notice("CUDA extension build prerequisites are not satisfied")

    return []


def get_build_ext():
    import torch.utils.cpp_extension as torch_cpp_ext

    return torch_cpp_ext.BuildExtension


if __name__ == '__main__':
    # Python 3.8 uses older setuptools without PEP 639 support.
    license_field = "license_expression" if int(setuptools.__version__.split(".")[0]) >= 77 else "license"
    setuptools.setup(
        name="torch_gmm",
        version="0.1.0",
        description="GPU-accelerated pair finding for Gaussian mixture models",
        author="FLM Opt Contributors",
        license_files=["LICENSE"],
        **{license_field: "LicenseRef-MITNC-1.0"},
        python_requires=">=3.8",
        packages=setuptools.find_packages(where="src"),
        package_dir={"": "src"},
        ext_modules=get_build_ext_modules(),
        cmdclass={"build_ext": get_build_ext()},
        install_requires=["torch>=2.0"],
    )
