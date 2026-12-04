#!/usr/bin/env python3
"""
Deterministic cross-platform wheel builder for syncshio/kano-wheels.

Supports:
  - insightface (Cython C++ extension, Torch/CUDA-independent)
  - sageattention (2.2.x CUDA + Triton attention kernels)
  - flash-attn (Dao-AILab FlashAttention-2 CUDA kernels)
  - nunchaku (MIT Han Lab SVDQuant 4-bit diffusion CUDA kernels)
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


UPSTREAM_REPOS: dict[str, tuple[str, str]] = {
    "insightface": ("https://github.com/deepinsight/insightface.git", "master"),
    "sageattention": ("https://github.com/thu-ml/SageAttention.git", "main"),
    "flash-attn": ("https://github.com/Dao-AILab/flash-attention.git", "v2.7.4.post1"),
    "nunchaku": ("https://github.com/nunchaku-tech/nunchaku.git", "main"),
}


def cuda_arch_list(cuda_tag: str) -> str:
    """
    Selects safe SM targets per CUDA toolkit version:
      - CUDA <= 12.6: Ampere (8.0, 8.6), Ada (8.9), Hopper (9.0)
      - CUDA >= 12.8 / 13.0: adds Blackwell (12.0)
    """
    match = re.match(r"^cu(\d+)$", cuda_tag.lower())
    if not match:
        return "8.0;8.6;8.9;9.0"
    digits = match.group(1)
    major = int(digits[:2]) if len(digits) >= 3 else int(digits)
    minor = int(digits[2:]) if len(digits) >= 3 else 0
    if major > 12 or (major == 12 and minor >= 8):
        return "8.0;8.6;8.9;9.0;12.0"
    return "8.0;8.6;8.9;9.0"


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def retag_local_version(wheel_dir: Path, local_tag: str) -> None:
    """
    Ensures CUDA/Torch ABI wheels carry a distinct PEP 440 local version tag
    (e.g. +cu126torch2.14) if upstream setup.py did not already append one,
    so multiple Torch/CUDA variants coexist cleanly in a single GitHub Release.
    """
    for whl in list(wheel_dir.glob("*.whl")):
        stem_parts = whl.name[:-4].split("-")
        if len(stem_parts) < 5 or "+" in stem_parts[1]:
            continue
        dist_name, base_ver = stem_parts[0], stem_parts[1]
        new_ver = f"{base_ver}+{local_tag}"
        new_name = "-".join([dist_name, new_ver, *stem_parts[2:]]) + ".whl"
        target_whl = wheel_dir / new_name

        with tempfile.TemporaryDirectory() as unpack_tmp:
            tmp_path = Path(unpack_tmp)
            with zipfile.ZipFile(whl, "r") as zf:
                zf.extractall(tmp_path)

            old_dist_info = next(tmp_path.glob(f"{dist_name}-{base_ver}.dist-info"), None)
            if old_dist_info:
                meta_file = old_dist_info / "METADATA"
                if meta_file.exists():
                    text = meta_file.read_text(encoding="utf-8")
                    text = re.sub(
                        r"^Version:\s*.+$",
                        f"Version: {new_ver}",
                        text,
                        count=1,
                        flags=re.MULTILINE,
                    )
                    meta_file.write_text(text, encoding="utf-8")
                new_dist_info = tmp_path / f"{dist_name}-{new_ver}.dist-info"
                old_dist_info.rename(new_dist_info)

            with zipfile.ZipFile(target_whl, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
                for file_path in sorted(tmp_path.rglob("*")):
                    if file_path.is_file():
                        out_zf.write(file_path, file_path.relative_to(tmp_path).as_posix())

        whl.unlink()
        print(f"Retagged wheel -> {target_whl.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build precompiled AI accelerator wheel")
    parser.add_argument("--package", required=True, choices=list(UPSTREAM_REPOS.keys()))
    parser.add_argument("--ref", default="", help="Optional git tag/commit override")
    parser.add_argument(
        "--torch-version", default="2.14.0", help="Exact base PyTorch version (e.g. 2.14.0)"
    )
    parser.add_argument(
        "--cuda-tag", default="cu126", help="PyTorch CUDA wheel tag (cu126, cu128, cu130)"
    )
    parser.add_argument(
        "--output-dir", default="dist-wheels", help="Output directory for built .whl"
    )
    parser.add_argument("--max-jobs", default="2", help="Parallel NVCC/C++ compile jobs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_url, default_ref = UPSTREAM_REPOS[args.package]
    git_ref = args.ref.strip() or default_ref

    env = os.environ.copy()
    env["PIP_NO_INPUT"] = "1"
    env["FORCE_CUDA"] = "1"
    env["MAX_JOBS"] = str(args.max_jobs)
    env["NVCC_THREADS"] = "2"
    if platform.system().lower().startswith("win"):
        env["DISTUTILS_USE_SDK"] = "1"

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "pip",
            "setuptools",
            "wheel",
            "packaging",
            "ninja",
            "cython",
            "numpy",
        ]
    )

    is_cuda_ext = args.package != "insightface"
    torch_mm = ".".join(args.torch_version.split(".")[:2])

    if is_cuda_ext:
        torch_index = f"https://download.pytorch.org/whl/{args.cuda_tag}"
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                f"torch=={args.torch_version}+{args.cuda_tag}",
                "--index-url",
                torch_index,
                "--extra-index-url",
                "https://pypi.org/simple",
            ],
            env=env,
        )
        env["TORCH_CUDA_ARCH_LIST"] = cuda_arch_list(args.cuda_tag)
        env["SAGEATTENTION_FORCE_BUILD"] = "TRUE"
        env["FLASH_ATTENTION_FORCE_BUILD"] = "TRUE"

    with tempfile.TemporaryDirectory() as tmp:
        src_root = Path(tmp) / "src"
        run(["git", "clone", "--recurse-submodules", repo_url, str(src_root)], env=env)
        run(["git", "checkout", git_ref], cwd=src_root, env=env)
        run(["git", "submodule", "update", "--init", "--recursive"], cwd=src_root, env=env)

        build_subdir = src_root / "python-package" if args.package == "insightface" else src_root
        stage_dir = Path(tmp) / "wheels"
        stage_dir.mkdir(parents=True, exist_ok=True)

        run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                ".",
                "--no-build-isolation",
                "--no-deps",
                "--wheel-dir",
                str(stage_dir),
            ],
            cwd=build_subdir,
            env=env,
        )

        if is_cuda_ext:
            retag_local_version(stage_dir, f"{args.cuda_tag}torch{torch_mm}")

        built = list(stage_dir.glob("*.whl"))
        if not built:
            raise RuntimeError(f"No .whl produced for {args.package}")
        for whl in built:
            dest = out_dir / whl.name
            shutil.copy2(whl, dest)
            print(f"Built wheel ready: {dest}", flush=True)


if __name__ == "__main__":
    main()
