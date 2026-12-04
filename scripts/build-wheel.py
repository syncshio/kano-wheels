#!/usr/bin/env python3
"""
Deterministic cross-platform wheel builder for syncshio/kano-wheels.

Supports:
  - insightface (Cython C++ extension, Torch/CUDA-independent)
  - sageattention (2.2.x CUDA + Triton attention kernels via Windows/Linux compatible setup)
  - flash-attn (Dao-AILab FlashAttention-2 v2.8.3 CUDA kernels)
  - nunchaku (SVDQuant 4-bit diffusion CUDA kernels)
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path


UPSTREAM_REPOS: dict[str, tuple[str, str]] = {
    "insightface": ("https://github.com/deepinsight/insightface.git", "master"),
    "sageattention": ("https://github.com/woct0rdho/SageAttention.git", "main"),
    "flash-attn": ("https://github.com/Dao-AILab/flash-attention.git", "main"),
    "nunchaku": ("https://github.com/nunchux-ai/nunchaku.git", "main"),
}


def is_windows() -> bool:
    return platform.system().lower().startswith("win")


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


def flash_attn_cuda_archs(cuda_tag: str) -> str:
    """
    Selects FlashAttention-2 SM targets (80 covers Ampere/Ada, 90 Hopper, 120 Blackwell).
    Skips datacenter-only sm_100 so 4-vCPU CI jobs finish reliably within runner limits.
    """
    match = re.match(r"^cu(\d+)$", cuda_tag.lower())
    if match:
        digits = match.group(1)
        major = int(digits[:2]) if len(digits) >= 3 else int(digits)
        minor = int(digits[2:]) if len(digits) >= 3 else 0
        if major > 12 or (major == 12 and minor >= 8):
            return "80;90;120"
    return "80;90"


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def force_rmtree(path: Path) -> None:
    if not path.exists():
        return

    def _on_rm_error(func, target, _exc_info):
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_on_rm_error)


def create_short_work_dir() -> Path:
    """
    Uses a short root directory on Windows (e.g. D:\\w\\<pid>) so deep CUDA/CUTLASS
    object paths never hit the legacy 260-character MAX_PATH limit.
    """
    pid = os.getpid()
    if is_windows():
        base = Path("D:/w") if Path("D:/").exists() else Path("C:/w")
    else:
        base = Path("/tmp/kw")
    work_dir = base / str(pid)
    if work_dir.exists():
        force_rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


def prepare_linux_cuda_stubs(work_dir: Path, env: dict[str, str]) -> None:
    """
    Exposes libcuda.so from CUDA stubs to the linker on headless Linux CI runners
    (needed by extensions such as SageAttention sm90 that link with -lcuda),
    without baking the stub directory into runtime RPATH.
    """
    if is_windows():
        return
    candidates = []
    for key in ("CUDA_HOME", "CUDA_PATH"):
        val = env.get(key)
        if val:
            candidates.append(Path(val) / "lib64" / "stubs" / "libcuda.so")
    candidates.append(Path("/usr/local/cuda/lib64/stubs/libcuda.so"))

    stub_so = next((p for p in candidates if p.exists()), None)
    if not stub_so:
        return

    stubs_dir = work_dir / "cuda-stubs"
    stubs_dir.mkdir(parents=True, exist_ok=True)
    for name in ("libcuda.so", "libcuda.so.1"):
        link = stubs_dir / name
        if not link.exists():
            link.symlink_to(stub_so)

    prev_lib_path = env.get("LIBRARY_PATH", "")
    env["LIBRARY_PATH"] = f"{stubs_dir}:{prev_lib_path}" if prev_lib_path else str(stubs_dir)
    prev_ldflags = env.get("LDFLAGS", "")
    env["LDFLAGS"] = f"-L{stubs_dir} {prev_ldflags}".strip()


def record_digest(data: bytes) -> str:
    b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def retag_local_version(wheel_dir: Path, local_tag: str) -> None:
    """
    Normalizes the PEP 440 local version tag on built CUDA/Torch ABI wheels
    (e.g. +cu126torch2.14, replacing missing or dotted tags like +cu12.6torch2.14)
    and recomputes .dist-info/RECORD hashes so uv/pip strict verification passes.
    """
    for whl in list(wheel_dir.glob("*.whl")):
        stem_parts = whl.name[:-4].split("-")
        if len(stem_parts) < 5:
            continue
        dist_name, old_ver = stem_parts[0], stem_parts[1]
        base_ver = old_ver.split("+", 1)[0]
        new_ver = f"{base_ver}+{local_tag}"
        if old_ver == new_ver:
            continue

        new_name = "-".join([dist_name, new_ver, *stem_parts[2:]]) + ".whl"
        target_whl = wheel_dir / new_name

        unpack_dir = wheel_dir / f"_repack_{dist_name}"
        if unpack_dir.exists():
            shutil.rmtree(unpack_dir)
        unpack_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(whl, "r") as zf:
                zf.extractall(unpack_dir)

            old_dist_info = next(unpack_dir.glob("*.dist-info"), None)
            new_dist_info_name = f"{dist_name}-{new_ver}.dist-info"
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

                new_dist_info = unpack_dir / new_dist_info_name
                if old_dist_info != new_dist_info:
                    old_dist_info.rename(new_dist_info)
            else:
                new_dist_info = unpack_dir / new_dist_info_name
                new_dist_info.mkdir(parents=True, exist_ok=True)

            record_path = new_dist_info / "RECORD"
            if record_path.exists():
                record_path.unlink()

            rows: list[list[str]] = []
            all_files = sorted(p for p in unpack_dir.rglob("*") if p.is_file())
            for file_path in all_files:
                rel = file_path.relative_to(unpack_dir).as_posix()
                raw = file_path.read_bytes()
                rows.append([rel, record_digest(raw), str(len(raw))])
            rows.append([f"{new_dist_info_name}/RECORD", "", ""])

            with record_path.open("w", encoding="utf-8", newline="\n") as rf:
                writer = csv.writer(rf, lineterminator="\n")
                writer.writerows(rows)

            with zipfile.ZipFile(target_whl, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
                for file_path in sorted(p for p in unpack_dir.rglob("*") if p.is_file()):
                    out_zf.write(file_path, file_path.relative_to(unpack_dir).as_posix())
        finally:
            shutil.rmtree(unpack_dir, ignore_errors=True)

        whl.unlink()
        print(f"Retagged wheel -> {target_whl.name}", flush=True)


def clone_source(package: str, repo_url: str, git_ref: str, src_root: Path, env: dict[str, str]) -> None:
    git_base = ["git", "-c", "core.longpaths=true", "-c", "core.autocrlf=false"]
    try:
        run([*git_base, "clone", "--depth", "1", "--branch", git_ref, repo_url, str(src_root)], env=env)
    except subprocess.CalledProcessError:
        if src_root.exists():
            shutil.rmtree(src_root, ignore_errors=True)
        run([*git_base, "clone", repo_url, str(src_root)], env=env)
        run([*git_base, "checkout", git_ref], cwd=src_root, env=env)

    if package == "flash-attn":
        # FlashAttention main CUDA path only needs CUTLASS headers; skip ROCm submodules
        run(
            [*git_base, "submodule", "update", "--init", "--depth", "1", "csrc/cutlass"],
            cwd=src_root,
            env=env,
        )
        force_rmtree(src_root / ".git")
        return

    try:
        run(
            [*git_base, "submodule", "update", "--init", "--recursive", "--depth", "1"],
            cwd=src_root,
            env=env,
        )
    except subprocess.CalledProcessError:
        run([*git_base, "submodule", "update", "--init", "--recursive"], cwd=src_root, env=env)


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

    work_dir = create_short_work_dir()
    try:
        env = os.environ.copy()
        env["PIP_NO_INPUT"] = "1"
        env["FORCE_CUDA"] = "1"
        env["MAX_JOBS"] = str(args.max_jobs)
        env["EXT_PARALLEL"] = str(args.max_jobs)
        env["NVCC_THREADS"] = "2"

        if is_windows():
            tmp_dir = work_dir / "t"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            env["TEMP"] = str(tmp_dir)
            env["TMP"] = str(tmp_dir)
            env["DISTUTILS_USE_SDK"] = "1"
            existing_prepend = env.get("NVCC_PREPEND_FLAGS", "").strip()
            if "-allow-unsupported-compiler" not in existing_prepend:
                env["NVCC_PREPEND_FLAGS"] = f"{existing_prepend} -allow-unsupported-compiler".strip()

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
                "psutil",
            ],
            env=env,
        )

        is_cuda_ext = args.package != "insightface"
        torch_mm = ".".join(args.torch_version.split(".")[:2])

        if is_cuda_ext:
            prepare_linux_cuda_stubs(work_dir, env)
            torch_index = f"https://download.pytorch.org/whl/{args.cuda_tag}"
            run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-cache-dir",
                    f"torch=={args.torch_version}+{args.cuda_tag}",
                    "--index-url",
                    torch_index,
                    "--extra-index-url",
                    "https://pypi.org/simple",
                ],
                env=env,
            )
            run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import torch; from torch.utils import cpp_extension; "
                        "print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda, "
                        "'CUDA_HOME:', cpp_extension.CUDA_HOME)"
                    ),
                ],
                env=env,
            )

            env["TORCH_CUDA_ARCH_LIST"] = cuda_arch_list(args.cuda_tag)
            if args.package == "sageattention":
                env["SAGEATTENTION_FORCE_BUILD"] = "TRUE"
                env["SAGEATTENTION_WHEEL_VERSION_SUFFIX"] = f"+{args.cuda_tag}torch{torch_mm}"
            elif args.package == "flash-attn":
                env["BUILD_TARGET"] = "cuda"
                env["FLASH_ATTENTION_FORCE_BUILD"] = "TRUE"
                env["FLASH_ATTENTION_SKIP_CK_BUILD"] = "TRUE"
                env["FLASH_ATTN_CUDA_ARCHS"] = flash_attn_cuda_archs(args.cuda_tag)
            elif args.package == "nunchaku":
                env["NUNCHAKU_INSTALL_MODE"] = "ALL"
                env["NUNCHAKU_BUILD_WHEELS"] = "1"
                # nunchaku setup.py already passes --threads=len(sm_targets) (4-6) per nvcc;
                # cap outer Ninja jobs to 1 so 6-target cu130 builds do not exceed runner RAM.
                env["MAX_JOBS"] = "1"

        src_root = work_dir / "s"
        clone_source(args.package, repo_url, git_ref, src_root, env)

        build_subdir = src_root / "python-package" if args.package == "insightface" else src_root
        stage_dir = work_dir / "w"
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
    finally:
        force_rmtree(work_dir)


if __name__ == "__main__":
    main()
