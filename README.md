# Kano Precompiled Wheels Builder (`syncshio/kano-wheels`)

本目录是独立的预编译扩展包自动构建与发布仓库模板，可直接初始化并推送至 `https://github.com/syncshio/kano-wheels` 运行。

`@syncshio/kano-plugin-python-accelerators` 插件默认拉取该仓库最新 Release 下的 `manifest.json`（`releases/latest/download/manifest.json`），按执行端真实系统、Python ABI、PyTorch 次版本与 CUDA 构建标签自动匹配预编译轮子并携带 `#sha256=<digest>` 完成校验直装，让用户无需手动寻找或选择 `.whl` 文件。

## 收录范围与职责划分

| 包名                        | 来源策略                       | 说明                                                                                     |
| :-------------------------- | :----------------------------- | :--------------------------------------------------------------------------------------- |
| `triton` / `triton-windows` | 直接使用 PyPI 官方二进制包     | 插件侧按已装 PyTorch 次版本自动锁定区间（如 Torch 2.14 对应 `triton-windows>=3.8,<3.9`） |
| `onnxruntime-gpu`           | 直接使用 PyPI 官方二进制包     | 插件侧按 CUDA 12（`<1.27`）与 CUDA 13（`>=1.27`）自动分流，并清理互斥的 `onnxruntime`    |
| `xformers`                  | 直接使用 PyTorch 官方 wheel 源 | 插件侧按 `cu126` / `cu130` 匹配并严格锁定 `torch==<已装版本>`                            |
| `insightface`               | **本仓库编译发布**             | Windows `cp310`–`cp313` Cython 预编译包，免除用户安装 Visual Studio C++ 工具链           |
| `sageattention`             | **本仓库编译发布**             | 原生 `2.2.x` CUDA 内核轮子（Win + Linux）；仓库未命中时插件自动回退 `1.0.6` 免编译版     |
| `flash-attn`                | **本仓库编译发布**             | FlashAttention-2 原生 CUDA 轮子（Win + Linux，覆盖 Ampere / Ada / Hopper / Blackwell）   |
| `nunchaku`                  | **本仓库编译发布**             | SVDQuant 4-bit 扩散量化引擎原生轮子（Win + Linux）                                       |

## 快速初始化到新仓库

1. 在 GitHub 创建公开仓库 `syncshio/kano-wheels`（确保 Actions 权限开启 `Read and write permissions`）。
2. 将本目录内容作为新仓库根目录推送：
   ```bash
   cd tools/kano-wheels-builder
   git init
   git add .
   git commit -m "chore: init kano-wheels builder"
   git branch -M main
   git remote add origin https://github.com/syncshio/kano-wheels.git
   git push -u origin main
   ```
3. 在 GitHub 仓库的 **Actions → Build and Release Precompiled Wheels** 点击 **Run workflow**：
   - 首次建议先选 `packages = insightface,sageattention` 验证快速出包（几分钟至十几分钟完成），随后分批运行 `flash-attn` 与 `nunchaku`；
   - `publish-release` 任务会自动读取已有 Release 的 `manifest.json` 进行**增量合并**，分批编译不同包不会覆盖之前已发布的轮子条目。

## 安全与可验证性

- **无需 GPU 机器**：全部在 GitHub 官方托管的 `windows-latest` 与 `ubuntu-22.04`（保证 `glibc 2.35+` 广泛兼容）上通过官方 CUDA Toolkit 交叉编译，显式设置 `TORCH_CUDA_ARCH_LIST` 覆盖 RTX 30 / 40 / 50 系显卡，并限制 `MAX_JOBS=2` 防止编译内存溢出。
- **SLSA 构建溯源证明**：工作流集成 `actions/attest-build-provenance@v2`，每个 `.whl` 均可使用 `gh attestation verify <file.whl> --owner syncshio` 验证由 GitHub Actions 从公开源码构建。
- **SHA-256 强校验**：`scripts/generate-manifest.mjs` 为所有资产计算 SHA-256 并写入 `manifest.json` 与 PEP 503 `simple/` 索引，`uv pip install` 下载时自动核验哈希。

## 本地运行脚本测试

```bash
node --test scripts/generate-manifest.test.mjs
```
