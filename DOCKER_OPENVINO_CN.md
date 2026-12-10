# Docker OpenVINO / CPU 运行环境

基础镜像固定为官方 `openvino/ubuntu22_runtime:2026.2.1`，并锁定 digest。
镜像仅支持 CPU 与 OpenVINO；不安装 CUDA Toolkit、CUDA 版 PyTorch 或 NVIDIA Python 包。
保留 Rust wheel 直接链接的 cuDNN 小型动态库以保证导入；删除 CUDA/TensorRT execution provider。
PyTorch CPU 保留用于原版模型、预处理和首次 OpenVINO 模型转换。

## 构建

```powershell
docker build --target runtime -t manga-translator:0.1.1-openvino .
```

## 本地批量运行

在本目录创建 `config`、`imgs`、`imgs-translated` 三个目录，将配置保存为
`config/config-example.json`（可复制 `examples/config-openvino-ctc.json`）。

```powershell
docker compose -f compose.openvino.yml run --rm translator
```

本地批量翻译可用 Ctrl+C 或 `docker stop` 停止。下次使用相同的输出目录运行时，
会跳过已经写出的图片，并从头处理尚未写出的图片。
更新代码后先执行 `docker compose -f compose.openvino.yml build translator` 重建镜像。

CPU 为默认模式。原版 CLI 参数直接放在镜像名或 Compose 服务名之后。
例如原生 Linux 核显运行：

```bash
export RENDER_GID=$(stat -c '%g' /dev/dri/renderD128)
docker compose -f compose.openvino.yml -f compose.igpu.yml run --rm translator
```

只有三个宿主目录挂载：

```yaml
volumes:
  - ./config:/config
  - ./imgs:/imgs
  - ./imgs-translated:/imgs-translated
```

模型和字体不打包进镜像，也不写入 `/config`。首次使用联网下载到容器内部，
转换和编译也在运行时完成。删除容器（包括 `run --rm`）后这些内容丢失。
如需在多次运行间复用，使用 `docker compose ... up` 和 `start` 保留同一个容器；
`down` 或重建容器仍会丢失。不声明额外匿名卷。

核显模式由 `--use-igpu` 启用。该开关仍遵循 v0.1 的 CPU 固定策略和 CPU 回退；
不保证全部模型在 GPU 上运行。仅用 OpenVINO CPU 可设置 `MANGA_OPENVINO_DEVICE=CPU`
并传入 `--use-igpu`，不需要 GPU 设备映射。

镜像以官方 `openvino` 用户（UID 1000）运行。原生 Linux 上三个挂载目录应允许该 UID 写入。
密钥可通过 `docker run --env-file` 或 Compose `env_file` 提供，不打包进镜像。

## 网页后端

复用同一 runtime 镜像，覆盖入口，启动原有服务器：

```powershell
docker run --rm -p 8000:8000 --entrypoint python manga-translator:0.1.1-openvino server/main.py --host 0.0.0.0 --port 8000 --start-instance
```

可追加 `--use-igpu`，并配置宿主 GPU 设备映射。网页后端的配置仍通过原有 API 请求提供；
上述 `--config-file` 是 `local` 命令的参数。前端沿用 `front/Dockerfile` 单独构建。

## 精简范围

最终镜像不包含构建工具、Git、测试、桌面 GUI、训练资料、前端 Node 环境、模型权重和字体二进制。
使用 headless OpenCV。未安装 GIMP，依赖 GIMP 的 XCF 导出不在本精简镜像支持范围；
常规图片导出保留。4-bit CUDA 量化翻译模型不支持；在线翻译与 CPU 可用模型按原配置使用。

## Windows / WSL2

Linux 的 `/dev/dri` 配置不能直接用于 Docker Desktop。WSL 需要 `/dev/dxg`
及 `/usr/lib/wsl` 库映射，并且硬件和驱动本身必须支持 WSL 计算。
本机 HD Graphics 630 在官方基础镜像中仅枚举到 CPU，即使映射 `/dev/dxg` 也是如此。
因此本机可验证 CPU 和 OpenVINO CPU，无法完成真实核显推理验收。
Intel legacy 平台支持表：https://github.com/intel/compute-runtime/blob/master/documentation/LEGACY_PLATFORMS.md

## 构建验证

实测结果与镜像大小见 [DOCKER_BUILD_REPORT_CN.md](DOCKER_BUILD_REPORT_CN.md)。
容器内 153 项回归测试通过，真实检测/OCR 权重已验证 CPU 和 OpenVINO CPU 两条 CLI 流程。
