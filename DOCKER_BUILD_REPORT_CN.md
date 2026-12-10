# Docker OpenVINO v0.1 构建验证记录

验证日期：2026-11-14（Asia/Shanghai）。

## 镜像

- 本地标签：`manga-translator:v0.1-openvino`
- 最终镜像标识：`sha256:196b1c198b9ebb795deb27e5bc2071421ffaf853cb6d1943e830d60b87878385`
- 基础镜像：官方 `openvino/ubuntu22_runtime:2026.2.1`，Dockerfile 固定 digest。
- Python 3.10；OpenVINO 2026.2.1；PyTorch 2.12.1+cpu。
- `docker image ls` 当前显示 4.23 GB；`docker image inspect .Size` 为 1,044,500,691 字节。
  两者是 Docker Desktop/containerd 的不同统计口径，不将 inspect 数字当作最终磁盘占用承诺。
- 容器内 `/opt/venv` 约 1.9 GiB，应用源码资源约 11 MiB。
- 裁剪脚本在最终复制前移除约 467.3 MiB，另卸载 Cython。
- 不含 CUDA 版 PyTorch、NVIDIA Python 包、CUDA/TensorRT ONNX execution provider。
  根据用户确认，保留 Rust 扩展直接链接的 `libcudnn-3b68ea68.so.9`（144 KiB），不安装 CUDA Toolkit。
- 不包含测试工具、编译工具、Git、模型权重、字体二进制、GUI 或 Node 环境。

## 通过的检查

- 干净基础镜像拉取、分阶段构建及最终导出。
- 最终镜像 `pip check`。
- 普通运行用户下 Rust `Session(None)` 初始化。
- OpenVINO CPU 真实算子推理及结果校验。
- CPU PyTorch、无 NVIDIA 包、无 CUDA/TensorRT provider、无 Git/GCC 检查。
- 容器内完整回归：153 passed，135 warnings（pytest XML：`docker-pytest.xml`）。
- 真实默认检测器与 48px CTC OCR 权重：纯 CPU CLI 和 `--use-igpu` + `MANGA_OPENVINO_DEVICE=CPU`
  均识别出合成图片中的 `HELLO WORLD`，输出图片尺寸正确。
  OpenVINO 日志明确显示检测器和 OCR 的 execution devices 为 CPU。
- 三个指定挂载目录可由默认 `openvino` 用户写入；CPU 与 Linux 核显 Compose 配置校验通过。
- 网页后端携带 `--start-instance --use-igpu` 实际启动，OpenAPI 返回 HTTP 200。
- 最终镜像未声明额外匿名卷。

## 验证范围

真实模型测试采用 original 翻译器与禁用渲染配置，验证检测/OCR/CLI 输入输出，
不验证收费翻译 API、在线翻译质量或所有预训练模型组合。回归测试覆盖相应模拟网络和排版逻辑。
权重与测试依赖仅放入临时 QA 容器，未打包到最终镜像。

本机 Intel HD Graphics 630 / Windows Docker Desktop：即使映射 `/dev/dxg` 和 WSL 库，
官方基础镜像仍仅枚举 CPU。真实 Intel GPU 推理未通过本机验收，需在受支持机器上补测。
这不影响已通过的 CPU 与 OpenVINO CPU 路径。

Docker Desktop 曾在导出后解包时报一次缺失父快照；保留缓存重试后构建成功，
未清理用户已有镜像、容器或全局构建缓存。
