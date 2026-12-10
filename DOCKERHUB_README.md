# Manga Image Translator with OpenVINO

漫画图片翻译工具的 OpenVINO / CPU 专用 Docker 镜像，提供文字检测、OCR、翻译、修复与排版功能。
基于 v0.1 分支，保留原项目的命令行和 JSON 配置方式，通过 `--use-igpu` 启用 OpenVINO。

## 0.1.1 更新日志

- 修复 Docker 本地批量翻译中断时的退出报错。按 `Ctrl+C` 或执行 `docker stop` 时，程序会取消当前任务并正常退出。
- 图片完整写入后才会发布到输出路径。中断时会清理未完成图片的临时文件和调试缓存，保留已完成的图片。
- 使用相同输出目录重新运行时，默认跳过已完成的图片，从头处理未完成的图片。

## 源码与原项目

- 原项目 GitHub：https://github.com/zyddnys/manga-image-translator
- 本项目 GitHub：https://github.com/lubenweinb728/manga-image-translator
- 本项目 v0.1 发布：https://github.com/lubenweinb728/manga-image-translator/releases/tag/v0.1

镜像：`admin233/manga-image-translator-with-openvino:0.1.1`

采用官方 `openvino/ubuntu22_runtime:2026.2.1`，搭配 Python 3.10 和 CPU 版 PyTorch。
支持纯 CPU 与 OpenVINO，不提供 CUDA 加速。`--use-igpu` 沿用本项目设备规则，部分模型固定在 CPU 上运行，其他阶段保留 CPU 回退，并非所有阶段都使用核显。

## 快速开始（CPU）

在工作目录准备以下文件夹：

```text
config/
  config-example.json
imgs/
imgs-translated/
```

将待处理图片放入 `imgs`，将 JSON 配置保存为 `config/config-example.json`。
配置可参考本项目的 [示例配置](https://github.com/lubenweinb728/manga-image-translator/blob/v0.1/examples/config-openvino-ctc.json) 和 [中文说明](https://github.com/lubenweinb728/manga-image-translator/blob/v0.1/README_CN.md)。
示例未指定的配置沿用程序默认值；使用在线翻译服务时，请按原项目说明配置相应 API 密钥。

创建 `compose.yml`：

```yaml
services:
  translator:
    image: admin233/manga-image-translator-with-openvino:0.1.1
    init: true
    volumes:
      - ./config:/config
      - ./imgs:/imgs
      - ./imgs-translated:/imgs-translated
    command:
      - local
      - -i
      - /imgs
      - -o
      - /imgs-translated
      - --config-file=/config/config-example.json
```

运行：

```bash
docker compose pull
docker compose up
```

结果写入 `imgs-translated`。修改配置或添加图片后，可用 `docker compose start -a` 再次运行保留的容器。
如需传入 API 密钥，可按需在服务中添加 `env_file: .env`，或使用 Docker 的 `--env-file`；不要将密钥写入公开配置。

## Intel 核显 / OpenVINO（原生 Linux）

宿主机需有支持目标 Intel GPU 的驱动，并提供 `/dev/dri`。以下命令在当前工作目录运行：

```bash
docker run --rm \
  --device /dev/dri:/dev/dri \
  --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  -v "$PWD/config:/config" \
  -v "$PWD/imgs:/imgs" \
  -v "$PWD/imgs-translated:/imgs-translated" \
  admin233/manga-image-translator-with-openvino:0.1.1 \
  local -i /imgs -o /imgs-translated \
  --config-file=/config/config-example.json --use-igpu
```

若实际 GPU render 节点不同，请相应调整 `renderD128`。使用 Compose 时，同样添加设备映射、对应设备组 GID，并在 `command` 中增加 `--use-igpu`。

- 不加 `--use-igpu`：沿用纯 CPU 路径。
- 加 `--use-igpu`：启用支持模型的 OpenVINO 路径。
- 若只想使用 OpenVINO CPU：设置环境变量 `MANGA_OPENVINO_DEVICE=CPU` 并传入 `--use-igpu`，无需映射 GPU。
- 本镜像不支持 `--use-gpu`、`--use-gpu-limited`。

## 使用须知

- 仅持久化上述三个目录。模型权重和字体首次使用时联网下载到容器内部，不包含在镜像中。
- 停止并重新启动同一个容器可复用下载内容；`docker compose down`、重建容器或 `docker run --rm` 退出后会丢失容器内的模型与缓存，下次需要重新下载。
- 镜像默认以 UID 1000 的 `openvino` 用户运行，Linux 挂载目录需允许该用户读写。
- Windows Docker Desktop / WSL2 的 Intel GPU 透传取决于硬件和驱动，不能直接使用上述 Linux `/dev/dri` 命令。本机 HD Graphics 630 仅验证通过 CPU 与 OpenVINO CPU，未完成容器内核显推理验证。
- 精简 runtime 不包含桌面 GUI、模型权重、前端 Node 环境和 GIMP；依赖 GIMP 的 XCF 导出不包含在本镜像中。
- 已通过 153 项容器回归测试，并验证真实默认检测器与 CTC OCR 的 CPU / OpenVINO CPU 图片输入输出；在线翻译服务和全部硬件型号未逐一验证。

## 许可证

源代码沿用原项目 GPL-3.0；模型、字体和第三方依赖遵循各自许可证。完整说明请参阅上述 GitHub 仓库。
