# Manga Image Translator v0.1.1

## 更新内容

- 修复 Docker 本地批量翻译中断时的退出报错。按 `Ctrl+C` 或执行 `docker stop` 时，程序会取消当前任务并正常退出。
- 图片完整写入后才会发布到输出路径。中断时会清理未完成图片的临时文件和调试缓存，保留已完成的图片。
- 使用相同输出目录重新运行时，默认跳过已完成的图片，从头处理未完成的图片。
- GitHub 源码现包含 OpenVINO / CPU 镜像的 Dockerfile、运行依赖以及 CPU 和 Intel 核显的 Compose 配置。

## Docker 镜像

```sh
docker pull admin233/manga-image-translator-with-openvino:0.1.1
```

[Docker Hub 镜像说明](https://hub.docker.com/r/admin233/manga-image-translator-with-openvino)
