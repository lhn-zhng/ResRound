# Linux 离线环境

交付归档包含 Linux x86_64 的 CPython 3.11、固定版本 wheelhouse 及整包校验。H200 运行路径使用 PyTorch 2.8.0、CUDA 12.8 用户态库和 NCCL；宿主的 NVIDIA 驱动、网络和容器设备由计算节点提供。使用 `bash h200/env/install.sh WHEELHOUSE VENV` 安装，`PYTHON` 可指定 Python 3.11 解释器。要求 glibc 2.28 及以上。安装脚本离线检查文件哈希、依赖和 CUDA 可见性。

如需在其他联网中转机重建，运行 `python3 h200/env/fetch_wheels.py /path/to/wheelhouse`。该脚本可在 macOS 或 Linux 下载锁定的 Linux x86_64/CPython 3.11 二进制包。清单以 PyPI 发布物的 SHA-256 逐文件校验。运行机器若为 ARM，需要按该平台重新准备轮子和解释器。Hopper 上的量化前反向和各对比实现随代码交付。
