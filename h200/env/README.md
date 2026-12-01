# Linux 离线环境

交付归档包含 Linux x86_64 的 CPython 3.11、固定版本 wheelhouse 及整包校验。H200 运行路径使用 PyTorch 2.8.0、CUDA 12.8 用户态库和 NCCL；宿主的 NVIDIA 驱动、网络和容器设备由计算节点提供。使用 `bash h200/env/install.sh WHEELHOUSE VENV` 安装，`PYTHON` 可指定 Python 3.11 解释器。要求 glibc 2.28 及以上。安装脚本离线检查文件哈希、依赖和 CUDA 可见性。

如需在其他联网中转机重建，运行 `python3 h200/env/fetch_wheels.py /path/to/wheelhouse`。该脚本可在 macOS 或 Linux 下载锁定的 Linux x86_64/CPython 3.11 二进制包。清单以 PyPI 发布物的 SHA-256 逐文件校验。运行机器若为 ARM，需要按该平台重新准备轮子和解释器。Hopper 上的量化前反向和各对比实现随代码交付。

## 没有系统 C 编译器的计算节点

首次启动 Triton 时，它需要 C 编译器为当前 Python 构建本地 CUDA 启动模块。节点已有可用的 `gcc` 或 `clang` 时，可直接使用系统编译器。其余节点可通过跳板机传入单独的 `resround-h200-compiler.tar.xz`。该文件是 Zig 0.13.0 的官方 Linux x86_64 归档，字节数为 47,082,308，SHA-256 为 `d45312e61ebcc48032b77bc4cf7fd6915c11fa16e4aad116b66c9468211230ea`。已核验官方发布摘要和 minisign 签名。解包后可查看 Zig 的 MIT 许可证（`LICENSE`）和各捆绑组件的许可证。[官方原包](https://ziglang.org/download/0.13.0/zig-linux-x86_64-0.13.0.tar.xz) · [官方发布索引](https://ziglang.org/download/index.json) · [签名公钥](https://ziglang.org/download/)

下面从包含 `ResRound/` 和编译器归档的交付目录执行。一次解包即可；每个节点启动训练前设置同一组绝对路径，并把编译缓存设在节点可写且允许加载共享库的本地磁盘。首次编译完成后，同节点的训练进程可复用缓存。

```bash
mkdir -p toolchains
tar -xJf resround-h200-compiler.tar.xz -C toolchains
export H200_ZIG="$(cd toolchains/zig-linux-x86_64-0.13.0 && pwd)/zig"
export CC="$(cd ResRound/h200/env && pwd)/zig-cc"
export RESROUND_BUILD_CACHE="${TMPDIR:-/tmp}/resround-build-$(id -u)"
mkdir -p -m 700 "$RESROUND_BUILD_CACHE"
export ZIG_GLOBAL_CACHE_DIR="$RESROUND_BUILD_CACHE/zig-global"
export ZIG_LOCAL_CACHE_DIR="$RESROUND_BUILD_CACHE/zig-local"
export TRITON_CACHE_DIR="$RESROUND_BUILD_CACHE/triton"
"$CC" --version
cd ResRound
H200_ACCEL=1 "$PYTHON" -m h200.tests.test_core --device cuda
```

`PYTHON` 对应主交接文档设置的虚拟环境解释器。Zig 提供本地 C 编译与链接；运行节点的 GPU 可见性和 CUDA 驱动库沿用集群配置。
