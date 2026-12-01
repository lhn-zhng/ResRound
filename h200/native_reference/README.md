# Blackwell 实验源文件

这个目录保留 345M 共享残差实验和无残差对照在原训练机器上实际使用的核心实现。文件内容按原样导出。两份反向实现各自原名均为 `backward_residual.py`，此处按实验重命名。SHA-256 和对应实验目录见 `source-manifest.json`。表中只留哈希的文件用于辨认训练入口、命令和算子版本。

`pair_offset_wide.py` 和 `pair_offset.py` 包含主码及共享系数的联合选择、半宽激活及残差打包。`joint_fit.py` 实现块尺度选择。反向路由记录了 DGRAD 消费的权重以及 WGRAD 使用的原始输入。这批文件依赖原实验的 TE 数据布局和 Blackwell 核。公司 H200 的可执行入口是仓库根目录下的 `python -m h200.train`。

移植采用 PyTorch 张量运算表达量化和反量化，在 BF16 上做矩阵乘法。原始的稀疏分支调度、原生 FP4 Tensor Core、TE 打包、Megatron 的随机数流和通信拓扑均属于 Blackwell 实现。跨实现比较应以层输出、梯度及配对短训结果为依据。
