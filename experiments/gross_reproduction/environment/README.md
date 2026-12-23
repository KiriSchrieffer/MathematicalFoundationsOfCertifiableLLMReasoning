# 本机与复建

见 [runtime.json](runtime.json)、[os.json](os.json)、[gpu.json](gpu.json)。本机 Windows 11 专业版 10.0.26300，Intel Core Ultra 7 270K Plus，24 个物理核和 24 个逻辑处理器。系统可见内存约 31.46 GiB，初检可用约 12.6 GiB，C 盘初检可用 62.3 GiB。检测到 Intel Graphics、AMD Radeon RX 9060 XT 及两个虚拟适配器。CIM 的 AdapterRAM 字段有位宽限制，不能视为真实显存容量。无可用 CUDA 设备，NVIDIA compute capability 不适用，未测 ROCm。全部计算用 CPU。

本项目原无 venv。此次在实验目录使用 python -m venv --system-site-packages .venv，以独立解释器入口只读复用本机已装依赖。没有安装到系统环境。该 venv 会看到系统包，将来系统升级可能改变结果。实验核心直接依赖见 [requirements.txt](requirements.txt)。Python 3.12.10，GCC 13.2.0 MinGW-W64，g++ 须在 PATH 中。编译采用 -O3 -fno-fast-math -ffp-contract=off -shared -static，穷举在支持时加 -mavx2。图表用 Microsoft YaHei。可在空白复建目录建立完全隔离的环境。

    python -m venv .venv
    .venv/Scripts/python.exe -m pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
    .venv/Scripts/python.exe -m pip install -r environment/requirements.txt

以上安装命令供空环境使用，未在本机另装一次。上游 README 文案称 Python ≥3.9，实际 [pyproject](../upstream/code/pyproject.toml) 使用 ^3.10、TransformerLens 2.9.1、Torch ^2.1.2、NumPy ^2.0.1、Lightning、W&B、Cirron 等。主树 Poetry 锁保留于 upstream/code/poetry.lock。仅抽取已审查函数、使用 NumPy 1.26.4 并以本地等价接口提供张量，避免跨平台 GDBM、W&B、全量 notebook 依赖。没有声称将上游全部依赖原样运行成功。环境、编译器、BLAS、线程数和 reduction 次序均可能影响小裕量结果。
