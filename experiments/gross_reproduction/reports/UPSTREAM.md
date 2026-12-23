# 从论文到可执行基准

目标论文 [Gross 等，NeurIPS 2024，arXiv v14](https://arxiv.org/pdf/2406.11779v14)。版本差异与已查 issues 见 [VERSIONS](VERSIONS.md)。路径相对于本实验根。2026-12-12 读取两个 main 树，以下列固定版本为准。

|工件|版本与核验|
|---|---|
|[官方源码](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/tree/fb5b181d52930127b65a6b412e58263988731fc0)|fb5b181d52930127b65a6b412e58263988731fc0，[树](../upstream/tree.json)，Git 直连 reset 后从 codeload 获取。脚本按 Git blob SHA-1 校验解出 Python、配置、依赖锁、种子和 MIT 许可，未执行 notebook|
|[附数据的驱动仓](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability-with-data/tree/692543e2151a248b94a602b09f3072d4bde03374)|692543e2151a248b94a602b09f3072d4bde03374，[子模块](../upstream/modules)与[提交指针](../upstream/tree-with-data.json)。不执行安装脚本、仓库清理脚本或工作流|
|[数据仓](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability-data)|[下载日志](../logs/fetch.log)每行按本地名、子模块 commit、blob SHA-1、文件 SHA-256 排列。按 K/V 提取 train_or_load_model 与四种顶层 CSV。K=10 的 figures 树递归列表被 GitHub 截断，所用顶层 CSV 全有具体 blob 且通过校验。K=20,V=512 分支不属目标表。未下载所有图片、运行轨迹或未用分支|

| K / V | 权重子模块 commit | 结果子模块 commit |
|---|---|---|
|4 / 64|fd3daa9ee3feeb054c96bb076b20da534f0867e8|0db8fcc9d7025d168881297401f3db1b7074fed0|
|5 / 64|52f77cd83603c9ab00e1508fb439c6ebcfd5e671|5e0db79eb9811a5a5d5d72a5cd8015184fe73599|
|10 / 64|a4851ff4ecc61ad537ab0f7fe598b30f49523f36|3e87aa6b53dafe9f210559e439694135463c6826|
|10 / 128|b145853cffb042abbd566fdfc6e31815e6de3283|同上|
|20 / 64|a7ddea02defa3d8a5d52ea6d4a8d5586012fe6c3|ae322dd1f301796f70c5de147651d2deed033781|

## 入口与可信边界

[上游 README](../upstream/code/README.md) 可从 Poetry 调用 gbmi.exp_max_of_n.train。gbmi/model.py 的 train_or_load_model 可查询和上传 W&B，notebooks_jason/max_of_K_all_models.py 能读写本地与 Hugging Face 表。审查后本次只在禁用网络的常规计算环境内运行本地代码和受限上游函数。未调用训练驱动、W&B、HF 推送、远端 API 训练或钩子。上游 train 配置、代码路径与数学口径可分别审计。

- 训练见 [train.py L169–295](../upstream/code/gbmi/exp_max_of_n/train.py) 的 MAX_OF_4_CONFIG、MAX_OF_5_CONFIG、MAX_OF_10_CONFIG、MAX_OF_20_CONFIG、build_model_config 和 build_model。四个 run_train_max_of_* 是各规模入口，旧的 MAX_OF_10_SINGLE_CONFIG 另有训练预算。实际目标的 32 维单头仅注意力结构用标准可学习位置向量、无 MLP、无归一化、零冻结偏置、末位分类。训练流均匀有放回，AdamW、3000 步、128 批、学习率 0.001、默认权重衰减 0.01。完整参数、导出顺序和初始化见 [独立重训](../verification/brute.md)。
- 缓存是 DBM 中的序列化 Python 对象。对已校验 blob 使用 [extract.py](../scripts/extract.py) 的 pickletools.genops 静态遍历，只解析配置、标识和 little-endian CPU FloatStorage 数值段，无反序列化执行。仅适用于这些冻结归档。按名字、形状、零偏置、有限性、seed 一一对应及 CSV 复核。NPZ 保留原 FP32；计算升为 FP64。每个模型的文件、偏移、种子和哈希都在 models 下 JSON，例见 [Max-of-4](../models/4-64.json)。
- 论文驱动见 [max_of_K_all_models.py](../upstream/code/notebooks_jason/max_of_K_all_models.py) 第 194–263、679–697、980–1005、1128–1167、2395–2455、3020 行以后。旧版 max_of_4_all_models.py、max_of_4.py、颜色和制图脚本仅作定位。analysis/ablation.py 处理消融。相邻 argmax、多功能网络及 probabilistic_experiments 不是目标训练。
- [reference.py](../verification/reference.py) 只选择已校验源码中的指定函数体和配置类，提供 torch、计数和类型依赖。运行官方 Cubic 的两个核心函数和计数、quadratic 的注意力极值、最大错类差与计数，以及预填 cache 的 run_model_cached。没有启动完整 TransformerLens / Lightning 程序。小域完整数组、十种跨轴 gap 搜索与接受掩码对照见 [reference.log](../logs/reference.log)、[compare-centered.log](../logs/compare-centered.log)。十例只覆盖各轴的代表组合。SVD 与递归界用本地分解，逐行对精确残差验证，另以缓存作全表重算对照。

## 数学与代码映射

表中简写路径均在 [gbmi](../upstream/code/gbmi/) 或其 [exp_max_of_n](../upstream/code/gbmi/exp_max_of_n/) 下。推导与修正见 [MATH](MATH.md)。

|v14|作者实现|本次计算及验证|
|---|---|---|
|§3、C、式 (6) 路径|verification_tools/general.py 的 EU_PU，l1h1.py 的 all_EQKE、all_EQKP、all_EVOU、all_PVOU|proofs/cubic.py 的 paths，verification/brute.py 的 direct_logits。末位 q 有位置项，softmax 除一次 $\sqrt{32}$|
|D Thm.1、Alg.1|训练 wrapper 的 compute_batch。verification/brute_force.py 另有缓存推理，扩展 driver 经 importance_sample_cubic.py 使用|verification/brute.cpp、brute.py 逐项，verification/enumerate_numpy.py 第二顺序，check.sample 均匀估计。参见 [SAMPLING](SAMPLING.md)|
|E Thm.11、Alg.3–4|verification/cubic.py 第 25、139、315、413 行。固定最大值、查询、前缀非最大数；测试各填充值两端排列|proofs/cubic.construct 生成离散集合。check.check_groups 与 stable.check 使用正分母及逐类界检查；核对全体失败输入|
|F、G，Alg.5–7|analysis/quadratic.py 的 find_min_gaps、W_EP_direction_for_tricks，analysis/subcubic.py 的 find_proof_shared、find_proof_specific，verification/quadratic.py 的 17、112、287、615 行，verification/subcubic.py 的 decompose_EQKE_error、verify_proof|proofs/sub.py 生成不同误差向量，sub.cpp 搜索固定 gap 后按混合 gap 重验。verification/subcheck.py 独立验证实际接受域。此处次数含末位|
|G 低秩、H.2 组合|verification/__init__.py 的 LargestWrongLogitQuadraticConfig，analysis/__init__.py 的两个方向函数，analysis_tools/decomp.py，verification_tools/decomp.py 的 split_SVD 和 max_row_diffs_per_dim 系列，utils/FactoredMatrix.py、lowrank.py、sequences.py、instructions.py|proofs/sub.decompose、row_bound、inputs。用直接矩阵乘积校验，成本不等于作者的压缩检查复杂度。见 [目录](../results/official-catalog.csv)和[映射](CACHE.md)|

## 为什么复建的搜索阶段需要单列

直接照主仓重算时 OV 没有中心化。对 seed 123 的 [搜索缓存](../data/main123-shared_proof_search.db) 静态提取 EVOU、PVOU，发现它们与未居中结果的最大绝对偏差分别为 3.12424、3.12424，改用 $(E+\bar P)VOU,(P-\bar P)VOU$ 后降为 $7.04\times10^{-6}$、$5.86\times10^{-7}$ 以内。常量在总和中抵消，分开取最坏值时通常不抵消。搜索用 $E+\bar P$ 估计直达路径，最终候选检查按代码使用 $E+P_{K-1}$ 和原始 OV。

[复算日志](../logs/contrast-final.log) 对照同一权重、100 个策略、共 1,638,400 个 gap 格子（含默认值）。主树新算有 105,003 格不同，按作者中间工件重建后仅 1 格不同。最终核验在 100 个策略上均与该模型缓存下界相容。这个选择依据作者保存的张量，未修改模型或选择有利种子。按同一规则处理全批，不推断所有历史运行的源码提交都与当前主树相同。未居中小测归档在 results/sub，仅用于排查，不列入正式结果。

## 成本与适用范围

- 原始穷举需处理 $v^k$ 个序列。预计算每个位置对 logit 的贡献，将批次按末位分流，复用前三项之和并保留全部竞争类。详见 [穷举说明](../verification/brute.md)。粗 FLOP 估计含标量加法和比较代理，无法与论文整网 FLOP 曲线直接相除。
- Cubic 的词表立方来自枚举 $q,m,t$ 并重复利用错类最大值。原版 $O(v^3k^2)$，极端质量张量 $O(v^3 k)$。本地对每个 $m,n$ 批量求端点，按位打包存布尔掩码。首检复用已提交集合，强化检查独立计算正位置质量两段，拒绝消去或下溢危险案例。
- 100 个变体在同一进程内分为 10 个 QK 工作线程。时间字段 per_qk_search_verify_s 是每个线程负责十个组合的搜索与候选检查时间，线程有重叠。setup_s 包含分解、实际误差与代理对照，wall_s 是整批墙钟。sub_check_s 另算接受集合核验，依赖已通过的 Cubic 证书。若跳过此项，原候选规则在反例上不成立。不能以墙钟除以 100 充当独立单策略延迟，亦不能据此声称端到端已实现次立方可靠验证。
- 论文的 unexplained dimensionality、估算 FLOPs、文件字节及实际耗时是不同量。官方候选检查成本来自 CSV 的 proof-flop-estimate。NPZ 长度含数组头、压缩与辅助数据，不能当成最短数学证明长度。所有本地测试均缺少严格逐运算舍入证明。
