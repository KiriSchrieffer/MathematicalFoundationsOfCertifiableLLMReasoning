# Max-of-K 本机认证实验

## Phase 2 正式批次

[冻结协议](PROTOCOL.md)和[机器配置](protocol.json)规定了正式批次的模型、输入域、计时与验收。正式结果独立保存于 [phase2-formal](results/phase2-formal/REPORT.md)。[进度记录](PROGRESS.md)和结果目录的 progress.log 区分已落盘与待核验的阶段。

在项目根目录执行以下命令。正式批次用已安装的 CPU PyTorch 和 NumPy，结果路径需为新目录。

    python -B -m unittest discover -s experiments/max_of_k -p test_formal_checker.py -v
    python -B experiments/max_of_k/formal_run.py --output experiments/max_of_k/results/phase2-repeat
    python -B experiments/max_of_k/diagnose.py experiments/max_of_k/results/phase2-repeat --output experiments/max_of_k/results/phase2-repeat/diagnostics.json
    python -B experiments/max_of_k/audit_formal.py experiments/max_of_k/results/phase2-repeat

中断后对相同结果路径加上 --resume。恢复需要同一协议、同一源文件指纹及相同环境，并重新检查已完成案例中的证明与检查点 SHA-256。也可直接复核原正式批次的一份证书。

    python -B experiments/max_of_k/formal_checker.py experiments/max_of_k/results/phase2-formal/model-17.json experiments/max_of_k/results/phase2-formal/proof-C-17-k3.json

## 先导批次

本实验比较同一个冻结模型上的精确穷举、全维分组和降阶证书加补查。训练三个单层单头注意力模型。模型由 token embedding、最后一位的 query、softmax attention、残差和线性读出组成，位置编码固定为零。训练只使用长度 3 的 384 个序列，另有 64 个校准和 64 个留出序列。三个长度的认证复用同一批冻结权重。

[先导结果](results/2026-12-10-run2/REPORT.md)含各长度、各训练种子的计时、分组覆盖和先导门槛结果。

PyTorch 浮点模型以固定规则导出。QK 分数舍入到 \(\log 2\) 的整数倍，编号 \(s\) 限在 \([-20,20]\)。skip 和 value-to-logit 表舍入到 \(2^{-16}\) 的格点。对给定末位 \(q\)，可把全部 \(2^{s(q,t)}\) 同乘一个正常数，化为整数 \(w_q(t)\)。精确预测比较
\[
N_c(x) = \sum_i w_q(x_i)\left[V(x_i,c)+B(q,c)\right].
\]
共同分母为 \(2^{16}\sum_i w_q(x_i)>0\)。完全相等时取最小类别。证书覆盖整数导出模型在指定有限域的推理。浮点训练模型的结果另行记录。

全维分组固定最大 token、末位 token 和其余位置中小于最大值的数量。没有位置编码，最差 margin 的符号可以直接对每个竞争类别算出来。该基线沿用论文的分组思路，在本实验的零位置编码模型上使用精确的极值式。[Gross 等，附录 D–E](https://arxiv.org/pdf/2406.11779v14)

降阶方法从 \(8\times8\) 的 value-to-logit 表构造秩至多 4 的代理。SVD 只产生候选整数因子，独立检查器对实际提交的因子重算精确残差。分组固定最大 token \(m\)、末位 \(q\) 和首次出现最大 token 的下标，形成互斥的笛卡尔积。对组内每个竞争类别 \(c\)，把各位置允许 token 的最小
\[
w_q(t)\,[\widetilde V(t,m)-\widetilde V(t,c)+B(q,m)-B(q,c)-2\epsilon]
\]
相加。严格为正即可接受。组内 \(\epsilon\) 是所有可达 token 行、所有输出类别的最大绝对表残差。其余输入直接做精确计算。该实现把因子展开成小表来求组内精确代理裕量，便于隔离残差界对覆盖的影响。

### 复现先导批次

在项目根目录运行以下命令。需要本机 Python、PyTorch 和 NumPy。结果路径必须是新目录。

    python -B experiments/max_of_k/run.py --output experiments/max_of_k/results/repeat --repetitions 11

    python -B experiments/max_of_k/checker.py experiments/max_of_k/results/2026-12-10-run2/model-17.json experiments/max_of_k/results/2026-12-10-run2/proof-17-k3.json

每个结果目录包含训练权重、精确模型、绑定其 SHA-256 的组证书、长度 3 的逐项审计和运行统计。中位数比较在预热后轮换顺序，所有方法使用同一进程、模型和输入域。降阶计入选基、证明生成、解析、独立检查和补查。训练和共同模型导出不计入比较。全维分组计入生成与补查。分区展开、逐项通过独立枚举复核以及峰值分配跟踪单独运行，不计入时间。分配峰值为 tracemalloc 追踪的 Python/NumPy 分配量。
