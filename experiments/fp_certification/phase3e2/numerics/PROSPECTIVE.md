# 未见模型的 F3/F4 配对与预判接口

于 2026-12-22 07:57 UTC 在本目录生成 [pre_f4.lock.json](results/pre_f4.lock.json)，摘要为 `cdeb2bf4156d38995f9bcd935e1cbd518b6b33004fa9c1ccfdf1cec9faa53f31`。下文说明接口，前瞻队列、训练和总报告均由上层统一管理。本文未启动新训练。

## 实验次序

1. 对形状 $(K,V,d)=(4,64,32)$ 的冻结图，按原 Cubic 构造器恢复 3E 的 `in/out/full/refine` 四套分区。每套单独统计，跨分区的输入有重叠。预判只需要权重和分区定义。
2. 第一阶段仅调用冻结 `measure(...,3)`。对原 F3 失败项再次按 F3 方式将损失表置零，得到纯信号上限。只对未排除项运行 [极值间隔判据](GAIN_GATE.md)。发现可达指数的旧窗口程序只运行 `discover=True`，不执行 F4 求解。预测类别为双过、双败、仅 F4 过或未决。
3. 先把分区摘要、模型摘要、每组 F3 最弱 $2^{-44}$ 刻度、F3 表摘要、位图、预判类别、触发项细节写入 `pre_f4.json.gz`，刷新文件、同步并从磁盘重读。预判类别字符串的 `0,1,2,3` 顺序对应 `both,neither,joint_only,unresolved`，分区内索引从 0 开始。位图每个字节最低位对应较小索引。
4. 再运行冻结 `measure(...,4)`，逐组比对 F3 与 F4，保存 `paired_f4.json.gz`。第二份记录绑定第一份未压缩规范 JSON 的摘要。任何已作出的符号判断若有矛盾，保留矛盾数并抛出异常。未决单列，不得按成功预判计算。
5. 用同样权重复建两个文件的内容，逐字节比较解压后的规范 JSON。可在独立进程中执行。该重放依赖同一批原始算术内核，不能声称所有算术均由两个独立实现。原生内核的额外交叉检查见 [NATIVE_REVIEW.md](NATIVE_REVIEW.md)。
6. 只有两份输出均封存后，外部审计才可加入 F0 做集合与真实错误核对。该接口既不读 F0，也不返回按 F0 挑选的模型。未见样本、旧模型和合成例分开汇报。

## 直接调用

在项目根可先执行 `python -B -m experiments.fp_certification.phase3e2.numerics.prospective` 校验锁。下例中 `w` 已经由可信权重加载器解析为 $2^{-149}$ 的整数格点。每模型应使用不同目录。可在同一工作进程复用已编译的只读库。

```python
from experiments.fp_certification.phase3e2 import accelerated
from experiments.fp_certification.phase3e2.numerics import prospective

with accelerated.build() as lib:
    first = prospective.run(w, lib, model_dir / "pre_f4")
    again = prospective.run(w, lib, model_dir / "pre_f4", replay=True)
    assert first == again
```

默认拒绝覆盖已有文件。中断恢复可用 `resume=True`，只在已存在文件逐字节一致时追加缺项。测试计时或重放时保持独立的单线程设置。运行元数据和墙钟放在外部日志里，让这两份证明与预测文件可确定重建。

返回值的 `counts` 是四套分区合计的组判定次数，`by_part` 分别给出每套分区的 F3 与 F4 通过输入数、增益组数和增益输入数。不能把其中四份增益输入数直接相加当作四套分区的去重覆盖。`paired_f4.json.gz` 的 `gains` 保留组描述与两端最弱刻度，便于封存后再按模型和输入去重。

若另做 H/N 固定触发消融，在主试验计时外对 `pipeline.signal_packet` 得到的包调用 `numerics.isolation_audit.collect(w, packet["ledger"])`，再用 `summarize(records)` 汇总。它不读取训练种子及外部标签。H/N 消融的程序摘要由上层实验协议单独绑定，不属于此处 F3/F4 锁。
