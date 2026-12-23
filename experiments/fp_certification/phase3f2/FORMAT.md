# FC2.1 证据格式

[检查入口](check.py) · [可信读取器](rankcheck/io.py) · [版本常量](rankcheck/rules.py) · [可靠性论证](PROOF.md)

## 1　输入、身份与编码

- 权重文件固定为 16 字节头和七段无填充的行主序小端 IEEE binary32。头的 Python `struct` 定义为 `<8s4H`。魔数为七个 ASCII 字符 `F2WRAW1` 加一个零字节。四个无符号 16 位整数依次为 $K,V,d,7$。矩阵顺序为 `E P Q K V O U`，形状依次为 $V\times d,K\times d,d\times d,d\times d,d\times d,d\times d,d\times V$。矩阵名 K 和序列长度 K 按上下文区分。
- `raw` 是整个权重文件的 SHA-256，小写十六进制。`grid` 为按相同顺序把每个有限值除以 $2^{-149}$ 化成有符号整数，以 20 字节小端补码逐项连接后的 SHA-256。正负零解码值相同，原字节不同。检查器两项均重算。调用者应通过 `--expect` 提供从可信来源取得的 `raw`。
- 证据是逐行、规范 ASCII 的 JSON 数组。分隔符不含空格，每行以单个 LF 结尾。只允许数组、可打印的 ASCII 字符串、$[0,2^{128}-1]$ 的十进制整数。禁止转义、对象、浮点数、负数、布尔值、空值、重复或额外字段、BOM 和尾随字节。字符串的实际取值按每个字段的规范限定。小端掩码低位对应符号 0 或第 1 秩。
- `END` 行固定为 `["END",N,H]`。$N$ 为此行之前的记录行数，$H$ 为此前全部字节含各行 LF 的 SHA-256。对外引用整个证据时，再把 END 行与它的 LF 也纳入文件摘要。摘要绑定不同阶段，不能替代数学核验或证明作者身份。测试会主动重新计算摘要。
- 下文方括号内未加引号的变量表示字段位置。常量 `SCHEMA, GRAPH, KERNEL, LANGUAGE, AXIS, LIMITS` 取自 [规则文件](rankcheck/rules.py)。其中 `fixed-peak` 仅指证明中固定的参考峰值 $c$。网络前向始终取当前输入真实峰值 $M$。

## 2　基础包 `interval.bnd`

```text
["B", SCHEMA, GRAPH, KERNEL, LANGUAGE, [K,V,d], raw, grid]
["Q", q, root_count, expanded_bytes, base64_zlib]
... 按 q=0 至 V-1，每个查询恰好一行
["SUM", roots, n0, ranks, positive, occupied, unary, mixed,
        breakpoints, residuals, residual_words, H, lower, upper]
["END", N, Hfile]
```

`Q` 的最后一项为带规范填充的标准 Base64，解出一个且仅一个 zlib 数据流。需在解压时执行输出上限。允许更换压缩器或级别，不比较提议器的压缩字节。旧补证会因基础包完整摘要变化而失效，需重新绑定后核验。

### 查询内二进制格式

首先存入 $m=q,\ldots,V-1$ 的参考峰值 $c_{qm}$，每个以 $2^{-149}$ 为单位的 24 字节小端有符号整数表示。其允许范围与权重幅值范围不同。然后按 $m$ 递增、$n$ 递增写每个合法根，既不允许缺失也不允许重复。$m=0$ 仅含 $n=0$。其余根为 $0\le n<K-\mathbf1_{q<m}$。

| 字段 | 宽度 | 含义 |
|---|---:|---|
| `q,m,n,occupied` | 各 1 字节 | 根身份和是否声明至少一项严格反向阻塞 |
| `positive0` | 1 字节，仅 $n=0$ | 单例是否有正证。两个标记均为 0 时未知。单例到此结束 |
| `order1,order2` | 各 $m$ 字节 | 每个是 $0,\ldots,m-1$ 的排列，自然序为隐式第 0 个 |
| `p0,p1,p2` | 各 $a=\lceil m/8\rceil$ 字节 | 自然序和两个显式序的正秩掩码，由低到高。每个 1 都须通过 S1 |
| `negative[0..m-1]` | 每行 $a$ 字节 | 单符号或混合支持的反向存在性义务 |
| `S` | 1 字节 | 规范变化点数，$1\le S\le m$ |
| `b,l,u` | 每项 $1+2h$ 字节 | $b$ 一字节，两端各为 $h=\lceil\mathrm{bitlength}(m^n)/8\rceil$ 字节的小端非负整数。共 $S$ 项 |

每个掩码的高位填充必须为零。反向行 $i$ 若对角位为 1，则整行只能是这一位，表示存在只用低符号 $i$ 的真实严格败例。其余行只能指向已证明纯坏的标号 $j$，表示恰含两种低符号 $i,j$ 的真实严格败例。每项可由独立极值递推复验，`--negative` 可恢复输入与具体对手。存在任何此类位时必须标记 `occupied`。整根标记本身允许仅存在高阶反证。

变化点的值按根计数并除去公共倍数 $D=\binom{K-1}n$。第一个变化点在 0，之后只在二元组变化时记录，一直保持到下一点之前。预算饱和于 $m-1$。检查器先重算全部 $m$ 档，再逐项对照变化点。不能省掉短暂变动、补上重复区间、用满档代替全部档或将 $D$ 重复计入。

### 汇总账本

`roots` 含单例，`n0` 为单例数。`ranks` 计三套排列中全部非单例秩位，`positive` 计其声明的 1 和单例正证。`occupied` 包含有负证据的单例。`unary,mixed` 计不同类型义务，`breakpoints` 不含单例。`residuals` 为任一预算有差距的根数，`residual_words` 已乘回位置倍数，包含未决单例。`H` 依 [命题 B](PROOF.md) 计算。`lower,upper` 长度均为 $V-1$，从 0 刀起，每根至多允许同一个预算 $b$。每个字段均重算。

提议器选用 N、C、P。检查器核准给出的真实排列及其声明，不保证它们必由某个特定启发式产生。可以提交更少的正位、放弃负证据或换成另一套合法排列，只要同时按实际义务重算相应的范围与汇总。夸大正位、错误排除或遗漏强制根均不允许。

## 3　补证包 `*.x`

每个包仅对应一种声明。调用方必须明确要求该强度。

```text
["X", SCHEMA, raw, digest_of_whole_B, mode, LIMITS]
["R", q, m, n, counts, signed_digest, points, snapshots, plans, lower_proof]
... 基础包中所有未夹紧的根按原顺序出现
["EX", roots, volume, types, points, remaining, states, witnesses, actual_gap, exact]
["END", N, Hfile]
```

`counts` 为 S1 的正、严格反、未决项数。`signed_digest` 绑定检查器现场重建的数组 `[sorted(J0),sorted(K0),[[t,sorted(words)],...]]` 的规范 JSON 字节，不加 LF。最后一项按整数 $t$ 递增，列出所有有未决词的支持。包中不存这张表。普通 $t$ 为词中前缀低符号集合的位掩码，$n=0$ 使用虚拟单秩、唯一支持 1，保持真实输入和占用不变。

- `points` 是 `[[t,[[word,rival,sign,digest],...]],...]`。`word` 是完整输入序列，`rival` 为最高非目标对手中的最小标号，`sign` 的 0、1、2 分别表示目标最高并列、严格胜和严格败。最后一个字段对所有输出分数按顺序取格点整数、每项 40 字节小端有符号编码再计算 SHA-256。方向、输入与分数均现场重算。非正时不再跟附其他点，正类型必须覆盖其所有未决词。已决、漏项、重复和越根均拒绝。
- `snapshots` 的元素为 `[groupsJ,groupsK,curveJ,curveK]`。类划分列出所有标号，类内交换须保持完整支持族。数值按根内计，不含 $D$，每个预算一项。`trace` 自初始两端开始，每次更新都要再给一份。其他模式只给最终一份。`trace` 按支持大小、标号序列、实际输入的字典序查点，首次全部预算相等即停。
- `plans` 为每个预算一份 `[permutation,accepted_mask,actual_flips]`。位置计数、实际费用、每条末标号拒绝义务、下端与上端各自的全预算最优值都要通过。即使费用上限未用完，也只能填实际翻转次数。
- `lower_proof` 在 `trace,sufficient` 下是空数组。`min,sym` 使用 `["force",[[t,b,other,groups],...]]`，按整数 $t$ 递增列出每个必要类型的相反端点反事实及一档差值见证。可选 `["exhaust"]` 仅适用于至多 7 个未定类型。`sym` 额外核对上下端秩字理想。`all` 使用 `["closure"]`，按并闭包和最小生成基复核。各规则见 [最小性证明](PROOF.md)。
- `EX` 对所有根求和，`volume` 和 `actual_gap` 都是实际输入数，`remaining` 为不影响所求值的剩余未决类型数。`states` 是所交每张端点表、最优见证回溯及逐类型强制性证据的交换类计数状态基数之和，即每次计 $\prod_i(1+s_i)$。重复义务也收费。检查端独立命名子集递归的实际访问及工作量另行限制。`witnesses` 是档级最优见证数，`exact` 的数组口径同基础包。

## 4　匹配根对照 `pair.t3`

```text
["T", SCHEMA, GRAPH, KERNEL, AXIS, [3,V,d], raw, grid, [m,m,2]]
["D", s, [[a0,b0],...]]
["T3", rank, axis, threshold, rank_wins_at_one, even_constant]
["END", N, Hfile]
```

$m=V-1$，$2s$ 个端点必须互异且小于 $m$。仅在 $[m]^2\times\{m\}$ 上，通过正反向 S1 排除任何漏报、错报及未决点。以每种语法各自的结构定义核对 $b=0,\ldots,2s$，之后饱和。`threshold` 为 $4s-\lfloor\sqrt{3s^2+1}\rfloor$。最后两个字段是 0 或 1。轴切分允许任意子集并按整树内部节点数收费。此模式不接受秩包的补证、成本分配或其他根查询。
