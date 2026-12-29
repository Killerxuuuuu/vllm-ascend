# A3 TQBMM V2 结构实验

## 目标与边界

本次同时实现三个源码层面的结构调整，不再沿用 rm/rn 增加多份累加器的方式：

| 调整 | V2 实现 | 对照方式 |
| --- | --- | --- |
| 搬运粒度与计算粒度分离 | 完整分块形状保留 `PANEL_K` 宽加载；带边界的形状按 `DOT_K` 直接加载 | 保持 dot tile 不变，分别比较完整分块和边界形状 |
| 搬运与计算交叠机会 | 开启预取时，宽路径先读两个面板，边界路径先读两组 dot 操作数，再依次计算 | `v2` 对比 `v2_no_prefetch` |
| 限制累加器生命周期 | 每个 persistent program 顺序处理多个输出 tile，每次仅保留一份 INT32 accumulator | 记录逻辑 accumulator 字节数，检查 IR 中 CC 分配 |

默认 dot tile 为 `(64,64,64)`，panel K=128，stages=2，逻辑累加器为 16 KiB。
数学逻辑不变：INT8 点积、INT32 累加、FP32 先乘 Sw 再乘 Sx、转换为输出类型，输出为 `[T,G,N]`。
保留不可变输入基址与绝对 K 地址计算，支持 ND 转置视图及非零 offset。

这里的 panel 是 Triton SSA 张量，**不是已指定物理位置的 L1 buffer**。
使用 A3 标准 Triton 接口，由编译器安排 L1/L0、同步和 workspace。
源码预取提供重叠机会，但不等于硬件流水已经实现重叠；更大的 panel 也可能增加 UB 或搬运成本。
参考代码中显式 UB→L1 copy 接口限制在 Ascend910_95，不能直接搬到 A3。
因此 V2 是可测试的结构原型，不能仅凭源码声称已经完成原生 QBMM 的手工 L1/L0 流水。

没有修改 V1、服务端开关、默认分块及整网调用；没有 C++ 改动，无需重新编译 C++。
`PreparedTQBMMV2` 借用 V1 的校验和固定输入绑定，不调用 V1 kernel。
`PreparedDynamicWoAV2` 每次读取当前激活，执行 CANN 动态量化，并分配独立输出，避免跨请求共享输出。

### A3 预取编译回归修正

首轮设备测试中，关闭预取通过、开启预取在 `InferHIVMDataLayout` 阶段失败：
循环初值为四维 NZ `memref<?x?x?x?xi8, cbuf>`，循环返回值为二维 ND `memref<32x64xi8, cbuf>`。
这是输入面板作为 `scf.for iter_arg` 跨迭代传递时的布局类型冲突，不是数值比较失败。

修正后，一轮内创建、预取并消费一对面板，只有 INT32 accumulator 跨 K 循环传递。
单面板直接计算，奇数面板单独处理尾块，保持所有 dot 的 K 顺序不变。
不再进行跨输出 tile 的面板预取；persistent 调度、面板/计算粒度分离与单累加器仍保留。
没有靠关闭预取、关闭安全检查、升级编译器或放宽容差来绕过测试。
CPU 检查覆盖源码和数学逻辑，实际布局转换仍须通过 A3 编译回归确认。

### 小 K / 大面板的设备等待定位

后续日志确认前四项通过，第五项 `K=32, PANEL_K=256, DOT_K=64, prefetch=False`
已提交 kernel，但设备同步未返回。这不是上一轮的预取布局编译错误。
源码此前固定计算整个面板宽度，该例执行 4 次 dot，其中 3 次的 K 子块全部为 padding。

现将完整面板与部分 K 尾面板分开，尾面板按编译期 `ACTIVE_K` 只生成
`ceil(ACTIVE_K / DOT_K)` 次 dot。该例保留 256 宽面板，只执行一次有效 dot。
最后一个含有有效 K 的子块仍保留必要 padding；没有改变输入值、缩放次序或数值容差。
完整 `K=4096`、panel K=64/128/256 的循环计算量不变。
CPU 回归检查 dot 次数等于 `ceil(K / DOT_K)`，并覆盖 K=1/32/65/129/257 等尾块。
这一改动消除了无效计算；设备等待的后端同步原因需结合 A3 复测及 IR 确认。

尾块实现随后暴露了前端常量错误：`tl.static_range(tl.cdiv(...))` 的循环边界是
Tensor 标量 `int32[]`，不是编译期整数。现将其改为显式 `tl.constexpr` 的纯整数上取整。
面板计数、尾块长度、输出 tile 数也显式标注 `tl.constexpr`，避免普通赋值被转换为 Tensor，
使本应被编译期删除的分支仍进入编译。CPU 模拟器现在将 `tl.cdiv` 返回值模拟为 Tensor 标量，
并拒绝它作为 static_range 边界；另有 AST 检查保护 constexpr 声明。

### 当前实现：正确性与性能分开验收

形状分流在编译期完成：当 `T % BM == 0`、`N % BN == 0`、`K % PANEL_K == 0` 同时成立时，
保留宽面板加载。其余形状直接按绝对 K 地址加载 dot 操作数，包括其中的完整 K 面板。
例如 `[67,2,4096,65]` 的 K 虽然整除，M/N 边界仍需要掩码，不会走宽面板切片。
两条路径使用相同的 INT32 累加和缩放顺序，不额外复制、补齐权重或增加 kernel launch。

先跑完整 V2 单卡 pytest，再关闭 profiler，在同一空闲 A3 上分别从旧版和新版运行下方基准，
固定权重、分块、seed、迭代和 Graph batch size，分别保存到新目录。
建议加测 `--tokens 32 512 513 1024 8192`：512/513 跨过一个 M 边界，8192 检查大 T 吞吐。
对照各自 `timings.csv` 中同 T、seed、mode、domain 的 `implementation=v2` 的 `median_ms`；
同场 `composition` 用于检查卡的状态是否漂移，不代替旧 V2 的性能基线。
任何数值失败的版本/形状不参与速度排名。

## 文件

- `vllm_ascend/ops/triton/transpose_quant_batch_matmul_v2.py`：独立 kernel 和 prepared 接口。
- `benchmark_tqbmm_v2.py`：串行隔离测试、严格数值检查、计时、结果保存。
- `tests/ut/ops/test_tqbmm_v2.py`：CPU 源码解释器、接口和测试脚本检查。
- `tests/e2e/pull_request/one_card/test_transpose_quant_batch_matmul_v2.py`：A3 编译及设备数值检查。

## 服务器操作：均在容器内

同步代码后使用现有基础 Python，不要升级 torch/vLLM，不需要启动模型服务。
选择空闲 NPU，不要和整网压测、其他调优或 profiler 同时运行。
保留原有 CANN 环境变量，关闭之前已确认会干扰采集的 msMemScope 注入。
脚本检测到 msMemScope/相关 LD_PRELOAD hook 时会停止，不会静默修改环境。

```bash
cd /home/x50063292/vllm-ascend
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export QUANT_MODEL=/mnt/share/outputs/dsv4-0731-w8a8-int8-with-wo-20261103-024433
export V2_RUN=/home/x50063292/tqbmm-v2-$(date +%Y%m%d-%H%M%S)
```

### 1. A3 编译、布局和尾块检查

独立于真实权重，覆盖转置/连续权重、固定物理 K pitch、K offset、尾块、多个 group、
panel K=64/128/256、开/关预取及 Graph 输入变化。首次运行包含 JIT 编译耗时。

```bash
python -m pytest -vv -x --tb=short \
  tests/e2e/pull_request/one_card/test_transpose_quant_batch_matmul_v2.py
```

如果失败，保留第一个报错，先修编译或正确性，不运行后续性能测试。
`--programs 0` 默认查询 `num_aicore`；若本机 Triton 没有该属性，传实际 AIC 核数，
不要把 AIV 核数作为 AIC 核数。设备测试也覆盖了显式 programs=3 的多 tile 调度。

#### 测试停在 `plan().cpu()` 时

设备测试会明确在 CPU 上先计算参考结果，然后打印带 flush 的阶段标记：

- `input-sync.begin` → `input-sync.done`：检查输入上传/布局转换已完成。
- `launch.begin` → `launch.returned`：kernel 编译和提交返回，不代表设备计算已完成。
- `device-sync.begin` → `device-sync.done`：等待设备计算完成。
- `cpu-copy.begin` → `cpu-copy.done`：输出拷回 CPU。
- `compare.begin` → `compare.done`：CPU 数值比较。

用 `pytest -s -vv -x -o faulthandler_timeout=60` 保留标记，记录停住的完整用例名和最后一个标记。
这些同步只用于诊断，会改变执行时序，不用于性能计时，也不应将其通过当成竞态问题已经修复。
正式性能脚本没有增加这些诊断同步，kernel 逻辑也不因这些标记而改变。

### 2. 真实权重严格检查

```bash
python -u benchmark_tqbmm_v2.py \
  --quant-model "$QUANT_MODEL" \
  --output "${V2_RUN}-check" \
  --device npu:0 --layer 0 --tp-size 8 --tp-rank 0 \
  --tokens 32 1024 8192 --seeds 0 1 \
  --block-shape 64 64 64 --panel-k 128 --num-stages 2 \
  --check-only
```

每个 T/seed 在新进程运行：所有路径必须与原生拼接严格相等，
另取 CPU INT64 点积样本作独立参考，并检查改变激活后 Graph 回放的结果。
任何失败直接停止，不放宽容差，不将失败结果纳入性能比较。
脚本固定开启 `allow_internal_format`，并记录实际格式；Triton 输入仍须是 ND。

### 3. 性能测试：不打开 profiler

```bash
python -u benchmark_tqbmm_v2.py \
  --quant-model "$QUANT_MODEL" \
  --output "${V2_RUN}-perf" \
  --device npu:0 --layer 0 --tp-size 8 --tp-rank 0 \
  --tokens 32 512 1024 4096 7224 8192 --seeds 0 1 \
  --block-shape 64 64 64 --panel-k 128 --num-stages 2 \
  --warmup 10 --iterations 60 --repeats 5 \
  --graph-batch-size 4 --timing-mode both --timeout 900
```

自动比较四种实现，分别记录已经量化输入和包含动态量化两种口径：

- `composition`：现有原生 QBMM 拼接，包含必要的 contiguous 和 stack。
- `v1`：旧版已验证大 T 候选 `(128,64,128), stages=2, rm=1, rn=2`。
- `v2_no_prefetch`：新结构关闭显式预取，其他设置相同。
- `v2`：新结构开启预取。

V1/V2 的预量化路径均使用 prepared 绑定，动态量化路径均使用静态权重 prepared 接口。
计时前排除编译、校验和 capture，重复测量时轮换实现顺序；保留全部采样及中位数。
Graph 是平均设备流每次调用耗时，不是服务端 TTFT。此处也不是一层完整网络或整网精度测试。

输出：

- `results.json`：输入/格式/版本、源码 SHA256、所有正确性指标、全部计时样本。
- `timings.csv`：每个 T、seed、执行模式、量化口径和实现的中位时间及加速比。
- `logs/case-*.log`：每个独立进程的完整输出，编译错误不会丢失。

`speedup_vs_composition > 1` 才代表该口径快于拼接；`speedup_vs_v1 > 1` 代表优于旧 Triton。
先发 `results.json` 和 `timings.csv`，不需要上传权重。

### 4. 结构消融：确认大 panel 是否有收益

默认性能测试本身已经包含预取开关对照。然后只改变 panel K：

```bash
for P in 64 256; do
  python -u benchmark_tqbmm_v2.py \
    --quant-model "$QUANT_MODEL" \
    --output "${V2_RUN}-panel${P}" \
    --device npu:0 --layer 0 --tp-size 8 --tp-rank 0 \
    --tokens 1024 8192 --seeds 0 1 \
    --block-shape 64 64 64 --panel-k "$P" --num-stages 2 \
    --warmup 10 --iterations 60 --repeats 5 \
    --graph-batch-size 4 --timing-mode both --timeout 900 || break
done
```

如果预取版本慢于关闭预取，检查多缓冲和活跃输入面板是否增加资源压力。
如果 panel 增大无收益，检查 gather 是否重新物化/搬运子块，不能继续以“更大缓存”解释收益。
如果两种 V2 都比 V1 慢，优先看 persistent 循环、输入面板位置和编译器中间 workspace，
不要直接切换整网。确认结构有效后再优化 tile 和调度。

## 后续 IR 与 profiling 重点

另开一次不计时的检查并使用独立缓存，避免影响正式计时：

```bash
export V2_IR=/home/x50063292/tqbmm-v2-ir-$(date +%Y%m%d-%H%M%S)
mkdir -p "$V2_IR"
TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR="$V2_IR" \
TRITON_CACHE_DIR="$(mktemp -d /tmp/tqbmm-v2-cache.XXXXXX)" \
python -u benchmark_tqbmm_v2.py \
  --quant-model "$QUANT_MODEL" --output "${V2_RUN}-ir-check" \
  --tokens 8192 --seeds 0 --block-shape 64 64 64 \
  --panel-k 128 --num-stages 2 --check-only
```

优先核对：

1. `tl.dot` 是否生成 Cube `mmad`；每次输出 tile 对应多少 CC buffer。
2. panel 是否实际在 L1 复用，gather 是否引入额外 UB/GM 中转。
3. 预取是否生成双缓冲和正确事件同步，还是仍串行等待。
4. INT32 输出是否先写 GM workspace 再缩放；不要仅凭单个源码 kernel 认定没有中间 GM。
5. 相同任务量下比较 Kernel Duration、MAC、MTE1、MTE2、Scalar、Fixpipe。

各硬件流水时间允许重叠，不能相加当作总耗时；MTE2 ratio 也不是 HBM 带宽利用率。
profiling 与性能计时分开运行。

## 大 T：以原生拼接为基线，分离权重布局和矩阵乘差距

在 A3 容器内使用能导入 `torch_npu` 和当前分支的 Python。只需要一张空闲卡和量化权重，不启动 vLLM。
下面是 prequantized 实验：四组使用同一个 worker 的 INT8 输入、两组 scale、BF16 输出和同一个逻辑权重。

| 标记 | CSV 实现名 | Graph 里做什么 |
| --- | --- | --- |
| A | composition | 真实拼接：原始转置视图 → 逐组 contiguous → 原生 QBMM → stack |
| B | native_prepacked | 原生 QBMM；事先准备二维输入和连续权重，输出仅增加一个长度为 1 的维度 |
| C | v2 | Prepared V2，读取与 A 相同的转置视图 |
| D | v2_prepacked | 同一个 V2 配置，但读取 B 的同一块连续 ND 权重 |

B/D 的 pack 仅做一次，不计入时间；这里的 prepacked 指 PyTorch 可见的连续 ND，不是原生库私有格式。
本实验要求每个 rank 的 G=1；B 的输出是 view，不代表 G>1 的部署方式。A/B 的差额包括整个包装路径，
不是单个 transpose 的耗时。B 的输出由原生 API 管理，C/D 使用已有输出；D/B 不是单条 Cube 指令的速度比。

```bash
cd /home/x50063292/vllm-ascend
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export QUANT_MODEL=/mnt/share/outputs/dsv4-0731-w8a8-int8-with-wo-20261103-024433
RUN=$(mktemp -d /home/x50063292/tqbmm-abcd.XXXXXX)
COMMON=(--layout-abcd --quant-model "$QUANT_MODEL" --device npu:0
        --layer 0 --tp-size 8 --tp-rank 0 --tokens 8192
        --block-shape 64 64 64 --panel-k 64 --num-stages 2 --programs 0
        --timing-mode graph --graph-batch-size 4 --warmup 10)
python -u benchmark_tqbmm_v2.py "${COMMON[@]}" --seeds 0 1 --iterations 60 --repeats 5 --output "$RUN/time"
cat "$RUN/time/layout_comparison.csv"
```

测速自动做逐元素严格比较、独立 CPU 整数点积抽查、替换输入内容后的 Graph 回放检查。失败不进入计时。
`A_over_C > 1` 才表示原布局的融合实现快于真实拼接；`C_over_D > 1` 表示预排加快了 V2；
若 `D_over_B` 仍远大于 1，说明外部输入布局相同后差距仍在，接下来比较 B、D 内部的数据流。

```bash
for METRIC in PipeUtilization MemoryAccess L2Cache; do
  python -u benchmark_tqbmm_v2.py "${COMMON[@]}" --seeds 0 --profile-metric "$METRIC" \
    --profile-cases native_prepacked v2_prepacked --profile-replays 4 --timeout 1800 \
    --output "$RUN/$METRIC" || break
done
find "$RUN" -name focus.json -print
```

同一指标独立采集；每个 case 采 4 次回放 × 每图 4 次调用。要检查 A 的复制/stack 或直接对比 C/D，
从命令中去掉 `--profile-cases native_prepacked v2_prepacked` 即采四组。小报告为
`<指标>/T8192-seed0/<实现>/focus.json`；包含实际匹配的任务数、计数器原始列名、单位和有数值的行数。
若 `counter_status=not_observed`，不要当作零。设备任务时间累加不等于图耗时，各流水计数可重叠；
速度以未开 profiler 的 `time/layout_comparison.csv` 为准。

## A3 大 T：用输入搬运量验证二维大块路径

这是一条 opt-in 的单算子实验，不改服务调度、权重格式和原 V2。参考的是两类源代码，而不是照搬 A5 指令：

- Ascend C：`ops-nn/matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.cpp`
  的 `CheckLoadAndCalcSize` 同时考虑 L1 加载量和计算轮数；
  同算子的 `op_kernel/quant_batch_matmul_v3_pertoken_opt.h` 在一组 N 块的循环外设置 A。
  这是组织复用的例子，不据此推断本次原生 kernel 具体选了哪个模板。
- Triton-Ascend：`third_party/ascend/tutorials/03-matrix-multiplication.py` 用一个输出块沿 K 累加、再按行切片做输出处理；
  同目录的 `06-fused-attention.py` 展示二维 block pointer 和按物理布局读取后转置再 dot。
  借用的是访存与计算的组织方式；参考示例不是本算子的 INT8 正确性验证。

对单个 group，不做 split-K、每个 program 独占一个 BM×BN 输出块时，每次乘法的源码级有效输入字节数为
`T*K*ceil(N/BN) + K*N*ceil(T/BM)`（INT8）。第一项是每组输出列块都要读 X，第二项是每组输出行块都要读 W。
同一 K 元素参与哪些乘加不变，扩大的是一次加载服务的输出范围。K 循环结束后才转 FP32，先乘 Sw，再乘 Sx。

在 T/G/K/N = 8192/1/4096/1024、BK=64 时：

| BM×BN | X + W（有效字节） | 输出块数 | 源码 dot 次数 | 每块逻辑 INT32 累加器 |
| --- | ---: | ---: | ---: | ---: |
| 64×64 | 512 + 512 MiB | 2048 | 131072 | 16 KiB |
| 128×128 | 256 + 256 MiB | 512 | 32768 | 64 KiB |

旧 V2 D 的 AIC GM→L1 实测为 1024 MiB/调用，与第一行吻合；原生 B 约为 384 MiB/调用。
新路径预测的是有效读取量，不是 HBM 字节数或时延上限。硬件可拆分一次 dot，编译器也可能重复搬运；
更大的累加器或更少的并行任务都可能抵消收益。分行处理缩放是为了减少同时处理的 FP32 元素数，不保证不产生临时 workspace。

沿用 A/B/C/D，新增 E（新 kernel，真实转置权重视图）与 F（新 kernel，与 B/D 共用连续权重）。
以下命令在 A3 容器同一个 Bash 终端运行；不要拉起 vLLM 服务。不要在计时轮开 profiler 或 memscope。

```bash
cd /home/x50063292/vllm-ascend
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export QUANT_MODEL=/mnt/share/outputs/dsv4-0731-w8a8-int8-with-wo-20261103-024433
RUN=$(mktemp -d /home/x50063292/tqbmm-macro.XXXXXX)
COMMON=(--layout-abcd --quant-model "$QUANT_MODEL" --device npu:0 --layer 0 --tp-size 8 --tp-rank 0
        --tokens 8192 --timing-mode graph --graph-batch-size 4 --panel-k 64 --num-stages 2)
python -m pytest -q tests/e2e/pull_request/one_card/test_transpose_quant_batch_matmul_v2.py -k macro
```

通过后，第一轮比较旧 64 与新 128；第二轮保持旧、新都是 64（与第一轮 E/F 相比只改变新 kernel 的 BM/BN）。
这样不依赖旧 kernel 也能编译 128×128。两轮都要求逐元素严格一致、CPU 整数点积抽查和改变输入后的 graph replay 通过。

```bash
for SZ in 128 64; do
  python -u benchmark_tqbmm_v2.py "${COMMON[@]}" --block-shape 64 64 64 --macro-tile "$SZ" "$SZ" \
    --seeds 0 1 --iterations 60 --repeats 5 --output "$RUN/new-$SZ" || break
  cat "$RUN/new-$SZ/layout_comparison.csv"
done
```

最后单独采计数器，对照 B/D/F；三个 case 共用同一进程的数据与相同的逻辑调用数。

```bash
for METRIC in MemoryAccess PipeUtilization; do
  python -u benchmark_tqbmm_v2.py "${COMMON[@]}" --block-shape 64 64 64 --macro-tile 128 128 \
    --seeds 0 --profile-metric "$METRIC" --profile-cases native_prepacked v2_prepacked v2_macro_prepacked \
    --profile-replays 4 --timeout 1800 --output "$RUN/$METRIC" || break
done
find "$RUN" -name focus.json -print
```

- 先看 `new-128/layout_comparison.csv` 的 `A_over_E`，大于 1 才是在真实权重布局下超过拼接（仅 prequantized graph）。
  `F_over_B` 是排除在线权重复制后的耗时比，越接近 1 越好。
- `new-64` 的 `D_over_F` 是相同块大小的新旧结构比较；两轮的 F 耗时之比对应改变新 kernel 块大小的效果。
- 若 F 的 `aic_GM_to_L1_datas(KB)` 接近 524288 而延迟不降，转看 MTE2/MAC **绝对时间**、布局转换与临时 GM 写回；
  若仍接近 1048576，先查生成的 IR 是否重复读取 A/B，不再上调 stages。流水计数器不能相加。
- 若 128×128 首次编译报片上存储不足，保留报错，改测 `--macro-tile 64 128`（预测 768 MiB）；
  不放宽数值容差，不把失败配置计入性能表。

## H：在一次宽 K dot 内测试 MTE1 与 Cube 的重叠

G 的一次模拟中，上一条 MMAD 在 234034 ns 结束，下一组 MTE1 LOAD 在 234084 ns 开始；
MTE1 在 234239 ns 发出给 Cube 的信号，Cube 的 WAIT 在 234240 ns 结束。
因此此处有约 50 ns 在首条 LOAD 之前，155 ns 在首条 LOAD 到发信号之间；155 ns 是经过时间，不是某一条 LOAD 的耗时。

在 BiShengIR 的 `bishengir/lib/Template/lib/Cube/LocalMmad.cpp` 中，
INT8、128×128 的理论 L0 子块宽度为 `(64 KiB / 2) / 128 = 256`。
H 把交给同一次 `tl.dot` 的 K 改为 512，让该模板有机会在内部交替装入两个 K=256 的子块。
K=4096 时，每个输出 tile 的源码 dot 数从 32 降为 8。这个数不是硬件 MMAD 指令数。
H 与 G 复用同一个 tile-major 权重快照、输入、输出、grid 和 stages=2，串行执行；不做第二份权重打包。
H 只接受 K 为 512 的倍数，不更改业务默认路径。同步和物理缓冲仍由服务器安装的编译器生成。

### 正确性和无 profiler 计时

在容器内单独使用一张空闲 A3 卡，不启动 vLLM 服务。以下命令在同一个 Bash 终端执行：

```bash
cd /home/x50063292/vllm-ascend
RUN=$(mktemp -d /home/x50063292/tqbmm-l0-pair.XXXXXX)
MODEL=/mnt/share/outputs/dsv4-0731-w8a8-int8-with-wo-20261103-024433
AB=(--l0-panel-ab --quant-model "$MODEL" --device npu:0 --layer 0 --tp-size 8 --tp-rank 0
    --tokens 8192 --timing-mode graph --graph-batch-size 4 --timeout 1800)

timeout -k 15s 10m python -m pytest -qx \
  tests/e2e/pull_request/one_card/test_transpose_quant_batch_matmul_v2.py -k l0_pair \
  && python -u benchmark_tqbmm_v2.py "${AB[@]}" --seeds 0 1 --warmup 10 --iterations 60 --repeats 8 \
       --output "$RUN/time" \
  && cat "$RUN/time/layout_comparison.csv"
```

两个 seed 都看 `G_over_H`（新方案相对旧方案）与 `A_over_H`（相对拼接）；大于 1 为 H 更快。
`H_over_B` 是 H 耗时除以原生预打包耗时，越小越好。计时前必须通过全输出严格检查、CPU 点积抽查及改输入回放。
如编译报片上内存不足，或严格检查失败，保留 `time/logs/` 或 pytest 的首个错误，不把 H 记作通过。

### 计时后单独采 PMU 或模拟

```bash
python -u benchmark_tqbmm_v2.py "${AB[@]}" --seeds 0 --profile-metric PipeUtilization \
  --profile-cases native_prepacked v2_macro_tile_major v2_macro_l0_pair --profile-replays 4 --output "$RUN/pipe"
find "$RUN/pipe" -name focus.json -print

for CASE in G H; do
  msprof op simulator --soc-version=Ascend910_9382 --core-id=0 --launch-count=1 \
    --kernel-name=_transpose_quant_batch_matmul_v2_kernel_macro --output="$RUN/sim-$CASE" \
    "$(command -v python)" -m tools.dsv4_a3_wo.simulate_l0_pair "$CASE" || break
done
```

两个模拟进程分别只提交一次目标 kernel。对照同一 Cube core、同一输出 tile 的稳态区间：
看下一块的 L1→L0 LOAD 是否在当前 MMAD **结束前**开始，结合目标缓冲地址和成对 SET/WAIT 确认依赖。
按相同 K 工作量比较等待时间和 MMAD 占比，不要比较两张图上单条指令的宽度。
如果 H 更快但没有新的重叠，记录性能收益，不把收益归因于 L0 双缓冲。

## I：验证把 H 的 dot K 从 512 加宽到 1024 是否值得

在 `--l0-panel-ab` 上增加 `--l0-quad` 才启用 I。G/H/I 共用一个 plan、同一份 tile-major 权重和输出；
不改变 128×128 输出分块、grid、stages=2、INT32 累加或缩放顺序。I 仅接受 K 为 1024 的倍数。
K=4096 时，每个输出 tile 的源码 dot 从 8 次降到 4 次，相邻 dot 的边界从 7 处降到 3 处。
这是减少跨 dot 同步的实验，并不意味着少做一半矩阵乘，或硬件 WAIT 自动减半。
逻辑输入字节总量不变，每步两个 INT8 操作数合计从 128 KiB 增至 256 KiB；这是操作数大小，不是 UB 分配量。

在未启动服务、未开启 profiler 的 A3 容器 Bash 中执行：

```bash
(
  set -eu
  cd /home/x50063292/vllm-ascend
  MODEL=/mnt/share/outputs/dsv4-0731-w8a8-int8-with-wo-20261103-024433
  test -r "$MODEL/config.json" || { echo "找不到 $MODEL/config.json"; exit 1; }
  RUN=$(mktemp -d /home/x50063292/tqbmm-hi.XXXXXX)
  echo "输出：$RUN"
  timeout -k 15s 10m python -m pytest -qx tests/e2e/pull_request/one_card/test_transpose_quant_batch_matmul_v2.py \
    -k 'l0_pair or l0_quad'
  python -u benchmark_tqbmm_v2.py --l0-panel-ab --l0-quad --quant-model "$MODEL" \
    --device npu:0 --layer 0 --tp-size 8 --tp-rank 0 --tokens 8192 --seeds 0 1 \
    --timing-mode graph --graph-batch-size 4 --warmup 10 --iterations 60 --repeats 10 --timeout 1800 \
    --output "$RUN/time"
  cat "$RUN/time/layout_comparison.csv"
)
```

10 轮覆盖 A/B/G/H/I 全部五个计时位置各两次。每个 seed 须先通过严格数值和改变输入的回放检查。
分别看 `H_over_I`（I 是否优于 H）、`A_over_I`（I 是否超过拼接），大于 1 才是 I 更快；
`I_over_B` 越接近 1 表示与原生预打包参考耗时越接近。若 I 编译或数值失败，不回退到 H 冒充 I。
可选机制验证：上节模拟命令中的 `for CASE in G H` 改为 `for CASE in H I`，使用新的输出目录。
同一 core、稳态下按相同 K 工作量比较累计 Cube 等待和 MMAD 占比，排除 tile 结束的 FIXP 等待。

## 结构对照：INT32 主循环、W 方向和整块输出

仅用于 A3、G=1、预量化输入。每个候选、T、seed 单独起进程，与 A/B/I 同轮测量。
I 固定关闭自动子块绑定，只有名称以 `-on` 结尾的候选打开；实际编译参数保存在
报告的 `structure_compiles`。不要再叠加旧 bind-off 包装脚本或 `--l0-panel-ab`。

| 参数 | 变化 |
| --- | --- |
| P0 / P1 | 原生 / Triton 直接输出未缩放 INT32，对照完整 CPU 点积并验证换输入回放。写回字节翻倍，不能把与 I 的差值当作缩放耗时。 |
| PK | 使用 K 的 NK 权重分块及读取方式，其余与 P1 一致。比较 PK 和 P1 可观察改布局对 INT32 路径的影响；P0 是原生 INT32 参考。 |
| K | 提前把 W 按 `[G,Nt,K/1024,128,1024]` 的顺序写入三维 ND 缓冲区 `[G*Nt*(K/1024),128,1024]`，每次读 128 行再转置给 dot。保留 I 的分片写回。 |
| N-off / N-on | 保留 I 的 W，整块缩放写回，比较自动子块绑定关 / 开。 |
| KN-off / KN-on | 同时使用 K 的 W 和 N 的整块输出，比较绑定关 / 开。 |
| KNG-on | 以 KN-on 为对照，沿 M 每 4 个 tile 组成一组，组内让相邻 program 先处理相同的 N 列块。目标是提高 W 的缓存复用，不减少逻辑读取量。 |
| KNS-on | 以 KN-on 为对照，把两条 scale 向量加载移到 K 循环前。仍在 INT32 累加完成后按原顺序乘 Sw、Sx；实际重叠由编译器决定。 |
| KNGS-on | 同时启用分组和 scale 提前加载。 |

仅检查 K/KN 的权重格式和字节顺序时，可在 A3 上执行以下测试，无需权重文件或 Triton 编译：

```bash
python -m pytest -q tests/e2e/pull_request/one_card/test_transpose_quant_batch_matmul_v2.py::test_macro_nk_panel_nd_storage
```

全组计时：

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-structure.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --structure-cases P1 P0 PK K N-off KN-off N-on KN-on KNG-on KNS-on KNGS-on --tokens 8192 --seeds 0 1 \
  --timing-mode graph --device npu:0 --tp-size 8 --tp-rank 0 --timeout 1200
```

查看 `layout_comparison.csv`：只给完整 BF16 算子计算 A 和 I 相对候选的加速比。
每轮先做严格检查；非致命候选失败保存在 `results.json` 的 `failures` 中，最终返回非零。
设备异常或超时直接停止，前面完成的报告保留在 JSON。计时结束后单独采集，不混用 profiler 延迟和无插桩计时。

```bash
for metric in PipeUtilization MemoryAccess L2Cache; do
  python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/$metric" \
    --profile-targets KN-on PK P0 P1 I B --tokens 8192 --seeds 0 --device npu:0 \
    --layer 0 --tp-size 8 --tp-rank 0 --timing-mode graph --warmup 20 --timeout 300 \
    --graph-batch-size 4 --profile-replays 4 --profile-metric "$metric" || break
  cat "$RUN/$metric/profile_summary.csv"
done
```

结构采集使用独立进程，每个进程只启动一次 profiler。`--profile-targets` 只采指定对象；
旧命令 `--structure-cases` 搭配 `--profile-metric` 时每个 T/seed 自动加一次 B、I。
采集前完成预热和精度检查，把全部回放作为一个记录步骤，显式调用 `step()` 保存。
每个目标完成即更新 `profile_summary.csv`。超时后查看 `results.json` 的 `failures`
和 `logs/case-*.log`（每 90 秒打印堆栈），补采时使用新目录和剩余目标。
每组 `profile_summary.csv` 的 `case` 是该进程的唯一采集目标。
`matmul_us` 是单次矩阵乘任务的平均时长，不是整张图的延迟。每项计划采集 16 次调用。
`check_tasks` 表示记录异常或不能一一匹配，`partial_coverage` 表示部分计数器未覆盖全部调用，
`not_observed` 表示未观测到请求的计数器。空白不是零；可查对应目录的 `focus.json` 核对。

## A3 非对称 panel 实验：PA / PAK / AN-on / AKN-on

仅通过结构实验入口启用，不改变服务、I、PK 或 KN-on 的分派。每个 program 计算一个
128×256 输出块。在每轮 K=1024 内，加载一次 128×1024 的 X 和四次 256×256 的 W，
每个 W 块配合 X 的两个 K=128 切片做两次 INT32 累加。K 必须是 1024 的倍数；
T 尾部补零，N 尾部在绑定时补齐，写回时屏蔽尾部。两种 W 都从原始 128 列快照重新打包一次。

| 权重面板顺序 | INT32 诊断 | BF16 融合（自动 sub-block 绑定开启） |
| --- | --- | --- |
| [K, N] | PA | AN-on |
| [N, K]，按 K=256 分段，dot 前转置 | PAK | AKN-on |

T=8192、G=1、K=4096、N=1024 时，逻辑输入读取为 X 128 MiB + W 256 MiB，
旧 128×128 方案为 X 256 MiB + W 256 MiB。单个累加块从 64 KiB 增至 128 KiB。
这是源码层面的读量和容量模型；实际是否生成 LOAD3D、是否重复搬运、是否能编译和重叠需要 A3 验证。
原先为 PK 预存的 NK 面板按 K=1024 分块，不能直接传给 PAK/AKN-on。

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-asym.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --structure-cases P0 PK PA PAK KN-on AN-on AKN-on --tokens 8192 --seeds 0 1 \
  --device npu:0 --layer 0 --tp-size 8 --tp-rank 0 --timing-mode graph \
  --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 1200
```

仅将 PA/PAK 同 P0、PK 比较。AN-on 和 AKN-on 在同轮对比 KN-on、A、B；
只有 BF16 的 `A_over_probe > 1` 表示该候选快于拼接。每个 worker 均先验证精度和改输入回放。

## A3 宽 N 直接点积：PWK256 / PWK512 / WKN256-on / WKN512-on

固定 128×256 输出块，沿用 PK/KN 的 NK 布局和主循环。每步加载 X[128, BK] 和
W[256, BK]，将 W 转置后直接做一次 `tl.dot`，不显式切分操作数或累加器。
BK 同时决定两边面板的 K 宽度和源码 dot 的 K 宽度。因为还要测 I，K 须为 1024 的倍数。
绑定时按各自 BK 重打包一次，图回放和计时都不包括权重打包。

在 T=8192、G=1、K=4096、N=1024 下，三种宽 N 方案的逻辑输入读取均为 384 MiB。
PAK/AKN 的源码 dot 数为 8192，BK=256 和 512 分别为 4096 和 2048。
这些数字不是实测 MMAD 数或 HBM 流量。可在 `results.json` 的 `layout_abcd` 中核对
`probe_tile`、`a_panel_k`、`b_panel_k` 和 `predicted_probe`。

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-wide.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --structure-cases PK PWK256 PWK512 KN-on WKN256-on WKN512-on --tokens 8192 --seeds 0 1 \
  --device "$DEVICE" --layer 0 --tp-size 8 --tp-rank 0 --timing-mode graph \
  --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 1200
```

`PWK*` 与 PK 比较 INT32 主体；`WKN*-on` 与 KN-on、A 比较完整 BF16 路径。
如需同轮复测非对称方案，追加 PAK 和 AKN-on 到 `--structure-cases` 列表。
上述名称也可直接用于 `--profile-targets`。

## W512 常驻调度与跨输出块流水实验

复用 PWK512 / WKN512-on 的 128×256×512 直接点积、NK 权重和两级流水配置。
仅以下候选改变调度。每组启动 `min(24, tiles_per_group)` 个逻辑 program，按
`pid + i * PROGRAMS` 分配输出块。这里的 24 是实验参数，不是 profiler 的 Block Num。

| 调度 | INT32 | BF16 | 要比较的变化 |
| --- | --- | --- | --- |
| 基线 | PWK512 | WKN512-on | 每块一个 program |
| R | PWK512R | WKN512R-on | 常驻循环，逐块处理 |
| R2 | PWK512R2 | WKN512R2-on | 配对对照，拆出前块最后一次和后块第一次 dot |
| F | PWK512F | WKN512F-on | 相比 R2，在前块最后一次 dot 前加载后块首个 X/W 面板 |
| V | — | WKN512V-on | 相比 R2，启动后块第一次 dot 后再缩放并写回前块 |
| FV | — | WKN512FV-on | 同时启用 F 和 V |

只对两个完整轮次配对。T=8192、G=1、N=1024 时，24 个 program 每个处理 5 对，
再由前 16 个 program 各处理 1 个尾块。不满两个完整轮次时只走逐块循环。
每块重置 INT32 累加器，配对间不传递面板。V/FV 在源码中临时保留上一块 FP32 值；
不显式申请全局 workspace。物理缓冲、溢出和流水重叠要用 IR 或设备时间线确认。
在 `results.json` 的 `layout_abcd` 下检查 `persistent_schedule`、`logical_grid`、
`pairs_per_program`、`unpaired_tiles_per_group`。

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-persistent.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --structure-cases PWK512 PWK512R PWK512R2 PWK512F \
    WKN512-on WKN512R-on WKN512R2-on WKN512F-on WKN512V-on WKN512FV-on \
  --device "$DEVICE" --layer 0 --tp-size 8 --tp-rank 0 --tokens 8192 --seeds 0 1 \
  --timing-mode graph --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 300
```

先比较同一输出类型下 R 对基线、R2 对 R，再比较 F/V/FV 对 R2。
计时前执行严格精度和改输入回放检查。初次验证可加 `--check-only`，另选输出目录。
用 `--profile-targets` 采集独立候选；若 Block Num 和流水绝对时间为零，
不要用逻辑 grid 推算实际核数或用零值判断没有执行。

## WKN512R 的 K 展开与固定形状对照

`--r-sweep` 只用于单算子实验，不改变服务。每个候选和 seed 独立启动 worker，
同进程复测 A（拼接）、B（预打包原生）和 I，校验精度与改输入回放后再计时。
所有候选都保留原版 R 的 NK 权重布局、128×256×512 分块、24 个 program 和两级流水。

- `WKN512R-on` 是未修改的基线。`WKN512RU2-on`、`RU4`、`RU8` 每次展开 2、4、8 个
  连续 K 面板，仍按原顺序累加。单独使用 RU 时，K 必须是展开组宽度（512 × 展开倍数）的整数倍。
- `WKN512RS-on` 仅接受 [T,G,K,N]=[8192,1,4096,1024]。每个 program 的 N 列块不变，
  组内复用权重面板地址和权重 scale，提前读取每块的激活 scale，无掩码写回。先处理 10 个完整轮次，
  再由前 16 个 program 各处理一个尾块。`RSU2`、`RSU4`、`RSU8` 在此基础上展开 K。

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-RU.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --r-sweep --device npu:0 --tokens 8192 --seeds 0 1 --timing-mode graph \
  --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 300
cat "$RUN/timing/layout_comparison.csv"
```

比较同一 seed 的 `probe_ms` 与原版 R；`A_over_probe > 1` 表示快于拼接，
`probe_minus_B_us` 为相对 B 多用的微秒数（负值表示更快）。如需只测部分候选，
用 `--structure-cases WKN512R-on WKN512RSU2-on` 替换 `--r-sweep`。

## R 的权重预读与非对称面板对照

`--r-supply` 仅在单算子实验中启用。默认 T=8192，每个候选在独立进程中与 A/B/I 同测；
输入已量化，权重按候选的 W 面板宽度提前打包为 NK，计时不含打包和动态量化。
保留 R 的 128×256 输出块、常驻调度、INT32 累加、缩放顺序和 BF16 输出。

| 候选 | X 面板 K | W 面板 K / dot K | 每块 X/W 加载次数（K=4096） | 源码调度 |
| --- | ---: | ---: | ---: | --- |
| WKN512R-on | 512 | 512 | 8 / 8 | 原版 R |
| WKN512RW-on | 512 | 512 | 8 / 8 | 先读同一步 W，再读 X |
| WKN512RWL-on | 512 | 512 | 8 / 8 | 当前 dot 前请求下一块 W |
| WKN512RA-on | 1024 | 256 | 4 / 16 | X 分四段，W 整块参与 dot |
| WKN512RAW-on | 1024 | 256 | 4 / 16 | RA 加跨 X 面板的 W 预读 |
| WKN512RA512-on | 1024 | 512 | 4 / 8 | X 分两段，保持 R 的 dot K |

所有方案要求 K 是 1024 的正整数倍。RWL 和 RAW 仅支持 K ≤ 4096：
为避免把 W 面板作为动态循环的跨迭代变量传递给编译器，静态展开 K 循环，
每个输出块仅预读第一个 W，随后在当前 dot 前请求下一个 W，最后一个 dot 不再预读。
因此速度差异也包含展开的影响。实际 MTE2 发射顺序和 Cube 等待时间需用仿真确认。

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-R-supply.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --r-supply --device npu:0 --tokens 8192 --seeds 0 1 --timing-mode graph \
  --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 300
cat "$RUN/timing/layout_comparison.csv"
```

每个计时 worker 成功后更新 CSV。先看同一 seed 的 `probe_ms` 是否低于原版 R，
再比较 `probe_minus_B_us`。只复测部分候选时，用 `--structure-cases` 后接表中的完整名称
替换 `--r-supply`。单独采集 PMU 时可改用 `--profile-targets B WKN512R-on WKN512RA-on`
及 `--profile-metric PipeUtilization`，选择新的输出目录。

## RWL 的 L1 容量对照

在 Ascend910_9382 上，原版 RWL 的一次编译报告 CBUF 需求为 640 KiB，超过 512 KiB。
`--r-lookahead` 保留 R 基线，不重复运行已知溢出的全展开、自动多缓冲开启组合。
以下候选均使用 128×256×512、NK 权重、`num_stages=2` 和自动子块绑定。

| 候选 | W 请求顺序 | BiSheng 自动多缓冲 |
| --- | --- | --- |
| WKN512R-on | 原版 R | 保持默认 |
| WKN512RWL-MBoff-on | 原版 RWL，全展开、跨组预读 | 关 |
| WKN512RWL2-on | 两块一组，组内预读 | 开 |
| WKN512RWL2-MBoff-on | 两块一组，组内预读 | 关 |

RWL2 每组按 W0、X0、W1、dot0、X1、dot1 顺序提交，组间只传递 INT32 累加结果。
当 K=4096 时每个输出块仍读取 8 块 X、8 块 W。实际 L1 分配和发射顺序由编译器决定。
`MBoff` 只改当前 worker 中供数实验内核的编译参数，结尾 `-on` 仍指自动子块绑定。
检查 `results.json` 中的 `structure_compiles` 或失败 worker 日志中的 `[macro JIT]`。

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-R-lookahead.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --r-lookahead --device npu:0 --tokens 8192 --seeds 0 1 --timing-mode graph \
  --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 300
cat "$RUN/timing/layout_comparison.csv"
```

同一 seed 下比较两个 MBoff 候选以观察分组的影响，再比较两个 RWL2 候选以观察自动多缓冲的影响。
以同轮 R 的 `probe_ms` 为性能基准。若要复现旧版溢出，单独运行 `--structure-cases WKN512RWL-on`。

## R 的 64 KiB 权重面板实验

`--r-split` 对照两种 X 面板宽度和三种 W 读取方式。所有候选都以 128×256 为输出分块，
使用 K=512 的源码 dot 和常驻调度。N64 和 K64 表示沿哪个维度拆分权重，不是跨核 Split-K。

| X 面板 | W 整块 128 KiB | W 沿 N 拆为 2×64 KiB | W 沿 K 拆为 2×64 KiB |
| --- | --- | --- | --- |
| 128×512，64 KiB | WKN512R-on | WKN512RN64-on | WKN512RK64-on |
| 128×1024，128 KiB | WKN512RA512-on | WKN512RAN64-on | WKN512RAK64-on |

- N64 直接读两块 128×512 的 NK 权重，共用 X，分别累加两块 128×128 的 INT32 输出并独立缩放写回。
  不需要拼接 W，但源码 dot 和写回次数翻倍。
- K64 预打包时保留 256 列、每行 256 个 K 元素。内核读两块 256×256，用 `insert_slice` 按 K 顺序
  还原 256×512，再做一次完整 dot。这是诊断路径，注意检查额外的片上复制或中间结果落到 GM。
- 对 T=8192、G=1、K=4096、N=1024，单个输出块共读 X 512 KiB、W 1024 KiB，
  全部 256 块的逻辑输入量仍为 384 MiB。比较同一行的基线可以排除 X 读取粒度变化。
  `results.json` 的 `layout_abcd.predicted_probe` 记录源码请求和 dot 形状，不能代替物理指令计数。

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-R-split.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --r-split --device npu:0 --tokens 8192 --seeds 0 1 --timing-mode graph \
  --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 300
cat "$RUN/timing/layout_comparison.csv"
```

计时不含预打包和动态量化。仿真时检查 W 的 `process_bytes` 是否为 65536、
MMAD 的连续发射次数和 MTE1→Cube 的等待时间。实际 L0 分块由编译器决定。

## R 的核内与跨核同步对照

`--r-sync` 复用同一个 WKN512R 内核（128×256×512、stages=2、自动子块绑定开启）。
只在实验 worker 内改变 R 的 BiShengIR 参数。不修改已安装的编译器、服务路径或 A/B/I 对照。
False 表示使用另一种同步生成算法，不是关闭同步保护。

| probe | 核内 GraphSyncSolver | 跨核 GSS |
| --- | --- | --- |
| WKN512R-on | 保留默认 | 保留默认 |
| WKN512R-S1-on | False | True |
| WKN512R-S2-on | False | False |
| WKN512R-S3-on | True | False |

```bash
RUN=$(mktemp -d /home/xusiyuan/tqbmm-R-sync.XXXXXX)
python -u benchmark_tqbmm_v2.py --quant-model "$QUANT_MODEL" --output "$RUN/timing" \
  --r-sync --dump-sync-ir --device npu:0 --tokens 8192 --seeds 0 1 --timing-mode graph \
  --warmup 20 --iterations 60 --repeats 5 --graph-batch-size 4 --timeout 300
cat "$RUN/timing/layout_comparison.csv"
cat "$RUN/timing/sync_ir.csv"
```

- `probe_minus_R_us` 是候选减去相同 T、seed、模式的 R 耗时，负值表示更快。
  R 失败则对应列留空。先检查 A/B 的稳定性，再比较两个 seed。
- `--dump-sync-ir` 在首次 JIT 保存同步 pass 后的 IR 和实际命令到 `sync_ir/`，不在计时循环内。
  `sync_ir.csv` 汇总成功 worker 的核内 pass 和 MmadL1 最后两个同步参数。
  `-1/-1` 表示模板自行管理两个反向事件；两个非负 ID 表示外部传入事件。
  未解析的值保留 SSA 名，没采到则标记 `not_observed`。静态事件不代表实际等待时长。
- 若只复测 S1，可用 `--structure-cases WKN512R-S1-on` 替换 `--r-sync`，使用新输出目录。
  采集 PMU 可单独用 `--profile-targets B WKN512R-on WKN512R-S1-on --profile-metric PipeUtilization`。
  若编译器不支持打印 IR，可去掉 `--dump-sync-ir`。超时或设备错误会终止后续任务，已完成的结果保留。
