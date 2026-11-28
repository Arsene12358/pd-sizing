# pdsize：从数据集和两个单压算出 P:D 配比

给一个数据集、P 和 D 两个引擎的启动参数、一组 SLA，给出五样结果：P:D 配比（引擎个数）、压测路数、预估首 token 时间、预估 TPOT、吞吐。
两种模式用同一批输入并排给出：**简单模式** = 速率匹配公式（各卡当作一样满）；**复杂模式** = 按路数回放。验收看复杂模式，简单模式是对照。

所有命令在这个例子的目录（`cases/6000d-glm53/`）下运行。本机同一时刻只能跑一份 `sizing.py`（有锁，第二份会等），每份最多 4 个进程。

> 这份说明是在 6000D 站点上写的。文中 `code/stress/` 下的站点脚本（`pstress.sh`、`psf_*.sh`、`psb_*.sh`、`dsm_run.sh`、`agx_*.sh` 等）在仓库里位于 `site/scripts/`；不带集群细节的档位脚本是 `code/stress/plevels.sh` 和 `code/stress/dlevels.sh`，用法见 `CASE.md`。这些脚本都只是这个例子的做法，不保证能在别的环境直接运行，见 `code/README.md`。

## 流程

| 步 | 做什么 | 命令 | 产出 |
|---|---|---|---|
| 0 | 写配置 | 拷一份 `configs/*.json` 改 | 配置文件 |
| 1 | 回放（不用 GPU）| `python3 code/pdsize/sizing.py CONFIG stage1` | `OUT/stage1.json` |
| 2 | P 单压 | 见下 | P 表 JSON |
| 3 | D 单压 | 见下 | D 曲线 JSON |
| 4 | 配比 | `python3 code/pdsize/sizing.py CONFIG solve` | `OUT/solve.json` |
| 5 | 给定配置的预测 | `python3 code/pdsize/sizing.py CONFIG at KD,KP,路数 [...]` | `OUT/at.json` |
| 6 | 对实测 | `python3 code/pdsize/validate.py OUT.md CONFIG=TAG:KD:KP:路数[,...]` | 差距表 |

步骤 2 和 3 互不依赖（D 单压的上下文来自步骤 1，步骤 1 里 P 是理想的）。步骤 1 约 2 分钟，步骤 4 约 2 分钟。

步骤 1 的结果存着输入和代码的校验值（`sizing.py` 和 `replay_agentx.py` 两个文件整份）。这两个文件改了任何一处，下一次运行都会把步骤 1 重算一遍，即使改的地方步骤 1 用不到。`results/pdsize/` 里存着的步骤 1 结果是用 2026-11-28 之前的 `sizing.py` 算的，重跑时会先重算。

## 配置文件（没有默认值；缺键或多出不认识的键都会报错）

| 块 | 字段 | 来源 |
|---|---|---|
| `dataset` | 数据集文件（`code/dryrun/weka_chains_split.json`：每条对话的请求链和子 agent）| 数据集 |
| `client` | `wall` 测试时长；`seed`、`start_min`、`start_max`、`warmup_req`、`idle_cap`；`grace`、`tail` | 客户端命令行；`grace` / `tail` 是客户端统计吞吐时的收尾（30 s）和分母多出的时间（40 s），从它的输出读出 |
| `router` | `decode_rank_policy`（目前只实现 `least_in_flight`）| 路由器启动参数 |
| `decode` | `ranks`、`gpus`、`pool`（每卡 KV 容量）、`reserve`、`max_running_per_card`、`acceptance_length`；`curve`（D 曲线文件）| 启动参数和启动日志；D 单压。回放（步骤 1）不需要曲线文件；曲线文件里的引擎参数和这里不一致会报错 |
| `prefill` | `name`、`gpus`、`table`（P 表文件）、`max_running`、`chunk`、`state_slots`；`schedule_policy`（`shortest-prefill-first` 或 `fcfs`）、`aging_factor`、`requests_per_forward`（`fcfs` 时后两个填 `null`）；`cache_hit_rate`（只有简单模式用：前缀缓存命中率，按 token 算，如 `0.9454`；填 `null` 则用回放算的值）| P 单压；启动参数（`--schedule-policy`、`--shortest-prefill-aging-factor`）；启动日志（检查点容量）；`requests_per_forward` = 每引擎最多同时跑的请求数 ÷ 流水线级数（32 ÷ 4；引擎源码 `managers/scheduler.py` 里没给 `--pp-max-micro-batch-size` 时的取法）。这些值引擎启动日志的 `server_args={...}` 一行里都有 |
| `sla` | `tpot_ms`、`tpot_stat`、`ttft_s`、`ttft_stat`（p50 / p90 / p99）、`tolerance` | 要求 |
| `budget` | `gpus`、`decode_engines` | 资源 |
| `settings` | `repeats`（单压每档批数）、`eps`（二分的数值精度）| 不是模型参数 |
| `out` | 结果目录 | |

约定值有两个。推测解码的接受长度（`decode.acceptance_length`）在 D 单压里固定，随曲线文件记录，配置里的值必须和曲线文件一致。简单模式的缓存命中率（`prefill.cache_hit_rate`）取同一数据集、引擎、缓存配置下一次真实运行里客户端报告的缓存读取比例；它很敏感（差 0.5 个点，P 要算的 token 差约 9 %），要填到小数点后两位（百分数）。

### 复杂模式回放的调度规则

复杂模式的每个结果都会把它用的规则打印出来，并存进结果文件的 `inputs.rules`。现在是这几条：

| 规则 | 现在的做法 | 来自哪里 | 能不能配置 |
|---|---|---|---|
| 对话分给哪个 P 引擎 | 一条对话固定在一个 P 引擎上，新对话轮流分 | 路由器的会话亲和 | 不能（只有这一种）|
| P 引擎里先算谁 | **短请求优先**：等着的请求里要算的 token 最少的先算，等久了提高优先级（老化系数 0.05），一次前向最多 8 个请求 | P 引擎启动参数 | 能：`prefill.schedule_policy` = `shortest-prefill-first` 或 `fcfs`，`aging_factor`，`requests_per_forward` |
| 一次前向装多少 | 最多 4,096 个未命中 token，同时最多跑 32 个请求 | P 引擎启动参数 | 能：`prefill.chunk`、`prefill.max_running` |
| P 的检查点 | 每个引擎只留最近服务过的 841 条对话的检查点，其余的下一次整段重算 | 启动日志（1,683 个槽，一条对话占 2 个）| 能：`prefill.state_slots` |
| 交接时间 | 最后一次前向结束到首 token 之间加 0.65–0.90 s，按 P 里面的请求数查 | P 表（`handover_levels`，接 D 的单压才有）| 随 P 表；表里没有就不加 |
| 请求分给哪张 D 卡（配平）| **在途请求最少的那张卡**，并列时从随机位置起取第一张 | 路由器的分卡规则 | 键是 `router.decode_rank_policy`，目前只实现 `least_in_flight` |
| D 的准入 | 请求占「提示长度 + 16,384」的 KV 和一个运行名额（每卡 20 个），不够就排队，先到先服务 | D 引擎启动参数 | 能：`decode.reserve`、`decode.max_running_per_card`、`decode.pool` |
| D 的速度 | TPOT = 曲线（平均每卡条数）+ 0.266 ms ×（最忙的卡多出的条数）| D 单压 | 随 D 曲线文件 |

要加一种新策略（比如另一种 D 分卡规则），要在 `replay_agentx.py` 里实现它，再把名字加进 `sizing.py` 的检查；配置里填没实现的名字会直接报错。

## P 单压（约 30 分钟）

量一个 P 引擎饱和时每秒能算多少未命中 token，以及各负载下的首 token 时间。P 引擎按端到端的启动参数起，**并接上 D 引擎**：单独压一个 P 引擎（下面的旧做法）量出的饱和吞吐高 7 %（同一种数法：27,490 对 25,656），原因见设计文档 3.2。

```bash
# 本机：从回放里抽请求集（每个请求 = 已缓存长度 + 新 token 数）。--prefix-budget = 前缀总量上限：
# 每个引擎分到的前缀要超过它的显存缓存（启动日志的 max_total_num_tokens），总量不超过提示词文件减去留给新 token 的一段
python3 code/pdsize/pset.py CONFIG results/pdsize/pset_pp4_fs440.json --prefix-budget 44000000
```

上机（跳板机）只有一个入口 `site/scripts/pstress.sh`：起一次引擎，预热一次，逐档加在途数，压到 token 吞吐不再涨。不给 D 加负载，不加对照段，最多接一个 D 引擎。

```bash
# DATTACH=1（默认）：P 后面接一个空闲的 D 引擎。3 台机器，约 30 分钟。做表用 ptable_psf.py
env PXENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 PXARGS="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05" HICACHE=150 \
    GRP=1 FP8D=2 DXENV="D 引擎的环境变量" XARGS="D 引擎的额外参数" DUR=60 SKIP=15 TOL=0.05 WARMC=2 \
    ./pstress.sh RUN P的节点 请求集.json "4 6 8 12 20 36" 16 "D 的节点"
# DATTACH=0：只起一个 P 引擎，不接 D。1 台机器，约 16 分钟。做表用 ptable_psb.py
env DATTACH=0 PXENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 HICACHE=150 DUR=60 SKIP=15 TOL=0.05 ./pstress.sh RUN P的节点 请求集.json "2 4 8 16 32"
```

| | `DATTACH=1`（默认）| `DATTACH=0` |
|---|---|---|
| 脚本 | `psf_levels.sh` + `pstress_pd.py`（调用端到端的 `agx_p2.sh`、`agx_d5.sh`）| `psb_levels.sh` + `pstress_set.py`（`pfboot_sa2.sh`）|
| 引擎 | 端到端那一套：一台机器两个 PP4（PD 模式）+ 一个 DEP16 | 一个 PP4，非 PD 模式 |
| 和端到端不同的地方 | D 是空闲的 | 不传 KV；专家层走另一条 kernel 路径；先到先服务；前缀都在显存里 |
| PP4 饱和吞吐（2026-11-27）| 25,656 token/s | 27,490（高 7 %）|
| 表里的标记 | `decode_attached: true` | `decode_attached: false` |

`DATTACH=0` 高估的 7 % 会直接变成 P 先到头的配置多选的路数（2026-11-27 的 516 路首 token 没过就是这样来的），所以默认接 D。

**D 忙不忙不影响 P**（psd1，2026-11-27，一次性的排查，不属于方法）：D 每卡挂 6 条和 17 条长输出请求时，P 各档的 token 吞吐、交接时间、首 token 时间和 D 空闲时相差都在 1.5 % 以内（饱和值 25,841 / 25,896 / 25,696）。所以 P 单压不需要给 D 加负载。排查用的脚本是 `site/scripts/psfd_go.sh`、`psfd_levels.sh`、`pdload.py`。

下面讲 `DATTACH=1` 的细节。

起端到端那一套引擎（一台机器上两个 PP4 + 一个 DEP16），不起路由器和官方客户端。每个请求同时发给一个 P 引擎和 D 引擎（同一个 bootstrap room），只出 1 个 token，D 回了才算完，所以首 token 时间里含 KV 交接。先把每个前缀发一遍（预热，之后不清缓存：前缀总量超过显存缓存，会像端到端那样从主机内存读回）；然后每个引擎保持 N 个请求在途，每档压 `DUR` 秒（前 `SKIP` 秒不计）；token 吞吐比上一档涨不到 `TOL` 就停。

**在途不等于在 P 里面**。一个在途的请求有三个去处：在 P 引擎里（排队或在算）、算完了 KV 正在交给 D、在 D 上走第一步。交接约 1 s，所以在途 4 个时 P 里面只有 1–2 个。档位要比想要的「P 里面的个数」多取几个（这次取 4、6、8、12、20、36）。每档除了客户端的一行 `RESULT`（`runs/RUN/sweep.log`），脚本还读 P 引擎自己的日志，每个引擎写一行 `ENGINE`（`runs/RUN/engine.log`：每秒前向次数、每秒新 token、排队数、还在交接的请求数）。

```bash
# 本机：取回 sweep.log 和 engine.log 后做表
python3 code/pdsize/ptable_psf.py results/RUN/sweep.log results/RUN/engine.log results/pdsize/ptable_pp4_fs.json --gpus 4 --tol 0.05 --name "..."
```

做表时每档的换算（都是量出来的数，没有拟合）：

- 还在交接的个数 I：引擎日志。
- D 第一步的时间 d = 首 token 时间 − P 引擎自己回包的时间。
- P 里面的个数 = 在途 − I − 请求速率 × d。
- 交接时间 = I ÷ 请求速率 + d。
- token 吞吐用引擎自己数的；客户端数的带着时间窗两头的误差，并排打印。

表里比旧表多两样：`levels` 的横轴是「P 里面的个数」，`handover_levels` 按同一个横轴给交接时间（复杂模式把它加在首 token 上）。

`DATTACH=0` 的做法（约 16 分钟）：`psb_levels.sh` + `pstress_set.py`，单独起一个 P 引擎、不接 D，每档先清缓存再预热；请求集 `pset_pp4.json`（31 个，前缀留在显存缓存里）。它的表是 `ptable_pp4_psb.json`。
过渡用的表 `ptable_pp4_fs340.json` = 旧表各档 × 0.9005，由 `results/pdsize/ptable_pp4_fs340.make.py` 生成；只在全栈单压跑完之前用过，已被 `ptable_pp4_fs.json` 取代。

P 表：`tps_sat`（饱和 token 吞吐）、`levels`（P 里面的请求数 → token 吞吐）、每档的负载率和首 token 分位数。

- 简单模式：一个 P 引擎的请求速率上限 = `tps_sat` ÷ 回放给出的该路数每请求未命中 token。
- 复杂模式：P 引擎在回放里按轮干活。一次前向最多 `chunk` 个未命中 token（启动参数），按 `schedule_policy` 挑请求装（短请求优先或先到先服务）；一轮的时长 = 这一轮的 token 数 ÷ `levels` 里对应「P 里面的请求数」的吞吐；表里有交接时间时，首 token 再加上它；同时最多跑 `max_running` 个请求（启动参数）。一个引擎只留最近 `state_slots // 2` 条流的检查点（容量从启动日志读），掉出去的流下一次整段重算。首 token 时间、请求速率、P 的负载在一次回放里一起出来。

```bash
# 校核：把请求集按单压自己的闭环喂给回放里的 P 引擎，各档延迟分布应和单压对得上
python3 code/pdsize/pcheck.py results/pdsize/ptable_pp4_psb.json results/pdsize/pset_pp4.json --max-running 32 --chunk 4096 --duration 60 --skip 15
```

## D 单压

量 TPOT 随每卡条数怎么变（摆齐的批次），以及各卡不齐时多出多少（不齐的批次）。

```bash
# 本机：上下文集合、每批的目标平均上下文、不齐的摆法
python3 code/pdsize/dset.py CONFIG results/pdsize/dset.json --levels 17,18 --uneven 6,15
```

上机（`code/stress/dstress_agx.py`、`dsa5_master.sh`、`dsm_run.sh`、上下文集合）：

```bash
./dsm_run.sh RUN "17 18" 目标平均上下文 "不齐摆法 ..."
```

每档每卡固定 b 条，上下文从集合里抽到平均值在目标 ±5 % 以内；只在全部请求都在解码的那一段计时。不齐的批次：总条数不变，把 x 条（1、2、4…）从 x 张卡挪到同一张卡上。

```bash
# 本机：曲线文件（摆齐的批次给曲线，不齐的批次给不齐系数）
python3 code/pdsize/dcurve.py OUT.json --name "..." --gpus 16 --pool 每卡KV容量 --reserve 16384 --cap 每卡最多几条 --acceptance 接受长度 --even LOG ... --uneven LOG ...
```

## 结果怎么读

`solve.json` 的 `simple.pick` 和 `complex.pick`，`at.json` 的 `points[i].simple / .complex`：

| 字段 | 含义 |
|---|---|
| `kp`、`kd`、`gpus` | P 引擎数、D 引擎数、总卡数 |
| `lanes` | 压测路数 |
| `ttft_p50`、`ttft_p90` | 预估首 token 时间（s）|
| `tpot_p50`、`tpot_p90` | 预估 TPOT（ms）；简单模式没有 p90 |
| `rate`、`out_tok_s`、`per_gpu` | 请求速率、输出 token/s、每 GPU 吞吐 |
| `p_util` | P 的负载率（要算的 token 速率 ÷ 饱和 token 速率）|
| `beyond_curve` / `beyond_curve_share` | 落在 D 曲线最后一档以外的标记 / 时间占比（那一段是外推的）|

每个结果文件带 `inputs`：配置、数据集和曲线的校验值、代码版本。

## 文件

| 文件 | 作用 |
|---|---|
| `replay_agentx.py` | 回放：AgentX 客户端规则 + 服务端模型（P 引擎按轮干活，分卡按在途最少，KV 和运行名额排队，TPOT = 曲线 + 不齐系数 × 最忙的卡多出的条数）|
| `sizing.py` | `stage1` / `solve` / `at` |
| `pset.py`、`ptable_psf.py` | P 单压的请求集、P 表（全栈）|
| `ptable_psb.py`、`pcheck.py` | 旧做法（单独引擎）的 P 表，以及回放里的 P 引擎对那次单压的校核 |
| `dset.py`、`dcurve.py` | D 单压的上下文集合和摆法、D 曲线 |
| `validate.py` | 两种模式对实测的差距表（实测取 `results/e2e/TAG.metrics.json` 或 `TAG.show`）|

## 已知限制

- 端到端的 TPOT 比复杂模式的预测高 3–5 %，原因未查清，没有加修正。
- P 的能力：端到端带负载时比全栈单压还低约 6 %，P 到头的点吞吐预测偏高（516 路 +11 %）。原因没找到；已排除「D 在忙」（psd1）。
- P 先到头的配置选点偏乐观：模型里 P 的能力比端到端高约 10–15 %，15 ms 档 2 个 PP4 选到 511 路，而实测 516 路没过。P 负载在 0.9 以上的选点不能当成已验证，见设计文档第 6 节。
- 首 token 时间：P 没到头的四个实测点上 p90 差 −28…+15 %，p50 低 12–52 %。
- 回放算的每请求未命中 token 比实测低 3–11 %（整段重算的请求仍偏少）。简单模式用的是不带丢检查点规则的值。
- 简单模式：P 的负载超过单压量到的范围时给不出数。
- 复杂模式只支持 1 个 D 引擎配整数个 P 引擎。
- 回放只实现了 AgentX 这一个客户端。

## 从零开始还需要什么

**数据集**（一次性）：官方数据集 `semianalysisai/cc-traces-weka-062126` 的 `traces.jsonl` 转成回放读的格式：

```bash
python3 code/dryrun/weka_chains2.py traces.jsonl code/dryrun/weka_chains.json            # 每条对话的请求链，带每个请求的已缓存长度
python3 code/dryrun/split_subagents.py code/dryrun/weka_chains.json code/dryrun/weka_chains_split.json
```

数据集文件 `weka_chains_split.json` 的校验值是 756536834b…，`sizing.py` 把它记进每个结果文件的 `inputs.dataset_md5`。

**提示词文件**（两个单压都读 `/work/prompts_266k.npy`，200 行 × 266,240 个 token）：

```bash
docker exec toklin-dep python3 /work/stress/build_prompts.py /root/models/GLM-5.3-Flash-NVFP4 /work/prompts_266k.npy --n 200 --input-len 266240
```

它一共 5,325 万 token，所以 D 单压的上下文集合最多放得下每卡 18 条 × 16 卡（288 条，5,100 万）；要压每卡 20 条得把 `--n` 加大。

**集群侧脚本**（都在 `code/stress/`，在跳板机 的 `/root/toklin-glm53/stress` 下运行；机器地址和目录写在脚本里，换集群要改）：

| 脚本 | 作用 |
|---|---|
| `pfboot_sa2.sh`（= `pfboot_sa.sh`）| 单独起一个 P 引擎。`XENV`、`HIC` 从环境传入 |
| `pstress.sh` | P 单压的唯一入口：`DATTACH=1`（默认）接一个 D，`DATTACH=0` 只压 P |
| `psf_go.sh`、`psf_levels.sh`、`pstress_pd.py`、`pfwd.awk`、`ppd_stats.py` | 接着 D 的 P 单压（两个 PP4 + DEP16，请求直接配对 P 和 D）。`psf_go.sh` 里写着这次的引擎参数；`pfwd.awk` 读 P 引擎日志；`ppd_stats.py` 按请求大小看首 token 时间 |
| `psfd_go.sh`、`psfd_levels.sh`、`pdload.py` | 一次性排查用：压 P 时在 D 上挂固定条数的长输出请求（psd1）。不属于方法 |
| `psb_levels.sh`、`psb_run.sh`、`pstress_set.py` | 不接 D 的 P 单压（单独一个引擎，`DATTACH=0` 走这条）|
| `agx_p2.sh`、`agx_d5.sh`、`node.sh` | 起 PD 模式的 P 引擎、D 引擎，停引擎 |
| `dsm_run.sh`、`dsa5_master.sh`（= `dsa4_master.sh`，上下文集合由 `SET` 指定）、`dstress_agx.py` | D 单压 |

这次用的引擎配置（要换引擎就改这些）：

- P（单压）：`XENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 HIC=150`，PP4，每引擎最多 32 个请求，`--chunked-prefill-size 4096`。`HIC=150`（主机缓存层 150 GB）时启动日志里的检查点容量是 1,683（130 GB 时是 1,458），填进配置的 `prefill.state_slots`。端到端的 P 引擎另有 `--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05`，单独起的引擎没有带这个参数。
- D：DEP16，`RING=1 GRP=1 FP8D=2`，每卡最多 20 条，接受长度固定 3.45，预留 16,384；新 kernel 用 `XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root"`，专家放置表 `--init-expert-location /work/placement/ep16_deepseek_agentx.pt`。D 单压里的 P 引擎不能带 kernel 的环境变量。
- 新 kernel 来自 `github.com/YijiaZhao/megamoe_basedondeepgemm`（d86d888），装在节点上；引擎补丁和安装脚本、专家放置表的生成脚本都不在这个仓库里。

**这次的命令记录**

```bash
python3 code/pdsize/pset.py configs/dep16_dgm_10ms.json results/pdsize/pset_pp4.json --prefix-budget 3145728      # 529 路，31 个请求；参数记在 pset_pp4.json.meta.json
python3 code/pdsize/dset.py configs/dep16_dgm_15ms.json results/pdsize/dset_dep16_288.json --levels 17,18 --uneven 6,15
# 079：env XENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 HIC=150 DUR=60 SKIP=15 TOL=0.05 ./psb_levels.sh psb1 86 pset_pp4.json "2 4 8 16 32"
# 079：./dsm_run.sh dsm16 "17 18" 171788 "$(cat dsm_uneven.txt)"
# 全栈 P 单压（2026-11-27 早上补的）：请求集在 1,164 路的回放上抽，363 个请求，前缀 4,271 万 token（每个引擎 2,140 万）
python3 code/pdsize/pset.py configs/dep16_dgm_15ms_fs340.json results/pdsize/pset_pp4_fs440.json --prefix-budget 44000000
# 079：env PXENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 PXARGS="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05" HICACHE=150 GRP=1 FP8D=2 DXENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root" XARGS="--init-expert-location /work/placement/ep16_deepseek_agentx.pt" DUR=60 SKIP=15 TOL=0.05 WARMC=2 ./psf_levels.sh psf1 16 "82 83" 86 /root/toklin-glm53/stress/pset_pp4_fs440.json "4 6 8 12 20 36"    （= site/scripts/psf_go.sh psf1 请求集 "4 6 8 12 20 36"）
# 本机：取回 079 的 runs/psf1/sweep.log 和 engine.log 到 results/psf1/，然后做表 + 重算五个实测路数和三个档的选点（一次只跑一个 sizing.py，4 个进程，约 7 分钟）
results/pdsize/run_fs.sh psf1 "PP4 in the full stack ..."        # 表 results/pdsize/ptable_pp4_fs.json，配置 configs/dep16_*_fs.json，结果 results/pdsize/dep16_*_fs/
python3 code/pdsize/ptable_psb.py results/psb1/sweep.log results/pdsize/ptable_pp4_psb.json --gpus 4 --tol 0.05 --name "..."          # 旧做法的表
python3 code/pdsize/dcurve.py results/step3/dcurve_dep16_dgm_v2.json --name "..." --gpus 16 --pool 6799616 --reserve 16384 --cap 20 --acceptance 3.45 --even results/dsk16/sweep.log results/dsm16/sweep.log --uneven results/dsm16/sweep.log
```

`--prefix-budget 44000000`（全栈）：提示词文件 5,325 万 token，留 1,050 万放新 token（五档共约 1,900 万，绕回去重复用，偏移不同），其余给前缀；每个引擎 2,140 万，是它显存缓存的 2.8 倍，接近端到端每个引擎手里的量（约 220–270 条对话 × 13 万）。

`--prefix-budget 3145728`（旧做法）：P 引擎的 GPU 池是 763 万 token（启动日志），一档 60 s 新算约 170 万，前缀总量取 314 万（和 11 月 24 日那次单压相同），整个请求集留在 GPU 池里，不落到主机内存。
