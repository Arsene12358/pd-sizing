# pd-sizing：P/D 分离部署的配比工具链

给一个数据集、P（prefill）和 D（decode）两个引擎、一组 SLA，算出五样结果：**P:D 配比、压测路数、首 token 时间、TPOT、每 GPU 吞吐**。

做法是三步测量加一步计算：

```
数据集 + 客户端规则 ──► 1 回放（不用 GPU）──► 每档的路数、输出长度、每请求新 token、解码中的平均上下文
                                  │
                ┌─────────────────┴─────────────────┐
                ▼                                   ▼
        2 P 单压：压到 token 吞吐不涨        3 D 单压：每卡固定 b 条 + 不齐的批次
                └─────────────────┬─────────────────┘
                                  ▼
                4 配比：简单模式（公式）/ 复杂模式（按路数回放）
                                  ▼
                5 给定配置的预测 ──► 6 对端到端实测
```

- 方法和每个数的来源：[docs/design.md](docs/design.md)
- 每条命令的细节和文件格式：[pdsize/README.md](pdsize/README.md)

## 目录

| 目录 | 内容 | 和集群有关吗 |
|---|---|---|
| `pdsize/` | 回放、配比、做表、做曲线、对实测；`configs/` 是配置 | 无关 |
| `stress/` | 压测客户端（Python）和档位脚本 `plevels.sh`、`dlevels.sh`：只需要引擎的地址 | 无关 |
| `dryrun/` | AgentX 数据集的转换脚本（转换结果不在仓库里，见下）| 无关 |
| `sites/6000d-glm53/` | 一个站点的例子：怎么在那个集群上起停引擎、当时实际跑的脚本 | **有关，换集群要重写** |
| `results/` | 上面那个站点（RTX 6000D + GLM-5.3-Flash）的全部测量和计算结果，作为算例 | 算例 |
| `docs/` | 方法说明 | 无关 |

## 怎么跑

本机命令都在仓库根目录下跑。同一时刻只跑一份 `sizing.py`（有锁），每份最多 4 个进程。

**数据集**：回放读 `dryrun/weka_chains_split.json`，仓库里不带。它由公开数据集 `semianalysisai/cc-traces-weka-062126` 的 `traces.jsonl` 转出来（只留长度和时间）：

```bash
python3 dryrun/weka_chains2.py traces.jsonl dryrun/weka_chains.json
python3 dryrun/split_subagents.py dryrun/weka_chains.json dryrun/weka_chains_split.json      # md5 756536834ba595e64e264019de8eb3c0
```

**0 写配置**：拷一份 `pdsize/configs/dep16_dgm_10ms_fs.json`，改成你的引擎和 SLA。没有默认值，缺键或多键都会报错。简单模式要一个缓存命中率（`prefill.cache_hit_rate`，按 token 算），取同一数据集、引擎、缓存配置下一次真实运行里客户端报告的缓存读取比例；没有就填 `null`。引擎那几项（调度策略、同时最多跑几个请求、一次前向多少 token、流水线级数、KV 容量、预留）在引擎启动日志的 `server_args={...}` 一行里都有。

**1 回放**（约 2 分钟）

```bash
python3 pdsize/sizing.py CONFIG stage1
```

**2 P 单压**

```bash
python3 pdsize/pset.py CONFIG pset.json --prefix-budget 前缀总量上限        # 抽请求集；前缀总量要超过 P 的显存缓存
# 在能访问引擎的机器上（引擎先自己起好）：
KEY=引擎的key DUR=60 SKIP=15 TOL=0.05 WARMC=2 PLOGS="P引擎日志A P引擎日志B" PLOG_TZ=UTC \
  stress/plevels.sh 输出目录 pset.json 提示词文件.npy "4 6 8 12 20 36" P的URL,P的URL bootstrap主机 端口,端口 D的URL D的rank数
python3 pdsize/ptable_psf.py 输出目录/sweep.log 输出目录/engine.log ptable.json --gpus 每个P引擎的卡数 --tol 0.05 --name "说明"
```

默认 P 后面接一个空闲的 D（`DATTACH=1`）。只压一个 P 引擎用 `DATTACH=0`，做表换成 `ptable_psb.py`；它量不到 KV 交接，在算例里高估 7 %。

**3 D 单压**

```bash
python3 pdsize/dset.py CONFIG dset.json --levels 档位 --uneven 不齐批次的档位       # 上下文集合和不齐的摆法
KEY=引擎的key WAVES=2 TARGET=解码中的平均上下文 CTXTOL=0.05 OUTLEN=每请求输出长度 STOP_MS=比最大TPOT目标略高 PFCONC=3 WARMC=2 UNEVEN="不齐摆法" \
  stress/dlevels.sh 输出目录 dset.json 提示词文件.npy "1 2 3 4 6 8 ..." P的URL,P的URL bootstrap主机 端口,端口 D的URL D的rank数 每卡KV容量 预留
python3 pdsize/dcurve.py dcurve.json --name "说明" --gpus D的卡数 --pool 每卡KV容量 --reserve 预留 --cap 每卡最多几条 --acceptance 接受长度 --even 输出目录/sweep.log --uneven 输出目录/sweep.log
```

**4 配比、5 给定配置的预测、6 对实测**

```bash
python3 pdsize/sizing.py CONFIG solve
python3 pdsize/sizing.py CONFIG at 1,2,384            # D引擎数,P引擎数,路数
python3 pdsize/validate.py 输出.md CONFIG=标签:1:2:384    # 实测取 results/e2e/标签.metrics.json
```

每个结果先打印复杂模式用的八条调度规则（P 怎么排队、D 怎么分卡等），再给简单和复杂两行。

提示词文件用 `stress/build_prompts.py` 按模型的 tokenizer 生成。

## 换 SLA、换模型、换集群，各要重做什么

| 换什么 | 要重做 | 不用重做 |
|---|---|---|
| SLA | 改配置的 `sla`，重跑第 1 步（TPOT 目标变了的话）和第 4 步 | 两个单压，只要 D 曲线压到了新目标以上 |
| 数据集或客户端 | 数据集转换，第 1–4 步 | — |
| 模型或引擎参数 | 提示词文件，第 2、3 步，配置里的引擎参数，第 4 步 | 回放和配比代码 |
| 集群或硬件 | 第 2、3 步在新集群上压；自己起停引擎 | `pdsize/` 和 `stress/` 的代码 |

新站点要自己准备的只有这些：起好的引擎的地址、P 引擎的日志路径、引擎的 key、提示词文件。`sites/6000d-glm53/` 是一个站点怎么做的例子。

## 现在验证到哪一步

| 部分 | 状态 |
|---|---|
| `pdsize/`（回放、配比、做表）| 在仓库里重跑能复现算例（384 路：每 GPU 274.9，TPOT 9.88 ms）|
| `stress/*.py` 压测客户端 | 2026-11-27 在 6000D 集群上跑过；去掉站点默认值（key、路径等改成必填）之后，`pstress_pd.py` 重跑过，其余没重跑 |
| `stress/plevels.sh` 通用 P 档位脚本 | 2026-11-27 在 6000D 集群上跑通（`sites/6000d-glm53/scripts/gval.sh` 起引擎后在容器里跑）：在途 12 / 20 两档 25,869 / 25,544 token/s，和站点脚本量的 25,656 / 25,354 差 1 % 以内 |
| `stress/dlevels.sh` 通用 D 档位脚本 | 循环逻辑取自跑通的站点脚本；**还没在真实集群上跑过** |
| `sites/6000d-glm53/scripts/` | 2026-11-27 实际跑过的脚本；入库时把地址、key 挪进了 `site.env`，并为配合通用客户端加了 `--key` 等参数，改后只有 `gval.sh` 跑过 |
| 另一个集群、另一个模型 | **没有试过** |

## 适用范围和已知限制

- 压测客户端按 SGLang 的 P/D 分离接口写：请求同时发给 P 和 D（`bootstrap_host` / `bootstrap_port` / `bootstrap_room`），D 用 `routed_dp_rank` 指定卡，负载读 `/v1/loads`，P 的前向读日志里的 "Prefill batch" 行。换别的引擎要改客户端这几处。
- 回放只实现了 AgentX 这一个客户端；复杂模式只支持 1 个 D 引擎配整数个 P 引擎。
- 准确度（算例上，六个实测点）。**复杂模式**：P 没到头的四个点吞吐差 −1…+4 %，TPOT 低 4–6 %；但 P 先到头的配置选点偏乐观，15 ms 档它选的 1,092 路（4 个 PP4 + DEP16）预测每 GPU 495.5、首 token p90 9.9 s，实测 440.3、23.7 s，没过。主因是回放少算了丢缓存后整段重算的 token（每请求未命中 token 低 11 %），这条还没改好。**简单模式**（缓存命中率取 94.5 %）：15 ms 档选 906 路，落在实测「920 路过、1,092 路不过」的边界上，吞吐高 3–7 %；10 ms 档它把 TPOT 算低 9 %，选点偏高约 13 %（选 3:1、502 路，实测 2:1、384 路已到 10.34 ms）。详见 [docs/design.md](docs/design.md) 第 6、7 节。
- 推测解码的接受长度是约定值（算例里固定 3.45），不是量出来的。
