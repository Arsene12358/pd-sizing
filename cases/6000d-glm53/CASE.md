# 例子：RTX 6000D + GLM-5.3-Flash（2026-11）

这是一个做完的例子：在一套具体环境里，从数据集和 SLA 做到 P:D 配比，并和端到端实测对过。

> 这里的脚本是我们在这一套环境里用过的例子，不是通用工具，不保证能在你的环境里直接运行。
> 先读懂每个脚本在做什么、为什么这么做，再按你的数据集、模型、engine 和压测客户端，换成你自己的实现。只有和你的环境恰好相同的部分才可以照搬。每个脚本假设了什么，见 [code/README.md](code/README.md)。

## 环境

| 项 | 这个例子里是什么 |
|---|---|
| 硬件 | RTX 6000D，每台 8 张卡 |
| 模型 | GLM-5.3-Flash（NVFP4） |
| engine | SGLang，P/D 分离：P 是 PP4（一个引擎 4 张卡），D 是 DEP16（一个引擎 16 张卡），推测解码的接受长度固定 3.45 |
| 压测客户端 | aiperf 0.13.0 |
| 数据集 | AgentX（公开数据集 `semianalysisai/cc-traces-weka-062126`） |
| SLA | TPOT 中位数 ≤ 10 ms 或 15 ms（高出 5 % 以内算达标），首 token p90 ≤ 20 秒 |

## 结果

| 档 | 实测最好的点 | 按路回放选的 | 公式选的 |
|---|---|---|---|
| 10 ms | 2 个 PP4 + DEP16，384 路，每 GPU 276.3 | 2:1，408 路，287.7（配比对） | 3:1，502 路，317.8（配比错） |
| 12 ms | 3 个 PP4 + DEP16，736 路，每 GPU 403.5（测试 agent 选的点） | 3:1，736 路，413.1（配比对） | 4:1，854 路，435.6（没跑；公式认为 3 台 P 带不动 736 路，实测带得动） |
| 15 ms | 4 个 PP4 + DEP16，960 路，每 GPU 443.7（D 用另一种内核时是 920 路，426.3） | 4:1，1,092 路，495.5（配比对；实测这个路数首 token 超时） | 4:1，906 路，451.7（配比对） |

方法、每个数的来源、六个实测点的逐点对比：[docs/design.md](docs/design.md)。

## 目录

| 目录 | 内容 |
|---|---|
| `code/dryrun/` | 把数据集转成回放用的格式。转换结果不在仓库里，见下 |
| `code/pdsize/` | 回放、算配比、把单压日志做成表和曲线、和实测对比 |
| `code/stress/` | 压测客户端和档位脚本 |
| `configs/` | 配置。每份是一种 D engine 加一个 TPOT 目标 |
| `site/` | 在这个集群上怎么起停 engine，以及当时实际跑的脚本 |
| `results/` | 全部测量和计算结果 |
| `docs/` | 方法说明 |

## 当时的做法

```
数据集 + 客户端规则 ──► 1 回放（不用 GPU）──► 每档的路数、输出长度、每请求新 token、解码中的平均上下文
                                  │
                ┌─────────────────┴─────────────────┐
                ▼                                   ▼
        2 P 单压：压到 token 吞吐不涨        3 D 单压：每卡固定 b 条 + 不齐的批次
                └─────────────────┬─────────────────┘
                                  ▼
                4 配比：公式 / 按路数回放
                                  ▼
                5 给定配置的预测 ──► 6 对端到端实测
```

下面的命令都在本目录（`cases/6000d-glm53/`）下跑。同一时刻只跑一份 `sizing.py`（有锁），每份最多 4 个进程。每条命令的细节和文件格式见 [code/pdsize/README.md](code/pdsize/README.md)。

**数据集**：回放读 `code/dryrun/weka_chains_split.json`，仓库里不带。它由公开数据集的 `traces.jsonl` 转出来（只留长度和时间）：

```bash
python3 code/dryrun/weka_chains2.py traces.jsonl code/dryrun/weka_chains.json
python3 code/dryrun/split_subagents.py code/dryrun/weka_chains.json code/dryrun/weka_chains_split.json      # md5 756536834ba595e64e264019de8eb3c0
```

**0 写配置**：`configs/dep16_dgm_10ms_fs.json` 是一份完整的例子。没有默认值，缺键或多键都会报错。公式要一个缓存命中率（`prefill.cache_hit_rate`，按 token 算），这里取 94.5 %。引擎那几项（调度策略、同时最多跑几个请求、一次前向多少 token、KV 容量、预留）在引擎启动日志的 `server_args={...}` 一行里都有。

**1 回放**（约 2 分钟）

```bash
python3 code/pdsize/sizing.py CONFIG stage1
```

**2 P 单压**

```bash
python3 code/pdsize/pset.py CONFIG pset.json --prefix-budget 前缀总量上限        # 抽请求集；前缀总量要超过 P 的显存缓存
# 在能访问引擎的机器上（引擎先自己起好）：
KEY=引擎的key DUR=60 SKIP=15 TOL=0.05 WARMC=2 PLOGS="P引擎日志A P引擎日志B" PLOG_TZ=UTC \
  code/stress/plevels.sh 输出目录 pset.json 提示词文件.npy "4 6 8 12 20 36" P的URL,P的URL bootstrap主机 端口,端口 D的URL D的rank数
python3 code/pdsize/ptable_psf.py 输出目录/sweep.log 输出目录/engine.log ptable.json --gpus 每个P引擎的卡数 --tol 0.05 --name "说明"
```

默认 P 后面接一个空闲的 D（`DATTACH=1`）。只压一个 P 引擎用 `DATTACH=0`，做表换成 `ptable_psb.py`；它量不到 KV 交接，在这个例子里高估 7 %。

**3 D 单压**

```bash
python3 code/pdsize/dset.py CONFIG dset.json --levels 档位 --uneven 不齐批次的档位       # 上下文集合和不齐的摆法
KEY=引擎的key WAVES=2 TARGET=解码中的平均上下文 CTXTOL=0.05 OUTLEN=每请求输出长度 STOP_MS=比最大TPOT目标略高 PFCONC=3 WARMC=2 UNEVEN="不齐摆法" \
  code/stress/dlevels.sh 输出目录 dset.json 提示词文件.npy "1 2 3 4 6 8 ..." P的URL,P的URL bootstrap主机 端口,端口 D的URL D的rank数 每卡KV容量 预留
python3 code/pdsize/dcurve.py dcurve.json --name "说明" --gpus D的卡数 --pool 每卡KV容量 --reserve 预留 --cap 每卡最多几条 --acceptance 接受长度 --even 输出目录/sweep.log --uneven 输出目录/sweep.log
```

**4 配比、5 给定配置的预测、6 对实测**

```bash
python3 code/pdsize/sizing.py CONFIG solve
python3 code/pdsize/sizing.py CONFIG at 1,2,384            # D引擎数,P引擎数,路数
python3 code/pdsize/validate.py 输出.md CONFIG=标签:1:2:384    # 实测取 results/e2e/标签.metrics.json
```

每个结果先打印按路回放用的八条调度规则（P 怎么排队、D 怎么分卡等），再给公式和回放两行。

**一键重算**（约 8 分钟）：从 P 单压的日志重做吞吐表，再重算六个实测点和三档选点。

```bash
bash results/pdsize/run_fs.sh psf1 "表的说明"
```

提示词文件用 `code/stress/build_prompts.py` 按模型的 tokenizer 生成。

## 换条件时要重做什么

只有 SLA 变、其余都不变时，改配置的 `sla`，重跑第 1 步和第 4 步就行，前提是 D 的曲线压到了新目标以上。

数据集、压测客户端、模型、engine、集群，换了其中任何一样，都要预期这些脚本得改或者重写，不要假设能直接用。

## 在这个环境里验证到哪一步

| 部分 | 状态 |
|---|---|
| `code/pdsize/`（回放、配比、做表）| 在仓库里重跑能复现结果（384 路：每 GPU 274.9，TPOT 9.88 ms）|
| `code/stress/*.py` 压测客户端 | 2026-11-27 在这个集群上跑过；去掉站点默认值（key、路径等改成必填）之后，`pstress_pd.py` 重跑过，其余没重跑 |
| `code/stress/plevels.sh` P 档位脚本 | 2026-11-27 在这个集群上跑通（`site/scripts/gval.sh` 起引擎后在容器里跑）：在途 12 / 20 两档 25,869 / 25,544 token/s，和站点脚本量的 25,656 / 25,354 差 1 % 以内 |
| `code/stress/dlevels.sh` D 档位脚本 | 循环逻辑取自跑通的站点脚本；**还没在真实集群上跑过** |
| `site/scripts/` | 2026-11-27 实际跑过的脚本；入库时把地址、key 挪进了 `site.env`，并为配合客户端加了 `--key` 等参数，改后只有 `gval.sh` 跑过 |
| 另一个集群、另一个模型 | **没有试过** |

## 已知限制

- 压测客户端按 SGLang 的 P/D 分离接口写：请求同时发给 P 和 D（`bootstrap_host` / `bootstrap_port` / `bootstrap_room`），D 用 `routed_dp_rank` 指定卡，负载读 `/v1/loads`，P 的前向读日志里的 "Prefill batch" 行。换别的引擎要改客户端这几处。
- 回放只实现了 AgentX 这一个客户端，只支持 1 个 D 引擎配整数个 P 引擎。
- 准确度（六个实测点）。**按路回放**：P 没到头的四个点吞吐差 −1…+4 %，TPOT 低 4–6 %；但 P 先到头的配置选点偏乐观，15 ms 档它选的 1,092 路（4 个 PP4 + DEP16）预测每 GPU 495.5、首 token p90 9.9 s，实测 440.3、23.7 s，没过。主因是回放少算了丢缓存后整段重算的 token（每请求未命中 token 低 11 %），这条还没改好。**公式**（缓存命中率取 94.5 %）：15 ms 档选 906 路，落在实测“920 路过、1,092 路不过”的边界上，吞吐高 3–7 %；10 ms 档它把 TPOT 算低 9 %，选成 3:1、502 路，而实测 2:1、384 路已到 10.34 ms。详见 [docs/design.md](docs/design.md) 第 6、7 节。
- 推测解码的接受长度是约定值（固定 3.45），不是量出来的。
