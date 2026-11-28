# 站点：RTX 6000D 集群 + GLM-5.3-Flash（2026-11）

这里是在这个集群上起停引擎和实际跑过的脚本，换集群不能直接用：脚本里写着这个集群的机器编号、目录和容器名。压测客户端和计算脚本在 `code/`，它们同样只是这个例子的做法。下面的路径都相对于这个例子的目录（`cases/6000d-glm53/`）。

## 环境

- 一台跳板机，工作目录 `/root/toklin-glm53/{stress,logs,runs}`；节点按编号寻址（`$NET.<编号>`），脚本用 ssh 上节点。地址前缀、引擎的 key、允许并存的别人的容器名放在 `scripts/site.env`，仓库里是占位值。
- 每台 8 张 RTX 6000D。引擎跑在容器 `toklin-dep` 里，节点的 `/root/glm53-wideep` 挂成容器里的 `/work`。
- 提示词文件 `/work/prompts_266k.npy`（`code/stress/build_prompts.py` 生成，200 行 × 266,240 token）。

## 部署

把 `code/stress/*` 和本目录的 `scripts/*` 拷到跳板机的同一个目录（`/root/toklin-glm53/stress/`），填好 `site.env`。脚本会把客户端再拷到 P 节点。`gval.sh` 从该目录下的 `gen/` 子目录取不带集群细节的那几个脚本。

## 脚本

| 脚本 | 作用 |
|---|---|
| `pstress.sh` | P 单压入口：`DATTACH=1`（默认）接一个 D，走 `psf_levels.sh`；`DATTACH=0` 只压 P，走 `psb_levels.sh` |
| `psf_go.sh`、`psf_levels.sh` | 接 D 的 P 单压：起两个 PP4 + 一个 DEP16，预热，逐档压，取日志，停机 |
| `psb_levels.sh`、`psb_run.sh`、`pfboot_sa2.sh` | 只压一个 P 引擎（非 PD 模式）|
| `dsm_run.sh`、`dsa5_master.sh`、`dsm_uneven.txt` | D 单压：起 P 和 D，预热，逐档压，再压不齐的批次 |
| `agx_p2.sh`、`pfboot.sh`、`pnode.sh` | 起 PD 模式的 P 引擎（一台机器两个 PP4）|
| `agx_d5.sh`、`node.sh` | 起 D 引擎（DEP16，跨两台机器）、停引擎 |
| `gval.sh` | 起这套引擎，然后在 P 节点的容器里跑不带集群细节的档位脚本 `code/stress/plevels.sh`、`code/stress/dlevels.sh`（`PARTS="p d"`）|
| `psfd_go.sh`、`psfd_levels.sh` | 一次性排查用：压 P 时在 D 上挂固定条数的请求（结论：D 忙不影响 P）。不属于方法 |
| `e2m_go.sh`、`agx_master10.sh`、`agx_chain5.sh` | 端到端压测的启动链，供对照引擎参数 |
| `agx_r2.sh`、`agx_c.sh` | 起路由、起压测客户端（aiperf）。`agx_r2.sh` 里节点的地址前缀是占位值。每台 P 机器默认起两个 P 引擎；只要其中几个时，只把要用的那几个的地址交给路由 |

## 这个集群上踩过的坑

下面这些只和这个集群有关，换集群用不上，列在这里是为了复现时少走弯路。通用的问题在 `wiki/` 里，机器的检查在 `stages/0_environment.md`。

- **只能通过一个带审计的终端上机器。** 它 10 分钟没操作就断，开满 2.5 到 4 小时也断，断了要人重新点开。任务都要脱离终端跑；本地每 4 分钟发一条短命令保活；一条命令不要占住终端超过一两分钟。
- **通道很慢。** 下行约 50 KB 每秒，上行只有约 2 KB 每秒。脚本尽量在跳板机上用已有的脚本改出来，不要上传；结果先压成小文件再取（一个点的逐请求记录约 1 MB，取一次约 20 秒）。
- **终端里每条命令的输出是经过一条管道压缩后传回来的。** 后台任务只要还有一个进程连着这条管道，这条命令就不算结束，终端一直显示在忙。遇到过一次（见 `wiki/dry-run-new-scripts.md`），用中断键放开终端，任务因为在自己的会话里没有受影响。
- **队列的等待条件认出了自己。** 我们写过“等日志里出现某一行再继续”，而队列在执行前先把这条命令的原文记进了同一个日志，条件立刻成立。后来改成查进程。
- **排进队列的那一条改不了。** 队列读出下一条命令以后才开始等前一个任务结束，这一条就定了，只能改它后面的。
- **启动脚本第一步会停掉相关机器上的引擎。** `agx_master10.sh` 和 `dsm_run.sh` 都是这样，所以两个任务不能前后脚启动。
- **GPU 频率。** 有一次别人跑完任务，四台机器的频率停在 2,092 MHz，另外两台是 2,430 MHz。开跑前用 `nvidia-smi` 查每张卡的当前频率和最高频率。
- **有一台机器过热。** 到 83 至 86 °C 就降频，整台不用。测量全程每 5 秒采一次温度和频率。
- **显存为 0 而利用率显示 100 %。** 引擎停了以后有几张卡会这样显示，没有进程在用，是读数的问题。判断机器空不空，看显存和进程，不看利用率。
- **没有共享存储，节点连不上外面的代码仓库。** 新加一台机器要从别的节点拷镜像和代码；拷代码时别漏了补丁的标记文件。
- **每台机器默认起两个 P 引擎。** 只要其中几个时，只把要用的那几个的地址交给路由，多起的那个空着。

## 这次的引擎参数

- P：PP4，每引擎最多 32 个请求，`--chunked-prefill-size 4096`，`--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05`，主机缓存层 150 GB，环境变量 `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`。
- D：DEP16，每卡最多 20 条，预留 16,384，接受长度固定 3.45；新 kernel 版加 `SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable` 和放置表 `--init-expert-location`。
- 具体命令行见 `psf_go.sh`、`agx_p2.sh`、`agx_d5.sh`。引擎源码是打过补丁的 SGLang 分支，kernel 来自 `megamoe_basedondeepgemm`，都不在这个仓库里。

## 当时的运行

| 运行 | 内容 | 结果在 |
|---|---|---|
| psf1 | 接 D 的 P 单压（现在用的 P 表）| `results/psf1/`、`results/pdsize/ptable_pp4_fs.json` |
| psb1 | 只压 P 的单压（高 7 %）| `results/psb1/`、`results/pdsize/ptable_pp4_psb.json` |
| psd1 | 压 P 时 D 每卡挂 6 条和 17 条 | `results/psd1/` |
| dsk16、dsm16 | D 单压：1–16 档，17–18 档和不齐的批次 | `results/dsk16/`、`results/dsm16/`、`results/step3/` |
| gv1 | 用不带集群细节的 `plevels.sh` 重压 P 的 12、20 两档（验证脚本）| `results/gv1/` |
| f384k、m440k、m516k、h840、h920 | 端到端实测（aiperf）| `results/e2e/*.metrics.json` |
