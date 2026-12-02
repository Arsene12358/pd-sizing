# 12-01 早上：KV 事件 / 未命中日志的开销单压，和 kvcache 的驱逐续接探针（还没跑）

总控 11-30 21:0x 排在 fx2 之后，kvcache 定的参数。给下一轮“5 PP4 + 缓存感知路由”用，不影响 fx2。

- 脚本：`kvoh.sh`（079 `/root/toklin-glm53/tmp_pd-sizing/`，md5 7120b9d0b95d），路由器 `kvoh_router.sh`（= A2 的 `a2_router.sh` 加日志名 LOGN）。探针是 kvcache 的 `evict_probe.py`（89e58e94）和 `a2_client.py`（afc78a81）。
- 机器：085（两个 PP4，树 `sglang-pr-kdafi`）、082（单机 DEP8，照 #1 的 pfab-d，自然接受长度）、086（路由器和客户端容器 `toklin-cli`）。
- 开始：fx2 写出 `P16 fx2 done`、p16.sh 已不在跑，并且 fx2 的 aiperf 汇总（`runs/fx2*/client/agentx/fx2*/profile_export_aiperf.json`）已在或已过 04:00；或者 `stress/kvoh.go`。然后 082 / 085 卡空。截止：开始后 160 分钟。停止文件 `stress/stop.kvoh`。

## 一、开销（tck 的做法，在途 "20 20"，DUR 120，TOL=-1）

| 臂 | 和 off 的差别 |
|---|---|
| off | 基础环境和 #1 的 off 一样 |
| miss | `SGLANG_X_KVC_MISS_LOG=1` |
| ev | `kvev.on`（P 带 `--kv-events-config`），086 上 cache_aware 路由器订阅两台 P，不转发；记路由器 `sgl_router_kv_events_total`、`sgl_router_kv_event_batches_lost_total` |
| off2 | 第二次起机，和 off 的差 = 同一设置两次起机之差 |

线：每引擎每秒现算（引擎日志），同一引擎跨臂比，开和关相差 ≤ 1 %。

## 二、驱逐续接探针（kvcache 判读）

085 上起 Mooncake（`mc_up.sh start "85" 64gb kvev 4e11`），P 重起：`L3=mc`、查找阈值 8,192、显存池 MTT 1,000,000、主机层 `--hicache-size 6`（起不来改 10）、延迟写 100,000、未命中日志开、`kvev.on`。路由器 cache_aware 真转发。探针 `--fill-tokens 100000 --fill-parallel 4 --fill-total max(8M, 2 ×（显存池 + 主机层 + 1M）)`，30 分钟上限。

交给 kvcache 的文件都在 079 `/root/toklin-glm53/tmp_pd-sizing/kvoh/`：evict.txt / evict.jsonl、探针前后的路由器和 P 计数、两台 P 日志里 `HiCache prefetch`、`KVC miss`、`delayed state writes` 的行、存储的 metrics、路由器日志。

## 结果

（跑完填）
