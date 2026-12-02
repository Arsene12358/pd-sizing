# A2：缓存感知路由的实机单压（脚本草稿，没跑过，起机前要核对下面几项）

方案见上一层 `../README.md` 第 3 行。A1（回放）已过：`../../20261130-p15d1-review/cache_aware.md`。

| 文件 | 在哪跑 | 做什么 |
|---|---|---|
| `a2_router.sh` | 086（toklin-cli） | 路由器：去掉 `--no-tokenizer`；`session_aware` 或 `cache_aware --cache-affinity-min-matched-tokens 8192`（参数照 kvcache README 8.7） |
| kvcache 的 `a2_client.py`、`a2_judge.py`（`kvcache/results/20261130-precheck/a2/`） | 086（toklin-cli，只用标准库） | 40 棵树，每棵 5 个请求（主对话 3 轮 → 分叉 → 第 4 轮），两组逐字相同；judge 打印对比和通过 / 不通过。我原来写的 `a2_send.py` 不用了（改名 `.unused`） |
| `a2_chain.sh` | 079（脱离运行） | 起 P（085，两个 PP4，不带存储）→ session_aware 一组 → 重启 P → cache_aware 一组 → kvcmiss 关 / 开两遍 P 单压 |

## 起机前要核对的（不占 GPU）

1. **P 的 KV 事件端口**（kvcache 11-30 更正）：开关是 P 节点上的文件 `/root/glm53-wideep/stress/kvev.on`，不是环境变量；有它时 pnode2.sh 按引擎端口自己定（30000 → 5557 / 5558，30300 → 5567 / 5568）。`a2_chain.sh` 第 2 组前 touch、其余之前删、结束删，并记进 series.log。前提：079 的 stress/pnode2.sh 先换成 e2e 的 `e2e/pnode2.kvev.sh`。原来这一条写的是：本地这份 `pfboot2.sh` / `pnode2.sh` 里没有 KVEV，e2e 说 079 上的 `pnode2.sh` 加了。一个节点上两台 P 要用不同端口（这里写的是 5557 和 5567），`agx_p3.sh` 是一次起两台的，要确认它能分别传；不能就改成直接调 `pfboot2.sh` 起两次。起来后看 `logs/<TAG>.node0.args` 里两台的 `--kv-events-config`，用 `ss -ltn` 看端口有没有被占。
2. **D**：079 的单机 DEP8 由 decode 搭，要它的启动行和端口（这里假设 10.33.1.79:30000），接受长度固定 4.20、block 6。
3. **请求集**：kvcache 的 `a2_client.py` 按种子生成（第 1 轮在 3 / 6 / 9 / 12 万 token 里轮流取；最后 4 棵树和最前面 4 棵内容相同、标记不同，模拟同一条 trace 的另一路；judge 多一行“第 1 轮命中 > 0 的树”，应为 0）。用 kvcache 11-30 更新后的版本重新拷。拷到 086 的 `/work/tmp_pd-sizing/`；每组先用 `--trees 2 --salt trial-…` 试发，确认 prompt 在 5–8 万、cached 有值。第 1 组 P 不带 KV 事件，第 2 组带（照 kvcache 的 README）。
4. **路由器分词器**：`a2_router.sh` 已照 e2e 的 agx_r2.sh 补上 `--tokenizer-path /work/tok/glm53/tokenizer.json`（要给文件，不能给目录）。**路由器二进制**：起机前 `sgl-router --help` 里要能查到 `cache-affinity-min-matched-tokens`（kvcache 8.7 的检查项）。
5. **kvcmiss 那一段**：`a2_chain.sh` 末尾只起了 P，`plevels.sh` 的参数照 11-29 tck 那次（请求集 `pset_pp4_fs440.json`，在途 4 / 12 / 20，DUR 60，SKIP 15），D 换成 079 的 DEP8。补丁 `kvcache/patches/n2_kvcmiss.py` 要先打到 085 的树上，md5 记进结果。
6. 085 和 079 在 `control/RESOURCES.md` 登记以后才能起。

## 读数和判据（kvcache 判读）

- 每组 `a2.<策略>.jsonl`：分叉第一个请求 cached_tokens ÷ shared，cache_aware 组 ≥ 60 %（kvcache 预期 ≥ 90 %），session_aware 组约 1/2；接续请求的 cached_tokens 不变差。
- `a2.metrics.<策略>.{before,after}.txt`：`sgl_router_kv_events_total`、`sgl_router_kv_event_batches_lost_total`、`sgl_router_kv_block_size`、`sgl_router_cache_aware_decisions_total`。
- 两台 P 每秒现算的最大 ÷ 平均 ≤ 1.10（引擎负载采样）。
- kvcmiss：在途 20 下关 / 开差 ≤ 1 %（单压重复误差：同一次起机两台引擎在途 20 时差 0.03 %，在途 12 时差 1.3 %）。

预计时长约 2 h（起机 15 min，两组各约 30 min，kvcmiss 两遍各约 20 min）。

## 第 2 组（cache_aware）路由器日志里要看的行（e2e 11-30 读路由器二进制里的字符串，没跑过）

- **订阅怎么建**：路由器从引擎 `/server_info` 的 kv_events 段读 `endpoint_host` / `endpoint_port_base`，再用 worker URL 里的主机名去连（`src/state/kv_events/discovery.rs`）。所以 P 的 endpoint 写 `tcp://*:5557` 应该可以。
- **可能出现、不算失败的行**：
  - `kv-events: unrecognized EAGLE-like speculative_algorithm; treating as non…`：P 是 DFLASH，可能会打。字面上是告警，不是拒绝订阅。
- **出现就算失败的行**：
  - `cache-aware routing requires every worker to publish at the same block size`：两个 P 的页大小不一样时才会报；
  - `/server_info has no kv_events block; worker is not publishing`：链里数的就是这一行。D 有这一行正常。
- **指标**：`sgl_router_kv_events_total` 在涨，说明事件进来了；`sgl_router_kv_event_replays_total` 是序号断了以后补发的次数。两组前后的 /metrics 都存在 079 的 `tmp_pd-sizing/a2.metrics.<组>.{before,after}.txt`。
- **路由器日志**：086 的 `/work/logs/a2.router.<组>.log`，跑完再按上面几行 grep。
