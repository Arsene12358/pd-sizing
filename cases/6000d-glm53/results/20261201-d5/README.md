# D5：D 每步，基线 对 K + 四个小开关（12-01 晚，16:1x 挂上，还没跑）

总控 16:0x 排在 kvoh3 之后，约 19:15–21:35。

- 脚本：`d5_ab.sh`（079 `tmp_pd-sizing/`，md5 dd3eeeda17ca），16:1x 挂上，pid 1532915。
- 树：decode 建的副本 `/work/n2/sglang-pr-dsm`，从 `sglang-pr-agx` 拷出，只多打 `n2_dsmall.py`（第 2 版，md5 5a40e88ce35b）。
- 起机前核对（decode 给的）：
  - `n2_dsmall.py --check` 退出码 0，且 7 个文件都是 patched；
  - `n2_kdaprep.py --check` 是 patched；
  - 不对就每分钟再查，最多 30 分钟。
- 开关：A 臂把 K 和四项显式设 0，B 臂设 1。另 4 个 DFLASH 开关是 agx_d6.sh 默认带的。每臂 D 起好后读进程的 /proc environ，记下 15 个变量。
- 第一次 B 臂预热后抓 30 步 GPU trace（decode 要看采样那项生效没有），拷回 079 `runs/d5-2-B/trace/`。
- 做法照 #4（`../20261130-stress-plan/p4/d4_ab.sh`）：
  - 082 单机 DEP8，P 用 080；nsd_run.sh，BMAX 28，固定接受长度 4.2，dset_dep16_288；
  - 每卡 20 / 22 / 24，上下文 174,000；
  - 臂序 A B B A，每臂一次起机，约 35 分钟。
- 臂：
  - A = fx2d 的 D：`SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1`，加 MegaMoE 两个变量；
  - B = A + K（`SGLANG_X_KDA_VERIFY_PREP=1`）+ `n2_dsmall.py` 的四个开关（`SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT`、`SGLANG_X_UNIT_TEMP_SKIP`、`SGLANG_X_EPLB_PAD_MASK`、`SGLANG_X_KDA_SKIP_VALID_CMP`，都取 1）。
  - 两臂都在打了补丁的副本树上，开关不设时走原代码。
- 判据（总控）：三档平均每步快 ≥ 1 %，且大于两次 A 之差的 2 倍。逐位相同，接受长度只读日志作旁证（decode 读）。
- 开始条件：series.log 行首 `KVOH END:` 且 kvoh3.sh 不在跑；或 `stress/d5ab.go`。起之前：卡空、没有别人的容器、082 上补丁 `--check` 是 patched。
- 停止文件 `stress/stop.d5ab`；截止 180 分钟；任何退出都停 082 / 080。
- 补丁版本：现在是第 3 版 051b2722d3c2（16:2x 起）；第 2 版 5a40e88ce35b 的温度那项不生效，第 1 版 5cec7ead 作废。

## D5 的 25 / 26 两档（总控 16:3x）

- 每卡 20 / 22 / 24 之外加 25、26（`DLEVS`，默认 "20 22 24 25 26"），补 D 曲线 24 以上的实测。同一次起机多压两档，每臂约多 6 分钟，全程约 2 h 45 min。
- 上下文仍是 174,000，25 / 26 可能放不进 KV 池；nsd_run 放不下就停在那一档，前面各档照用。要不要降上下文已问 decode。
- 16:3x 重挂：pid 1539656，md5 c8d2a8921812。
- 16:2x 再重挂（decode 16:15 把副本树上的 n2_dsmall 换成第 3 版，md5 051b2722d3c2；第 2 版的温度那项在引擎里不生效）：pid 1540369，md5 23a6258dac6c。
  - 核对先认 082 上补丁脚本的 md5 是第 3 版。
  - B 臂记 `UNIT_TEMP_SKIP … skip the temperature division` 的行数。
  - 放不下时记停在哪一档、那次 KV 最满的 rank。
  - decode 定：25 / 26 用同一上下文 174,000，放不下就停，不另降上下文。

## D6：overlap 放开（总控 16:4x 排；16:2x 挂上，16:5x 按补丁第 2 版、核对第 3 版重挂；17:0x 核对改标签（md5 3ddd10b3671c）后再重挂；17:5x 加 dchurn 后重挂；17:5x 按总控的次序（数值核对 → 进出测量 → 定速 ABBA）重挂；18:0x 加事后判读重挂；18:1x dchurn 改参数（md5 0f863cb460b1，测量那遍不截、RATE 15，每卡在解不到 23 标 NOT VALID）后重挂；18:5x 定速 ABBA 的上下文改 150,000（DEP8 每 rank 池 441 万，174k 时 25 / 26 放不下）后重挂：`d6_ab.sh` pid 1582745，md5 ffbacf150470）

- 接在 D5 之后，082 + 080。
- 先跑 decode 的数值核对（开 / 关各一遍，最后一行 PASS 才压），再 A B B A，每卡 20 / 22 / 24 / 25 / 26。
- A 默认 = D5 的 B 臂（K + 小开关），B = A + overlap。
- decode 给的五样：
  - 树 `/work/n2/sglang-pr-ovl`（= sglang-pr-dsm 再打 `n2_rdmaovl.py`，md5 fb351b6ac079）；
  - 三个补丁核对（dsmall 第 3 版 7 个 patched、kdaprep、rdmaovl）；
  - overlap 开关 `SGLANG_X_RDMA_ALLOW_OVERLAP=1`；
  - 数值核对 `numcheck_ovl.sh d6n`（md5 a15ab821c07b，两次 nsd_run，自然接受、每卡 8 / 16，判据：起得来、overlap 值对、无 Traceback / retract、接受长度开关相差 ≤ 3 %）；
  - A = D5 的 B 配置 + `=0`，B = + `=1`。
- 每臂跑完核 `'disable_overlap_schedule'`：开臂 False、关臂 True，不对就停。
- 数值核对第 2 版（decode 16:2x，16:3x 定稿 md5 972c39d0d618，加了“每条请求开 / 关输出 token 数逐条相同”；之前 49bc7ae9284a）。
  - 每臂自己起 P / D，调 specdec 的 ovl_check.sh，经 086 的路由器回放 242 条真实请求，两臂约 1 h 20 min；
  - 改用 ep8 的专家放置；
  - PASS：两次都起得来、overlap 值对、无 Traceback / assert / retract、每遍 242 条 0 错误、原样两遍自然接受长度开对关差 ≤ 5 %。
- 它会重启 086 的 toklin-cli，所以跑之前要总控 touch `stress/d6.086ok` 确认 086 空着（最多等 60 分钟）。
- 16:5x 再改（decode，specdec 读出 overlap 下的真问题：结束的请求多跑一步，会把旧状态槽的延迟折叠记录写回去）：
  - `n2_rdmaovl.py` 第 2 版，md5 230d1494aff4，多改 `disaggregation/decode.py`；`--check` 两项 patched。
  - 数值核对第 3 版，md5 40f7393b3b7c：三次起机，关 → 开不带修复（只记录）→ 开带修复；D 用槽一直占满的配置；约 1 h 50 min，期间要用 086。
- 17:5x 加（decode，specdec 指出定速波次的 ABBA 会高估：有新请求并进批的那一轮，主机要等在飞的整步）：`dchurn.sh d6c`。总控随后定次序：数值核对 → 这一段 → 定速 ABBA（明早要的是计分负载下的收益；ABBA 给 25 / 26 档的每步，放最后）；这一段跳过或失败都接着跑 ABBA。
  - P 080 起一次，D 按 overlap 关 / 开 / 关 / 开各起一次；
  - 每臂定速 14 req/s 跑 480 s，读最后 300 s 的逐步日志，把“有 rank 接入新请求的步”和“没有的步”分开；
  - 用 086 的路由器和客户端；约 2 h。
  - 跑前核脚本 md5（b74cf7540112 / 58116ee51e25）、`stress/d6.086ok` 还在、没有停止文件，否则跳过这段。
- 总控 18:1x 定：数值核对第 3 版就这样用。带修复对“关”对不上 → 停；对得上 → 往下跑，不管“不带修复”那臂复现没有（那一条拦的是进计分，由总控把关）。结果分三种报：
  1. 带修复对得上、不带修复复现了；
  2. 带修复对得上、不带修复没复现；
  3. 带修复对不上。
- 18:0x：numcheck 的完整输出存到 `$T/d6n.numcheck.out`，再跑 decode 的 `numjudge.sh d6n`（md5 71c5bc36054c，只读）。它给 NUMJUDGE 1 / 2 / 3，3 = 带修复对不上（含温度 0 文本）就停。
- D5 17:59 已起，D6 时段跟着提前，约 20:45 起、03:20 完；下面是原来的估计：
- 约 21:30–04:05：数值核对 21:30–23:20、进出测量 23:20–01:20（这两段用 086，总控批到 04:00）、定速 ABBA 01:20–04:05；截止 450 分钟。

## D6 第一次没起来，20:4x 照新次序重挂

- 20:18 起，数值核对第一次起机就停了（20:35:59）：草稿输出头 154880 × 4096 的 DeepGEMM 预编译 900 s 只走到 85 %（D5 同一步约 2.5 分钟，为什么慢没查清）。overlap 一个数都没有。
- decode 改了两个脚本：numcheck_ovl.sh de42cac62a5e、dchurn.sh 14b40f02c2f3，调 agx_d6.sh 时 READY=1800。
- 总控 20:4x 定的新次序，到 08:00 交还 082 + 080（`d6_ab.sh` md5 693973e32623，pid 1626509，旧版存 `d6_ab.v11.sh`）：
  1. 数值核对。起不来重试一次；再起不来写 ALERT 停着等人（`stress/d6ab.retry` / `d6ab.skip` / `stop.d6ab`），90 分钟没人管就跳过 overlap 两段。真对不上就不跑 overlap 两段。
  2. 带请求进出的测量（今晚最要紧）。1、2 完了 touch `tmp_pd-sizing/d6.seg2.done`（sb 链据此认 086 空了）。
  3. 那时 `stress/mt.go` 在，就停两台、touch `tmp_pd-sizing/d6.yield_mt`，等 MT 链跑完；不在就跳过。
  4. 定速 ABBA：离 08:00 ≥ 160 分钟跑全套（每卡 20–26），≥ 75 分钟只跑一对 A / B（24 / 25 / 26），不够就不跑；每臂前要剩 ≥ 40 分钟；起机等 1,800 s。
- 开始：kvoh4.sh 结束（约 22:20），最晚 01:00。时段【估】：① 到 00:10–00:40，② 到 02:10–02:40，③ 到 04:10–04:40，④ 约到 07:00。

## 结果

### D5（17:59 起，20:17 出齐）【量】

判读脚本 `d5_steps.sh`（拷到 079 `tmp_pd-sizing/`）：每臂每档取“rank 上请求数 = 档位”那一列的每步均值（ms）。

| 每卡 | A | A2 | B | B2 | B − A（两次均值） | 接受长度 |
|---|---|---|---|---|---|---|
| 20 | 54.75 | 54.70 | 53.96 | 53.79 | −0.85（−1.55 %） | 4.191–4.205 |
| 22 | 58.24 | 58.33 | 57.58 | 57.16 | −0.92（−1.57 %） | 4.191–4.223 |
| 24 | 62.02 | 62.14 | 61.34 | 61.05 | −0.89（−1.43 %） | 4.203–4.224 |

- 三档平均快 0.88 ms（1.52 %）；两次 A 之差平均 0.09 ms（0.15 %），两倍 0.30 %。**过总控的判据**（≥ 1 % 且大于两次 A 之差的 2 倍）。
- 两次 B 之差大些（B2 比 B 快 0.17 / 0.42 / 0.29 ms），ABBA 的次序抵掉线性漂移。
- 回放里估的 0.72 ms 换成 0.88 ms（按绝对 ms 搬到 DEP16，d_step_rel 加 0.00252），重算见 `../20261201-next-pred/` 的 r4。
- 四臂在每卡 25 都放不下（上下文 174,000 的 DEP8），没有 25 / 26 的数；D6 用 150,000 补。
- decode 20:2x 核过、判“过”（`decode/results/20261201-d5-kdsmall/`）：B 臂 trace 里四项都生效——温度除法、空拼接、`mask_topk_ids_padded_region` 都是 0，KDA 那次比较从每步 37 次降到 3 次；回放用 0.88 ms 它认可。
- B 臂 `UNIT_TEMP_SKIP` 的生效行 8 条；第一次 B 臂的 30 步 trace 在 079 `runs/d5-2-B/trace/`（8 个文件）。
