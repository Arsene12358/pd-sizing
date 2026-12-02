# 12-01 端到端之后的单压（第 1–3 项；第 4 项没挂）

总控 12-01 08:4x 排：等端到端写出 done、节点交还之后再挂，次序 1 → 2 → 3，4 放最后。第 1 项里“三投影 FP8”的两臂改的是精度，要用户点头。

- 两条链 08:46 挂在 079 上，当时等的是 fx2b。
- fx2b 08:46 前端检查没过（exit 1），没跑窗口；e2e 修好后用新运行名 fx2c 重起。
- 总控要两条链改跟 fx2c，所以停了旧的等待进程，09:0x 重挂：`AFTER=fx2c`，最晚开始时间 `LATEST='2026-12-02 08:00'`。
- fx2c 10:29 起机检查没跑起来（`p16_check.sh` 丢了执行权限），exit 1，没触发这两条链。e2e 改名 fx2d 重挂，配置不变（`fx2.conf` md5 936f10a0）。10:5x 两条链改成 `AFTER=fx2d` 重挂，脚本没改。下面写 fx2c 的地方都按 fx2d 读。

| 链 | 内容 | 机器 | 估计时长【估，按 11-30 #1 每臂约 23 分钟】 |
|---|---|---|---|
| A：`pfab3_go.sh` → `pf_ab3.sh pfab3` | 第 1 项：all、?fp8、adr、nx、nc、mh、ck8、ck8b、mh2、nc2、nx2、adr2、?fp8b、all2，再加时间线抓取 %adrprof（mh 是总控 / prefill 下午加的；nc 是 prefill 12-01 中午加的；ck8 是总控中午加的；kr0 中午加过又撤了；共用对照，三组各自 ABBA，kr0 单臂放正中，不叠加；nx 是 prefill 12-01 上午加的，kr0 是总控 12-01 中午加的）；第 2 项：sb0a、sb2a sb2b、sb0b，打影子补丁，ss0、ss2，还原 | P = 084 两个 PP4（树 `sglang-pr-kdafi`），D = 083 单机 DEP8（自然接受长度），回放客户端和路由器在 079（`sg_screen83c_cold.sh`，见下） | 不带 FP8 约 6 h 25 min，带 FP8 约 7 h 10 min；截止 480 分钟 |
| B：`kvoh3.sh` | 第 3 项：开销四臂 off、miss、ev、off2，然后 kvcache 的驱逐续接探针 | P = 080 两个 PP4（同一棵树），存储也在 080；D = 082 单机 DEP8；路由器和探针在 086 的 `toklin-cli`（只用 CPU） | 约 2 h 30 min；截止 200 分钟 |

两条链同时起，机器不重叠。A 回放时要跑 `n2_cap.sh`，B 的 `nsp_run2.sh` 开始前看到它会等；按时间估，A 开始回放时 B 的四臂已经跑完，所以最多只是晚一点，不会撞。

## 开始条件（两条链一样）

- 链挂上以后，`series.log` 出现 `P16 fx2c… done`，此刻没有 `p16.sh` 在跑；运行名由环境变量 `AFTER` 给，默认 fx2c；
- 并且 fx2c 正常结束：done 行是 `exit 0`，或者 `runs/fx2c*/client/agentx/*/profile_export_aiperf.json` 已在；
- fx2c 失败时不自动起（机器可能要留给 e2e 重跑），由总控手动放行：A 用 `stress/pfab3.go`，B 用 `stress/kvoh.go`；
- 最晚 12-02 08:00 开始，过了就什么都不动；
- 起之前再看一遍：卡空（每卡 ≤ 1,000 MiB，最多等 30 分钟，不杀别人的东西），节点上没有别人的容器。

停：A 用 `stress/stop.pfab`，B 用 `stress/stop.kvoh`。看到就在下一臂之前停，已经占着节点的照常收尾。

## 第 1 项：FP8 两臂怎么放行

- 臂名前的 `?` 表示 FP8 臂。A 走到第一条 FP8 臂时（约开始后 35 分钟）看 `/root/toklin-glm53/stress/pfab3.fp8ok`：有就两条 FP8 臂都跑，没有就都跳过。只判一次。
- 跳过时，第 1 项就是 all、adr、adr2、all2，和 11-30 准备的一样。
- 用户点头晚了的话，备用的是 `arms_fp8.txt`（all、fp8、fp8b、all2），用 `pf_ab3.sh` 单独起一次，约 1 h 45 min。
- FP8 臂的环境：全开，加上 `SGLANG_PREFILL_FP8_PROJ_SHAPES=24896x4096,4096x8192,4096x4096,4096x2048,4096x16384,16384x1536,1536x4096,4096x1536,512x4096`，盖过 `agx_p3.sh` 里的六个形状；`agx_p3.sh` 把 XENV 接在默认值后面。
- 每臂记进 `series.log` 的有：引擎里各开关的实际取值、FP8 投影的日志行数、`Traceback|RuntimeError|ValueError` 的行数；`pstage.awk` 每段的 GPU 时间存在 `$T/<引擎>-a|b.kda_pstage.txt`。

## 第 1 项加的 nx 臂（prefill 12-01 上午，`prefill/results/20261201-p5arms/README.md`）

- nx = N2 + N3 + N4 合成一臂，三项都逐位相同、只改环境变量：
  - `SGLANG_X_KDA_FI_DIRECT=2`，代替全开里的 1；
  - `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1`；
  - `SGLANG_EAGER_INPUT_NO_COPY=1`。
- prefill 估合计 +0.2 到 +0.7 %，可能过不了 +0.5 % 的线；过了再拆开量。
- prefill 要看引擎日志里 `KDA FI x-stat` 的描述符不命中有没有涨。每臂最后 8 行 `KDA FI` 在 `$T/<引擎>-a|b.kda_pstage.txt`，完整日志留在 084 的 `logs/`。
- 不排的：
  - N5（`--pp-async-batch-depth 1`），prefill 不建议；
  - P2（草稿两个 GEMM 改 FP8）：prefill 12-01 中午撤回，只省最后一段，折算约 +0.4–0.6 %，又改精度。

## ck8 两臂（总控 12-01 中午，只测量）

- ck8 = 三项同开，P 分块 8,192：`agx_p3.sh` 的 `CHUNK=8192`，默认 4096。pf_ab3.sh 的臂行为此多了第 4 栏，是给起机脚本的 shell 环境。
- 来由：
  - kernels 单卡量到 W4A4 在 8,192 行时每 4,096 行只要 3.5 ms（原 3.66–4.32），各段都省，一比一折算是 +2.8 到 +5.6 % 的量级；
  - 但老栈整机量过两次都是负的（5.38 对 6.16 req/s），原因没查清，所以只当测量。
- 分块变大，P 的显存和每批的形状都会变，第一次起机就是检验；起不来就跳过、不重试。
- 确切参数已请 prefill 核对：PP4 下要不要连带改别的。
- 判据（总控）：tok/s 对两头的 all / all2 ≥ +2 %，而且每请求现算 token 升不超过 1 %；不到就关掉这条路。每臂的 `detail` 行记在途 12 / 20 的每请求现算和首 token p50 / p90。
- `CHUNK=8192` 就是 `--chunked-prefill-size 8192`（pfboot2.sh：PP 布局 K=1，`$((K * CHUNK))`）。prefill 确认其余参数都不用连带改。
- prefill 要的额外读数，每臂都记，好对比：
  - 计分时段里 `Prefill batch` 的平均 `#new-token` / `#new-seq`（`pbatch.awk`）；
  - 含 OOM / NotImplementedError 的行数；
  - 含 `compiling the kernels for` 的行数。
  - ck8 两臂另把这些行和 `max_total_num_tokens` 存进 `$T/<引擎>-a|b.ck8lines.txt`。
- 续接点（读设计记录，没跑）：
  - 主续接点（提示末尾 256 格子上的状态）和分块无关；
  - 受影响的只有尾检查点：冷请求多存的那份状态在 floor((L − 2048) / 分块) × 分块。分块 4,096 时离末尾 2,048–6,143 token，8,192 时 2,048–10,239，从它续上的请求平均多算约 2,048；
  - 出正数后按 8,192 重算数据集的 `Kt` 字段再回放，报每请求多算多少、首 token 变差多少。

## nc 两臂（prefill 12-01 中午，kernels 的 indexer 清理开关）

- nc = 全开 + `SGLANG_X_IDX_NO_CLEAN=1`，对全开。预期 +0.3 到 +0.45 %【kernels 剖 + 算】，每段都省。
- 补丁 `kernels/patches/n2_idxnoclean.py`（md5 2105d2bf6e08），改 `dsa_indexer_kpool.py`（7d117e355ec5 → df2b68ffe4ac）。
  - 起 D 之前在 084 的树上打；开关不设时走原调用，整条链带着它跑。
  - 打不上就跳过 nc 两臂；是本链打上的，收尾时节点停了以后 `--revert`。打和还原的结果都写进 `series.log`。
  - 12-01 中午 `--check` 是 base。
- 每个 nc 臂记引擎日志里第一行含 `IDX_NO_CLEAN` 的行，没有就记“无”。
- 证据的边界（prefill 原话照录）：真实张量 118 个文件、48 万行，关清理后每行选出的位置集合全同，但这批全是单请求的前向；多序列拼接只有合成数据的证据（12 次全同）。这一臂出现报错行或吞吐异常就作废，不重试。
- prefill 说超时可以去掉 nc2，我没去掉：只留一遍就和漂移分不开。截止改到 420 分钟。

## 时间线抓取臂 adrprof（prefill 12-01 中午要的）

- 目的：草稿行第 2 档从最后一段省下约 4.6 ms，单压只涨 1.1 %，定那几毫秒去哪了。
- 放在 all2 之后、sb0a 之前，不计吞吐、不进 ABBA。
- 做法照 11-30 的 pfprof：nsp_run2.sh 在途 "20 20"，`PROFK=2 PROFSTEPS=32`。环境也照 pfprof，是 OBS（只有计时和探针，三项开关没开），只多 `SGLANG_X_DFLASH_RING_KEPT_ROWS=2`，好和 `runs/pfprof/` 直接比。
  - prefill 原话是“其余用 all 的环境”，但 pfprof 本来就不是全开，已和它确认。
- 原始 trace 拷回 079 的 `runs/pfab3-<k>/trace/`，P 节点上 `prof/pfab3-<k>/` 也留着。
- adr 臂被跳过时它也跳过。

## mHC 行块（已启用，补丁已就位）

- 补丁定稿：`n2_mhcrows.py` md5 05fbd59ddc4cb41ba6f8ba2131232138（kernels 第 2 版；早先报的 48f95e20 作废），已拷到 079 和 084。
  - 改 `mhc.py`（bb668e73f564 → ecaebdf1aa8b）和 `glm5_next.py`（118bc56e8527 → b12e4f74b4e9）。
  - 12-01 下午 084 上 `--check` 是 base。
- 第 1 臂的保险（prefill 下午要的）：all 起不来，或压完有报错行时：
  - 先停 P、`--revert` 掉 n2_mhcrows.py，去掉 mh 两臂和 mhc 回放行，重来第 1 臂（pfab3-1r2）；
  - 再不行 `--revert` 掉 n2_idxnoclean.py，去掉 nc 两臂，再来（pfab3-1r3）；
  - 还不行就跳过第 1 臂往下走。读数用最后成功的那一次。
- 非 mh 臂里出现 mHC 生效行会标 UNEXPECTED。

- 已启用：arms3.txt / spec_arms3.txt 换成了带 mh 的版本，补丁列表默认 `nc:n2_idxnoclean.py mh:n2_mhcrows.py`，截止 480 分钟。
- 补丁原件还没拷到 079：kernels 11:37 还在改（仓库里 05fbd59ddc4c），等 prefill 发定稿 md5，核对一致再拷。到链开始时还没有，打补丁那步失败，mh 两臂和 mhc 那行自动跳过。
- prefill 给的基线：`mhc.py` bb668e73f564，`glm5_next.py` 118bc56e8527，084 上现在就是这两个。
- 读数：每个 mh 臂记两个引擎日志里第一行含 `SGLANG_X_MHC_ROWS` 的行，没有就记“无”，这一臂无效。
- 证据的边界（prefill 原话照录）：输出不是逐位相同（层输入约 0.1 % 的元素差一个 bf16 最小步，混合系数差约 1e-5）；总控的口径是不算改精度，但进端到端前要过 specdec 的接受长度核对；没在引擎里跑过。报错或吞吐异常就作废，不重试。
- 下面是备着时写的。

- P 单压加 mh / mh2（全开 + `SGLANG_X_MHC_ROWS=2:8`），放在 nc 和 ck8 之间。
- specdec 的复核回放加一行 mhc（sm1a / sm1b），放在 ring2 和 off2 之间，和第 2 档共用两遍全关。
- 补丁 `n2_mhcrows.py` 改 `kernels/ops/layernorm/mhc.py` 和 `srt/models/glm5_next.py`，和 nc、影子补丁不重叠。
  - 链开头和 nc 一起打（补丁列表加 `mh:n2_mhcrows.py`），收尾倒序还原。
  - 打不上就跳过 mh 两臂和 mhc 那行。
- mhc 回放后记两台 P 日志里 `mHC boundary on row blocks is active` 的行数。
- 启用：prefill 交来补丁原件、确认开关不设时走原路后，把 arms3.mh.txt / spec_arms3.mh.txt 换成正式文件，补丁列表加上 mh，截止改 480 分钟。16:00 前拿不到就排下一条链。

## kr0 臂（总控 12-01 中午加，随后撤掉，不跑）

- 撤的理由（总控）：要检验的“四段都在等、只算 1/4”的读法，prefill 已用原始时间线否定；剩下的预测 −0.15 到 −0.6 %，和单臂约 0.15 % 的重复误差差不多。下面是当时的记录。

- kr0 = 三项同开 + `SGLANG_X_DFLASH_PP_KEEP_ROWS=0`：前三段把草稿抓取全传。`agx_p3.sh` 默认是 2304，XENV 接在后面盖过它。specdec 事先写下的预测是 −0.5 到 −1.0 %。
- 只跑一臂，放在九臂（或七臂）的正中。两个对照 all / all2 的中点就是它，线性漂移抵掉；噪声看 adr、nx 两组各自两次之差。
- 总控同时说要撤“草稿 GEMM FP8 那一臂（?fp8b）”。但 ?fp8b 是三个小投影 FP8（P1）的第二次；草稿 GEMM FP8（P2）从来没在链里，所以没删，已回总控。

## 第 2 项的回放入口（specdec 12-01 上午改）

- 原来的回放参数 `--bust --sessions 16 --turns 6` 不对：n2hf32 按首条到达排的前 16 个会话各只有 1 条请求，每条只出 1 个 token（是开头的预热请求），读不出接受长度。
- 改成 specdec 的 `sg_screen83c_cold.sh`（md5 25c9bef9ff3f），参数 `--cap-out 1000 --bust`：
  - 请求表 n2hf32c 是从 n2hf32 挑出的 137 条，分成 32 条等长的假会话，并发 32；
  - 提示合计 14.81M token，输出约 6.1 万 token；
  - 每遍约 5.5–7 分钟【估，specdec】。
- ss0 / ss2 也走这份表。
- index.jsonl 要放到 `079:/data/glm53-wideep/out/cap/n2hf32c/`，由 specdec 和 e2e 去放。09:2x 还没放。没放时入口写一行 `SCREEN <标签> BLOCKED` 就退出，不会挂住链。
- `pfab3_go.sh` 改了最后一行（md5 43bf51560e4b，旧的留作 `pfab3_go.v2.sh`），重挂成 pid 1284685，仍是 `AFTER=fx2c`、`LATEST='2026-12-02 08:00'`。
- 回放从五遍变六遍，每遍更长，所以 `pf_ab3.sh` 的截止改成 330 分钟（md5 8511560963ca）。

## prefill 要的检查（12-01 上午加）

- 起 D 之前，在 084 上只读核对三个补丁，结果写进 `series.log` 的 `patch check` 行：
  - `n2_kdafi.py --check` 应是 patched，不是就整条链停；
  - `n2_draftrows.py --check` 应是 patched，不是就跳过 adr 两臂；
  - `n2_ringshadow.py --check` 应是 base，不是就先还原。
  - 前两个脚本是从仓库 `prefill/` 拷到 084 的 `/root/glm53-wideep/tmp_pd-sizing/` 的，md5 a87a4e8bfef1 / a85290ee71ac。
- 每臂每个引擎记最后一行 `KDA FI x-stat` 的 `live` 和 `descriptors`。nx 臂出现 `'direct': 0` 时另写一行 `DIRECT FELL BACK TO 0`，这一臂不能当 N2 的数。
- P 起不来的臂不重试，报错行存到 `$T/<引擎>-a|b.err.txt`。

## 第 2 项：影子补丁

- `@patch`：先停 P，核对补丁文件的 md5 是 47e3c05d536d，记三个文件打补丁前的 md5，然后执行 `docker exec toklin-n2 python3 /work/tmp_prefill/n2_ringshadow.py /work/n2/sglang-pr-kdafi`。
  - 最后一行是 `patched … 'ba566d20569f -> 47f59fc357e0'` 或 `already patched`，才跑 ss0 / ss2；
  - 否则跳过这两臂。
- ss0 / ss2 跑完后，两台 P 日志里的 `DFLASH ring shadow` 行存到 `$T/pfab3-sp-ss*-p84-a|b.shadow.txt`；原日志留在 084。
- `@revert`：先停 P，加 `--revert` 再执行一遍，最后一行应以 `reverted` 开头，然后记三个文件的 md5。
- 链在任何地方退出（包括截止和停止文件），收尾都会先看补丁还在不在，在就先还原，再停节点。

## 第 3 项：和 11-30 的 kvoh 比，改了什么

- 085 让给了 kimi，所以 P 和存储从 085 挪到 080。D 仍在 082，路由器和探针仍在 086。080 的 `/data` 还有 3.0 TB。
- 080 的树原来没有打未命中日志补丁（`unified_radix_cache.py` md5 78b36afb7bbc，是延迟写补丁之后的状态）。链里打上，收尾时节点停了以后再 `--revert`。这棵树 fx2b 和以后的端到端都要用。
- 开始条件和截止时间改成上面那样；其余参数照 kvcache 11-30 定的（`../20261201-kvoh/README.md`）。

## 文件（079 `/root/toklin-glm53/tmp_pd-sizing/`，md5 前 12 位）

| 文件 | md5 |
|---|---|
| pf_ab3.sh | d7bb5cc17cdd（mh 臂另记 is active 行数，应为 4；之前 f824acbe07be，每臂改成函数 run_arm，第 1 臂加保险；再之前 61ac14ebec31，补丁列表默认 nc + mh，截止 480，mh 臂记生效行；再之前 cfe38ca4cef8，回放臂也按补丁列表跳过；再之前 14c08f9b8b10，整条链带着跑的补丁改成列表 PATCHES，默认只有 nc，按顺序打、倒序还原，为可能加的 mHC 一对准备；之前 5018204a8f78，日志里找标记一律锚定行首；再之前 318526ae12f7，加 Prefill batch 平均和 OOM / 编译行数；再之前 be23812f7c49，加每臂的 detail 行；再之前 6bb0cd139d70，臂行加第 4 栏；再之前 74b261237bac， e2201fee5a82、4b8930ff6131、c58211dac8be、8511560963ca，原 86fb11097137） |
| n2_idxnoclean.py | 2105d2bf6e08（kernels 的原件） |
| pbatch.awk | 98a0a9808a7c |
| n2_mhcrows.py | 05fbd59ddc4c（kernels 原件，定稿） |
| arms3.mh.txt | e5efd2133211（加 mh / mh2 的臂序，备着，没启用） |
| spec_arms3.mh.txt | 02de7407ea64（加 mhc 回放行 sm1a / sm1b，备着，没启用） |
| pfab3_go.sh | 43bf51560e4b（09:2x 换回放入口；09:0x 版 b4235c3e19da；原 2c22eace2e29） |
| arms3.txt | e5efd2133211（= arms3.mh.txt，加 mh、mh2；之前 aa8c78d846c9 留作 arms3.v7.txt，加 ck8、ck8b；再之前 1238c3d88667 留作 arms3.v6.txt， 747b39b33dc2 留作 arms3.v5.txt， 40b6f45edb73 留作 arms3.v4.txt，ce46196c85f7 留作 arms3.v3.txt，5906817ecf5e 留作 arms3.v2.txt，原 3f5849d96824 留作 arms3.v1.txt） |
| arms_fp8.txt | 5d39ae9f2459 |
| spec_arms3.txt | 02de7407ea64（= spec_arms3.mh.txt，加 mhc；原 c087f480d852 留作 spec_arms3.v1.txt） |
| kvoh3.sh | 569f31ce966a（日志里找标记锚定行首，11:4x 重挂；之前 ab39075aa475，09:0x 改跟 fx2c；原 093b7aa15ee1） |

进程：`pfab3_go.sh` pid 1316735（10:5x 改跟 fx2d 重挂），`kvoh3.sh` pid 1368172（11:4x 换成锚定行首的版本重挂；之前的 1316737、1274928 已停），都用 `setsid -f` 起，父进程是 1。08:46 那两个（1272639、1272658）已停。

## 第 4 项（D 上共享专家改 FP8）：没挂

decode 的第 1、2 关（单卡误差和每步时间、质量）还没做，用户定在下下轮，低优先级。等 decode 过了这两关再排。要用的机器：083 + 080（或 082），specdec 的 SPEED-Bench 回放要用 086 的客户端。A、B 两条链结束后才有机器，也就是 fx2c 结束后约 2.5–3.5 h。

## 跑的时候发现的（12-01 傍晚）

- nx 起机即崩：`SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` 和 PP prefill 上的 DFLASH 不兼容（prefill：`_pp_make_skip_output_result` 造的结果里 `next_draft_input` 是 None，`disaggregation/prefill.py:1122` 断言失败）。nx2 照样会崩，作废；记账按 0。
- mh 的 “NOT VALID” 是误报：检查在起机健康之后就做，第一次前向还没来。引擎日志里两台四段都生效（总控 17:42 读）。
- 链跑起来后改不了某一臂（臂表一次读完）。下一条链用 `pf_ab3.sh.next`：每臂重读臂表，mh 检查挪到压完之后。

## 结果

（跑完填）

## PFAB3 的判读（prefill 20:3x 读，细节在 `prefill/results/20261201-pfab3-read/README.md` 第五节）

- 对照取 all 和 all2 的均值（在途 20：26,705.0 tok/s）。
- 只有 adr 过判据：+1.3 %（两遍 +1.39 / +1.25 %，范围 +1.1 到 +1.5 %）。
- mh +0.27 %（+0.45 / +0.09 %）、nc +0.24 %（+0.20 / +0.28 %），都没到 +0.5 %。
- 三项相加点值 +1.8 %（+1.1 到 +2.4 %），没叠着量过。ck8 重算 +4.16 / +3.86 %。
- mh / mh2 起机时报的 “NOT ACTIVE: arm NOT VALID, 0 of 4” 是查早了：生效行在第一次前向时才打，084 的引擎日志里两臂两引擎各 4 行，臂有效。下一条链（`pf_ab3.sh.next`）已把这项检查挪到压完之后。
