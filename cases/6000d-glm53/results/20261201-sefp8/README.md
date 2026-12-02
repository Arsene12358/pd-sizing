# SE：D 上共享专家改 FP8 的 D 单压（12-01 夜，PFAB3 之后，还没跑）

总控 19:0x 排；decode 给树、开关和生效证据；specdec 读自然接受长度。

- 脚本 `se_ab.sh`（079 `tmp_pd-sizing/`）：19:0x 第 1 版（md5 d2c63e9e94c1，pid 1589724，在等待中停掉，没起过机，存为 `se_ab.v1.sh`）；19:2x 按 specdec 的答复改回放段后重挂（md5 97f032e522f4，pid 1594520，存为 `se_ab.v2.sh`）；19:4x 按总控加温度 0 的两遍、截止改 240 分钟后再重挂（md5 b9574691578d，pid 1600489，存为 `se_ab.v3.sh`）；19:5x 按总控（它的消息标 20:0x）留精度评测的位置、截止改 300 分钟后再重挂（md5 3dcea456b7f1，pid 1602317，存为 `se_ab.v4.sh`）；19:57 按总控加 logprobs 两遍（它标 20:1x）、按 specdec 改用 greedy_pass.sh 后再重挂（md5 8244c3c91379，pid 1603570，存为 `se_ab.v5.sh`）；20:0x 接上 specdec 的 logprobs 两遍、挪到评测之后再重挂（md5 370e240ae14b，pid 1605622，存为 `se_ab.v6.sh`）；20:1x 评测一度换成 e2e 的 acc_eval.sh（md5 a0385f543534，pid 1607540，存为 `se_ab.v7.sh`），e2e 随后改回按约定写的 se_eval.sh，于是换回 370e240ae14b 那一版重挂（pid 1608704）；消息交错后定死用 acc_eval.sh 9918e806（带容器内清理，se_eval.sh 没有），换回 a0385f543534 重挂，**pid 1609380（现行）**。
- 机器：083 单机 DEP8（树 `/work/n2/sglang-pr-dtest`，已打 fastids / dgnative / dsawide / kdaprep，开关默认关）+ 084 P。
- 臂：A B B A，nsd_run.sh，BMAX 28，固定 4.2，dset_dep16_288，每卡 20 / 22 / 24，上下文 150,000。
  - A = fx2d 的 D：宽块、fastids、FOLD、BV8，加 MegaMoE 两个变量；FP8 形状用 agx_d6.sh 默认的 4 个。
  - B = A + `FP8SHAPES=24896x4096,4096x8192,4096x16384,16384x1536,4096x4096,4096x2048`。
- 生效证据（每臂）：
  - 进程环境里的 `SGLANG_PREFILL_FP8_PROJ_SHAPES`；
  - 日志里 “Releasing the BF16 weights of shape (4096, 4096) / (4096, 2048)”：B > 0、A = 0；
  - “DFLASH draft FP8 copies” 的数：B 比 A 少 10；
  - ValueError 两臂都是 0。
- 判据（decode 读）：三档平均每步快 ≥ 1 %，且大于两次 A 之差的 2 倍。第 1 关（NLL）用现成证据（总控接受）。
- ABBA 之后：084 的两个 PP4 起一次（P 照 fx2d，三项同开）；D 按自然接受长度先起 A、再只重起 D 为 B，各回放两遍，次序 A A B B（specdec 19:2x 定，判据在 `specdec/acc_gate_runbook.md` 第 0l 节）。
  - 入口 `sg_screen83c.sh`（原样 n2hf32，不用全冷：这一项只动 D），`RARGS="--cap-out 1000"`；标签 A = sf0a / sf0b，B = sf1a / sf1b。
  - 每次起机的次序：a → g、h → b → 精度评测（A 两遍、B 一遍）→ logprobs 两遍 l、m。总控 20:1x 定的是 logprobs 在评测之前；带 logprobs 没人试过、可能把 D 弄挂，A 的评测是 B 的对照，所以挪到最后（已报总控，要原次序再改回）。
    - g、h：温度 0、留文本，specdec 的 `greedy_pass.sh`（e3e3bb8f04cd），`CN=79 DNODES=83 PFX=sf bash greedy_pass.sh <0|1> se-nat-<A|B>-d 84`，标签 sf0g / sf0h、sf1g / sf1h；specdec 用 `text_agree.py` 判。这是 D 上唯一的输出文本证据。
    - logprobs 两遍 l、m：温度 0、带 logprobs，在 A、B 输出的公共前缀上逐 token 比（D 路径上 NLL 这一级的证据）。specdec 20:3x 给的命令：`CN=79 DNODES=83 PFX=sf PASSES="l m" REPLAY=sd_replay_lp.py XARGS="--logprobs 5" bash greedy_pass.sh <0|1> se-nat-<A|B>-d 84`（greedy_pass.sh 47b59e2de2b9，sd_replay_lp.py ce1a3b357138，读数 lp_agree.py e94822159486），标签 sf0l / sf0m、sf1l / sf1m，最多 25 分钟。DFLASH + fastids 下带 logprobs 没试过，失败记一行往下走；另记这两遍期间 D 日志新增的 Traceback / AssertionError。
    - 精度评测：每遍 MMLU 全量 5-shot（14,042 题，最多 28 分钟）+ GSM8K test（1,319 题，最多 10 分钟），温度 0，`/v1/completions`，经 079 的路由器走 P → D。入口是 e2e 的 079 `/root/toklin-glm53/stress/acc_eval.sh`（9918e80637b5，调 acc_min.py 29a92ffd1231；说明 `e2e/v7/acc/README.md`）：`timeout 2400 bash acc_eval.sh se1201 <A1|A2|B> http://127.0.0.1:29000 32`，A 那次 A1、A2（第二遍作噪声底），B 那次 B。
      - MMLU 的提示以 “Answer” 结尾，首个 token 由 P 出，答案字母落在第二个 token、由 D 出（specdec 指出、e2e 改），这样才量得到 D 的改动。
      - 先发 5 题试探，答不上或没数据就写 `ACCEVAL … BLOCKED`、退出 1，链往下走。数据要总控下到 `tmp_control/evalsets/{mmlu,gsm8k}`（20:1x 还没有）。
      - 超时或收到 SIGTERM 时，它会把容器里这一遍的进程一起停掉，免得评测请求打进后面的 logprobs。
      - e2e 20:13 也给 `tmp_e2e/se_eval.sh` 补了同样的清理（02ea6f7b），但它那条消息写在收到我“定死用 acc_eval.sh”之前；链不再换入口。
      - e2e 20:3x 为认总控的数据布局（`tmp_control/evalsets/jsonl/{mmlu,gsm8k}`，57 科在一个 test.jsonl 里）改了内容：acc_eval.sh 6f86342752bb，acc_min.py 40bf0c80；数据 md5 MMLU 7b08fbe5、GSM8K b4581d85。调用不变。
      - 输出 079 `/root/glm53-wideep/out/acc/se1201-<标签>.{mmlu,gsm8k}.jsonl`；对比 `cd /root/glm53-wideep/out/acc && python3 /root/glm53-wideep/stress/acc_cmp.py A1=se1201-A1.mmlu.jsonl A2=se1201-A2.mmlu.jsonl B=se1201-B.mmlu.jsonl`（GSM8K 同样），判读交 specdec。
  - 时间不够先砍 b，再砍评测第二遍；g、h、logprobs、A 和 B 各一遍评测尽量保住。阈值：A 的 b 剩不到 95 分钟不跑，A1 剩不到 70、A2 剩不到 95 不跑，B 的 b 剩不到 35 不跑，B 的评测剩不到 25 不跑；g、h、l、m 不按时间砍。
  - D 用 agx_d6.sh 的 nat（自带 `--decode-log-interval 1`，不带 `--stream-interval`），名额两次都是 28。
  - 每次起机记：BF16 被换下的形状种数（A 4、B 6），D 进程环境里 `SGLANG_SIMULATE_ACC*` 变量数（应为 0）。
  - 每遍记：`outcount_check.py` 的 OUTCOUNT 行和退出码；D 日志累计的 Traceback / AssertionError / retract 行数；回放记录在 079 `/root/glm53-wideep/logs/replay-<标签>.jsonl`。
  - specdec 判：B 两遍对 A 两遍，接受长度、每块 token 数、请求中位数都在 3 % 内算过，有一项超过 5 % 算不过，之间各加一遍。
  - 改了目标模型精度，进计分前要在 B 配置上重量 SPEED-Bench coding（specdec 提醒，已转总控）。
- 开始条件：挂上之后、行首的 `PFAB pfab3 done:`，且 pf_ab3.sh 不在跑；或 `stress/seab.go`。最晚 01:30。
- 起之前：卡空、没有别人的容器（被占就不起）、083 上 `n2_dsawide.py --check` 是 patched。
- 截止 300 分钟（总控 19:4x 放到 240、20:0x 放到 300）；停止文件 `stress/stop.seab`；任何退出都停 083 / 084。

## SB：B 配置上重量 SPEED-Bench coding（总控 19:4x 排，12-02 清早）

- 脚本 `sb_ab.sh`（079 `tmp_pd-sizing/`）：19:5x 第 1 版（md5 cb30f284af0c，pid 1601304，存为 `sb_ab.v1.sh`）；19:57 按总控和 specdec 改成每臂两遍、入口 sg_screen83l.sh、名额 20 后重挂，md5 0e15b00c3bfe，pid 1603572（存为 `sb_ab.v2.sh`）；20:5x 按总控把截止放到 140 分钟后重挂，md5 4d36e1dd48ab，pid 1624044。只是测量，不代表共享专家 FP8 进 fx3。
- 栈：083 单机 DEP8 做 D（同 SE 的树和开关，nat，名额 28），084 两个 PP4 做 P（照 fx2d，只起一次），客户端在 086（`out/cap/sbcoding` 只在 086 上）。
- 先起 D 为 A（4 个形状）量 sf0s、sf0t，再只重起 D 为 B（6 个形状）量 sf1s、sf1t；一遍约 14.5 分钟，全程约 115 分钟，截止 140 分钟（总控 20:5x：留够最后一遍 sf1t）。
- D 的参数照量出 4.20 的 sb6（specdec 20:1x）：每 rank 名额 20、reserved 16384、ring 1、grouping 1、fp8dense 2、nat、`--decode-log-interval 1`、不加 `--stream-interval`。躲不开的不同：单机 DEP8（那次 DEP16）、P 在 084、D 的树和开关是今晚单压那套，所以 A 也量。
- 定值规则（specdec 事先写下）：SPEED-Bench 和 AgentX 的 B ÷ A 都在 1 ± 1.5 % 以内，固定值不变；任何一个超出 1 ± 3 %，建议 4.20 × 比值，由用户定；之间每臂再加一遍。
- 入口：specdec 的 `sg_screen83l.sh`（497e1c303d2a，客户端 086，等回放结束最多 35 分钟），`BOOT=0 DTAG=sb-nat-<A|B>-d PNS=84 bash sg_screen83l.sh <标签> ft-ctl-r8 6 sbcoding 1`，不加 RARGS。它开头会重启 086 的 toklin-cli，所以每遍前查 086 上没有别的回放，有就跳过这一遍。
- 开始条件：se_ab.sh、kvoh4.sh 都不在跑；D6 链不在跑或已做完前两段（`tmp_pd-sizing/d6.seg2.done`，总控 20:4x 改）；086 的 toklin-cli 里没有回放或 aiperf；最早 05:30，最晚 07:30；或 `stress/sbab.go`。20:5x 重挂：md5 6f38dcdce5ae，pid 1626513。
- 单机 DEP8 不改成两机（总控 20:1x）：A 也量，顺便复核 4.20。

## 结果

（跑完填）
