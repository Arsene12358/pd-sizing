# fx3 的让路（12-01 22:0x 总控排）

总控改了今晚的次序：D6 的 overlap 数值核对 → 带进出的测量 → 预测 ≥ 644.8 且核对 PASS 就当晚起 fx3（080 / 082 / 083 / 084 / 086，约 7 h）。D6、SE 已在跑，脚本本身不能改，所以另起一个小进程配合各链已有的停止文件。

- `fx3gate.sh`（079 `tmp_pd-sizing/`）：22:1x 第 1 版（md5 c3890a50f46e，pid 1665089，存为 `fx3gate.v1.sh`）；22:2x 加总控要的收尾行 `YIELD fx3: d6 se sb mt all exited HH:MM:SS` 后重挂（md5 29cbce289f38，pid 1665893，存为 `fx3gate.v2.sh`）；22:4x 按总控改成 fx3.go 后 10 分钟内全退：SE 在短遍（a / b / g / h）就等这遍完（最多 8 分钟），别的（评测、logprobs、ABBA、起机）立刻停，md5 f103075ee701，pid 1666261。只在 `stress/fx3.go` 出现后动手；到 08:00 都没有就自己退出，四条链照原计划跑。
  - SB、MT 在等：touch stop.sbab / stop.mtab，它们什么都没起就退出；MT 已在压就停它当前那一臂。
  - D6：第 2 段做完（`tmp_pd-sizing/d6.seg2.done`）以后才 touch stop.d6ab；定速 ABBA 已开压就停当前那一臂。D6 跳过 MT 和 ABBA，停 082 / 080，写收尾行。
  - SE：touch stop.seab；正在跑短遍（a / b 原样回放、g / h 温度 0）就等这一遍完（最多 8 分钟）；别的（评测、logprobs、ABBA 某一臂、起机）立刻停：TERM acc_eval.sh / greedy_pass.sh，清 079 容器里 SE 标签的回放进程，整组 KILL SE（连同看门狗），停 083 / 084，写一行。没跑的几遍明早在 083 + 084 上补。
  - 各链都退出后写 `FX3GATE all of pdsizing's chains have ended`；e2e 的 fx3_wait.sh 本来就等 079 上没有 *_ab*.sh 链。
- MT 重挂（md5 94e19e46b06c，pid 1665091）：D6 让出两台以后先等 fx3 的决定，最多 30 分钟；fx3.go 或 mt.go 被删 = 不跑，`stress/fx3.no` = 马上开始。第 2 段出数后，预测按规则是“不起”时 pdsizing 自己 touch fx3.no。
- SB 重挂（md5 ea3531e7f0cc，pid 1665094）：开始条件加“没有 fx3.go，没有 p16.sh / fx3_wait.sh 在跑”。
- fx3 起了的话 stop.* 会留着，明早重挂 pdsizing 的链之前先清掉。
