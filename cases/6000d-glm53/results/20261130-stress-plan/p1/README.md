# #1：prefill 开关的 P 单压（今晚 16:45 起，085 + 082）

`pf_ab.sh RUN ARMS`：在 079 上脱离运行。

- **D**：082 单机 DEP8，开头起一次，所有臂共用。D 只收 1 个输出 token 的 PD 请求，所以接受长度不影响。启动行照 tck：agx_d6.sh N=8、nat、放置表 ep8_deepseek_df.pt。
- **P**：每一臂用 agx_p3.sh 重启 085 的两个 PP4。都不带存储（L3=0），主机层 150 GB、shortest-prefill-first，和 tck 一样；树由环境变量 PTREE 给（prefill 的副本 `sglang-pr-kdafi`）。
- **压**：每一臂跑 nsp_run2.sh ATTACH=1，请求集 `pset_pp4_fs440.json`，在途 “12 20 12 20”，DUR 120 s，SKIP 15。
- **ARMS 文件**：每行一臂，`名字|XENV|PXADD`，按执行顺序写好 ABBA，头尾两臂都是“全关”。
- **进度**：series.log 里的 `PFAB` 行；`stress/stop.pfab` 存在时，下一臂之前停。
- **接着做别的**：`KEEP_UP=1` 时最后不停节点，给后面 specdec 的回放接着用。

**判据**（已和 prefill、总控对齐）：
- 用“全关”的头尾两遍估重启之间的误差 σ；
- 一个开关算过 = 在途 20 下两遍、两个引擎都是正的，平均 ≥ +0.5 % 且 > 2σ；
- 观测项（零停顿计时、地址探针）掉的 ≤ 1 %；
- 单项都小时，用“成立的合起来 vs 全关”的收益进打包预测。

**等 prefill 给（16:15 前）**：臂的清单和每臂的 XENV / PXADD；副本树路径；085 上要打的补丁和 md5；计时和探针的读法。

## 今晚的启动命令（定稿）

```bash
# 在 079 上（脚本和臂文件先拷到 /root/toklin-glm53/tmp_pd-sizing/）
cd /root/toklin-glm53/stress && export PTREE=/work/n2/sglang-pr-kdafi/python && \
  SPEC_ARMS=/root/toklin-glm53/tmp_pd-sizing/spec_arms.txt setsid nohup bash /root/toklin-glm53/tmp_pd-sizing/pf_ab.sh pfab /root/toklin-glm53/tmp_pd-sizing/arms.txt > /root/toklin-glm53/tmp_pd-sizing/pfab.out 2>&1 < /dev/null &
```

- 臂（`arms.txt`，prefill 定稿）：OFF → OBS → C → ALL → DR2 → OBS → OFF，基础环境照 tck，再加 tail checkpoint 2048。
- 每臂留下：两个引擎的 node0.log 和 .args（085 上，不删）；`tmp_pd-sizing/<引擎名>-{a,b}.kda_pstage.txt`（最后 8 行 KDA FI，加上 pstage.awk 的输出，窗口是这一臂的压测时段，UTC）；series.log 里的 PFAB 行。
- specdec 的回放（`spec_arms.txt`：off / pack / ring2，没过单压的那档删掉）在 7 臂之后、#2 结束之后接着做，做完不拆栈。
