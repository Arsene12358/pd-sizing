# MT：D 上合并 MoE 的 token 次序补丁（12-02 清早，总控 20:5x 排，还没跑）

kernels 在 019 的八卡替身上量到每层 −10.9 %、输出逐卡相同，折到引擎约每步 −2.5 ms【算】；它的第二遍干净，总控才 touch `stress/mt.go` 放行。decode 20:5x 给树、开关和核对。

- 脚本 `mt_ab.sh`（079 `tmp_pd-sizing/`）：20:4x 第 1 版（md5 170f34912b02，pid 1625365，存为 `mt_ab.v1.sh`）；20:5x 按总控把开始条件改成 D6 链让出两台（`tmp_pd-sizing/d6.yield_mt`，D6 的第 1、2 段之后）、放弃时间 06:00，两臂起机都等 1,800 s（decode 建议）后重挂（md5 958625a134ee，pid 1626511，存为 `mt_ab.v2.sh`）；21:0x 按 decode / kernels 加扫 “SM120 FP4 MegaMoE kernel error word”（合并 MoE 的守护线程等 30 s 超时时打的，必须 0 条）后重挂，md5 2fd894455b1a，pid 1629528。
- 机器：082 单机 DEP8 做 D（树 `/work/n2/sglang-pr-dsm`，两臂相同），080 做 P。nsd_run.sh，BMAX 28，固定 4.2，dset_dep16_288，每卡 20 / 22 / 24 条，上下文 150,000，A B B A。
- 臂：
  - A = D5 的 B 臂：`SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root` + fx2d 的四个开关 + K 和四个小开关；不设 ROOT（默认 /work/dgk/root）。
  - B = 同样，但 BUILD_DIR 换成 `/work/dgk/build_rr`（只写这一个，B 编出来的东西不能落进 build_root），另加 `SGLANG_SM120_FP4_MEGA_MOE_ROOT=/work/dgk/root_rr`。
  - root_rr = dgk/root 的拷贝，打了 kernels 的 `dg_megatile.py --rr`（md5 941f5684），`sm120_fp4_mega_moe.cu` 047bb9dcd0e9 → f311c3c3fed2。
  - 第一次 B 起机要现编内核；起机等就绪两臂都放到 1,800 s（decode：A 也可能碰上草稿输出头预编译慢）。
- 每臂核（不对就停）：
  - 起前：082 上 `dg_megatile.py --check`，root_rr 是 “check patched f311c3c3fed2”，root 是 “check base 047bb9dcd0e9”；
  - 起后：D 进程 /proc environ 里 ROOT / BUILD_DIR，A 要 “unset /work/dgk/build_root”，B 要 “/work/dgk/root_rr /work/dgk/build_rr”；
  - B 臂后 build_rr 不为空；
  - 跑后：D 日志（去掉 server_args 那行，它本来就含 “watchdog”）有 Traceback / illegal memory access / unspecified launch failure / CUDA error / timed out / watchdog 任何一个就停，记那行。kernels 在 019 上原版和补丁都有约五分之一崩或超时，原因没查清。
  - 每臂记 STEPS 行（含接受长度）和满载那一列的每步均值（`d5_steps.sh`）。
- 判据（decode 读）：三档平均每步快 ≥ 1 %，且大于两次 A 之差的 2 倍。
- 开始条件：`stress/mt.go`（总控），且 D6 链已让出两台（`d6.yield_mt`），且 kvoh4.sh 不在跑；06:00 还没有 mt.go 就放弃，最晚 06:00 开始；截止取开始后 150 分钟和 08:00 里早的。停止文件 `stress/stop.mtab`；任何退出都停 082 / 080。
- 时段【估】：D6 的第 1、2 段约 02:10–02:40 完 → 起 → 约 04:10–04:40 完。

## 结果

（跑完填）
