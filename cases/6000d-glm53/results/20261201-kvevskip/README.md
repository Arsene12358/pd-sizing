# kvevskip 的 P 单压（kvoh4，12-01 夜，接在 D6 之后，还没跑）

总控 19:0x 排；做法和判据照 `kvcache/results/20261201-kvoh3/kvevskip_stress.md`。

- 脚本 `kvoh4.sh`（079 `tmp_pd-sizing/`，从 kvoh3.sh 改来）。19:1x 挂上（pid 1586437）；19:3x 按 kvcache 的 ca_check_ss 重挂：pid 1588053，md5 e10059bc9a76。
- 机器：P 080 两个 PP4（`sglang-pr-kdafi`），D 082 单机 DEP8，订阅的路由器和探针在 086 的 `toklin-cli`。
- 补丁：`n2_kvevskip.py`（md5 d008a7216e5d），链开头打在 080 的树上，所有臂都带，只用环境变量切换。任何退出都 `--revert`，收尾行写还原结果和 `--check`。
- 臂：off / ev / evskip / off2，在途 "20 20"，每臂两遍。
  - ev 和 evskip 开 `kvev.on`，并起订阅的 cache_aware 路由器；evskip 另加 `SGLANG_X_KVEV_SKIP_TIER_MOVES=1`。
  - 剩下的时间不到 150 分钟就去掉 ev，拿 kvoh3 的 ev 当对照。
- 开事件的臂结束时存路由器 `sgl_router_kv_` 的全部行。最后照 kvoh3 跑驱逐探针，P 带同一个变量，不带未命中日志。
- 探针跑完、路由器还在真转发时，跑 kvcache 的 `ca_check_ss.sh`（md5 5006859ceee8，在 086 主机上跑，6 棵树）。退出码和最后两行写进 series.log，`cachk.*` 拷回 079。它没在真路由器上跑过，失败不拦探针、不影响收尾。
- 开始条件：挂上之后、行首的 D6 收尾行（`D6AB END:` / `D6AB done:`），且 d6_ab.sh 不在跑；或 `stress/kvoh4.go`。最晚 04:40 开始。
- 截止：开始后 180 分钟和 06:00 里早的那个。停止文件 `stress/stop.kvoh4`。
- 判据（kvcache）：
  1. evskip 对 off ≥ −0.4 %；
  2. block_stored GPU 在 23–50 万；
  3. 路由器认的主机层位置和 ev 差 5 % 内，丢批 0，ca_check PASS，探针全续上；
  4. 0 条错误行。

## 结果

（跑完填）
