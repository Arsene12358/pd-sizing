# pd-sizing

P/D 分离部署（prefill 和 decode 分开）在 agent 类负载下怎么定 P:D 配比。

这个仓库不是一套拿来就能跑的工具，而是经验加例子：让别的 agent 在它自己的环境里，更快地把配比做出来、做准。

- 给 agent 的入口：[AGENTS.md](AGENTS.md)
- 一个做完的例子（RTX 6000D + GLM-5.3-Flash + SGLang）：[cases/6000d-glm53/CASE.md](cases/6000d-glm53/CASE.md)

## 现状

| 部分 | 状态 |
|---|---|
| 例子 `cases/6000d-glm53/` | 完整：脚本、配置、单压和端到端的全部结果，能离线重算 |
| 经验 `knowledge/`、每步的产出要求 `steps/`、检查 `checks/` | 还没写 |
| 第二个环境 | 没有试过 |

例子里的脚本只在那一套环境里用过，换数据集、模型、engine、压测客户端或集群，都要预期得改或者重写。
