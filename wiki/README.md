# 我们遇到过的问题

上一层：各步的做法页（`../stages/`）和 [METHOD.md](../METHOD.md)。这里一个问题一个文件。阶段页能照着做完那一步；想知道某个做法的依据、代价和适用范围，或者结果不对时，到这里找。

只收改变过我们某个决定、或者让我们白占过机器的问题。只和某个集群有关的事不放在这里，放在例子自己的站点页（`../cases/<例子>/site/SITE.md`）。

## 三个分数

每个条目开头有三个分数，是我们按自己的经历打的，依据写在条目里。

- **对精度的影响**：跳过它或者做错它，结果会差多少。
- **建模难度**：把它做对有多难。
- **机时**：做它要占多少机器。

| 分数 | 对精度的影响 | 建模难度 | 机时 |
|---|---|---|---|
| 1 | 看不出影响 | 一个算式 | 不占机器 |
| 2 | TPOT 或吞吐偏 5 % 以内 | 几十行，规则通用 | 占机器几分钟 |
| 3 | 偏 5 % 到 10 % | 上百行，规则要对着这套环境的源码查 | 一次单压，半小时到一个半小时 |
| 4 | 偏 10 % 以上，或达标判断会错 | 规则多且互相牵连，单压核对不了 | 相当于一个端到端点，3 小时上下 |
| 5 | 配比会错 | 我们试过，没做对 | 相当于多个端到端点 |

两种写法的意思：“1，验证要 4”是说做它不占机器，但做得对不对只有端到端能验证，那不在这套方法的范围内；“1 到 5”是说它有几种做法，分数不同，条目里分开写了。

## 每个条目长什么样

标题就是结论。下面固定七项，缺一项的不收（`../checks/wiki_lint.py` 会查）：三个分数；它带来什么；代价，后面跟一句值不值；什么时候适用；做什么，怎么算做完；我们的例子；依据和状态。

## 按步骤找

“影响 · 难度 · 机时”一列就是三个分数。

### 阶段 1：需求

| 条目 | 影响 · 难度 · 机时 | 适用 |
|---|---|---|
| [需求按客户端实际发出去的请求算](demand-from-sent-requests.md) | 5 · 2 · 1 | 通用 |
| [客户端的规则对着源码逐条写](client-rules-from-source.md) | 3 · 4 · 1 | 通用 |
| [路数不是同时在途的请求数](lanes-are-not-in-flight.md) | 5 · 2 · 1 | 客户端按固定路数发请求 |
| [请求的构成随路数变，每档各算一遍](per-level-request-mix.md) | 4 · 2 · 1 | 通用 |
| [分叉出去的对话和子 agent 能不能命中，看它落在哪台 P](child-first-request-hit.md) | 3 · 5 · 1 | 对话固定到一台 P，P 不止一台 |
| [路数少或窗口短的时候多跑几个种子](seeds-at-few-lanes.md) | 3 到 4 · 1 · 1 | 通用 |
| [回放里另外四处容易写错的地方](demand-replay-traps.md) | 3 · 2 · 1 | 回放真实对话的客户端 |
| [命中率有几种取法](hit-rate-how-to-take.md) | 定配比 1 到 5，定吞吐 4 · 1 到 5 · 1 | 通用 |
| [缓存放不放得下要单独查](cache-capacity-check.md) | 4 · 2 · 1 | 上下文长，缓存有限 |

### 阶段 2：P 单压

| 条目 | 影响 · 难度 · 机时 | 适用 |
|---|---|---|
| [P 的能力按每秒现算多少 token 记](prefill-capacity-in-tokens.md) | 5 · 1 · 3 | 通用 |
| [P 单压接不接 D，两种各压一次再决定](prefill-stress-with-decode-attached.md) | 4 · 1 · 3 | 请求分成 P、D 两半发的引擎 |
| [P 单压的请求集从回放里抽，抽够数](prefill-request-set-from-workload.md) | 4 · 2 · 1 | 通用 |
| [吞吐以引擎自己的计数为准](engine-count-not-client-count.md) | 4 · 1 · 1 | 通用 |
| [P 的计算时间和固定延迟分开](prefill-fixed-delay-separate.md) | 4 · 2 · 2 | 要预测首 token 时 |
| [P 能用到多满没有干净的门槛](prefill-headroom-no-threshold.md) | 4 · 5 · 1，验证要 4 | 通用 |
| [缓存多挂一层也会拖慢 P，要重压](cache-tier-costs-prefill.md) | 4 · 1 · 3 | P 的缓存配置变了 |

### 阶段 3：D 单压

| 条目 | 影响 · 难度 · 机时 | 适用 |
|---|---|---|
| [上下文长度取自负载](decode-context-from-workload.md) | 5 · 1 · 1 | 通用 |
| [D 有两个上限；选点落在曲线外要标出来](decode-two-limits.md) | 5 · 1 · 3 | 通用 |
| [只取每卡正好 b 个都在解码的那一段](read-steps-at-exact-count.md) | 4 · 2 · 1 | 通用 |
| [不齐的系数](imbalance-coefficient.md) | 5 · 2 · 2 | D 的各张卡同步走步 |
| [端到端里负载高时 D 的每一步比单压慢](decode-step-slower-end-to-end.md) | 3 到 4 · 1 · 1 | 选点在高负载，D 先到头或 TPOT 贴着线 |
| [接受长度量两个数](acceptance-two-numbers.md) | 5 · 1 · 1 到 3 | 用了推测解码，接受长度不固定 |
| [D 的服务进程有自己的上限，单压量不到](decode-server-output-ceiling.md) | 5 · 3 · 3 | 每秒请求多、提示长，一台 D 带很多台 P |

### 阶段 4：算配比

| 条目 | 影响 · 难度 · 机时 | 适用 |
|---|---|---|
| [SLA 的判定口径事先定死](sla-definition-first.md) | 5 · 1 · 1 | 通用 |
| [多配一台 P 值不值，看 GPU 多了多少](extra-prefill-engine-worth.md) | 5 · 1 · 1 | 通用 |
| [先用公式算一遍](formula-first.md) | 2 · 1 · 1 | 通用 |
| [先扫一遍敏感性](sensitivity-scan.md) | 5 · 1 · 1 | 通用 |
| [D 的曲线平的时候，TPOT 的偏差会放大](flat-curve-amplifies-error.md) | 5 · 1 · 1 | 取决于你的 D 的曲线 |
| [带模型的回放：代价和限度](replay-cost-and-limits.md) | 5 · 4 · 1，验证要 4 | 通用 |
| [带模型的回放要回答的十条规则](replay-rules-checklist.md) | 4 · 4 · 1 | 建带模型的回放时 |
| [P 一次算几个、怎么排队，从源码确认](prefill-batching-rule.md) | 4 · 3 · 2 | 建带模型的回放时 |
| [两种方法配比不同时，两个都登记](two-methods-disagree.md) | 5 · 1 · 1 | 通用 |
| [模型先拿单压自己的数据核对](self-check-against-single-stress.md) | 4 · 1 · 1 | 通用 |
| [和参照比时按类别比](compare-by-class.md) | 4 · 2 · 1 | 有逐类的参照时 |
| [用相邻两种配比的上界来确认配比](ratio-check-two-bounds.md) | 3 · 1 · 1 | 通用 |
| [首 token 时间的数值](first-token-value.md) | 4 · 5 · 1，验证要 4 | 客户端按固定路数发请求 |
| [缓存多了一层共享存储时，能留多久按字节算](third-tier-retention.md) | P 先到头 4，D 先到头 1 · 3 · 2 | P 的缓存有第三层 |
| [要一档“最快能到多少”时怎么选点](fastest-tier-how-to-pick.md) | 2 · 1 · 1 | 目标低于 D 的下限，或只说要最快 |
| [模型里的配置从启动日志读](model-config-equals-deployed.md) | 3 · 1 · 1 | 通用 |

### 跑单压

| 条目 | 影响 · 难度 · 机时 | 适用 |
|---|---|---|
| [新脚本先用最小的一档跑通](dry-run-new-scripts.md) | 1 · 1 · 3 | 通用 |
| [每一档的启动参数、命令行和种子跟结果放在一起](keep-run-records.md) | 3 · 1 · 1 | 通用 |
| [跑单压时丢过机时的四件事](stress-run-pitfalls.md) | 1 · 1 · 3 | 通用 |

## 按症状找

| 你看到的 | 先看 |
|---|---|
| 算出来的 P 能接的请求数高得不合理 | [按实际发出去的请求算](demand-from-sent-requests.md) · [按 token 记](prefill-capacity-in-tokens.md) |
| 路数和请求数对不上 | [路数不是在途数](lanes-are-not-in-flight.md) |
| P 单压的吞吐，客户端和引擎数的不一样 | [以引擎的计数为准](engine-count-not-client-count.md) |
| D 压不到目标 TPOT，或者卡先放满了 | [D 的两个上限](decode-two-limits.md) · [上下文长度取自负载](decode-context-from-workload.md) |
| 算出来的 TPOT 比别处看到的低 | [不齐的系数](imbalance-coefficient.md) · [接受长度量两个数](acceptance-two-numbers.md) · [曲线平的时候](flat-curve-amplifies-error.md) |
| 公式和回放选了不同的配比 | [两个都登记](two-methods-disagree.md) · [先扫敏感性](sensitivity-scan.md) |
| 选点在 P 的上限附近，首 token 忽好忽坏 | [P 能用到多满](prefill-headroom-no-threshold.md) · [首 token 的数值](first-token-value.md) · [多跑几个种子](seeds-at-few-lanes.md) |
| 加了一层缓存，命中率升了，吞吐没升 | [缓存多挂一层也会拖慢 P](cache-tier-costs-prefill.md) · [多了一层共享存储](third-tier-retention.md) |
| 命中率不知道取多少 | [命中率的取法](hit-rate-how-to-take.md) · [缓存放不放得下](cache-capacity-check.md) · [多了一层共享存储](third-tier-retention.md) |
| 模型和参照的总数对得上，心里没底 | [按类别比](compare-by-class.md) · [拿单压自查](self-check-against-single-stress.md) |
| 同一条命令两次算出不同的预测 | [配置和代码版本](model-config-equals-deployed.md) |
| 说不清一个数是怎么跑出来的 | [运行记录](keep-run-records.md) |
| 单压的任务卡住或者白占了机器 | [丢过机时的四件事](stress-run-pitfalls.md) · [先跑通再排长任务](dry-run-new-scripts.md) |
| 目标低于 D 能到的最低 TPOT，或者只说“要最快” | [D 的两个上限](decode-two-limits.md) · [“最快”一档怎么选点](fastest-tier-how-to-pick.md) |
| 不知道该把功夫花在哪 | [先扫敏感性](sensitivity-scan.md) |

## 按适用范围找

| 范围 | 条目 |
|---|---|
| 通用 | [需求按客户端实际发出去的请求算](demand-from-sent-requests.md) · [客户端的规则对着源码逐条写](client-rules-from-source.md) · [请求的构成随路数变，每档各算一遍](per-level-request-mix.md) · [路数少的时候多跑几个种子](seeds-at-few-lanes.md) · [命中率有几种取法](hit-rate-how-to-take.md) · [P 的能力按每秒现算多少 token 记](prefill-capacity-in-tokens.md) · [P 单压的请求集从回放里抽，抽够数](prefill-request-set-from-workload.md) · [吞吐以引擎自己的计数为准](engine-count-not-client-count.md) · [P 能用到多满没有干净的门槛](prefill-headroom-no-threshold.md) · [上下文长度取自负载](decode-context-from-workload.md) · [D 有两个上限；选点落在曲线外要标出来](decode-two-limits.md) · [只取每卡正好 b 个都在解码的那一段](read-steps-at-exact-count.md) · [SLA 的判定口径事先定死](sla-definition-first.md) · [多配一台 P 值不值，看 GPU 多了多少](extra-prefill-engine-worth.md) · [先用公式算一遍](formula-first.md) · [先扫一遍敏感性](sensitivity-scan.md) · [带模型的回放：代价和限度](replay-cost-and-limits.md) · [两种方法配比不同时，两个都登记](two-methods-disagree.md) · [模型先拿单压自己的数据核对](self-check-against-single-stress.md) · [用相邻两种配比的上界来确认配比](ratio-check-two-bounds.md) · [模型里的配置从启动日志读](model-config-equals-deployed.md) · [新脚本先用最小的一档跑通](dry-run-new-scripts.md) · [每一档的启动参数、命令行和种子跟结果放在一起](keep-run-records.md) · [跑单压时丢过机时的四件事](stress-run-pitfalls.md) |
| D 的各张卡同步走步 | [不齐的系数](imbalance-coefficient.md) |
| P 的缓存有第三层 | [缓存多了一层共享存储时，能留多久按字节算](third-tier-retention.md) |
| P 的缓存配置变了 | [缓存多挂一层也会拖慢 P，要重压](cache-tier-costs-prefill.md) |
| 目标低于 D 的下限，或只说要最快 | [要一档“最快能到多少”时怎么选点](fastest-tier-how-to-pick.md) |
| 上下文长，缓存有限 | [缓存放不放得下要单独查](cache-capacity-check.md) |
| 取决于你的 D 的曲线 | [D 的曲线平的时候，TPOT 的偏差会放大](flat-curve-amplifies-error.md) |
| 客户端按固定路数发请求 | [路数不是同时在途的请求数](lanes-are-not-in-flight.md) · [首 token 时间的数值](first-token-value.md) |
| 对话固定到一台 P，P 不止一台 | [分叉出去的对话和子 agent 能不能命中，看它落在哪台 P](child-first-request-hit.md) |
| 建带模型的回放时 | [带模型的回放要回答的十条规则](replay-rules-checklist.md) · [P 一次算几个、怎么排队，从源码确认](prefill-batching-rule.md) |
| 有逐类的参照时 | [和参照比时按类别比](compare-by-class.md) |
| 用了推测解码，接受长度不固定 | [接受长度量两个数](acceptance-two-numbers.md) |
| 要预测首 token 时 | [P 的计算时间和固定延迟分开](prefill-fixed-delay-separate.md) |
| 请求分成 P、D 两半发的引擎 | [P 单压接不接 D，两种各压一次再决定](prefill-stress-with-decode-attached.md) |
