# Ch6：Franka 评测能力盘点 — LIBERO 开箱即用实战

> SO101 仿真评测教程 · 第六章
> 实战讨论：[Discussion #14 — Ch6: Franka 评测能力盘点 — LIBERO 开箱即用实战](https://github.com/link-seek/so101-sim-pipeline/discussions/14)

---

## 1. 为什么从 Franka 开始

先声明身份：**本章不是第六个新手步骤，而是一次校准实验**。Ch4/Ch5 的主角是 SO101（我们的身体、自训的模型、自家 Grid Sweep 网格）；本章三样全换——身体是 Franka、模型是官方 `smolvla_libero`、考场是 LIBERO 标准 suite。测的不是"我们行不行"，而是"我们的评测管线准不准"。

为什么拿 Franka 校准？它是 LIBERO 的默认机器人：

| 条件 | Franka | SO101 |
|------|--------|-------|
| LIBERO 原生支持 | ✅ 12 种 RoboSuite 机器人之一 | ❌ 需要自行集成 |
| 配置修改 | 零修改 | 需要改镜像 |
| 模型兼容性 | OBS 上有大量预训练模型 | 只有我们自己训练的模型 |
| 社区基线 | 完善（LIBERO 论文原版结果） | 无 |

**这一章的目标**：用 Franka 跑通 LIBERO 评测全流程，验证平台能力，建立基线。带着"对照"预期读——后面那个 44% 和 Ch4/Ch5 的不是一回事（见 §4.3 注）。

---

## 2. LIBERO Benchmark 全景（概念见 Ch5 §4）

概念主场在 Ch5 §4（BDDL、episode 生成、三个 suite 的设计理念、PRO 扰动定义——定义以 harness `vla-eval==0.4.0` 源码为准，见 Ch5 §4.6）。本章只保留跑单必需的两行：

- 三个 suite：`libero_spatial`（空间）/ `libero_object`（物体）/ `libero_goal`（目标），各 10 任务；
- PRO 扰动套件命名 `{base}_{perturbation}`（如 `libero_spatial_swap`），`swap`=位置交换、`object`=新物体、`lan`=同义改写、`task`=目标重设计、`env`=环境替换——§3.3 的命令和 §4.2 的 gap 解读依赖这套命名。

---

## 3. 实战：Franka 评测流程

### 3.1 前提条件

- CodeArts 项目 `AI4test` 的访问权限（点 run 用）
- 华为云 ECS（V100 32GB，由流水线自动开关机，不用手动管）
- SWR 镜像可访问

### 3.2 CodeArts 评测流水线（交付形态）

本章的评测跑在 **`franka-eval-pipeline`**（项目 `AI4test`，`bc38ad5c`）上，三阶段与 GHA 验证版同构：

| 阶段 | 做什么 | 说明 |
|------|--------|------|
| `boot-ecs` | hcloud `BatchStartServers` 拉起 V100（`7f39cb83…`），断言 ACTIVE | 约 3 分钟 |
| `evaluate` | `swr-login` → `fetch-scripts` → `run-eval` → `upload-obs` → `verdict`，下沉 V100 自定义执行机 | 见下 |
| `stop-ecs` | 关机双保险 | ①evaluate 内 `stop-ecs-inline` 步骤（upload 后、verdict 前，`exit 0` 不影响诚实判分；失败 run #15 实测关机成功）②独立 stop-ecs 阶段（成功路径；失败时阶段不调度——job condition/缺省/`always()`/fail_fast/depends_on/job 内后置步骤沙箱 6 变体全灭，见 #19）。另：默认资源池曾报"套餐状态异常或时长不足"（run #16 起），S1/S3 的 default-pool 步骤会因此失败——inline 关机不依赖 default pool，是计费兜底的最后防线；开/关机若失败先查套餐余量 |

触发方式（三选一）：

```bash
# 方法 1：CodeArts 控制台 → franka-eval-pipeline → 运行，填运行时参数
# 方法 2：hcloud CLI（AK 传参，不落盘）
hcloud CodeArtsPipeline RunPipeline --cli-region=cn-north-4 \
  --project_id=872f029c6e1646d19b0a3a248fbb26f8 \
  --pipeline_id=bc38ad5cbfe746c8b3d542665c387204 \
  --variables.1.name=BENCHMARKS --variables.1.value=libero_spatial \
  --variables.2.name=EPISODES_PER_TASK --variables.2.value=10 \
  --variables.3.name=MODEL_CONFIG --variables.3.value=smolvla_franka.yaml \
  --variables.4.name=RENDER_VIDEO --variables.4.value=true
# 方法 3：FunctionGraph 一键（开机→触发，细节见 #19）
```

> 若 run 直接 FAILED 且步骤全 INIT、job message 为`套餐状态异常或时长不足`，是租户配额问题（非本章内容，排查见 #19）。注意：自定义池上的 shell 步骤**同样计入** pipeline 资源桶（仅 Build/Check 类任务豁免），一次冒烟约 25 分钟、全量约 2 小时——1200 分钟/月 ≈ 48 次冒烟或 10 次全量，打超了照样全拦。

运行时参数（点 run 时填，不改代码）：

| 参数 | 默认 | 什么时候调 |
|------|------|-----------|
| `BENCHMARKS` | `libero_spatial` | 空格分隔多选（`libero_object`/`libero_goal` 同镜像可跑；PRO 见 §3.3） |
| `EPISODES_PER_TASK` | `1` | 冒烟用 1，全量用 10（SmolVLA 官方协议） |
| `MODEL_CONFIG` | `smolvla_franka.yaml` | 换模型走这里（如 #18 的 Panda 变体 hardened 模型），或直接用 `MODEL_CHECKPOINT` 覆盖权重 |
| `MODEL_CHECKPOINT` | 空（用 config 默认） | 直接覆盖模型权重（如 Panda 变体 checkpoint 路径），免新建 yaml；换考生，分数可比但须记录是谁 |
| `RENDER_VIDEO` | `true` | `false` 关逐集 mp4（省时间/空间） |
| `RENDER_FPS` | `20` | 逐集视频帧率，展示层参数 |
| `IMAGE` | `so101-eval:latest` | 镜像版本参数化：digest 金丝雀验证后切默认。API 落地（变量+4 处引用+pull），见 #19 |

调参之前先确认一件事：**改完之后，分数还能不能和以前比**。按对可比性的影响，参数分三类：

| 类型 | 定义 | 参数 | 改后要求 |
|---|---|---|---|
| 不影响可比性 | 只改变运行规模、产物和执行镜像，不改变任务分布、推理行为和成功判定 | `BENCHMARKS`（注明 suite）、`EPISODES_PER_TASK`（注明冒烟/全量）、`RENDER_VIDEO`、`RENDER_FPS`、`IMAGE` | 无，照常用 |
| 更换被测模型 | 改变策略权重；比较不同模型的分数正是评测的目的 | `MODEL_CONFIG`、`MODEL_CHECKPOINT` | 在报告中注明模型来源 |
| 改变测量条件 | 改变任务初始分布、环境等待步数或解码设置，所得分数不再是 SmolVLA 官方协议下的分数 | `seed`、`num_steps_wait`、`chunk_size`、`max_batch_size`（见 §3.5） | 同配置跑满 100eps 重建基线，或明确标注非标 |

评测全程只读模型权重——参数改变的从来不是模型本身，而是分数的可比性；原配置随时可重跑复现。

容器内做三件事（全部可复现，见仓库 `scripts/`）：

1. `vla-eval serve` 启动 `lerobot/smolvla_libero` 模型服务（`configs/model_servers/smolvla_franka.yaml`）；
2. `vla-eval run` 原地执行 benchmark（容器内运行时 harness 跳过自身 docker 拉起）；
3. `vla-eval merge` + 诚实计分：直接读 `LIBEROBenchmark_*_aggregate.json` 统计成功/错误数——harness 即使 100 个 episode 全错也会 exit 0，**只能以 aggregate 为准**（`verdict` 步实现）。

产物归档到 `obs://so101-sim-pipeline/eval/franka_codearts/`：aggregate json + `eval_summary.json` + console log + 逐集 mp4（文件名自带 `_success`/`_fail` 后缀，成功失败无差别录制）。目录结构（以 `libero_spatial` 为例，PRO 同形、`LIBEROProBenchmark_` 前缀）：

```
obs://so101-sim-pipeline/eval/franka_codearts/
├── eval_summary.json         # 诚实计分总表（verdict 读它）
├── console.log               # run-eval 主日志
└── libero_spatial/
    ├── LIBEROBenchmark_libero_spatial_aggregate.json
    └── episodes/LIBEROBenchmark_libero_spatial/
        ├── task0000_ep0000_fail.mp4    # 另有同名 .jsonl 存单集明细
        └── task0001_ep0000_success.mp4
```

> 镜像：`swr.cn-north-4.myhuaweicloud.com/link-seek/so101-eval:latest`
> （run #8 实测使用 pre-overlay 镜像；PRO 叠加后 digest `28924535`，见 §3.3）。
> GHA `franka-eval.yml` 是前期技术验证，不对外交付。

### 3.3 LIBERO-PRO：已支持（叠加进同一镜像）

PRO 不再需要单独镜像。`so101-eval` 已叠加 Zxy-MLlab/LIBERO-PRO 的扰动注册与数据（PR #25/#27/#28/#31，当前 digest `28924535`），`BENCHMARKS` 参数直接透传：

```bash
# PRO 冒烟（10 tasks × 1 ep），CodeArts/GHA 通用参数名
BENCHMARKS=libero_pro_mug EPISODES_PER_TASK=1
```

两处如实记录：

1. **suite 名有个上游坑**：`{base}_{perturbation}`（如 `libero_pro_env`/`libero_spatial_env`）在 fork 里没有 BDDL 目录（`problem_folder=suite` 名，查无此目录）——上游自己也跑不通这个命名。能跑的是 `with_*`/`_ood` 系，本教程用 harness 默认 suite **`libero_spatial_with_mug`**（配置见 `configs/benchmarks/libero_pro_mug.yaml`）。`libero_pro_env.yaml` 等 5 个旧配置保留在仓库，仅作命名参考。
2. **PRO 首跑成绩**：`libero_spatial_with_mug × 1ep`，10/10 跑完——GHA run `34710767224`（09-12）3 成功 0 errors；CodeArts run #13（09-13，新镜像+pull）4 成功 0 errors，10 个逐集 mp4 入库。两次同属小样本噪声带（3–4/10），互相印证。无外部基线可对照，这个数的意义是"扰动考场能开考"，robustness gap 等全量后再算。

### 3.4 难度矩阵：同一模型 × 多难度（已验证）

`BENCHMARKS` 支持空格分隔多选，一次 run 跑完矩阵、各 suite 独立 aggregate。CodeArts run #16（09-13）实证：`libero_spatial libero_pro_mug` 双 suite 同跑，spatial 6/10、mug 3/10，0 errors——标准与扰动同场可比，gap 当场可算（本例 spatial−mug gap = 3/10）。

可选难度全景（以 BDDL 落地为准，fork 缺的 canonical 扰动名见 §3.3 第 1 条）：标准三件套（spatial/object/goal，需配对应 yaml）+ `with_mug` 系（mug/red_stick/yellow_book/blue_stick/milk/green_mug/alphabet_soup/red_box/diffpos/rotated/trigger）+ `_ood`/`_temp` 系。每个新难度只需加一个 bench yaml（一页纸，抄 `libero_pro_mug.yaml`），pipeline 零改动。

叠加法本身（一句话）：底包保持官方 X-embodiment 不动，只搬 fork 新增部分——BDDL+init（874 文件，385 个重叠逐字节一致）、suite 注册（标准条目逐项一致）、assets（`cp -rn`，2 个 scene style 例外保留官方以保护视觉基线）、对象注册（含 fork 版 `base_object.py`，容忍 `RedAlphabetSoup` 重名定义）。细节与踩坑见 #19。

**LIBERO-Plus 不在流水线里**：它要把整个 `libero` 包换成 Sylvest 的 fork（同名互斥，只能另起镜像），且与本章主线（平台可用性验证）无关——Ch5 原话"只出镜，不参演"，此处不展开。

### 3.5 配置文件结构

每个 benchmark 的 YAML 配置：

```yaml
server:
  url: "ws://localhost:8000"
output_dir: "/data/eval/results/libero_spatial"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    subname: libero_spatial
    episodes_per_task: 10
    params:
      suite: libero_spatial
      seed: 7
      num_steps_wait: 10
```

关键参数：
- `suite`：评测哪个 suite（spatial/object/goal）
- `episodes_per_task`：每个任务跑多少 episode（**10 是 SmolVLA 官方协议**，不是 50）
- `seed`：随机种子（可复现性）
- `num_steps_wait`：等待环境稳定的时间步

> 注意：上游 `vla-eval`（含 0.5.0）没有 `robot:` 参数，类名是 `LIBEROBenchmark`。换机器人不是改 YAML 参数，而是改文件（见 Ch7 §2 实测机制）。

运行时参数调不到的东西在文件里：`seed`（7，复现性命根子，别动）、`num_steps_wait`（10）、`chunk_size`（10）/`max_batch_size`（1，§4.3 补丁 #3，动了会炸）、`video_fps`（20，pipeline 没透出）。另：`eval_vla.py` 把 HF 缓存钉在 `/data/hf-cache`（宿主机挂载、跨 run 持久）——此前每次 run 全量重下模型，600s serve 健康检查成抛硬币（run #9 实证），修后首跑下载一次、之后常驻。

两层分工（一句话版）：**yaml 是"菜单"（随镜像固化），运行时参数是"点菜"（每次可变）**。

| | yaml（本节） | 流水线运行时变量（§3.2，`is_runtime=true`） |
|---|---|---|
| 管什么 | 能跑什么：benchmark 类、suite、seed 等结构定义 | 这次跑什么：`BENCHMARKS` 选哪几道菜、`EPISODES_PER_TASK` 跑多少、`MODEL_CONFIG` 用哪个模型、`RENDER_VIDEO` 录不录像 |
| 何时生效 | 打镜像时 baked 进去，改它要重打镜像 | 每次点运行时刻填，不填就用默认值（冒烟配置） |
| 覆盖关系 | `episodes_per_task` 在 yaml 里写多少都不作数，运行时变量来了就覆盖（所以冒烟=1、官方协议=10，50 从没真正跑过） | — |

---

## 4. 结果解读

### 4.1 LIBERO 标准指标

| 指标 | 计算方式 | 含义 |
|------|----------|------|
| `overall_success` | 所有任务成功率的均值 | 综合能力 |
| `per_task_success` | 每个任务的成功率 | 任务级表现 |
| `pc_success` | 按 episode 维度的成功率 | 统计精度 |

LIBERO 论文原版结果（参考值）：

| 模型 | libero_spatial | libero_object | libero_goal |
|------|---------------|---------------|-------------|
| GPT-4V + robotic pipeline | 0% | 0% | 0% |
| OpenVLA (7B) | 32% | 28% | 18% |
| π₀ (3B) | 78% | 72% | 65% |

### 4.2 LIBERO-PRO 指标

| 指标 | 计算方式 | 含义 |
|------|----------|------|
| `robustness_gap` | 原始成功率 − 扰动成功率 | 扰动敏感度 |
| `relative_gap` | gap / 原始成功率 | 相对退化比例 |

gap = 0 说明鲁棒，gap 大说明脆弱。一个策略可以 LIBERO 80% 但 LIBERO-PRO gap 40%，意味着泛化能力有但鲁棒性差。

### 4.3 实测基线（本教程真实跑分）

模型 `lerobot/smolvla_libero`，`libero_spatial` 10 tasks × 10 eps = **100 eps**，V100，CodeArts run #8（09-12）：

| 指标 | 值 |
|------|-----|
| 成功率 | **44/100（44%）** |
| harness 错误数 | **0**（100 个 episode 全部正常 rollout，无异常） |
| 单 suite 耗时 | ~2h（V100） |

10 个任务全部 10/10 跑完，没有任何 `failure_reason: exception`——说明**评测管线本身是健康的**，44% 是策略的真实表现，不是框架 bug。CodeArts 侧另有冒烟记录：run #7（7/10）、run #10（8/10）、run #12（8/10，新镜像），同属小样本噪声带，互相印证。

> 严谨性备注：run #8 用的是 PRO 叠加前的镜像；叠加后标准回归已在新镜像重验（CodeArts run #12，`libero_spatial × 1ep`，8/10 零 errors）。100eps 全量在新镜像上尚未重跑（按构造不应漂移：标准 suite 文件逐字节一致，见 §3.3），待排期。

> **注：别和 Ch4/Ch5 的 47/45 混淆**——那是另一把尺子（SO101 sim twin 的 Grid Sweep 网格：153/325 与续到 20K 的 145/325，讲"加步数没用"）；本节是孤立的基线（官方 `smolvla_libero`、LIBERO spatial 考场、Franka 身体，讲"管线是通的"）。两者模型、考场、指标全都不同。

与官方 ~90% 的差距说明（诚实记录，未掩盖）：
- 官方数字的渲染/种子/解码配置与本流水线不完全一致（EGL 离屏渲染、seed 分布、`chunk_size=10`/`max_batch_size=1` 均为本工程选择）；
- 兼容层（见下）恢复了 API 调用，但随机数流与 1.4 时代不完全相同，任务初始分布有偏移；
- 本基线的价值是**可复现的起点分数**，不是 SOTA 复刻。后续工作可逐项对齐（渲染分辨率、温度/采样、seed 协议）。

> **开箱即用是个神话**：即使 Franka 是 LIBERO 默认机器人，2026 年的依赖组合（`vla-eval 0.4.0` + `robosuite 1.5.2` + LIBERO 快照）也跑不通，harness 全系（≤0.5.0）写的是 1.4 时代 API。本教程用**文件级兼容补丁**（不改 harness、不重建镜像）修了三处，全部挂载覆盖、断言防漂：
>
> | # | 现象 | 根因 | 补丁位置 |
> |---|------|------|----------|
> | 1 | `TypeError: 'NoneType' object is not callable`（100/100） | 1.5 把 `MujocoEnv.seed()` 方法改成了构造参数（实例属性 `None`），LIBERO 仍按方法调用 | `scripts/patch_env_wrapper.py` → `ControlEnv.seed` 改写为 `self.env.seed = seed` + 重建 `rng` |
> | 2 | `AttributeError: 'FixedBaseRobot' object has no attribute 'controller'` | 1.5 用 composite/part controllers 重构，删掉了 `robot.controller` | `scripts/patch_robosuite.py` → `FixedBaseRobot.controller` 兼容属性（`ee_pos`/`ee_ori_mat` 读 sim site 真值） |
> | 3 | `Server error: must override predict_batch() to use max_batch_size > 1` | 挂载的 lerobot server 脚本无 batch 实现 | `configs/model_servers/smolvla_franka.yaml`：`max_batch_size: 8 → 1`（同步评测不需要 batch） |
>
> 另有两个工程教训：`sitecustomize` 绝不能写 stdout（glfw 版本检查会 `eval()` 捕获到的 stdout，一行打印杀死全部 episode）；`vla-eval run` 即使全错也 exit 0，流水线必须以 aggregate 计分并在 errors>0 时判失败。

---

## 5. 这告诉我们什么

### 5.1 从 Franka 到 SO101 的路径

Franka 评测验证了平台的**评测管线**是通的——配置现成、镜像已构建、模型有预训练、结果有社区基线对照。SO101 这四样全缺，差的不是管线，是**机器人适配**：SO101 不是 LIBERO 的原生机器人。

Ch7 将展示：RoboSuite 已有 12 种机器人，改配置就能换。Ch8 将展示：SO101 作为自定义机器人，需要改镜像才能集成。

> **本章 44% 的使命到此结束**：它只证明管线准，不证明我们模型行。我们模型行不行（SO101 身体、我们的数据），看 Ch7 §2.4 和 Ch8。

### 5.2 评测规模参考（实测）

| 评测范围 | episodes | V100 实测耗时 |
|----------|----------|---------------|
| `libero_spatial` 10eps/task | 100 | ~2h（含 serve 启动 ~10min） |
| LIBERO 3 suites（同规模外推） | 300 | ~6h |
| 冒烟（1ep/task） | 10 | ~15min |
| CodeArts 冒烟（run #7/#10） | 10 | ~25min（含开关机） |
| CodeArts 全量（run #8） | 100 | ~2h |
| CodeArts 标准回归（run #12，新镜像） | 10 | ~25min |
| CodeArts PRO 冒烟 `libero_spatial_with_mug`（run #13） | 10 | ~25min |
| CodeArts 难度矩阵 spatial+mug（run #16） | 20 | ~35min |
| PRO 冒烟 `libero_spatial_with_mug`（GHA） | 10 | ~25min |

> 旧版表格中的 500eps/suite（~8h）是按 `episodes_per_task=50` 估算的；官方 SmolVLA 协议是 10eps/task，上表以实测为准。

## 6. 对比与迁移探讨：CloudRobo

华为云具身智能开发平台 [CloudRobo](https://www.huaweicloud.com/product/cloudrobo.html) 是面向具身智能的一站式托管平台，覆盖资产管理、数据处理、模型训练、模型部署、模型评测及真机调测全流程。本节只做**技术对比和迁移可行性探讨**，不改变本教程的自建链路。

### 6.1 自建链路 vs CloudRobo

| | 本教程（自建链路） | CloudRobo（托管平台） |
|---|---|---|
| 评测执行 | CodeArts 流水线 + 自管 V100 ECS，MuJoCo/LIBERO 原生跑 | 平台"模型评测"作业（单任务/任务集），自研 ME 仿真引擎 + 3DGS 场景 |
| 真机接入 | 直接跑 lerobot 代码 | 走 **R2C 协议**（配 `r2c.json` feature mapping）+ R2C SDK |
| 模型 | 自带 `smolvla_franka.yaml`，权重、超参完全可控 | 具身广场预置模型（LeRobot_ACT、LeRobot-π₀.₅、自研 VLA0-libero）或上传自定义模型增训 |
| 自由度 | 高，透明可控，自己拼链路 | 低一些，一站式省心，但按平台规则来 |

匹配点不少：CloudRobo 官方最佳实践就是 **SO-ARM101 + LeRobot**（笔入笔筒，模型 `LeRobot_PI05-Base`），跟本教程的 SO101 真机是同一硬件；模型生态（ACT/π₀.₅）和 LIBERO 评价体系也跟 Ch6 在同一语境里（自研 `CloudRobo-VLA0-libero` 在 Libero 上 97.15% 成功率）。

### 6.2 四条迁移路径与难度

- **真机 R2C 接入——易**。官方有 SO101 现成路径：控制台"运行管理 > 机器人"接入拿 `cert_config_xxx.zip`，`python -m r2c_sdk.cloudroboclient` 启动，SO101 走 lerobot 硬件适配几乎不用写新代码。
- **模型资产沉淀——易**。`smolvla_franka` checkpoint + 配好 `r2c.json` 传到工作空间 OBS，即可注册为空间资产（一键部署/训练/评测）。
- **Franka 评测迁移——中**。平台有 LIBERO 任务体系和 VLA0-libero 参考，需要验证预置任务集与本教程 `libero_spatial` 的对等性，跑分才有可比性。
- **SO101 仿真评测迁移——难**。两道坎：① 自定义仿真场景只收 `.fbx/.glb/.gltf/.stl` 网格格式，**MJCF/URDF 不在支持列表**，本教程的 `SO101_dual_arm.xml` 场景不能直搬；② 预置 15+ 仿真机器人是否含 SO101 尚不明确。SO101 上平台更适合走**真机 R2C 路线**，而不是仿真评测路线。

### 6.3 集成现状：只能控制台体验，持续关注

目前 CloudRobo **云侧管理接口没有公开**：`api-cloudrobo` 文档路径不存在（对比 ModelArts/CCE 都有完整 `api-xxx` 参考），API Explorer 产品列表里也找不到 CloudRobo。公开的只有**端侧 R2C SDK**（机器人接入）。产品白皮书确认控制台操作底层是 REST + Token，但接口未对外文档化。

这意味着现阶段迁移只能在平台上**点点体验**（建作业、看结果），做不到本教程 §3.2 那种 pipeline 级"一键评测"集成。结论：**持续关注，开放集成接口后迁移上来**，届时自建 CodeArts 链路可退为备用/对照基线。

### 6.4 迁移 checklist（验证项）

1. 控制台预置仿真机器人列表是否含 Franka / SO101？
2. 预置任务集里有没有与 `libero_spatial` 对等的任务（成功判定、相机视角一致）？
3. `r2c.json` mapping 能否覆盖 smolvla 的 action chunk 输出（`chunk_size=50`）？
4. 云侧 API（训练作业/评测任务/资产管理）是否已公开？

延伸阅读：[CloudRobo 产品页](https://www.huaweicloud.com/product/cloudrobo.html) · [SO101 训练调优与真机推理最佳实践](https://support.huaweicloud.com/bestpractice-cloudrobo/cloudrobo_05_0003.html) · [创建自定义模型](https://support.huaweicloud.com/usermanual-cloudrobo/cloudrobo_02_0012.html) · [模型评测流程](https://support.huaweicloud.com/usermanual-cloudrobo/cloudrobo_02_0039.html)

---

## 思考题

1. **harness 全错也会 exit 0，为什么流水线必须以 aggregate 计分？**  
   提示：见 §3.2 第 3 步——`vla-eval merge` 后读 `LIBEROBenchmark_*_aggregate.json`，并在 errors>0 时判失败。exit code 信不得。

2. **三处兼容补丁里，哪处最脆、为什么？**  
   提示：见 §4.3 补丁表。想想哪个补丁依赖的是"读 sim 真值"这种实现细节，哪处是纯参数。

3. **为什么是 10eps/task 而不是 50？**  
   提示：10 是 SmolVLA 官方协议（见 §3.5 `episodes_per_task`）。50 跑不起吗？看 §5.2 的耗时表算一笔账。

4. **如果要在 SO101 上评测 LIBERO，需要解决什么问题？**  
   提示：SO101 不是 RoboSuite 原生机器人，需要添加机器人定义（XML + Python 类），适配 BDDL 任务文件，修改评测镜像。详见 Ch8。

---

> **上一章**：[Ch5 评测方法论](so101-tutorial-ch5-evaluation.md) | **下一章**：[Ch7 RoboSuite 机器人扩展](so101-tutorial-ch7-robosuite-extension.md)
