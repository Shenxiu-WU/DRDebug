<p align="center">
  <a href="https://shenxiu-wu.github.io/DRDebug/#hero-title">
    <picture>
      <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/readme/hero-dark-static.svg?v=explained-comparison-20261019">
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/hero-light-static.svg?v=explained-comparison-20261019">
      <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.svg?v=explained-comparison-20261019">
      <img src="assets/readme/hero-light.svg?v=explained-comparison-20261019" alt="DRDebug：Don’t Regenerate, Debug。左右完整的 Masked Softmax 伪代码，对比独立的失败模式与正确实现。六组编号箭头、对应修正和原因与影响说明同步依次高亮：行步长、掩码与补齐、最大值范围、指数稳定化、归约轴、FP32 累加；跨块归一化单独列出。这是多种问题的组合示意，不是一次真实修复记录。" width="100%">
    </picture>
  </a>
</p>

<p align="center"><strong>从失败证据出发，定向修复接近正确的加速器算子。</strong></p>

<p align="center">依次查看六处修正及其原因与影响；各类缺陷分别验证，组合为一张示意图。<a href="https://shenxiu-wu.github.io/DRDebug/#hero-title">交互查看输入与证据 ↗</a> · <a href="assets/readme/hero-light-static.svg">静态全图</a></p>

<p align="center">
  <a href="https://shenxiu-wu.github.io/DRDebug/"><img src="https://img.shields.io/badge/Website-DRDebug-6a50a8?style=flat-square" alt="Project website"></a>
  <a href="#安装-skill"><img src="https://img.shields.io/badge/Skill-Coding_Agents-6a50a8?style=flat-square" alt="安装 DRDebug Skill"></a>
  <a href="https://arxiv.org/abs/2608.02712"><img src="https://img.shields.io/badge/arXiv-2608.02712-9b5769?style=flat-square" alt="Paper on arXiv"></a>
  <a href="papers/2026-dont-regenerate-debug/artifact/"><img src="https://img.shields.io/badge/Artifact-Frozen-586c88?style=flat-square" alt="Frozen paper artifact"></a>
  <a href="papers/2026-dont-regenerate-debug/dataset/"><img src="https://img.shields.io/badge/Dataset-27_tasks-5c7e68?style=flat-square" alt="27 paper tasks and input cases"></a>
</p>

<p align="center">
<strong>Yansong Sun</strong><sup>1,*</sup> · <strong>Shenxiu Wu</strong><sup>1,*</sup> · <strong>Siyuan Chen</strong><sup>1</sup> · <strong>Runlin Hou</strong><sup>1</sup> · <strong>Junhao Qiu</strong><sup>1</sup><br>
<strong>Junming Cao</strong><sup>2</sup> · <strong>Shudi Shao</strong><sup>2</sup> · <strong>Zhichao Lu</strong><sup>1,†</sup> · <strong>Qingfu Zhang</strong><sup>1,†</sup>
</p>

<p align="center">
<sup>1</sup> 香港城市大学计算机科学系<br>
<sup>2</sup> 华为技术有限公司应用软件工程实验室
</p>

<p align="center"><sup>*</sup> 共同第一作者 · <sup>†</sup> 通讯作者</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> &nbsp; | &nbsp;
  <a href="#安装-skill">安装</a> · <a href="#工作方式">方法</a> · <a href="#研究工作">研究</a> · <a href="#cannbench-成果">CANNBench</a> · <a href="#复现与核验">复现</a>
</p>

DRDebug 从一个接近正确的算子出发，依据失败证据修复已有实现，再由确定性验证决定修改能否被接纳。本仓库集中展示 DRDebug 系列研究的论文、公开代码、实验记录与评测成果。

| 从哪里开始 | 可以看到什么 |
| --- | --- |
| [项目主页](https://shenxiu-wu.github.io/DRDebug/) | 修复示例、系统原理与交互式成果展示 |
| [安装 Skill](#安装-skill) | 沿用已有编码智能体的模型与工具，由引擎验证修复结果 |
| [论文与方法](#研究工作) | 精度修复研究、冻结源码与实验记录 |
| [Cumsum 操作示例](examples/cumsum/README.zh-CN.md) | 重放候选，或让智能体参考公开示例完成修复 |
| [复现与核验](#复现与核验) | 在 CPU 上复现论文表格，核对论文任务与测例 |

## 工作方式

**大语言模型提出定向补丁，确定性引擎负责失败复现、诊断取证与结果验证。** 检查点与有界的修复尝试在循环中保留已有进展。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/repair-loop-dark.svg?v=role-colors-20261020">
    <img src="assets/readme/repair-loop.svg?v=role-colors-20261020" alt="Near-miss kernel → reproduce → diagnose → patch → validate → accepted repair. Failed validation returns to diagnosis. The engine owns evidence and validation; the large language model proposes patches." width="100%">
  </picture>
</p>

修复接纳要求完整数值测试和完整性核验。可以继续阅读[公开方法源码](papers/2026-dont-regenerate-debug/artifact/code/debug_agent_v5/README_RELEASE.md)或[论文详细架构图](website/assets/research/architecture-overview.svg)。

## 安装 Skill

**沿用你当前的模型与工具，由 DRDebug 引擎验证修复结果。** [`drdebug`](skills/drdebug/SKILL.md) 将取证、完整验证、检查点／回滚与公开精度知识种子库带入已有 Agent 工作流，并附带 10 个历史参考案例，其中 7 个包含 AscendC 算子实现。

```bash
git clone https://github.com/Shenxiu-WU/DRDebug.git
cd DRDebug
```

选择你使用的编码智能体：

| 编码智能体 | 安装命令 |
| --- | --- |
| Codex | `./install.sh --codex` |
| Claude Code | `./install.sh --claude` |
| Kimi Code | `./install.sh --dest "$HOME/.config/agents/skills"` |
| 其他兼容 Agent | `./install.sh --dest /path/to/your-agent/skills` |

使用 Kimi Code 时，启动 CLI 并显式加载 skills 父目录：

```bash
kimi --skills-dir "$HOME/.config/agents/skills"
```

安装器追加 `drdebug/` 子目录，由智能体加载其中的 `SKILL.md`，用自己的工具读取请求、编辑文件。Kimi Code 的 [`--skills-dir`](https://github.com/moonshotai/kimi-cli/blob/main/docs/en/customization/skills.md) 接收 **skills 父目录**，并替换用户级／项目级 Skill 自动发现；如需其他自定义 Skill 目录，应一并指定。Codex 与 Claude Code 快捷入口分别选择 `~/.agents/skills/drdebug` 和 `~/.claude/skills/drdebug`。其他兼容 Agent 使用其实际 skills 父目录与加载机制。`--project /path/to/project` 选择项目级安装，`--dry-run` 预览位置，`--force` 更新时先备份。安装后的 runtime 不依赖原 checkout。

**安装仅需 Python 3.10+ 与标准库。** 数值执行还需要已有任务、Linux + 昇腾 NPU、兼容的 CANN/AscendC、Torch/torch_npu、NumPy 与构建工具。选择 Codex、Claude Code、Kimi Code 或其他兼容编码智能体即可；编码智能体 CLI 不是内部依赖，Skill 不启动嵌套模型 worker。模型密钥、权限与 SSH 由你使用的智能体管理。

当前流程：**`doctor → prepare → next → 智能体编辑 → submit → … → verify`**。`next` 返回确定性证据、`request_id`、隔离的 `candidate_dir` 和需要完整读取的 `instructions` 文件。智能体只编辑允许的候选文件，向其外部的 `result_file` 写结果 JSON，包含 `outcome`（`completed` 或 `failed`）、真实 `final_response` 和要求的元数据尾部。`submit --request-id ID --result RESULT_JSON` 验证并推进任务。接纳由引擎决定，智能体完成当前操作不等于数值验证通过。

新 schema-4 工作区上限为 **5 次尝试、86,400 秒总墙钟时间**，包括等待智能体处理的时间与确定性命令执行时间；不伪造模型 turns。旧工作区保留历史证据，原 `run` 命令已退役。完整命令和迁移边界见[安装与首次修复指南](docs/skill-guide.zh-CN.md)。

安装后，可以对智能体说：

> 使用 drdebug 和你当前的模型与工具，检查我的昇腾环境，创建独立工作区，按 next/submit 请求修复这个算子，再独立验证实际被接纳的源码。

[Skill 操作说明](skills/drdebug/SKILL.md) · [运行与任务规范](skills/drdebug/references/runtime.md)

<a id="cumsum原生宿主验证"></a>

### Cumsum：智能体驱动修复验证

[全新安装验证记录](examples/cumsum/native-host-validation.zh-CN.md)覆盖 **Claude Code、Codex 与 Kimi Code**。三者均从原始 **6/10** 基线出发，实际完成修复请求与补丁提交、引擎接纳 **10/10 紧凑集 + 51/51 完整集**，并通过 **51 个完整集用例的逐例新进程独立验证**。记录包含实际 CLI 版本、K3／1M 配置、源码哈希和分开的验收收据；运行在 Ascend910B4，确定性开启。

这些运行使用单独提供的公开修复实现作为只读参考，属于**参考引导验证**，用于核对安装与智能体驱动修复流程，不衡量无参考的独立发现能力。精确接纳源码与[机器记录](examples/cumsum/native-host-validation.json)一并保留。

此前的[固定候选重放与引导修复记录](examples/cumsum/validation.zh-CN.md)保持不变，分别呈现。

## 研究工作

### Don’t Regenerate, Debug

*A Domain-Specific Agent for Repairing Near-Miss Accelerator Kernels* · 2026

[论文摘要](https://arxiv.org/abs/2608.02712) · [全文 PDF](https://arxiv.org/pdf/2608.02712) · [代码与结果](papers/2026-dont-regenerate-debug/artifact/) · [任务与测例](papers/2026-dont-regenerate-debug/dataset/) · [初始 kernel 与 wrapper](papers/2026-dont-regenerate-debug/artifact/inputs/)

网页导览：[论文与研究](https://shenxiu-wu.github.io/DRDebug/#research) · [修复闭环](https://shenxiu-wu.github.io/DRDebug/#method) · [受控实验](https://shenxiu-wu.github.io/DRDebug/#paper-experiments)。

论文在 [NPUKernelBench](https://github.com/weich97/NPUKernelBench/tree/master) 的 **27 个固定近成功算子**上比较两种做法，两组均使用 `Qwen3.8-max-preview`。

CANNBot 是华为面向昇腾 CANN 开发的官方智能体套件。在重新生成（Regenerate）模式下，CANNBot 对每个算子从同一任务规格出发，独立生成三次，任一次通过就计为成功。DRDebug 从 CANNBot 最初生成、可以运行但未通过数值验证的实现出发，对每个算子执行一个可包含多轮修改的修复任务。

| 指标 | CANNBot 重新生成 · 三次独立尝试 | DRDebug（本文方法）· 单个连续修复任务 |
| --- | ---: | ---: |
| 成功算子 | 11 / 27 · 40.7% | **18 / 27 · 66.7%** |
| 每成功产出一个算子的总 token | 397.50M | **28.44M** |

**与 CANNBot 重新生成三次相比，DRDebug 每成功产出一个算子的 token 开销减少了 92.8%。** 统计先汇总全部 token（含失败运行、缓存创建与缓存读取），再除以成功算子数。M 表示百万 token。

[DRDebug 修复结果](papers/2026-dont-regenerate-debug/artifact/results/rq1_rq2_debug_agent_qwen_27.csv) · [CANNBot 重新生成结果](papers/2026-dont-regenerate-debug/artifact/results/rq1_rq2_regenerate_qwen_81.csv) · [Token 汇总](papers/2026-dont-regenerate-debug/artifact/results/token_accounting_summary.json)

## CANNBench 成果

我们将这套修复思路延伸到更广泛的社区评测 CANNBench Season 1，用标准集与隐藏集共同检验正确性。Season 1 已于 2026 年 10 月 15 日封榜。以下成果与论文中的 NPUKernelBench 实验分别报告。

**2026 年 10 月 15 日快照** · Official-Tasks 1.1（任务包 1.1.2）· A3 / Ascend 910C · 标准集 + 隐藏集。

| 范围 | 测试用例通过数 | 通过率 | 按通过用例数排名 |
| --- | ---: | ---: | ---: |
| 全量 53 个算子 | **5,278 / 5,300** | **99.58%** | **第 1** |
| Level 4 · 难度最高的 8 个任务 | **799 / 800** | **99.88%** | **第 1** |

**8 个 Level 4 算子中，7 个通过全部测试。** 另一个算子在其 100 个标准与隐藏测例中仅剩 1 例未通过。

官方聚合名为 **Debug-Agent Claude Code Kimi K3**。表中的**第 1** 指通过用例数在该快照的 170 个公开聚合方案中排名第一；通过率比较仅纳入完整覆盖测试集的方案（全量 15 个、Level 4 为 19 个），我们的聚合方案在这两项通过率上也均排名第一。Season 1 截图按综合得分排序，本项目排名**第 6**。

[Season 1 排行榜截图](website/assets/evidence/cannbench-season-1-a3-2026-10-15.png) · [日期快照与统计口径](website/data/leaderboard-2026-10-15.json) · [交互式结果明细](https://shenxiu-wu.github.io/DRDebug/#results)

## 复现与核验

以下检查仅需 **Python 3.10+ 与标准库**。在仓库根目录运行：

```bash
git clone https://github.com/Shenxiu-WU/DRDebug.git
cd DRDebug
python3 -B tools/reproduce_paper.py
python3 -B papers/2026-dont-regenerate-debug/dataset/verify_dataset.py
python3 -B tools/verify_paper_inputs.py
```

- **论文表格**：核对冻结包，在临时副本中重算统计，输出到 `reproduced/tables.md`、`summary.json` 及相关分析文件。再次运行时，使用 `--output PATH` 指定新目录。
- **初始候选源码**：按历史哈希核对 27 个任务的 289 个原始文件，包括 181 个 kernel 文件；只检查语法与测例，不执行任务代码。
- **任务数据**：按照冻结清单核对 27 个参考实现、347 条精简和 1,134 条完整输入测例规格；此检查读取文件，不执行算子。

<details>
<summary>公开材料范围与执行条件</summary>

公开材料支持 CPU 统计复现、方法源码阅读与任务数据核验，并已补齐 27 个逐字节核验的初始候选任务与历史算子参考案例。真实数值重跑仍需兼容运行环境，提出新补丁时，沿用你使用的智能体的模型与工具，详见论文包的[已知限制](papers/2026-dont-regenerate-debug/artifact/KNOWN_LIMITATIONS.md)。

独立的[测例补充包](papers/2026-dont-regenerate-debug/dataset/README.md)提供参考实现与输入规格；81 份参考/测例文件均已恢复为与历史冻结哈希一致的原始字节，来源与依赖记录一并提供。运行参考实现可能需要 PyTorch、`torch_npu` 与兼容的昇腾硬件。

</details>

<details>
<summary>运行精度示例或本地预览网站</summary>

在 CPU 上分别复现首图代码对比所对应的 Masked Softmax 失败输入：

```bash
python3 -B website/examples/attention-repair-demo.py
```

[网页交互示例](https://shenxiu-wu.github.io/DRDebug/#hero-title)用**八个主题、九组构造输入**展示索引、掩码、归约与浮点计算中的问题。默认显示正确代码，点击主题展开对应的缺陷行与补丁，再点同一主题即可复原。每组输入只引入一种缺陷；脚本将九组修复后的输出逐一与独立参考比对。这是教学用 CPU 示例，不是修复成功率统计或 NPU 验收记录；真实算子的接纳仍需完整设备验证。

本地预览支持中英双语和深浅主题的项目网站：

```bash
python3 -m http.server 8000 --directory website
```

打开 <http://localhost:8000>。网站直接在 [`website/`](website/README.md) 中维护。

</details>

## 仓库导航

| 路径 | 内容 |
| --- | --- |
| [`papers/2026-dont-regenerate-debug/artifact/`](papers/2026-dont-regenerate-debug/artifact/) | 冻结的方法源码、实验记录与分析脚本 |
| [`papers/2026-dont-regenerate-debug/dataset/`](papers/2026-dont-regenerate-debug/dataset/) | 参考实现、输入测例、来源记录与校验工具 |
| [`skills/drdebug/`](skills/drdebug/) | 可安装 Skill、便携启动器与任务规范 |
| [`examples/cumsum/`](examples/cumsum/) | 已修复候选精度重放与独立的实时修复教程 |
| [`tools/`](tools/) | CPU 统计复现入口 |
| [`website/`](website/) | 项目网站与带日期的 CANNBench 快照 |

每篇论文独立存放在 `papers/` 下。论文已发布版本保留各自的标签，补充源码在归档的公开变更记录中说明；网站与 Skill 在仓库中同步维护。

## 作者与联系

<p align="center">
  <a href="https://www.cityu.edu.hk/" title="香港城市大学"><img src="assets/readme/affiliations/cityuhk.svg" alt="香港城市大学 — 学校主页" width="190"></a>
  <a href="https://optima.cs.cityu.edu.hk/" title="Optima Group"><img src="assets/readme/affiliations/optima-group.svg" alt="Optima Group — 课题组主页" width="190"></a>
  <a href="https://gitcode.com/cann" title="华为 · CANN 社区"><img src="assets/readme/affiliations/huawei.svg" alt="华为 — CANN 社区" width="190"></a>
</p>

<br>

<table align="center">
  <thead>
    <tr>
      <th>作者</th>
      <th>机构</th>
      <th>邮箱</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Yansong Sun</strong>（共同第一作者）</td>
      <td>香港城市大学</td>
      <td><a href="mailto:yansonsun3-c@my.cityu.edu.hk">yansonsun3-c@my.cityu.edu.hk</a></td>
    </tr>
    <tr>
      <td><strong>Shenxiu Wu</strong>（共同第一作者）</td>
      <td>香港城市大学</td>
      <td><a href="mailto:shenxiu.wu@my.cityu.edu.hk">shenxiu.wu@my.cityu.edu.hk</a></td>
    </tr>
    <tr>
      <td><strong>Zhichao Lu</strong>（通讯作者）</td>
      <td>香港城市大学</td>
      <td><a href="mailto:zhichao.lu@cityu.edu.hk">zhichao.lu@cityu.edu.hk</a></td>
    </tr>
    <tr>
      <td><strong>Qingfu Zhang</strong>（通讯作者）</td>
      <td>香港城市大学</td>
      <td><a href="mailto:qingfu.zhang@cityu.edu.hk">qingfu.zhang@cityu.edu.hk</a></td>
    </tr>
  </tbody>
</table>

## 引用

```bibtex
@misc{sun2026dontregeneratedebug,
  title={Don't Regenerate, Debug: A Domain-Specific Agent for Repairing Near-Miss Accelerator Kernels},
  author={Yansong Sun and Shenxiu Wu and Siyuan Chen and Runlin Hou and Junhao Qiu and Junming Cao and Shudi Shao and Zhichao Lu and Qingfu Zhang},
  year={2026},
  eprint={2608.02712},
  archivePrefix={arXiv},
  primaryClass={cs.SE},
  url={https://arxiv.org/abs/2608.02712}
}
```

## 许可证

项目自有代码和网页资产使用 [MIT 许可证](LICENSE)。第三方代码、评测材料与论文图片保留各自的署名和许可条款，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 及各论文包中的许可说明。
