<p align="center">
  <a href="https://shenxiu-wu.github.io/DRDebug/#hero-title">
    <picture>
      <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/readme/hero-dark-static.svg?v=explained-comparison-20261019">
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/hero-light-static.svg?v=explained-comparison-20261019">
      <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.svg?v=explained-comparison-20261019">
      <img src="assets/readme/hero-light.svg?v=explained-comparison-20261019" alt="DRDebug: Don’t Regenerate, Debug. Two complete Masked Softmax pseudocode blocks compare independent failure patterns with the correct implementation. Six numbered arrows, corresponding corrections and cause-and-effect notes highlight together in sequence: row stride, masks and padding, masked maximum, exponential stabilization, reduction axis and FP32 accumulation. Cross-tile normalization is shown separately. This composite illustration is not one recorded repair run." width="100%">
    </picture>
  </a>
</p>

<p align="center"><strong>Don't Regenerate, Debug: A Domain-Specific Agent for Repairing Near-Miss Accelerator Kernels</strong></p>

<p align="center">Follow six correction sites with explanations of their causes and effects; each defect is evaluated separately. <a href="https://shenxiu-wu.github.io/DRDebug/#hero-title">Explore the inputs and evidence ↗</a> · <a href="assets/readme/hero-light-static.svg">Static overview</a></p>

<p align="center">
  <a href="https://shenxiu-wu.github.io/DRDebug/"><img src="https://img.shields.io/badge/Website-DRDebug-6a50a8?style=flat-square" alt="Project website"></a>
  <a href="#install-the-skill"><img src="https://img.shields.io/badge/Skill-Coding_Agents-6a50a8?style=flat-square" alt="Install the DRDebug skill"></a>
  <a href="https://arxiv.org/abs/2608.02712"><img src="https://img.shields.io/badge/arXiv-2608.02712-9b5769?style=flat-square" alt="Paper on arXiv"></a>
  <a href="papers/2026-dont-regenerate-debug/artifact/"><img src="https://img.shields.io/badge/Artifact-Frozen-586c88?style=flat-square" alt="Frozen paper artifact"></a>
  <a href="papers/2026-dont-regenerate-debug/dataset/"><img src="https://img.shields.io/badge/Dataset-27_tasks-5c7e68?style=flat-square" alt="27 paper tasks and input cases"></a>
</p>

<p align="center">
<strong>Yansong Sun</strong><sup>1,*</sup> · <strong>Shenxiu Wu</strong><sup>1,*</sup> · <strong>Siyuan Chen</strong><sup>1</sup> · <strong>Runlin Hou</strong><sup>1</sup> · <strong>Junhao Qiu</strong><sup>1</sup><br>
<strong>Junming Cao</strong><sup>2</sup> · <strong>Shudi Shao</strong><sup>2</sup> · <strong>Zhichao Lu</strong><sup>1,†</sup> · <strong>Qingfu Zhang</strong><sup>1,†</sup>
</p>

<p align="center">
<sup>1</sup> Department of Computer Science, City University of Hong Kong<br>
<sup>2</sup> Application Software Engineering Lab, Huawei Technologies Ltd.
</p>

<p align="center"><sup>*</sup> Equal contribution · <sup>†</sup> Corresponding authors</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> &nbsp; | &nbsp;
  <a href="#install-the-skill">Install</a> · <a href="#how-it-works">Method</a> · <a href="#research">Research</a> · <a href="#cannbench-results">CANNBench</a> · <a href="#reproduce">Reproduce</a>
</p>

DRDebug starts with a kernel that nearly works. It uses failure evidence to repair the existing implementation, with deterministic validation deciding whether a change is accepted. This repository brings together the papers, released artifacts and public results of the DRDebug research series.

| Start here | What you will find |
| --- | --- |
| [Project website](https://shenxiu-wu.github.io/DRDebug/) | An illustrated repair example, system overview and interactive results |
| [Install the skill](#install-the-skill) | A deterministic repair loop driven by your existing coding agent |
| [Paper and method](#research) | The precision-repair study, frozen source and experiment records |
| [Try Cumsum](examples/cumsum/README.md) | Saved replay or reference-guided repair with your agent; historical receipts are separate |
| [Reproduce and inspect](#reproduce) | CPU table reproduction and verification of the paper’s task data |

## How it works

The **large language model proposes a targeted patch**. The **deterministic engine** reproduces failures, gathers diagnostic evidence and checks the result against the reference. Checkpoints and bounded repair attempts preserve progress throughout the loop.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/repair-loop-dark.svg?v=role-colors-20261020">
    <img src="assets/readme/repair-loop.svg?v=role-colors-20261020" alt="Near-miss kernel → reproduce → diagnose → patch → validate → accepted repair. Failed validation returns to diagnosis. The engine owns evidence and validation; the large language model proposes patches." width="100%">
  </picture>
</p>

Acceptance requires full numerical testing and an integrity check. Explore the [released method source](papers/2026-dont-regenerate-debug/artifact/code/debug_agent_v5/README_RELEASE.md) or the [paper’s detailed architecture](website/assets/research/architecture-overview.svg).

## Install the skill

**Keep your current model and tools. Let the DRDebug engine validate the repair.** [`drdebug`](skills/drdebug/SKILL.md) brings evidence collection, full validation, checkpoints/rollback and a public precision-knowledge seed into an existing agent workflow. It includes ten historical reference examples (seven with AscendC kernels).

```bash
git clone https://github.com/Shenxiu-WU/DRDebug.git
cd DRDebug
```

Choose your coding agent:

| Coding agent | Install command |
| --- | --- |
| Codex | `./install.sh --codex` |
| Claude Code | `./install.sh --claude` |
| Kimi Code | `./install.sh --dest "$HOME/.config/agents/skills"` |
| Other compatible agent | `./install.sh --dest /path/to/your-agent/skills` |

For Kimi Code, explicitly load the skills parent when starting the CLI:

```bash
kimi --skills-dir "$HOME/.config/agents/skills"
```

The installer appends `drdebug/`; the agent loads that directory's `SKILL.md`, reads requests and edits files with its own tools. Kimi Code's [`--skills-dir`](https://github.com/moonshotai/kimi-cli/blob/main/docs/en/customization/skills.md) takes the **parent directory** and replaces user/project skill discovery, so include any other custom skill roots you need. Codex and Claude Code shortcuts select `~/.agents/skills/drdebug` and `~/.claude/skills/drdebug`. For another compatible agent, use its actual skills parent and loading mechanism. `--project /path/to/project` selects a project install, `--dry-run` previews the destination, and `--force` updates with a backup. The installed runtime is independent of the checkout.

**Installation needs Python 3.10+ and its standard library.** Numerical execution additionally needs an existing task, Linux + Ascend NPU, compatible CANN/AscendC, Torch/torch_npu, NumPy and build tools. Choose Codex, Claude Code, Kimi Code or another compatible coding agent. No coding-agent CLI is an internal dependency; the Skill does not launch a nested model worker. Model credentials, permissions and any SSH access stay with your agent.

Current workflow: **`doctor → prepare → next → agent edit → submit → … → verify`**. `next` returns deterministic evidence, a `request_id`, isolated `candidate_dir` and an `instructions` file to read in full. The agent edits only the allowed candidate files, then writes the returned `result_file` outside them with `outcome` (`completed` or `failed`) and its actual `final_response`, including the required metadata footer. `submit --request-id ID --result RESULT_JSON` validates and advances the task. The engine decides acceptance; an agent completing its work is not a numerical pass.

Fresh schema-4 workspaces allow **5 attempts and 86,400 seconds total wall time**, including time spent waiting for the agent and running deterministic commands. They do not fabricate model turns. Legacy workspaces keep historical evidence; the old `run` command is retired. Use the [installation & first repair guide](docs/skill-guide.md) for complete commands and migration boundaries.

After installing, ask your agent:

> Use drdebug with your current model and tools. Check my Ascend environment, prepare a separate workspace, follow next/submit requests to repair this kernel, and independently verify the actual accepted source.

[Skill instructions](skills/drdebug/SKILL.md) · [Runtime and task contract](skills/drdebug/references/runtime.md)

<a id="cumsum-native-host-validation"></a>

### Cumsum: agent-driven repair validation

The [fresh-install validation record](examples/cumsum/native-host-validation.md) covers **Claude Code, Codex and Kimi Code**. Each starts at the original **6/10** baseline, completes a real repair request and patch submission, reaches engine acceptance at **10/10 compact + 51/51 full**, and passes independent verification of **51 fresh full-case processes**. The record includes actual CLI versions, K3 / 1M configuration, source hashes and separate verification receipts on Ascend910B4 with determinism on.

These are **reference-guided** runs using the published repaired implementation as a separate read-only example. They validate installation and the agent-driven repair workflow; they do not measure unaided rediscovery. Exact captured source is retained alongside the [machine-readable record](examples/cumsum/native-host-validation.json).

The earlier [saved-replay and guided-repair records](examples/cumsum/validation.md) remain unchanged and are reported separately.

## Research

### Don’t Regenerate, Debug

*A Domain-Specific Agent for Repairing Near-Miss Accelerator Kernels* · 2026

[Read the paper](https://arxiv.org/abs/2608.02712) · [PDF](https://arxiv.org/pdf/2608.02712) · [Code & results](papers/2026-dont-regenerate-debug/artifact/) · [Tasks & cases](papers/2026-dont-regenerate-debug/dataset/) · [Initial kernels & wrappers](papers/2026-dont-regenerate-debug/artifact/inputs/)

Website guide: [Paper & research](https://shenxiu-wu.github.io/DRDebug/#research) · [Repair loop](https://shenxiu-wu.github.io/DRDebug/#method) · [Controlled experiments](https://shenxiu-wu.github.io/DRDebug/#paper-experiments).

The study compares two approaches on **27 frozen near-miss operators** from [NPUKernelBench](https://github.com/weich97/NPUKernelBench/tree/master). Both use `Qwen3.8-max-preview`.

CANNBot is Huawei’s official agent suite for CANN development on Ascend. In Regenerate mode, CANNBot makes three independent attempts per operator, each starting from the same specification. An operator counts as successful if any attempt passes. DRDebug starts from CANNBot’s original implementation, which ran but failed numerical validation. It carries out one repair task per operator, which can include several rounds of edits.

| Measure | CANNBot Regenerate · three independent trials | DRDebug (our method) · one continuous repair task |
| --- | ---: | ---: |
| Successful operators | 11 / 27 · 40.7% | **18 / 27 · 66.7%** |
| Total tokens per successful operator | 397.50M | **28.44M** |

**DRDebug used 92.8% fewer tokens per successful operator than CANNBot’s three regeneration trials.** The calculation sums all tokens, including unsuccessful runs, cache creation and cache reads, then divides by the number of successful operators. M means million tokens.

[DRDebug repair outcomes](papers/2026-dont-regenerate-debug/artifact/results/rq1_rq2_debug_agent_qwen_27.csv) · [CANNBot regeneration outcomes](papers/2026-dont-regenerate-debug/artifact/results/rq1_rq2_regenerate_qwen_81.csv) · [Token accounting](papers/2026-dont-regenerate-debug/artifact/results/token_accounting_summary.json)

## CANNBench results

The repair approach also carries forward to CANNBench Season 1, a broader community benchmark with standard and hidden tests. Season 1 closed on 15 October 2026. These results are reported separately from the paper’s NPUKernelBench experiment.

**Snapshot: 15 October 2026** · Official-Tasks 1.1 (package 1.1.2) · A3 / Ascend 910C · standard + hidden tests.

| Scope | Test cases passed | Pass rate | Rank by passed cases |
| --- | ---: | ---: | ---: |
| All 53 operators | **5,278 / 5,300** | **99.58%** | **#1** |
| Level 4 · eight hardest tasks | **799 / 800** | **99.88%** | **#1** |

**Seven of the eight Level 4 operators pass every test.** The remaining operator has one failing case across its 100 standard and hidden tests.

The official aggregate is **Debug-Agent Claude Code Kimi K3**. The table’s **#1** ranks are by passed cases among 170 public aggregates in this snapshot. Pass-rate comparisons use complete test coverage (15 solutions overall; 19 at Level 4); the aggregate also ranks first in both. The Season 1 screenshot is sorted by composite score, where our aggregate ranks **sixth**.

[Season 1 leaderboard screenshot](website/assets/evidence/cannbench-season-1-a3-2026-10-15.png) · [Dated data & scope](website/data/leaderboard-2026-10-15.json) · [Interactive breakdown](https://shenxiu-wu.github.io/DRDebug/#results)

## Reproduce

**Python 3.10+ · standard library only** for the checks below. Run from the repository root:

```bash
git clone https://github.com/Shenxiu-WU/DRDebug.git
cd DRDebug
python3 -B tools/reproduce_paper.py
python3 -B papers/2026-dont-regenerate-debug/dataset/verify_dataset.py
python3 -B tools/verify_paper_inputs.py
```

- **Paper tables:** validates the frozen artifact and recomputes statistics in a temporary copy. Outputs are saved to `reproduced/tables.md`, `summary.json` and the accompanying analysis files. For another run, choose a fresh directory with `--output PATH`.
- **Initial candidate sources:** verifies all 289 original files across 27 tasks against historical hashes, including 181 kernel files; checks syntax and cases without importing task code.
- **Task data:** verifies 27 reference implementations, 347 compact and 1,134 full input-case specifications against the frozen manifests. This check reads the files without executing the operators.

<details>
<summary>Release contents and execution requirements</summary>

The public release supports CPU statistical reproduction, method-source inspection and task-data verification, and now includes 27 byte-verified initial candidate projects plus historical reference examples. Numerical re-execution still requires a compatible runtime. New repairs use your coding agent's existing model and tools; see the artifact’s [known limitations](papers/2026-dont-regenerate-debug/artifact/KNOWN_LIMITATIONS.md).

The separate [dataset companion](papers/2026-dont-regenerate-debug/dataset/README.md) supplies reference code and input specifications. All 81 reference/case files now match their historical frozen byte hashes, with provenance and dependency records. Executing references may require PyTorch, `torch_npu` and compatible Ascend hardware.

</details>

<details>
<summary>Run the precision illustration or preview the website</summary>

Reproduce the independent Masked Softmax failure inputs behind the banner’s code comparison on a CPU:

```bash
python3 -B website/examples/attention-repair-demo.py
```

The [interactive illustration](https://shenxiu-wu.github.io/DRDebug/#hero-title) covers **eight themes and nine constructed inputs** across indexing, masking, reductions and floating-point computation. It starts with correct code; selecting a theme expands the defective line and its patch, and selecting it again restores the correct implementation. Each input introduces only one defect. The script checks all nine repaired outputs against an independent reference. This is an educational CPU illustration, not a repair-success-rate measurement or an NPU validation record; real kernel acceptance requires full device validation.

Preview the bilingual website, with light and dark themes:

```bash
python3 -m http.server 8000 --directory website
```

Open <http://localhost:8000>. Website source is maintained directly in [`website/`](website/README.md).

</details>

## Repository guide

| Path | Contents |
| --- | --- |
| [`papers/2026-dont-regenerate-debug/artifact/`](papers/2026-dont-regenerate-debug/artifact/) | Frozen method code, experiment records and analysis scripts |
| [`papers/2026-dont-regenerate-debug/dataset/`](papers/2026-dont-regenerate-debug/dataset/) | Reference implementations, input cases, provenance and verification |
| [`skills/drdebug/`](skills/drdebug/) | Installable skill, portable launcher and task contract |
| [`examples/cumsum/`](examples/cumsum/) | Saved-candidate precision replay and a separate live repair walkthrough |
| [`tools/`](tools/) | CPU reproduction entry point |
| [`website/`](website/) | The project website and dated CANNBench snapshot |

Each paper has its own directory under `papers/`. Published paper versions retain their release tags. Restored source materials are documented in the artifact’s public release changes; website and skill updates are maintained alongside them.

## Authors & contact

<p align="center">
  <a href="https://www.cityu.edu.hk/" title="City University of Hong Kong"><img src="assets/readme/affiliations/cityuhk.svg" alt="City University of Hong Kong — university homepage" width="190"></a>
  <a href="https://optima.cs.cityu.edu.hk/" title="Optima Group"><img src="assets/readme/affiliations/optima-group.svg" alt="Optima Group — research group homepage" width="190"></a>
  <a href="https://gitcode.com/cann" title="Huawei · CANN community"><img src="assets/readme/affiliations/huawei.svg" alt="Huawei — CANN community" width="190"></a>
</p>

<br>

<table align="center">
  <thead>
    <tr>
      <th>Author</th>
      <th>Affiliation</th>
      <th>Email</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Yansong Sun</strong> (Co-first author)</td>
      <td>City University of Hong Kong</td>
      <td><a href="mailto:yansonsun3-c@my.cityu.edu.hk">yansonsun3-c@my.cityu.edu.hk</a></td>
    </tr>
    <tr>
      <td><strong>Shenxiu Wu</strong> (Co-first author)</td>
      <td>City University of Hong Kong</td>
      <td><a href="mailto:shenxiu.wu@my.cityu.edu.hk">shenxiu.wu@my.cityu.edu.hk</a></td>
    </tr>
    <tr>
      <td><strong>Zhichao Lu</strong> (Corresponding author)</td>
      <td>City University of Hong Kong</td>
      <td><a href="mailto:zhichao.lu@cityu.edu.hk">zhichao.lu@cityu.edu.hk</a></td>
    </tr>
    <tr>
      <td><strong>Qingfu Zhang</strong> (Corresponding author)</td>
      <td>City University of Hong Kong</td>
      <td><a href="mailto:qingfu.zhang@cityu.edu.hk">qingfu.zhang@cityu.edu.hk</a></td>
    </tr>
  </tbody>
</table>

## Citation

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

## License

Project-authored code and website assets use the [MIT license](LICENSE). Third-party code, benchmark materials and paper figures retain their own attribution and licensing terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and each artifact’s notices.
