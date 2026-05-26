# Multi-Agent QE Pipeline

这个新项目把原来分散在多个脚本里的流程整合成了一个统一入口，旧代码保持不动，新代码全部放在 `qe_pipeline/` 和 [run_qe_pipeline.py](${PROJECT_ROOT}/agent/src/run_qe_pipeline.py)。

## 设计思路

按你给的系统图，主流程现在是：

1. 一级 5 个 Agent 先跑。
2. 对一级 Agent 里 `factual/term/loanword` 的 `<unsure>` 项做字典搜索。
3. `no hit` 直接进入 advanced 分支。
4. `hit` 之后先过 filter。
5. filter 判定 `useful` 的项交给 queryless judger。
6. judger 若 `RESOLVED_KEEP/RESOLVED_DROP`，直接解决；若 `NEED_LLM_QUERY` 或连续 3 次解析失败，则交给 advanced 分支。
7. 最终 aggregator 不再额外调用 LLM，而是用 direct aggregator 直接合并：
   - 一级 Agent 的 sure spans
   - queryless / advanced 最终判定为 `RESOLVED_KEEP` 的 unsure spans

## 断点续跑

输出目录会同时生成几类文件：

- 主结果：`output_*.jsonl`
- 增量断点日志：`output_*.checkpoint.jsonl`
- 轨迹：`output_*.trace.jsonl`
- 当前阶段状态：`output_*.state.json`
- 汇总指标：`output_*.metrics.json`

恢复时会优先读取最新 checkpoint，因此即使中途打断，也能从最近一次已落盘状态继续。

`RESUME=true` 表示从现有 `output_*.jsonl` 和 `output_*.checkpoint.jsonl` 继续跑；`RESUME=false` 会先删除本次 run 对应的 `output/checkpoint/trace/state/metrics` 文件，再从头开始。

`output_*.state.json` 会明确记录当前有多少样本停在：

- `pending_primary`
- `pending_search`
- `pending_judger`
- `pending_api`
- `invalid_primary`
- `final`

## 解析重试策略

- 一级 Agent：最多 3 次解析重试，仍失败则该 agent 记为 invalid。
- Filter：最多 3 次解析重试，仍失败则保守路由到 advanced。
- Queryless Judger：最多 3 次解析重试，仍失败则路由到 advanced。
- Advanced LLM：已经接到 DashScope OpenAI 兼容 Batch API 下的 `qwen3.5-plus`，只需要补 API Key。

### `--ignore_attempt_count`

这个参数只会在“整个数据集已经完成过一轮非 Advanced LLM 的本地流程”之后生效。

- 如果当前还有样本停在 `pending_primary/pending_search/pending_judger`，这个参数会被忽略。
- 如果当前本地流程已经全部收敛到 `final/pending_api/invalid_primary`，加上 `--ignore_attempt_count` 后，会把 `invalid_primary` 样本里失败的一级 Agent 再额外开放 3 次解析重试预算。
- 不加这个参数时，已经用完重试预算的 `invalid_primary` 样本会保持原样，不会被重新跑。

每个一级 Agent 现在都会额外保存 `max_attempt_count`，所以即使“解锁额外 3 次重试”这一步中途被打断，resume 之后也不会重复发预算。

## API 模式

入口支持三种模式：

- `--no_api`
  只跑本地 vLLM + Ray 阶段；需要 advanced LLM 的项会停在 `pending_api`。
- `--only_api`
  不再跑本地阶段，只继续 advanced LLM。
- `--include_api`
  本地阶段和 advanced LLM 一起跑。

Advanced client 现在默认使用 DashScope OpenAI 兼容 Batch API：

- `ADVANCED_API_STYLE=chat_completions`
- `ADVANCED_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`
- `ADVANCED_MODEL_NAME=qwen3.5-plus`
- `ADVANCED_BATCH_ENDPOINT=/v1/chat/completions`
- `ADVANCED_BATCH_COMPLETION_WINDOW=24h`

你只需要在 [run_qe_pipeline.sh](${PROJECT_ROOT}/agent/src/run_qe_pipeline.sh) 里填写 `ADVANCED_API_KEY`，或者在启动时用环境变量覆盖这些值：

- `ADVANCED_API_STYLE`
- `ADVANCED_BASE_URL`
- `ADVANCED_API_KEY`
- `ADVANCED_MODEL_NAME`
- `ADVANCED_SYSTEM_PROMPT`
- `ADVANCED_REASONING_EFFORT`
- `ADVANCED_VERBOSITY`
- `ADVANCED_BATCH_ENDPOINT`
- `ADVANCED_BATCH_COMPLETION_WINDOW`
- `ADVANCED_BATCH_POLL_INTERVAL_SEC`
- `ADVANCED_BATCH_MAX_WAIT_SEC`
- `ADVANCED_BATCH_MAX_REQUESTS`

Batch API 的本地状态和请求/结果文件会写在主输出旁边：

- `output_*.advanced_batch_state.json`
- `output_*.advanced_batch_input.jsonl`
- `output_*.advanced_batch_output.jsonl`
- `output_*.advanced_batch_error.jsonl`

参考的阿里云官方文档：

- [Batch 推理接口总览](https://help.aliyun.com/zh/model-studio/batch-inference)
- [OpenAI 兼容 Batch 接口](https://help.aliyun.com/zh/model-studio/batch-interfaces-compatible-with-openai)
- [OpenAI 兼容 Batch 文件输入格式](https://help.aliyun.com/zh/model-studio/openai-compatible-batch-file-input/)

Python 侧仍然兼容原来的 `QE_ADVANCED_*` 环境变量和 `--advanced_*` 命令行参数。

## 主要文件

- [constants.py](${PROJECT_ROOT}/agent/src/qe_pipeline/constants.py)：常量、角色定义、默认路径
- [common.py](${PROJECT_ROOT}/agent/src/qe_pipeline/common.py)：I/O、路径派生、JSONL 工具
- [parsers.py](${PROJECT_ROOT}/agent/src/qe_pipeline/parsers.py)：一级 Agent / filter / queryless / advanced 的解析逻辑
- [lookup.py](${PROJECT_ROOT}/agent/src/qe_pipeline/lookup.py)：字典检索包装
- [inference.py](${PROJECT_ROOT}/agent/src/qe_pipeline/inference.py)：vLLM + Ray 多卡推理后端
- [workspace.py](${PROJECT_ROOT}/agent/src/qe_pipeline/workspace.py)：样本状态机、断点续跑、finalization、metrics
- [advanced_api.py](${PROJECT_ROOT}/agent/src/qe_pipeline/advanced_api.py)：advanced client 占位与调用逻辑
- [advanced_batch_api.py](${PROJECT_ROOT}/agent/src/qe_pipeline/advanced_batch_api.py)：Batch API 的提交、轮询、下载与断点恢复
- [pipeline.py](${PROJECT_ROOT}/agent/src/qe_pipeline/pipeline.py)：统一总流程
- [run_qe_pipeline.py](${PROJECT_ROOT}/agent/src/run_qe_pipeline.py)：CLI 入口
- [run_qe_pipeline.sh](${PROJECT_ROOT}/agent/src/run_qe_pipeline.sh)：4 卡直接启动脚本

## 直接运行

默认就是全量运行，所以如果你不显式写 `RUN_SCALE`，等价于 `RUN_SCALE=full`。

烟测：

```bash
cd ${PROJECT_ROOT}/agent/src
API_MODE=no_api RUN_SCALE=smoke bash run_qe_pipeline.sh
```

烟测输出会写到 `output_*.smoke.jsonl` 这一套独立文件，不会覆盖全量 `output_*.jsonl`。

全量离线跑：

```bash
cd ${PROJECT_ROOT}/agent/src
API_MODE=no_api RUN_SCALE=full bash run_qe_pipeline.sh
```

以后补完 advanced client 后，在线续跑：

```bash
cd ${PROJECT_ROOT}/agent/src
API_MODE=only_api RUN_SCALE=full bash run_qe_pipeline.sh
```

如果首轮本地流程已经完整跑完，想把 `invalid_primary` 样本再额外重试 3 次：

```bash
cd ${PROJECT_ROOT}/agent/src
IGNORE_ATTEMPT_COUNT=true API_MODE=no_api RUN_SCALE=full bash run_qe_pipeline.sh
```
