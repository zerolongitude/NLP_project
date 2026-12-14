# 第三阶段到交报告 · GPU 操作指南

当前实验研究同一个模型在证明与寻找反例之间怎样分配调用预算。先在服务器上跑 05、12、09、15 四道题，检查程序、提示词和计费方式，再扩大规模。前两轮的手动数据只用于检查程序，不能与新模型的运行合并统计。

## 1. 登录学校服务器

把压缩包上传到你的工作目录，解压后进入含有 `pilot.py` 和 `auto_pilot.py` 的目录。已经从 GitHub 克隆前两阶段的同学，也可以只把新增的 `auto_pilot.py` 和本指南放进 `NLP-start/`。此版本按 Linux 单张 NVIDIA GPU 设计。若使用 Slurm、容器或学校平台，先按学校规定获取 GPU 计算节点，在该节点的终端运行。避免在登录节点加载模型。

```bash
unzip NLP-GPU.zip
cd NLP-GPU
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
python --version
python -m pip show vllm
python pilot.py --test
python replay.py
python auto_pilot.py plan
```

若系统只有 python3，先用 python3 执行以上 Python 命令。后三条无需下载模型或图形界面。应看到 24 题自检通过、16 条历史记录重新验证、4 个题号和 12 次调用计划。没有 GPU 或看不到分配的显卡时，先确认是否已进入计算节点。

## 2. 准备环境和模型

优先用学校已经配好的 vLLM 环境。如果需新建环境，可用下面的命令。示例假设有 Python 3.11、venv 和网络。具体的 CUDA 与驱动兼容情况以服务器为准。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U uv
uv pip install vllm --torch-backend=auto
python -c "import torch,vllm; print(torch.__version__, vllm.__version__, torch.cuda.is_available())"
```

最后一项应为 True。下次登录需重新激活环境。默认模型为 Qwen/Qwen3-4B-Instruct-2507，首次运行从 Hugging Face 获取权重。若服务器不能联网，请优先使用学校预存的同款完整模型目录，在每条 run 命令末尾加 `--model /实际的模型目录`。不要把本地权重上传到 Git。若是另一款模型，确认其支持 chat 模板，记录确切版本，重新做开发集检查。

参考 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)、[vLLM 安装指南](https://docs.vllm.ai/en/latest/getting_started/quickstart/) 和 [LLM.chat 接口](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/llm/)。环境版本和显存尚未在你的服务器验证。

## 3. 只跑四题

```bash
python auto_pilot.py run
python auto_pilot.py report
```

默认使用单张 GPU、显存使用比例 0.85、最大上下文 4096、贪心解码、每个方向最多一次。先做一次不计分的预热，再独立收集 4 次 ROUTE 和 8 次证据生成。预热不属于任何题目。模型看不到真实标签和参考答案。

在 `runs/pilot4-k1/` 查看以下文件。

| 文件 | 应检查什么 |
| --- | --- |
| config.json | 模型版本或本地目录指纹、GPU、软件版本、解码设置和代码哈希 |
| attempts.jsonl | 每次请求的消息、原始回复、检查反馈、输入输出 token 和调用耗时 |
| summary.json | 记录数、路由正确数、格式错误、截断数、按预算统计的结果 |

验收时确认 `logged_calls` 为 12，四题各有 ROUTE、P、D。检查 `truncated`、`bad_routes` 和 `categories`，并抽看一条证明和一张反例表。UNKNOWN 表示没有构造出证据。模型不需要复现手动试跑的分数。若只产生代码围栏、解释文字或多次截断，先检查模型模板、提示词和输出上限。

同一条命令可续跑，已完成的回答不会被重新请求。修改模型、题目、参数或代码时加新名称，例如 `--name pilot4_v2`，查看时用 `python auto_pilot.py report --name pilot4_v2`。同名实验只开一个进程。若首次启动显存不足，先看空闲显存、是否分配了正确的 GPU，再考虑更小的模型。单纯降低显存占比可能反而无法装下权重。

## 4. 跑 24 题预实验

```bash
python auto_pilot.py run --size 24 --k 1
python auto_pilot.py report --size 24 --k 1
```

这轮预期 72 次正式请求。先看 `first_attempt.P` 在 12 道真题中通过几道，`first_attempt.D` 在 12 道假题中通过几道。再看所有 24 题的 `correct_routes`。将格式错误与合法 JSON 但证据有错分开。若某方向一次都不成功，先检查该方向的题目和提示词。若两个方向在适用题上都几乎全对，增加非平凡样本再决定是否研究重试。

若要试局部反馈，用新一轮独立采集。它不会复用前一轮的 72 条回答。

```bash
python auto_pilot.py run --size 24 --k 2
python auto_pilot.py report --size 24 --k 2
```

每个分支最多 2 次，总计至多 120 次正式请求。成功分支提前停止。重试只包含该方向上一次回答和检查器反馈。两条分支互相隔离。当前提示词为英文，检查器的具体反馈沿用原程序的中文。若要声称反馈有效，需另外做同样次数、无具体反馈的对照，并避免完全相同的贪心请求产生重复回答。

## 5. 读懂比较表

B 是每题允许的总模型调用数，包括选方向。各策略只使用同一批已经记录的独立轨迹。每次得到有效证据就停止。表中各项是这批题的总和。

| 列或策略 | 含义 |
| --- | --- |
| P / D | 先连续做最多 k 次指定方向，失败再切换 |
| PD / DP | 从 P 或 D 开始，每次失败后交替 |
| route | 花一次调用选首方向，按该方向优先的规则继续。选择格式错误则停止并记为失败 |
| random_expected | 在 P 优先与 D 优先之间等概率随机选择的期望，结果可以是小数 |
| solved / calls | 已解题数和策略使用的总调用数 |
| input / output | 策略消耗的输入与生成 token 总数，已含路由和失败尝试 |
| sum_seconds | 记录的逐条调用耗时之和，排除模型加载、预热和检查器，不是重新实测的整轮延迟 |

k=1 时 P 和 PD 相同，D 和 DP 相同。B=1 时 route 只能选择，还不能输出证据，主比较应看 B=2。B=3 时 route 可以走完两个方向，固定策略至多用两次。k=2 时重点比较 B=2、3、4。正确方向判断不保证证据有效。报告结果时先看成功率，再在成功率接近的策略中比较成本。除非另外实现 token 截断，不把本实验写成“固定 token 预算”。不同调用的前缀缓存和执行顺序可能影响耗时，时间只作辅助。

## 6. 正式实验与报告

以下属于后续研究设计，脚本目前只支持 4 题与 24 题。建议从第一轮表现决定是否扩展。

1. 构造约 100 对新题。每对共享前提和左式，真假各一。真题保留可复核的改写链。假题枚举 16 张二元素运算表，保留明确反例。无证据的候选丢弃，不凭超时标注。记录可用左右投影直接反驳的比例，增加不能通过这两张表解决的题。若二元素反例不足，再扩展到三元素并同步更新提示与检查器。
2. 统一变量命名去重，按题目来源和模板家族划分约 40 道开发题和 160 道测试题。同组变体留在一起，排除前 24 题及其近似变体。若模板不够，多样性优先于凑满 200 题。
3. 先用开发集确定模型、提示词、预算、重试规则和主要比较，再固定配置。让加载器从新数据读取题面，标签和参考证据只供离线验证。报告模型版本、GPU、生成参数和数据划分。
4. 测试集只做最终评测。主问题可定为每题至多两次调用时，先选方向再生成证据能否胜过失败后立即换方向。补充 k=2 下的多次重试。保留没解出的题，用相同的题目对或模板组做配对 bootstrap，给成功率差异附 95% 区间。
5. 报告准备一张主结果表、一张预算与成功率曲线、两个错误案例。区分选错方向、选对但证据错误、格式错误和 UNKNOWN。4 页 ACL 风格正文可以各用约一页说明动机与相关工作、方法、结果、分析与局限，遵守课程的 6 页上限。
6. 仓库默认忽略 `runs/`。保存配置和结果到自己的实验存储中。提交可复现材料时只选择需要的配置、脱敏后的记录、回放代码和图表。
