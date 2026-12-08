# AI Infrastructure Academy

16 周、112 天的中文实战课程。从本地 LLM 推理出发，逐步做性能分析、GPU 与 Kubernetes 部署、企业网关和分布式推理，最后汇总成 **Enterprise LLM Platform** 项目。计划从 2026-12-08 到 2027-03-29，以 Australia/Brisbane 为准。

- [English study guide](README.en.md) · [English course website](https://smarterhaoran.github.io/ai-infra-learning/en/)
- [从 Day 001 开始](lessons/day-001.md) · [112 天路线图](roadmap.csv)
- [线上课程索引](https://smarterhaoran.github.io/ai-infra-learning/) · [GitHub 源码与实验](https://github.com/smarterhaoran/ai-infra-learning)

## 学习方法

每节课安排 20 分钟理论和阅读、30 分钟动手、10 分钟知识考核与总结。刚接触 LLM 时，先读「学习目标」和「先用比喻理解」，试着用自己的话讲一遍，再顺着「原理与阅读路线」看今天最需要的细节。读官方资料时从讲义点名的小节开始，遇到更深的实现细节可以回头再读。实验时先预测一个结果，再用实际输出核对。每周第七天重跑关键实验，自测，并记录要补验的能力。单日主题从第一次接触概念走到可以解释并复现实验，每周复盘用于补足依赖，不必等到全部有 GPU 才开始。

| 阶段 | 优先掌握 | 可归档成果 |
| --- | --- | --- |
| Weeks 1–4 | 本地推理、Tokenizer、Transformer、PyTorch、GPU 基础、vLLM | 推理基线、参考实现、调度模型 |
| Weeks 5–8 | Benchmark、SLO goodput、Quantization、GPU 调度、KServe 和 OpenShift AI | 容量报告、部署模板、排障记录 |
| Weeks 9–12 | LiteLLM、身份与配额、观测、NCCL、分布式、llm-d | 网关契约、SRE runbook、拓扑决策 |
| Weeks 13–16 | Triton、RAG 评估、治理、扩缩容和成本 | Capstone 演示、验收矩阵、面试设计稿 |

考核先看你能否解释本节课已经讲过的要点，并出示必做实验的结果。选做实验和深入阅读可以延后。做考核题时，可以回到本课的说明或实验输出核对。

## 实验环境

- **基本路径**：Apple Silicon macOS 或 Fedora，Python 3.11+，以及 Git。先在终端进入仓库根目录，再复制讲义中的命令。各课的第三方依赖以实验说明为准。
- **Day 1–2**：Day 1 用本机 Ollama 与小模型跑真推理，Day 2 的基础 BPE 用标准库。真实 Tokenizer 实验初次运行需要下载 Tokenizer 文件。
- **设备相关实验**：讲义标记参考实现、模拟和硬件路径。真实 CUDA、NCCL、多节点和部分 OpenShift AI 实验要求对应设备与环境；只有通过设备验证才将结论写成实测。没有设备时先交本机证据，并在待验清单中记录缺口。
- **移到另一台电脑**：公开站点无需 ChatGPT 登录。运行实验时下载仓库或执行 `git clone https://github.com/smarterhaoran/ai-infra-learning.git`。阅读可直接在浏览器进行。
- **资料范围**：讲义和实验代码随仓库发布。官方文档、课程视频和模型由各上游提供，首次下载依赖或查看外部阅读材料需要网络。

## 进度与证据

本地 `progress.csv` 记录 TODO、IN_PROGRESS、PARTIAL、BLOCKED 和 DONE。进度文件与 `study-notes/` 为每台电脑上的个人文件。需要跨电脑延续个人记录，可以通过自己的私有存储复制这两个文件。公开站点方便阅读课程和复制实验，学员验收状态由本地记录维护。

```bash
python3 progress.py show
python3 progress.py set 1 IN_PROGRESS
# 亲自完成实验、完成验收并留下实际证据后执行
python3 progress.py set 1 DONE --minutes 60 --evidence study-notes/day-001.md --confirmed
```

个人原始结果和笔记放进 `study-notes/`。作品集只提交你审核过的实验代码、架构说明与脱敏输出。

## 本地预览

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r scripts/requirements-site.txt
python scripts/build-site.py dist
python -m http.server 8765 --bind 127.0.0.1 --directory dist
```

浏览器打开 `http://127.0.0.1:8765/`。重复构建时请指定新的空输出目录。网站构建会核对中英文各 112 节讲义，并检查站内链接。
