# AI Infrastructure Academy

A 16-week, 112-day hands-on course. Start with local LLM inference, then work through performance analysis, GPU and Kubernetes deployment, enterprise gateways, and distributed inference. The final project brings those pieces together in an **Enterprise LLM Platform**. The schedule runs from December 8, 2026, through March 29, 2027, in Australia/Brisbane.

- [Start with Day 001](lessons/en/day-001.md) · [English course website](https://smarterhaoran.github.io/ai-infra-learning/en/)
- [中文学习指南](README.md) · [Source and lab files on GitHub](https://github.com/smarterhaoran/ai-infra-learning)

## How to study

Spend 20 minutes on theory and reading, 30 minutes on the lab, and 10 minutes on the review questions. If you are new to LLMs, start with the learning objectives and the analogy. Try explaining the idea in your own words, then follow the reading route to the details you need for that lesson. Start with the named section of the reference and revisit deeper implementation details as needed. Predict one lab result before you run it, then check your prediction against the output. On the seventh day of each week, rerun the key experiments, assess what you learned, and record what still needs verification. Start with the local exercises while you arrange access to specialized hardware.

| Weeks | Focus | Portfolio artifacts |
| --- | --- | --- |
| 1–4 | Local inference, tokenization, Transformers, PyTorch, GPU fundamentals, vLLM | Inference baseline, reference implementations, scheduler model |
| 5–8 | Benchmarking, SLO goodput, quantization, GPU scheduling, KServe and OpenShift AI | Capacity report, deployment templates, troubleshooting notes |
| 9–12 | LiteLLM, identity and quotas, observability, NCCL, distributed inference, llm-d | Gateway contract, SRE runbook, topology decisions |
| 13–16 | Triton, RAG evaluation, governance, autoscaling, and cost | Capstone demo, acceptance matrix, interview design brief |

Use the knowledge check to explain concepts taught in the lesson and show what you observed in the required lab. Optional exercises and deeper readings can wait. Use the lesson or your output to check each answer.

## Lab environment

- **Base setup.** Apple Silicon macOS or Fedora, Python 3.11+, and Git. Run the lesson commands from the repository root. Each lesson lists additional dependencies where required.
- **Days 1–2.** Day 1 uses Ollama and a small model for local inference. Day 2 starts with a standard-library BPE exercise. The real-tokenizer exercise downloads tokenizer files on its first run.
- **Hardware-dependent labs.** The lessons identify reference implementations, simulations, and hardware paths. Real CUDA, NCCL, multi-node, and some OpenShift AI exercises require the appropriate environment. Label hardware results as measured only after testing on that hardware.
- **Using another computer.** The public course website requires no ChatGPT sign-in. To run the labs, download the repository from GitHub or clone it with `git clone https://github.com/smarterhaoran/ai-infra-learning.git`.
- **Course materials.** The repository contains the lessons and lab code. Official documentation, videos, and models are provided by their respective publishers. First-time dependency downloads and external readings require network access.

## Progress and evidence

Your local `progress.csv` stores TODO, IN_PROGRESS, PARTIAL, BLOCKED, and DONE. Keep your progress file and `study-notes/` on your computer. To continue tracking progress on another computer, copy them through storage you control.

```bash
python3 progress.py show
python3 progress.py set 1 IN_PROGRESS
# Run this only after completing the lab and recording your actual evidence.
python3 progress.py set 1 DONE --minutes 60 --evidence study-notes/day-001.md --confirmed
```

Keep original results and personal notes under `study-notes/`. Review lab code, architecture notes, and redacted results before adding them to a public portfolio.

## Local preview

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r scripts/requirements-site.txt
python scripts/build-site.py dist
python -m http.server 8765 --bind 127.0.0.1 --directory dist
```

Open `http://127.0.0.1:8765/en/`. Use a new empty output directory for another build. The build verifies that both languages cover all 112 days and checks all in-site links.
