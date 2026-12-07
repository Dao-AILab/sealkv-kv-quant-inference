"""LongBench arms, models and tasks, shared by the scripts in this package."""
from __future__ import annotations

from benchmarks.qwen3_tasks.workers._engine import ARM_SPECS as _ENGINE_ARM_SPECS

# Human-readable arm name -> sealkv_hf spec string (sink 128, window 256, block 16, T=128, L=10).
ARM_SPECS = dict(_ENGINE_ARM_SPECS)
ARM_ORDER = ["bf16", "k2v2", "k3v3", "k4v2", "k4v4"]
ARM_LABELS = {"bf16": "BF16", "k2v2": "SealKV K2V2", "k3v3": "SealKV K3V3", "k4v2": "SealKV K4V2",
              "k4v4": "SealKV K4V4"}
ARM_BITS = {"bf16": 16.00, "k2v2": 2.41, "k3v3": 3.41, "k4v2": 3.41, "k4v4": 4.41}

MODELS = ["4B", "8B", "14B"]

TASKS = ["multifieldqa_en", "narrativeqa", "qasper", "2wikimqa", "hotpotqa", "triviaqa"]
TASK_LABEL = {"multifieldqa_en": "MFQA", "narrativeqa": "NrtQA", "qasper": "Qasp", "2wikimqa": "2Wiki",
              "hotpotqa": "HotQA", "triviaqa": "TrQA"}

# From THUDM/LongBench pred.py: these tasks use the prompt without the chat template (raw completion).
# FIRST_LINE_TASKS are scored on the first line of the response only.
NO_CHAT_TASKS = ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]
FIRST_LINE_TASKS = ["trec", "triviaqa", "samsum", "lsht"]
