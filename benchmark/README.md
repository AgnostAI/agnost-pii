# Benchmark

Scorer, runner and model adapters behind the README leaderboard.
Methodology and dataset sources: [`../docs/TECHNICAL.md`](../docs/TECHNICAL.md#benchmark).

Only `data/agent_traces.jsonl` (written for this project) is included. The
other five sources keep their own licenses and are not redistributed. To
score on the full set, build `data/eval_set.jsonl` in the same format from
those sources, or point `AGNOST_EVAL_SET` at your own file.

Each line of the eval file is one document:

```json
{"id": "...", "dataset": "agent_traces", "text": "...",
 "spans": [{"start": 12, "end": 30, "cat": "EMAIL"}]}
```

`cat` is one of the eight categories, or `IGNORE` for text that is gold-marked
but out of scope (it counts as neither correct nor wrong).

```bash
pip install agnost-pii

# predictions -> benchmark/results/preds/agnost-pii.jsonl
AGNOST_EVAL_SET=benchmark/data/agent_traces.jsonl python benchmark/run.py agnost-pii

# score every prediction file in benchmark/results/preds/
AGNOST_EVAL_SET=benchmark/data/agent_traces.jsonl python benchmark/score.py
```

`detectors.py` has adapters for every model in the leaderboard
(`python benchmark/run.py nvidia-gliner-pii`, `presidio`, `regex`, …), and
`rampart_full.mjs` runs Rampart's rules + model pipeline. Competitor adapters
need their own packages (`gliner`, `presidio-analyzer`, `anthropic` for the
Claude references) and download their models on first use.
`python benchmark/leaderboard.py` prints the table for whichever prediction
files exist.

`agent_traces.py` is the generator that produced `data/agent_traces.jsonl`
(needs `faker`).
