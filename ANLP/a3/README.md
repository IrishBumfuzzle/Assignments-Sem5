# ANLP Assignment 3

## Setup

```bash
uv sync
cp .env.example .env
```

## Part 1

```bash
bash scripts/part1/test_assn.sh
bash scripts/part1/test_assn.sh --heldout
bash scripts/part1/test_assn.sh --model transformer --task s1
bash scripts/part1/test_assn.sh --local
bash scripts/part1/test_training.sh
bash scripts/part1/test_training.sh --task s1 --model hybrid --seed 42
uv run python -m src.part1.bench
```

## Part 2

```bash
bash scripts/part2/test_gnn.sh
bash scripts/part2/test_gnn.sh --ta
```

## Tests

```bash
uv run pytest tests -q
```
