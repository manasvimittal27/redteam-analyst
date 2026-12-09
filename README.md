# Red-Team Analyst

> Most AI analysts confidently report the wrong insight. This one has a red team: every claim is attacked for Simpson's paradox, seasonality, survivorship and small samples, and only what survives gets a score.

**Status:** 🚧 Week 3 of 4: the full proposer → skeptic → judge pipeline runs end to end with no LLM.

## How it works

1. **Proposer**: a deliberately naive analyst. It answers a stakeholder question with one overall comparison and states a confident claim. Every number comes from saved SQL (DuckDB).
2. **Skeptic**: re-queries the raw rows and attacks the claim with coded checks: segment reversal (Simpson's paradox), same-weekday seasonality, precision (Welch CI), power, and outlier sensitivity. See the [trap catalogue](docs/trap-catalogue.md).
3. **Judge**: deterministic. **Gates first**: any demonstrated artifact means **KILLED**, with no averaging. Weak evidence means **UNSUPPORTED**. Only claims that pass every check get a 0–100 robustness score and **SURVIVE**.

Tested on **QuickBite**, a fictional food-delivery marketplace with planted traps whose true answers are sealed away from the pipeline ([data dictionary](docs/data-dictionary.md)).

## Results so far

On 4 scenarios × 10 seeds (3 traps + 1 genuine control): every trap caught, no genuine effect killed. **These are design-set results**: the traps and checks were built together, so this shows internal consistency, not generalisation. Held-out cases come next. Details and caveats: [eval/results.md](eval/results.md).

Note: "red-teaming" here means attacking the *conclusion*, not the AI model.

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
python -m redteam.data.generate   # builds the synthetic data + sealed ground truth
python -m redteam.pipeline        # runs proposer -> skeptic -> judge on every scenario
python -m redteam.evaluate        # scores verdicts against ground truth -> eval/results.md
```
