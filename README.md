# Red-Team Analyst

> Most AI analysts confidently report the wrong insight. This one has a red team: every claim is attacked for Simpson's paradox, seasonality, survivorship and small samples, and only what survives gets a score.

**Status:** 🚧 Week 2 of 4: four tested statistical checks ([trap catalogue](docs/trap-catalogue.md)) and the QuickBite synthetic marketplace with planted traps ([data dictionary](docs/data-dictionary.md)).

Note: "red-teaming" here means attacking the *conclusion*, not the AI model.

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
python -m redteam.data.generate   # builds the synthetic data + sealed ground truth
```
