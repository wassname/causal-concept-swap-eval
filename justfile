set dotenv-load := false

# Offline unit tests (data integrity, zero-leakage, fused math parity, bootstrap CIs)
test:
    uv run pytest -q

# Static lint check across package, scripts, and tests
lint:
    uv run ruff check src/ scripts/*.py scripts/data/ scripts/lenses/ tests/

# Fast offline smoke test: verify datasets, regenerate hero figure + social preview + demo cards
smoke:
    uv run pytest -q
    uv run python scripts/05_figures.py --summary data/holdout_summary.json
    uv run python scripts/04_cards.py --summary data/holdout_summary.json --out docs/demos.md

# Check repo-setup rule: at most 8 files in any directory
layout:
    python3 ~/.agents/skills/repo-setup/scripts/check_layout.py .

# Regenerate hero figure and 1280x640 social preview from data/holdout_summary.json
hero:
    uv run python scripts/05_figures.py --summary data/holdout_summary.json

# Regenerate verbatim 3-column holdout demo cards (docs/demos.md)
cards:
    uv run python scripts/04_cards.py --summary data/holdout_summary.json --out docs/demos.md

# Build full report from a completed curve JSON (+ .labels.json + .jev.json)
report curve pairs out:
    uv run python scripts/03_report.py {{curve}} --pairs {{pairs}} --out {{out}}
