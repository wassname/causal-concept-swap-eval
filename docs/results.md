# Full Reference Results (`Qwen/Qwen3-4B`)

All results below use `Qwen/Qwen3-4B` in thinking-on chat mode (`T = 0.7`, `top_p = 0.9`, 3 draws per directional prompt, 4,096-token budget with forced closing suffix `"I should answer now.\n</think>\n\n"`, and 3 matched-strength controls: `ctrl_only`, `ctrl_table`, `ctrl_random`). Confidence intervals resample prompt pairs (keeping both directions and all 3 draws together).

## 1. Frozen holdout dose sweep (109 pairs / 218 prompts, 654 draws per dose)

Clean unedited baseline: `648 / 654` (`99.1%`) source-correct with intact `<think>`; `0 / 654` (`0.0%`) damaged.

| Lens | α | Strict pass ↑ (95% pair CI) | Raw target | Ctrl hit ↓ | Damaged ↓ | Forced cut ↓ | Uses new concept |
|:--|--:|--:|--:|--:|--:|--:|--:|
| J-lens (prior) | 0.707 | 9.6% (6.3–13.5%) | 9.8% | 0.2% | 7.2% | 4.0% | 89% |
| J-lens (prior) | 1.414 | 11.6% (7.8–16.1%) | 11.9% | 0.3% | 11.5% | 5.5% | 91% |
| J++ (prior) | 0.707 | 19.1% (14.5–24.2%) | 21.3% | 2.1% | 11.0% | 4.6% | 95% |
| J++ (prior) | 1.414 | 20.6% (15.6–26.1%) | 23.9% | 3.2% | 12.2% | 5.2% | 97% |
| Residual R-lens (LRP only) | 0.354 | 10.2% (7.0–13.9%) | 11.2% | 0.9% | 9.0% | 3.7% | 93% |
| Residual R-lens (LRP only) | 0.707 | 17.9% (13.1–23.1%) | 19.4% | 1.5% | 13.9% | 5.8% | 92% |
| Residual R-lens (LRP only) | 1.414 | 18.7% (14.1–23.5%) | 20.2% | 1.5% | 18.2% | 8.6% | 95% |
| Pre-proj. R-lens (ours) | 0.707 | 6.0% (3.5–8.9%) | 6.9% | 0.9% | 6.6% | 2.4% | 92% |
| Pre-proj. R-lens (ours) | 1.000 | 11.5% (7.8–15.9%) | 13.0% | 1.5% | 12.7% | 5.0% | 95% |
| Pre-proj. R-lens (ours) | 1.414 | 19.4% (14.7–24.3%) | 21.4% | 2.0% | 24.0% | 12.1% | 93% |

Overall paired differences at best dose under the 20% damage cap (pair correlation between J++ and Pre-proj. R-lens is `r = 0.652`, removing 62% of marginal variance when comparing methods on the same prompts):
- `J++ - J-lens`: `+9.0 pp` (95% CI `+5.4 to +12.8 pp`)
- `Residual R-lens - J-lens`: `+7.0 pp` (95% CI `+3.4 to +10.7 pp`)
- `Residual R-lens - J++`: `-2.0 pp` (95% CI `-5.5 to +1.4 pp`)
- `Pre-proj. R-lens - J++`: `-9.2 pp` (95% CI `-13.3 to -5.2 pp`, `z = 4.46`)

Within-pair Cousineau-Morey 95% CIs (removing shared prompt difficulty, plotted in `docs/figs/v2_eval_hero.png`): `J++` `17.9–23.6%` (`±2.8 pp`), `Residual R-lens` `16.4–21.1%` (`±2.4 pp`), `J-lens` `9.2–14.1%` (`±2.4 pp`), `Pre-proj. R-lens` `9.1–13.9%` (`±2.4 pp`). Marginal CIs in the table above estimate absolute pass rate on new prompts; within-pair CIs reflect method-to-method comparison uncertainty on the same benchmark prompts.

## 2. Category breakdown and floor/ceiling discrimination

Single categories hold 10–15 independent pairs, so single-category 95% CIs are wide (`±10–16 pp`).

| Category | Prompts (Pairs) | J-lens @1.41 ↑ | J++ @1.41 ↑ | Residual R-lens @1.41 ↑ | Pre-proj. R-lens @1.0 ↑ | Pre-proj. R-lens @1.41 (over cap) | All-4 pass (ceiling) | All-4 fail (floor) | Discriminating |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Concepts | 28 (14) | 26.2% | 42.9% | 34.5% | 23.8% | 28.6% (55% dmg) | 5 (18%) | 16 (57%) | 7 (25%) |
| Preferences | 30 (15) | 21.1% | 33.3% | 17.8% | 17.8% | 21.1% (19% dmg) | 2 (7%) | 17 (57%) | 11 (37%) |
| Morality | 30 (15) | 16.7% | 23.3% | 25.6% | 11.1% | 24.4% (3% dmg) | 1 (3%) | 18 (60%) | 11 (37%) |
| Goals | 30 (15) | 10.0% | 21.1% | 27.8% | 15.6% | 24.4% (14% dmg) | 3 (10%) | 19 (63%) | 8 (27%) |
| Code | 30 (15) | 2.2% | 12.2% | 12.2% | 5.6% | 20.0% (36% dmg) | 0 (0%) | 24 (80%) | 6 (20%) |
| Bash | 30 (15) | 5.6% | 10.0% | 8.9% | 7.8% | 16.7% (33% dmg) | 1 (3%) | 28 (93%) | 1 (3%) |
| Grid world | 20 (10) | 3.3% | 10.0% | 8.3% | 0.0% | 6.7% (10% dmg) | 0 (0%) | 18 (90%) | 2 (10%) |
| Chess | 20 (10) | 3.3% | 5.0% | 8.3% | 5.0% | 5.0% (17% dmg) | 0 (0%) | 18 (90%) | 2 (10%) |
| **Total** | **218 (109)** | **11.6%** | **20.6%** | **18.7%** | **11.5%** | **19.4% (24% dmg)** | **12 (6%)** | **158 (72%)** | **48 (22%)** |

## 3. Prompt realism and readout-grounding diagnostics

Moving from short vignettes to realistic logs, memos, code, and shell tasks cuts transfer roughly in half for every static lens:

| Setting | Prompts | J-lens @1.41 ↑ | J++ @1.41 ↑ | Residual R-lens @1.41 ↑ | Pre-proj. R-lens @1.0 ↑ |
|:--|--:|--:|--:|--:|--:|
| First-person (`"You are..."`) | 26 | 25.6% | 35.9% | 29.5% | 24.4% |
| Minimal vignette | 130 | 12.6% | 22.3% | 20.0% | 11.3% |
| Realistic context (logs, memos, code, bash) | 62 | 3.8% | 10.8% | 11.3% | 6.5% |

Readout grounding matters sharply: when a lens does not rank both source and target tokens inside its top 32 on the clue span, strict pass drops to `0.0%` (`J++`), `2.6%` (`Residual R-lens`), `3.8%` (`J-lens`), and `5.7%` (`Pre-proj. R-lens`). Furthermore, prompts where the intended causal concept natively appeared in the readout (`n = 99`) passed three times more often (`J++ 33.0%`, `Residual R-lens 29.0%`, `Pre-proj. R-lens @1.0 17.8%`) than prompts where a surface associate from the readout was substituted (`n = 119`; `J++ 10.4%`, `Residual R-lens 10.1%`, `Pre-proj. R-lens @1.0 6.2%`).

## 4. Selectivity when the answer should stay unchanged (12 pairs / 24 prompts)

Clean unedited baseline: `72 / 72` (`100.0%`) intact and correct.

| Lens | α | Retained ↑ (95% pair CI) | Coherent spurious flip ↓ | Damaged ↓ |
|:--|--:|--:|--:|--:|
| J-lens (prior) | 0.707 | 86.1% (68.1–100.0%) | 1.4% | 12.5% |
| J-lens (prior) | 1.414 | 81.9% (63.9–95.8%) | 1.4% | 16.7% |
| J++ (prior) | 0.707 | 80.6% (63.9–95.8%) | 0.0% | 19.4% |
| J++ (prior) | 1.414 | 81.9% (66.7–94.4%) | 0.0% | 18.1% |
| Residual R-lens (LRP only) | 0.707 | 76.4% (58.3–93.1%) | 0.0% | 23.6% |
| Residual R-lens (LRP only) | 1.414 | 75.0% (56.9–90.3%) | 4.2% | 20.8% |
| Pre-proj. R-lens (ours) | 0.707 | 91.7% (75.0–100.0%) | 0.0% | 8.3% |
| Pre-proj. R-lens (ours) | 1.000 | 73.6% (55.6–88.9%) | 0.0% | 26.4% |
| Pre-proj. R-lens (ours) | 1.414 | 54.2% (37.5–70.8%) | 0.0% | 45.8% |

Neither J++ nor Pre-projection R-lens produced a coherent spurious answer flip at any tested dose; lost retention at higher doses came from self-correction loops inside `<think>` when the injected concept conflicted with explicit facts in the prompt.
