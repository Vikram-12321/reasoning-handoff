# Can a small AI model finish what a large one starts?

A UofT Machine Intelligence Club project, 2026.
Write-up: [vikram-bhojanala.com/research/reasoning-handoff](https://vikram-bhojanala.com/research/reasoning-handoff/)

Large reasoning models "think" for thousands of tokens before they answer, and every one of those tokens
is expensive. This repository tests whether a small model can use a large model's unfinished thinking:

- **Handing over partway:** Qwen3.5-397B starts a question and Qwen3.5-9B finishes it, on the 198
  questions of GPQA Diamond.
- **Reusing it on a new question:** Llama 3.1 8B sees Qwen3.5-397B's notes on one maths problem, then
  solves a different one.

It has the code, the graded results and the analysis. **It does not have the GPQA questions**; see
[What's left out](#whats-left-out).

![Small-model accuracy after a handoff](figures/phase4_accuracy_by_handoff_full.png)

*The band is the 95% interval on the gap to the large model, not on each score.*

## Findings

1. **A late handoff is just early stopping.** Handing over at 60% matched the large model alone (85.9%) at
   42% lower API cost. But the large model answering on the spot at 60% does as well (86.4%) and saves 48%.
2. **An early handoff seems to help, modestly.** At 10-40%, letting the small model finish beats either
   model answering on the spot, and scores 3 to 5 points above the small model alone. Part of that comes
   from running out of space less often: counting finished answers only, it is about 2 to 4 points, with
   intervals that reach down to about zero. It is still 4 to 6 points below the large model alone.
3. **Reused notes work as a template; there was no sign they teach the method.** On a near-identical problem
   they raised the small model from 34.2% to 56.4%. On a problem needing the same method in a different
   setup they lowered it from 46.2% to 39.0%.
4. **No smart handoff rule clearly beat a simple token cutoff.**

## Handing over partway

The same cut, three ways to finish:

| Thinking done | Large model answers at once | Small model answers at once | Small model finishes | Finishing minus large at once (95% interval) |
|---|---|---|---|---|
| 10% | 57.1% | 47.5% | 80.0% | +22.9 (+15.9 to +30.0) |
| 20% | 61.1% | 52.5% | 81.1% | +19.9 (+13.2 to +26.7) |
| 30% | 65.7% | 62.6% | 81.7% | +16.0 (+9.6 to +22.5) |
| 40% | 74.7% | 70.7% | 81.5% | +6.7 (+2.4 to +11.2) |
| 50% | 82.3% | 80.8% | 84.1% | +1.7 (-2.0 to +5.7) |
| 60% | 86.4% | 85.9% | 85.9% | -0.5 (-2.7 to +1.9) |


| Handoff at | Gain over small model alone (95% interval) | Cheaper than large model alone |
|---|---|---|
| 10% | +3.2 (0.3 to 6.1) | 83% |
| 20% | +4.3 (1.0 to 7.6) | 75% |
| 30% | +4.9 (1.3 to 8.6) | 67% |
| 40% | +4.7 (0.9 to 8.7) | 58% |

Compared with the large model alone, when the small model finishes:

| Handoff point | Accuracy | Difference from large model (95% interval) | API price saved | Compute saved (estimate) |
|---|---|---|---|---|
| 0% (small model alone) | 76.8% | -9.1 (-13.8 to -4.2) | 91% | 30% |
| 20% | 81.1% | -4.8 (-9.1 to -0.6) | 75% | 15% |
| 40% | 81.5% | -4.4 (-8.1 to -1.0) | 58% | 2% |
| 50% | 84.1% | -1.8 (-4.6 to +1.4) | 50% | -5% |
| 60% | 85.9% | 0.0 (-2.5 to +2.6) | 42% | -11% |
| 80% | 85.8% | 0.0 (-1.9 to +2.0) | 26% | -28% |
| Large model alone | 85.9% | | | |

Costs include both models. Prices are Parasail's on OpenRouter, checked 2026-12-25. Compute is a rough
estimate from active parameters.

## Reusing notes on a new question

Llama 3.1 8B sees the large model's notes on problem A, cut before A's answer first appears, then
solves problem B. Six tries per problem.

| What it saw first | B is a near-twin of A (213 problems) | B needs the same method in a new setup (217 problems) |
|---|---|---|
| Nothing | 34.2% | **46.2%** |
| Problem A only | 29.7% | 33.6% |
| A + its own notes | 35.5% | 37.0% |
| A + the human-written solution | 41.2% | 39.2% |
| A + the large model's notes | **56.4%** | 39.0% |
| Notes on a different problem | 31.4% (any subject) | 38.5% (same subject) |

The columns use different problems, so compare down a column, not across.

The tests below were fixed before each full run:

| Test | Near-twins | New setup |
|---|---|---|
| Notes on A minus problem A only | +26.7 (+22.2 to +31.0) | +5.4 (+2.2 to +8.6) |
| Notes on A minus the small model's own notes | +20.9 (+16.8 to +25.0) | not a set test |
| Notes on A minus notes on another problem, same subject | not run | +0.5 (-2.4 to +3.5) |

- **The new-setup +5.4 is misleading.** Showing problem A alone costs about 13 points, and the notes only
  win some of that back. Against no help at all they are 7.2 points worse (4.4 to 9.9 worse).
- **Matching the method made no detectable difference** compared with notes on another problem from
  the same subject.
- **On near-twins, being a correct worked example seems to be what counts.** Where the small model had
  solved A itself, whole large-model notes beat its own by only 3.1 points (-3.5 to +9.6). Where it
  hadn't, the gap was 37. This was looked at after seeing the results.
- **It isn't clear why extra material hurts.** Copying A's answer isn't the reason: that happened in
  about 1-3% of tries.

In practice: reuse past solutions only for near-identical tasks, and always compare against giving
the model nothing.

## What didn't work, and why

Average accuracy gain over a fixed token cutoff, with 30-70% of the large model's tokens saved:

| Rule | Gain in points (95% interval) |
|---|---|
| Next-word surprise | +0.7 (-1.9 to +3.2) |
| Answer rule (confident and settled) | +0.8 (-1.3 to +3.1) |
| Rules made of random numbers (middle 95% of 400) | -1.7 to +1.6 |
| Cheating rule that has seen some of the results | +2.9 |

The answer rule, its score and a pass mark of +2 points were fixed before its results were seen. It
did not pass. Next-word surprise had looked clearly better on the 168 questions the large model was first
marked right on; that advantage disappeared once the other 30 were included.

- **There was little to win.** Even the cheating rule gained only about 3 points, not much more than
  luck can produce with 198 questions.
- **Few questions could be rescued.** The small model alone was right every time on 132 questions and
  neither model could do 15. On only 14 was the small model always wrong and the large model right.
- **The rules decide too late.** Those 132 questions, which needed no help, used 53% of the large
  model's thinking. The rules choose when to stop the large model, never whether to start it.
- **The signals track difficulty, not benefit.** The questions that surprise the small model are often
  ones the large model gets wrong too, so extra thinking there gains nothing.

## How it works

```
Phase 1  Traces       The large model answers every question; its thinking is saved.
Phase 2  Completions  Give the small model the first 0%, 10%, ... of that thinking, let it
                      finish, and grade the answer. At least 2 tries per point, usually 3 or more.
Phase 3  Surprise     The small model reads each trace, recording at every token how unexpected
                      it was (surprise) and how unsure the small model was (entropy).
         Answers      Every 250 tokens, the small model also gives its probabilities for A-D.
Phase 4  Handoff      Replay handoff rules on the saved results and compare accuracy and cost.
                      Cutoffs are chosen on the other questions, never the one being scored.
Phase 5  Transfer     Show a small model the large model's notes on one problem, then ask it
                      a different one: a near-twin, or the same method in a new setup.
```

[theory/handoff_rule.tex](theory/handoff_rule.tex) defines surprise, the handoff rules and the cost model.

## What's left out

GPQA's authors ask that its questions not be posted publicly, so that models can't train on them. For the
GPQA half, this repository has numbers only. It leaves out:

- the questions, options and correct letters
- both models' reasoning and replies, which restate the questions
- token IDs and per-token scores, since the IDs can be turned back into text

What remains is, for each question and handoff point: whether each try was right, token counts, average
surprise and entropy, and the small model's answer probabilities **with the correct option listed first**.
That is enough to reproduce the GPQA tables and charts here.

The maths half is included whole, with problems, notes and answers, so its grading can be checked end to end.

## Check the results

No API key or GPU needed.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # Python 3.10+

.venv/bin/python phase4_handoff/evaluate_handoff.py --questions full   # handoff table, rules, charts
.venv/bin/python phase4_handoff/evaluate_answers.py                    # answer rule, instant answers
.venv/bin/python phase4_handoff/evaluate_early_stop.py                 # the early-stopping check
.venv/bin/python phase4_handoff/evaluate_gain.py                       # gain over the small model alone
.venv/bin/python phase5_transfer/grade_transfer.py                     # near-twins, graded from raw answers
.venv/bin/python phase5_transfer/grade_far.py                          # same method, new setup
```

## Run it from scratch

Phases 1-3 are here to show the method. They need the GPQA questions, so request access to
[the dataset](https://huggingface.co/datasets/Idavidrein/gpqa) first. Rerunning them **overwrites the
results in `data/`**, and their output contains GPQA text, so don't publish it.

1. Run lm_eval's `gpqa_diamond_cot_zeroshot` task on the large model with `--log_samples`, then pass the
   samples file to `phase1_trace_generation/extract_traces.py`.
2. `phase2_completion_curves/run_trial.py` and `instant_answers.py` need an OpenRouter key.
3. `phase3_uncertainty/score_traces.py` and `probe_answers.py` need a GPU with 40+ GB.

The Phase 4 scripts here read the reduced files, not fresh Phase 1-3 output. Phase 5 (`run_transfer.py`,
`far_pairs.py`, `run_far.py`) needs only an OpenRouter key and costs about $10. Each script's docstring has
its options.

## Limits

- The handoff test is one multiple-choice benchmark and one pair of models, replayed from saved results.
- The large model answered each question once, so its own accuracy is uncertain too.
- The 60% point was the best of ten, and can't be known while a model is still writing. A fixed token
  cutoff, tuned to stay within 2.5% of the large model's accuracy, scored 83.8% and saved 38%.
- The benchmark's grader misread two of the large model's right answers. They are counted as right (170 of
  198, not 168).
- The reuse test is one small model, on maths. Qwen3.5-9B already got about 95% of the pilot problems right
  alone, so it had no room to improve.
- "Unfinished" notes are generous: some stop just before the last sum.
- 23 of 264 maths problems were dropped because the large model ran out of space, probably harder ones.
  Another 28 were used in a pilot, leaving 213 near-twins.
- AI models chose and checked the same-method pairs. The checker accepted 2% of random decoys, but some pairs
  are loose matches.
- MATH is public, so the small model may have seen some problems in training.
- The near-twin run used several API hosts. The gain held within each of the two main ones, and a rerun on
  one host gave +21.5 (+15.4 to +27.6) on 120 of the problems.

## Related work

This project builds on several lines of research:

- **Bachmann et al. (2026)** — "The Potential of CoT for Reasoning" introduced the concept of measuring how correct-completion probability evolves over a reasoning trace, and showed that partial traces from strong models can "unlock" weak model performance. Phase 2 here repeats that kind of measurement for one model pair and adds costs.

- **Tandem** ([Fu et al., 2026](https://arxiv.org/abs/2604.23623)) — The closest to the surprise rule here: a small model's perplexity and entropy decide when a large model has given enough guidance. The large model writes structured guidance instead of having its reasoning cut.

- **Reasoning that Travels** ([Cheng et al., 2026](https://arxiv.org/abs/2605.28913)) — The closest to the handoff test here: models answer from growing prefixes of another model's reasoning, both instantly and after more reasoning. They also find that partial reasoning helps, and stop when several models agree.

- **LLM Shepherding** ([Dong et al., 2026](https://arxiv.org/abs/2601.22132)) — Gives a small model the first 10-30% of a large model's response as a hint, and predicts when a hint is needed and how long it should be.

- **SuperCorrect** ([Yang et al., 2024](https://arxiv.org/abs/2410.09008)) — Uses thought templates taken from a large model to guide a small one, with extra training.

- **Reasoning Relay** ([Lu et al., 2025](https://arxiv.org/abs/2512.20647)) — Smaller models continue partial reasoning chains from larger ones.

- **Probing the Trajectories of Reasoning Traces** ([Ballon et al., 2026](https://arxiv.org/abs/2601.23163)) — Cuts reasoning at fixed percentages and measures the answer at each point, including on GPQA Diamond.

- **Signed Rescue Routing** ([Wang et al., 2026](https://arxiv.org/abs/2609.07786)) — Makes the point that a large model only helps where it fixes a mistake, for routing whole questions between models.

- **Lanham et al. (2023)** — "Measuring Faithfulness in Chain-of-Thought Reasoning" established methods for testing how models depend on their reasoning chains through perturbation experiments.

- **Li et al. (2025)** — "LLMs Can Easily Learn to Reason from Demonstrations" showed that the *structure* of reasoning traces matters more than their *content* during training. This work tests the inference-time complement of this finding.

- **Model cascades literature** — Existing work on routing queries between large and small models typically operates at the query level (decide which model to use before generating) or at the token level with verification loops. Handing off part-way through a trace is a different option, also studied by the papers above.

## Data credits

- GPQA Diamond: [Rein et al., 2023](https://arxiv.org/abs/2311.12022). Results only; no questions.
- MATH: [Hendrycks et al., 2021](https://arxiv.org/abs/2103.03874), MIT License.
- MATH-Perturb: [Huang et al., 2025](https://arxiv.org/abs/2502.06453), Apache License 2.0. The near-twin
  problems in `data/transfer/pairs.json` are its "simple" variants, reformatted. Its authors ask that they
  not be used as training data.

## Licence

The code is under the [MIT License](LICENSE). The MATH and MATH-Perturb problems in `data/transfer/` keep
their own licences, listed above.
