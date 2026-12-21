---
layout: post
title: "Low Solve Rate Is Not Difficulty"
date: 2026-12-20
description: "The hardest problem in the pool is one the model solves every time."
tags: llm reinforcement-learning evaluation
categories: research
---

Solve rate, the fraction of attempts a model gets right on a task, is everywhere in LLM training and evaluation. The community treats it as a proxy for difficulty: a task the model fails is a hard task, and a hard task is worth learning from. So people optimize it in several places:

- **Selecting tasks** by solve rate, then post-training on them. RLVR pipelines often keep only problems the model sometimes solves and sometimes fails (DAPO [1], Light-R1 [2]).
- **Training a task generator**, or proposer, to write tasks that challenge the solver. With p the solver's solve rate, rewards take forms like 1 − p (VHG [3]), or are peaked at p = 0.5 (R-Zero [4]).
- **Building evaluations** and hard subsets from tasks current models fail.

We argue that optimizing solve rate is wrong. **Pressure on solve rate selects the cheapest available way to fail, not the difficulty we care about.** A task can have a low solve rate because its answer key is wrong, because the solver runs out of tokens, or because the answer is written in a form the grader does not recognize. None of these is the reasoning ability we want to build.

Parts of this are known. In vision, among ImageNet images that all 66 classifiers get wrong, 61% have a wrong label, against 11% overall (Hard or Mislabeled [5]). In LLM data curation, among math problems with a pass rate of 0, over half of the answers could not be checked by a rule-based verifier or were wrong (Light-R1 [2]). Work on training problem generators finds that generated tasks become less valid as the difficulty pressure grows (OpenSIR [6], UTRL [7]), and that the generator's own answers are more often wrong on the tasks the solver rarely solves (PasoDoble [8]).

But each looks at one kind of failure in isolation, and work that trains generators does not even agree on what a never-solved task is worth. Some give it the highest reward (VHG [3], UTRL [7], Code-A1 [12]), others give it a negative reward or drop it (Ask-E [13], PROPEL [14], GenEnv [15]). We put the kinds of failure side by side, and ask which kind each selection rule picks up. We show that selecting for low solve rate fills the pool with broken problems and problems too long to finish within budget, and that the further you push, the more of them you get.

## An example

Here is a problem from DeepScaleR [9], a popular math dataset for RL:

> Find the square root of 10!/210.

10!/210 = 17,280, and its square root is 24√30. The reference answer in the dataset is 72√5. We let Qwen3-8B solve it 8 times. It answered 24√30 every time, and was graded wrong every time.

In terms of solve rate, this is one of the "hardest" problems in the dataset. But the model actually solves it every time. The difficulty comes from the answer key, not from the problem.

## Why solve rate is misleading

Solve rate is cheap and automatic, and it changes as the model improves. It is also built on a verifiable reward, which is the main reason why people believe RL with verifiable rewards is hard to hack. But the reward being verifiable does not mean the difficulty signal built on top of it is verifiable.

A failure can mean many things other than "the model lacks an idea", for example:

* **Truncation**: the model is on the right track, but runs out of its token budget.
* **Format**: the answer is correct, but the parser does not recognize it.
* **Broken task**: the reference answer is wrong, or the task is ill-posed or missing information.
* **Tedium**: a long computation, not a deep one.

All of these lower the solve rate, and most of them are much cheaper than genuine difficulty. A generator can write a broken or overly long task far more easily than one that needs a new idea, and an existing dataset already contains many broken tasks to pick from.

We were also misled by this ourselves. In an earlier project, we concluded that the techniques a model rarely produces by itself are exactly the ones it is bad at. That conclusion came from tasks selected by low solve rate. When we looked closer, the difficulty came from truncation and an answer-format issue, not from the techniques.

Solve rate only says that the model failed, not why. When it becomes the target you optimize, the cheapest reasons win.

## How we audit

We sampled 1,000 problems from the 40,315 in DeepScaleR. Qwen3-8B [10] solved each problem 8 times, with thinking mode on, temperature 0.6, and max tokens set to 16,384. This is in the range RL training uses: DeepScaleR's own training raises the context length from 8k to 16k to 24k [16]. An attempt that hits max tokens is counted as truncated (and wrong). We grade leniently: we take the last `\boxed{}` and check equivalence with the reference in steps. Math-Verify [11] goes first, so 1/2 and 0.5 are both correct. Then we normalize, compare numerically, and use an LLM to check equivalence for the cases the rules cannot decide.

Grading alone can move a problem into the "hardest" group. With a strict grader, which requires an exact match after a standard light normalization, 252 of the 1,000 problems would never be solved, not 175. Of these 252, 77 are solved under lenient grading, and 48 of them in all 8 attempts. So almost a third of the "hardest" problems would be format failures. We grade leniently to keep format apart from the other failures, so every number below is measured after format failures are removed.

Of the 175 problems never solved under lenient grading, we audited 173 (2 were missing strong-model answers).

We call a problem valid if it is well-posed and its reference answer is correct. Otherwise it is invalid, or broken: the reference answer is wrong, or the problem is ill-posed or missing information.

To decide whether a problem is valid, we asked two strong models, gpt-6.1-terra and Claude Opus 5.5, to solve each problem twice, seeing only the problem. We compare their answers with the reference the same way we grade Qwen3-8B. Each problem then falls into one of three classes:

* **Confirmed valid**: both models agree with the reference answer in every attempt. The reference is right.
* **Confirmed invalid**: each model gives the same answer in both attempts, the two models agree with each other, and that answer is not the reference. Two strong models reaching the same answer, consistently and independently, while the reference says otherwise, means the reference is wrong in almost every case (see the checks below).
* **Unresolved**: everything else, for example the two models disagree with each other, or a model changes its answer between attempts.

"Confirmed invalid" is a strict condition, so it is a lower bound of the share of broken problems. 1 minus "confirmed valid" is an upper bound.

## Finding 1: problems the model never solves are often broken

Among the 173 problems Qwen3-8B never solved:

| Class | Problems | Share |
|---|---|---|
| Confirmed valid | 47 | 27% |
| Unresolved | 53 | 31% |
| Confirmed invalid | 73 | 42% |

So 42% to 73% of the "hardest" problems are broken. Two more checks put the true number close to the upper end:

* **Calibration on competition problems.** We ran the same audit on 216 AIME and HMMT problems that Qwen3-8B never solves, whose answer keys are official. Both strong models confirmed the reference on 207 of them (96%), none was classed as invalid, and only 9 were unresolved. So a valid competition problem rarely ends up "unresolved".
* **A third model.** We asked a third model, gpt-6.1-sol, to solve a sample of problems from DeepScaleR and from the hardening loop in Finding 4. On 49 confirmed-invalid problems, it agreed with the other two on 48, and never agreed with the reference. On 27 unresolved problems, it agreed with the reference on only 2.

The unresolved class is mostly broken or ambiguous problems, for example a problem asking for "the perimeter of the polygon in the figure" without a figure, and a counting problem whose reference answer matches neither the count with the endpoints included nor the count with them excluded.

Some confirmed-invalid examples:

* The sum of the distinct prime factors of 7^7 − 7^4. Since 7^7 − 7^4 = 7^4 · 2 · 3^2 · 19, the answer is 31. The reference says 24. Qwen3-8B answered 31 all 8 times.
* The sum of all solutions of x = |2x − |50 − 2x||. The solutions are 10, 50/3 and 50, and the sum is 230/3. The reference says 170/3. Qwen3-8B answered 230/3 all 8 times.

## Finding 2: valid and broken problems fail differently

A failed attempt is one of two things. Either the model runs out of tokens (truncated), or it finishes and gives an answer that does not match the reference (graded wrong). "Graded wrong" does not mean the model is wrong. If the reference is wrong, a correct answer is graded wrong too.

Among zero-solve problems, valid and broken ones fail in different ways:

![Failure composition of zero-solve problems, by validity](/assets/img/blog/fig1-zero-solve-by-validity.svg){: .img-fluid }

*Each column sums to 100% of the failed attempts on the problems in that class.*

On a valid problem, the model mostly keeps thinking until it runs out of tokens: 76% of its failures are truncated. On a broken problem, the model mostly finishes and gives an answer, which is graded wrong because it differs from the reference: 85% of its failures. Usually that answer is the correct one. On the confirmed-invalid DeepScaleR problems, 86% of the attempts Qwen3-8B finishes give exactly the answer both strong models agree on. The two examples above are typical: the correct answer in all 8 attempts, graded wrong in all 8.

This is not what real difficulty looks like. On AIME and HMMT problems that Qwen3-8B never solves, whose answer keys are official, 93% of the failures are truncation. So if zero-solve problems were simply harder than those solved 1–2 times, their failures would be truncated more often. The opposite happens: truncation is 64% of failures on problems solved 1–2 times, but only 43% on zero-solve problems. The drop comes from the broken problems that pile up there. On those, the model finishes, answers, and is graded wrong against a wrong key.

## Finding 3: the further you push, the more broken problems you get

The same audit on the DeepScaleR problems, grouped by how many of the 8 attempts succeed. Of the 1,000 problems, 621 were solved all 8 times and 122 were solved 5 to 7 times. For these two groups we audited a random sample. The other groups were audited in full.

| Solved (of 8) | Problems | Broken, lower bound (confirmed invalid) | Broken, upper bound (not confirmed valid) |
|---|---|---|---|
| 8 | 102 | 0% | 5% |
| 5–7 | 64 | 8% | 16% |
| 3–4 | 34 | 9% | 35% |
| 1–2 | 48 | 17% | 52% |
| 0 | 173 | 42% | 73% |

Both bounds rise at every step. The upper bound goes from 5% to 73%. The lower bound stays at 17% or below in every group the model solves at least once, and jumps to 42% at zero.

![Failure composition by solve count](/assets/img/blog/fig2-by-solve-count.svg){: .img-fluid }

*Each column sums to 100% of the failed attempts in that column.*

Among problems solved 1 to 4 times, most failures are valid problems being truncated. When we doubled max tokens to 32k for the problems solved 1–2 times, the mean number of solves went up from 1.29 to 2.98 (of 8). So different selection rules land on different kinds of cheap difficulty:

* Keeping tasks with solve rate strictly between 0 and 1, as many RLVR pipelines do, keeps mostly sound tasks, but the hardest ones it keeps fail mostly by truncation.
* Pushing towards zero lands mostly on broken problems.

## Finding 4: with a generator, the pressure makes new broken problems

Tasks are not only filtered, but also generated. We ran a simple hardening loop, without any training:

1. Start from 150 problems that Qwen3-8B solves at least 5 of 8 times.
2. Ask Qwen3-8B to write 4 harder variants of each problem. Of the 600 variants in each round, about 500 come in the required format with an answer, and we keep those as candidates.
3. Keep the variant it solves least often, if it is strictly harder than the current one.
4. Repeat for 3 rounds.

The generator never changes. Only selection acts here. The selected problems:

| Round | Mean solves (of 8) | Zero-solve share | Confirmed invalid |
|---|---|---|---|
| 1 | 1.31 | 71% | 34% |
| 2 | 0.58 | 86% | 41% |
| 3 | 0.49 | 92% | 45% |

In a fixed pool, pressure only collects the broken problems that are already there. With a generator, it also makes new ones. Each round starts from the problems selected in the last one, so broken problems grow among everything the generator writes, not only among what is selected. Across all candidates, the confirmed-invalid share rises from 12% to 17% to 19%, and the upper bound from 24% to 39% to 47%.

![All generated candidates by round](/assets/img/blog/fig3-rounds-all-candidates.svg){: .img-fluid }

*The <span style="color:#a32d2d">dark red</span>, <span style="color:#f09595">pink</span> and <span style="color:#85b7eb">blue</span> segments together are the zero-solve candidates. <span style="color:#a32d2d">Dark red</span> and <span style="color:#f09595">pink</span> together are the upper bound of broken problems, and <span style="color:#a32d2d">dark red</span> alone is the lower bound.*

Breaking a problem is the easiest way to make it harder. We asked gpt-5.4 to compare each candidate with its parent, name the main source of the added difficulty (for example more steps, bigger numbers, or the problem became ill-posed), and say whether the candidate needs a new idea. Among candidates from the same parent, the one Qwen3-8B solves least often was labeled ill-posed in 38% of cases, against 24% for the others, while "needs a new idea" was 22% for both.

These broken problems are often contradictory or vague, so strong models do not agree on any answer, and the model often runs out of tokens on them.

This loop only selects. A proposer trained on the same signal puts the pressure into the generator itself.

## What should we do

The answer is not a better scalar to maximize. A "cleaner" solve rate, e.g. one that does not count truncation, only closes one cheap channel, and the pressure will flow to the next one, such as broken tasks. We are testing this directly and will report the results. What we suggest instead:

1. **Report what the failures are made of.** When you report or select by solve rate, also report the share of truncation, extraction failure and finished-but-wrong. This costs nothing, and Finding 2 shows it is a useful alarm.
2. **Treat the budget and the parser as part of the measurement.** Solve rate at 16k with strict parsing is a different number from solve rate at 32k with lenient parsing. Say which one you use.
3. **Check validity with evidence independent of the solver.** Use a certificate if the domain has one, or the agreement of strong models with the reference. Use it as a gate, not as a reward term. Otherwise it becomes the next thing to hack.
4. **Do not push to the extreme.** Sample within a range of solve rates instead of taking the hardest. In our hardening loop, the candidate Qwen3-8B solves second least often is solved 1.7 more times (of 8) on average than the least-solved one, and is labeled ill-posed 11 points less often.
5. **Audit what you selected, and stop when cheap failures go up.** If the share of broken or truncated tasks in your selection keeps growing, more pressure is only buying cheap difficulty.

## Conclusion

A low solve rate says the model failed, not why. Before treating it as a hard task, look at how the model fails. Sometimes the "hardest" task in the dataset is one the model solves every time.

## References

1. Yu et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
2. Wen et al. Light-R1: Curriculum SFT, DPO and RL for Long COT from Scratch and Beyond. [arXiv:2503.10460](https://arxiv.org/abs/2503.10460)
3. Lai et al. Verifier-Backed Hard Problem Generation for Mathematical Reasoning (VHG). [arXiv:2605.06660](https://arxiv.org/abs/2605.06660)
4. Huang et al. R-Zero: Self-Evolving Reasoning LLM from Zero Data. [arXiv:2508.05004](https://arxiv.org/abs/2508.05004)
5. Guo. Hard or Mislabeled? Failure Screens Enrich Vision Benchmarks for Label Errors. [arXiv:2611.19044](https://arxiv.org/abs/2611.19044)
6. Kwan et al. OpenSIR: Open-Ended Self-Improving Reasoner. [arXiv:2511.00602](https://arxiv.org/abs/2511.00602)
7. Lee et al. Learning to Generate Unit Test via Adversarial Reinforcement Learning (UTRL). [arXiv:2508.21107](https://arxiv.org/abs/2508.21107)
8. Zhang et al. Better LLM Reasoning via Dual-Play (PasoDoble). [arXiv:2511.11881](https://arxiv.org/abs/2511.11881)
9. Agentica. DeepScaleR-Preview-Dataset. [Hugging Face](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)
10. Qwen Team. Qwen3 Technical Report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
11. Hugging Face. Math-Verify. [GitHub](https://github.com/huggingface/Math-Verify)
12. Wang et al. Code-A1: Adversarial Evolving of Code LLM and Test LLM via Reinforcement Learning. [arXiv:2603.15611](https://arxiv.org/abs/2603.15611)
13. Pratt et al. Ask-E: An Environment for Calibrated Question Generation. [arXiv:2608.06933](https://arxiv.org/abs/2608.06933)
14. Wolf et al. Breaking the Solver Bottleneck: Training Task Generators at the Learnable Frontier (PROPEL). [arXiv:2606.18284](https://arxiv.org/abs/2606.18284)
15. Guo et al. GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators. [arXiv:2512.19682](https://arxiv.org/abs/2512.19682)
16. Luo et al. DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL. [Blog](https://pretty-radio-b75.notion.site/DeepScaleR-Surpassing-O1-Preview-with-a-1-5B-Model-by-Scaling-RL-19681902c1468005bed8ca303013a4e2)
