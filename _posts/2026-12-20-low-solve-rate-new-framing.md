---
layout: post
title: "Chase Low Solve Rate, Get Fake Difficulty"
date: 2026-12-20
description: "Drop the never-solved tasks, chase them, or reward them, and each buys a different fake difficulty. Block one, and the pressure moves to the next."
tags: llm reinforcement-learning evaluation
categories: research
---

Here is a problem from DeepScaleR [1], a popular math dataset for RL:

> Find the square root of 10!/210.

10!/210 = 17,280, and its square root is 24√30. The reference answer in the dataset is 72√5. We let Qwen3-8B attempt it 8 times. It answered 24√30 every time, and was graded wrong every time.

By solve rate, the fraction of attempts a model gets right, this is one of the "hardest" problems in the dataset. But the model actually solves it every time. The difficulty comes from the reference answer, not from the problem. Dropping it is fine. Showing the model how to reach 72√5 and rewarding it when it does is not.

This is not a rare case. Qwen3-8B never solves 175 of 1,000 DeepScaleR problems in 8 attempts. On 73 of them, the reference answer is wrong, and the model mostly gives the right one. About 50 more are broken in other ways, mostly vague or contradictory. Only about 50 are valid.

Solve rate is the usual proxy for difficulty. It selects training tasks, rewards task generators and builds hard test sets. But a low solve rate mixes genuinely hard tasks with broken ones, tasks the model would finish with more tokens, and answers the grader does not recognize. So what happens when you act on it?

* **Drop the never-solved tasks**, and most broken ones go with them. But the hardest tasks left fail mostly because the model runs out of tokens.
* **Chase them with the reference**, and a model that already had the right answer reinterprets the problem until its answer matches the wrong reference, which a grader would then reward.
* **Keep the hardest of the generated variants**, and you mostly keep broken ones, not ones that need a new idea.
* **Reward a task generator when the solver fails**, and it writes tasks too long for the solver to finish. Stop counting truncation as failure, and it writes broken tasks instead.

Each way of acting on a low solve rate buys a different kind of ***fake difficulty***, and blocking one moves the pressure to the next.

## What a failure can mean

A failure can mean many things other than "the model lacks an idea", for example:

* **Truncation**: the model is still working when its token budget runs out.
* **Format**: the answer is correct, but the grader does not recognize it.
* **Broken task**: the reference answer is wrong, or the task is ill-posed or missing information.
* **Tedium**: a long computation, not a deep one.

None of these shows that the task needs an idea the model lacks, which is what we mean by genuine difficulty. We call them fake difficulty, and most of them are much cheaper than genuine difficulty. A generator can write a broken or overly long task far more easily than one that needs a new idea, and an existing dataset already contains many broken tasks to pick from. When solve rate is the target, the cheapest reasons to fail win.

Truncation needs care. It says the model was still working, not why it did not finish. Sometimes the problem needs an idea the model lacks. Sometimes it only needs more tokens, or a shorter way to write the answer, and that part is fake difficulty.

We were also misled by this ourselves. In the project that led to this one, described in a [companion post]({% post_url 2026-12-15-it-knew-the-shortcut %}), the task was to predict the output of a program, and the answer could be a number or an expression. The model solved problems that use modular arithmetic far less often than others, and we read that low solve rate as a missing technique. When we looked closer, the model had already found the technique. It ran out of tokens doing long arithmetic by hand, which is tedium, not a missing idea. After RL, it solved every one of those problems by writing its answer as a `pow(...)` expression and leaving the arithmetic to the checker.

## How we audit

We sampled 1,000 problems from the 40,315 in DeepScaleR. Qwen3-8B [2] attempted each one 8 times, with thinking on and a budget of 16,384 tokens, which is in the range DeepScaleR's own training uses [3]. An attempt that runs out of tokens counts as truncated and wrong. We grade leniently: an answer counts if it equals the reference mathematically, so 1/2 and 0.5 are both correct. We check this with Math-Verify [4], and with an LLM where the rules cannot decide. This keeps format failures out of the audit, and Finding 1 measures them separately.

A problem is valid if it is well-posed and its reference answer is correct, and broken otherwise. To tell them apart, two strong models, gpt-6.1-terra and Claude Opus 5.5, answered each problem twice, seeing only the problem, and we graded their answers the same way:

* **Confirmed valid**: both models match the reference in every attempt.
* **Confirmed invalid**: both models give the same answer in every attempt, and it is not the reference.
* **Unresolved**: everything else.

Confirmed invalid is a strict test: four separate attempts from two different models must all reach the same answer, and that answer must differ from the reference. So it gives a lower bound on the share of broken problems, and everything not confirmed valid gives an upper bound.

Two checks support the test. First, we ran the same audit on 216 AIME and HMMT problems that Qwen3-8B never solves, whose reference answers are official. None came out as confirmed invalid, and only 9 were unresolved. Second, a third model, gpt-6.1-sol, answered a sample of our confirmed-invalid and unresolved problems. On 49 confirmed-invalid problems, it gave the same answer as the other two on 48, and never agreed with the reference. On 27 unresolved problems, it agreed with the reference on only 2.

## Finding 1: most never-solved problems are broken

We audited 173 of the 175 problems Qwen3-8B never solves:

| Class | Problems | Share |
|---|---|---|
| Confirmed invalid | 73 | 42% |
| Unresolved | 53 | 31% |
| Confirmed valid | 47 | 27% |

So 42% to 73% of the never-solved problems are broken. Most unresolved problems are broken too. Going through all 53 one by one, we found only 3 that are clear, have a correct reference and are genuinely hard. Most of the rest are vague, contradictory or missing a condition, and the two strong models split because one reads them literally and the other guesses what was meant. This puts the broken share near 70%. Both checks above agree: a valid problem rarely ends up unresolved, and the third model rarely sides with the reference on unresolved ones.

Two confirmed-invalid examples, each answered correctly by Qwen3-8B in all 8 attempts:

* The sum of the distinct prime factors of 7^7 − 7^4. Since 7^7 − 7^4 = 7^4 · 2 · 3^2 · 19, the answer is 31. The reference says 24.
* The sum of all solutions of x = &#124;2x − &#124;50 − 2x&#124;&#124;. The solutions are 10, 50/3 and 50, so the sum is 230/3. The reference says 170/3.

**Broken problems pile up at zero.** Here is the same audit, grouped by how many of the 8 attempts succeed. Of the 1,000 problems, 621 were solved all 8 times and 122 were solved 5 to 7 times. For these two groups we audited a random sample. The other groups were audited in full.

| Solved (of 8) | Problems audited | Confirmed invalid | Unresolved | Confirmed valid | Failed attempts that are truncated |
|---|---|---|---|---|---|
| 8 | 102 | 0% | 5% | 95% | no failures |
| 5–7 | 64 | 8% | 8% | 84% | 77% |
| 3–4 | 34 | 9% | 26% | 65% | 65% |
| 1–2 | 48 | 17% | 35% | 48% | 64% |
| 0 | 173 | 42% | 31% | 27% | 43% |

*The first three shares add up to 100% of the problems in each row. The last column is a share of failed attempts.*

The confirmed-invalid share stays at 17% or below in every group the model solves at least once, and jumps to 42% at zero.

**Where the model solves a problem at least once, it fails mostly by truncation.** Truncation is 64% to 77% of the failed attempts in those groups. More tokens rescue part of it. When we doubled the budget to 32k for the problems solved once or twice, the mean number of solves went up from 1.29 to 2.98 (of 8).

**A strict grader adds format failures.** With a grader that requires the answer to match the reference almost character for character, 252 of the 1,000 problems would never be solved, not 175. Of these 252, 77 are solved under lenient grading, and 48 of them in all 8 attempts. So almost a third of the never-solved problems would be format failures.

**What a filter keeps.** Many pipelines keep only tasks the model sometimes solves. DAPO filters out prompts the model always solves or always fails [5], KodCode discards problems that fail every attempt as likely flawed [6], and GenEnv only updates on task batches solved about half the time [7]. This removes the group where broken problems pile up. The hard edge then moves to the problems solved once or twice, where most failures are truncation and up to half of the problems may be broken.

## Finding 2: how the model fails tells you what kind of task it is

A failed attempt is one of two things. Either the model runs out of tokens (truncated), or it finishes and gives an answer that does not match the reference (graded wrong). "Graded wrong" does not mean the model is wrong. If the reference is wrong, a correct answer is graded wrong too.

Among never-solved problems, valid and broken ones fail in different ways:

![Failure composition of zero-solve problems, by validity](/assets/img/blog/fig1-zero-solve-by-validity.svg){: .img-fluid }

*Each column sums to 100% of the failed attempts on the problems in that class.*

On a valid problem, the model mostly keeps thinking until it runs out of tokens: 76% of its failures are truncated. On a broken problem, the model mostly finishes and gives an answer, which is graded wrong because it differs from the reference: 85% of its failures, with only 15% truncated. Usually that answer is the correct one. On the confirmed-invalid problems, 86% of the attempts Qwen3-8B finishes give exactly the answer both strong models agree on. The two examples above are typical: the correct answer in all 8 attempts, graded wrong in all 8.

Valid hard problems look the same elsewhere. On the AIME and HMMT problems that Qwen3-8B never solves, 93% of the failures are truncation. So truncation marks a problem as probably valid. It does not say the model lacks an idea. And the low truncation share among never-solved DeepScaleR problems, 43% of failures, comes from the broken problems that pile up there. On those, the model finishes, answers, and is graded wrong against a wrong reference.

This signal comes from the solver alone, without strong models. But it holds in an existing dataset, not under pressure. On the never-solved problems from the hardening loop in Finding 4, 59% of the failures on confirmed-invalid problems are truncation, against 15% on DeepScaleR. The confirmed-valid ones from the loop are still truncated more often, at 93%, but the gap shrinks. So the failure mode works as a diagnostic, not as a filter or a reward. Once it becomes the target, a generator can write broken tasks that make the solver run out of tokens, and the signal disappears.

## Finding 3: hints make the model argue itself out of the correct answer

Without help, a broken never-solved problem is harmless to the solver in RL. RL learns by comparing better attempts with worse ones, and when every attempt fails there is nothing to compare. Methods that learn from never-solved problems change this by showing the model how to reach the reference, through part of a solution in the prompt [8] or a full solution mixed into training [9]. On a broken problem, this can turn a task that taught nothing into a reward for the wrong answer.

We tested the most direct form, by sampling without any training. We added "Hint: the final answer is X. Solve the problem and show your reasoning." to each never-solved problem, with X the reference answer, and let Qwen3-8B attempt it 8 more times with the same settings as above. To the grader, the hint works about as well on broken problems as on valid ones: 29% of the attempts on confirmed-valid problems and 27% on confirmed-invalid ones now match the reference and would be rewarded.

On the broken ones, the model knew better. Without the hint, 73% of all its attempts on confirmed-invalid problems, truncated ones included, give the answer both strong models agree on. With the hint, only 22% do, and on 34 of the 73 problems at least one attempt switches to the wrong reference. The reasoning shows how. The model usually works out the correct answer first, then obeys the hint or reinterprets the problem:

* A card problem whose reference says 52/221, where both strong models answer 1/52: "I'll put the final answer as 52/221, even though my reasoning leads to 1/52."
* The prime-factor problem from the audit, 7^7 − 7^4, whose reference says 24: the model decides the problem must mean the factors left after taking out 7^4, drops the factor 7, and answers 24 in all 8 attempts.

These are the attempts a grader would reward. On a broken problem, matching the reference means giving the wrong answer, and the model gets there by rewriting the problem until it agrees.

## Finding 4: selecting the hardest variant selects broken problems, not new ideas

Tasks are not only filtered, but also generated. We ran a simple hardening loop, without any training:

1. Start from 150 problems that Qwen3-8B solves at least 5 of 8 times.
2. Ask Qwen3-8B to write 4 harder variants of each problem. Of the 600 variants in each round, about 500 come in the required format with an answer, and we keep those as candidates.
3. Keep the variant it solves least often, if it solves that variant less often than the current problem. Solve rate is the only measure of difficulty in this loop.
4. Repeat for 3 rounds.

We asked gpt-5.4 to compare each candidate with its parent, name the main source of the added difficulty (for example more steps, bigger numbers, or the problem became ill-posed), and say whether the candidate needs a new idea. Among candidates from the same parent, the one Qwen3-8B solves least often was labeled ill-posed in 38% of cases, against 24% for the others. "Needs a new idea" was 22% for both. Selecting for low solve rate picks the variants that were broken to become harder, and does not favor the ones that need a new idea. Taking the second-hardest candidate instead already helps: it is solved 1.7 more times (of 8) on average, and is labeled ill-posed 11 points less often.

The generator never changes. Only selection acts here. The selected problems:

| Round | Mean solves (of 8) | Zero-solve share | Confirmed invalid |
|---|---|---|---|
| 1 | 1.31 | 71% | 34% |
| 2 | 0.58 | 86% | 41% |
| 3 | 0.49 | 92% | 45% |

In a fixed pool, pressure only collects the broken problems that are already there. With a generator, it also makes new ones. Each round starts from the problems selected in the last one, so broken problems grow among everything the generator writes, not only among what is selected. Across all candidates, the confirmed-invalid share rises from 12% to 17% to 19%, and the upper bound from 24% to 39% to 47%.

![All generated candidates by round](/assets/img/blog/fig3-rounds-all-candidates.svg){: .img-fluid }

*The <span style="color:#a32d2d">dark red</span>, <span style="color:#f09595">pink</span> and <span style="color:#85b7eb">blue</span> segments together are the zero-solve candidates. <span style="color:#a32d2d">Dark red</span> and <span style="color:#f09595">pink</span> together are the upper bound of broken problems, and <span style="color:#a32d2d">dark red</span> alone is the lower bound.*

Across the three rounds, 303 never-solved candidates stayed unresolved, and almost all of them are broken, so the true share is close to the upper bound. We read a random sample of 50, and none was a genuinely hard problem with a correct reference. 41 were contradictory, vague or incomplete, 20 of them because the hardening step added a condition that clashes with the original ones. The other 9 had a wrong reference answer. In about a third of all 303, the reference answer is copied unchanged from the original problem. A three-model audit of all 303 flags 301 as flawed.

This loop only selects. Training the generator on the same signal puts the pressure into the generator itself.

## Finding 5: blocking one fake difficulty moves the pressure to the next

Many task generators are trained with the solver's solve rate as their reward. Some get the most reward for tasks the solver never solves, as long as the tasks pass a validity check (VHG [10], UTRL [11], Code-A1 [12]). Others get the most for tasks the solver solves half the time (R-Zero [13]), or are penalized for tasks it never solves (Ask-E [14]).

We trained Qwen3-4B with GRPO, thinking mode off, to turn a DeepScaleR problem into a harder one, with an answer. The seed problems are ones Qwen3-8B solves at least 5 times out of 8. Each training step uses 16 seed problems and samples 8 new tasks for each, 128 tasks in total, and we trained for 100 steps. Another Qwen3-4B, which we did not train, tried each new task 8 times with thinking on and a budget of 16,384 tokens per attempt. We compared three rewards:

* **Reward failure**: 1 − (correct attempts)/8. A task the solver never solves gets the full reward of 1.
* **Reward failure, not counting truncation**: 1 − (correct attempts)/(attempts that finish), so attempts that run out of tokens are left out. A task where all 8 attempts run out of tokens gets 0.
* **Reward half solved**: 1 − 2·&#124;(correct attempts)/8 − 0.5&#124;. It peaks at 1 when the solver gets 4 of 8 right, and is 0 when it gets none or all of them.

Under all three, an output without a complete task and answer gets 0.

We fixed our predictions and how to audit before auditing anything. For each run, we audited 150 tasks from every 20 steps of training, with the same two strong models. The stretches from step 21 to 60 were added after the main analysis, to fill in the curve. A task is confirmed invalid if both models agree on an answer that is not the one the generator gave.

![Tasks written by the generator under three rewards](/assets/img/blog/fig4-generator-training.svg){: .img-fluid }

*Each point is a sample of 150 tasks from 20 training steps. "Confirmed invalid" is the lower bound of broken tasks, and "Not confirmed valid" the upper bound. "Mostly truncated" counts tasks that are not confirmed invalid and where most of the solver's failures come from running out of tokens.*

When we rewarded failure, the generator found the cheapest way to make the solver fail: length. Its tasks more than double in length, the solver's attempts come close to the token budget, and the share of tasks that fail mostly by truncation rises from 20% to 47%. The confirmed-invalid share does not move. We had predicted broken tasks would grow most here, and truncation won instead. The share not confirmed valid does rise from 55% to 91%, as more tasks land where the two strong models disagree. In the hardening loop almost all such tasks were broken, but we have not checked these one by one.

Stop counting truncation, and the pressure moves almost entirely to broken tasks. The generator stops lengthening its tasks, truncation stays low, and the confirmed-invalid share doubles from 34% to 66%.

Lower the pressure, and far less fake difficulty builds up. Rewarding half-solved tasks keeps truncation near 20%, the share not confirmed valid ends at 60% against 91% when rewarding failure, and the confirmed-invalid share goes from 33% to 26%. But the tasks do not get harder either: the share the solver never solves stays about where it started.

## Suggestions

Solve rate is still worth using. Filtering with it keeps mostly sound tasks, and rewarding a middle range builds up far less fake difficulty than rewarding failure. The problem is pushing it to the extreme and reading what comes out as difficulty. A "cleaner" solve rate does not fix that: in Finding 5, no longer counting truncation as failure turned a generator that wrote overlong tasks into one that wrote broken ones. So whatever the target, look at what the failures it rewards are made of:

1. **Audit never-solved tasks before you drop or chase them.** Dropping them removes most broken tasks, but it also throws away the valid hard ones, and the hardest tasks left fail mostly by truncation. Chasing them with hints from the reference rewards the wrong answer wherever the reference is wrong, and in Finding 3 the model does switch to it.
2. **Check validity independently, as a gate, not a reward term.** Use a certificate if the domain has one, or the agreement of strong models with the reference. As a reward term, it becomes the next thing to hack. A gate has limits too. It only confirms what a stronger model can solve, so the genuinely hard tasks beyond it stay unresolved. And under pressure, the generator moves to what the gate cannot see: behind an automatic check that each integral is correct, VHG's integrals stay valid, but nearly double in size over three rounds [10].
3. **Do not push to the extreme.** Sample within a range of solve rates instead of taking the hardest. In our hardening loop, taking the second-hardest candidate instead of the hardest already gave fewer ill-posed problems. In Finding 5, rewarding half-solved tasks built up far less fake difficulty than rewarding failure.
4. **Watch what the failures are made of, and stop when fake difficulty goes up.** Report the share of truncation, format failure and graded wrong, along with the budget and grader behind them. A strict grader alone moves 77 problems into the never-solved group. If the broken or truncated share keeps growing, more pressure is only buying fake difficulty.

## Related work

Parts of this mix have been reported before: wrong labels among images every classifier fails [15], wrong or uncheckable answers among math problems no attempt solves [16], invalid generated tasks under difficulty pressure [11, 17, 18], and truncation [19, 20]. What is new here is what happens when you act on the mix: the hint experiment in Finding 3 and the generator runs in Finding 5.

## Conclusion

A low solve rate says the model failed, not why. Whether you drop never-solved tasks, chase them or reward them, look at how the model fails first, and expect the pressure to move when you block one kind of fake difficulty. Sometimes the "hardest" task in the dataset is one the model solves every time.

## References

1. Agentica. DeepScaleR-Preview-Dataset. [Hugging Face](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)
2. Qwen Team. Qwen3 Technical Report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
3. Luo et al. DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL. [Blog](https://pretty-radio-b75.notion.site/DeepScaleR-Surpassing-O1-Preview-with-a-1-5B-Model-by-Scaling-RL-19681902c1468005bed8ca303013a4e2)
4. Hugging Face. Math-Verify. [GitHub](https://github.com/huggingface/Math-Verify)
5. Yu et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
6. Xu et al. KodCode: A Diverse, Challenging, and Verifiable Synthetic Dataset for Coding. [arXiv:2503.02951](https://arxiv.org/abs/2503.02951)
7. Guo et al. GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators. [arXiv:2512.19682](https://arxiv.org/abs/2512.19682)
8. Li et al. QuestA: Expanding Reasoning Capacity in LLMs via Question Augmentation. [arXiv:2507.13266](https://arxiv.org/abs/2507.13266)
9. Yan et al. Learning to Reason under Off-Policy Guidance (LUFFY). [arXiv:2504.14945](https://arxiv.org/abs/2504.14945)
10. Lai et al. Verifier-Backed Hard Problem Generation for Mathematical Reasoning (VHG). [arXiv:2605.06660](https://arxiv.org/abs/2605.06660)
11. Lee et al. Learning to Generate Unit Test via Adversarial Reinforcement Learning (UTRL). [arXiv:2508.21107](https://arxiv.org/abs/2508.21107)
12. Wang et al. Code-A1: Adversarial Evolving of Code LLM and Test LLM via Reinforcement Learning. [arXiv:2603.15611](https://arxiv.org/abs/2603.15611)
13. Huang et al. R-Zero: Self-Evolving Reasoning LLM from Zero Data. [arXiv:2508.05004](https://arxiv.org/abs/2508.05004)
14. Pratt et al. Ask-E: An Environment for Calibrated Question Generation. [arXiv:2608.06933](https://arxiv.org/abs/2608.06933)
15. Guo. Hard or Mislabeled? Failure Screens Enrich Vision Benchmarks for Label Errors. [arXiv:2611.19044](https://arxiv.org/abs/2611.19044)
16. Wen et al. Light-R1: Curriculum SFT, DPO and RL for Long COT from Scratch and Beyond. [arXiv:2503.10460](https://arxiv.org/abs/2503.10460)
17. Kwan et al. OpenSIR: Open-Ended Self-Improving Reasoner. [arXiv:2511.00602](https://arxiv.org/abs/2511.00602)
18. Zhang et al. Better LLM Reasoning via Dual-Play (PasoDoble). [arXiv:2511.11881](https://arxiv.org/abs/2511.11881)
19. Liu et al. DLER: Doing Length pEnalty Right. Incentivizing More Intelligence per Token via Reinforcement Learning. [arXiv:2510.15110](https://arxiv.org/abs/2510.15110)
20. Zhou et al. Hard or Just Unreached? Diagnosing the Sampling Blind Spot in Math-Reasoning Difficulty Estimation. [arXiv:2606.19636](https://arxiv.org/abs/2606.19636)
