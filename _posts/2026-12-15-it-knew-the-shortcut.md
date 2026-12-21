---
layout: post
title: "It Knew the Shortcut. It Just Couldn't Finish the Arithmetic."
date: 2026-12-15
description: "How a low solve rate convinced us a model lacked an idea it already had."
tags: llm reinforcement-learning evaluation
categories: research
---

We trained Qwen3-8B for 100 steps on problems it found hard. On 12 held-out problems of the same kind, it went from about 10 correct answers out of 96 to all 96. It had not learned a new technique. It had learned to write `pow(...)`.

This is the story of how we misread those problems, and what we should have looked at first.

## The setup

The task is program output prediction. The model gets a slow Python function and is asked for its value on an input far too large to simulate. To answer, it has to find a mathematical shortcut. The problems are written by a model too: Qwen3-8B poses each one, together with a fast program that computes the same value, which we use to check the answer. Answers can be an integer or an arithmetic expression such as `pow(a, b, m)`, which a program evaluates. Qwen3-8B then attempts each problem 8 times, with thinking on and a budget of 16,384 tokens.

## What we saw

When Qwen3-8B posed problems freely, it never used modular arithmetic: fast modular exponentiation, reducing exponents with Fermat's little theorem, geometric sums modulo m, composing affine maps. When we asked for these techniques by name, it wrote valid problems with them. Then it solved those problems far less often. Depending on the technique, it got 1.5 to 5.7 of 8 attempts right on average, against 6 or more for most other techniques.

Three more signals pointed the same way:

* Most of its failed attempts on these problems ran out of tokens, or were truncated.
* When we showed it the fast program, it mostly solved them.
* A stronger model, gpt-5.4-mini, solved almost all of them.

So we concluded that the techniques the model rarely uses by itself are exactly the ones it is bad at. It runs out of tokens because it searches for a shortcut it cannot find. Seeing the fast program gives it the shortcut. The stronger model finds it on its own. Everything fit.

## What we found when we read the attempts

**It had already found the shortcut.** In one run at 16k tokens, 80 of the 96 attempts on the 12 held-out modular arithmetic problems ran out of tokens. We read all 80. Every one of them was computing a modular power by hand, squaring and multiplying step by step. The model had recognized what the program computes. It could not finish the arithmetic.

An independent judge, gpt-5.4-mini, then read a sample of 72 failed attempts on these problems, with the fast program and the correct answer in hand. The sample takes 6 failed attempts per problem from three runs, two at 16k tokens and one at 32k, where more attempts finish. In 67, the model had found the right reduction and failed to finish the computation: 34 ran out of tokens and 33 made an arithmetic error. Only 3 missed the idea.

**The fast program gave away more than the shortcut.** For these problems, the fast program is often a single line, `return pow(a, b, m)`. It shows the shortcut, but it also shows that the answer can be written as a `pow` expression. Solving the problem after seeing it does not tell you which of the two the model was missing.

**Naming the technique did nothing.** We gave the model a calculator, then the calculator plus the name of the technique, then the calculator plus the fast program, all with 32k tokens. On the 12 modular arithmetic problems, it solved 38% of attempts with no help, 50% with the calculator, 51% with the technique name added, and 86% with the fast program. It already knew the technique. The calculator helped only a little, because the model rarely called it and kept computing by hand.

**The stronger model proves less than it seems.** gpt-5.4-mini may simply compute faster, or reach for an expression sooner. Its success fits a missing idea and fits long arithmetic equally well.

## What training taught

We then trained Qwen3-8B with RL on problems that use these techniques, for 100 steps. Within the first 25 steps, its training score rose from 0.34 to 0.94. Over the same steps, the share of attempts that ran out of tokens fell from 57% to 2%, and the average output, reasoning included, shrank from about 14,000 to 8,000 tokens.

On the 12 held-out modular arithmetic problems, 8 attempts each:

| Model | Correct, of 96 |
|---|---|
| Before training, 16k tokens | 6 and 13 |
| Before training, 32k tokens | 36 |
| After training on problems with other techniques | 46 and 53 |
| After training on these problems | 96 and 96 |

*Two numbers in a row are two evaluation runs with different random seeds.*

After training, all 96 answers were expressions like `pow(2, 819840, 1000000)`, which the checker evaluates. Before training, 3 answers used `pow`. The answer format had allowed this from the start, precisely so that the model would not have to do long arithmetic by hand. It had not been using it.

Training on problems with other techniques helped too, because some of those answers can also be written as expressions. Doubling the budget helped less: with 32k tokens the model finishes more attempts, but gets many of them wrong.

Writing an expression and leaving the arithmetic to the checker is a useful habit, but it is not the technique we thought we were teaching. And the first observation is still unexplained: the model never poses such problems by itself, and it is not because it cannot find the shortcut.

## The one problem that looked truly hard

One problem outside these 12 looked like a missing idea: the n-th Fibonacci number modulo 10^60. The model got it wrong in all 24 attempts across three runs, and in most of them it never reached a method that could finish. But it also scored 0 when we showed it the fast program. It understood the program, a fast matrix power, and then either wrote the function call itself as the answer or tried to put a loop into the calculator, which only takes arithmetic. So even with the idea in hand, it was stuck on execution and the answer format.

We did not find a single problem that was clearly hard because of a missing idea.

## Why we were fooled

Every signal we used is what a missing idea looks like. A low solve rate, running out of tokens, solving with the fast program in view, a stronger model succeeding: long arithmetic produces all four as well. None of them can tell the two apart. Reading the failed attempts can.

There is a second trap. When you keep only problems the model sometimes solves, as many RL pipelines do, problems that are stuck on an idea fail every time and get filtered out. Problems that are stuck on arithmetic sometimes come out short enough to pass, and they stay. Such a filter should favor tedium over ideas.

What we would do differently:

* **Read the failed attempts before naming the cause.** Check whether the model already reached the key step.
* **Check what a hint gives away.** A solution can reveal the answer format as well as the idea.
* **Raise the budget and loosen the answer interface before calling a problem hard.**

This experience is what started our work on solve rate as a training signal, described in [Chase Low Solve Rate, Get Fake Difficulty]({% post_url 2026-12-20-low-solve-rate-new-framing %}). There, the same pattern shows up at scale: a low solve rate mixes genuine difficulty with failures that are much cheaper, and pressure on solve rate finds the cheap ones first.
