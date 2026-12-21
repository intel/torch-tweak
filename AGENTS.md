<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Agent notes

Shared instructions for every IDE live in this file and in `.agents/`.
See `.agents/README.md` for the directory layout and the per-IDE entry points.

A large change alters what the code does: a result, an error, saved data, file or device access, or how modules call each other.
A bug fix is large.
Judge the behavior, not the line count.
When unsure, ask what could break outside the lines you edited.
A rename, formatting, a comment, a docstring, a test-only change, or a refactor that keeps behavior is not large.
When you implement a large change, and when you review one, follow `.agents/skills/upstream-compare/SKILL.md`.

## After you change code

Before you treat the work as done, review the diff you just wrote.
Base that review on the five questions in `.agents/skills/python-review/SKILL.md`.
For each change, answer those questions and apply the checklist in that same file.
When the change is large, also follow `.agents/skills/upstream-compare/SKILL.md`.
Apply the fixes. Then read the diff again.
Stop when a second pass finds nothing new.

Editing tests also follows `.agents/rules/unit-tests.md`.
Builds, tests, and demos follow `.agents/rules/local-env.md`.

## Group review

When the user asks for a group review, follow `.agents/skills/group-review/SKILL.md`.

## Language models

Language models are a niche use of Torch Tweak.
vLLM and other frameworks built for them serve them better.
When support for a language model alone would make the code much more complex, weaker support for it is acceptable.

## Changelog

A pull request does not edit `ChangeLog.md`.
The release writes that file.
`RELEASE_STEPS.md` says how.
Each entry is one or two lines, and only for a change a user of the library can see.

Edit `ChangeLog.md` on another pull request only when the user asks for an entry there.
That entry is still one or two lines.
