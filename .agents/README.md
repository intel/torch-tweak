<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Shared agent documentation

This directory holds the shared instructions, rules, and skills for every AI
coding agent working in this repository. It is IDE-independent and is the
single source of truth. IDE-specific directories only point here.

## Layout

### `rules/`

Project-wide engineering rules. Each rule is a plain Markdown file. Rules
define constraints and conventions an agent must follow while working on the
codebase.

### `skills/`

Repeatable workflows. Each skill lives in its own directory and contains a
`SKILL.md` file with `name` and `description` frontmatter, the Agent Skills
convention that most tools understand.

## Entry points

`AGENTS.md` at the repository root is the primary instruction file. It points
to the relevant files in `.agents/`.

| IDE | Entry point |
| --- | --- |
| Any agent that reads `AGENTS.md` | `AGENTS.md` |
| Kilo | `.kilo/kilo.jsonc` loads `.agents/rules/*.md` and discovers `.agents/skills` |
| Cursor | `.cursor/rules/00-project-integration.mdc` (always applied) points here |
| Claude Code | `CLAUDE.md` and the pointer skill in `.claude/skills/` |

An IDE-specific file may only add configuration that the IDE needs, such as a
rule scope, a skill path, or a pointer. It must not restate shared content.

## Using this directory

1. Read `AGENTS.md`.
2. Read the rules in `rules/` that apply to the task.
3. Select the skills in `skills/` that match the task.
4. Follow the instructions throughout implementation.
5. Do not duplicate shared documentation in IDE-specific directories.

## Adding content

- A rule is a new `rules/<topic>.md` file with a short heading and the
  instructions. Reference it from `AGENTS.md` or from the skill that needs it.
- A skill is a new `skills/<name>/SKILL.md` file with `name` and `description`
  frontmatter. Put the frontmatter first so every tool can parse it, then the
  SPDX header. Reference the skill by path from `AGENTS.md` when it should be
  used automatically.
