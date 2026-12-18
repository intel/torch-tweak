<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->
---
name: pr-comment
description: >-
  Analyzes and applies changes from GitHub PR comments and drafts review replies.
  Use when the user asks to apply comments from a PR (e.g., "apply comments from PR 123")
  or asks for a reply to a review comment.
---

# Process and Apply PR Comments

When asked to apply comments from a PR, the agent must analyze each comment, determine the best action, expand the scope if necessary, and draft responses.

## 1. Analyze and Decide Action

For each comment in the PR, evaluate whether the problem it addresses is real and significant. Decide on the most appropriate action:

- **Apply**: Implement the suggestion as requested.
- **Do not apply**: The suggestion is based on a misreading, is unnecessary, or would be detrimental.
- **Apply partially**: Implement only the valid parts of the suggestion.
- **Apply differently**: Solve the identified problem using a better approach than the one suggested.
- **Inspired action**: The comment points to a problem, but the actual fix is different from what was suggested.

## 2. Expand Action Scope

For every action decided (except "Do not apply"), check if the same or similar issue exists elsewhere:

- **Inside PR Scope**: If similar issues are found in locations that logically belong to the current PR (e.g., part of the same flow, mechanism, or feature being modified), expand the action to fix those locations as well.
- **Outside PR Scope**: If similar issues are found in locations that do not logically belong to this PR, do NOT apply the changes. Instead, list these locations in the final summary for the user's consideration.

## 3. Draft Responses

Prepare a response for every single comment, including those that were not applied.

- **Formatting**: Put every draft inside a **fenced code snippet** using GitHub-flavored Markdown. The user copies it verbatim.
- **Separation**: Reply to each review comment **separately**. Use clear headers naming the comment being answered.
- **Content**: Explain what was done (applied, partially applied, etc.) and why, referencing the code.

## 4. Final Summary

Provide a concise summary of the work:
- List the actions taken for each comment.
- Explicitly list any similar issues found **outside the PR scope** that were not fixed.

## Rules

1. Never post comments or edits to GitHub on the user's behalf. Only draft the text in the chat.
2. Drafts stay in this chat for the user to review and approve before posting.
3. Mimic the existing codebase style and conventions when applying changes.
4. If applying multiple comments that result in logically distinct changes, implement each change in a separate commit.

## Checklist

- [ ] Every comment has a corresponding reply in a fenced code block.
- [ ] Action scope was expanded for similar issues logically belonging to the PR.
- [ ] Issues outside the PR scope are listed in the summary, not applied.
- [ ] Nothing was posted directly to GitHub.
