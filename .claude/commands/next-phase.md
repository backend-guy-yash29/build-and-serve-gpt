---
description: Build the next phase of the project (model, tests, results, docs, exercises, study plan) following CLAUDE.md
argument-hint: "[phase number, optional]"
---

Build the next phase of this project, exactly as `CLAUDE.md` describes.

1. Read `CLAUDE.md` in full, then the "Status and plan" table, to find the next phase (or use phase $ARGUMENTS if given). Read that phase's spec at the end of `CLAUDE.md`.
2. Look at how the previous phase was done and match it: its model file, its tests, its concept doc, its exercises folder and its `STUDY_PLAN.md` sessions.
3. Check `git status` and `git branch -a`. Create the phase branch from the right base, as the Git workflow section says. Never commit to `main`.
4. Work through every step of "How to build a phase (definition of done)", in order. Keep a task list of the steps so progress is visible.
5. Every number in docs and the README must come from a real run, and every doc output from `scripts/show_doc_outputs.py`.
6. Finish with the full verification commands, commit, push the branch, and check CI.
7. Update the "Status and plan" table and "Lessons so far" in `CLAUDE.md`.
8. Report back: what was built, the measured results compared with earlier phases, anything surprising, the branch name, and what's next.
