# WP close

The text after this command names the milestone and WP.

1. Find where this milestone records finished WPs: lines like `- **WP<n> (done).**` in the milestone's section of `plan.md`, or in the milestone walkthrough for older milestones. Follow the same format.
2. Add the entry. Keep each line to one or two sentences.
   - `**WP<n> (done).**` What changed, by file.
   - `**Decision.**` Choices made where the spec was silent, including any shortcut that departs from an `ASSUMPTIONS.md` lock.
   - `**Command.**` The pytest commands and their summary lines.
   - `**Numbers.**` Measured results, or `None.`
3. Change nothing else. Show the added lines.

## Commit and push

4. Check the branch with `git branch --show-current`. If it is `main` or `master`, stop: do not commit or push, and tell the user to switch to the WP branch.
5. Run `git status --short`. The only uncommitted change should be the file you edited in step 2.
   - If other files are modified or untracked, stop. List them and ask the user whether they belong to this WP. Do not stage them yourself.
   - Never stage anything under `artifacts/`, `data/`, `.venv/`, or a file that may hold secrets (`.env`, credentials, tokens).
6. Stage only that file and commit:
   `git add <file>` then `git commit -m "<WP>: close"`, for example `git commit -m "M9 WP0: close"`.
7. Push the branch: `git push -u origin HEAD`.
   - Never use `--force`, `--force-with-lease`, or `--no-verify`, and never push to `main` or `master`.
   - If the push fails (no remote, authentication, rejected because the remote moved), stop and paste the error. Do not pull, rebase, or merge to fix it; the user decides.
8. Report the branch name, the commit hash (`git log -1 --oneline`), and the push result.

Then name the next WP in the milestone's order, and remind the user that the branch still needs to be merged (PR or local merge) before the next WP starts.
