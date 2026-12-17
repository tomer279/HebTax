# WP plan (step 1, no edits)

The text after this command names the milestone and work package, e.g. `M8 WP3`.

Do not edit, create, or delete any file. Do not run anything that writes.

1. Find the WP section. Use `docs/milestone_<N>_plan.md` if it exists, otherwise `docs/milestone_<N>_walkthrough.md`. Also read the milestone's section in `ASSUMPTIONS.md` and its entry in `plan.md`, including the notes on WPs already done.
2. Read every file that the WP names, and the code those files call.
3. Reply with:
   - **Changes, file by file.** Mark each one EDIT or NEW. Show signatures and the key logic, not whole files.
   - **Tests.** Give each test's name, the fixture, the expected result, and which Done-when item it covers. Say which tests should fail on the current code.
   - **Files not touched.** List the files the WP rules out and confirm the plan leaves them alone.
   - **Spec vs code.** List every place where the spec is unclear, contradicts itself, or does not match the code. For each one, give the options and the one you propose.
   - **Commands.** Give the exact pytest commands to run afterwards, using `py -3 -m pytest ...`.

Keep it short enough to review in one sitting.
