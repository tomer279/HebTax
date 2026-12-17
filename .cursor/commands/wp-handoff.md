# WP review hand-off (step 5 prep)

The text after this command names the milestone and WP.

Write `reviews/<milestone>-<wp>-handoff.md`, for example `reviews/m8-wp3-handoff.md`. Overwrite it if it exists, and change no other file. It must contain:

1. The WP name and the branch name.
2. The pytest output: run the plan's commands and paste the summary line and any failures in full.
3. The output of `git diff --stat main...HEAD`.
4. The changed files, one per line, as repository paths.
5. The decisions and shortcuts from the implementation, each with the file and line.
6. Anything left unresolved from the plan review.

Do not paste the full diff; the reviewer reads the files directly. End by printing the file path.
