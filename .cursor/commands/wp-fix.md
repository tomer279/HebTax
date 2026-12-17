# WP review fixes (step 6)

The text after this command names the milestone and WP, and is followed by the review findings the user agreed with.

1. Apply only the findings listed. Do not fix anything else you notice; list it instead under "Noticed, not changed".
2. Add or adjust a test for each behavioural fix, so the test would fail without the fix.
3. Rerun the plan's pytest commands and paste the summary line.
4. Report each finding as fixed, partly fixed, or not fixed, with one line of reason for each.
5. Add any finding left as a shortcut or a follow-up to the hand-off file, if one exists.

Stop rule: this is review round 1 or 2. If the user says it is round 3, apply nothing; list the findings as follow-ups instead.

Do not commit. End with: `git commit -m "<WP>: review fixes"`.
