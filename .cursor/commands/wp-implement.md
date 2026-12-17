# WP implement (step 4)

The text after this command names the milestone and WP. Implement the agreed plan.

Rules:
- Edit only the files the plan lists. Ask before touching anything else.
- Keep legacy defaults. Existing configs and callers must behave as before.
- Do not write to any artifact directory that the milestone bans; see its section in `ASSUMPTIONS.md`.
- Make the new tests pass without weakening, skipping, or deleting them.
- Validate inputs at the public boundary: rank and shape, Python and NumPy integers, booleans rejected where they make no sense.
- If you take a narrower reading of the spec, mark it in the code with a `# shortcut: ... upgrade if ...` comment and lock it with a test.

When done:
1. Run the plan's pytest commands and paste the summary line.
2. List the files changed, the decisions you made, and any shortcuts you left.

Do not commit. End with: `git commit -m "<WP>: implementation"`.
