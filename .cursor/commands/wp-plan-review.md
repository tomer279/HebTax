# WP plan review (step 2)

The text after this command names the milestone and WP. The proposal to review is pasted below it or attached.

Do not edit any file.

Read the WP section, its Done-when line, and the milestone's locks in `ASSUMPTIONS.md`. Then answer:

1. Does the proposal meet every Done-when item? Name the test that proves each one.
2. What is missing? Consider WP bullets with no test, and tests that would still pass on a wrong implementation.
3. What is risky? Consider input shapes, dtypes (Python vs NumPy ints), pads, edge cases, and what the next WP will pass in.
4. Does it touch any file outside the WP, or any banned artifact directory?
5. For each "spec vs code" item, what does the spec decide? If the spec says nothing, write "user decides" and do not pick for them.

Order the findings by severity, and keep extras separate from the Done-when items.
