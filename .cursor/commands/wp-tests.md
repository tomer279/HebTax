# WP tests first (step 3)

The text after this command names the milestone and WP. The agreed plan is the latest reviewed proposal in this chat, or it is attached.

1. Write only the tests from the agreed plan. Do not change any non-test file.
2. Keep imports inside each test function, so a missing symbol fails that test rather than the whole file.
3. Use named constants instead of magic numbers, give the module a docstring listing every test, and keep the tests hermetic: no checkpoint and no network.
4. Run the new test file, then run it together with the milestone's existing tests.
5. Report which new tests fail on the current code and why. Each failure should be the intended one, not an import error, unless the symbol doesn't exist yet.
   If a test cannot fail yet (for example a new config flag), show that it passes with legacy defaults.

Do not commit. End with: `git commit -m "<WP>: tests"`.
