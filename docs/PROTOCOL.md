# Protocol

The code contract is `src/hebtax/protocol.py`. M1 imports those functions and does not reimplement them.

## Encode

`normalize_sentence` applies Unicode NFC, then `str.strip()`. Internal whitespace stays, including repeated spaces. Punctuation stays.

Encode that string alone. `add_special_tokens` is false. No chat template, no BOS, no EOS.

`NORMALIZE_FORM` is `NFC`. NFD is an M1 ablation, not a second M0 mode.

## Round trip

A round trip passes when `normalize_sentence` of the decoded string equals the normalized sentence. A leading or trailing space that `str.strip()` removes passes. SentencePiece decodes often add that space. A missing character fails. An inserted internal space fails.

Failures are counted per tokenizer. The sentence stays in the table.

## Word

`split_words` runs on the normalized sentence. It drops characters whose Unicode category starts with `P`, then splits on whitespace. Empty pieces are dropped.

`don't` becomes one word, `dont`. `ג'ון` becomes `גון`. A prefixed Hebrew token such as `והילד` is one word. Hebrew therefore has fewer whitespace words than English for the same meaning. Fertility is language-internal. The headline number is the parallel token ratio.

## Bytes

Hebrew letters are 2 bytes in UTF-8. English letters are 1. Bytes per token is for byte-fallback analysis in M1. It is not a cross-language score.

## Splits

The claim split is `devtest`. The dev split is `dev`, for development and smoke only.

## Alignment

M1 joins `heb_Hebr` and `eng_Latn` on `id` inside one split. Ids missing on one side are counted and stop the run.
