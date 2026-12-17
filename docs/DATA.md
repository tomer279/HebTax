# Data

M0 commits these pins and does not commit article or sentence text.

## Parallel track

| Field | Value |
|---|---|
| Repo | `openlanguagedata/flores_plus` |
| Revision | `cc95975e3c0cf80679291780d5f9ce9eb73ba2de` |
| Pin | The Revision row above. The card's "version 5.0" label is not the pin. |
| License | CC-BY-SA-4.0 |
| Gate | Gated. Accept the terms on the dataset page while logged in. |
| Configs | `heb_Hebr`, `eng_Latn` |
| Text field | `text` |
| Join field | `id` |
| Claim split | `devtest` (1,012 sentences per language on the dataset card) |
| Dev split | `dev` (997 on the dataset card). Development and smoke only. |
| Not used | `facebook/flores` |

The dataset card describes the English side as source text from Wikinews, Wikijunior, and Wikivoyage, translated into the other languages. Hebrew on this track is translationese.

## Native track

| Field | Value |
|---|---|
| Repo | `wikimedia/wikipedia` |
| Config | `20231101.he` |
| Revision | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` |
| License | CC BY-SA 3.0 and GFDL (HF card for 20231101.he) |
| Gate | No terms gate. |
| Split | `train` (333,874 articles on the dataset card) |
| Fields | `id`, `url`, `title`, `text` |
| Seed | `0`. Reserved for M2. This milestone does not draw a sample. |
| Unit | Article `id`, when M2 samples. |
| Card | https://huggingface.co/datasets/wikimedia/wikipedia |
| Legal | https://dumps.wikimedia.org/legal.html |

Native text is for language-internal metrics only. It never produces a Hebrew/English ratio.
