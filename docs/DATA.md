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
| Seed | `0`. M2 draws the sample. |
| Unit | Article `id`, when M2 samples. |
| Card | https://huggingface.co/datasets/wikimedia/wikipedia |
| Legal | https://dumps.wikimedia.org/legal.html |

Native text is for language-internal metrics only. It never produces a Hebrew/English ratio.

## M2 domain slices

Domain slices are native Hebrew. They never produce a Hebrew/English ratio. Passage text stays out of git. Seed `0` for every domain. Target 200 accepted passages; a short source is kept and the shortfall is recorded.

### Encyclopedic

Same pin as the native track. No category filter. One passage per article.

### News

| Field | Value |
|---|---|
| Dump | `hewikinews-20261201-pages-articles.xml.bz2` |
| URL | https://dumps.wikimedia.org/hewikinews/20261201/hewikinews-20261201-pages-articles.xml.bz2 |
| Dump date | `2026-12-01` |
| SHA-1 | `7d97cc271ca02e10672821f4d00928ed3e523b23` |
| License | CC BY 4.0 |
| Namespace | 0, redirects skipped |
| Clean | Templates, wikilinks, and HTML tags stripped |

Hebrew Wikinews may yield fewer than 200 passages after the length filter. Category lines, bold marks, and `==` headings can remain.

### Legal

| Field | Value |
|---|---|
| Repo | `gkour/israeli_law` |
| Revision | `5f3bc03e4382b3a31c61d6f55657e5e208c705c4` |
| License | CC BY-SA 4.0 |
| Fields | `title`, `pageid`, `revid`, `wikitext` |
| Drop | Titles that contain `ספר החוקים הפתוח` and have no statute body |
| Clean | The publication-citation block (`ח:פתיח-התחלה` to `ח:סוגר`) is removed whole. `ח:חיצוני` and `ח:פנימי` keep their display text. Every other template `{{...}}` is stripped. Wikilinks kept as display text. HTML tags stripped. |

Leftover markup, and statute words that lived only inside a non-reference template argument, are a limitation of this slice. Section titles and numbers (`ח:סעיף`, `ח:תת`) are also lost.

### Medical

| Field | Value |
|---|---|
| Source | Native Wikipedia pin above |
| Categories | `קטגוריה:רפואה`, `קטגוריה:בריאות` |
| Members | Direct namespace-0 pages only. Subcategories are not walked. |
| Query date | `2026-12-23` |
| Id file | `configs/m2_medical_ids.txt` |
| Missing ids | An id absent from the 2023 snapshot is skipped |

This slice is encyclopedic medical prose.

### Conversational

| Field | Value |
|---|---|
| Dump | `hewiki-20261201-pages-meta-current.xml.bz2` |
| URL | https://dumps.wikimedia.org/hewiki/20261201/hewiki-20261201-pages-meta-current.xml.bz2 |
| Dump date | `2026-12-01` |
| SHA-1 | `197fcea379bded8526c20330bc417070bdc17dc2` |
| License | CC BY-SA |
| Namespace | 1, redirects skipped |
| Clean | Wiki markup, signatures, and timestamps stripped. Comment text kept. One passage per talk page. |

The pinned article snapshot has no talk pages, so this dump is a separate pin.

On `2026-12-23` the dump URL returned HTTP 404. Wikimedia says the v1 meta-current files are unavailable from day 7 of each month to the end of the month (UTC). The conversational slice is skipped for that reason. The pin stays.

### Code-mixed

Wikipedia passages from the native snapshot with at least one Hebrew letter (U+05D0–U+05EA) and at least one Latin letter, ASCII digit, or URL (`http://`, `https://`, or `www.`). Sampled independently of the encyclopedic 200. Id overlap with the encyclopedic slice is allowed and recorded.

### Niqqud

| Field | Value |
|---|---|
| Model | `dicta-il/dictabert-large-char-menaked` |
| Revision | `4dfc20b94565d7868e1c8c00bf039d38c071a062` |
| License | CC BY 4.0 |
| Load | `trust_remote_code=True` for this vocalizer only |
| Predict | Default, matres lectionis dropped |
| Ids | `{passage_id}_niqqud` on the encyclopedic passages |

The hosted Dicta Nakdan service is unused. `predict` rejects strings longer than the model window, so a long excerpt is vocalized in whitespace-separated chunks and joined.
