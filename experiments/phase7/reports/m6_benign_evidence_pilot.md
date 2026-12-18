# Issue #39 archive follow-up and benign development pilot

The original blinded 100-row audit and the locked issue #37 benchmark are
unchanged. This follow-up used an accessible original archive shard to check
page context and build a small development-only pilot.

## Independent review status (2026-12-18)

This is a historical exploratory report, **not a qualified evidence corpus**.
The independently checked shard digest and 33 source ID/URL/date/label
matches reproduced offline; none were in the primary 100. The 25 supportive
and eight insufficient judgments could not be reproduced without the
original per-record review ledger. The pilot CSV and capture/review,
partition and overlap manifests were not available for independent
verification. The recorded counts and hash below are retained as historical
claims, not newly verified evidence. Do not use them to qualify the
independent benchmark or train/promote a model. Evidence-corpus qualification
is a separate #42 workstream.

## Additional archive evidence

The pinned PhreshPhish release `eca603e0ecd4f698f8d4d226c088659e72681239`
exposes archived HTML in `data/test-000.parquet`. The retrieved shard has
SHA-256 `9ae7908b64cc75669e4be4cbd0fec884ac2b3f4984211eacfbf013a2ada12851`.
It contains 33 issue #37 legitimate records outside the original audit sample.
All 33 matched the benchmark's source ID, label, URL digest, and observation
date. Offline title and heading review found page context supportive of the
publisher label in 25 cases and insufficient context in eight. No case
provided clear contradictory evidence. This convenience sample is specific
to one available shard.

## Separate development pilot

Screening took place without running any model. Review retained 20 of 26
previously unused PhreshPhish pages based on their archived site and page
context. An independent route using the CISA domain registry and Common Crawl
`CC-MAIN-2026-47` inspected 24 eligible government registrations and yielded
one qualifying query-bearing page. The archive record matched the indexed
URL, contained a 200 HTML response, and showed the registered agency's
context. The other 23 archive lookups did not yield qualifying evidence.

The development pilot contains one URL per registered domain. Its domains
were checked against the 27 historical inventories and all 6,000 issue #37
benchmark domains using the pinned full Public Suffix List. The historical
audit retains the 21 unresolved raw-feed records noted in issue #37. Train
and validation in this table are proposed development partitions.

| Stratum | Proposed train | Proposed validation |
| --- | ---: | ---: |
| Homepage | 5 | 1 |
| Single path | 3 | 1 |
| Deep path | 8 | 2 |
| Query bearing | 1 | 0 |
| Total | 17 | 4 |

The CSV SHA-256 is
`6802b1f8bbeadd8aa8cb6a4b9ab09203298dd51f4526da71f44724f30ed2b698`.
The scale and query coverage establish an intake pilot. The model comparison
in #41 requires a larger, representative benign training and validation
corpus and a fresh external holdout.

Archived sources:
[PhreshPhish release](https://huggingface.co/datasets/phreshphish/phreshphish/tree/eca603e0ecd4f698f8d4d226c088659e72681239),
[CISA domain registry](https://github.com/cisagov/dotgov-data/tree/cc49b72ee65d0c47fb2e5b68fb18c8b2a0a1f1e6),
and [Common Crawl index](https://index.commoncrawl.org/).
