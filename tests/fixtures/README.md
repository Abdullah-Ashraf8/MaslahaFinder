# Toy Corpus Golden Reference (`toy_corpus.json`)

Every number below was derived **independently** of `tests/fakes.py` (a standalone calculator using only `json` + `math`), then asserted in `tests/test_paths_and_models.py`. Later issues (#6 real index, #8 ranking, #10 chains, #11 Rocchio) must reproduce these values.

## 1. Corpus & tokenisation rule

- **N = 5** procedures: `proc_birth_cert`, `proc_criminal_record`, `proc_enrollment`, `proc_military_postpone`, `proc_national_id`; 6 taxonomy items.
- Fixture tokenisation (see `conftest.toy_index`): `title` = `title_ar.split()` + lower-cased `title_en.split()`; `required_docs` = the raw `required_doc_ids`; `authority`, `steps` (joined), `fees_and_time`, `legal_basis` = `.split()`. **No** normalisation or stemming (that is #4's job).
- **Field boosts (D1):** `title 3.0`, `required_docs 2.5`, `authority 2.0`, `steps 1.0`, `fees_and_time 1.0`, `legal_basis 1.0`.

## 2. Document statistics (D2: weighted length `dl_w = Σ W_f · len_f`)

| doc_id                   | `dl_w` | `doc_norm = sqrt(Σ (1+log10 tf_w)²)` |
| ------------------------ | ------ | ------------------------------------ |
| `proc_birth_cert`        | 44.5   | 5.7982682219                         |
| `proc_criminal_record`   | 47.0   | 6.1836992485                         |
| `proc_enrollment`        | 48.0   | 6.1983887904                         |
| `proc_military_postpone` | 48.5   | 6.2630574950                         |
| `proc_national_id`       | 53.0   | 6.4478020007                         |

`avg_doc_length = (44.5 + 47.0 + 48.0 + 48.5 + 53.0) / 5 = 48.2`

Worked example, `proc_military_postpone`: title `3 + 4 = 7` tokens × 3.0 = 21; required_docs 3 × 2.5 = 7.5; authority 3 × 2.0 = 6; steps 6; fees_and_time 5; legal_basis 3 → `21 + 7.5 + 6 + 6 + 5 + 3 = 48.5`.

## 3. IDF (`log10(N / df)`)

- `df = 1`: `log10(5/1) = 0.6989700043360189`
- `df = 2`: `log10(5/2) = 0.3979400086720376`
- `df = 4`: `log10(5/4) = 0.09691001300805642`
- `df = 5`: `log10(5/5) = 0.0` (TF-IDF) · BM25 `ln((5−5+0.5)/(5+0.5)+1) = 0.0870113769896297` (always > 0, D5)

## 4. Golden query: `["تجنيد", "بطاقة"]` (each `tf_q = 1`, expansion weight 1.0)

| term    | df  | idf (TF-IDF) | weighted tf per doc                                                                    |
| ------- | --- | ------------ | -------------------------------------------------------------------------------------- |
| `تجنيد` | 1   | 0.6989700043 | `proc_military_postpone` = 5.0 (title 3.0 + authority 2.0)                             |
| `بطاقة` | 2   | 0.3979400087 | `proc_national_id` = 4.0 (title 3.0 + steps 1.0), `proc_criminal_record` = 1.0 (steps) |

Query norm `‖q‖ = sqrt(0.69897² + 0.39794²) = 0.8043104609`.

| doc_id                   | TF-IDF cosine | BM25 (`k1=1.2, b=0.75`) |
| ------------------------ | ------------- | ----------------------- |
| `proc_military_postpone` | 0.2357404642  | 2.4573343261            |
| `proc_national_id`       | 0.1229308742  | 1.4564591294            |
| `proc_criminal_record`   | 0.0800102319  | 0.8844769904            |
| `proc_birth_cert`        | 0.0           | 0.0                     |
| `proc_enrollment`        | 0.0           | 0.0                     |

Expected ranking (both models): `proc_military_postpone`, `proc_national_id`, `proc_criminal_record`, then ties `proc_birth_cert`, `proc_enrollment` at 0.0 ordered by `doc_id` (deterministic tie-break `(-score, doc_id)`).

Cosine for `proc_military_postpone`: numerator `0.69897 × (1 + log10 5) = 1.18754`; denominator `0.80431 × 6.26306`; `1.18754 / 5.03749 = 0.23574`.

## 5. Prerequisite chain for `proc_military_postpone` (empty wallet)

Requires `doc_enrollment_cert`, `doc_national_id`, `doc_criminal_record`.

```
proc_military_postpone (5d, 40 EGP)
├─ doc_enrollment_cert  ← proc_enrollment (3d, 30 EGP)
│   ├─ doc_national_id  ← proc_national_id (7d, 50 EGP)
│   │   ├─ doc_birth_cert ← proc_birth_cert (2d, 25 EGP)
│   │   │   └─ doc_fee_receipt (no producer, manual)
│   │   └─ doc_personal_photo (no producer, manual)
│   └─ doc_fee_receipt (no producer, manual)
├─ doc_national_id      (already in the tree above)
└─ doc_criminal_record  ← proc_criminal_record (1d, 70 EGP)
    ├─ doc_national_id  (already above)
    └─ doc_personal_photo (manual)
```

| Quantity                                                                            | Value                                                                                                                                                                  | Why                                                                                                                                   |
| ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `total_estimated_days` (longest path, D10)                                          | **17**                                                                                                                                                                 | `5 + 3 + 7 + 2` via enrollment → national_id → birth_cert (the criminal-record branch is only `5 + 1 + 7 + 2 = 15`)                   |
| `total_sequential_days` (plain sum of distinct procedures)                          | **18**                                                                                                                                                                 | `5 + 3 + 7 + 2 + 1`                                                                                                                   |
| `total_estimated_fee_egp` (each distinct procedure once)                            | **215.0**                                                                                                                                                              | `40 + 30 + 50 + 25 + 70`                                                                                                              |
| `total_missing_docs` (every distinct non-owned document reachable, leaves included) | **6**                                                                                                                                                                  | enrollment_cert, national_id, criminal_record, birth_cert, personal_photo, fee_receipt (the last two have no producer: 0 days, 0 EGP) |
| `ordered_proc_ids` (topological, prerequisites first)                               | any order where `proc_birth_cert < proc_national_id < proc_enrollment < proc_military_postpone` and `proc_national_id < proc_criminal_record < proc_military_postpone` |                                                                                                                                       |

`17 ≠ 18` on purpose: a resolver that confuses the longest path with the plain sum fails the fixture.
