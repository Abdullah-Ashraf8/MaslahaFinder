# MaslahaFinder Evaluation Benchmark: Labeling Notes (Issue #22)

> **STATUS: PENDING HUMAN LABELING.** The `proposed` and `final` columns in the label sheet below are a
> draft prepared from `procedures.json` (titles, authority, steps, required documents). They are **not** the result of
> two independent labelers. Do not submit until Labeler A and Labeler B have each filled their own column,
> the reported figures below are updated, and `pytest tests/test_eval_data.py` passes without skips.

## 1. Benchmark scope

- 28 queries in `queries.json`: 6 formal Arabic, 6 English, 6 Egyptian slang, 6 Franco-Arabic, 4 Boolean.
- Judged pool: 131 (query, procedure) pairs in `qrels.csv`. Each query's pool holds its relevant procedures plus
  hard negatives chosen because they share vocabulary, a prerequisite chain, or a confusable intent
  (e.g. `uni_excuse_deferral` for the slang query about postponing military service). Procedures outside a query's
  pool are treated as relevance 0 by the evaluator.
- Boolean queries are judged on the user's *intent* for the logical expression, not on whether the term is merely
  present anywhere in a procedure's text. A procedure that matches only because a required-document name mentions the
  term (e.g. a utility bill in `كهرباء أو غاز`) is a deliberate relevance-0 false positive.

## 2. Grading scale

| Grade | Meaning |
|---|---|
| 2 | The procedure directly answers the information need. |
| 1 | Related and useful (a prerequisite, a variant, or a neighbouring procedure the user would likely also need), but not the thing asked for. |
| 0 | Not relevant, including lexical look-alikes. |

## 3. Protocol

1. Each labeler works from `queries.json` and `procedures.json` only, in a private copy of the label sheet with the
   `proposed` and `final` columns removed, and fills only their own column (`labeler_a` or `labeler_b`).
2. Labelers do not compare notes until both have finished.
3. Agreement is computed over every pair in the sheet with unweighted Cohen's kappa over the three grades 0/1/2.
4. Every pair where A and B differ is discussed and resolved. The resolved grade goes into `final` in the sheet and
   into `qrels.csv`, and the pair is logged in section 5 with a one-line rationale.
5. Update the two "Reported" lines in section 4. `tests/test_eval_data.py` recomputes both from the sheet and fails if they differ.

## 4. Agreement results

Reported kappa (unweighted, grades 0/1/2): PENDING
Reported disagreements (pairs where A and B differ): PENDING

Target: kappa >= 0.6. If the first pass is below target, tighten the grade definitions in section 2, re-label the
affected queries independently, and record that here.

## 5. Disagreement log

| query_id | doc_id | A | B | final | rationale |
|---|---|---|---|---|---|

## 6. Label sheet (machine-readable)

```csv
query_id,doc_id,proposed,labeler_a,labeler_b,final
q01,proc_birth_cert_computerized,1,,,1
q01,proc_national_id_data_change,0,,,0
q01,proc_national_id_first,2,,,2
q01,proc_national_id_renew,0,,,0
q01,proc_passport_first,0,,,0
q02,proc_driving_license_renew,0,,,0
q02,proc_passport_first,0,,,0
q02,proc_passport_lost_replacement,1,,,1
q02,proc_passport_renew,2,,,2
q03,proc_military_exemption_cert,1,,,1
q03,proc_military_postpone_study,2,,,2
q03,proc_military_travel_permit,1,,,1
q03,proc_uni_enrollment_cert,1,,,1
q03,proc_uni_first_year_enrollment,0,,,0
q03,proc_uni_military_education_course,0,,,0
q04,proc_criminal_record,2,,,2
q04,proc_criminal_record_bilingual,1,,,1
q04,proc_driving_license_private,0,,,0
q04,proc_professional_syndicate_registration,0,,,0
q05,proc_driving_license_lost_replacement,1,,,1
q05,proc_driving_license_private,1,,,1
q05,proc_driving_license_renew,2,,,2
q05,proc_international_driving_permit,0,,,0
q05,proc_vehicle_license_renew,0,,,0
q06,proc_birth_cert_computerized,0,,,0
q06,proc_death_cert_bilingual,1,,,1
q06,proc_death_cert_computerized,2,,,2
q06,proc_inheritance_declaration,0,,,0
q07,proc_national_id_first,0,,,0
q07,proc_passport_first,2,,,2
q07,proc_passport_lost_abroad_laissez_passer,0,,,0
q07,proc_passport_lost_replacement,1,,,1
q07,proc_passport_renew,1,,,1
q08,proc_driving_license_lost_replacement,2,,,2
q08,proc_driving_license_renew,1,,,1
q08,proc_national_id_renew,0,,,0
q08,proc_passport_lost_replacement,0,,,0
q08,proc_vehicle_license_renew,0,,,0
q09,proc_mofa_doc_authentication,0,,,0
q09,proc_uni_grad_cert_duplicate,1,,,1
q09,proc_uni_graduation_cert,2,,,2
q09,proc_uni_transcript,0,,,0
q10,proc_chamber_commerce_license,1,,,1
q10,proc_commercial_register,2,,,2
q10,proc_commercial_register_renew,1,,,1
q10,proc_sme_enterprise_classification,0,,,0
q10,proc_tax_card_new,1,,,1
q10,proc_tax_card_renew_amend,0,,,0
q11,proc_birth_cert_bilingual,2,,,2
q11,proc_birth_cert_computerized,1,,,1
q11,proc_criminal_record_bilingual,0,,,0
q11,proc_marriage_cert_bilingual,0,,,0
q12,proc_uni_enrollment_cert,0,,,0
q12,proc_uni_first_year_enrollment,0,,,0
q12,proc_uni_hostel_application,2,,,2
q12,proc_uni_inter_transfer,0,,,0
q13,proc_criminal_record,2,,,2
q13,proc_criminal_record_bilingual,1,,,1
q13,proc_driving_license_private,0,,,0
q13,proc_professional_syndicate_registration,0,,,0
q14,proc_national_id_first,0,,,0
q14,proc_passport_first,2,,,2
q14,proc_passport_lost_abroad_laissez_passer,0,,,0
q14,proc_passport_renew,1,,,1
q15,proc_driving_license_lost_replacement,2,,,2
q15,proc_driving_license_renew,1,,,1
q15,proc_passport_lost_replacement,0,,,0
q15,proc_vehicle_license_renew,0,,,0
q16,proc_military_exemption_cert,1,,,1
q16,proc_military_postpone_study,2,,,2
q16,proc_military_travel_permit,1,,,1
q16,proc_uni_excuse_deferral,0,,,0
q16,proc_uni_military_education_course,0,,,0
q17,proc_driving_license_lost_replacement,0,,,0
q17,proc_national_id_first,0,,,0
q17,proc_national_id_renew,2,,,2
q17,proc_passport_lost_replacement,0,,,0
q18,proc_family_record,0,,,0
q18,proc_marriage_cert_bilingual,1,,,1
q18,proc_marriage_cert_computerized,2,,,2
q18,proc_passport_first,0,,,0
q18,proc_ration_card_add_dependents,0,,,0
q19,proc_military_exemption_cert,1,,,1
q19,proc_military_postpone_study,2,,,2
q19,proc_military_travel_permit,1,,,1
q19,proc_passport_first,0,,,0
q19,proc_uni_excuse_deferral,0,,,0
q20,proc_criminal_record,2,,,2
q20,proc_criminal_record_bilingual,1,,,1
q20,proc_driving_license_private,0,,,0
q20,proc_professional_syndicate_registration,0,,,0
q21,proc_national_id_data_change,1,,,1
q21,proc_national_id_first,0,,,0
q21,proc_national_id_renew,2,,,2
q21,proc_passport_renew,0,,,0
q22,proc_national_id_first,0,,,0
q22,proc_passport_first,2,,,2
q22,proc_passport_lost_abroad_laissez_passer,0,,,0
q22,proc_passport_renew,1,,,1
q23,proc_driving_license_lost_replacement,2,,,2
q23,proc_driving_license_renew,1,,,1
q23,proc_passport_lost_replacement,0,,,0
q23,proc_vehicle_license_renew,0,,,0
q24,proc_birth_cert_bilingual,1,,,1
q24,proc_birth_cert_computerized,2,,,2
q24,proc_family_record,0,,,0
q24,proc_national_id_first,0,,,0
q25,proc_national_id_renew,0,,,0
q25,proc_passport_first,0,,,0
q25,proc_passport_lost_replacement,0,,,0
q25,proc_passport_renew,2,,,2
q26,proc_military_exemption_cert,2,,,2
q26,proc_military_postpone_study,2,,,2
q26,proc_military_travel_permit,1,,,1
q26,proc_passport_first,0,,,0
q26,proc_passport_lost_replacement,0,,,0
q26,proc_professional_syndicate_registration,0,,,0
q26,proc_public_service_exemption_cert,0,,,0
q26,proc_uni_first_year_enrollment,0,,,0
q27,proc_bank_account_opening,0,,,0
q27,proc_chamber_commerce_license,0,,,0
q27,proc_electricity_meter_new,2,,,2
q27,proc_natural_gas_connection,2,,,2
q27,proc_ration_card_new,0,,,0
q27,proc_real_estate_contract_registration,0,,,0
q27,proc_tax_card_new,0,,,0
q28,proc_birth_cert_bilingual,2,,,2
q28,proc_criminal_record,0,,,0
q28,proc_criminal_record_bilingual,0,,,0
q28,proc_death_cert_bilingual,2,,,2
q28,proc_marriage_cert_bilingual,2,,,2
```