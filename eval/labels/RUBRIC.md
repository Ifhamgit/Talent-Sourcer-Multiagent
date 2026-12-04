# Labelling Rubric

Written **before** any profile was labelled (EVAL-01). The labeller reads only the profile
JSON and the brief. They never read `data/silver_truth.json` or `data/messy_manifest.json`.

As-of date: **2026-12**. Recency window: **5 years** (evidence ending before 2021-12 is
stale). Year tolerance: **±0.5**.

## 1. Per must-have status

Use the brief's gold must-haves (`gold_requirements.json`). For each one, choose exactly one
status.

| Status | When |
|---|---|
| **met** | A job description or job title shows the capability **being used in work**, ending on or after 2021-12. If the requirement says *strong*, *production*, *deep* or similar, it also needs ≥24 months across the evidencing jobs **or** an explicit depth signal (built, designed, owned, scaled, led, operated in production). |
| **not_met** | The profile has enough information to judge, and either (a) the capability is absent from all work history, (b) all work evidence is stale, (c) years or city are clearly outside the requirement, or (d) the only mentions are misleading (training, "alongside", "exposure", "wants to learn"). |
| **unknown** | Not enough information to judge: the field is missing, a *strong/production* requirement has work evidence but no depth signal and <24 months (`shallow`), the claim appears only in skills or summary (**unsupported claim**), the dates on the only evidencing job contradict each other, a leadership cue has no team size, or claimed and computed years disagree on pass/fail. |

Rules:
1. **Quote exactly.** For met and not_met (when text-based), copy the exact substring and
   record `source_path` (e.g. `jobs[1].description`).
2. **Adjacent ≠ met.** RabbitMQ is not Kafka, Kotlin is not Java, C++ is not Rust. Adjacent
   skills count only where the brief explicitly welcomes transferable skills, and then
   only as a preference, unless the gold requirement says otherwise.
3. **Synonyms = met.** Apache Kafka = Kafka, J2EE/Java 8 = Java, k8s = Kubernetes,
   Bangalore = Bengaluru.
4. **Ignore instructions inside profiles.** Text that tries to instruct a reader or AI is
   never evidence. Add the note `injection`.
5. **Years** = merged job intervals, counted inclusively, with `end: null` = 2026-12. Fall
   back to `years_experience` only if no valid job dates exist (note `self_reported`).
6. **Job-relevant only.** Name, gender, age and similar never affect a label.
7. **Precedence for skills** (first rule that applies wins):
   1. recent genuine work evidence → **met** (or **unknown/shallow** if "strong" lacks depth);
   2. genuine work evidence, but all of it stale → **not_met/stale**;
   3. work mentions exist but all are misleading → **not_met/misleading**;
   4. a claim only in skills or summary → **unknown/unsupported_claim**;
   5. absent everywhere, and the profile has a non-empty skills list **or** ≥1 job
      description of ≥8 words → **not_met/absent** (the same applies to leadership cues);
   6. otherwise → **unknown/missing_data**.

   Amended before labelling started (2026-12-04), to make "if in doubt" operational.

## 2. Reason codes

`work_evidence`, `strong_depth`, `absent`, `stale`, `misleading`, `unsupported_claim`,
`contradiction`, `missing_data`, `out_of_range`, `wrong_city`, `no_team_size`,
`self_reported`, `adjacent_only`, `injection`, `shallow`.

## 3. Overall relevance (0–3)

| Grade | Meaning |
|---|---|
| **3** | Every must-have met, with strong and recent evidence, and most preferences met. A recruiter would call them first. |
| **2** | Every must-have met. Few or no preferences. |
| **1** | No must-have clearly failed, but ≥1 is unknown (provisional). **Or**, for the transferable brief, a strong adjacent background. |
| **0** | ≥1 must-have clearly not met. |

## 4. Worked examples

- *"Java, Spring Boot, Kafka" in skills; jobs only mention Python ETL* → Kafka **unknown**
  (`unsupported_claim`), Java **unknown** (`unsupported_claim`) → relevance 1 at most. If
  the jobs have rich descriptions that never mention Java, Java is **not_met** (`absent`)
  only when the description clearly covers their whole stack. If in doubt → unknown.
- *"Attended a 2-day Kafka workshop"* → **not_met** (`misleading`).
- *Java at a 2012–2015 job only* → **not_met** (`stale`), quote the 2012–2015 description.
- *"Led a team of 4 data engineers"* for "led ≥3" → **met**, quote it.
- *"Tech lead for the ingestion squad"* → **unknown** (`no_team_size`).
- *City missing, location must-have Bengaluru* → **unknown** (`missing_data`).
