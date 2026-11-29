# Horizon — Standing Development and Education Policy (proposed v1.0)

Status: proposed for project-owner approval. Repository-wide policy; does not authorize a change to engine, Brain, deployment, research phase, or protected ref. Preserve HES-1.0 and HTS-1.0 verbatim as versioned source standards. The prospective education supplement below requires owner approval before changing an already locked protocol.

## 1. Architecture and authority

- One canonical Brain, one native neural substrate N, one continuous authenticated knowledge lineage. Isolated research copies and controls are not alternative serving Brains.
- Engine develops through engineering; Brain develops through education. Coded substrate and learned information are different objects.
- Preserve proven functionality. Fix demonstrated defects, extend bounded mechanisms, add missing mechanisms only with an evidenced functional need. Replacement requires evidence that extension is insufficient and compatibility/regression justification.
- Adapters convey observations, teaching evidence, actions and consequences. No task-specific answer logic, external predictor, manual insertion of solution weights, external knowledge store bypassing native inference, or external controller impersonating learned choice.
- No merge, canonical promotion, activation of paused stages, use of sealed evaluation data, or deployment without separate explicit owner authorization. This policy does not supersede project ownership/licensing restrictions.

## 2. Separate objects of evaluation

| Object | Standard | Question |
|---|---|---|
| Engine | [HES-1.0](HES-1.0.md) | Does the mechanism satisfy its mathematical and operational contract? |
| Education | [HTS-1.0](HTS-1.0.md) plus section 4 below | Were instruction, examples, correction, experience and evaluation adequate and authentic? |
| Knowledge | HKS (formal standard pending) | What knowledge has the Brain acquired, retained, generalized and reused? |

Issue independent verdicts; do not average them. HES may use fixtures with known solutions and controlled prerequisites to test mechanisms. Scores on specific educational subjects are not by themselves an engine verdict. A missing action route is an engine issue, not a lack of education. Insufficient evidence or an infeasible problem is not automatically mechanism failure. Historical knowledge retention is a compatibility gate, not proof of all knowledge quality.

## 3. Mandatory engineering procedure

Before implementation record the exact source revision and Brain lineage, functional contract, domain, preconditions, variables and units, derivation, numerical model (including floating-point and quantization when relevant), feasibility, conditioning, error propagation, stability, invariants, time/space complexity, alternatives, resource budget, predicted effects, falsification and acceptance gates. Fix the gates before measuring the candidate.

- Apply all 14 HES dimensions separately per mechanism. Use positive/negative controls, boundary cases, known-solution fixtures, property tests, causal interventions and regressions relevant to its contract. Distinguish functionality, partial coverage, untested and failed. Report empirical evidence separately from mathematical proof.
- Profile before optimizing; compare equal workload and resource budgets. Measure median and tail latency, throughput, CPU and allocation/peak memory as available, resource use by component, and end-to-end cost. State hardware, runtime, sizes, repeated measurements and limitations. Component speedup is not system speedup.
- Prefer semantically equivalent optimizations with deterministic cache invalidation, reuse and safe local evaluation. If numerical output changes, derive a valid error bound and prove relevant functional constraints. Reject speedups that weaken admission, provenance, retention, information precision, coverage, dependency checks, atomicity or replay. No arbitrary threshold relaxation.
- Integrate only independently justified changes. Use versioned operations so historical replay retains original semantics. Validate signed parameter bounds, atomic commit/rollback, crash recovery, race safety, restore, journal authentication and historical oracles. Record limitations rather than asserting all knowledge is safe.
- No changing mechanism just to reach a subject's RMSE or solving a specific curriculum item through engine code. No use of final education/transfer holdouts for engineering.

## 4. Mandatory prospective HTS supplement: guided corrective and transferable learning

### 4.1 Objective

Horizon must be educated, not merely exposed to datasets and repeatedly tested. The objective is cumulative ability: prior knowledge and experience should help acquire subsequent new knowledge with less instruction and effort at comparable quality, while maintaining prior valid knowledge. Independent discovery is useful as practice or evaluation, not a substitute for teaching when a reliable correction is available.

### 4.2 Required teaching cycle

For each subject or competency, lock the objective, prerequisites, curriculum, data, controls, budgets and metrics specified by HTS-1.0. Build instruction progressively from simple to complex. Carry the authenticated Brain forward; never restart education from an empty Brain just because a new subject begins.

1. Assess prior knowledge and identify prerequisites that can be reused. Teach missing prerequisites.
2. Demonstrate correct operation or relationship with factual examples and consequences.
3. Let Horizon attempt a new case using its own native operations.
4. If wrong, identify the error and the condition under which it arose. Provide the correct target, a justified alternative action or a contrast, and the observed or verified expected consequence. Teach the relevant relation, not just the final answer. If no unique correct action exists, teach valid alternatives and uncertainty. If the correction is not established, mark uncertainty and obtain evidence instead of inventing a label.
5. Bind this correction to the original pre-action context, action, outcome, cost, provenance and availability time. Deliver the information through a supported native learning interface; do not manually set weights or implement an answer rule. If the interface cannot convey or learn the needed relation, classify that as a concrete mechanism/representation blockage, not education completed.
6. Practice on varied new cases, with feedback and targeted re-instruction. Examine learning curves and actual native commits. Repeating identical rows or failed proposals is not automatically new experience.
7. Evaluate without teacher hints on disjoint development cases, including context shifts. Test stable mastery and retention using HTS-1.0. Continue correction as needed within a preregistered budget.
8. Teach a related but genuinely new lesson and test whether the previously acquired knowledge/experience contributes to more efficient learning. Evaluate a new family without assistance. Do not equate recall or faster inference with faster acquisition of new knowledge.

### 4.3 Native correction and counterfactual evidence

For decision or self-modeling education, distinguish the observed state, prediction, actual selected action, actual result, and alternative consequences. Use paired interventions on isolated copies of the same pre-action state if valid and feasible; otherwise explicitly label counterfactuals as model-derived estimates and their uncertainty. Do not present an unexecuted action as an actual native episode or credit it through an unsupported API. Demonstrations, supervised numerical targets and valid executed alternative episodes may supplement outcome-driven learning where supported. Reward or a scalar loss alone is not necessarily informative enough to teach the alternative. Corrections may use only information available for instruction at the correct time; no future outcome leakage into pre-action observations. A teacher may generate factual examples and evidence but cannot choose the action in an independent evaluation.

Minimum correction ledger: experience ID, parent episode, subject/context, pre-action observation hash and time, native output/action, actual outcome and error, intended valid target/alternative, evidence type (measured, analytic, estimated, uncertain), supporting provenance, feedback availability time, native interface/proposal, receipt, parameter/state change if any, and independent re-test reference. Keep teacher demonstrations, attempts, corrections, retries, and evaluation separate; account for all exposure and compute.

### 4.4 Transfer and learning-efficiency evaluation

Retain the HTS-1.0 independent evaluation requirements and existing locked thresholds. Start paired experimental arms from an authenticated common ancestor: (A) before corrective education; (B) after corrective education; (C) active matched control with comparable exposure/compute and conventional factual outcome instruction. Engine, target-learning curriculum, evaluation rules and available observations must match; use the same new target experiences per seed. Compare A/B/C on newly introduced material, not material already taught during B. Record all earlier education costs as well as target-lesson costs. The HTS target of at least 20% improvement in learning efficiency is not achieved by recall, reducing target quality, counting fewer accepted examples while hiding rejected ones, or excluding failed seeds.

Measure unique offered and effective Fit, demonstrations, corrections, attempts, time/compute, time or experiences to a pre-locked comparable mastery target, quality at equal budget, generalization, retention and positive/negative transfer. Keep censored runs and paired uncertainty. Retain at least three new families and six independent seeds per family where capacity permits, reporting any shortfall; use fresh families/episodes and sealed final transfer splits. A diagnostic ablation of learned information may support causal attribution if safe and appropriately controlled. Do not infer which prior knowledge was reused solely from faster learning; distinguish transfer evidence from the mechanism of transfer.

### 4.5 Failure classification

For every failure distinguish insufficient instruction/prerequisites, insufficient or conflicting information, deficient data coverage, immature or incorrect knowledge, unsuitable configuration, unsupported native operation, numerical/representation limitation, algorithmic failure on a feasible case, resource exhaustion, or inconclusive evidence. Use matched education/control or known-solution mechanism probes as appropriate. Do not rewrite a frozen engine during education to make a subject pass; pause and request a separately authorized engineering investigation when a mechanism defect is evidenced.

### 4.6 Protocol changes and data integrity

Preserve existing HTS-1.0 contracts, 17 design components, split separation, mastery rules, experience accounting, retention gates and target evaluation. Apply this supplement prospectively in a versioned program amendment, not retroactively as evidence that an earlier run used corrective instruction. Do not silently alter earlier budgets, curricula or locked holdouts. Never turn final holdout or transfer examples into corrections for the same confirmatory assessment. If a final dataset has influenced instruction, invalidate its independent status and create a fresh sealed evaluation before new claims. Continue from the last authorized authenticated education checkpoint only.

## 5. Research continuity and reports

Before work, read AGENTS.md, these standards, the current authorized program protocol and latest verified continuation registry. Authenticate branch, full commit/tree, Brain identity, sequence, native checksum, checkpoint and matching journal. Distinguish canonical, educational and experimental copies. Status, cursor, authorization and latest revision belong in the program registry, not hard-coded in permanent rules. A later file timestamp alone does not confer authority.

At every durable milestone record source and parent, assumptions, tests and negatives, exact budget, HES dimension verdicts, education/knowledge verdicts if applicable, independent retention results, artifact manifest, checksums, verified readback, and next uncompleted operation. Preserve source/bundle, dataset, receipts, checkpoint and journal. Continue from verified cursor rather than repeating completed work. An unverified upload or summary is not proof of successful restore/replay.

Use the existing AGENTS.md five-step report format; append independent HES/HTS/HKS status, scope, proof type, limitations and next action. Never claim implementation from a report alone or claim universal coverage from a finite test panel.

## 6. Policy governance

Use a versioned amendment and owner review for changes to these standards. No agent may silently weaken a standard or grant itself authority. For conflicts, respect explicit owner-approved scope, locked scientific protocols and preservation requirements; document conflicts and resolve prospectively. Existing historical protocols remain historical evidence. HKS remains pending formalization; do not invent a HKS PASS. A documentation merge, if separately approved, authorizes documentation only, not engine or Brain promotion.

Sources: existing root AGENTS.md; authenticated HES-1.0 and HTS-1.0 reproduced in this directory. Section 4 is the newly proposed education supplement; it is not evidence of prior implementation.
