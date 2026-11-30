# Horizon — Standing Research & Engineering Evaluation Policy

> Status: active project convention. Applies to Horizon research, implementation, audit, testing, pull requests, and Work reports. This policy describes HOW to evaluate progress, not a claim that any mechanism is already proven.

## Primary rule: evaluate each mechanism against its own objective

Do not demand proof of Artificial General Intelligence (AGI), universal intelligence, or broad generalization when the current task is to implement or test an individual neural mechanism. A successful mechanism is a meaningful intermediate result even though Horizon as a whole remains a research project.

Evaluate in this exact order:

1. **Tujuan** — Mekanisme apa yang sedang dikembangkan? Jelaskan fungsi dan batas target.
2. **Implementasi** — Apakah mekanisme sudah diimplementasikan, terintegrasi ke neural Brain yang sesuai, dan benar-benar berjalan?
3. **Pengujian** — Apakah hasil memenuhi kriteria pengujian yang telah ditetapkan untuk mekanisme itu? Cantumkan metrik, baseline/kontrol, cakupan pengujian, dan kegagalan spesifik yang relevan.
4. **Keputusan** — **Diterima**, **perlu perbaikan**, atau **ditolak**, berdasarkan bukti terhadap target mekanisme tersebut. "Diterima" bukan berarti sempurna, final, atau membuktikan AGI.
5. **Langkah berikutnya** — Apa pekerjaan pengembangan konkret selanjutnya? Prioritaskan tindakan yang memperbaiki kekurangan terukur.

## Scientific precision without goalpost-shifting

- When tests pass, say clearly **which tests passed** and **what functionality was demonstrated**. Distinguish unit/CI/build success from experimental proof of learned functionality; do not overclaim either.
- State real limitations when they change the engineering decision, but do not append a generic `AGI belum terbukti` to every successful mechanism report.
- Discuss AGI-level claims only when the task explicitly asks for a whole-system AGI/capability evaluation or when a specific claim under review requires it.
- Do not retroactively change an agreed local acceptance criterion to an undefined universal-intelligence criterion.
- Mechanisms in the canonical Brain are **evolving**, not immutable or guaranteed final. They may be refined, replaced, or superseded with better evidence and engineering results.
- Preserve provenance and known limits when promoting researched mechanisms from the experimental repository into the canonical Brain. No blanket migration of unreviewed experiments.
- For native Horizon intelligence, distinguish **coded neural substrate/learning rules** from **learned representations, neural operations, and thought patterns**. Code should not silently hard-code the cognitive answer that a learning experiment is meant to demonstrate.

## Preferred report format

| Penilaian | Pertanyaan dan bukti yang perlu ditulis |
| --- | --- |
| Tujuan | Mekanisme apa yang sedang dikembangkan? |
| Implementasi | Apakah mekanisme sudah terintegrasi dan berjalan? |
| Pengujian | Apakah hasil memenuhi kriteria yang ditetapkan? |
| Keputusan | Diterima, perlu perbaikan, atau ditolak? |
| Langkah berikutnya | Apa perkembangan konkret selanjutnya? |

**Analogi pengarah:** Kita tidak meminta setiap batu bata membuktikan bahwa ia sudah menjadi rumah; kita menguji apakah batu bata itu menjalankan fungsi yang dibutuhkan untuk membangun rumah.

This is a reporting and acceptance standard for staged, falsifiable development, not permission to ignore failed experiments or fabricate results.


## Permanent Horizon standards (proposed supplement)

Read these repository-local standards before any Horizon research, engine implementation, training, audit or continuation:

- [Standing development and education policy](docs/standards/STANDING_DEVELOPMENT_AND_EDUCATION_POLICY.md)
- [Horizon Engine Standard — HES-1.0](docs/standards/HES-1.0.md)
- [Horizon Training Standard — HTS-1.0](docs/standards/HTS-1.0.md)

Treat engine quality, education adequacy, and learned knowledge quality as separate verdicts. Use mature mathematical design, equal-work profiling and performance optimization without degrading information or valid knowledge. Education must include demonstration, evidence-based correction of errors, varied practice, independent evaluation and prospective transfer tests; do not merely expose Horizon to datasets and test it. Learning must accumulate across lessons on the authenticated Brain lineage. The proposed supplement requires owner approval and a versioned program amendment before it changes a locked protocol. HKS is not yet formalized.

Always read the current authorized program protocol and authenticated continuation registry. This policy does not authorize engine changes, stage advancement, deployment, canonical promotion or merging. Preserve the existing policy above and its local acceptance criteria.

## Mandatory neural authority and knowledge responsibility

Engine provides universal mathematical laws, native learning operations, numerical calculations, structural dependency traversal and integrity safeguards. The neural network must learn cognitive knowledge and context-dependent decisions: what knowledge may be wrong, why, which evidence is credible or missing, what correction is justified, and when learning or maturation is needed. Do not encode these learned responsibilities as fixed task-specific decisions, hypotheses, truth labels, maturity scores or an external controller. Teacher demonstrations and verified corrections are legitimate HTS instruction, not proof of autonomous neural understanding. Contradictions do not automatically establish error. Preserve evidence, context, uncertainty and provenance; never silently replace historical evidence or valid knowledge.

Perform the Neural Authority & Knowledge Responsibility Audit specified in [standing policy section 1.1](docs/standards/STANDING_DEVELOPMENT_AND_EDUCATION_POLICY.md#11-neural-authority-and-knowledge-responsibility-mandatory-design-and-audit-rule) for every relevant change. Identify decision origin, native reachability, causal evidence, feedback, and remaining authority gaps in existing engineering reports. Preserve engine admission, mathematical contracts, resource limits and transaction integrity. Do not claim learned choice from forced execution. Keep reception and mature-knowledge use responsive while allowing useful additional computation for maturation. These rules do not authorize research-stage advancement, engine promotion, or merging.
