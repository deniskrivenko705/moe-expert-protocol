# UEA MVP 0.1.0 — full loop + cascade

First public release of the **full engineering loop**: package → validate →
install → route → benchmark → telemetry, plus cascade runtime and token
accounting middleware.

Reproduce everything in one command (CPU, no GPU, ~4 s):

```bash
pip install -e . && uea demo --seed 13
uea demo --mode cascade     # + escalation to a stronger host
```

## Highlights

- **`moe-expert/1` package format**: manifest + behavioral passport + tests +
  checksums, JSON-Schema validation, sandbox policy (no executable code),
  license allowlist, audit log.
- **Compatibility classes A/B/C** — interchangeability within a class, not
  "any expert into any model": A (same-family LoRA) admitted today; B
  (cross-family via projection) gated on alignment coverage ≥ 0.9 + transfer
  evidence + provenance; C (full MoE expert transfer) rejected in MVP.
- **Anti-Goodhart paired criteria**: a passport may not claim general
  degradation measured on an empty routed subset; acceptance requires
  `general_safety_evidence ∈ {routed_subset, adversarial}`.
- **Verified on the synthetic acceptance harness**: domain 11.75% → 100%
  (+88.25 pp), general 0.00 pp degradation, routing accuracy 100%, cost per
  successful task 38.15 → 21.27 tokens (−44.2%), OOD param shift +86 pp.
  Honest negatives published: semantic shift −13.75 pp (router fails),
  injected-router harm −13.5 pp (quantified).
- **Cascade runtime** (`uea demo --mode cascade`): uncertain requests escalate
  to a stronger host within an explicit budget — 15.4% escalation, accuracy
  99.8% → 100%, cost 21.3 / **32.0** / 101.1 (cheap+expert / cascade /
  strong-only, strong = 5×).
- **AccountingMiddleware**: token accounting as a runtime layer — every call
  passes through it; `cost per successful task` with full flow breakdown.
- **109 tests**, CI on 3.10/3.12 including double-run determinism and license
  checks.

## What is NOT proven (read before citing numbers)

Real-host portability (no real LoRA expert on an open-weight MoE yet —
class B/C gates exist but transfer is unproven), trainable SLM router
(mask router fails semantic shift), vLLM/SGLang latency, per-token mixture
(budget > 1 computes mixture weights; the reference runtime applies top-1).
All numbers above are from the deterministic synthetic acceptance harness.
Roadmap with scoped entry points: [docs/ROADMAP.md](docs/ROADMAP.md).

MIT. Open-weight models and license-compliant artifacts only.
