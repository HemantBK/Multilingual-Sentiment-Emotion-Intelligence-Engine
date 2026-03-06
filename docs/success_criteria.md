# Success Criteria

## Quantitative Targets

### Sentiment Classification (3-class: positive / neutral / negative)

| Language | Metric | Target | Baseline (Zero-Shot) |
|----------|--------|--------|---------------------|
| English (en) | Weighted F1 | >= 0.75 | TBD (Phase 6) |
| Hindi (hi) | Weighted F1 | >= 0.75 | TBD (Phase 6) |
| Spanish (es) | Weighted F1 | >= 0.75 | TBD (Phase 6) |
| French (fr) | Weighted F1 | >= 0.75 | TBD (Phase 6) |
| Japanese (ja) | Weighted F1 | >= 0.75 | TBD (Phase 6) |
| Hindi-English (hi-en) | Weighted F1 | >= 0.70 | TBD (Phase 6) |
| **Cross-lingual gap** | max(F1) - min(F1) | < 0.10 | TBD (Phase 6) |

### Emotion Detection (6 Ekman classes: anger, disgust, fear, joy, sadness, surprise)

| Metric | Target |
|--------|--------|
| Macro F1 (overall) | >= 0.60 |
| Per-emotion F1 (each) | >= 0.45 |

### Confidence Calibration

| Metric | Target |
|--------|--------|
| Expected Calibration Error (ECE) | < 0.10 |

### Code-Switching Improvement

| Metric | Target |
|--------|--------|
| Hinglish F1 with LoRA adapter vs. without | >= +5.0 points improvement |

## System Performance Targets

| Metric | Target | Environment |
|--------|--------|-------------|
| Single text latency (p95) | < 200ms | CPU (HF Spaces) |
| Batch (32 texts) latency | < 2 seconds | CPU (HF Spaces) |
| Cold start time | < 30 seconds | HF Spaces |
| Memory usage | < 8 GB | HF Spaces (16 GB limit) |
| Concurrent users (p95 < 500ms) | >= 50 | Locust load test |

## Quality & Engineering Targets

| Area | Target |
|------|--------|
| Test coverage (src/) | >= 80% line coverage |
| CI pipeline | All checks pass on every PR |
| Data validation | Great Expectations suite: 0 failures |
| Preprocessing determinism | Identical output on repeated runs |
| ONNX parity | < 1e-4 max absolute difference vs PyTorch |
| INT8 accuracy drop | < 1% F1 vs full-precision ONNX |

## Bias & Fairness Targets

| Metric | Target |
|--------|--------|
| Cross-lingual F1 gap | < 10% between best and worst language |
| Fairlearn MetricFrame audit | Documented for all 6 languages |
| Per-language confusion matrices | Generated and reviewed |
| Systematic bias patterns | Identified and documented |

## Portfolio & Documentation Targets

| Deliverable | Target |
|-------------|--------|
| README.md | Complete with badges, demo link, architecture diagram, results table, screenshots |
| Model card | Complete following Google's Model Card framework |
| Bias audit report | Published with findings and recommendations |
| API documentation | All endpoints documented with examples |
| Blog post | Published (Medium/dev.to) |
| Video walkthrough | 2-3 minutes, published |

## Definition of Done (Per Stage)

### Gate A: Data Ready (After Phase 5)
- All datasets downloaded, cleaned, and versioned with DVC
- Great Expectations validation passes
- EDA notebook fully executed with findings documented
- Feature store has tokenized data for all splits

### Gate B: Model Ready (After Phase 9)
- Best model meets F1 targets on validation set
- ONNX export verified (parity test passes)
- INT8 quantization verified (< 1% F1 drop)
- Model card written with final metrics
- All experiments logged in MLflow

### Gate C: System Ready (After Phase 13)
- API serves predictions correctly on all endpoints
- Gradio UI has all 5 tabs functional
- Docker container builds and runs
- Security checklist complete

### Gate D: Production Ready (After Phase 17)
- All tests pass with 80%+ coverage
- CI/CD pipeline works end-to-end
- Deployed on HuggingFace Spaces and accessible
- Monitoring detects simulated drift

### Gate E: Portfolio Ready (After Phase 21)
- README complete with live demo link
- Blog post published
- Video walkthrough recorded
- All documentation in place
- Cost analysis shows $0 operational cost
