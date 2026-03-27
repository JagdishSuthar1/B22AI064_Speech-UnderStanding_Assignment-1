# Question 3: Ethical Auditing + Documentation Debt Mitigation

This folder contains an end-to-end implementation for:
1. Bias/Documentation audit of a public speech dataset.
2. Privacy-preserving biometric trait obfuscation.
3. Fairness-regularized ASR training loop.
4. Quality validation via DNSMOS/FAD proxies.

## Deliverables in this folder
- `audit.py`
- `privacymodule.py`
- `pp_demo.py`
- `train_fair.py`
- `evaluation_scripts/fad_proxy.py`
- `evaluation_scripts/dnsmos_proxy.py`
- `examples/src.wav`, `examples/transformed.wav`
- `audit_plots.pdf`
- `q3_report.pdf`

## Install
```bash
pip install -r requirements.txt
```

## Key Files
- `audit.py` - Dataset bias and documentation debt auditing
- `privacymodule.py` - Privacy-preserving voice transformation
- `pp_demo.py` - Demo with ASR content preservation validation
- `train_fair.py` - Fairness-regularized ASR training
- `evaluation_scripts/` - DNSMOS and FAD quality proxies
- `audit_plots.pdf` - Enhanced visualizations with color-coded debt metrics
- `q3_report.pdf` - Comprehensive ethical audit report

## Results
- **Documentation Debt**: 60% (gender/age/accent 100% unknown, locale fully documented)
- **Privacy Preservation**: 100% linguistic overlap maintained (ASR token preservation)
- **Audio Quality**: DNSMOS MOS ~4.76/5, FAD distance within acceptable range
- **Fairness**: Variance-regularized training reduces group-wise loss disparity
