# Test report

Status: core tests executed; live evaluation pending. See unit_tests.txt for actual output. The 25 questions in questions.json have expected answers and source IDs. No actual live answers or scores are claimed.

Run `python -m evaluation.run --live` to generate the detailed CSV. Review every supported answer for correctness, completeness and source support; mark grounded Yes/No. For unsupported questions verify the exact refusal. Treat API errors as errors, not correct refusals. Calculate grounded accuracy as correct supported answers / completed supported cases; refusal accuracy as correct refusals / completed unsupported cases. Report errors separately and record failure observations. Compare Hit@K, MRR and latency by retrieval mode. Threshold calibration on a separate development set remains a manual step.
