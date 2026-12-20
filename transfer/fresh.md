# Prospective extension of the 7B order study

This specification covers new runs only. The initial sparse panels 8900 through 8903, earlier rate checks, and confidence diagnostics are exploratory. They are excluded from the following estimate. Preliminary training on the earlier panels had started when this specification was written.

## Primary contrast

Use consecutive generator seeds 8904 through 8915 inclusive. For each seed run Qwen2.5-7B, both initializations 20519 and 20520, and both random R0 and even M0 arms in extra/sparse_data.py. Keep 12 epochs and learning rate 0.0002, following transfer/fit.py. No early stopping or filtering of draws with particular gaps, fit levels or effect signs. This makes 48 runs.

Score all 240 rare-operation items in both orders, as on earlier draws. Average the paired change in correct first digits (even minus random, errors include invalid outputs) over the two initializations within each draw. Report the mean across 12 draws, the observed range and a central percentile interval from 20000 resamples with replacement of the 12 paired draw means using Python random.Random(5110). This is descriptive sensitivity to the finite generator panels, with common test structure, cycling offsets and fixed initializations. It says nothing about other tasks or model families. The directional prediction is a positive mean change. As secondary checks report full-string exact scoring, paired flips, gap-specific errors for both arms on the same records and seed-level variation. Retain every run.

## External boundary check

Use OpenFootball English Premier League full-time scores. Sample 80 tied and 80 untied matches from 2022-23 with fixed seed 5110. Ask how many goals a named team scored, for both teams in two phrasings. Change the order of the two labelled goal counts, keeping the identification of home and away fixed. The two questions for a team in each match use opposite orders. In a matched pair of tied and untied matches, use opposite assignments. Compare random, even, and both complementary concentrated allocations of informative matches across the two phrasings. For each allocation fit both initializations at the same 7B SFT budget as above. Evaluate the untouched base for reference.

Evaluate every 2023-24 match in both orders, both phrasings and both teams. Primary descriptive comparison is exact greedy digit plus EOS on untied matches, where the wrong side can be detected. Also report disagreements and ties separately. If order coverage matters here, concentration should harm accuracy relative to even placement. Familiar team names, explicit role labels and shared question semantics could instead make the model robust. This is a constructed extraction task on real scores, not a prediction benchmark or evidence about the training corpus of the base model.
