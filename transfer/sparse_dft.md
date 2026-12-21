# Retrospective sparse DFT control

After seeing the SFT results, use all 12 original sparse draws 8904–8915 and both adapter initializations with DFT at the original 0.0002 rate. Use the exact random-order records and 480 updates. Compare test hits, training fit and order sensitivity within each draw and initialization. A matched optimization budget does not guarantee equal fit.

Also run 0.000025 DFT on four deliberately selected draws. Draw 8905 has no gaps, 8908 and 8915 have the two largest SFT placement gains and 8911 has a sign reversal across initializations. This sensitivity check uses the rate at which the dense DFT runs reached full fit. The four draws were selected after looking at SFT and do not estimate a population effect. No low-rate sparse SFT control or code sampling in this extension. Do not replace the original primary comparison.
