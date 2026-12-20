# When does swapping two fields reveal a confident mistake?

A 7B model changed its answer on 654 of 960 input swaps when only one order had informative examples. In at least 447 pairs both conflicting digits cleared a 99% threshold. Random and even assignment both covered every order in the original study.

## Quick start

Use Python 3.12 or 3.13. From the repository root run

    python reproduce.py

The CPU replay checks SHA-256 digests, scores the original and follow-up experiments, and verifies the extra analyses. Check the output against expected.txt. Model training is optional and requires GPU resources. For a fresh checkout the first run fetches two small official EvalPlus releases and verifies their SHA-256 hashes. No generated program is executed. For an offline replay, place HumanEvalPlus.jsonl.gz (v0.1.10) and MbppPlus.jsonl.gz (v0.2.0) in a separate folder and run python evaluation/bench.py /path/to/folder before the replay. The release URLs are pinned in evaluation/bench.py. Test cases and canonical solutions are not redistributed here.

## Additional evidence

The post-review learning-rate sweep uses Qwen2.5-1.5B with the same two initializations as the follow-up. The two runs at 0.0002 were already present. The four new runs halve or double that rate. All use the existing R0 records, optimizer and 480 updates. At 0.0004, both runs scored 228/480 but one changed on all 240 swaps while the other never changed. The runner in extra/score_extra.py reports both exact and first-digit accuracy, counts two-character responses separately, and checks the first-position and fixed-X rules without wrapping.

Run optional retraining from the repository root with an existing base checkpoint and an unused output folder.

    python extra/train_extra.py /path/to/Qwen2.5-1.5B new_rate_runs

Pass@1 and pass@8 intervals use 20,000 paired resamples of the 32 problems, with both seeds and the completions kept together. They are descriptive sensitivity checks for a selected task panel. They do not measure uncertainty over model training or the complete benchmark. The extra studies use the fit checks and only two-order field evaluation, without further code sampling. The baseline and data-transfer analyses remain separate.

Two more data seeds with two informative records per name test whether random allocation leaves gaps. The same records and labels are used within each seed. See extra/sparse_plan.md for the prespecified within-panel comparisons and extra/sparse_data.py for the paired checks.

    python extra/train_sparse.py /path/to/Qwen2.5-1.5B new_sparse_runs

## Reviewed report

The one-command replay also runs audit.py. Table 1 and Figure 1 use the original experiment. Table 2 uses the same predictions and the digit-margin metric. The associated branch-by-branch exact counts are reported separately. Table 3 and Figure 2 use the two-seed follow-up. Table 4 breaks down evaluation on 512 sampled completions per training condition per size. The evaluator returns a validity indicator if a solution is a supported return statement that can be evaluated on all inputs. Conditional accuracy uses only those evaluable completions. The sets differ across methods. Token counts exclude the end marker and include all eight samples per task per seed, including failures.

The sensitivity calculation holds the training runs fixed. It resamples ten base digits with replacement using Python random.Random(5110), keeping both orders, all three variants, all policy names and all four concentrated branches together for each digit. Values at sorted ranks 500 and 19,500 of 20,000 replicates form the central 95% range. The ten digits exhaust this task's base values. This is a reweighting diagnostic, not a population confidence interval for generalization across training sets or models.

For m informative pairs per alias pair, there are two assignments out of 2**m placing all the unequal records in a single order. The four alias pairs each use their own fair coin sequence. The probability calculation covers m=2, 4, and 10. Only m=2 and m=10 were used in training. The positional controls are deterministic comparisons with the archived predictions. The first follow-up held the rate fixed. The additional 1.5B sweep is reported separately.

## Follow-up design

Read extension/plan.md for the decision rule before training. The data generator is the same one used in the original experiment. Only mapping 0 is used here. The R0 and D0 runs use exactly the same random allocation. M0 is even. H0 is concentrated. The published DFT variant follows [Wu et al.](https://arxiv.org/abs/2508.05629). Only the supervised digit and EOS token receive loss. The relevant update is in extension/kernels.py, in batchloss and train_big. See training.diff for the differences from the original kernels. Mean unweighted cross-entropy, entropy, mean weight, supervised token count and gradient norm are logged per update. At epochs 2, 6 and 12 we score the 640 training labels among ten digits and record greedy completions for the first 32 training prompts. The printed length probe excludes EOS. Digits are generated without a constrained vocabulary. The same initialization restarts each method, with a fresh optimizer. The order of the four runs reverses for the second seed.

Each run has 480 primary answers on 240 records. These are the same records under both seeds. The broader rewrite has one prompt per record. The rule check in evaluation/positional_prediction.md was motivated by the first 1.5B DFT trace, before reading the second DFT run. The position test uses all 960 prompts (including the more frequent operation) for each run. Candidate answers are matched to the actual named digits. This check is exploratory.

## Code tasks and interpretation

The fixed subset has 23 MBPP+ and nine HumanEval+ items. These tasks were used previously as a diagnostic on different adapters. They are a restricted subset of [EvalPlus](https://github.com/evalplus/evalplus), with short canonical return expressions supported by the included interpreter. The prompts are adapted to ask for one return statement. No code examples enter this training set. Ground truth is never passed to the model. The prompts include only the examples already present in their task text. The course study makes no claim about pretraining contamination or the full benchmark.

The prompts and IDs are in extension/prompts.json. The test inputs, function argument names, tolerances and reference functions are reconstructed in evaluation/tests.json.gz. The base and plus cases are concatenated. The restricted AST interpreter in evaluation/limited.py handles a bounded subset of expressions. It does not import, compile or execute generated Python programs. Submissions outside this syntax, missing return statements, interpreter errors and failed tests count as zero. There are 10,044 test inputs over all 32 tasks. The matching rule uses exact type and value for non-floats and the supplied tolerance or 1e-7 for floats. This is a local measure with a restricted correct-answer space.

Greedy accuracy, sampled pass@1 and sampled pass@8 are separate. For each problem we sample eight completions in order, grouped in contiguous blocks of eight. Pass@1 equals total successes divided by 256 for a run. Pass@8 divides the number of problems solved at least once by 32. We average rates over the two adapter seeds. The base appears once. Sampling seeds are shared, so the scores are paired descriptive summaries. Do not merge both seeds into a single set of sixteen attempts. The detailed JSON reports successes per task for both sampling and greedy decoding.

## Files and GPU rerun

Each supplement data directory holds base.gz and eight independent gzip-compressed JSON records. They contain checkpoint and script hashes, the runtime environment, generated text, output lengths, stop flags, training logs, best tokens, digit log probabilities, times and memory. The base model was evaluated once on code only. Training seconds cover fitting, periodic fit scans and length probes after resetting CUDA peak statistics. Peak memory is the maximum allocated CUDA tensor memory over this interval. Total seconds add final evaluation but exclude environment preparation, initial checkpoint loading and creation of the shared initialization. Timings are machine-dependent.

Use the base model snapshots in original/README.md. The exact file digests are under extension/1.5B.json and extension/7B.json. Keep original line endings when checking hashes. Run these commands only in a suitable GPU environment with a fresh output directory for each run. They load only local weights. Model weights and cloud controllers are excluded.

Qwen2.5-1.5B used Python 3.13.7, torch 2.8.0+cu128, CUDA 12.8, transformers 4.57.2, numpy 2.3.2 and NVIDIA GeForce RTX 5060 Laptop GPU.

    python extension/run.py 1.5B /path/to/Qwen2.5-1.5B rerun_local15
    python evaluation/grade.py rerun_local15

Qwen2.5-7B used Python 3.12.3, torch 2.8.0+cu128, CUDA 12.8, transformers 4.57.3, numpy 2.3.2 and NVIDIA GeForce RTX 4080 SUPER.

    python extension/run.py 7B /path/to/Qwen2.5-7B rerun_cloud7
    python evaluation/grade.py rerun_cloud7

The input comparison used all 1,920 training rows across R0, H0 and M0, all 1,440 field evaluation prompts, 32 code prompts and ten digit labels. On Transformers 4.57.2, a config-reading error required isolating the four tokenizer files. Token IDs from Qwen2TokenizerFast and the raw tokenizer.json agreed on all 3,402 strings. See evaluation/token_audit.json. The supplementary runs should be compared within their own hardware and software environment. Repeating a seed across different GPU models need not reproduce every generated token.

## Figures

Install matplotlib for the optional charts. From an empty figure output directory run the two scripts below, using absolute paths to the extracted folders. Figure PDFs are already present in the separate LaTeX archive.

    python /path/to/original/figures.py
    python /path/to/evaluation/panels.py

The training and entropy figures show means over equal-size batches. The supplement uses the same 40 batches per epoch for each method. The reported data include negative results. No choice of branch or seed was made on the basis of final code accuracy.

## Paired edits and sparse results

The two initial sparse panels gave 423 vs 480 and 470 vs 478 correct calls for random vs even placement. On the coordinates with gaps under the random baseline, the net reduction in errors was 62 out of 65 overall. These are two constructed panels, not a population effect. extra/edits.py checks the three responses per record in each order. It keeps non-digit responses in a separate category. At twice the learning rate, the second initialization never flipped yet followed the other field in 72 of 160 triples. Standard library only. To regenerate the four-panel learning curves, run evaluation/panels.py with matplotlib installed.

## Fixed replication and format diagnostics

Commit 2f4f4d5 records the next data draws and adapter seed before their generation. The four sparse comparisons pair seeds 8900 and 8901 with initialization 20519 and seeds 8902 and 8903 with initialization 20520. That original four-draw design was not fully crossed. The additional check below completes a crossed block on the last two draws. For the later pair, run the command below with local model files and a new destination. Use extra/sparse_data.py to verify that matching is within a panel. extra/gaps.py dumps the error count per unsupported name and order under both assignments. All data seed and initialization combinations are kept. Only 1.5B is used for the sparse tests.

    python extra/replicate.py /path/to/Qwen2.5-1.5B new_replication

The exploratory code check pairs both outputs by problem, seed and draw index. The raw comparison counts unsupported outputs as errors. A second comparison restricts to the subset where both completions can be evaluated. A third extracts the first line beginning with return followed by a space, after stripping surrounding whitespace. No second attempt or syntax fix is allowed. A paired bootstrap first samples entire problems and then recomputes aggregate differences with both seeds and all attempts retained. A selected intersection cannot establish a causal difference in reasoning.

Times in the tables refer to the recorded devices. The original panel includes loading and evaluation, while the additional timings cover training and fit checks. The per-run results also record total time. The primary study did not log peak memory. The follow-up peak is allocated tensor memory during fitting, excluding final evaluation.

Replication results on the two later seeds were 469 vs 474 and 465 vs 477 correct calls (random vs even), each out of 480. All 5 net gains in 8902 came from gap coordinates. In 8903 the reduction was 4 inside vs 8 outside, so the location prediction did not hold for every panel. Overall, error counts went from 75 to 4 on the 600 gap calls and from 18 to 7 on the other 1,320. The 82 net gains include 57 on the first draw alone. These 1.5B results are conditional on the sparse construction.

## Additional factorial comparison

On 1.5B, the post-review check crosses DFT with the even allocation at 0.0002 for A and B. The matched table uses the two earlier SFT conditions plus the earlier random DFT runs. Compare fit and field accuracy only. The new evaluation uses no code or rewrite prompts. The trainer and budget are unchanged. Run python extra/factorial.py /path/to/Qwen2.5-1.5B new_even_dft. See extra/results.json for counts and timings.

Even DFT at the original rate produced 478 and 228 correct field calls on A and B (random DFT: 240 and 330). This reversal across initializations does not justify a reliable advantage. For even DFT at B, five outputs differed as 10 versus 1 but agreed on their first digit. extra/results.json reports flips (first digit) and whole_flips (full text) separately. No other added run has a discrepancy. The high-rate contrast of 240 versus zero disagreements survives either definition.

## Crossed initialization check and relative edits

The published plan for seeds 8902 and 8903 called for initialization B only. A later sensitivity check repeated those two fixed draws with initialization A. These four additional SFT fits are retrospective, and they share the same 480 calls within each data draw. To regenerate the two assignments under A, use python extra/crossed.py /path/to/Qwen2.5-1.5B new_crossed. In extra/results.json, S records refer to the original sparse runs and C records to the later crossed check. Relative edit diagnostics for the original runs are computed by extra/relative.py. Each triple contains the original answer, the answer with X changed alone and the answer with Y changed alone. The test uses the intended field to match the resulting pair of modulo-ten differences. It does not require an absolute answer and cannot detect a common offset.

- Draw 8902, initialization 20520: 469/480 random and 474/480 even. Net change +5.

- Draw 8902, initialization 20519: 477/480 random and 474/480 even. Net change -3.

- Draw 8903, initialization 20520: 465/480 random and 477/480 even. Net change +12.

- Draw 8903, initialization 20519: 443/480 random and 473/480 even. Net change +30.
