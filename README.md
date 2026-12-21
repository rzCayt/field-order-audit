# Which Field Did the Model Learn to Read?

A 7B model changed its answer on 654 of 960 input swaps when only one order had informative examples. In at least 447 pairs both conflicting digits cleared a 99% threshold. Random and even assignment both covered every order in the original study.

## Quick start

Use Python 3.12 or 3.13. From the repository root run

    python reproduce.py

The CPU replay checks SHA-256 digests, scores the original and follow-up experiments, and verifies the extra analyses. Check the output against expected.txt. Model training is optional and requires GPU resources. For a fresh checkout the first run fetches two small official EvalPlus releases and verifies their SHA-256 hashes. No generated program is executed. For an offline replay, place HumanEvalPlus.jsonl.gz (v0.1.10) and MbppPlus.jsonl.gz (v0.2.0) in a separate folder and run python evaluation/bench.py /path/to/folder before the replay. The release URLs are pinned in evaluation/bench.py. Test cases and canonical solutions are not redistributed here.

## Complete low-rate comparison and transfer

Commit b263230 recorded transfer/lowplan.md before this extension. All 12 sparse draws, both initializations and 3 arms (random SFT, balanced SFT, random DFT) were fitted at 0.000025 using 640 synthetic rows per run and 480 updates. Four draws already had low-rate DFT observations. The eight repeats count once. From the project root, optional training on one 4090 D used Python 3.12.3, torch 2.8.0+cu128, transformers 4.57.3 and numpy 2.3.2. Use a new output folder.

    python transfer/lowtrain.py /path/to/Qwen2.5-7B new_output

The replay reads the supplied transfer/lowruns folder. transfer/lowscore.py verifies all 72 fits and the external base, reconstructs predictions and prints 20,000 paired percentile bootstrap summaries. Each contrast lists the estimate, 95% endpoints and 97.5% endpoints in percentage points. Only field D minus R and original table M minus R were primary in this extension. Conditional on two seeds, resample training draws, then independently resample whole external tables or games. transfer/lowcheck.py separately checks answers and restored traces. transfer/recovery.py checks repeated parameter hashes and outputs. It also tracks training records missed by both DFT rates at epoch 2 through epochs 6 and 12, a retrospective diagnostic subject to selection.

Field D minus R was -1.97 points at the lower rate, and table M minus R was +0.30 points. Both intervals include zero. See transfer/real/README.md and LICENSE for WikiTableQuestions attribution and CC BY-SA 4.0 terms. The 96 full tables have one human question each. To rebuild the selection from the pinned source checkout and tokenizer, use python transfer/real/select_tables.py /path/to/WikiTableQuestions /path/to/tokenizer new_folder. The 287 decisive matches in matches/2024-25.json come from OpenFootball (CC0). Both tasks use fixed prompts and top digit scoring without training on their data. The earlier two-season supervised test below is separate.

### Retrospective coverage analysis

transfer/dose.py partitions sparse field calls by the original number of distinguishing examples (0, 1 or 2) for that policy and order in the random arm. The script reports all leave-two-out range endpoints, matched error counts, subgroup intervals, the example nu-956, final training entropy in nats and mean generated length excluding EOS on 32 training probes per run. For one-example orders it separately checks whether the particular informative examples switched sides. Equal counts still allow different records and shared parameters to change. Subgroups are descriptive. Conditioning on fully fitted runs selects on an outcome.

## Sparse objective follow-up

The original paired estimate compares even against random SFT. After seeing it we added DFT on exactly the same random rows, all 12 draws and both initializations at 0.0002. A diagnostic uses 0.000025 on four selected draws. See transfer/sparse_dft.md for the selection and limits. The 32 runs remain separate from the planned SFT contrast. From the project root, optional GPU retraining uses:

    python transfer/sparse_dft.py /path/to/Qwen2.5-7B new_sparse_dft

The CPU replay in transfer/score_dft.py checks hashes, inputs, training and adapter metadata for all 24 default-rate fits, and recalculates the test score for all 32 fits. The earlier export transfer/low_outputs.txt retains 3,840 responses. The full eight traces have since been recovered under transfer/restored and checked against the new runs. No weights are distributed.

The original 12 paired draws are resampled together with both initialization seeds for the exploratory intervals. The initial selected subset lacked a same-rate SFT control. The complete extension above supplies it. Code metrics use the original dense follow-up. transfer/failure.py checks the error breakdown on 8900 B, the same-order rewrite audit and code lengths excluding termination. No generated programs are executed.

## New 7B experiments

In the 12 new sparse panels the baseline scored 11,005/11,520 and even placement scored 11,470/11,520. The average gain was 4.04 percentage points (central draw-resampling range 1.05 to 7.75). Errors fell from 464 to 2 on calls whose random training cell lacked an informative example, and from 51 to 48 elsewhere. On the four earlier panels, a repeat of 8900 with the second initialization lost 121 correct calls. This counterexample is kept in the exploratory group.

The forward plan in transfer/fresh.md was published in commit 28bd58e before launching the 12 new panels and season holdout. The earlier four panels and the optimization checks in transfer/protocol.md are reported separately. All runs are retained. The CPU replay includes both studies and checks the decoded endpoints independently. The transfer/scores.json file contains the paired draws, the 20,000-resample interval, fit, first-digit and exact counts, errors inside and outside the random gaps, the timing of each batch and the season test. Raw files contain training traces, state hashes, greedy text with termination flags, top token IDs and the ten digit log probabilities. No model weights are redistributed.

Optional retraining with a verified local Qwen2.5-7B base checkpoint and requirements_cloud7.txt uses fresh result folders.

    python transfer/fit.py /path/to/Qwen2.5-7B earlier_runs
    python transfer/prospective.py /path/to/Qwen2.5-7B prospective_runs
    python transfer/rates.py /path/to/Qwen2.5-7B paired_runs

The last command tests a separate exploratory question in transfer/rates.md. The two lower learning rates are matched across standard SFT and DFT, with both seeds and 480 steps on the same dense inputs. The full-fit criterion is 640 correct training digits for both methods in a pair. The outputs for these eight additional runs reside in transfer/paired.

At 0.000025 all four fits met this criterion. DFT scored 479 and 473 out of 480, versus 470 and 471 for SFT. At 0.00005 only seed A met the paired criterion, with both at 480. Seed B reached 630 training hits and 419 test hits for DFT versus 640 and 480 for SFT. The default-rate DFT collapse is sensitive to optimization. These checks did not include additional code generation.

All scripts check the model files against extension/7B.json. Results depend on hardware and software. For a new replay, use a separate working copy with the generated directories as transfer/raw, transfer/fresh and transfer/paired, then import score from transfer and call score.measure() there. The released scores and archive hashes describe the recorded runs. Retraining does not update them. Each initialization resets both LoRA factors. Fit timing includes training checks and omits held-out inference. Peak memory is the maximum PyTorch allocation across a run including its evaluation. The base run has no training time.

For synthetic runs, R0 assigns the order at random and M0 splits the two informative examples across orders. Each paired comparison holds data, seed and labels fixed. The primary score uses the first generated digit after whitespace, with a missing digit scored wrong. Exact scoring requires the single correct digit followed by EOS. Under DFT, p_miss is the arithmetic mean gold-digit probability on training rows whose most likely digit was wrong at that checkpoint. The schedule check keeps optimizer state between epochs 12 and 24.

### English Premier League extraction

Source [OpenFootball football.json](https://github.com/openfootball/football.json) (CC0, public domain). The two snapshots in matches are the complete 2022-23/en.1.json and 2023-24/en.1.json files. transfer/season.py verifies their hashes, dates and all 380 fixtures per season. It samples 80 ties and 80 decisive matches without replacement from 2022-23. Two question wordings and two teams give four training calls per fixture. For each paired tie and decisive fixture, first choose the order of the goal counts for wording zero on the decisive match. Use the opposite order on the tie and invert both orders for wording one. Keep team identification and answer fixed. The decision is random per pair (R), alternating (M), always home first (H) or always away first (J). Thus both teams are asked in every condition, and every wording sees both orders equally often overall.

Each held-out match has eight calls, covering two teams by two wordings by two orders. The 298 decisive matches give 2,384 exact-answer trials and 1,192 swaps per model. The 82 ties give 656 trials and 328 swaps. The base model receives identical prompts and the same five-token generation limit. Ties cannot reveal which field the model read. This task tests controlled extraction of real scores from templated text. It does not require predicting a result. Neither the data sources nor the questions constitute an official QA benchmark.

## Additional evidence

The post-review learning-rate sweep uses Qwen2.5-1.5B with the same two initializations as the follow-up. The two runs at 0.0002 were already present. The four new runs halve or double that rate. All use the existing R0 records, optimizer and 480 updates. At 0.0004, both runs scored 228/480 but one changed on all 240 swaps while the other never changed. The runner in extra/score_extra.py reports both exact and first-digit accuracy, counts two-character responses separately, and checks the first-position and fixed-X rules without wrapping.

Run optional retraining from the repository root with an existing base checkpoint and an unused output folder.

    python extra/train_extra.py /path/to/Qwen2.5-1.5B new_rate_runs

Pass@1 and pass@8 intervals use 20,000 paired resamples of the 32 problems, with both seeds and the completions kept together. They are descriptive sensitivity checks for a selected task panel. They do not measure uncertainty over model training or the complete benchmark. The extra studies use the fit checks and only two-order field evaluation, without further code sampling. The baseline and data-transfer analyses remain separate.

Two more data seeds with two informative records per name test whether random allocation leaves gaps. The same records and labels are used within each seed. See extra/sparse_plan.md for the prespecified within-panel comparisons and extra/sparse_data.py for the paired checks.

    python extra/train_sparse.py /path/to/Qwen2.5-1.5B new_sparse_runs

## Reviewed report

The 12 new paired draws and coverage table come from transfer/score.py and transfer/secondary.py. The latter recomputes exploratory group intervals by resampling 12 complete draws, keeping both arms, both seeds and the gap labels from the random arm together. Within each resample it divides total errors saved by total calls in the group. The planned interval uses all calls. The sensitivity excluding the two largest observed gains is post hoc.

The actual field assigned to a name changes with generator seed. The binary mapping switch only reverses the current assignment. transfer/maps.py checks every training label against the selector reconstructed from held-out items, prints the 11 distinct mappings, reports gains by operation and computes a secondary equal-weight analysis by mapping.

The one-query audit in transfer/probes.py uses the original, unedited digit inputs as starting points. It checks both orders separately and marks a change from the original answer after swapping or increasing the irrelevant digit by two modulo ten. Each run contributes 160 starting calls. The program verifies the two-candidate premise on every original and edited output. This is a post hoc diagnostic. The edit requires a known mapping, whereas a swap does not. The same script reports exploratory paired task intervals for the original 32 code problems. First-return sensitivity is in extra/code_pairs.py.

Figure 1 uses transfer/effect_plot.py. Figure 2 uses original/figures.py. Figure 3 uses evaluation/panels.py. The original confidence analysis is in audit.py. The dense comparison uses evaluation/grade.py and the optimization checks use transfer/score.py. The rate sweep and the same-answer failure in the text use extra/score_extra.py and extra/edits.py. For the football analysis use the decisive and ties records in transfer/scores.json. The code diagnostics use 512 sampled completions per training condition per size. The evaluator returns a validity indicator if a solution is a supported return statement that can be evaluated on all inputs. Conditional accuracy uses only those evaluable completions. The sets differ across methods. Token counts exclude the end marker and include all eight samples per task per seed, including failures.

The earlier confidence sensitivity calculation in audit.py holds the training runs fixed. It resamples ten base digits with replacement using Python random.Random(5110), keeping both orders, all three variants, all policy names and all four concentrated branches together for each digit. Values at sorted ranks 500 and 19,500 of 20,000 replicates form the central 95% range. The ten digits exhaust this task's base values. This is a reweighting diagnostic, not a population confidence interval for generalization across training sets or models.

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

Install matplotlib for the optional charts. From an empty figure output directory run the scripts below, using absolute paths to the extracted folders. Figure PDFs are already present in the separate LaTeX archive.

    python /path/to/original/figures.py
    python /path/to/transfer/effect_plot.py gains.pdf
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
