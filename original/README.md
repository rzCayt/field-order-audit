# Can 99% Confidence Hide the Wrong Field?

Does the placement of examples that distinguish two fields affect a fine-tuned model's answer when field order changes? In the 7B concentrated condition, 654 of 960 paired answers changed. On at least 447 of those 960 pairs both answers cleared the 99% threshold. Both even and random allocation solved the familiar layouts for the less frequent operation.


## Reproduce the reported results on CPU

Unpack the outer ZIP. Keep the two inner model archives zipped. In this directory run

    python replay.py

Python 3.11 or later suffices. No external packages, network access or model weights are needed. Compare stdout to expected.txt. The script rebuilds the input generator, checks the archived test records and order assignments, recomputes labels, checks training hits and termination, and prints the counts and ranking analysis in the paper. Assertions are checks for this experiment. Leave them enabled. A failure with new weights should be investigated as a deviation.

Each model archive contains the original model.json (environment and weight hashes), bank.json (initialization information), end.json (runtime and configuration), layout.json (test records, token IDs and training order indices), and ten compressed branch records. Each branch contains 12 epochs of logs and three sets of outputs. Only the files necessary for this experiment were copied. No checkpoints are included.

## Understand the intervention

The prompt and data functions are in panel.py, paired27v2.py, next35data.py and next36data.py. The generator is deterministic. Run the following command to see the first 16 records for baseline R0.

    python -c "import next36data as d; print(d.check36(8899)['R0'][:16])"

The two mapping suffixes 0 and 1 invert which field is correct. Prefixes H and J concentrate informative examples in complementary orders. M and P spread them evenly. R uses one coin per base policy and X value, with complementary orders for aliases. The allocation change in next36data.py is the only treatment. Compare the following choices for the first alias, with h determined by the base policy.

    Random       selector = seeded_coin[base_policy, x]
    Concentrated selector = h
    Even         selector = h ^ (x % 2)

Complement the selector for the paired alias and again for the equal record. A selector of one puts the unequal record in reverse order for the first alias. J and P invert H and M. The generator encodes the random coin via the equivalent precomputed swap flag. Training rows stay in the same batches. No loss or optimizer changes are needed.

Format 0 prints X first, format 2 prints Y first, and format 7 rewrites the instruction and moves the policy sentence. The new flag identifies the less frequent operation. Correctness uses the first nonblank digit. The confidence check requires the generated digit, recorded top token and best digit to agree, with 0.0005 subtracted from the rounded log probability before thresholding. Margin differences are rounded to the original 0.001 precision. AUROC ties count half. The pairs share records and models.

## Regenerate the two paper figures

Install matplotlib in a separate environment if needed. Run from a directory where flips.pdf and training.pdf are safe to create.

    python figures.py

The five entries of a logged step are cross-entropy, predictive entropy, mean loss weight, supervised token count and gradient norm. Loss and entropy average the answer digit and end token. The graphs use means over 40 equal batches and all branches of each allocation per epoch.

## Optional GPU rerun

Original environment: Python 3.12.3, torch 2.8.0+cu128, CUDA 12.8, transformers 4.57.3, numpy 2.3.2, one NVIDIA RTX 4090 D. Use a matching CUDA-enabled PyTorch build. Use local base checkpoints from [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) and [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) under their respective terms. Each folder must contain the files with the hashes listed in the corresponding model.json. Replace the checkpoint paths below.

    python train.py 1.5B /path/to/Qwen2.5-1.5B new_runs
    python train.py 7B /path/to/Qwen2.5-7B new_runs
    python replay.py new_runs

The launcher uses local files only, checks model hashes and writes new archives. Use a fresh destination. The logged jobs include model loading, training and evaluation. The new launcher adds local file checks and packaging, so elapsed time can differ. The trainer uses the original adapter and optimization functions in kernels.py, with a portable entry point replacing the original job scheduler. The initial adapter matrix is orthonormal with a zero second factor. Both factors train in FP32 on a frozen BF16 base. Data seed 8899, initialization seed 20519, greedy decoding, 5-token cap, 12 epochs, 40 fixed batches of 16 rows each, AdamW at 0.0002, no weight decay. Hardware and library changes may affect exact outputs.

The archived run is the source of the report. The portable launcher has been checked with a miniature CUDA model. Full training was not repeated during report preparation. The confidence analysis was exploratory. These files contain synthetic data only.
