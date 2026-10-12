# Research plan

Status: Experiments A and B have been run. A failed. B's five-seed frozen probe cleared its bars. Experiment C stays off.

## Decision

The next work is two controlled experiments on the existing small encoder. Experiment A asks whether the evaluation window is hiding representation quality. Experiment B asks whether per-recording z-scoring is why isolated hypertrophy fails. A new tokenizer is allowed only if B moves hypertrophy and leaves the macro score short of the papers' frozen probes.

Beating Kim's 0.944 or Weimann's 0.945 is the wrong goal. Those numbers are different tasks: Kim's 0.944 is the single-label superclass subset, and Weimann's 0.945 is all 71 statements after pretraining on about a million recordings.

## What the cited numbers actually say

On the five diagnostic superclasses, which is this repo's main task, Weimann and Conrad (arXiv:2410.13867, Table 8) report:

| Model | Linear | Fine-tuned |
| --- | --- | --- |
| ViT-XS, random init | — | 0.920 ± 0.001 |
| ViT-XS, JEPA, PTB-XL training partition only | 0.912 ± 0.001 | 0.924 ± 0.001 |
| ViT-S, JEPA, ten corpora | 0.920 ± 0.001 | 0.928 ± 0.001 |
| resnet1d_wang, supervised (Strodthoff et al., 2021) | — | 0.930 ± 0.005 |

JEPA fine-tuning on this label set adds 0.004 over a randomly initialized ViT-XS. The 2021 supervised ResNet remains ahead of ViT-S. Weimann's own text says the ResNet scores higher than ViT-S on diagnostic superclasses. The JEPA claim on this label set lives in the frozen probe, where this repo scores 0.820 ± 0.005 and Weimann's PTB-XL-only ViT-XS scores 0.912 ± 0.001.

This repo's from-scratch fine-tune is 0.869 ± 0.003. That is 0.051 below Weimann's randomly initialized ViT-XS, so most of the fine-tune gap is the supervised recipe (model, sampling rate, crop, pooling), which pretraining did not create and a new pretext task will not remove.

## Analysis of the candidate ideas

### Keep: dataset-level scale (Experiment B)

Weimann normalizes with the mean and standard deviation of each database, then clips at five standard deviations (Section 3). This repo divides each lead by its own standard deviation inside `zscore_leads` before the patch embedding. Peak R in millivolts scores pure hypertrophy at 0.740. The same peak after that z-score scores 0.535, below every frozen seed. The frozen embedding scores pure hypertrophy at 0.568 ± 0.010.

The two-branch head already puts 24 millivolt features beside a frozen, z-scored encoder and reaches macro AUC 0.858 ± 0.004. That is above the frozen probe and below the fine-tune (0.872 ± 0.003). A side channel at the classifier is a finished result. It does not test whether the pretext task can use voltage. Experiment B changes the input the encoder is pretrained on.

Falsifier: pure-hypertrophy AUC stays within the current frozen spread (highest seed 0.582), or macro AUC falls by more than 0.015. Either result kills the "put scale back in the tokenizer" idea, because the tokenizer would be a more elaborate version of the same change.

### Keep, as a confound check: 2.5 s crops (Experiment A)

Weimann trains on random 2.5 s crops and, at test time, averages probabilities over crops taken every 1.25 s (Section 2.6), following Mehari and Strodthoff. This repo trains and scores the full 10 s recording. Their linear probe also uses attention pooling; this repo mean-pools. Those two choices are currently tied together, so a gain on a new architecture could be a windowing gain.

Experiment A changes only the window, on checkpoints that already exist. Attention pooling stays off, so a positive result has a single cause.

### How to read Experiment A

The paired difference for a seed is that seed's crop-probe fold-10 macro AUC minus the locked full-record fold-10 macro AUC in `logs/robustness_temporal.json`. The five differences are one sample. A pass requires both bars, fixed before the run: the mean paired difference is greater than 0.015, and it is greater than its sample standard deviation. Anything else is a fail, including a mean above 0.015 that sits inside the seed spread, a mean of 0.015 or less, and a loss.

A pass means later probes in this plan, including Experiment B, use the crop window, and the full-record number is reported beside the crop number. It does not mean this encoder matches Weimann. Sampling rate, attention pooling, depth, and pretraining data stay as they are. It does not start Experiment C, CroPA, or a larger encoder. Experiment B still runs, because the crop never touches voltage.

A fail means the full-record protocol stays for Experiment B. The head is not retuned. The numbers go into `logs/crops.json` and into the result section below. A fail says this 2.5 s window does not hide the frozen encoder's macro AUC. It says nothing about hypertrophy. Experiment C, CroPA, and a larger encoder stay off, and Experiment B is the next run.

### Gate: shape-plus-amplitude tokens

Per-patch normalization keeps the waveform shape. A log-amplitude embedding is added to the token, and the predictor has to match target embeddings that contain it. The control is Experiment B, not the current z-score. Running it before B cannot tell a new tokenizer from "stop deleting the voltage."

The smooth-L1 loss can ignore a one-dimensional amplitude direction. The run logs the variance of the predicted amplitude direction. A collapsed direction with an unchanged pure-hypertrophy AUC means the objective did not use the new channel.

### Drop for this plan

- **CroPA.** It is Kim's method. Kim's own ablation (Table 6) moves the multi-class linear probe from 0.888 to 0.894 and fine-tuning from 0.930 to 0.944. Reimplementing it does not produce a new result.
- **A larger encoder or a longer pretrain, as the contribution.** This repo takes about 11,000 steps at batch 16, so about 1.7×10^5 recordings are seen. Weimann takes 100,000 steps at batch 2048. Scale is a ceiling check after A and B, and the report has to say so. It is not a finding.
- **Lead-territory masks.** Kim's reason for masking every lead at a hidden time is that simultaneous leads are highly correlated, so predicting one lead from the others is easy (Section 3.1). The per-lead run in this repo already failed to clear 0.015 with time masks. A territory mask is worth one diagnostic: if its pretraining loss in epoch 1 is far below the time-mask loss, the task is trivial and the run stops.
- **Beat-aligned tokens.** QRS timing is on the order of 10 ms. `records100` samples every 10 ms. The hypothesis needs 500 Hz recordings. Building a variable-length encoder on the 100 Hz files would not test it.
- **Predicting PTB-XL+ measurements during pretraining.** That is algorithmic supervision. Some of those measurements are the voltage criteria for hypertrophy, so a gain on pure hypertrophy could be label leakage. A literature search for measurement-supervised ECG pretraining has not been done. The idea stays parked until that search, and until A and B are finished.

## Experiment A — crops on the frozen temporal encoder

No new pretraining. The five temporal checkpoints stay frozen.

Window: 250 samples (2.5 s at 100 Hz). Training draws one random start per recording per step, with the start on a patch boundary so the crop is 10 tokens of size 25. Evaluation uses starts 0, 125, 250, 375, 500, 625, 750, runs the frozen encoder on each crop, mean-pools each crop, averages the sigmoid scores, then computes macro AUC.

Positions: the encoder is still built with 40 positions. A crop that begins at sample `s` adds `pos_embed[:, s/25 : s/25+10]`. The current `Encoder.forward` adds the full `pos_embed` whenever `keep_idx` is None, so a shorter crop would be a shape error. The forward path has to take the crop's absolute patch offset.

Normalization stays the current per-recording z-score, applied to the full 10 s recording before the crop. Cropping first would change the scale of each window and confound A with B.

Head: the frozen-probe hyperparameters in `ecg_jepa/downstream.py` (`HEAD_EPOCHS` 20, `HEAD_BATCH` 256, `HEAD_LR` 1e-3, `HEAD_WD` 0.05). Fold 9 chooses the epoch. Fold 10 is scored once. Seeds 0–4, the same checkpoints as `ecg_jepa.robustness --variant temporal`.

Log: `logs/crops.json`, with per-seed macro AUC, per-class AUC, and the paired difference against the locked full-record probe (0.820 ± 0.005; per-class table in the README).

The pass rule is the one in "How to read Experiment A". Both bars are required. The head is not retuned after fold 10.

Out of scope for A: retraining the encoder, attention pooling, fine-tuning, and any change to `zscore_leads`.

## Experiment B — one scale for folds 1–8

New pretraining. The current checkpoints were trained on z-scored inputs and cannot be reused.

Statistics: after `fit_length` and before any z-score, compute one mean and one standard deviation per lead on folds 1–8 only. Apply `(x - mean) / std` to folds 1–8, 9, and 10. Fold 9 and fold 10 do not enter the statistics. Store the eight means and eight standard deviations in the checkpoint.

Everything else stays at `Config` defaults: depth 4, dim 128, 10 epochs, batch 16, mask ratio (0.6, 0.7), random time masks, temporal tokens, learning rate 1e-3. Seed 0 is the screen. Seeds 1–4 run only if the screen passes.

Screen on seed 0. Pure-hypertrophy AUC must be above 0.582, which is the highest locked frozen seed. The macro half depends on Experiment A, so the window A already measured cannot pass this screen by itself:

- If A fails, the probe is the full 10 s recording, and macro AUC must be at least the locked seed-0 full-record probe, 0.814.
- If A passes, the probe uses the same crops as A, and macro AUC must be at least A's seed-0 crop macro AUC.

Both halves are required. A pass runs seeds 1–4. A fail stops. The shape-plus-amplitude tokenizer stays off, and so do CroPA and a larger encoder. The amplitude head already covers the classifier-side fix.

Five-seed decision: pure hypertrophy and macro AUC, each as a paired difference against the locked frozen temporal run. A win is a mean paired gain larger than its sample standard deviation. Macro AUC must not fall.

Also train the from-scratch fine-tune of `ecg_jepa.finetune` on the same normalized inputs, same 20 epochs and learning rate 1e-4. The comparison is pretrained-minus-scratch under one normalization. The published z-scored scratch number is a different input and is only a reference.

Log: `logs/dataset_scale.json`.

## Experiment C — only if B wins on hypertrophy

Tokenizer: within each patch, subtract the patch mean and divide by the patch standard deviation, then add a learned projection of `log(patch std)` to the token. The target encoder sees the same features. The loss stays smooth L1 on the masked tokens.

Control: the Experiment B checkpoint recipe, including the dataset-level scale. Same steps, same seeds.

Logs, in addition to the probe: the within-batch standard deviation of the amplitude direction in the target embeddings. Collapse of that direction fails the run even if macro AUC rises, because the rise then came from something else.

Decision: pure-hypertrophy mean paired gain over B larger than its sample standard deviation, and macro AUC no lower than B. That is the first result in this plan that would be a new method rather than a protocol correction.

## Explicitly not in this plan

- ViT-B, 100 pretraining epochs, drop-path, Chapman, Ningbo, CODE-15, or MIMIC-IV-ECG.
- CroPA, target-embedding LayerNorm, and a new mask schedule. The existing `embed_std` stayed near 0.68, so the LayerNorm switch in `ecg_jepa/models/jepa.py` stays off.
- 500 Hz `records500` and beat-aligned tokens.
- PTB-XL+ measurement targets.
- Claiming a superclass fine-tune above 0.928 as the success condition.

## Result: Experiment B

The five-seed frozen probe cleared both bars. Macro AUC is 0.8352 ± 0.0050. Paired differences against the locked z-scored probe, seeds 0–4: +0.0155, +0.0133, +0.0147, +0.0267, +0.0067. The mean is +0.0154 ± 0.0072, above its sample standard deviation, and every seed is positive. Pure hypertrophy is 0.7421 ± 0.0185. Paired differences: +0.1517, +0.1850, +0.1722, +0.2000, +0.1599. The mean is +0.1737 ± 0.0193. The numbers are in `logs/dataset_scale_seeds.json`.

A randomly initialized encoder, given the same dataset-level scale and the same linear head, scores macro AUC 0.7648 ± 0.0058 and pure hypertrophy 0.7639 ± 0.0142. The pure-hypertrophy gain is already in the input scale. Pretraining does not add it: the pretrained pure-hypertrophy mean is below the random encoder. Pretraining does raise macro AUC, by about 0.070 over that random encoder.

Experiment C stays off. The shape-plus-amplitude tokenizer was a way to make the pretext task use voltage. A random encoder on dataset-level scale already holds the pure-hypertrophy gain, so that tokenizer is not the next run. CroPA and a larger encoder stay off. The from-scratch fine-tune on this scale has not been run.

## Result: Experiment A

Failed. The crop probe is 0.8201 ± 0.0039 and the locked full-record probe is 0.8198 ± 0.0051. Paired crop-minus-full differences, seeds 0–4: +0.0020, +0.0014, −0.0010, +0.0007, −0.0015. The mean is +0.0003 ± 0.0015. That is below 0.015, and it is smaller than its sample standard deviation, so both bars miss. Two of the five seeds go the other way.

The full-record protocol stays for Experiment B. The head was not retuned. This says the 2.5 s window does not hide this frozen encoder's macro AUC. It says nothing about hypertrophy. Experiment C, CroPA, and a larger encoder stay off. The numbers are in `logs/crops.json`.

## Order

1. Experiment A on the existing checkpoints. Record the pass or fail sentence before any other run.
2. Experiment B in either case. A pass uses the crop window for B's probe. A fail keeps the full 10 s probe. Seed 0 is the screen. Seeds 1–4 run only if the screen passes.
3. Stop if the screen fails. A failed screen is written into this file. Experiment C, CroPA, and a larger encoder do not run unless B's five-seed hypertrophy gain clears its sample standard deviation.
