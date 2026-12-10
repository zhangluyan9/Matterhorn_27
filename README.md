# Matterhorn

Code and checkpoints for **Matterhorn: Masked Time-to-First-Spike Encoding by Reassigning the Silent State for Sparse and Energy-Efficient Spiking Transformers** (AAAI-27).

Matterhorn converts a W1A4 BERT-base QNN (1-bit weights, 4-bit activations) into a spiking
transformer with masked time-to-first-spike (M-TTFS) encoding over T = 16 time steps.
M-TTFS assigns the silent (all-zero) spike train to the most frequent activation value
(mu = 0), and the optional dead zone of radius k also silences the values within k of it.



## Setup

- Python 3, PyTorch (tested with 2.5.1 + CUDA 12.1), numpy, scipy, scikit-learn, tqdm,
  matplotlib, boto3, requests.
- GLUE data in `GLUE-baselines/glue_data/<TASK>` next to `Matterhorn/`
  (i.e. `../GLUE-baselines/glue_data/<TASK>` relative to `Matterhorn/`), with the standard
  `train.tsv` / `dev.tsv` (`dev_matched.tsv` for MNLI) files.
  Training with `--aug_train` additionally needs the augmented training set
  `train_aug.tsv` in each task folder.

## Checkpoints

Download `matterhorn_weights.zip` from [Google Drive](https://drive.google.com/file/d/1Z-yhhx4duf2G_WpIV9M7279NlwgQeLrZ/view?usp=drive_link) and unzip it in the
repository root:

```
unzip matterhorn_weights.zip    # creates Matterhorn/checkpoints and Matterhorn/models
```

- `Matterhorn/checkpoints/<TASK>/k0` and `k1`: Matterhorn checkpoints with dead-zone radius
  k = 0 and k = 1 for QQP, MNLI, SST-2, QNLI, RTE, MRPC and STS-B.
- `Matterhorn/models/<TASK>`: the full-precision fine-tuned BERT-base teachers
  (config, vocabulary and weights), also used for the tokenizer.

## Evaluate the released checkpoints

```
cd Matterhorn
bash run_glue.sh SST-2 0   # k = 0 (lossless M-TTFS)
bash run_glue.sh SST-2 1   # k = 1
```

