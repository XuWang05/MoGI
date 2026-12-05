# MoGI

Code and replay data for *Measuring the Influence of Modality-Specific Node
Representations on Graph*.

## News

- 🎉 MoGI was accepted to [AAAI-27](https://aaai.org/conference/aaai/aaai-27/)!

## Replay the MoGI results

Use Python 3.10 and a checkout that includes the data directory.

```bash
python -m pip install -r requirements.txt
python main.py
```

The entry point reproduces the MoGI row of camera-ready Table 1 at the 5%, 10%,
and 20% ranking cutoffs. It orders the saved MoGI scores within each modality,
uses ascending node ID to break ties, and averages the held-out utility of the top
11, 22, or 44 candidates. It checks the means and the shares of loss-reducing
replacements against the reported summary and writes `results/reproduced_summary.csv`.

The replay uses MoGI's frozen scores and per-candidate held-out utilities from
120 camera-ready settings (five graphs, eight predictors, and three seeds), with
220 candidates in each modality. The eight predictors are GCN, GraphSAGE, GAT,
MMGCN, MGAT, LGMRec, DMGC, and DGF.

Use `--data-dir` with another MoGI replay archive. When it contains both saved
readings, the entry point verifies the equal-rank consensus before evaluating
the prefixes.

## Method in code

- `src/data.py` propagates the training labels to obtain the class distribution
  Q, and collects the disjoint source, one-hop, and two-hop target groups.
- `src/model.py` computes the training-mean reference and replaces one encoded
  representation at a time with the graph and predictor held fixed.
- `src/mogi.py` mixes the original probabilities P and Q to form the task
  posterior R, with weight 0.10 on Q. Its favored-class reading uses the most
  probable class under R. Its full-distribution reading weights the log-loss
  change by R over all classes. Equal-rank consensus averages the normalized
  ranks of the two readings within a modality.

To use the optional frozen predictor definitions, install
`requirements-models.txt` and import `build_predictor` or
`load_predictor_checkpoint` from `src.predictors` with your local checkpoints.
The PyTorch predictors return class logits for `(image, text, edge_index)`.
Apply softmax over classes before passing predictions to the MoGI scoring code.

## Layout

```text
main.py                        MoGI replay entry point
src/evaluation.py              Top-prefix evaluation and summary verification
src/predictors/                Eight frozen predictor definitions and loader
data/candidate_scores.csv.gz   Frozen camera-ready MoGI scores
data/heldout_utility.csv.gz     Cross-entropy changes after singleton replacement
data/reported_summary.csv      Three verified camera-ready MoGI results
```

## Public datasets

All five benchmark datasets are publicly available from their original benchmark
sources:

- SemArt: https://doi.org/10.17036/researchdata.aston.ac.uk.00000380
- Movies, Toys, Grocery, and RedditS (`Reddit-S` in MAGB):
  https://huggingface.co/datasets/Sherirto/MAGB

SemArt is distributed by Aston University for non-commercial research and
education. The MAGB release provides graph data, metadata, modality features, and
raw images for the four remaining datasets. Users should follow the licenses and
terms stated by the respective dataset publishers.
