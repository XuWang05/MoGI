# MoGI

Minimal code and data for reproducing the main learned-predictor comparison in
*Measuring the Influence of Modality-Specific Node Representations on Graphs*.

## News

- 🎉 MoGI was accepted to [AAAI-27](https://aaai.org/conference/aaai/aaai-27/)!

## Run

```bash
pip install -r requirements.txt
python main.py
```

The command first reconstructs every final MoGI score from its two directional
graph-response readings, then rebuilds the 5%, 10%, and 20% top-prefix results
from the packaged candidate scores and held-out utilities. It checks both stages
against the reported values and writes `results/reproduced_summary.csv`. A
successful run ends with `PASS: reported results reproduced exactly`.

To inspect or load the frozen predictor architectures, install the optional
model stack with `pip install -r requirements-models.txt` and import
`build_predictor` or `load_predictor_checkpoint` from `src.predictors`.
Checkpoint loading is strict, so an architecture mismatch fails immediately.

## Layout

```text
main.py              one command-line entry point
src/data.py          input loading and protocol checks
src/model.py         frozen-predictor reference-replacement interface
src/mogi.py          MoGI graph-response score and rank consensus
src/evaluation.py    top-prefix evaluation and result verification
src/predictors/      exact eight-predictor inference definitions and loader
data/                exact score, utility, and reported-summary inputs
```

The benchmark uses five public multimodal graphs, eight frozen predictors
(GCN, GraphSAGE, GAT, MMGCN, MGAT, LGMRec, DMGC, and DGF), three seeds, two
modalities, and 220 candidates per dataset--predictor--seed job. Their exact
inference architectures, common classification head, deterministic LGMRec
evaluation path, and strict checkpoint loader are included in
`src/predictors/`. The optional model dependencies and the versions used for
the experiments are listed in `requirements-models.txt`.

The large public graph tensors and trained checkpoints are not duplicated in
this review archive because the collection exceeds the upload limit. The
packaged structured inputs are the exact outputs of those frozen predictor runs;
`main.py` independently reconstructs the ranking-prefix evaluation used for
the paper.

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
