"""Training loop for DD-PRiSM, built around the authors' own model classes.

The models come from ``original.ddprism_original`` -- their MonotherapyModel,
their CombinationTherapyModel, unmodified. What is added here is the machinery
around them: the three-stage sequence, the schedule the paper specifies, and
checkpoint/resume, without which Kaggle's session limit costs you a whole run.

Three stages, in order:

  pretrain     MonotherapyModel on NCI60 (~8.9M rows)
  finetune     the same weights on NCI-ALMANAC monotherapy (35k rows), with
               everything up to the pathway attention frozen and the curve
               prediction network trainable, as drawn in Figure S3B
  combination  extract each drug's pathway attention and predicted viability
               from the frozen model, then train CombinationTherapyModel on
               ALMANAC pairs

Schedule, from the Methods section: AdamW; learning rate 1e-2, or 1e-3 when
fine-tuning; drop the rate tenfold if validation loss fails to improve by more
than 0.0005 for 10 consecutive epochs; stop after 20 such epochs.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddprism.data import MonotherapyBatches, MonotherapyTensorData
from ddprism.drugfeatures import (describe as describe_drug_features,
                                  load_drug_features, used_drug_ids)
from ddprism.losses import CustomLoss, estimate_density, pearson, rmse
from ddprism.monotherapy import MonotherapyModel as VectorisedMonotherapyModel
from ddprism.pathways import PathwaySpec, read_gmt
from original.ddprism_original import (  # the authors' classes, unmodified
    CombinationTherapyModel,
    Hook,
    MonotherapyModel,
)


def adapt_drug_input(model, drug_dim):
    """Widen the two drug branches to accept a longer feature vector.

    ``original/ddprism_original.py`` is the authors' file, byte for byte, and
    stays that way: it hardcodes ``Linear(512, ...)`` because the paper's drug
    representation is a 512-bit fingerprint. Rather than edit it, the two input
    layers are replaced after construction.

    This is deliberately the *only* architectural change when the drug features
    change. Every later layer keeps its published width, so a difference in the
    results is attributable to the representation and not to a bigger network.
    """
    if drug_dim == model.drug_block[0].in_features:
        return model

    device = model.drug_block[0].weight.device
    for block, width in ((model.drug_block, 256), (model.new_drug_block, 128)):
        block[0] = torch.nn.Linear(drug_dim, width).to(device)
    model.drug_dim = drug_dim
    return model


def adapt_curve_head(model, curve_width, curve_relu=True):
    """Widen the vector the four Hill-curve parameters are read off.

    The published tail is ``Linear(8, 2) -> BatchNorm1d(2) -> ReLU``, and all
    four parameters are affine functions of that one 2-dimensional
    non-negative vector. Measured on the authors' trained model, the four
    outputs span **rank 1 of 4** and half the bottleneck sits at zero, so the
    model cannot set a curve's height, steepness and midpoint independently.

    As with ``adapt_drug_input``, the authors' file is not edited: the last
    Linear, its BatchNorm and the four heads are replaced after construction.
    Nothing earlier changes, so a difference in the results is attributable to
    the width and not to a larger network elsewhere.

    8 matches ``Linear(32, 8)`` directly above it. Wider buys nothing, since
    everything still passes through that layer first.
    """
    current = model.final_y_max.in_features
    if curve_width == current and curve_relu:
        return model

    device = model.final_y_max.weight.device
    # Keep everything up to the last Linear; that layer and whatever follows it
    # (BatchNorm, and the ReLU when present) are what get rebuilt. Slicing by a
    # fixed count would break the moment this is applied twice.
    modules = list(model.final_block)
    last_linear = max(i for i, m in enumerate(modules)
                      if isinstance(m, torch.nn.Linear))
    body = modules[:last_linear]
    tail = [torch.nn.Linear(modules[last_linear].in_features, curve_width),
            torch.nn.BatchNorm1d(curve_width)]
    if curve_relu:
        tail.append(torch.nn.ReLU())
    model.final_block = torch.nn.Sequential(*body, *tail).to(device)

    for name in CURVE_HEADS:
        setattr(model, name, torch.nn.Linear(curve_width, 1).to(device))

    model.curve_width = curve_width
    model.curve_relu = curve_relu
    return model


def build_monotherapy(gene_set, kind, num_buckets, device, drug_dim=512,
                      curve_width=2, curve_relu=True):
    """Either the authors' model or the vectorised one, which is the same maths.

    'original' loops over 186 pathways exactly as published. 'fast' evaluates
    them as batched ops; the test suite pins it to the published model at 1e-10,
    and gpu_check confirmed 1.3e-15 on a T4.

    The difference is only speed, but at this scale speed decides feasibility:
    on a T4 an NCI60 epoch is 31.5 minutes the original way and 6.0 minutes
    vectorised, so a 30-hour quota buys 57 epochs or 300.
    """
    if kind == "original":
        model = adapt_drug_input(MonotherapyModel(gene_set).to(device), drug_dim)
        model = adapt_curve_head(model, curve_width, curve_relu)
        forward = lambda genes, fp, dose: model([genes, fp, dose])
        return model, forward, True
    model = VectorisedMonotherapyModel(gene_set, num_buckets=num_buckets,
                                       drug_dim=drug_dim,
                                       curve_width=curve_width,
                                       curve_relu=curve_relu).to(device)
    forward = lambda genes, fp, dose: model(genes, fp, dose)
    return model, forward, False


@torch.no_grad()
def warm_start(model, checkpoint, device):
    """Load a checkpoint trained on narrower drug features.

    A 512-column ``drug_block`` cannot be loaded into an 896-column one, so the
    fingerprint columns are copied into place and the embedding columns start at
    zero: at step zero the network computes exactly what the old one did, and
    the new features have to earn their weight from there.

    This exists because of the budget. Pretraining on NCI60 from scratch costs
    about six GPU-hours; warm-starting reaches a comparable place in a fraction
    of that, which is the difference between testing one idea and testing three.
    A warm-started run is not a from-scratch run and should be reported as what
    it is.
    """
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    state = state["model"] if "model" in state else state
    current = model.state_dict()

    copied, padded, skipped = 0, [], []
    for name, value in state.items():
        if name not in current:
            skipped.append(name)
            continue
        target = current[name]
        if target.shape == value.shape:
            target.copy_(value)
            copied += 1
        elif (target.dim() == value.dim() == 2
              and target.shape[0] == value.shape[0]
              and target.shape[1] > value.shape[1]):
            target.zero_()
            target[:, : value.shape[1]].copy_(value)
            padded.append(f"{name} {tuple(value.shape)} -> {tuple(target.shape)}")
        else:
            skipped.append(f"{name} {tuple(value.shape)} vs {tuple(target.shape)}")

    model.load_state_dict(current)
    print(f"  warm start from {checkpoint}")
    print(f"    copied {copied} tensors")
    for line in padded:
        print(f"    zero-padded {line}")
    for line in skipped:
        print(f"    SKIPPED {line}")
    return model

THRESHOLD = 0.0005      # "did not decrease by more than a threshold value"
LR_PATIENCE = 10
STOP_PATIENCE = 20
CURVE_HEADS = ("final_y_max", "final_y_min", "final_slope", "final_IC50")
# Everything from the concat of latent drug feature + pathway activity onward,
# i.e. the "Curve prediction network" shaded orange in Figure S3B.
FINETUNE_TRAINABLE = ("concatenated_block", "final_block") + CURVE_HEADS


def banner(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}", flush=True)


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

def load_gene_sets(gmt_path, valid_genes):
    """KEGG pathways restricted to genes the expression matrix actually has."""
    gene_set = read_gmt(gmt_path)
    valid = set(valid_genes)
    restricted = {}
    for name, genes in gene_set.items():
        kept = [g for g in genes if g in valid]
        if kept:
            restricted[name] = kept
    return restricted


def restrict_to_known(frame, data, drug_cols=("NSC",), cell_col="CELLNAME",
                      label=""):
    """Drop response rows whose cell line or drug has no feature vector.

    With full-coverage sources (Morgan, or any source under zero-fill) this is a
    no-op. It matters for a partially-covering source used on its own -- e.g.
    'l1000' alone -- where the honest experiment trains and scores only on the
    drugs that actually have a signature, instead of crashing on the rest.
    """
    mask = frame[cell_col].isin(data.cell_index)
    if getattr(data, "cell_matched", False):
        known = data.known_cellmatched
        for col in drug_cols:
            if col in frame.columns:
                mask = mask & [(int(n), c) in known
                               for n, c in zip(frame[col], frame[cell_col])]
    else:
        for col in drug_cols:
            if col in frame.columns:
                mask = mask & frame[col].isin(data.drug_index)
    kept = frame[mask].reset_index(drop=True)
    dropped = len(frame) - len(kept)
    if dropped:
        print(f"  restricted {label}: dropped {dropped:,}/{len(frame):,} rows "
              f"with no feature vector for their drug or cell line")
    return kept


def build_data(processed, gmt_path, device, num_buckets=8, require_186=True,
               drug_features="morgan", standardize=True, fill_missing=False,
               restrict_to_source=None, cell_matched_features=None):
    expression = pd.read_parquet(processed / "expression_zscore.parquet")

    # Chem2D holds 281,264 compounds; this study touches about 51,000. Keeping
    # the rest is free for uint8 fingerprints and expensive once each drug
    # carries a float embedding, so the table is cut to what is actually used.
    if cell_matched_features is not None:
        # A composite feature table keyed by (NSC, cell) -- already model-ready
        # (Morgan bits 0/1 + standardised L1000 for the matched cell). This is
        # how 'the drug's response IN that cell' enters the model.
        cm = pd.read_parquet(cell_matched_features)
        drug_ids = [(int(n), str(c)) for n, c in cm.index]
        drug_matrix = cm.to_numpy(dtype=np.float32)
        feature_report = {"sources": [{"name": "cellmatched", "width": cm.shape[1]}],
                          "standardized": False, "fill_missing": False,
                          "drugs": len(cm), "width": cm.shape[1],
                          "dtype": "float32", "spec": "cellmatched"}
    else:
        drug_ids, drug_matrix, feature_report = load_drug_features(
            processed, drug_features, restrict=used_drug_ids(processed),
            standardize=standardize, fill_missing=fill_missing,
            restrict_to_source=restrict_to_source)

    # The expression matrix is indexed by DepMap ModelID (ACH-...) while every
    # response table keys on the NCI60 name ("786-0"). Re-key here, and drop the
    # 1,400-odd DepMap lines this study never touches: building pathway tensors
    # for all of them costs 246 MB and 90 seconds for no benefit.
    pairs = pd.read_parquet(processed / "nci60_filtered.parquet",
                            columns=["CELLNAME", "depmap_id"]).drop_duplicates()
    pairs = pairs[pairs.depmap_id.isin(expression.index)]
    expression = expression.loc[pairs.depmap_id.to_numpy()]
    expression.index = pd.Index(pairs.CELLNAME.to_numpy(), name="CELLNAME")

    gene_set = load_gene_sets(gmt_path, expression.columns)

    # The authors' CombinationTherapyModel takes no arguments and hardcodes
    # self.num_pathway = 186, so anything else fails inside its first Linear
    # with a shape error that says nothing about the cause. Catch it here.
    if require_186 and len(gene_set) != 186:
        raise SystemExit(
            f"expected 186 KEGG pathways, got {len(gene_set)}.\n"
            f"  The published CombinationTherapyModel hardcodes 186 and will\n"
            f"  fail with a shape mismatch otherwise. Check that the .gmt is\n"
            f"  c2.cp.kegg_legacy.v2023.2.Hs and that the expression matrix\n"
            f"  still covers every pathway after the gene intersection.")

    spec = PathwaySpec(gene_set, num_buckets=num_buckets)

    print(f"  pathways     : {len(spec)}")
    print(f"  genes kept   : {sum(spec.gene_counts):,}")
    print(f"  cell lines   : {len(expression):,}  (keyed by NCI60 name)")
    print(describe_drug_features(feature_report))

    by_cellline = {
        cell: [expression.loc[cell, gene_set[name]].to_numpy(dtype=np.float32)
               for name in spec.names]
        for cell in expression.index
    }
    data = MonotherapyTensorData(
        spec, by_cellline, drug_matrix,
        drug_ids=(drug_ids if cell_matched_features is not None
                  else [int(d) for d in drug_ids]),
        device=device)
    data.build_pathway_list(by_cellline)
    print(f"  {data.describe()}")
    return data, gene_set, spec


# --------------------------------------------------------------------------
# checkpointing
# --------------------------------------------------------------------------

class Run:
    """One training stage that can be stopped and resumed.

    Kaggle kills a session after roughly twelve hours, and NCI60 pretraining
    takes longer than that, so every epoch is written to disk with enough state
    to continue exactly where it left off -- weights, optimiser moments, the
    learning rate, both patience counters and the best score so far.
    """

    def __init__(self, name, model, optimizer, directory, lr):
        self.name = name
        self.model = model
        self.optimizer = optimizer
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lr = lr
        self.epoch = 0
        self.best = float("inf")
        self.since_improved = 0
        self.history = []

    @property
    def checkpoint_path(self):
        return self.directory / "checkpoint.pt"

    @property
    def best_path(self):
        return self.directory / "best.pt"

    def save(self, is_best):
        state = {
            "epoch": self.epoch,
            "best": self.best,
            "since_improved": self.since_improved,
            "lr": self.lr,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "history": self.history,
            "torch_rng": torch.get_rng_state(),
        }
        # Write beside the target then rename, so an interrupted save cannot
        # leave a half-written checkpoint where a good one used to be.
        staging = self.checkpoint_path.with_suffix(".tmp")
        torch.save(state, staging)
        staging.replace(self.checkpoint_path)
        if is_best:
            torch.save({"epoch": self.epoch, "model": self.model.state_dict()},
                       self.best_path)
        (self.directory / "history.json").write_text(
            json.dumps(self.history, indent=1), encoding="utf-8")

    def resume(self):
        if not self.checkpoint_path.exists():
            return False
        state = torch.load(self.checkpoint_path, map_location="cpu",
                           weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epoch = state["epoch"]
        self.best = state["best"]
        self.since_improved = state["since_improved"]
        self.lr = state["lr"]
        self.history = state.get("history", [])
        torch.set_rng_state(state["torch_rng"].cpu().to(torch.uint8))
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr
        print(f"  resumed {self.name} at epoch {self.epoch} "
              f"(best {self.best:.6f}, lr {self.lr:.2e})")
        return True

    def observe(self, validation_loss):
        """Apply the paper's schedule. Returns True when training should stop."""
        improved = validation_loss < self.best - THRESHOLD
        if improved:
            self.best = validation_loss
            self.since_improved = 0
        else:
            self.since_improved += 1

        if self.since_improved and self.since_improved % LR_PATIENCE == 0:
            self.lr /= 10
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr
            print(f"    no improvement for {self.since_improved} epochs "
                  f"-> lr {self.lr:.2e}")

        return improved, self.since_improved >= STOP_PATIENCE


# --------------------------------------------------------------------------
# monotherapy stages
# --------------------------------------------------------------------------

def run_monotherapy_epoch(model, forward, batches, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals, predictions, actuals = [], [], []

    for (genes, fingerprints, dose), target in batches:
        prediction = forward(genes, fingerprints, dose)
        loss, _, _ = loss_fn(prediction, target)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        totals.append(loss.detach())
        predictions.append(prediction.detach())
        actuals.append(target)

    predicted = torch.cat(predictions).view(-1)
    observed = torch.cat(actuals).view(-1)
    return (torch.stack(totals).mean().item(),
            rmse(predicted, observed).item(),
            pearson(predicted, observed).item())


def train_monotherapy(model, forward, train_batches, validation_batches, loss_fn,
                      directory, lr, max_epochs, deadline, stage):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr)
    run = Run(stage, model, optimizer, directory, lr)
    run.resume()

    while run.epoch < max_epochs:
        run.epoch += 1
        started = time.time()
        train_loss, train_rmse, train_pcc = run_monotherapy_epoch(
            model, forward, train_batches, loss_fn, optimizer)
        with torch.no_grad():
            val_loss, val_rmse, val_pcc = run_monotherapy_epoch(
                model, forward, validation_batches, loss_fn)

        improved, should_stop = run.observe(val_loss)
        run.history.append({"epoch": run.epoch, "train_loss": train_loss,
                            "val_loss": val_loss, "val_rmse": val_rmse,
                            "val_pcc": val_pcc, "lr": run.lr})
        run.save(is_best=improved)

        print(f"  epoch {run.epoch:>3}  train {train_loss:.5f}  "
              f"val {val_loss:.5f}  RMSE {val_rmse:.4f}  PCC {val_pcc:.4f}  "
              f"{time.time() - started:.0f}s{'  *' if improved else ''}",
              flush=True)

        if should_stop:
            print(f"  early stop: no improvement for {STOP_PATIENCE} epochs")
            break
        if deadline and time.time() > deadline:
            print("  time budget reached -- checkpoint saved, rerun to continue")
            return run, False

    return run, True


def freeze_for_finetuning(model):
    """Unfreeze the curve prediction network; freeze everything before it.

    Figure S3B draws the boundary explicitly. Frozen (blue, snowflake): the
    drug network, the gene-level network, and the attention that produces the
    186-dim pathway activity. Trainable (orange, flame): everything from the
    concatenation of latent drug feature and pathway activity onward -- the
    "Curve prediction network" and the four parameters it emits.

    Reading "only the final layers that predict the four parameters" as the
    four Linear(2, 1) heads alone leaves 12 trainable parameters, and 12 is not
    enough to absorb a dataset shift: fine-tuning then lands at RMSE 0.1426 /
    PCC 0.699 against the paper's 0.0914 / 0.8791.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name in FINETUNE_TRAINABLE:
        for parameter in getattr(model, name).parameters():
            parameter.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  trainable: {trainable:,} of {total:,} parameters "
          f"({trainable / total * 100:.2f}%)")
    return model


# --------------------------------------------------------------------------
# combination stage
# --------------------------------------------------------------------------

@torch.no_grad()
def extract_monotherapy_outputs(model, forward, data, frame, device,
                                as_list=True, batch_size=4096):
    """Pathway attention and predicted viability for each (cell, drug, dose).

    The authors' forward returns viability only; the attention is recovered with
    a forward hook on ``sample_attention_block``, which is how their own
    pipeline does it.
    """
    model.eval()
    hook = Hook(model.sample_attention_block)

    cell_rows = torch.as_tensor([data.cell_index[c] for c in frame.CELLNAME],
                                dtype=torch.long, device=device)
    drug_rows = data.fp_rows(frame.NSC, frame.CELLNAME)
    dose = torch.as_tensor(frame.CONCENTRATION.to_numpy(np.float32),
                           device=device).view(-1, 1)

    attentions, viabilities = [], []
    for start in range(0, len(frame), batch_size):
        stop = start + batch_size
        gather = data.gather_list if as_list else data.gather
        genes, fingerprints = gather(cell_rows[start:stop], drug_rows[start:stop])
        viability = forward(genes, fingerprints, dose[start:stop])
        attentions.append(hook.o.detach())
        viabilities.append(viability.detach())

    hook.close()
    return torch.cat(attentions), torch.cat(viabilities)


def run_combination_epoch(model, tensors, loss_fn, batch_size,
                          optimizer=None, generator=None):
    attention1, attention2, viability1, viability2, target = tensors
    training = optimizer is not None
    model.train(training)

    count = len(target)
    order = (torch.randperm(count, generator=generator, device=target.device)
             if training else torch.arange(count, device=target.device))

    totals, predictions, actuals = [], [], []
    for start in range(0, count, batch_size):
        pick = order[start:start + batch_size]
        if len(pick) < 2:            # BatchNorm needs more than one sample
            continue
        _, _, prediction = model([attention1[pick], attention2[pick],
                                  viability1[pick], viability2[pick]])
        loss, _, _ = loss_fn(prediction, target[pick])
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        totals.append(loss.detach())
        predictions.append(prediction.detach())
        actuals.append(target[pick])

    predicted = torch.cat(predictions).view(-1)
    observed = torch.cat(actuals).view(-1)
    return (torch.stack(totals).mean().item(),
            rmse(predicted, observed).item(),
            pearson(predicted, observed).item())


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def require_split(processed, folder, name):
    """Load a held-out split, refusing to fall back to the unsplit table.

    Training on almanac_mono.parquet or almanac_combo.parquet uses everything,
    including the rows the paper holds out, so the resulting scores cannot be
    compared with the published ones.
    """
    path = processed / folder / f"{name}.parquet"
    if not path.exists():
        raise SystemExit(
            f"missing {path}. "
            "Run: python scripts/preprocess.py --stage almanac_splits . "
            "Without it, fine-tuning and the combination model would train on "
            "the paper's test sets and their metrics would be meaningless.")
    return pd.read_parquet(path)


def split_trainval(frame, fraction=1 / 9, seed=0):
    """The paper splits its training-validation pool 8:1."""
    generator = np.random.default_rng(seed)
    mask = generator.random(len(frame)) < fraction
    return frame[~mask], frame[mask]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="raw directory, for the KEGG .gmt")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--stage", nargs="+", default=["all"],
                        choices=["all", "pretrain", "finetune", "combination"],
                        help="one or more stages, in order; 'all' means the "
                             "three of them. Naming a subset lets a rerun skip "
                             "work that is already correct.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--max-hours", type=float, default=10.5,
                        help="stop cleanly before Kaggle kills the session")
    parser.add_argument("--model", choices=["original", "fast"], default="original",
                        help="'original' is the authors' loop over 186 pathways; "
                             "'fast' is the same maths batched, pinned to it at "
                             "1e-10 by the tests. On a T4 an NCI60 epoch takes "
                             "31.5 min vs 6.0 min, so a 30-hour quota buys 57 "
                             "epochs or 300.")
    parser.add_argument("--buckets", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--drug-features", default="morgan",
                        help="'+'-joined drug feature sources. 'morgan' is the "
                             "paper's 512-bit fingerprint; 'chemberta' and "
                             "'molformer' are pretrained embeddings built by "
                             "scripts/embed_drugs.py; 'morgan+chemberta' "
                             "concatenates them.")
    parser.add_argument("--drug-feature-fill", choices=["intersect", "zero"],
                        default="intersect",
                        help="combine feature sources of unequal coverage: "
                             "'intersect' keeps only drugs in every source (the "
                             "paper's default); 'zero' keeps every drug the "
                             "first source covers and zero-fills missing "
                             "secondary features, so a partial source like "
                             "L1000 does not shrink the dataset.")
    parser.add_argument("--restrict-to-source", default=None,
                        help="restrict the drug universe to drugs "
                             "covered by this source (e.g. 'l1000'), "
                             "so different --drug-features compare on "
                             "the same drugs.")
    parser.add_argument("--no-standardize", action="store_true",
                        help="feed embeddings at their native scale instead of "
                             "z-scoring each dimension across the drug library")
    parser.add_argument("--curve-width", type=int, default=2,
                        help="width of the vector the four Hill-curve "
                             "parameters are read off. 2 is the published "
                             "value and reproduces the paper; at 2 the four "
                             "outputs span rank 1 of 4 and half the vector is "
                             "dead. 8 matches the layer above it.")
    parser.add_argument("--no-curve-relu", action="store_true",
                        help="drop the ReLU after the final BatchNorm, letting "
                             "the curve parameters go negative (ablation)")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="warm-start from a checkpoint trained on narrower "
                             "drug features; new input columns start at zero")
    parser.add_argument("--cell-matched-features", type=Path, default=None,
                        help="parquet of composite (NSC, CELL)-keyed drug "
                             "features; bypasses --drug-features")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    deadline = time.time() + args.max_hours * 3600 if args.max_hours else None

    banner(f"inputs  (device: {device})")
    gmt = next(args.data.glob("*kegg_legacy*.gmt"))
    data, gene_set, spec = build_data(
        args.processed, gmt, device, args.buckets,
        drug_features=args.drug_features,
        standardize=not args.no_standardize,
        fill_missing=args.drug_feature_fill == "zero",
        restrict_to_source=args.restrict_to_source,
        cell_matched_features=args.cell_matched_features)

    stages = (["pretrain", "finetune", "combination"]
              if "all" in args.stage else list(args.stage))
    print(f"  stages       : {', '.join(stages)}")

    model, forward, as_list = build_monotherapy(
        gene_set, args.model, args.buckets, device, drug_dim=data.drug_dim,
        curve_width=args.curve_width, curve_relu=not args.no_curve_relu)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"  model        : {args.model} ({parameters:,} parameters, "
          f"drug input {data.drug_dim})")
    print(f"  curve head   : width {args.curve_width}"
          f"{'' if not args.no_curve_relu else ', no ReLU'}"
          f"{'   (published)' if args.curve_width == 2 and not args.no_curve_relu else ''}")
    if args.init_from:
        warm_start(model, args.init_from, device)

    # Runs differing only in drug features produce identically-shaped output,
    # so record what made this one, next to the checkpoints it writes.
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({
        "drug_features": args.drug_features,
        "drug_feature_fill": args.drug_feature_fill,
        "restrict_to_source": args.restrict_to_source,
        "cell_matched_features": (str(args.cell_matched_features)
                                  if args.cell_matched_features else None),
        "drug_dim": int(data.drug_dim),
        "standardize": not args.no_standardize,
        "curve_width": args.curve_width,
        "curve_relu": not args.no_curve_relu,
        "model": args.model,
        "buckets": args.buckets,
        "seed": args.seed,
        "init_from": str(args.init_from) if args.init_from else None,
    }, indent=1), encoding="utf-8")

    if "pretrain" in stages:
        banner("stage 1/3  pretrain on NCI60")
        frame = pd.read_parquet(args.processed / "nci60_splits" / "trainval.parquet")
        frame = restrict_to_known(frame, data, label="nci60 pretrain")
        train_frame, val_frame = split_trainval(frame, seed=args.seed)
        print(f"  train {len(train_frame):,}   validation {len(val_frame):,}")

        density = estimate_density(train_frame.VIABILITY.to_numpy())
        loss_fn = CustomLoss(density).to(device)

        train_batches = MonotherapyBatches(
            data, train_frame.CELLNAME, train_frame.NSC, train_frame.CONCENTRATION,
            train_frame.VIABILITY, batch_size=args.batch_size, as_list=as_list)
        val_batches = MonotherapyBatches(
            data, val_frame.CELLNAME, val_frame.NSC, val_frame.CONCENTRATION,
            val_frame.VIABILITY, batch_size=args.batch_size, shuffle=False,
            as_list=as_list)

        run, finished = train_monotherapy(
            model, forward, train_batches, val_batches, loss_fn,
            args.out / "pretrain", 1e-2, args.max_epochs, deadline, "pretrain")
        if not finished:
            return 0

    if "finetune" in stages:
        banner("stage 2/3  fine-tune on NCI-ALMANAC monotherapy")
        best = args.out / "pretrain" / "best.pt"
        if best.exists():
            model.load_state_dict(torch.load(best, map_location=device,
                                             weights_only=False)["model"])
            print(f"  loaded pretrained weights from {best}")
        freeze_for_finetuning(model)

        frame = require_split(args.processed, "almanac_mono_splits", "trainval")
        frame = frame.rename(columns={"NSC1": "NSC"})
        frame = restrict_to_known(frame, data, label="almanac mono")
        train_frame, val_frame = split_trainval(frame, seed=args.seed)
        print(f"  train {len(train_frame):,}   validation {len(val_frame):,}")

        density = estimate_density(train_frame.VIABILITY.to_numpy())
        loss_fn = CustomLoss(density).to(device)

        train_batches = MonotherapyBatches(
            data, train_frame.CELLNAME, train_frame.NSC, train_frame.CONCENTRATION,
            train_frame.VIABILITY, batch_size=args.batch_size, as_list=as_list)
        val_batches = MonotherapyBatches(
            data, val_frame.CELLNAME, val_frame.NSC, val_frame.CONCENTRATION,
            val_frame.VIABILITY, batch_size=args.batch_size, shuffle=False,
            as_list=as_list)

        run, finished = train_monotherapy(
            model, forward, train_batches, val_batches, loss_fn,
            args.out / "finetune", 1e-3, args.max_epochs, deadline, "finetune")
        if not finished:
            return 0

    if "combination" in stages:
        banner("stage 3/3  combination therapy model")
        best = args.out / "finetune" / "best.pt"
        if best.exists():
            model.load_state_dict(torch.load(best, map_location=device,
                                             weights_only=False)["model"])
            print(f"  loaded fine-tuned weights from {best}")

        combo = require_split(args.processed, "almanac_combo_splits", "trainval")
        combo = restrict_to_known(combo, data, drug_cols=("NSC1", "NSC2"),
                                  label="almanac combo")
        print(f"  combination rows: {len(combo):,}  (trainval only)")

        print("  extracting pathway attention from the frozen Monotherapy model")
        first = pd.DataFrame({"CELLNAME": combo.CELLNAME, "NSC": combo.NSC1,
                              "CONCENTRATION": combo.CONCENTRATION1})
        second = pd.DataFrame({"CELLNAME": combo.CELLNAME, "NSC": combo.NSC2,
                               "CONCENTRATION": combo.CONCENTRATION2})
        attention1, viability1 = extract_monotherapy_outputs(
            model, forward, data, first, device, as_list)
        attention2, viability2 = extract_monotherapy_outputs(
            model, forward, data, second, device, as_list)
        target = torch.as_tensor(combo.VIABILITY.to_numpy(np.float32),
                                 device=device).view(-1, 1)

        indices = np.arange(len(combo))
        generator = np.random.default_rng(args.seed)
        held = generator.random(len(combo)) < 1 / 9
        train_idx = torch.as_tensor(indices[~held], device=device)
        val_idx = torch.as_tensor(indices[held], device=device)
        print(f"  train {len(train_idx):,}   validation {len(val_idx):,}")

        density = estimate_density(combo.VIABILITY.to_numpy()[~held])
        loss_fn = CustomLoss(density).to(device)

        combination = CombinationTherapyModel().to(device)
        optimizer = torch.optim.AdamW(combination.parameters(), lr=1e-2)
        run = Run("combination", combination, optimizer,
                  args.out / "combination", 1e-2)
        run.resume()

        pack = lambda idx: (attention1[idx], attention2[idx],
                            viability1[idx], viability2[idx], target[idx])
        train_tensors, val_tensors = pack(train_idx), pack(val_idx)

        while run.epoch < args.max_epochs:
            run.epoch += 1
            started = time.time()
            train_loss, _, _ = run_combination_epoch(
                combination, train_tensors, loss_fn, args.batch_size, optimizer)
            with torch.no_grad():
                val_loss, val_rmse, val_pcc = run_combination_epoch(
                    combination, val_tensors, loss_fn, args.batch_size)

            improved, should_stop = run.observe(val_loss)
            run.history.append({"epoch": run.epoch, "train_loss": train_loss,
                                "val_loss": val_loss, "val_rmse": val_rmse,
                                "val_pcc": val_pcc, "lr": run.lr})
            run.save(is_best=improved)
            print(f"  epoch {run.epoch:>3}  train {train_loss:.5f}  "
                  f"val {val_loss:.5f}  RMSE {val_rmse:.4f}  PCC {val_pcc:.4f}  "
                  f"{time.time() - started:.0f}s{'  *' if improved else ''}",
                  flush=True)

            if should_stop:
                print(f"  early stop: no improvement for {STOP_PATIENCE} epochs")
                break
            if deadline and time.time() > deadline:
                print("  time budget reached -- checkpoint saved, rerun to continue")
                return 0

        print(f"\n  paper reports RMSE 0.0854, PCC 0.9063 on the unseen pair set")

    banner("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
