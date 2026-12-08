"""Device-resident dataset for the Monotherapy model.

The published ``MonotherapyDataset`` rebuilds 186 tensors per batch out of
pandas object columns, which cost about 50 ms per batch of 1024 -- fine when
the model took 560 ms on CPU, but more than half of every step once the model
runs at 44 ms on a T4.

None of that work is necessary. There are only 66 cell lines, so their pathway
expression is a small fixed table that can be packed once and parked on the
GPU. Fingerprints are equally bounded. What is left per batch is an index
gather, which costs effectively nothing and needs no worker processes.

    data = MonotherapyTensorData(spec, expression_by_cellline, fingerprints)
    batches = MonotherapyBatches(data, cell_ids, drug_ids, dose, viability)
    for (genes, fp, dose), y in batches:
        prediction = model(genes, fp, dose)
"""

import numpy as np
import torch


def _index_and_values(table, ids=None):
    """Accept a DataFrame, a dict, or (ids, array) and return (ids, ndarray)."""
    if hasattr(table, "index") and hasattr(table, "values"):
        return list(table.index), np.asarray(table.values)
    if isinstance(table, dict):
        keys = list(table.keys())
        return keys, np.asarray([table[k] for k in keys])
    if ids is None:
        raise ValueError("ids must be given when passing a bare array")
    return list(ids), np.asarray(table)


class MonotherapyTensorData:
    """Pathway expression and fingerprints, packed once and held on device.

    Args:
        spec: the :class:`~ddprism.pathways.PathwaySpec` the model was built
            with. Bucket layout must match or the gathers will be misaligned.
        expression_by_cellline: mapping cell line -> sequence of P arrays, in
            the same pathway order as ``spec.names``.
        fingerprints: the drug feature table -- a DataFrame indexed by drug id,
            a dict, or an array plus ``drug_ids``. A binary array (Morgan
            fingerprints) is held as uint8 and cast per batch, which costs
            nothing and saves 4x memory; a float array (a pretrained embedding,
            or Morgan fused with one) is held as float32, because rounding the
            model's only view of a molecule to save memory is a bad trade.
    """

    def __init__(self, spec, expression_by_cellline, fingerprints,
                 drug_ids=None, device="cpu"):
        self.spec = spec
        self.device = torch.device(device)

        self.cell_ids = list(expression_by_cellline.keys())
        self.cell_index = {name: i for i, name in enumerate(self.cell_ids)}

        num_cells = len(self.cell_ids)
        self.expression = []
        for bucket in spec.buckets:
            block = torch.zeros(num_cells, bucket.size, bucket.max_genes,
                                dtype=torch.float32)
            for cell, name in enumerate(self.cell_ids):
                rows = expression_by_cellline[name]
                for local, pathway in enumerate(bucket.indices.tolist()):
                    values = torch.as_tensor(np.asarray(rows[pathway]),
                                             dtype=torch.float32)
                    block[cell, local, : values.numel()] = values
            self.expression.append(block.to(self.device))

        self.drug_ids, feature_array = _index_and_values(fingerprints, drug_ids)
        # Cell-matched mode: the feature table is keyed by (NSC, cell) tuples, so
        # the drug feature can be the drug's response IN THAT cell. Detected from
        # the id type; default (per-drug) behaviour is untouched.
        self.cell_matched = len(self.drug_ids) > 0 and isinstance(self.drug_ids[0], tuple)
        if self.cell_matched:
            self.fp_index = {(int(n), c): i for i, (n, c) in enumerate(self.drug_ids)}
            self.known_cellmatched = set(self.fp_index.keys())
            self.drug_index = {}
            # one trailing zero row as the fallback for an uncovered (drug, cell)
            feature_array = np.vstack(
                [feature_array, np.zeros((1, feature_array.shape[1]), dtype=feature_array.dtype)])
            self.zero_row = len(self.drug_ids)
        else:
            self.drug_index = {name: i for i, name in enumerate(self.drug_ids)}
        integral = feature_array.dtype.kind in "biu"
        self.fingerprints = torch.as_tensor(
            feature_array,
            dtype=torch.uint8 if integral else torch.float32).to(self.device)
        self.drug_dim = self.fingerprints.shape[1]

    def fp_rows(self, drug_ids, cell_ids):
        """Fingerprint-table row for each response. Per-drug by default; keyed by
        (drug, cell) when the feature table is cell-matched."""
        if not getattr(self, "cell_matched", False):
            return torch.as_tensor([self.drug_index[d] for d in drug_ids],
                                   dtype=torch.long).to(self.device)
        idx, z = self.fp_index, self.zero_row
        return torch.as_tensor(
            [idx.get((int(d), c), z) for d, c in zip(drug_ids, cell_ids)],
            dtype=torch.long).to(self.device)

    @property
    def nbytes(self):
        total = sum(block.numel() * block.element_size() for block in self.expression)
        return total + self.fingerprints.numel() * self.fingerprints.element_size()

    def describe(self):
        return (f"{len(self.cell_ids)} cell lines x {len(self.spec)} pathways, "
                f"{len(self.drug_ids):,} drugs x {self.drug_dim} features, "
                f"{self.nbytes / 1e6:.0f} MB on {self.device}")

    def gather(self, cell_rows, drug_rows):
        genes = [block[cell_rows] for block in self.expression]
        return genes, self.fingerprints[drug_rows].float()

    def build_pathway_list(self, expression_by_cellline):
        """Also keep one unpadded (cells, n_p) table per pathway.

        The authors' MonotherapyModel takes ``gene_expression_list`` -- 186
        separate tensors in pathway order -- while the vectorised model takes
        the bucketed padded form. Holding both costs nothing (the whole table is
        about 31 MB) and lets either model train from the same source.
        """
        self.per_pathway = []
        for pathway in range(len(self.spec)):
            width = self.spec.gene_counts[pathway]
            block = torch.zeros(len(self.cell_ids), width, dtype=torch.float32)
            for cell, name in enumerate(self.cell_ids):
                values = torch.as_tensor(
                    np.asarray(expression_by_cellline[name][pathway]),
                    dtype=torch.float32)
                block[cell, : values.numel()] = values
            self.per_pathway.append(block.to(self.device))
        return self

    def gather_list(self, cell_rows, drug_rows):
        """Inputs shaped for the authors' model: list of P tensors, (B, n_p)."""
        if not hasattr(self, "per_pathway"):
            raise RuntimeError("call build_pathway_list() first")
        genes = [block[cell_rows] for block in self.per_pathway]
        return genes, self.fingerprints[drug_rows].float()


class MonotherapyBatches:
    """Minibatches drawn straight out of device memory -- no DataLoader.

    Args:
        data: a :class:`MonotherapyTensorData`.
        cell_ids, drug_ids: per-response identifiers, looked up in ``data``.
        dose, viability: per-response floats.
    """

    def __init__(self, data, cell_ids, drug_ids, dose, viability,
                 batch_size=1024, shuffle=True, drop_last=False, generator=None,
                 as_list=False):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.generator = generator
        # as_list=True yields the authors' input format (186 separate tensors);
        # False yields the bucketed padded form the vectorised model wants.
        self.as_list = as_list

        device = data.device
        self.cell_rows = torch.as_tensor(
            [data.cell_index[c] for c in cell_ids], dtype=torch.long).to(device)
        self.drug_rows = data.fp_rows(drug_ids, cell_ids)
        self.dose = torch.as_tensor(
            np.asarray(dose), dtype=torch.float32).to(device).view(-1, 1)
        self.viability = torch.as_tensor(
            np.asarray(viability), dtype=torch.float32).to(device).view(-1, 1)

        if not (len(self.cell_rows) == len(self.drug_rows)
                == len(self.dose) == len(self.viability)):
            raise ValueError("cell_ids, drug_ids, dose and viability must align")

    def __len__(self):
        count = len(self.cell_rows)
        if self.drop_last:
            return count // self.batch_size
        return (count + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        count = len(self.cell_rows)
        if self.shuffle:
            order = torch.randperm(count, generator=self.generator,
                                   device=self.data.device)
        else:
            order = torch.arange(count, device=self.data.device)

        gather = self.data.gather_list if self.as_list else self.data.gather
        for start in range(0, count, self.batch_size):
            selected = order[start:start + self.batch_size]
            if self.drop_last and len(selected) < self.batch_size:
                break
            genes, fingerprints = gather(self.cell_rows[selected],
                                         self.drug_rows[selected])
            yield (genes, fingerprints, self.dose[selected]), self.viability[selected]
