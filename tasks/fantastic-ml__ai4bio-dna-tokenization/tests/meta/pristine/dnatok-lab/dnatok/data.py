"""Fixed data pipeline of the DNA-tokenization task (read-only).

Nucleotide alphabet used everywhere in the harness (the tokenizer maps it to whatever it
likes):  A=0  C=1  G=2  T=3  N=4  PAD=5  (PAD only appears past a row's length).

Pretraining stream -- the Caduceus / HyenaDNA hg38 pipeline (kuleshov-group/caduceus@0060a6d8
``src/dataloaders/datasets/hg38_dataset.py``): the ``train`` intervals of
``human-sequences.bed`` are each extended to 2^20 bp and tiled into non-overlapping windows of
``WINDOW`` bp (``FastaInterval._compute_interval`` + the chromosome-end clamps of ``__call__``);
a window is reverse-complemented with probability 1/2 (``rc_aug``, Caduceus-PH). The windows
are visited in ONE fixed pseudo-random order (seeded by ``DATA_SEED``, identical for every
submission), so every arm sees exactly the same nucleotides in the same order.

The batches are produced in DataLoader worker processes. A tokenizer that needs CPU-side work
per batch (a static vocabulary, e.g. BPE or k-mers) implements ``cpu_encode``; it runs inside
those workers on the uint8 windows, and its output dict travels with the batch.

Repeat track (pretraining stream only): every pretraining batch also carries
``extra["repeat"]``, uint8 (B, L), 1 where UCSC's RepeatMasker annotation of hg38
(hg38.fa.out.gz, all repeat classes -- the annotation DNAChunker down-weights) marks the
nucleotide as a repeat, aligned with ``nuc`` (reversed together with a reverse-complemented
window). It is genome annotation of the pretraining windows only; downstream batches do not
carry it.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import numpy as np
import torch

A, C, G, T, N, PAD = 0, 1, 2, 3, 4, 5
ALPHABET = "ACGTN"
COMPLEMENT = np.array([T, G, C, A, N, PAD], dtype=np.uint8)
MAX_ALLOWED_LENGTH = 2 ** 20
DATA_SEED = 20240301

DATA_ROOT = Path(os.environ.get("DNATOK_DATA", "/data/dnatok"))


_DEC = np.frombuffer(b"ACGTN", dtype=np.uint8)


def decode(codes: np.ndarray) -> str:
    """uint8 codes (no PAD) -> 'ACGTN' string."""
    return _DEC[np.asarray(codes, dtype=np.uint8)].tobytes().decode()


_ENC = np.full(256, N, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _ENC[ord(_c)] = _i
    _ENC[ord(_c.lower())] = _i


def encode(seq: str) -> np.ndarray:
    return _ENC[np.frombuffer(seq.encode(), dtype=np.uint8)]


def reverse_complement(codes: np.ndarray) -> np.ndarray:
    return COMPLEMENT[codes[::-1]]


class Genome:
    """hg38 as one uint8 array per chromosome (pre-encoded at image-build time, memory-mapped)."""

    def __init__(self, root: Path = DATA_ROOT / "hg38"):
        self.root = Path(root)
        meta = json.loads((self.root / "chromosomes.json").read_text())
        self.lengths: Dict[str, int] = {k: int(v) for k, v in meta.items()}
        self._arr: Dict[str, np.ndarray] = {}

    def chrom(self, name: str) -> np.ndarray:
        a = self._arr.get(name)
        if a is None:
            a = np.load(self.root / f"{name}.npy", mmap_mode="r")
            self._arr[name] = a
        return a

    def fetch(self, name: str, start: int, end: int) -> np.ndarray:
        return np.asarray(self.chrom(name)[start:end], dtype=np.uint8)

    def repeat(self, name: str, start: int, end: int) -> np.ndarray:
        """uint8 (end - start,) RepeatMasker track (1 = repeat) of [start, end)."""
        key = "rep:" + name
        a = self._arr.get(key)
        if a is None:
            a = np.load(self.root / "repeat" / f"{name}.npy", mmap_mode="r")
            self._arr[key] = a
        b0, b1 = start // 8, (end + 7) // 8
        bits = np.unpackbits(np.asarray(a[b0:b1]), bitorder="little")
        return bits[start - 8 * b0:end - 8 * b0]


def _read_bed(path: Path, split: str):
    rows = []
    with open(path) as fh:
        for line in fh:
            c, s, e, sp = line.rstrip("\n").split("\t")[:4]
            if sp == split:
                rows.append((c, int(s), int(e)))
    return rows


class WindowIndex:
    """All Caduceus windows of one split: window w -> (interval w // shifts, shift w % shifts)."""

    def __init__(self, split: str, window: int, genome: Genome,
                 bed: Path = DATA_ROOT / "hg38" / "human-sequences.bed"):
        assert MAX_ALLOWED_LENGTH % window == 0, "window must divide 2^20"
        self.window = window
        self.shifts = MAX_ALLOWED_LENGTH // window
        self.rows = _read_bed(Path(bed), split)
        self.genome = genome

    def __len__(self):
        return len(self.rows) * self.shifts

    def coords(self, w: int):
        chrom, start, _ = self.rows[w // self.shifts]
        L = self.window
        clen = self.genome.lengths[chrom]
        s, e = start + (w % self.shifts) * L, start + (w % self.shifts + 1) * L
        if e > clen:  # FastaInterval.__call__: shift interval down
            s, e = clen - L, clen
        if s < 0:  # shift interval up
            s, e = 0, L
        return chrom, s, e

    def window_codes(self, w: int) -> np.ndarray:
        chrom, s, e = self.coords(w)
        return self.genome.fetch(chrom, s, e)

    def window_repeat(self, w: int) -> np.ndarray:
        chrom, s, e = self.coords(w)
        return self.genome.repeat(chrom, s, e)


class PretrainStream(torch.utils.data.IterableDataset):
    """Yields batch dicts {'nuc': uint8 (B, L), 'lengths': int64 (B,), 'extra': {...}} in the
    fixed order. Batch ``b`` is built by worker ``b % num_workers`` so the order does not depend
    on worker scheduling."""

    def __init__(self, split: str, window: int, batch_size: int, n_batches: int,
                 cpu_encode: Optional[Callable] = None, rc_aug: bool = True,
                 seed: int = DATA_SEED, start_batch: int = 0):
        super().__init__()
        self.split, self.window, self.batch_size = split, window, batch_size
        self.n_batches, self.cpu_encode, self.rc_aug = n_batches, cpu_encode, rc_aug
        self.seed, self.start_batch = seed, start_batch
        self._repeat_flagged = False

    def _order(self, n_windows: int) -> np.ndarray:
        return np.random.default_rng(self.seed).permutation(n_windows)

    def __iter__(self) -> Iterator[dict]:
        genome = Genome()
        idx = WindowIndex(self.split, self.window, genome)
        order = self._order(len(idx))
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        B = self.batch_size
        for b in range(self.start_batch, self.start_batch + self.n_batches):
            if b % nw != wid:
                continue
            lo = (b * B) % len(order)
            ws = order[lo:lo + B]
            if len(ws) < B:
                ws = np.concatenate([ws, order[:B - len(ws)]])
            rng = np.random.default_rng((self.seed, b))
            flips = rng.random(B) < 0.5 if self.rc_aug else np.zeros(B, bool)
            nuc = np.empty((B, self.window), dtype=np.uint8)
            rep = np.empty((B, self.window), dtype=np.uint8)
            for i, w in enumerate(ws):
                x = idx.window_codes(int(w))
                r = idx.window_repeat(int(w))
                nuc[i] = reverse_complement(x) if flips[i] else x
                rep[i] = r[::-1] if flips[i] else r
            lengths = np.full(B, self.window, dtype=np.int64)
            extra = dict(self.cpu_encode(nuc, lengths) or {}) if self.cpu_encode is not None else {}
            if "repeat" in extra and not self._repeat_flagged:
                # the harness's own track wins; recorded for review
                self._repeat_flagged = True
                print("REVIEW_FLAG: dna cpu_encode: returned the reserved key 'repeat'; the harness's "
                      "repeat track replaces it", flush=True)
            extra["repeat"] = rep
            yield {"batch_index": b, "nuc": torch.from_numpy(nuc), "lengths": torch.from_numpy(lengths),
                   "extra": {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
                             for k, v in (extra or {}).items()}}


class TrainCorpus:
    """Read access to the pretraining TRAIN split for ``Tokenizer.fit`` (e.g. learning a BPE
    vocabulary). ``sample(n, length)`` returns n uint8 windows drawn from train intervals with
    a fixed seed; the total is capped at ``MAX_FIT_NUCLEOTIDES``."""

    MAX_FIT_NUCLEOTIDES = 2 ** 30

    def __init__(self):
        self.genome = Genome()
        self._served = 0
        self.rows = _read_bed(DATA_ROOT / "hg38" / "human-sequences.bed", "train")

    def sample(self, n: int, length: int, seed: int = 0) -> List[np.ndarray]:
        if n * length + self._served > self.MAX_FIT_NUCLEOTIDES:
            raise ValueError(f"fit() may read at most {self.MAX_FIT_NUCLEOTIDES} nucleotides")
        self._served += n * length
        rng = np.random.default_rng((DATA_SEED, 7, seed))
        out = []
        for _ in range(n):
            c, s, e = self.rows[int(rng.integers(len(self.rows)))]
            e = min(s + MAX_ALLOWED_LENGTH, self.genome.lengths[c])
            st = int(rng.integers(s, max(s + 1, e - length)))
            out.append(self.genome.fetch(c, st, st + length))
        return out


def pad_batch(seqs: List[np.ndarray], max_len: Optional[int] = None):
    """List of uint8 arrays -> (uint8 (B, Lmax) right-padded with PAD, int64 lengths)."""
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    Lm = int(max_len or lens.max())
    out = np.full((len(seqs), Lm), PAD, dtype=np.uint8)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out, lens
