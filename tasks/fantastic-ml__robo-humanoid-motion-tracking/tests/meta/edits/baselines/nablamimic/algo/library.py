"""Working sets of a large motion library.

A library of many clips is cut into shards of SHARD_CLIPS clips in a fixed random order, so that every shard is a
random sample of the library. Training keeps a working set of WS_SHARDS shards as its reference tables and replaces
it by the next shards of a fixed random order at a fixed interval; the per-frame tables, the replay and the reset
statistics then hold one working set at a time, whatever the size of the library. A library of at most one working
set's clips is its own, only, working set.
"""

from __future__ import annotations

import numpy as np
import torch

from tracklab import task

SHARD_CLIPS = 2000
WS_SHARDS = 8


class WorkingSets:
    def __init__(self, lib: task.MotionLibrary, seed: int, shard_clips: int | None = None, ws_shards: int | None = None):
        shard_clips, ws_shards = shard_clips or SHARD_CLIPS, ws_shards or WS_SHARDS
        self.lib, self.ws_shards = lib, ws_shards
        clips = np.random.RandomState(1).permutation(lib.num_clips)  # which clips share a shard
        self.shards = [clips[i:i + shard_clips] for i in range(0, lib.num_clips, shard_clips)]
        self.order = np.random.RandomState(seed).permutation(len(self.shards))  # the order shards are visited in
        self.single = len(self.shards) <= ws_shards

    def __len__(self) -> int:
        """Distinct working sets before the order repeats."""
        return 1 if self.single else -(-len(self.shards) // self.ws_shards)

    def clips_of(self, index: int) -> np.ndarray:
        n = len(self.shards)
        picked = [self.order[(index * self.ws_shards + j) % n] for j in range(self.ws_shards)]
        return np.sort(np.concatenate([self.shards[s] for s in dict.fromkeys(picked)]))

    def get(self, index: int) -> task.MotionLibrary:
        """Working set ``index`` as a motion library of its own (frames renumbered, clips in library order)."""
        if self.single:
            return self.lib
        lib = self.lib
        clips = torch.as_tensor(self.clips_of(index), device=lib.clip_end.device)
        start, end = lib.clip_start[clips], lib.clip_end[clips]
        lengths = end - start
        ends = torch.cumsum(lengths, 0)
        # frame j of the working set is frame start[c] + (j - first frame of c in the working set) of the library
        clip_of = torch.repeat_interleave(torch.arange(clips.numel(), device=clips.device), lengths)
        frames = start[clip_of] + torch.arange(int(ends[-1]), device=clips.device) - (ends - lengths)[clip_of]
        arrays = {name: getattr(lib, name)[frames] for name in task.MOTION_FIELDS}
        return task.MotionLibrary(arrays, ends, [lib.names[int(c)] for c in clips])
