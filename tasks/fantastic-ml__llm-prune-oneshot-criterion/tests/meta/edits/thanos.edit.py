"""Thanos.

Ilin, Richtarik. "Thanos: A Block-wise Pruning Algorithm for Efficient Large
Language Model Compression", arXiv:2504.05346.
















































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Thanos."""


    blocksize = 512
    v_blocksize = 256
    percdamp = 0.01

    def prune(self, W, scaler_row, H, cfg, meta):
        sparsity = cfg["sparsity"]
        prune_n, prune_m = cfg["prune_n"], cfg["prune_m"]
        self.rows, self.columns = W.shape
        self.dev = W.device
        self.scaler_row = scaler_row
        W = W.clone().float()
        mask = torch.zeros_like(W, dtype=torch.bool)

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        damp = self.percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp

        Hinv = torch.linalg.inv(H)

        zeros = 0
        for i1 in range(0, self.columns, self.blocksize):
            i2 = min(i1 + self.blocksize, self.columns)
            if prune_n == 0:
                new_zeros, block_mask = self._unstructured(
                    W, Hinv, i1, i2, zeros, sparsity, self.v_blocksize)
                zeros += new_zeros
            else:
                block_mask = self._structured_n_m(
                    W, Hinv, i1, i2, prune_n, prune_m, self.v_blocksize)
            mask[:, i1:i2] = block_mask
            Hinv = torch.linalg.inv(H[i2:, i2:])

        return mask, W

    def _unstructured(self, W, Hinv, i1, i2, zeros, sparsity, v_blocksize):
        W1 = W[:, i1:i2]
        blocksize = i2 - i1

        local_W = W[:, i1:]
        glob_tmp = torch.abs(local_W) * torch.sqrt(self.scaler_row[i1:]).reshape((1, -1))
        estimate_zeros = int(sparsity * self.rows * self.columns - zeros)
        values, indices = torch.topk(glob_tmp.flatten(), estimate_zeros, largest=False)
        glob_mask = torch.zeros_like(local_W, dtype=torch.bool, device=self.dev)
        glob_mask.view(-1)[indices] = True
        mask = glob_mask[:, :blocksize]
        new_zeros = torch.sum(mask)

        num_lambdas_for_each_row = mask.sum(dim=1)
        max_non_zeros = (num_lambdas_for_each_row.max()).item()

        non_zero_indices = torch.nonzero(mask, as_tuple=False)
        cols_indices = non_zero_indices[:, 1]

        padded_indices_to_remove = torch.full((self.rows, max_non_zeros), -1,
                                              dtype=torch.int64, device=self.dev)
        range_tensor = torch.arange(max_non_zeros, device=self.dev).expand(
            self.rows, max_non_zeros)
        valid_entries_mask = range_tensor < num_lambdas_for_each_row.unsqueeze(1)
        padded_indices_to_remove.masked_scatter_(valid_entries_mask, cols_indices)

        valid_indices_mask = padded_indices_to_remove >= 0
        b = torch.zeros((self.rows, max_non_zeros), dtype=W1.dtype, device=self.dev)
        b[valid_indices_mask] = W1[torch.arange(self.rows, device=self.dev).unsqueeze(1),
                                   padded_indices_to_remove][valid_indices_mask]

        v_blocksize = min(self.rows, v_blocksize)

        for r in range(self.rows // v_blocksize + 1):
            r1 = r * v_blocksize
            if r1 > self.rows:
                continue
            r2 = min(r1 + v_blocksize, self.rows)
            v_current_block = min(self.rows - r1, v_blocksize)
            num_lambdas_for_current_block = num_lambdas_for_each_row[r1:r2]

            R = Hinv[padded_indices_to_remove[r1:r2]].transpose(1, 2)

            batch_indices = torch.arange(v_current_block, device=self.dev).view(
                -1, 1).expand(-1, max_non_zeros)
            R_hat = R[batch_indices, padded_indices_to_remove[r1:r2]]

            row_indices = torch.arange(max_non_zeros, device=self.dev).unsqueeze(1).unsqueeze(0).expand(
                v_current_block, max_non_zeros, max_non_zeros)
            col_indices = torch.arange(max_non_zeros, device=self.dev).unsqueeze(0).unsqueeze(1).expand(
                v_current_block, max_non_zeros, max_non_zeros)

            identity_mask = (row_indices >= num_lambdas_for_current_block.unsqueeze(1).unsqueeze(2)) \\
                & (row_indices == col_indices)
            zero_mask = (row_indices >= num_lambdas_for_current_block.unsqueeze(1).unsqueeze(2)) \\
                | (col_indices >= num_lambdas_for_current_block.unsqueeze(1).unsqueeze(2))

            R_hat[zero_mask] = 0
            R_hat[identity_mask] = 1

            lambdas = torch.linalg.solve(R_hat, b[r1:r2]).unsqueeze(2)
            W[r1:r2, i1:] -= torch.bmm(R, lambdas).squeeze(2)

        W1[mask] = 0

        return new_zeros, mask.clone()

    def _structured_n_m(self, W, Hinv, i1, i2, prune_n, prune_m, v_blocksize):
        W1 = W[:, i1:i2]
        blocksize = i2 - i1
        rows = W1.shape[0]

        tmp = torch.abs(W1) * torch.sqrt(self.scaler_row[i1:i2].reshape((1, -1)))

        cols = tmp.shape[1]
        num_chunks = cols // prune_m
        reshaped_tensor = tmp.reshape(rows, num_chunks, prune_m)
        _, indices = torch.topk(reshaped_tensor, prune_n, dim=2, largest=False)
        chunk_mask = torch.zeros_like(reshaped_tensor, dtype=torch.bool)
        chunk_mask.scatter_(2, indices, True)
        mask = chunk_mask.reshape(rows, num_chunks * prune_m)

        indices = torch.arange(0, blocksize, device=self.dev).unsqueeze(0).repeat(rows, 1)
        indices_to_remove = indices[mask].reshape(rows, -1)

        b = W1[mask].reshape(rows, -1)

        for r in range(rows // v_blocksize + 1):
            r1 = r * v_blocksize
            if r1 > rows:
                continue
            r2 = min(r1 + v_blocksize, rows)
            v_current_block = min(rows - r1, v_blocksize)

            R = Hinv[indices_to_remove[r1:r2]].transpose(1, 2)
            batch_indices = torch.arange(v_current_block, device=self.dev).view(
                -1, 1).expand(-1, blocksize // 2)
            R_hat = R[batch_indices, indices_to_remove[r1:r2]]

            lambdas = torch.linalg.solve(R_hat, b[r1:r2]).unsqueeze(2)

            W[r1:r2, i1:] -= torch.bmm(R, lambdas).squeeze(2)

        W1[mask] = 0
        return mask

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
