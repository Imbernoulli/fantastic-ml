"""Wanda++ (regional gradient score and regional optimization).

Yang, Zhen, Ganesh, Galstyan, Huybrechts, Mueller, Kuebler, Swaminathan,
Mouchtaris, Bodapati, Susanj, Zhang, FitzGerald, Kumar. "Wanda++: Pruning Large
Language Models via Regional Gradients", Findings of ACL 2025, arXiv:2503.04992.
"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
import copy


class LayerPruner:
    """Wanda++ (regional gradient score and regional optimization)."""

    alpha = 100.0          # weight of the regional gradient in the score
    ro_iters = 5           # rounds of pruning + regional optimization per block
    ro_samples = 32        # calibration windows drawn per round
    ro_lr = 3e-7           # RMSprop learning rate of the regional optimization

    def prune(self, W, scaler_row, H, cfg, meta):
        raise RuntimeError("Wanda++ prunes whole blocks")

    def _f32(self, v):
        if torch.is_tensor(v):
            return v.float() if v.is_floating_point() else v
        if isinstance(v, (tuple, list)):
            return type(v)(self._f32(u) for u in v)
        if isinstance(v, dict):
            return {k: self._f32(u) for k, u in v.items()}
        return v

    def _ro_indices(self, n_windows, gen):
        m = min(self.ro_samples, n_windows)
        return torch.randperm(n_windows, generator=gen)[:m].tolist()

    def _window(self, inputs, j, dev):
        return inputs[j].unsqueeze(0).to(dev).float()

    def _input_sites(self, block, lin, names, inputs, kw, dev):
        """The block's linears in visit order, grouped by the tensor they read."""
        seen = {}

        def make(n):
            def hook(mod, inp, out):
                seen[n] = inp[0]
            return hook

        handles = [lin[n].register_forward_hook(make(n)) for n in names]
        with torch.no_grad():
            block(self._window(inputs, 0, dev), **kw)
        for h in handles:
            h.remove()
        sites = []
        for n in names:
            for site in sites:
                a, b = seen[site[0]], seen[n]
                if a is b or (a.shape == b.shape and a.data_ptr() == b.data_ptr()):
                    site.append(n)
                    break
            else:
                sites.append([n])
        seen.clear()
        return sites

    def _regional_gradient(self, block, lin, names, inputs, idx, kw, dev):
        """sqrt(mean over windows of (d ||block(x)||_2 / dW)^2), per weight."""
        params = [lin[n].weight for n in names]
        sq = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        with torch.enable_grad():
            for j in idx:
                loss = torch.norm(block(self._window(inputs, j, dev), **kw)[0])
                grads = torch.autograd.grad(loss, params)
                for s, g in zip(sq, grads):
                    s += g.detach().float() ** 2
                del loss, grads
        return {n: torch.sqrt(s / len(idx)) for n, s in zip(names, sq)}

    def _prune_in_order(self, block, lin, sites, G, cfgs, inputs, idx, kw, dev):
        """Score and prune one input site after the other: the input norm of a
        linear is the l2 norm of its input over every token of the windows in
        `idx`, taken on the block as pruned so far."""
        masks = {}
        for site in sites:
            acc = []

            def hook(mod, inp, out):
                x2 = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
                s = (x2 * x2).sum(dim=0)
                if acc:
                    acc[0] += s
                else:
                    acc.append(s)

            handle = lin[site[0]].register_forward_hook(hook)
            with torch.no_grad():
                for j in idx:
                    block(self._window(inputs, j, dev), **kw)
            handle.remove()
            xn = torch.sqrt(acc[0]).float().reshape(1, -1)
            for n in site:
                W = lin[n].weight.data
                metric = W.abs() * xn + self.alpha * W.abs() * G[n]
                cfg = cfgs[n]
                mask = select_by_metric(metric, cfg["sparsity"], cfg["prune_n"],
                                        cfg["prune_m"], per_output_row=True)
                W.masked_fill_(mask, 0.0)
                masks[n] = mask
        return masks

    def prune_block(self, block, cfgs, ctx):
        dev = ctx.device
        names = list(ctx.names)
        inputs = ctx.inputs
        N = inputs.shape[0]
        everything = list(range(N))
        kw = self._f32(dict(ctx.kwargs))
        block = block.float()
        for p in block.parameters():
            p.requires_grad_(False)
        lin = {n: block.get_submodule(n) for n in names}
        for n in names:
            lin[n].weight.requires_grad_(True)
        sites = self._input_sites(block, lin, names, inputs, kw, dev)
        dense = copy.deepcopy(block)
        gen = torch.Generator().manual_seed(1000003 * int(ctx.seed) + int(ctx.index))

        # Regional gradient of the unpruned block, kept for every round.
        G = self._regional_gradient(block, lin, names, inputs, everything, kw, dev)

        params = [lin[n].weight for n in names]
        opt = torch.optim.RMSprop(params, lr=self.ro_lr)
        for _ in range(self.ro_iters):
            idx = self._ro_indices(N, gen)
            with torch.no_grad():
                targets = [dense(self._window(inputs, j, dev), **kw)[0] for j in idx]
            self._prune_in_order(block, lin, sites, G, cfgs, inputs, idx, kw, dev)
            opt.zero_grad()
            with torch.enable_grad():
                for j, target in zip(idx, targets):
                    out = block(self._window(inputs, j, dev), **kw)[0]
                    loss = ((out - target) ** 2).sum()
                    loss.backward()
                    opt.step()
                    del out, loss
            del targets
        opt.zero_grad(set_to_none=True)
        del opt, dense

        # Final pass: regional gradient of the optimized block, then the masks.
        G = self._regional_gradient(block, lin, names, inputs, everything, kw, dev)
        masks = self._prune_in_order(block, lin, sites, G, cfgs, inputs,
                                     everything, kw, dev)
        return {n: (masks[n], lin[n].weight.data.detach().float().clone())
                for n in names}

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
