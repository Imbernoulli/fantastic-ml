"""regmean_pp for llm-model-merge-lineage.

RegMean++ (Nguyen et al., arXiv:2508.03121) as MergeBench runs it: RegMean's closed form,
merged LAYER BY LAYER, with every layer's input Grams computed on the inputs produced by the
already-merged earlier layers (first-layer inputs from the parent-initialised merged model);
alpha = 0.3, the RegMean++ paper's own value for both 2-3B model families (arXiv:2508.03121
App. C.3.2; MergeBench's scripts/merge.sh uses 0.1); non-layer, non-embedding tensors (final
norm) are the specialists' average, embeddings stay the parent's. Port of
merging_methods/regmean_plusplus.py, with Grams and the solve in fp32 as in `regmean`. Data:
the calibration split (MergeBench uses all 1000 pairs per domain), MergeBench's formatting,
max length 2048, one example per forward.


Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    ALPHA, MAXLEN = 0.3, 2048
    import copy
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    def fmt(ex):
        # the specialists' training prompt format (verbatim layout, incl. its indentation)
        return ("Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request." + chr(10)
                + "        " + chr(10) + "        ### Instruction:" + chr(10) + "        " + ex["prompt"] + chr(10)
                + "        " + chr(10) + "        ### Response:" + chr(10) + "        " + str(ex["response"]) + chr(10) + "        ")
    # merged model: parent, with non-layer non-embedding tensors averaged over the specialists
    init = {}
    for k in keys:
        if k.startswith("model.layers.") or "embed" in k or "lm_head" in k:
            init[k] = P[k]
        else:
            init[k] = (sum(w.get(k, dtype=torch.float32) for w in W) / len(W)).to(P[k].dtype)
    merged = ctx.build_model(init)
    layers = merged.model.layers

    class _Stop(Exception):
        pass

    # 1. first-layer inputs of the merged model, per domain (kept on the host)
    task_inputs = {}
    for d in lineage.domains:
        caught = []

        def pre(mod, args, kwargs):
            kw = {}
            for kk, v in kwargs.items():
                if isinstance(v, torch.Tensor):
                    kw[kk] = v.detach().cpu()
                elif isinstance(v, tuple):
                    kw[kk] = tuple(x.detach().cpu() for x in v)
                elif v is None or isinstance(v, (bool, int, float)):
                    kw[kk] = v
            if args:
                kw["hidden_states"] = args[0].detach().cpu()
            caught.append(kw)
            raise _Stop()

        h = layers[0].register_forward_pre_hook(pre, with_kwargs=True)
        for ex in ctx.calibration_examples(d):
            try:
                ctx.forward(merged, [fmt(ex)], max_length=MAXLEN)
            except _Stop:
                pass
        h.remove()
        task_inputs[d] = caught

    def to_dev(kw):
        out_kw = {}
        for kk, v in kw.items():
            if isinstance(v, torch.Tensor):
                out_kw[kk] = v.to(dev)
            elif isinstance(v, tuple):
                out_kw[kk] = tuple(x.to(dev) for x in v)
            else:
                out_kw[kk] = v
        return out_kw

    # 2. merge each layer on propagated inputs
    for li in range(len(layers)):
        prefix = "model.layers." + str(li) + "."
        sum_g, sum_gw = {}, {}
        for e, d in zip(experts, lineage.domains):
            layer = copy.deepcopy(layers[li])
            sdict = {k[len(prefix):]: lineage.nodes[e].weights.get(k, device=dev, dtype=P[k].dtype)
                     for k in keys if k.startswith(prefix)}
            layer.load_state_dict(sdict, strict=False)
            grams, cnt, hooks = {}, {}, []
            for name, mod in layer.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    def hook(m_, inp, outp, name=name):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()  # fp32 Gram
                        xtx = x.t() @ x
                        if name not in grams:
                            grams[name], cnt[name] = xtx / x.shape[0], x.shape[0]
                        else:
                            grams[name] = (grams[name] * cnt[name] + xtx) / (cnt[name] + x.shape[0])
                            cnt[name] += x.shape[0]
                    hooks.append(mod.register_forward_hook(hook))
            with torch.no_grad():
                for kw in task_inputs[d]:
                    layer(**to_dev(kw))
            for hh in hooks:
                hh.remove()
            for name, g in grams.items():
                eye = torch.eye(g.shape[0], dtype=g.dtype, device=g.device)
                g = g * (eye * (1 - ALPHA) + ALPHA)
                w = sdict[name + ".weight"].to(g.dtype)
                gw = g @ w.t()
                if name in sum_g:
                    sum_g[name] += g
                    sum_gw[name] += gw
                else:
                    sum_g[name], sum_gw[name] = g, gw
            del layer, grams
        new = {}
        for k in keys:
            if not k.startswith(prefix):
                continue
            sub = k[len(prefix):]
            name = sub[: -len(".weight")] if sub.endswith(".weight") else None
            if name in sum_g:
                g = sum_g[name].float()
                inv = torch.linalg.pinv(g) if (torch.linalg.cond(g) > 1e8 or bool((torch.diag(g) == 0).any())) else torch.inverse(g)
                new[sub] = (inv.to(sum_gw[name].dtype) @ sum_gw[name]).t()
            else:
                new[sub] = sum(w.get(k, device=dev, dtype=torch.float32) for w in W) / len(W)
        layers[li].load_state_dict({kk: v.to(P[prefix + kk].dtype) for kk, v in new.items()}, strict=False)
        # 3. propagate every domain's inputs through the merged layer
        if li < len(layers) - 1:
            with torch.no_grad():
                for d in lineage.domains:
                    for kw in task_inputs[d]:
                        hs = layers[li](**to_dev(kw))
                        hs = hs[0] if isinstance(hs, tuple) else hs
                        kw["hidden_states"] = hs.detach().cpu()
    sd = merged.state_dict()
    return {k: sd[k].detach().to("cpu", dtype=P[k].dtype) if k in sd else P[k].clone() for k in keys}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
