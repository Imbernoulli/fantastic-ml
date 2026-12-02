"""RelP, relevance patching (Jafari, Eberle, Khakzar, Nanda, "RelP: Faithful and Efficient Circuit
Discovery in Language Models via Relevance Patching", arXiv:2508.21258 v2, NeurIPS 2025 MI
workshop). Reference code: github.com/FarnoushRJ/RelP @ 8219d6dc417c3fd7f318342cf61cd2a0c20b7250,
a TransformerLens fork that switches the rules on with cfg.use_lrp / cfg.LRP_rules.

RelP keeps attribution patching (activation difference times a coefficient, Eq. 3) and replaces
the local gradient by the propagation coefficient of Layer-wise Relevance Propagation. The rules
are those of the paper's Table 4 for gated-MLP models (Qwen2, Gemma2-2B) and the fork's default
LRP_rules = ['LN-rule', 'Identity-rule', 'Half-rule']:
  LN-rule        every LayerNorm/RMSNorm scale is a constant in the backward pass
                 (fork: components/{layer_norm,layer_norm_pre,rms_norm,rms_norm_pre}.py, x / scale.detach());
  Identity-rule  the MLP activation passes act(x)/x as a constant coefficient
                 (fork: utilities/activation_functions.py ModifiedAct, stabilize from lrp_utils.py);
  Half-rule      the gated-MLP product act(gate) * up sends half the gradient to each factor
                 (fork: components/mlps/gated_mlp.py, gate_out / 2 + (gate_out / 2).detach());
  0-rule         on linear layers, i.e. the plain gradient; no attention rule (paper App. A.1:
                 "No attention-specific rule (e.g., AH-rule) was used").

Deviations, all forced by the task interface or the model set:
  1. Edge scores. The paper scores nodes. Here the coefficient enters EAP's edge score exactly
     where the gradient does (sender activation difference . coefficient at the receiver input,
     EAP-IG@7af394a get_scores_eap, counterfactual patching), so RelP and EAP differ only in the
     backward rules. Discovery data, metric and batch are those of the EAP starter.
  2. Implementation. The rules are installed as TransformerLens 2.15.4 hooks on the frozen model
     (hook_scale, mlp.hook_pre / hook_pre_linear / hook_post) instead of the fork's patched
     modules. Forward values are the stock model's; the backward equals the fork's (CPU parity test
     against the fork on random Llama- and Gemma-2-shaped models: tests/test_mib_relp_parity.py).
  3. Llama-3.1-8B is not in the paper; it gets the gated-MLP rule set of Qwen2/Gemma2 unchanged.
  4. Gemma-2's attention and output logit soft-capping keep their plain gradients, as in the fork.
"""
_CONTENT = '''# ----- BEGIN EDITABLE REGION -----
def relp_rules(model):
    """Install RelP's backward rules (LN, Identity, Half) as permanent hooks; return their names."""
    from functools import partial

    def stabilize(z):
        return z + ((z == 0.).to(z) + z.sign()) * 1e-6

    names, saved = [], {}

    def add(name, function):
        model.add_hook(name, function, is_permanent=True)
        names.append(name)

    def keep(value, hook, key):
        saved[key] = value
        return value

    def relevance(value, hook, layer, act, gated):
        pre = saved.pop((layer, "pre"))
        shifted = stabilize(pre)
        coefficient = shifted * (act(pre) / shifted).detach()                  # Identity-rule
        if gated:
            coefficient = 0.5 * coefficient * saved.pop((layer, "linear"))     # Half-rule
        return value.detach() + (coefficient - coefficient.detach())

    for name in list(model.hook_dict):
        if name.endswith("hook_scale"):                                         # LN-rule
            add(name, lambda scale, hook: scale.detach())
    for layer, block in enumerate(model.blocks):
        base = f"blocks.{layer}.mlp"
        gated = f"{base}.hook_pre_linear" in model.hook_dict
        add(f"{base}.hook_pre", partial(keep, key=(layer, "pre")))
        if gated:
            add(f"{base}.hook_pre_linear", partial(keep, key=(layer, "linear")))
        add(f"{base}.hook_post", partial(relevance, layer=layer, act=block.mlp.act_fn, gated=gated))
    return names


def discover_circuit(ctx):
    """RelP (Jafari et al., 2025): EAP with LRP propagation coefficients in place of gradients
    (LN-, Identity- and Half-rule; counterfactual patching). See the baseline file for sources."""
    names = relp_rules(ctx.model)
    try:
        attribute(ctx.model, ctx.graph, ctx.dataloader, ctx.attribution_metric, "EAP", "patching",
                  intervention_dataloader=ctx.dataloader)
    finally:
        for name in set(names):
            ctx.model.hook_dict[name].remove_hooks("fwd", including_permanent=True)
    return {"edge_scores": ctx.graph.scores.detach().float().cpu()}
# ----- END EDITABLE REGION -----
'''

OPS = [
    {"op": "replace", "file": "mib-explanation/taskrt/custom_explanation.py",
     "start_line": 39, "end_line": 47, "content": _CONTENT},
]
