"""EAP-IG-activations, MIB circuit-track reference implementation (EAP-IG@7af394a attribute.py get_scores_ig_activations)."""
_CONTENT = '# ----- BEGIN EDITABLE REGION -----\ndef discover_circuit(ctx):\n    """EAP-IG-activations (MIB, Mueller et al., 2025, App. C): integrated gradients over\n    each component\'s own activations between counterfactual and clean, ig_steps=5\n    (MIB run_attribution.py default), counterfactual patching."""\n    attribute(ctx.model, ctx.graph, ctx.dataloader, ctx.attribution_metric, "EAP-IG-activations", "patching",\n              ig_steps=5, intervention_dataloader=ctx.dataloader)\n    return {"edge_scores": ctx.graph.scores.detach().float().cpu()}\n# ----- END EDITABLE REGION -----\n'

OPS = [
    {"op": "replace", "file": "mib-explanation/taskrt/custom_explanation.py",
     "start_line": 39, "end_line": 47, "content": _CONTENT},
]
