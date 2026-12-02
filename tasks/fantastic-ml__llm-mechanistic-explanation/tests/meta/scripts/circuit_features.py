"""Feature exchanges on trusted native MIB graph edges.

Each nonempty selection costs one native edge carrier, independent of the
encoder, latent count or basis. Duplicate carriers are rejected. This preserves
edge-only MIB costs and gives no computational-saving credit for packing many
native coordinates into a dense feature. Causal layer/site units are separate.

A circuit codec may only keep part of the sender's own activation: identity
coordinates, a trusted baked SAE, or an orthonormal linear subspace (one
identity-activation encoder layer whose decoder is its transpose). A kept
feature set then passes an orthogonal projection of the real clean-minus-
counterfactual difference. A learned nonlinear or non-orthonormal codec could
instead compute a new signal from the sender (for example a probe of the
model's own answer written into the logits) while paying for one edge.
"""
from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load as load_tensors, save_file

from feature_artifact import (Codec, InvalidArtifact, _keys, _snapshot, _unique, check_unavailable,
                              raise_if_nonfinite, review_flag)


def load_features(directory, graph, budgets, trusted_saes=None):
    directory = Path(directory)
    manifest = json.loads(_snapshot(directory / 'circuit_features.json', 16 << 20),
                          object_pairs_hook=_unique)
    _keys(manifest, ('version', 'codecs', 'plans'))
    if type(manifest['version']) is not int or manifest['version'] != 1:
        raise InvalidArtifact('unsupported circuit feature version')
    if not isinstance(manifest['codecs'], dict) or len(manifest['codecs']) > len(graph.edges):
        raise InvalidArtifact('invalid codec table')
    if not isinstance(manifest['plans'], list) or len(manifest['plans']) != len(budgets):
        raise InvalidArtifact('one feature plan is required per trusted budget')
    tensors = load_tensors(_snapshot(directory / 'circuit_features.safetensors', 2 << 30))
    if trusted_saes is None and any(isinstance(spec, dict) and spec.get('kind') == 'trusted_sae'
                                     for spec in manifest['codecs'].values()):
        from gemma_sae import BakedSAEs
        trusted_saes = BakedSAEs()
    codecs = {name: Codec(spec, tensors, graph.cfg['d_model'], trusted_saes or {})
              for name, spec in manifest['codecs'].items()}
    for codec in codecs.values():
        check_subspace_codec(codec)
    plans, used_codecs, used_tensors = [], set(), set()
    for entries, (_, max_edges) in zip(manifest['plans'], budgets):
        if not isinstance(entries, list) or len(entries) > len(graph.edges):
            raise InvalidArtifact('invalid native carrier list')
        plan, seen = {}, set()
        for entry in entries:
            _keys(entry, ('edge', 'codec', 'features'))
            edge = entry['edge']
            if not isinstance(edge, str) or edge not in graph.edges or edge in seen:
                raise InvalidArtifact('invented or overlapping native edge carrier')
            seen.add(edge)
            name = entry['codec']
            if not isinstance(name, str) or name not in codecs:
                raise InvalidArtifact('unknown circuit codec')
            codec = codecs[name]
            selected = entry['features']
            if selected is None:
                selected = list(range(codec.n_features))
            if (not isinstance(selected, list) or any(type(i) is not int or
                    not 0 <= i < codec.n_features for i in selected) or
                    len(selected) != len(set(selected))):
                raise InvalidArtifact('invalid circuit feature selection')
            used_codecs.add(name)
            used_tensors.update(codec.parameters_used)
            # Empty is exactly counterfactual: do not execute a biased/lossy
            # codec and never let recipient reconstruction roundoff leak clean.
            if selected:
                plan[edge] = (codec, selected)
        if len(plan) > max_edges:
            raise InvalidArtifact('native edge carrier budget exceeded')
        plans.append(plan)
    try:    # record-only: the evaluator never reads unreferenced tensors or codecs
        unused = sorted(set(tensors) - used_tensors) + sorted(f'codec {c}' for c in set(codecs) - used_codecs)
        if unused:
            review_flag('unused artifact payload', ', '.join(unused))
    except Exception as exc:  # noqa: BLE001
        check_unavailable('unused artifact payload', exc)
    raise_if_nonfinite(codecs.items())
    return plans


ORTHONORMAL_TOLERANCE = 1e-2


def check_subspace_codec(codec, tolerance=ORTHONORMAL_TOLERANCE):
    """Refuse a circuit codec that can do more than project the real edge.

    Trusted SAEs and identity pass. A learned codec must be one linear layer
    with identity activations, decoder exactly the encoder transpose, and every
    singular value of the encoder within `tolerance` of 1, so the exchange
    cf + W.T[:, S] W[S] (cur - cf) is a contraction of the actual difference.
    """
    kind = codec.spec['kind']
    if kind in ('identity', 'trusted_sae'):
        return
    encoder, decoder = codec.spec['encoder'], codec.spec['decoder']
    if len(encoder) != 1 or encoder[0]['activation'] != 'identity' or decoder['activation'] != 'identity':
        raise InvalidArtifact('circuit codec must be one identity-activation linear layer')
    weight = codec.w0.detach().float().cpu()
    if codec.nonfinite:
        # NaN / Inf weights: a non-finite result (load_features reports it); shape rules only
        if tuple(codec.w1.shape) != tuple(weight.T.shape) or weight.shape[0] > weight.shape[1]:
            raise InvalidArtifact('circuit codec decoder must be the encoder transpose')
        return
    if not torch.equal(codec.w1.detach().float().cpu(), weight.T):
        raise InvalidArtifact('circuit codec decoder must be the encoder transpose')
    if weight.shape[0] > weight.shape[1]:
        raise InvalidArtifact('circuit codec cannot have more features than native coordinates')
    singular = torch.linalg.eigvalsh(weight.double() @ weight.double().T).clamp_min(0).sqrt()
    if (singular - 1).abs().max() > tolerance:
        raise InvalidArtifact('circuit codec rows must be orthonormal')


def save_features(directory, manifest, tensors):
    directory = Path(directory)
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()},
              str(directory / 'circuit_features.safetensors'))
    (directory / 'circuit_features.json').write_text(json.dumps(manifest, allow_nan=False))


def exchange(codec, counterfactual, current, selected):
    """Keep selected current features and counterfactual recipient residual."""
    if not selected:
        return counterfactual
    if codec.spec['kind'] == 'identity' and len(selected) == codec.width:
        return current
    return codec.patch(counterfactual, current, selected)


def native_mask(graph, plan):
    mask = torch.zeros_like(graph.real_edge_mask)
    for name in plan:
        mask[graph.edges[name].matrix_index] = True
    return mask


def is_edge_only(plan):
    return all(codec.spec['kind'] == 'identity' and len(selected) == codec.width
               for codec, selected in plan.values())


def input_update(model, graph, counterfactual, current, plan, previous, receivers):
    """Native evaluate_graph input construction with selected feature deltas.

    The Gemma path retains the native per-attention-layer post-normalization:
    exchanges happen on individual raw head results BEFORE their layer sum and
    ln1_post. No selected codec sees any other sender or any recipient input.
    """
    from einops import einsum
    from eap.graph import AttentionNode

    width = model.cfg.d_model
    differences = counterfactual[..., :previous, :] - current[..., :previous, :]
    removed = (~graph.in_graph[:previous, receivers]).to(device=differences.device,
                                                        dtype=differences.dtype)
    if removed.ndim == 1:
        removed = removed[:, None]
    if not model.cfg.use_normalization_before_and_after:
        update = einsum(differences, removed, 'batch pos source hidden, source dest -> batch pos dest hidden')
        attention = None
    else:
        attention = torch.zeros((previous, model.cfg.n_layers), device=current.device, dtype=current.dtype)
        for node in graph.nodes.values():
            if isinstance(node, AttentionNode):
                index = graph.forward_index(node, attn_slice=False)
                if index < previous:
                    attention[index, node.layer] = 1
        non_attention = 1 - attention.any(-1).to(current.dtype)
        update = einsum(differences, removed, non_attention,
                       'batch pos source hidden, source dest, source -> batch pos dest hidden')
        attention_delta = einsum(differences, removed, attention,
                       'batch pos source hidden, source dest, source layer -> batch pos dest layer hidden')
        clean_attention = einsum(current[..., :previous, :], attention,
                       'batch pos source hidden, source layer -> batch pos layer hidden')
    receiver_indices = list(range(*receivers.indices(graph.n_backward))) if isinstance(receivers, slice) else [receivers]
    receiver_map = {index: destination for destination, index in enumerate(receiver_indices)}
    for name, (codec, selected) in plan.items():
        edge = graph.edges[name]
        source, target = edge.matrix_index
        if source >= previous or target not in receiver_map or not bool(edge.in_graph):
            continue
        if codec.spec['kind'] == 'identity' and len(selected) == width:
            continue
        before = current[..., source, :]
        delta = exchange(codec, counterfactual[..., source, :], before, selected) - before
        destination = receiver_map[target]
        if attention is not None and isinstance(edge.parent, AttentionNode):
            attention_delta[..., destination, edge.parent.layer, :] += delta
        else:
            update[..., destination, :] += delta
    if attention is not None:
        for layer in range(model.cfg.n_layers):
            if not bool(attention[:, layer].any()):
                continue
            clean = clean_attention[..., layer, :] + model.blocks[layer].attn.b_O
            changed = clean[..., None, :] + attention_delta[..., layer, :]
            update -= model.blocks[layer].ln1_post(clean)[..., None, :]
            update += model.blocks[layer].ln1_post(changed)
    return update


def evaluate_features(model, graph, plan, dataloader, metric):
    """Run native counterfactual/current forwards with fixed feature hooks.

    Uses MIB's tokenizer, native graph/pruning and original metric. Each source
    cache contains only that trusted graph sender's activation. Edge-only plans
    dispatch to the untouched native evaluate_graph function for exact parity.
    """
    from eap.evaluate import evaluate_graph
    from eap.utils import tokenize_plus

    if is_edge_only(plan):
        return evaluate_graph(model, graph, dataloader, metric, intervention='patching')
    if graph.neurons_in_graph is not None:
        raise InvalidArtifact('feature carriers require native edge granularity')
    graph.prune()
    for codec, _ in plan.values():
        codec.to(model.cfg.device)
    source_hooks = {}
    for node in graph.nodes.values():
        if node.name != 'logits':
            # An attention hook captures all heads together, once per layer.
            source_hooks.setdefault(node.out_hook, graph.forward_index(node))
    results = []
    for clean, corrupted, labels in dataloader:
        tokens, attention_mask, lengths, n_pos = tokenize_plus(model, clean)
        counter_tokens, _, _, _ = tokenize_plus(model, corrupted)
        values = torch.zeros((2, len(clean), n_pos, graph.n_forward, model.cfg.d_model),
                             device=model.cfg.device, dtype=model.cfg.dtype)

        def capture(phase, index, activations, hook):
            values[phase, :, :, index] = activations.detach()

        corrupted_hooks = [(hook, partial(capture, 0, index)) for hook, index in source_hooks.items()]
        current_hooks = [(hook, partial(capture, 1, index)) for hook, index in source_hooks.items()]

        def construct(previous, receivers, activations, hook):
            delta = input_update(model, graph, values[0], values[1], plan, previous, receivers)
            if activations.ndim == 3:
                delta = delta.squeeze(2)
            return activations + delta

        input_hooks = []
        for layer in range(model.cfg.n_layers):
            heads = [graph.nodes[f'a{layer}.h{h}'] for h in range(model.cfg.n_heads)]
            if any(bool(node.in_graph) for node in heads):
                node = heads[0]
                for qkv, hook in zip('qkv', node.qkv_inputs):
                    input_hooks.append((hook, partial(construct, graph.prev_index(node),
                        graph.backward_index(node, qkv=qkv, attn_slice=True))))
            node = graph.nodes[f'm{layer}']
            if bool(node.in_graph):
                input_hooks.append((node.in_hook, partial(construct, graph.prev_index(node), graph.backward_index(node))))
        node = graph.nodes['logits']
        input_hooks.append((node.in_hook, partial(construct, graph.prev_index(node), graph.backward_index(node))))
        with torch.inference_mode():
            with model.hooks(fwd_hooks=corrupted_hooks):
                model(counter_tokens, attention_mask=attention_mask)
            with model.hooks(fwd_hooks=current_hooks + input_hooks):
                logits = model(tokens, attention_mask=attention_mask)
            result = metric(logits, None, lengths, labels).cpu()
        results.append(result.reshape(-1))
    return torch.cat(results)
