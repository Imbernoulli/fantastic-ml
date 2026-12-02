"""Model loading and the fixed set of prunable linear layers.

OPT decoder blocks have six target projections; Llama and Qwen3 blocks have
seven. Qwen3 uses the Llama block layout; its per-head q/k RMSNorms are fixed.
OPT and Llama weights use float16; Qwen3 uses bfloat16. Calibration windows
have 2048 tokens on the Llama path. Embeddings, normalisation layers, positional
embeddings and the output head are never pruned.








"""

import json
from pathlib import Path

import torch
import torch.nn as nn

# The six projections in an OPT decoder block. `find_layers` returns them in
# module-declaration order; we fix the order explicitly so the artifact's record
# set is deterministic.
TARGET_LINEARS = ("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj",
                  "self_attn.out_proj", "fc1", "fc2")
# The seven projections in a Llama decoder block, in module-declaration order.
LLAMA_TARGET_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                        "mlp.down_proj")
# Window length on the Llama path (its configs declare far longer contexts than
# the 2048-token windows this family works in).
LLAMA_SEQLEN = 2048
# Model families that take the Llama path, and the dtype each is run in.
LLAMA_LIKE = {"llama": torch.float16, "qwen3": torch.bfloat16}


def _model_type(model_path):
    return json.loads((Path(model_path) / "config.json").read_text())["model_type"]


def model_dtype(model_path):
    """The dtype a checkpoint is run in: float16 for OPT and Llama,
    bfloat16 for Qwen3."""
    return LLAMA_LIKE.get(_model_type(model_path), torch.float16)


def load_opt(model_path, dtype=None):
    """Load the checkpoint without paying for weight init (main_opt.py:get_llm).

    The name is kept for the fixed pipeline that calls it; a Llama or Qwen3
    checkpoint (config `model_type` in LLAMA_LIKE) is loaded on the Llama path.
    """
    from transformers import OPTForCausalLM

    def skip(*args, **kwargs):
        pass

    mtype = _model_type(model_path)
    llama = mtype in LLAMA_LIKE
    if dtype is None:
        dtype = model_dtype(model_path)
    saved = (nn.init.kaiming_uniform_, nn.init.uniform_, nn.init.normal_)
    nn.init.kaiming_uniform_, nn.init.uniform_, nn.init.normal_ = skip, skip, skip
    try:
        if mtype == "llama":
            from transformers import LlamaForCausalLM
            model = LlamaForCausalLM.from_pretrained(str(model_path), torch_dtype=dtype)
        elif mtype == "qwen3":
            from transformers import Qwen3ForCausalLM
            model = Qwen3ForCausalLM.from_pretrained(str(model_path), torch_dtype=dtype)
        else:
            model = OPTForCausalLM.from_pretrained(str(model_path), torch_dtype=dtype)
    finally:
        nn.init.kaiming_uniform_, nn.init.uniform_, nn.init.normal_ = saved
    if llama:
        model.seqlen = LLAMA_SEQLEN
    else:
        # main_opt.py:get_llm sets `model.seqlen = model.config.max_position_embeddings`
        # (2048 for every OPT checkpoint), which is the block length both the
        # calibration windows and the perplexity evaluation use.
        model.seqlen = model.config.max_position_embeddings
    model.eval()
    return model


def load_tokenizer(model_path):
    """OPT: the slow GPT-2 BPE tokenizer, as the reference repo loads it. Llama /
    Qwen3: the fast one (a checkpoint may ship `tokenizer.json` only, with no
    sentencepiece model)."""
    from transformers import AutoTokenizer
    use_fast = _model_type(model_path) in LLAMA_LIKE
    return AutoTokenizer.from_pretrained(str(model_path), use_fast=use_fast)


def _is_llama(model):
    """True for every model on the Llama path (Llama and Qwen3)."""
    return getattr(model.config, "model_type", "") in LLAMA_LIKE


def decoder_layers(model):
    if _is_llama(model):
        return model.model.layers
    return model.model.decoder.layers


def get_linear(layer, name: str) -> nn.Linear:
    mod = layer
    for part in name.split("."):
        mod = getattr(mod, part)
    return mod


def find_target_linears(layer) -> dict:
    """The pruned linears of one decoder block, keyed by dotted name."""
    names = LLAMA_TARGET_LINEARS if hasattr(layer, "mlp") else TARGET_LINEARS
    out = {}
    for name in names:
        mod = get_linear(layer, name)
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"{name} is {type(mod)}, expected nn.Linear")
        out[name] = mod
    return out


def peripheral_to(model, device):
    """Move everything outside the decoder blocks (lib/prune_opt.py:58-92;
    for Llama / Qwen3 the embedding, the final norm and the rotary embedding)."""
    if _is_llama(model):
        inner = model.model
        inner.embed_tokens = inner.embed_tokens.to(device)
        inner.norm = inner.norm.to(device)
        if getattr(inner, "rotary_emb", None) is not None:
            inner.rotary_emb = inner.rotary_emb.to(device)
        return model
    dec = model.model.decoder
    dec.embed_tokens = dec.embed_tokens.to(device)
    dec.embed_positions = dec.embed_positions.to(device)
    for attr in ("project_in", "project_out", "final_layer_norm"):
        mod = getattr(dec, attr, None)
        if mod is not None:
            setattr(dec, attr, mod.to(device))
    return model
