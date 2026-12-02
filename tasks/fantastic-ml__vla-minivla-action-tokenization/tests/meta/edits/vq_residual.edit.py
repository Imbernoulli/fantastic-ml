"""Residual VQ over the whole chunk (VQ-BeT; the MiniVLA action tokenizer).

PROVENANCE
  method : residual vector quantisation of an action chunk, VQ-BeT
           (Lee et al., "Behavior Generation with Latent Actions", arXiv:2403.03181,
           Sec. 3.1), used by MiniVLA as its action tokenizer (Belkhale & Sadigh,
           https://ai.stanford.edu/blog/minivla/, 2024): 61.4% (binning) -> 77% on
           LIBERO-90 with the SAME Qwen2.5-0.5B VLM.
  code   : jayLEE0301/vq_bet_official @09d4851, vqvae/vqvae.py (VqVae, EncoderMLP,
           the vendored vector_quantize_pytorch ResidualVQ) -- imported, not copied;
           training loop = Stanford-ILIAD/openvla-mini @0822b362
           vla-scripts/pretrain_vq.py:104-150 (VqVae.vqvae_update per batch).
  config : the released LIBERO-90 tokenizer
           Stanford-ILIAD/pretrain_vq  pretrain_vq+mx-libero_90+fach-7+ng-7+nemb-128+nlatent-512
           config.json: input_dim_w 7, n_latent_dims 512, vqvae_n_embed 128,
           vqvae_groups 7, encoder_loss_multiplier 1.0, act_scale 1.0;
           pretrain_vq.py defaults: batch_size 1028, epochs 200 (Adam lr 1e-3,
           wd 1e-4 inside VqVae). input_dim_h = H (fach = H - 1): every tokenizer of a
           setting sees the same chunk. 7 residual levels of 128 codes = 7 codes per
           chunk, the released tokenizer's string, at H = 8 and H = 32 alike.
  decode string: exactly 7 codes in [0, 128) (allowed_codes, then the end of the
           string); a string of another length is cut / zero-padded to 7 levels.
  decode : VQActionTokenizer.decode_token_ids_to_actions
           (prismatic/vla/action_tokenizer.py:157-176): draw_code_forward ->
           get_action_from_latent; eval mode, as the tokenizer is loaded there.
  departure: pretrain_vq.py streams batches from the shuffled RLDS action pipeline
           (256k shuffle buffer); here the same normalised training chunks are held
           in memory and reshuffled every epoch. Same batch size, same number of
           updates per epoch (ceil(N / 1028)), same 200 epochs.
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import numpy as np
import torch

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec


class CustomActionTokenizer(ActionChunkTokenizer):
    """VQ-BeT residual VQ over the (H, A) chunk, one code per residual level."""

    N_LATENT = 512
    N_EMBED = 128          # codes per level; the released LIBERO-90 tokenizer uses 128 of the V slots
    MAX_GROUPS = 7         # residual levels of the released tokenizer (ng-7)
    BATCH = 1028
    EPOCHS = 200

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.vq = None

    def _groups(self) -> int:
        return min(self.spec.token_budget, self.MAX_GROUPS)

    def _build(self, device: str):
        from vqvae.vqvae import VqVae

        return VqVae(
            input_dim_h=self.spec.horizon, input_dim_w=self.spec.action_dim,
            n_latent_dims=self.N_LATENT, vqvae_n_embed=min(self.N_EMBED, self.spec.vocab_size),
            vqvae_groups=self._groups(), eval=False, device=device, load_dir=None,
            encoder_loss_multiplier=1.0, act_scale=1.0,
        )

    def fit(self, chunks: np.ndarray) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        vq = self._build(device)
        data = torch.from_numpy(np.ascontiguousarray(chunks, dtype=np.float32)).to(device)
        n = data.shape[0]
        steps_per_epoch = (n + self.BATCH - 1) // self.BATCH
        gen = torch.Generator(device=device).manual_seed(0)
        for _ in range(self.EPOCHS):
            perm = torch.randperm(n, device=device, generator=gen)
            for s in range(steps_per_epoch):
                vq.vqvae_update(data[perm[s * self.BATCH:(s + 1) * self.BATCH]])
        # Inference form, exactly as VQActionTokenizer loads it: eval mode, on the CPU
        # (the training data pipeline tokenises on the CPU), optimiser dropped.
        vq.vqvae_optimizer = None
        for m in (vq.encoder, vq.decoder, vq.vq_layer):
            m.to("cpu")
        vq.vq_layer.eval()
        vq.device = "cpu"
        vq.vq_layer.device = "cpu"
        self.vq = vq

    @torch.no_grad()
    def encode(self, chunk: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(chunk, dtype=np.float32)).reshape(
            1, self.spec.horizon, self.spec.action_dim)
        _, code = self.vq.get_code(x)
        return code[0].reshape(-1).numpy().astype(np.int64)

    @torch.no_grad()
    def decode(self, codes: np.ndarray) -> np.ndarray:
        g = self._groups()
        c = np.zeros(g, dtype=np.int64)
        got = np.asarray(codes, dtype=np.int64)[:g]
        c[: len(got)] = got
        ids = torch.from_numpy(c).reshape(1, g).clamp(0, self.vq.vqvae_n_embed - 1)
        latent = self.vq.draw_code_forward(ids)
        out = self.vq.get_action_from_latent(latent)
        return out[0].numpy().astype(np.float64)

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        if position < self._groups():
            mask[: self.vq.vqvae_n_embed] = True
        else:
            mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
