"""null: the unmodified decoder (Marin July Grug MoE) as a routed model -- every block
once, in order, trained with the trainer's own fused loss.  Its training loss and its
evaluation are bit-identical to the default decoder's (tests/test_routing.py)."""
import torch.nn as nn

from moe_lm import routing as R


class Routed(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone

    def hidden(self, tokens, seq):
        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return Routed(cfg, backbone)
