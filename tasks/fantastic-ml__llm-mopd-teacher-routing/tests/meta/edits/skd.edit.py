"""SKD -- Speculative Knowledge Distillation: interleaved student/teacher sampling.

Sampling axis.  The rollouts are no longer pure student samples: while a rollout is guided the
student drafts a block of tokens, the rollout's domain teacher scores the block in one forward, and
the first drafted token that falls outside the teacher's top-K is replaced by a token sampled from
the teacher's distribution (the tokens after it are discarded and the student drafts on from the
replacement).  The student always finishes the answer itself.  The training signal is the shipped
starter's (the domain teacher's sampled-token log-ratio under the PPO surrogate) on the interleaved
sequences, so this arm changes the sampling and nothing else.

Xu et al., *Speculative Knowledge Distillation: Bridging the Teacher-Student Gap Through Interleaved
Sampling*, arXiv:2410.11325 (ICLR 2025); code google-research/google-research `speculative_kd`
@5b09c22d73 (`train/ddp_skd.py`, `transformers/candidate_generator.py` + `utils.py`, a patched
transformers 4.44.2 assisted-generation loop; `config/kd_train.yaml`).
The paper: the student proposes a block (gamma = 5 in practice), tokens are accepted while they lie in
the teacher's top-K (K = 25 in the main experiments and in the released config), the first rejected token
is re-sampled from the teacher's distribution and the block's remainder is dropped.  Accepting a drafted
token depends only on (prefix, token), so the accepted prefix is the same for any block length: a longer
block (here 64) yields the same interleaved distribution as gamma = 5 and needs fewer teacher-in-the-loop
rounds.  Released training objective (`distance_metric: kl`, also reverse_kl and jsd): the full-vocabulary
token-level forward KL between teacher and student on the interleaved sequence; released sampling
settings: student T 0.5 / top-p 0.5, teacher T 0.2 / top-p 0.5.

Deviations: (1) at most `SAMPLING_ROUNDS_MAX` rounds per rollout are guided (the harness's fixed
budget; the paper interleaves the whole sequence), after which the student finishes the answer alone;
(2) the task's own signal (k1 reverse-KL advantage on the sampled token, PPO surrogate) replaces the
released full-vocabulary forward KL (the paper leaves the divergence open: Algorithm 1 takes D as a
hyper-parameter), so that the arm differs from the starter in its sampling only; (3) rollouts are
sampled at the task's rollout temperature / top-p (T 1.0, top-p 1.0 by default; the released
near-greedy settings are outside RECIPE's bounds) and the re-sample is drawn from the teacher's full
distribution at that temperature (the paper does not say whether it is renormalised over the top-K;
Relay-OPD's SKD arm restricts it to the top-K and accepts at K = 5); (4) the teacher is the prompt's
domain teacher, one model per rollout; (5) the paper's tasks are 1K-10K-example distillation runs,
not 120 on-policy steps.
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}

SAMPLING = {"chunk": 64, "teacher": "domain"}
_TOPK = 25          # SKD's acceptance: the drafted token must be among the teacher's top-25


def draft_decision(view, sstate):
    # Keep the drafted tokens up to the first one outside the teacher's top-K; replace that one by a
    # sample from the teacher's distribution at its position.
    c = view.draft.numel()
    lp = view.teacher_lp
    own = lp[torch.arange(c, device=lp.device), view.draft]
    rank = (lp[:c] > own.unsqueeze(1)).sum(-1)          # 0 = the teacher's most likely token
    bad = (rank >= _TOPK).nonzero()
    if bad.numel() == 0:
        return {}
    j = int(bad[0])
    return {"keep": j, "replace": int(torch.multinomial(lp[j].exp(), 1))}


def route(batch, state):
    # Standard MOPD signal on the interleaved rollouts.
    T = batch.teacher_lp.shape[-1]
    idx = batch.domain_teacher.view(1, -1, 1).expand(1, -1, T)
    teacher = batch.teacher_lp.gather(0, idx).squeeze(0)
    return (teacher - batch.student_lp) * batch.mask


def token_loss(ctx):
    return ctx.pg_loss(ctx.advantage)
"""

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 55,
        "end_line": 72,
        "content": _BODY,
    },
]
