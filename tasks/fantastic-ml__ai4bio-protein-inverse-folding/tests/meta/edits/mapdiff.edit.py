"""MapDiff baseline for ai4bio-protein-inverse-folding (backbone-only, trained from scratch).

Reference: github.com/peizhenbai/MapDiff @ 6c1299584b71d3c53ad42e1d591459a59f299ed3 (MIT)
           model/prior_diff.py (Prior_Diff), model/diffusion.py (DiscreteMarginalTransition),
           utils.py (PredefinedNoiseScheduleDiscrete, cosine_beta_schedule_discrete,
           get_entropy, fuse_logits_by_log_probs, sin_mask_ratio_adapter, place_missing_cb,
           enable_dropout), model/egnn_pytorch/egnn_net.py (EGNN_NET) + egnn_pyg.py
           (EGNN_Sparse) + utils.py (nodeEncoder/edgeEncoder), model/ipa/ipa_net.py
           (IPANetPredictor) + ipa_attn.py + ipa_utils.py + rigid_utils.py (from_3_points),
           dataloader/cath_dataset.py (get_calpha_graph / get_node_features /
           get_edge_features / distance_featurizer / rec_residue_featurizer),
           dataloader/utils.py (dihedral), dataloader/collator.py (CollatorIPAPretrain,
           CollatorDiff), data/generate_graph_cath.py (get_struc2ndRes, pdb2graph),
           mask_ipa_pretrain.py + trainer/mask_ipa_trainer.py (stage 1), main.py +
           trainer/trainer.py (stage 2 + MC-dropout ensemble evaluation), conf/*.yaml.
Paper: Bai, Miljkovic, John, Lu, "Mask prior-guided denoising diffusion improves inverse
       protein folding", Nature Machine Intelligence 2025, doi:10.1038/s42256-025-01042-6
       (arXiv:2412.07815).

MapDiff = a discrete denoising diffusion over residue identity whose denoiser is an
equivariant graph network (EGNN, 6 layers, hidden 128, edge/coordinate/global updates), plus
an invariant-point-attention (IPA, 6 layers) MASK PRIOR that is pre-trained as a masked
residue-type model and then, at every denoising step, re-predicts the residues where the
EGNN is least certain; the two predictions are fused by an entropy-weighted average of
their logits (prior_diff.py:159-232). Two-stage recipe, both stages ported:
  stage 1  pretrain(train_loader, device)  = mask_ipa_pretrain.py: IPA trained alone as a
           masked residue-type model on the training split (CollatorIPAPretrain: 60% of
           residues are candidates, of which 80% masked / 10% replaced by a random other
           residue / 10% kept; CE over the candidates), Adam(lr 5e-4, betas (0.95,0.999)),
           OneCycleLR, grad-clip 5.0, 200 epochs (conf/train/train_mask_ipa.yaml).
  stage 2  training_loss(X, S, mask)       = Prior_Diff.forward (prior_diff.py:252-282):
           t ~ U{0..500}; x_t ~ q(x_t|x_0) with the MARGINAL transition (conf/diffusion/
           discrete_default.yaml noise_type: marginal; Q_t-bar = abar*I + (1-abar)*1 m^T,
           diffusion.py:44-70) and the cosine schedule (utils.py:126-164,230-239); the EGNN
           predicts x_0 (objective pred_x0) -> base_loss = CE(x_0 logits, native); the IPA
           prior gets the EGNN argmax with the top-entropy residues masked (mask ratio
           0.4 + 0.2*sin(pi/2*(1-abar_t)), conf/mask_prior/default.yaml) -> mask_loss = CE
           on the masked residues; loss = base_loss + mask_loss (trainer.py:119-120), so the
           prior keeps training jointly in stage 2 (main.py:350 optimises all parameters).
           Prior_Diff.diffusion_loss (the posterior-matching KL) exists in the repo but is
           NOT what main.py trains with, so it is not used here either.
  inference forward(X, mask) = Prior_Diff.mc_ddim_sample + trainer.test (prior_diff.py:
           159-250, trainer.py:203-222): x_T ~ marginal; DDIM with skip 100 over T=500
           (t = 500 -> 400 -> 300 -> 200 -> 100 -> 0, i.e. 5 denoiser+prior calls); at each
           step EGNN logits -> entropy mask -> IPA prior -> entropy-weighted logit fusion ->
           (not last step) the repo's approximate DDIM posterior (Q_ts = row-normalised
           Q_s-bar / Q_t-bar, elementwise) and a multinomial draw; the last step returns the
           fused logits. Ensemble: Monte-Carlo dropout (utils.enable_dropout: every nn.Dropout
           active at test time, the EGNN's final functional dropout stays off), the scored
           distribution is log_softmax of the MEAN of the member logits (trainer.py:219-245,
           evaluator.cal_perplexity), argmax of it = the prediction. Structure only: no native
           sequence enters forward.
T / DDIM / ensemble: reference 500 timesteps / ddim_steps 100 (= skip 100, 5 steps) / 50
members. Used here: 500 / skip 100 (5 steps) / ENSEMBLE members (class attribute, see
`InverseFoldingModel.ENSEMBLE`): the scaffold validates every epoch with this same forward,
so the member count is the one knob that trades checkpoint-selection cost against the
reference's 50-member test ensemble (documented in the class).

BACKBONE-ONLY INPUT (this task's contract) -- the feature table. The reference builds its
graph from the full-atom PDB (data/generate_graph_cath.py pdb2graph); here everything is
computed inside the model from X = (N, CA, C, O), with residues lacking coordinates dropped and
the chain re-packed (the reference drops such residues from the PDB the same way,
cath_dataset.py:651-690):
  node input (31-d, egnn.yaml input_feat_dim; nodeEncoder blocks [20,1,1,4,5]):
    [0:20]  noisy residue one-hot x_t                         -> same (diffusion state)
    [20]    per-residue SASA, z-scored per protein, Bio.PDB ShrakeRupley(probe 1.4, 100 pts)
            over ALL atoms incl. side chains (cath_dataset.py:361-392)
                                   -> SUBSTITUTED: the same Shrake-Rupley algorithm (golden-
            spiral 100 points, probe 1.4, Biopython radii N 1.55 / C 1.70 / O 1.52, residue =
            sum of its atoms, same per-protein z-score) over the atoms a backbone has: N, CA,
            C, O and the repo's VIRTUAL CB (utils.place_missing_cb geometry, placed for every
            residue so Gly is not marked). The sphere is oriented in each residue's backbone
            frame (instead of the global frame) so the feature is SE(3)-invariant up to float
            rounding of single sphere points (measured: z-score change <= 0.04 under a random
            rigid motion, vs 0.38 with the global-frame sphere).
            Side-chain atoms are residue identity and are forbidden by the contract.
    [21]    CA crystallographic B-factor, z-scored per protein (cath_dataset.py:364-392)
                                   -> DROPPED: experimental, not a function of the backbone
            geometry. Held at 0 (= its per-protein z-scored mean, exactly what a constant
            B-factor gives the reference featurizer); its Linear(1,128) block is kept so the
            architecture and parameter count are the reference's.
    [22:26] sin/cos of two backbone dihedrals (cath_dataset.py:397-428 + dataloader/utils.py
            dihedral)                 -> same, from the backbone, reproduced exactly incl. the
            repo's conventions: "phi" = dihedral(C_i, N_i, CA_i, N_i+1), psi = dihedral(N_i,
            CA_i, C_i, N_i+1), last residue 0, and utils.dihedral returns DEGREES in [0, 360)
            which np.sin/np.cos then read as radians (kept: it is the trained feature).
    [26:31] mu_r_norm, 5 softmax-weighted neighbour-direction norms over the k-NN
            (cath_dataset.py:505-516) -> same (CA k-NN geometry).
  secondary structure (8-d, ss_mlp, added after the node embedding, egnn.yaml embed_ss: -3):
            DSSP 8-state one-hot [E,L,I,T,H,B,G,S] from mkdssp on the PDB
            (generate_graph_cath.py:29-67) -> SUBSTITUTED by an in-model re-implementation of
            DSSP (Kabsch & Sander 1983, following mkdssp 2.x: electrostatic H-bond energy with
            the amide H placed from the previous C=O, two best acceptors per donor, < -0.5
            kcal/mol, CA < 9 A; n-turns; H / G / I minimal helices with mkdssp's priorities;
            parallel / antiparallel bridges, ladders and bulge-linked ladders -> E / B; turns
            T; bends S (kappa > 70 deg); C-N > 2.5 A chain breaks). DSSP is defined on the
            backbone only; no external binary is called. Proline is not special-cased (its
            missing amide H would be residue identity).
  edges (k-NN, k = 10 within 30 A, cath_dataset.py:481-499 with c_alpha_max_neighbors = 10
         from dataloader/utils.py:35; 93-d, edgeEncoder blocks [65,1,15,12]):
    [0:65]  one-hot |i - j| capped at 64             -> same
    [65:80] 15 Gaussian CA-CA distance features      -> same (distance_featurizer, divisor 4)
    [80]    contact flag d <= 8 A                    -> same
    [81:93] local-frame orientation p, q, k, t (n_i, u_i, v_i frame of the target residue,
            cath_dataset.py:451-470,546-570)         -> same
  coordinates: CA positions, updated equivariantly by the EGNN (update_coors) -> same.
  IPA prior input: atom_pos = [N, CA, C, virtual CB, O] (generate_graph_cath.py:98-101; the repo
            replaces every CB by the virtual one) -> same; IPA's own dihedral / pairwise-RBF /
            relative-position features (ipa_net.py:11-70) are backbone-only already.
  The scaffold's k_neighbors (30) is not used: MapDiff's graph is the k = 10 graph above.

Deviations from the reference (all others are reproduced): (1) backbone-only features as in
the table; (2) batch size 8 for both stages (the repo's conf/train/train_diff.yaml and
train_mask_ipa.yaml say 8; the top-level conf/diff_config.yaml / mask_pretrain.yaml override it
to 1, i.e. 5.4M optimiser steps for 100 + 200 epochs, which does not fit the per-setting
budget); with batch > 1 the EGNN feed-forward LayerNorms (torch_geometric LayerNorm called
without `batch`, which at the reference's batch size 1 normalises over the one graph) are
applied per graph, and the IPA dihedrals of the last residue are zeroed as the reference's
F.pad does for an unpadded chain, so every protein is computed exactly as it is at batch 1;
(3) stage 2 uses the scaffold's fixed optimiser (AdamW betas (0.9, 0.98), wd 0, OneCycle,
clip 1.0, 50 epochs -- see (8)) with the reference lr 5e-4 via CONFIG_OVERRIDES, instead of Adam betas
(0.95, 0.999); stage 1 uses the reference optimiser exactly; (4) the marginal transition's
residue distribution (data/source/train_marginal_x.pt, the CATH 4.2 training composition) is
re-estimated from each setting's own training split during stage 1 (the repo ships one per
training set: train_marginal_x.pt / train_magrinal_x_4_3.pt) and initialised to the CATH 4.2
file's values; (5) checkpoint selection: the best of the 50-member validations run every 10
diffusion epochs (validate_every = 10), instead of every 50; (6) torch only (no torch_geometric / scipy): scatter ops, truncated-normal
init and the Rigid frames are re-implemented with identical math; (7) the MC ensemble members
are run as replicated graphs in one batch when memory allows (each copy draws its own noise and
dropout, the same distribution as sequential calls); (8) REDUCED RECIPE, sized for the
~100 GPU-h per-task budget:
stage 1 runs 67 epochs and stage 2 50 (reference: 200 and 100), each a complete OneCycle of that
length (stage 2 via CONFIG_OVERRIDES epoch_fraction 0.5); model size, ensemble 50 and DDIM are
unchanged; (9) execution only, same math: the IPA prior runs on length-sorted sub-batches (the reference
runs batch size 1, so a padded batch of 8 would waste ~2.5x of the L x L pair stack; proteins do
not interact in IPANetPredictor), its pair encoder / edge transitions are activation-checkpointed
in training (the repo has the same checkpoint call commented out, ipa_net.py:107), and the
per-protein SASA / DSSP features are memoised by a digest of the coordinates.
Validation of the port (reference repo in its own environment, torch 2.4.1 + torch_geometric
2.4.0 + Biopython 1.81 + mkdssp 2.2.1): edges / edge features / mu_r_norm / virtual CB match the
repo's pdb2graph on a backbone+virtual-CB PDB to float precision, dihedrals to 3e-3 (float32 vs
float64 degrees-read-as-radians), DSSP agrees with mkdssp 2.2.1 on 29,581 of 29,582 residues
(158 CATH 4.2 training chains, 60 of them with missing-residue chain breaks), the
Shrake-Rupley code reproduces Biopython's per-residue SASA exactly in the global sphere frame;
the port's state_dicts load strict=True into the repo's EGNN_NET / IPANetPredictor, logits agree
(EGNN 3e-6; IPA 4e-6 on identically shaped input), and training_loss equals Prior_Diff.forward's
base_loss + mask_loss under the same RNG stream.
"""

_FILE = "ProteinInvBench/custom_invfold.py"

_CONTENT = r"""\
# =====================================================================
# EDITABLE SECTION START — MapDiff baseline (mask-prior-guided discrete diffusion)
# =====================================================================
# MapDiff (Bai et al., Nature Machine Intelligence 2025, arXiv:2412.07815), ported from
# github.com/peizhenbai/MapDiff @ 6c129958 (MIT) and trained from scratch on a backbone-only
# input. Denoiser = EGNN_NET (model/egnn_pytorch/egnn_net.py + egnn_pyg.py EGNN_Sparse),
# mask prior = IPANetPredictor (model/ipa/ipa_net.py + ipa_attn.py), diffusion = Prior_Diff
# (model/prior_diff.py) with the marginal transition (model/diffusion.py) and the cosine
# schedule (utils.py). Two stages: pretrain() = mask_ipa_pretrain.py, training_loss() =
# Prior_Diff.forward, forward() = Prior_Diff.mc_ddim_sample + the MC-dropout ensemble of
# trainer.test. Side-chain / experimental node features are replaced by backbone-derived
# ones (SASA over backbone + virtual CB, in-model DSSP) or dropped (B-factor); see the
# baseline file's docstring for the full feature table.

import numpy as np

_MD_T = 500                    # conf/diffusion/discrete_default.yaml timesteps
_MD_DDIM_SKIP = 100            # ddim_steps: 100 -> range(0, 500, 100), 5 reverse steps
_MD_KNN = 10                   # dataloader/utils.py:35 c_alpha_max_neighbors
_MD_CUTOFF = 30.0              # cath_dataset.py:153 cutoff
_MD_SEQ_CUT = 64               # cath_dataset.py:154 seq_dist_cut
_MD_SS = 'ELITHBGS'            # generate_graph_cath.py:30 one-hot order ('L' = loop)
# data/source/train_marginal_x.pt (CATH 4.2 training composition), permuted from the repo's
# 'ARNDCQEGHILKMFPSTWYV' order to this scaffold's ALPHABET; re-estimated in pretrain().
_MD_MARGINAL_CATH42 = [0.08349475, 0.01324860, 0.05842525, 0.06917161, 0.04002751,
                       0.07259911, 0.02388958, 0.05929386, 0.05787969, 0.09628557,
                       0.01656968, 0.04154604, 0.04507126, 0.03698992, 0.05199463,
                       0.06060698, 0.05352796, 0.07220512, 0.01304318, 0.03412969]


# ----------------------------------------------------------------------------------------
# scatter helpers (torch_scatter / torch_geometric equivalents)
# ----------------------------------------------------------------------------------------
def _md_scatter_sum(src, index, n):
    out = torch.zeros((n,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def _md_scatter_mean(src, index, n):
    s = _md_scatter_sum(src, index, n)
    c = _md_scatter_sum(torch.ones_like(src[:, :1]), index, n).clamp(min=1)
    return s / c


class _MdGraphLayerNorm(nn.Module):
    # torch_geometric.nn.norm.LayerNorm(mode='graph'): one mean/variance per GRAPH over all of
    # its nodes and channels. std_form=True is the reference's batch=None path
    # (x / (x.std(unbiased=False) + eps)), used where the reference calls it without `batch`
    # (EGNN_NET ff_list, egnn_net.py:54-56) -- at the reference's batch size 1 that is the one
    # graph, so it is applied per graph here.
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x, batch, n_graphs, std_form=False):
        cnt = (_md_scatter_sum(torch.ones_like(x[:, 0]), batch, n_graphs) * x.shape[-1]).clamp(min=1)
        mean = _md_scatter_sum(x.sum(-1), batch, n_graphs) / cnt
        xc = x - mean[batch].unsqueeze(-1)
        var = _md_scatter_sum((xc * xc).sum(-1), batch, n_graphs) / cnt
        if std_form:
            out = xc / (var.sqrt() + self.eps)[batch].unsqueeze(-1)
        else:
            out = xc / (var + self.eps).sqrt()[batch].unsqueeze(-1)
        return out * self.weight + self.bias


# ----------------------------------------------------------------------------------------
# backbone-only featurizer (dataloader/cath_dataset.py get_calpha_graph & co.)
# ----------------------------------------------------------------------------------------
def _md_place_cb(N, CA, C):
    # utils.place_missing_cb -> place_fourth_atom(C, N, CA, 1.522, 1.927, -2.143)
    bc = F.normalize(N - CA, dim=-1)
    nv = F.normalize(torch.cross(N - C, bc, dim=-1), dim=-1)
    m1 = torch.cross(nv, bc, dim=-1)
    l, pl, dh = 1.522, 1.927, -2.143
    cb = CA + bc * (l * math.cos(pl)) + m1 * (l * math.sin(pl) * math.cos(dh)) \
        + nv * (-l * math.sin(pl) * math.sin(dh))
    return torch.nan_to_num(cb, nan=0.0)


def _md_dihedral_deg(p1, p2, p3, p4):
    # dataloader/utils.py:362-420 dihedral(): degrees in [0, 360)
    v12, v23, v34 = p2 - p1, p3 - p2, p4 - p3
    n1 = torch.cross(v12, v23, dim=-1)
    n2 = torch.cross(v23, v34, dim=-1)
    cos = (n1 * n2).sum(-1) / (n1.norm(dim=-1) * n2.norm(dim=-1)).clamp(min=1e-12)
    tors = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
    tors = torch.where((n1 * v34).sum(-1) >= 0, tors, 360.0 - tors)
    return torch.where(tors == 360.0, torch.zeros_like(tors), tors)


def _md_frames(N, CA, C):
    # cath_dataset.py:455-461: u = N-CA, t = C-CA, n = u x t, v = n x u (unit)
    u = F.normalize(N - CA, dim=-1)
    t = F.normalize(C - CA, dim=-1)
    n = F.normalize(torch.cross(u, t, dim=-1), dim=-1)
    v = torch.cross(n, u, dim=-1)
    return n, u, v


def _md_golden_sphere(n=100):
    # Bio.PDB.SASA.ShrakeRupley._compute_sphere
    dl = math.pi * (3 - 5 ** 0.5)
    dz = 2.0 / n
    lon, z, pts = 0.0, 1 - dz / 2, []
    for _ in range(n):
        r = (1 - z * z) ** 0.5
        pts.append([math.cos(lon) * r, math.sin(lon) * r, z])
        z -= dz
        lon += dl
    return torch.tensor(pts, dtype=torch.float32)


_MD_SR_RADII = [1.55, 1.70, 1.70, 1.52, 1.70]   # N, CA, C, O, CB (Bio.PDB.SASA ATOMIC_RADII)
_MD_SR_PROBE = 1.4
_MD_SR_KNN = 64                                  # residues searched for occluding atoms


@torch.no_grad()
def _md_sasa(atoms, valid, frames=None, sphere=None):
    # Shrake-Rupley per residue over [N, CA, C, O, CB] (cath_dataset.py:361-392 uses
    # Bio.PDB ShrakeRupley(probe 1.4, n_points 100) at level 'R' over all atoms).
    # atoms (L,5,3) of ONE protein (packed, valid residues first), frames (L,3,3) rows =
    # residue frame axes (sphere oriented per residue -> SE(3)-invariant) or None (global).
    L = atoms.shape[0]
    dev = atoms.device
    rad = torch.tensor(_MD_SR_RADII, device=dev) + _MD_SR_PROBE           # (5,)
    sph = (sphere if sphere is not None else _md_golden_sphere()).to(dev)  # (P,3)
    P = sph.shape[0]
    if frames is not None:
        sph_r = torch.einsum('pk,lkj->lpj', sph, frames)                 # (L,P,3)
    else:
        sph_r = sph.unsqueeze(0).expand(L, -1, -1)
    pts = atoms[:, :, None, :] + rad[None, :, None, None] * sph_r[:, None, :, :]   # (L,5,P,3)
    ca = atoms[:, 1]
    K = min(_MD_SR_KNN, L)
    Dca = torch.cdist(ca, ca)
    Dca = Dca.masked_fill(~(valid[:, None] & valid[None, :]), float('inf'))
    dk, nb = torch.topk(Dca, K, dim=-1, largest=False)                    # (L,K)
    nb_ok = torch.isfinite(dk)
    nb_atoms = atoms[nb]                                                  # (L,K,5,3)
    nb_rad = rad[None, None, :].expand(L, K, 5)
    nb_ok = nb_ok[:, :, None].expand(L, K, 5)
    is_self_res = (nb == torch.arange(L, device=dev)[:, None])            # (L,K)
    acc = torch.zeros(L, 5, device=dev)
    for a in range(5):
        p = pts[:, a]                                                     # (L,P,3)
        d = torch.cdist(p, nb_atoms.reshape(L, K * 5, 3))                 # (L,P,K*5)
        occ = (d < nb_rad.reshape(L, 1, K * 5)) & nb_ok.reshape(L, 1, K * 5)
        selfmask = torch.zeros(L, K, 5, dtype=torch.bool, device=dev)
        selfmask[:, :, a] = is_self_res
        occ = occ & ~selfmask.reshape(L, 1, K * 5)
        acc[:, a] = (~occ.any(-1)).float().sum(-1)
    area = acc * (rad * rad * (4 * math.pi / P))[None, :]
    return area.sum(-1) * valid.float()


def _md_zscore(x, valid):
    n = valid.float().sum().clamp(min=1)
    mean = (x * valid).sum() / n
    var = (((x - mean) * valid) ** 2).sum() / (n - 1).clamp(min=1)
    out = (x - mean) / (var.sqrt() + 1e-9)
    return out * valid.float()


@torch.no_grad()
def _md_dssp(N, CA, C, O):
    # DSSP 8-state assignment from backbone N, CA, C, O of ONE chain (L residues, all valid),
    # following mkdssp 2.x (structure.cpp CalculateHBondEnergies / CalculateBetaSheets /
    # CalculateAlphaHelices). Returns (L,) int index into _MD_SS ('ELITHBGS').
    L = N.shape[0]
    dev = N.device
    LOOP, E_, I_, T_, H_, B_, G_, S_ = 1, 0, 2, 3, 4, 5, 6, 7
    ss = torch.full((L,), LOOP, dtype=torch.long, device=dev)
    if L < 3:
        return ss
    # chain breaks: C(i-1)-N(i) > 2.5 A (mkdssp kMaxPeptideBondLength)
    brk = torch.zeros(L, dtype=torch.bool, device=dev)
    brk[1:] = (C[:-1] - N[1:]).norm(dim=-1) > 2.5
    cbrk = torch.cumsum(brk.long(), 0)                       # segment id

    def nobreak(a, b):  # no chain break between residues a..b (a <= b), tensors
        return cbrk[a] == cbrk[b]
    # amide H from the previous residue's C=O (no H across a break / for the first residue)
    H = N.clone()
    dco = C[:-1] - O[:-1]
    Hn = N[1:] + dco / dco.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    H[1:] = torch.where(brk[1:, None], N[1:], Hn)
    # electrostatic energy E[donor d, acceptor a]
    dHO = torch.cdist(H, O); dHC = torch.cdist(H, C); dNC = torch.cdist(N, C); dNO = torch.cdist(N, O)
    k = -27.888
    En = k / dHO.clamp(min=1e-6) - k / dHC.clamp(min=1e-6) + k / dNC.clamp(min=1e-6) - k / dNO.clamp(min=1e-6)
    tooclose = (dHO < 0.5) | (dHC < 0.5) | (dNC < 0.5) | (dNO < 0.5)
    En = torch.where(tooclose, torch.full_like(En, -9.9), torch.round(En * 1000) / 1000)
    En = En.clamp(min=-9.9)
    idx = torch.arange(L, device=dev)
    dca = torch.cdist(CA, CA)
    ok = (dca < 9.0) & (idx[:, None] != idx[None, :]) & (idx[:, None] != idx[None, :] + 1)
    ok[0, :] = False                                          # first residue has no H
    En = torch.where(ok, En, torch.zeros_like(En))
    # each donor keeps its two lowest-energy acceptors; bond if < -0.5 kcal/mol
    kk = min(2, L)
    best = torch.topk(En, kk, dim=1, largest=False).indices
    keep2 = torch.zeros_like(ok)
    keep2.scatter_(1, best, True)
    HB = keep2 & (En < -0.5)                                  # HB[d, a]: O(a) -> N-H(d)
    HBp = F.pad(HB, (1, 1, 1, 1), value=False)

    def g(x, y):  # HB[x, y] with out-of-range -> False
        return HBp[(x + 1).clamp(0, L + 1), (y + 1).clamp(0, L + 1)]
    # ---- n-turns: O(i) -> NH(i+n), no break i..i+n ----
    turn = {}
    for n in (3, 4, 5):
        t = torch.zeros(L, dtype=torch.bool, device=dev)
        if L > n:
            i = idx[:L - n]
            t[:L - n] = g(i + n, i) & nobreak(i, i + n)
        turn[n] = t
    # ---- bridges ----
    I, J = torch.meshgrid(idx, idx, indexing='ij')
    vb = (I >= 1) & (I + 4 < L) & (J >= I + 3) & (J + 1 < L)
    vb = vb & nobreak((I - 1).clamp(min=0), (I + 1).clamp(max=L - 1)) \
        & nobreak((J - 1).clamp(min=0), (J + 1).clamp(max=L - 1))
    par = ((g(I + 1, J) & g(J, I - 1)) | (g(J + 1, I) & g(I, J - 1))) & vb
    anti = ((g(I + 1, J - 1) & g(J + 1, I - 1)) | (g(J, I) & g(I, J))) & vb & ~par
    pairs = []
    if bool(par.any()) or bool(anti.any()):
        pi = par.nonzero().tolist()
        ai = anti.nonzero().tolist()
        pairs = sorted([(a, b, 0) for a, b in pi] + [(a, b, 1) for a, b in ai])
    seg = cbrk.tolist()
    bridges = []   # [type, i_list, j_list]
    for (i, j, ty) in pairs:
        found = False
        for br in bridges:
            if ty != br[0] or i != br[1][-1] + 1:
                continue
            if ty == 0 and br[2][-1] + 1 == j:
                br[1].append(i); br[2].append(j); found = True; break
            if ty == 1 and br[2][0] - 1 == j:
                br[1].append(i); br[2].insert(0, j); found = True; break
        if not found:
            bridges.append([ty, [i], [j]])
    bridges.sort(key=lambda b: b[1][0])

    def ud(x, y):  # uint32 x - y as in mkdssp
        return x - y if x >= y else (1 << 32)
    a = 0
    while a < len(bridges):
        b = a + 1
        while b < len(bridges):
            ibi, iei, jbi, jei = bridges[a][1][0], bridges[a][1][-1], bridges[a][2][0], bridges[a][2][-1]
            ibj, iej, jbj, jej = bridges[b][1][0], bridges[b][1][-1], bridges[b][2][0], bridges[b][2][-1]
            if (bridges[a][0] != bridges[b][0]
                    or seg[min(ibi, ibj)] != seg[max(iei, iej)]
                    or seg[min(jbi, jbj)] != seg[max(jei, jej)]
                    or ud(ibj, iei) >= 6 or (iei >= ibj and ibi <= iej)):
                b += 1
                continue
            if bridges[a][0] == 0:
                bulge = (ud(jbj, jei) < 6 and ud(ibj, iei) < 3) or ud(jbj, jei) < 3
            else:
                bulge = (ud(jbi, jej) < 6 and ud(ibj, iei) < 3) or ud(jbi, jej) < 3
            if bulge:
                bridges[a][1] = bridges[a][1] + bridges[b][1]
                if bridges[a][0] == 0:
                    bridges[a][2] = bridges[a][2] + bridges[b][2]
                else:
                    bridges[a][2] = bridges[b][2] + bridges[a][2]
                del bridges[b]
            else:
                b += 1
        a += 1
    ss_l = [LOOP] * L
    for ty, il, jl in bridges:
        lab = E_ if len(il) > 1 else B_
        for lo, hi in ((il[0], il[-1]), (jl[0], jl[-1])):
            for r in range(lo, hi + 1):
                if ss_l[r] != E_:
                    ss_l[r] = lab
    ss = torch.tensor(ss_l, dtype=torch.long, device=dev)
    # ---- helices (mkdssp order: H overwrites; G only on loop/G; I on loop/I/H, i.e. mkdssp's
    #      preferPiHelices, which the 2.2.1 binary the reference pipeline ran with applies) ----
    t4 = turn[4]
    hst = torch.zeros(L, dtype=torch.bool, device=dev)
    if L > 5:
        hst[1:L - 4] = t4[1:L - 4] & t4[0:L - 5]
    hmask = torch.zeros(L, dtype=torch.bool, device=dev)
    for o in range(4):
        hmask[o:] |= hst[:L - o] if o > 0 else hst
    ss = torch.where(hmask, torch.full_like(ss, H_), ss)
    for n, lab in ((3, G_), (5, I_)):
        tn = turn[n]
        st = torch.zeros(L, dtype=torch.bool, device=dev)
        if L > n + 1:
            st[1:L - n] = tn[1:L - n] & tn[0:L - n - 1]
        blocked = (ss != LOOP) & (ss != lab)
        if lab == I_:
            blocked = blocked & (ss != H_)
        bl_any = torch.zeros(L, dtype=torch.bool, device=dev)
        for o in range(n):
            bl_any[:L - o] |= blocked[o:] if o > 0 else blocked
        st = st & ~bl_any
        m = torch.zeros(L, dtype=torch.bool, device=dev)
        for o in range(n):
            m[o:] |= st[:L - o] if o > 0 else st
        ss = torch.where(m, torch.full_like(ss, lab), ss)
    # ---- turns T and bends S on remaining loop residues (1 <= i <= L-2) ----
    inturn = torch.zeros(L, dtype=torch.bool, device=dev)
    for n in (3, 4, 5):
        for kk_ in range(1, n):
            inturn[kk_:] |= turn[n][:L - kk_]
    bend = torch.zeros(L, dtype=torch.bool, device=dev)
    if L > 4:
        i = idx[2:L - 2]
        v1 = CA[i] - CA[i - 2]
        v2 = CA[i + 2] - CA[i]
        ck = (v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp(min=1e-12)
        kap = torch.rad2deg(torch.acos(ck.clamp(-1, 1)))
        bend[2:L - 2] = (kap > 70.0) & nobreak(i - 2, i + 2)
    inner = (idx >= 1) & (idx <= L - 2) & (ss == LOOP)
    ss = torch.where(inner & inturn, torch.full_like(ss, T_), ss)
    ss = torch.where(inner & ~inturn & bend, torch.full_like(ss, S_), ss)
    return ss


def _md_pack(X, mask):
    # drop residues without coordinates, keep chain order, valid residues first
    order = torch.sort((1 - mask), dim=1, stable=True).indices
    Xc = torch.gather(X, 1, order[..., None, None].expand(-1, -1, X.shape[2], X.shape[3]))
    mc = torch.gather(mask, 1, order)
    return Xc, mc, order


@torch.no_grad()
def _md_featurize(X, mask, cache=None):
    # X (B,L,4,3) N,CA,C,O; mask (B,L). Returns a dict describing the packed batch graph.
    # `cache` (optional dict) memoises the per-protein SASA / DSSP features, a pure function of
    # the protein's coordinates (keyed by a digest of them): identical results, computed once
    # per protein instead of once per epoch.
    Xc, mc, order = _md_pack(X, mask)
    B, L = mc.shape
    dev = X.device
    valid = mc > 0.5
    nres = valid.sum(1)
    Nn, CA, Cc, Oo = Xc[:, :, 0], Xc[:, :, 1], Xc[:, :, 2], Xc[:, :, 3]
    CB = _md_place_cb(Nn, CA, Cc)
    fn, fu, fv = _md_frames(Nn, CA, Cc)
    ar = torch.arange(L, device=dev)
    # ---- dihedrals (cath_dataset.py:412-428), degrees read as radians ----
    Nnext = torch.cat([Nn[:, 1:], Nn[:, -1:]], 1)
    phi_q = _md_dihedral_deg(Cc, Nn, CA, Nnext)
    psi = _md_dihedral_deg(Nn, CA, Cc, Nnext)
    has_next = ar[None, :] < (nres[:, None] - 1)
    phi_q = torch.where(has_next, phi_q, torch.zeros_like(phi_q))
    psi = torch.where(has_next, psi, torch.zeros_like(psi))
    dih = torch.stack([torch.sin(phi_q), torch.cos(phi_q), torch.sin(psi), torch.cos(psi)], -1)
    # ---- k-NN graph (cath_dataset.py:481-516): src i -> dst j, j in kNN(i) ----
    D = torch.cdist(CA, CA)
    v2 = valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(L, dtype=torch.bool, device=dev)[None]
    Dm = D.masked_fill(~v2 | eye, float('inf'))
    kk = max(1, min(_MD_KNN, L - 1)) if L > 1 else 0
    gid = torch.cumsum(valid.reshape(-1).long(), 0).reshape(B, L) - 1
    batch_id = valid.nonzero()[:, 0]
    n_nodes = int(valid.sum())
    if kk > 0:
        dk, jk = torch.topk(Dm, kk, dim=-1, largest=False)
        rank = torch.arange(kk, device=dev)[None, None, :]
        keep = torch.isfinite(dk) & ((dk < _MD_CUTOFF) | (rank == 0)) & valid[:, :, None]
        # mu_r_norm over each centre's neighbours (sigma = 1, 2, 5, 10, 30)
        sig = torch.tensor([1., 2., 5., 10., 30.], device=dev)
        diff = CA[:, :, None, :] - torch.gather(
            CA[:, None].expand(-1, L, -1, -1), 2, jk[..., None].expand(-1, -1, -1, 3))    # (B,L,k,3)
        dd = diff.norm(dim=-1)
        logit = -(dd ** 2)[..., None] / sig                                                # (B,L,k,5)
        logit = logit.masked_fill(~keep[..., None], float('-inf'))
        w = torch.softmax(logit, dim=2)
        w = torch.nan_to_num(w, nan=0.0)
        mean_vec = (w[..., None] * diff[..., None, :]).sum(2)                              # (B,L,5,3)
        denom = (w * dd[..., None]).sum(2)
        mu = mean_vec.norm(dim=-1) / denom.clamp(min=1e-12)
        bb, ii, kq = keep.nonzero(as_tuple=True)
        jj = jk[bb, ii, kq]
        src = gid[bb, ii]
        dst = gid[bb, jj]
        dist = dk[bb, ii, kq]
        seq = (ii - jj).abs().clamp(max=_MD_SEQ_CUT)
        e_seq = F.one_hot(seq, _MD_SEQ_CUT + 1).float()
        ls = torch.tensor([1.5 ** x for x in range(15)], device=dev)
        e_dist = torch.exp(-((dist / 4.0) ** 2)[:, None] / ls[None, :])
        e_con = (dist <= 8).float()[:, None]
        Bm = torch.stack([fn[bb, jj], fu[bb, jj], fv[bb, jj]], 1)                          # (E,3,3) rows
        p = torch.einsum('eij,ej->ei', Bm, CA[bb, ii] - CA[bb, jj])
        q = torch.einsum('eij,ej->ei', Bm, fn[bb, ii])
        kv = torch.einsum('eij,ej->ei', Bm, fu[bb, ii])
        tv = torch.einsum('eij,ej->ei', Bm, fv[bb, ii])
        edge_attr = torch.cat([e_seq, e_dist, e_con, p, q, kv, tv], -1)                   # (E,93)
        edge_index = torch.stack([src, dst], 0)
    else:
        mu = torch.zeros(B, L, 5, device=dev)
        edge_attr = torch.zeros(0, 93, device=dev)
        edge_index = torch.zeros(2, 0, dtype=torch.long, device=dev)
    # ---- SASA over backbone + virtual CB, DSSP: per protein ----
    atoms5 = torch.stack([Nn, CA, Cc, Oo, CB], 2)                                          # (B,L,5,3)
    frames = torch.stack([fn, fu, fv], -2)                                                 # (B,L,3,3)
    sphere = _md_golden_sphere().to(dev)
    sasa = torch.zeros(B, L, device=dev)
    ss = torch.zeros(B, L, 8, device=dev)
    Xcpu = Xc.detach().float().cpu() if cache is not None else None
    for b in range(B):
        n = int(nres[b])
        if n == 0:
            continue
        key = None
        if cache is not None:
            import hashlib
            key = hashlib.blake2b(Xcpu[b, :n].contiguous().numpy().tobytes(), digest_size=16).digest()
            hit = cache.get(key)
            if hit is not None:
                sasa[b, :n] = hit[0].to(dev)
                ss[b, :n] = F.one_hot(hit[1].to(dev).long(), 8).float()
                continue
        vb_ = valid[b, :n]
        s = _md_sasa(atoms5[b, :n], vb_, frames[b, :n], sphere)
        sasa[b, :n] = _md_zscore(s, vb_)
        lab = _md_dssp(Nn[b, :n], CA[b, :n], Cc[b, :n], Oo[b, :n])
        ss[b, :n] = F.one_hot(lab, 8).float()
        if key is not None:
            cache[key] = (sasa[b, :n].cpu(), lab.to(torch.int8).cpu())
    bfac = torch.zeros(B, L, 1, device=dev)          # B-factor: dropped (constant -> z-score 0)
    extra = torch.cat([sasa[..., None], bfac, dih, mu], -1)                                # (B,L,11)
    atom_pos = torch.stack([Nn, CA, Cc, CB, Oo], 2) * mc[..., None, None]                  # IPA input
    return {
        'order': order, 'mc': mc, 'valid': valid, 'nres': nres, 'n_graphs': B,
        'batch': batch_id, 'n_nodes': n_nodes, 'extra': extra[valid], 'ss': ss[valid],
        'pos': CA[valid], 'edge_index': edge_index, 'edge_attr': edge_attr,
        'atom_pos': atom_pos,
    }


def _md_repeat(g, c):
    # c independent copies of a packed batch graph (MC-ensemble members in one batch)
    if c == 1:
        return g
    n, B = g['n_nodes'], g['n_graphs']
    off_n = (torch.arange(c, device=g['pos'].device) * n)
    out = dict(g)
    out['batch'] = torch.cat([g['batch'] + i * B for i in range(c)])
    out['edge_index'] = torch.cat([g['edge_index'] + off_n[i] for i in range(c)], 1)
    for k_ in ('extra', 'ss', 'pos', 'edge_attr'):
        out[k_] = g[k_].repeat(c, *([1] * (g[k_].dim() - 1)))
    for k_ in ('atom_pos', 'valid', 'mc', 'nres'):
        out[k_] = g[k_].repeat(c, *([1] * (g[k_].dim() - 1)))
    out['n_nodes'], out['n_graphs'] = n * c, B * c
    return out


# ----------------------------------------------------------------------------------------
# EGNN denoiser (model/egnn_pytorch/egnn_net.py EGNN_NET + egnn_pyg.py EGNN_Sparse)
# ----------------------------------------------------------------------------------------
class _MdCoorsNorm(nn.Module):
    # egnn_pytorch.py:67-77 CoorsNorm(scale_init=1e-2)
    def __init__(self, eps=1e-8, scale_init=1e-2):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(1).fill_(scale_init))

    def forward(self, coors):
        norm = coors.norm(dim=-1, keepdim=True)
        return coors / norm.clamp(min=self.eps) * self.scale


class _MdEGNNLayer(nn.Module):
    # EGNN_Sparse(feats_dim=128, m_dim=128, edge_attr_dim=128, dropout, mlp_num=2,
    # update_edge=True, norm_coors=True, update_coors=True, update_global=True,
    # norm_feats=True, aggr='add'), egnn_pyg.py:99-346
    def __init__(self, feats_dim=128, m_dim=128, edge_attr_dim=128, dropout=0.1):
        super().__init__()
        self.feats_dim, self.m_dim, self.edge_input_dim = feats_dim, m_dim, edge_attr_dim
        self.message_input_dim = edge_attr_dim + 1 + feats_dim * 2
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_attr_dim + feats_dim * 2, edge_attr_dim * 2 + feats_dim * 4), self.dropout, nn.SiLU(),
            nn.Linear(edge_attr_dim * 2 + feats_dim * 4, edge_attr_dim), nn.SiLU())
        self.message_mlp = nn.Sequential(
            nn.Linear(self.message_input_dim, self.message_input_dim * 2), self.dropout, nn.SiLU(),
            nn.Linear(self.message_input_dim * 2, m_dim), nn.SiLU())
        self.global_mlp = nn.Sequential(
            nn.Linear(2 * feats_dim, 2 * feats_dim), nn.ReLU(), nn.Linear(2 * feats_dim, 2 * feats_dim), nn.ReLU(),
            nn.Linear(2 * feats_dim, feats_dim), nn.Sigmoid())
        self.node_norm = _MdGraphLayerNorm(feats_dim)
        self.edge_norm = _MdGraphLayerNorm(edge_attr_dim)
        self.coors_norm = _MdCoorsNorm(scale_init=1e-2)
        self.node_mlp = nn.Sequential(
            nn.Linear(feats_dim + m_dim, feats_dim * 2), self.dropout, nn.SiLU(),
            nn.Linear(feats_dim * 2, feats_dim))
        self.coors_mlp = nn.Sequential(
            nn.Linear(m_dim, m_dim * 4), self.dropout, nn.SiLU(), nn.Linear(m_dim * 4, 1))
        for mod in self.modules():
            if type(mod) is nn.Linear:
                nn.init.xavier_normal_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward(self, x, edge_index, edge_attr, batch, n_graphs):
        coors, feats = x[:, :3], x[:, 3:]
        n = x.shape[0]
        src, dst = edge_index[0], edge_index[1]          # PyG source_to_target: j = src, i = dst
        rel_coors = coors[src] - coors[dst]
        rel_dist = (rel_coors ** 2).sum(dim=-1, keepdim=True)
        edge_attr_feats = torch.cat([edge_attr, rel_dist], dim=-1)
        m_ij = self.message_mlp(torch.cat([feats[dst], feats[src], edge_attr_feats], dim=-1))
        coor_wij = self.coors_mlp(m_ij)
        mhat_i = _md_scatter_sum(coor_wij * self.coors_norm(rel_coors), dst, n)
        coors_out = coors + mhat_i
        m_i = _md_scatter_sum(m_ij, dst, n)
        hidden_feats = self.node_norm(feats, batch, n_graphs)
        hidden_out = feats + self.node_mlp(torch.cat([hidden_feats, m_i], dim=-1))
        hidden_edge = torch.cat([hidden_out[src], edge_attr, hidden_out[dst]], dim=-1)
        hidden_edge = self.edge_mlp(hidden_edge)
        edge_attr = self.edge_norm(self.dropout(hidden_edge) + edge_attr, batch[src], n_graphs)
        hidden_global = _md_scatter_mean(hidden_out, batch, n_graphs)[batch]
        hidden_out = hidden_out * self.global_mlp(torch.cat([hidden_out, hidden_global], dim=-1))
        return torch.cat([coors_out, hidden_out], dim=-1), edge_attr


class _MdBlockEncoder(nn.Module):
    # egnn_pytorch/utils.py nodeEncoder ([20,1,1,4,5]) / edgeEncoder ([65,1,15,12]): one Linear
    # per feature block, summed (xavier_uniform weights)
    def __init__(self, dims, emb_dim):
        super().__init__()
        self.dims = list(dims)
        self.atom_embedding_list = nn.ModuleList()
        for d in self.dims:
            emb = nn.Linear(d, emb_dim)
            nn.init.xavier_uniform_(emb.weight.data)
            self.atom_embedding_list.append(emb)

    def forward(self, x):
        out, c = 0, 0
        for d, emb in zip(self.dims, self.atom_embedding_list):
            out = out + emb(x[:, c:c + d])
            c += d
        return out


class _MdFF(nn.Sequential):
    # ff_list[i] = Sequential(Linear, Dropout, SiLU, torch_geometric LayerNorm, Linear)
    def forward(self, x, batch, n_graphs):
        x = self[2](self[1](self[0](x)))
        x = self[3](x, batch, n_graphs, std_form=True)
        return self[4](x)


class _MdEGNNNet(nn.Module):
    # EGNN_NET(input_feat_dim=31, hidden_channels=128, edge_attr_dim=93, dropout=0.1,
    # n_layers=6, embedding=True, embedding_dim=128, update_edge/coors/global=True,
    # norm_feat=True, embed_ss=-3), conf/model/egnn.yaml, egnn_net.py:10-119
    def __init__(self, hidden=128, n_layers=6, dropout=0.1, output_dim=NUM_AA):
        super().__init__()
        self.dropout = dropout
        self.time_mlp = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.ss_mlp = nn.Sequential(nn.Linear(8, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.mpnn_layes = nn.ModuleList()
        self.time_mlp_list = nn.ModuleList()
        self.ff_list = nn.ModuleList()
        for _ in range(n_layers):
            self.mpnn_layes.append(_MdEGNNLayer(hidden, m_dim=hidden, edge_attr_dim=hidden, dropout=dropout))
            self.time_mlp_list.append(nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden * 2)))
            self.ff_list.append(_MdFF(nn.Linear(hidden, hidden), nn.Dropout(p=dropout), nn.SiLU(),
                                      _MdGraphLayerNorm(hidden), nn.Linear(hidden, hidden)))
        self.node_embedding = _MdBlockEncoder([20, 1, 1, 4, 5], hidden)
        self.edge_embedding = _MdBlockEncoder([65, 1, 15, 12], hidden)
        self.lin = nn.Linear(hidden, output_dim)

    def forward(self, x_t, g, time):
        # x_t (N,20) noisy one-hot; g = packed graph; time (G,1) raw timestep (0..500)
        batch, G = g['batch'], g['n_graphs']
        t = self.time_mlp(time)
        ss_embed = self.ss_mlp(g['ss'])
        x = self.node_embedding(torch.cat([x_t, g['extra']], dim=1))
        edge_attr = self.edge_embedding(g['edge_attr'])
        x = x + ss_embed                                   # embed_ss == -3
        x = torch.cat([g['pos'], x], dim=1)
        for i, layer in enumerate(self.mpnn_layes):
            h, edge_attr = layer(x, g['edge_index'], edge_attr, batch, G)
            corr, feats = h[:, 0:3], h[:, 3:]
            scale_, shift_ = self.time_mlp_list[i](t).chunk(2, dim=1)
            feats = feats * (scale_[batch] + 1) + shift_[batch]
            feats = self.ff_list[i](feats, batch, G)
            x = torch.cat([corr, feats], dim=-1)
        x = x[:, 3:]
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x)


# ----------------------------------------------------------------------------------------
# IPA mask prior (model/ipa/ipa_net.py IPANetPredictor, ipa_attn.py, ipa_utils.py)
# ----------------------------------------------------------------------------------------
_MD_TRUNC_STD = 0.87962566103423978   # scipy truncnorm.std(a=-2, b=2)


class _MdLinear(nn.Linear):
    # ipa_utils.Linear: bias 0; 'default' LeCun / 'relu' He truncated-normal (+-2 sd), 'final' 0
    def __init__(self, in_dim, out_dim, bias=True, init='default'):
        super().__init__(in_dim, out_dim, bias=bias)
        with torch.no_grad():
            if bias:
                self.bias.fill_(0)
            if init == 'final':
                self.weight.fill_(0.0)
            else:
                scale = 1.0 if init == 'default' else 2.0
                std = math.sqrt(scale / max(1, in_dim)) / _MD_TRUNC_STD
                nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)


class _MdLayerNorm(nn.Module):
    # ipa_utils.LayerNorm
    def __init__(self, c_in, eps=1e-5):
        super().__init__()
        self.c_in, self.eps = (c_in,), eps
        self.weight = nn.Parameter(torch.ones(c_in))
        self.bias = nn.Parameter(torch.zeros(c_in))

    def forward(self, x):
        return F.layer_norm(x, self.c_in, self.weight, self.bias, self.eps)


def _md_rigid_from_3_points(p_neg_x, origin, p_xy, eps=1e-8):
    # rigid_utils.Rigid.from_3_points (AF2 Alg. 21): returns R (...,3,3) with columns e0,e1,e2
    e0 = origin - p_neg_x
    e1 = p_xy - origin
    e0 = e0 / torch.sqrt((e0 * e0).sum(-1, keepdim=True) + eps)
    e1 = e1 - e0 * (e0 * e1).sum(-1, keepdim=True)
    e1 = e1 / torch.sqrt((e1 * e1).sum(-1, keepdim=True) + eps)
    e2 = torch.cross(e0, e1, dim=-1)
    R = torch.stack([e0, e1, e2], dim=-1)
    return R, origin


class _MdIPA(nn.Module):
    # ipa_attn.InvariantPointAttention (AF2 Alg. 22), c_s=c_z=128, c_hidden=32, 4 heads,
    # 4 query/key points, 8 value points
    def __init__(self, c_s=128, c_z=128, c_hidden=32, no_heads=4, no_qk_points=4, no_v_points=8,
                 inf=1e5, eps=1e-8):
        super().__init__()
        self.c_s, self.c_z, self.c_hidden = c_s, c_z, c_hidden
        self.no_heads, self.no_qk_points, self.no_v_points = no_heads, no_qk_points, no_v_points
        self.inf, self.eps = inf, eps
        hc = c_hidden * no_heads
        self.linear_q = _MdLinear(c_s, hc)
        self.linear_kv = _MdLinear(c_s, 2 * hc)
        self.linear_q_points = _MdLinear(c_s, no_heads * no_qk_points * 3)
        self.linear_kv_points = _MdLinear(c_s, no_heads * (no_qk_points + no_v_points) * 3)
        self.linear_b = _MdLinear(c_z, no_heads)
        self.head_weights = nn.Parameter(torch.full((no_heads,), 0.541324854612918))
        self.linear_out = _MdLinear(no_heads * (c_z + c_hidden + no_v_points * 4), c_s, init='final')

    @staticmethod
    def _rt_apply(R, t, pts):      # R (B,L,3,3), t (B,L,3), pts (B,L,M,3) -> R pts + t
        return torch.einsum('blij,blmj->blmi', R, pts) + t[:, :, None, :]

    def forward(self, s, z, R, tr, mask):
        B, L = s.shape[:2]
        H = self.no_heads
        q = self.linear_q(s).view(B, L, H, -1)
        kv = self.linear_kv(s).view(B, L, H, -1)
        k, v = torch.split(kv, self.c_hidden, dim=-1)
        q_pts = self.linear_q_points(s)
        q_pts = torch.stack(torch.split(q_pts, q_pts.shape[-1] // 3, dim=-1), dim=-1)     # (B,L,H*Pq,3)
        q_pts = self._rt_apply(R, tr, q_pts).view(B, L, H, self.no_qk_points, 3)
        kv_pts = self.linear_kv_points(s)
        kv_pts = torch.stack(torch.split(kv_pts, kv_pts.shape[-1] // 3, dim=-1), dim=-1)
        kv_pts = self._rt_apply(R, tr, kv_pts).view(B, L, H, -1, 3)
        k_pts, v_pts = torch.split(kv_pts, [self.no_qk_points, self.no_v_points], dim=-2)
        b = self.linear_b(z)                                                            # (B,L,L,H)
        a = torch.matmul(q.permute(0, 2, 1, 3), k.permute(0, 2, 3, 1))                  # (B,H,L,L)
        a = a * math.sqrt(1.0 / (3 * self.c_hidden))
        a = a + math.sqrt(1.0 / 3) * b.permute(0, 3, 1, 2)
        pt_att = q_pts.unsqueeze(-4) - k_pts.unsqueeze(-5)                              # (B,L,L,H,P,3)
        pt_att = (pt_att ** 2).sum(-1)
        hw = F.softplus(self.head_weights).view(1, 1, 1, -1, 1) * math.sqrt(
            1.0 / (3 * (self.no_qk_points * 9.0 / 2)))
        pt_att = (pt_att * hw).sum(-1) * (-0.5)                                         # (B,L,L,H)
        sq = mask.unsqueeze(-1) * mask.unsqueeze(-2)
        sq = self.inf * (sq - 1)
        a = a + pt_att.permute(0, 3, 1, 2) + sq.unsqueeze(-3)
        a = torch.softmax(a, dim=-1)
        o = torch.matmul(a, v.transpose(-2, -3)).transpose(-2, -3).reshape(B, L, -1)    # (B,L,H*C)
        o_pt = torch.sum(a[..., None, :, :, None] * v_pts.permute(0, 2, 4, 1, 3)[..., None, :, :], dim=-2)
        o_pt = o_pt.permute(0, 3, 1, 4, 2)                                              # (B,L,H,Pv,3)
        o_pt = torch.einsum('blji,blhpj->blhpi', R, o_pt - tr[:, :, None, None, :])     # invert_apply
        o_pt_norm = torch.sqrt((o_pt ** 2).sum(-1) + self.eps).reshape(B, L, -1)
        o_pt = o_pt.reshape(B, L, -1, 3)
        o_pair = torch.matmul(a.transpose(-2, -3), z).reshape(B, L, -1)                # (B,L,H*Cz)
        return self.linear_out(torch.cat((o, *torch.unbind(o_pt, dim=-1), o_pt_norm, o_pair), dim=-1))


class _MdTransitionLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.linear_1 = _MdLinear(c, c, init='relu')
        self.linear_2 = _MdLinear(c, c, init='relu')
        self.linear_3 = _MdLinear(c, c, init='final')
        self.relu = nn.ReLU()

    def forward(self, s):
        return self.linear_3(self.relu(self.linear_2(self.relu(self.linear_1(s))))) + s


class _MdTransition(nn.Module):
    # ipa_attn.StructureModuleTransition(c, num_layers=1, dropout_rate=0.1)
    def __init__(self, c, num_layers=1, dropout_rate=0.1):
        super().__init__()
        self.layers = nn.ModuleList([_MdTransitionLayer(c) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = _MdLayerNorm(c)

    def forward(self, s):
        for l in self.layers:
            s = l(s)
        return self.layer_norm(self.dropout(s))


class _MdEdgeTransition(nn.Module):
    # ipa_attn.EdgeTransition(node 128, edge 128 -> 128, num_layers=2, node_dilation=2)
    def __init__(self, node_embed_size, edge_embed_in, edge_embed_out, num_layers=2, node_dilation=2):
        super().__init__()
        bias_embed_size = node_embed_size // node_dilation
        self.initial_embed = _MdLinear(node_embed_size, bias_embed_size, init='relu')
        hidden = bias_embed_size * 2 + edge_embed_in
        trunk = []
        for _ in range(num_layers):
            trunk.append(_MdLinear(hidden, hidden, init='relu'))
            trunk.append(nn.ReLU())
        self.trunk = nn.Sequential(*trunk)
        self.final_layer = _MdLinear(hidden, edge_embed_out, init='final')
        self.layer_norm = nn.LayerNorm(edge_embed_out)

    def forward(self, node_embed, edge_embed):
        node_embed = self.initial_embed(node_embed)
        B, L, _ = node_embed.shape
        edge_bias = torch.cat([node_embed[:, :, None, :].expand(-1, -1, L, -1),
                               node_embed[:, None, :, :].expand(-1, L, -1, -1)], dim=-1)
        e = torch.cat([edge_embed, edge_bias], dim=-1).reshape(B * L * L, -1)
        e = self.final_layer(self.trunk(e) + e)
        return self.layer_norm(e).reshape(B, L, L, -1)


def _md_ipa_dihedrals(x_pos, nres, eps=1e-7):
    # ipa_utils.cal_dihedrals over (N, CA, C); entries that would read past the chain end are
    # the reference's zero pad (it runs at batch 1 on an unpadded chain)
    B, L = x_pos.shape[:2]
    X = x_pos[:, :, :3, :].reshape(B, 3 * L, 3)
    dX = X[:, 1:, :] - X[:, :-1, :]
    U = F.normalize(dX, dim=-1)
    u_2, u_1, u_0 = U[:, :-2, :], U[:, 1:-1, :], U[:, 2:, :]
    n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
    n_1 = F.normalize(torch.cross(u_1, u_0, dim=-1), dim=-1)
    cosD = torch.clamp((n_2 * n_1).sum(-1), -1 + eps, 1 - eps)
    D = torch.sign((u_2 * n_1).sum(-1)) * torch.acos(cosD)
    D = F.pad(D, (1, 2), 'constant', 0)                                     # (B,3L)
    flat = torch.arange(3 * L, device=x_pos.device)[None, :]
    D = torch.where(flat + 2 <= 3 * nres[:, None] - 1, D, torch.zeros_like(D))  # atoms k-1..k+2 in chain
    D = D.view(B, L, 3)
    return torch.cat((torch.cos(D), torch.sin(D)), 2)


class _MdNodeMaskEncoder(nn.Module):
    def __init__(self, emb_dim, num_d_feat=6, num_aa_types=20):
        super().__init__()
        self.emb_dim = emb_dim
        self.aa_in_proj = nn.Linear(num_aa_types, emb_dim)
        self.d_in_proj = nn.Linear(num_d_feat, emb_dim)
        self.mask_emb = nn.Embedding(1, emb_dim)
        self.pad_emb = nn.Embedding(1, emb_dim, padding_idx=0)
        self.pe_encoding = nn.Parameter(self._pe(1200), requires_grad=False)
        nn.init.xavier_uniform_(self.aa_in_proj.weight.data)
        nn.init.xavier_uniform_(self.d_in_proj.weight.data)

    def _pe(self, max_len):
        pe = torch.zeros(max_len, self.emb_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.emb_dim, 2).float() * (-math.log(10000.0) / self.emb_dim))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        return pe.unsqueeze(0)

    def forward(self, x_aa, x_pos, node_mask, seq_mask, nres):
        x = self.aa_in_proj(x_aa)
        x = torch.where((node_mask == 1)[..., None], self.mask_emb.weight.view(1, 1, -1).expand_as(x), x)
        x = torch.where((seq_mask == 0)[..., None], self.pad_emb.weight.view(1, 1, -1).expand_as(x), x)
        x_d = self.d_in_proj(_md_ipa_dihedrals(x_pos, nres).float())
        return x + x_d + self.pe_encoding[:, :x.size(1), :]


class _MdEdgePairEncoder(nn.Module):
    def __init__(self, emb_dim, dist_bins=24, dist_bin_width=0.5, rel_pos_k=32):
        super().__init__()
        self.dist_bins, self.dist_bin_width, self.rel_pos_k = dist_bins, dist_bin_width, rel_pos_k
        self.rbf_in_proj = nn.Linear(dist_bins * 16, emb_dim)
        self.relpos_in_proj = nn.Linear(2 * rel_pos_k + 1, emb_dim)
        nn.init.xavier_uniform_(self.rbf_in_proj.weight.data)
        nn.init.xavier_uniform_(self.relpos_in_proj.weight.data)

    def forward(self, x_pos):
        B, L = x_pos.shape[:2]
        x_bb = x_pos[:, :, :4].reshape(B, L * 4, 3)                    # N, CA, C, CB
        dist = torch.cdist(x_bb, x_bb)
        mu = torch.linspace(0., self.dist_bins * self.dist_bin_width, self.dist_bins, device=x_pos.device)
        sigma = self.dist_bins * self.dist_bin_width / self.dist_bins
        rbf = torch.exp(-((dist.unsqueeze(-1) - mu) / sigma) ** 2)       # (B,4L,4L,24)
        rbf = rbf.view(B, L, 4, L, 4, self.dist_bins).permute(0, 1, 3, 2, 4, 5).reshape(B, L, L, -1)
        z = self.rbf_in_proj(rbf)
        idx = torch.arange(L, device=x_pos.device)
        rel = (idx[:, None] - idx[None, :]).clamp(-self.rel_pos_k, self.rel_pos_k) + self.rel_pos_k
        rel = F.one_hot(rel, 2 * self.rel_pos_k + 1).float()
        return z + self.relpos_in_proj(rel).unsqueeze(0)


class _MdIPANet(nn.Module):
    # ipa_net.IPANetModel(128, 128, 4 heads, depth 6, 4 qk / 8 v points)
    def __init__(self, ipa_dim=128, ipa_pairwise_dim=128, ipa_heads=4, ipa_depth=6, ipa_qk_points=4,
                 ipa_v_points=8, dropout_rate=0.1):
        super().__init__()
        self.ipa_layers = nn.ModuleList([])
        for i in range(ipa_depth):
            ipa = _MdIPA(ipa_dim, ipa_pairwise_dim, ipa_dim // ipa_heads, ipa_heads, ipa_qk_points, ipa_v_points)
            edge_tr = None if i == ipa_depth - 1 else _MdEdgeTransition(ipa_dim, ipa_pairwise_dim, ipa_pairwise_dim, 2)
            self.ipa_layers.append(nn.ModuleList([
                ipa, nn.Dropout(dropout_rate), _MdLayerNorm(ipa_dim), nn.Linear(ipa_dim, ipa_dim * 4),
                _MdTransition(ipa_dim * 4, 1, 0.1), nn.Linear(ipa_dim * 4, ipa_dim), edge_tr]))

    def forward(self, s, z, R, tr, seq_mask):
        use_ckpt = self.training and torch.is_grad_enabled()
        for ipa, drop, ln, pre, transition, post, edge_tr in self.ipa_layers:
            s = ln(drop(s + ipa(s, z, R, tr, seq_mask)))
            s = post(transition(pre(s)))
            if edge_tr is not None:
                if use_ckpt:   # recompute instead of storing the L x L activations (same math)
                    from torch.utils.checkpoint import checkpoint
                    z = checkpoint(edge_tr, s, z, use_reentrant=False)
                else:
                    z = edge_tr(s, z)
        return s


class _MdIPAPredictor(nn.Module):
    # ipa_net.IPANetPredictor(dropout=0.2) (conf/model/egnn.yaml ipa_drop_out)
    def __init__(self, dropout=0.2, hidden_dim=128):
        super().__init__()
        self.node_encoder = _MdNodeMaskEncoder(hidden_dim)
        self.edge_pair_encoder = _MdEdgePairEncoder(hidden_dim)
        self.s_dropout = nn.Dropout(dropout)
        self.z_dropout = nn.Dropout(dropout)
        self.node_predictor = nn.Linear(hidden_dim, 20)
        self.ipa = _MdIPANet(128, 128, 4, 6, 4, 8, dropout)

    def forward(self, x_aa, x_pos, x_aa_mask, seq_mask, nres):
        R, tr = _md_rigid_from_3_points(x_pos[:, :, 0], x_pos[:, :, 1], x_pos[:, :, 2])
        s = self.node_encoder(x_aa, x_pos, x_aa_mask, seq_mask, nres)
        if self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            z = checkpoint(self.edge_pair_encoder, x_pos, use_reentrant=False)
        else:
            z = self.edge_pair_encoder(x_pos)
        s = self.s_dropout(s)
        z = self.z_dropout(z)
        s = self.ipa(s, z, R, tr, seq_mask.long())
        return self.node_predictor(s)


# ----------------------------------------------------------------------------------------
# task contract classes
# ----------------------------------------------------------------------------------------
class StructureEncoder(nn.Module):
    # The MapDiff denoiser: backbone-only featurizer + EGNN_NET. forward(X, mask) gives the
    # contract's per-residue embedding (the EGNN's last-layer node features for an
    # uninformative sequence state); the diffusion path calls `net` directly.
    def __init__(self, hidden_dim=128, num_layers=6, k_neighbors=30, dropout=0.1, num_rbf=16):
        super().__init__()
        self.net = _MdEGNNNet(hidden=hidden_dim, n_layers=num_layers, dropout=dropout)

    def forward(self, X, mask):
        g = _md_featurize(X, mask)
        net = self.net
        x_t = torch.zeros(g['n_nodes'], NUM_AA, device=X.device)
        batch, G = g['batch'], g['n_graphs']
        t = net.time_mlp(torch.full((G, 1), float(_MD_T), device=X.device))
        x = net.node_embedding(torch.cat([x_t, g['extra']], 1)) + net.ss_mlp(g['ss'])
        x = torch.cat([g['pos'], x], 1)
        ea = net.edge_embedding(g['edge_attr'])
        for i, layer in enumerate(net.mpnn_layes):
            h, ea = layer(x, g['edge_index'], ea, batch, G)
            sc, sh = net.time_mlp_list[i](t).chunk(2, dim=1)
            f = net.ff_list[i](h[:, 3:] * (sc[batch] + 1) + sh[batch], batch, G)
            x = torch.cat([h[:, :3], f], 1)
        out = torch.zeros(X.shape[0], X.shape[1], x.shape[1] - 3, device=X.device)
        hc = torch.zeros_like(out)
        hc[g['valid']] = x[:, 3:]
        out.scatter_(1, g['order'][..., None].expand_as(hc), hc)
        return out


class InverseFoldingModel(nn.Module):
    # MapDiff: Prior_Diff(EGNN_NET, IPANetPredictor, timesteps=500, objective='pred_x0',
    # noise_type='marginal', sample_method='ddim', min_mask_ratio=0.4, dev_mask_ratio=0.2,
    # ensemble_num=50), main.py:340-346.
    T = _MD_T
    DDIM_SKIP = _MD_DDIM_SKIP
    # MC-dropout members averaged by forward(), = the reference's ensemble_num (conf
    # discrete_default.yaml): 50, the paper's own value, used for BOTH validation and the scored
    # test (the method's ensemble is not cut). Recovery = argmax of the member-mean logits.
    ENSEMBLE = 50
    # Reduced training recipe: the faithful 200 + 100 epochs do not fit this task's compute budget.
    # Stage 1 runs 67 epochs and stage 2 50, each as a complete OneCycle schedule of that
    # length. Model size, the 50-member ensemble and DDIM are unchanged. The best checkpoint is
    # selected by validation performance: the full 50-member DDIM validation runs every 10
    # diffusion epochs (5 candidates; the reference samples every 50 of 100) and the scaffold keeps
    # the best by validation recovery.
    validate_every = 10
    PAIR_BUDGET = 4_000_000          # copies x batch x L^2 per replicated ensemble call
    PRETRAIN_EPOCH_FRACTION = 0.67   # stage 1 = 67 epochs at the protocol's 100 (stage 2 = 50, CONFIG_OVERRIDES)

    def __init__(self, hidden_dim=128, num_encoder_layers=6, k_neighbors=30, dropout=0.1, num_rbf=16):
        super().__init__()
        self.encoder = StructureEncoder(hidden_dim=hidden_dim, num_layers=num_encoder_layers,
                                        k_neighbors=k_neighbors, dropout=dropout)
        self.prior = _MdIPAPredictor(dropout=0.2, hidden_dim=128)
        # utils.PredefinedNoiseScheduleDiscrete('cosine', 500): the betas buffer (501 values)
        steps = self.T + 2
        xs = np.linspace(0, steps, steps)
        ac = np.cos(0.5 * np.pi * ((xs / steps) + 0.008) / (1 + 0.008)) ** 2
        ac = ac / ac[0]
        betas = 1 - (ac[1:] / ac[:-1])
        self.register_buffer('betas', torch.from_numpy(betas).float())
        # DiscreteMarginalTransition limit distribution (20)
        self.register_buffer('marginal', torch.tensor(_MD_MARGINAL_CATH42, dtype=torch.float32))
        self._feat_cache = {}            # per-protein SASA / DSSP memo (not model state)

    # ---- schedule / transitions (utils.py:126-164, diffusion.py:44-70) ----
    def _alpha_bar(self, t_int):
        alphas = 1 - torch.clamp(self.betas, min=0, max=0.9999)
        abar = torch.exp(torch.cumsum(torch.log(alphas), dim=0))
        return abar[t_int.long()]

    def _Qt_bar(self, abar):           # abar (G,1) -> (G,20,20)
        m = self.marginal / self.marginal.sum()
        u = m.view(1, 1, -1).expand(1, NUM_AA, -1)
        eye = torch.eye(NUM_AA, device=abar.device).unsqueeze(0)
        a = abar.view(-1, 1, 1)
        return a * eye + (1 - a) * u

    @staticmethod
    def _entropy(log_probs):           # utils.get_entropy
        return -(log_probs * log_probs.exp()).mean(dim=-1)

    def _entropy_mask(self, log_probs, abar, g):
        # prior_diff.py:189-196 / 266-273: mask the top-entropy residues of each graph,
        # entropy > torch.quantile(entropy_graph, 1 - ratio) (linear interpolation), with
        # ratio = sin_mask_ratio_adapter(1 - abar, max_deviation=0.2, center=0.4); vectorised
        # over graphs (nodes are stored graph-major, valid residues first).
        ent = self._entropy(log_probs)
        ratio = 0.4 + torch.sin((1 - abar.view(-1)) * math.pi * 0.5) * 0.2
        valid, nres = g['valid'], g['nres']
        ep = torch.full(valid.shape, float('inf'), dtype=ent.dtype, device=ent.device)
        ep[valid] = ent
        v, _ = torch.sort(ep, dim=1)
        n = nres.clamp(min=1)
        pos = (1 - ratio).to(ent.dtype) * (n - 1).to(ent.dtype)
        lo = pos.floor().long().clamp(min=0)
        hi = torch.minimum(lo + 1, n - 1)
        frac = pos - lo.to(ent.dtype)
        vlo = v.gather(1, lo[:, None]).squeeze(1)
        vhi = v.gather(1, hi[:, None]).squeeze(1)
        q = vlo + frac * (vhi - vlo)
        return ent > q[g['batch']]

    def _prior_padded(self, x, atom_pos, xm, valid, nres):
        # IPA prior on a padded batch, run in length-sorted chunks so each call's L x L pair
        # stack is >= 80% real residues (the reference runs batch size 1, i.e. no padding).
        # Proteins do not interact in IPANetPredictor, so this equals one padded call.
        B, L = valid.shape
        out = torch.zeros(B, L, NUM_AA, dtype=atom_pos.dtype, device=atom_pos.device)
        ns = nres.tolist()
        idx = sorted([i for i in range(B) if ns[i] > 0], key=lambda i: -ns[i])
        chunks, cur, tot = [], [], 0
        for i in idx:
            n = ns[i]
            if cur:
                m = ns[cur[0]]
                if (len(cur) + 1) * m * m * 0.8 > tot + n * n or (len(cur) + 1) * m * m > self.PAIR_BUDGET:
                    chunks.append(cur)
                    cur, tot = [], 0
            cur.append(i)
            tot += n * n
        if cur:
            chunks.append(cur)
        for ch in chunks:
            ii = torch.tensor(ch, device=atom_pos.device)
            Lc = ns[ch[0]]
            lg = self.prior(x[ii, :Lc], atom_pos[ii, :Lc], xm[ii, :Lc], valid[ii, :Lc], nres[ii])
            out[ii, :Lc] = lg.to(out.dtype)
        return out

    def _prior_logits(self, g, pred_onehot, node_mask):
        # CollatorDiff padded IPA batch: x = base prediction, x_mask = entropy mask
        B, L = g['valid'].shape
        x = torch.zeros(B, L, NUM_AA, device=pred_onehot.device)
        x[g['valid']] = pred_onehot
        xm = torch.zeros(B, L, dtype=torch.long, device=pred_onehot.device)
        xm[g['valid']] = node_mask.long()
        logits = self._prior_padded(x, g['atom_pos'], xm, g['valid'], g['nres'])
        return logits[g['valid']]

    # ---- stage 1: mask-prior IPA pre-training (mask_ipa_pretrain.py) ----
    def pretrain(self, train_loader, device):
        import os
        epochs = max(1, int(round(self.PRETRAIN_EPOCH_FRACTION * int(os.environ.get('INVFOLD_EPOCHS', '100') or 100))))
        steps_per_epoch = max(1, len(train_loader))
        opt = torch.optim.Adam(self.prior.parameters(), lr=5e-4, betas=(0.95, 0.999), weight_decay=0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=epochs * steps_per_epoch)
        counts = torch.zeros(NUM_AA, dtype=torch.float64)
        self.prior.train()
        step = 0
        for ep in range(1, epochs + 1):
            tot, nb = 0.0, 0
            for batch in train_loader:
                if batch is None:
                    continue
                if step >= epochs * steps_per_epoch:
                    break
                X, S, mask = batch['X'].to(device), batch['S'].to(device), batch['mask'].to(device)
                Xc, mc, order = _md_pack(X, mask)
                Sc = torch.gather(S, 1, order)
                valid = mc > 0.5
                nres = valid.sum(1)
                if ep == 1:
                    counts += torch.bincount(Sc[valid].cpu(), minlength=NUM_AA).double()
                with torch.no_grad():
                    Nn, CA, Cc, Oo = Xc[:, :, 0], Xc[:, :, 1], Xc[:, :, 2], Xc[:, :, 3]
                    atom_pos = torch.stack([Nn, CA, Cc, _md_place_cb(Nn, CA, Cc), Oo], 2) * mc[..., None, None]
                    x, xm = self._mlm_corrupt(Sc, valid)
                label = torch.where(valid, Sc, torch.full_like(Sc, 20))
                logits = self._prior_padded(x, atom_pos, xm, valid, nres)
                sel = xm >= 1
                if not bool(sel.any()):
                    continue
                loss = F.cross_entropy(logits[sel], label[sel])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.prior.parameters(), 5.0)
                opt.step()
                sched.step()
                step += 1
                tot += float(loss.detach())
                nb += 1
            if ep == 1 and counts.sum() > 0:
                self.marginal.copy_((counts / counts.sum()).float().to(self.marginal.device))
            print(f"PRETRAIN epoch={ep}/{epochs} mask_prior_loss={tot / max(nb, 1):.4f}", flush=True)

    @torch.no_grad()
    def _mlm_corrupt(self, Sc, valid, candi_rate=0.6, mask_rate=0.8, replace_rate=0.1, keep_rate=0.1):
        # dataloader/collator.py CollatorIPAPretrain (conf/train/train_mask_ipa.yaml rates)
        B, L = Sc.shape
        dev = Sc.device
        x = torch.zeros(B, L, NUM_AA, device=dev)
        xm = torch.zeros(B, L, dtype=torch.long, device=dev)
        lab = Sc.clone()
        for b in range(B):
            n = int(valid[b].sum())
            if n == 0:
                continue
            perm = torch.randperm(n, device=dev)
            nc = int(n * candi_rate)
            candi = perm[:nc]
            nm = int(nc * mask_rate)
            mask_ids, rest = candi[:nm], candi[nm:]
            nr = int(len(rest) * (replace_rate / (replace_rate + keep_rate)))
            rest = rest[torch.randperm(len(rest), device=dev)]
            rep_ids, keep_ids = rest[:nr], rest[nr:]
            if nr > 0:
                cur = lab[b, rep_ids]
                new = (cur + torch.randint(1, NUM_AA, (nr,), device=dev)) % NUM_AA   # uniform over the 19 others
                lab_b = lab[b].clone()
                lab_b[rep_ids] = new
            else:
                lab_b = lab[b]
            x[b, :n] = F.one_hot(lab_b[:n], NUM_AA).float()
            xm[b, mask_ids] = 1
            xm[b, rep_ids] = 2
            xm[b, keep_ids] = 3
        return x, xm

    # ---- stage 2: diffusion training (Prior_Diff.forward) ----
    def training_loss(self, X, S, mask):
        g = _md_featurize(X, mask, self._feat_cache)
        Sc = torch.gather(S, 1, g['order'])
        G, batch = g['n_graphs'], g['batch']
        x0 = F.one_hot(Sc[g['valid']], NUM_AA).float()
        t_int = torch.randint(0, self.T + 1, (G, 1), device=X.device).float()
        abar = self._alpha_bar(t_int)                                       # (G,1)
        with torch.no_grad():
            Qtb = self._Qt_bar(abar)
            prob = (x0.unsqueeze(1) @ Qtb[batch]).squeeze(1)
            x_t = F.one_hot(prob.multinomial(1).squeeze(-1), NUM_AA).float()
        base_logits = self.encoder.net(x_t, g, t_int)
        base_loss = F.cross_entropy(base_logits, x0, reduction='mean')
        log_probs = F.log_softmax(base_logits, dim=-1)
        with torch.no_grad():
            pred = F.one_hot(log_probs.argmax(-1), NUM_AA).float()
            node_mask = self._entropy_mask(log_probs.detach(), abar, g)
        prior_logits = self._prior_logits(g, pred, node_mask)
        if bool(node_mask.any()):
            mask_loss = F.cross_entropy(prior_logits[node_mask], Sc[g['valid']][node_mask], reduction='mean')
        else:
            mask_loss = prior_logits.sum() * 0.0
        return base_loss + mask_loss

    # ---- inference: MC-dropout ensemble of mc_ddim_sample (prior_diff.py:159-250) ----
    def _set_mc_dropout(self, on):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train(on)

    @torch.no_grad()
    def _mc_ddim_sample(self, g):
        N, G, batch, dev = g['n_nodes'], g['n_graphs'], g['batch'], g['pos'].device
        m = self.marginal / self.marginal.sum()
        zt = F.one_hot(m.view(1, -1).expand(N, -1).multinomial(1).squeeze(-1), NUM_AA).float()
        logits = None
        for s_int in reversed(range(0, self.T, self.DDIM_SKIP)):
            s_arr = torch.full((G, 1), float(s_int), device=dev)
            t_arr = s_arr + self.DDIM_SKIP
            abar_t, abar_s = self._alpha_bar(t_arr), self._alpha_bar(s_arr)
            Qtb, Qsb = self._Qt_bar(abar_t), self._Qt_bar(abar_s)
            Qt = (Qsb / Qtb) / (Qsb / Qtb).sum(dim=-1).unsqueeze(dim=2)     # 'ddim' approximate
            base_logits = self.encoder.net(zt, g, t_arr)
            log_probs = F.log_softmax(base_logits, dim=-1)
            pred = F.one_hot(log_probs.argmax(-1), NUM_AA).float()
            node_mask = self._entropy_mask(log_probs, abar_t, g)
            prior_logits = self._prior_logits(g, pred, node_mask)
            prior_log_probs = F.log_softmax(prior_logits, dim=-1)
            # utils.fuse_logits_by_log_probs (temp 1)
            ent = torch.stack([self._entropy(log_probs), self._entropy(prior_log_probs)], 0)
            w = torch.softmax(-ent, dim=0)
            logits = w[0].unsqueeze(-1) * base_logits + w[1].unsqueeze(-1) * prior_logits
            if s_int == 0:
                break
            pred_X = F.softmax(logits, dim=-1)
            # compute_batched_over0_posterior_distribution
            left = zt.unsqueeze(-2) @ Qt.transpose(-1, -2)[batch]              # (N,1,20)
            num = left * Qsb[batch]                                            # (N,20,20)
            den = Qtb[batch] @ zt.unsqueeze(-1)                                # (N,20,1)
            den = torch.where(den == 0, torch.full_like(den, 1e-6), den)
            p0 = num / den
            un = (pred_X.unsqueeze(-1) * p0).sum(dim=1)
            un = torch.where((un.sum(-1, keepdim=True) == 0), torch.full_like(un, 1e-5), un)
            prob = un / un.sum(-1, keepdim=True)
            zt = F.one_hot(prob.multinomial(1).squeeze(-1), NUM_AA).float()
        return logits

    def forward(self, X, mask):
        was_training = self.training
        self.eval()
        self._set_mc_dropout(True)                     # utils.enable_dropout
        try:
            g = _md_featurize(X, mask, self._feat_cache)
            B, L = g['valid'].shape
            c = max(1, min(self.ENSEMBLE, self.PAIR_BUDGET // max(1, B * L * L)))
            acc, done = None, 0
            while done < self.ENSEMBLE:
                cc = min(c, self.ENSEMBLE - done)
                gr = _md_repeat(g, cc)
                lg = self._mc_ddim_sample(gr).view(cc, g['n_nodes'], NUM_AA).sum(0)
                acc = lg if acc is None else acc + lg
                done += cc
            mean_logits = acc / self.ENSEMBLE
        finally:
            self.train(was_training)
        lp = F.log_softmax(mean_logits, dim=-1)
        outc = torch.full((B, L, NUM_AA), -float(np.log(NUM_AA)), dtype=lp.dtype, device=lp.device)
        outc[g['valid']] = lp
        out = torch.empty_like(outc)
        out.scatter_(1, g['order'][..., None].expand_as(outc), outc)
        return out
"""

_CONFIG_OVERRIDE_CONTENT = """\
    CONFIG_OVERRIDES = {'num_encoder_layers': 6, 'batch_size': 8, 'learning_rate': 5e-4, 'dropout': 0.1, 'epoch_fraction': 0.5}
"""

# Ops are applied in order. Perform the late-file CONFIG_OVERRIDES replace
# first so the early editable block [86, 238] keeps its original line numbers.
OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 403,
        "end_line": 403,
        "content": _CONFIG_OVERRIDE_CONTENT,
    },
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 86,
        "end_line": 238,
        "content": _CONTENT,
    },
]
