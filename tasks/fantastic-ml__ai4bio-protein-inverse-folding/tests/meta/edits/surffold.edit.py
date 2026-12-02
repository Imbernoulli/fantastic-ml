"""SurfFold baseline for ai4bio-protein-inverse-folding -- BACKBONE-ONLY port.

Reference: github.com/jiudizhengf/SurfFold @ 28f38097ce04193d447ea36932beb568ef08f461
           Inverse_folding.py (entry / training recipe), pronet/pronet.py (ProNet +
           CrossAttentionFusion), pronet/features.py (spherical Bessel / harmonic bases),
           pronet/autogressive_decoder.py (DecLayer), dMasif/dmasif_encoder/*.py (dMaSIF
           surface generation + surface encoder), configs/config.yml (dMaSIF settings),
           dataset/CATHdataset.py (featurisation: atoms, surface, struc2surf, torsions).
Paper: Li et al., "SurfFold: a unified model for protein inverse folding by integrating
       surface and structural information", Bioinformatics 2026,
       doi:10.1093/bioinformatics/btaf666.
Note: the released repository ships NO LICENSE file; it is a public research release and
      is ported here with attribution (as ScFold was).

SurfFold = a ProNet structure encoder (Wang et al., "Learning Protein Representations via
Complete 3D Graph Networks", ICLR 2023) and a dMaSIF molecular-surface encoder (Sverrisson
et al., CVPR 2021), whose per-residue outputs are fused by a cross-attention block and
decoded one-shot by a DecLayer + linear readout, trained with plain cross-entropy.

WHY A BACKBONE-ONLY PORT. The reference reads SIDE-CHAIN atoms: (a) the dMaSIF surface is
generated from N, CA, C plus the side-chain atoms CB, CG, SG, OG, CG1, OG1, CD, SD, CD1, OD1,
ND1, CE, NE, OE1, CZ, NZ, NH1 (dataset/CATHdataset.py:244-248, typed N/C/O/S at :559-570,
surface at :575), and (b) ProNet runs at level='allatom' (Inverse_folding.py:152), i.e. its
node input concatenates four SIDE-CHAIN torsion angles (CATHdataset.py:375-389, :605;
pronet.py:656-659). Both carry residue identity (a Gly has no CB, Ala no chi angle, an O or S
surface atom marks Ser/Thr/Asp/Glu/Asn/Gln/Cys/Met), which is not this task's input
(backbone N/CA/C/O only) and plausibly explains the published 62% CATH4.2 recovery. Every
side-chain-derived input is therefore substituted or dropped:

  input / branch (reference source)                     -> this port
  ----------------------------------------------------------------------------------------
  ProNet node input: 3 backbone torsions sin/cos          KEPT (exact; bb_embs,
    (CATHdataset.py:392-413)                                 CATHdataset.py:392-422)
  ProNet node input: 4 side-chain torsions sin/cos        DROPPED -> ProNet level='backbone'
    (CATHdataset.py:375-389; level='allatom')                (a level the reference itself
                                                             implements, pronet.py:362-363,
                                                             653-655; embedding Linear(6,128))
  ProNet edge features: d/theta/phi (CA), backbone        KEPT (exact; pronet.py:662-708)
    Euler angles (N, CA, C), sequence pos-emb
  [surface rows below: implemented; branch OFF in the scored arm, see SURFACE BRANCH SWITCH]
  dMaSIF surface atoms: N, CA, C + 17 side-chain atom     N, CA, C + a VIRTUAL CB for every
    names (CATHdataset.py:244-248; backbone O is not         residue (ideal geometry, the
    in the list)                                             ProteinMPNN constants). Real CB
                                                             is absent for Gly (identity);
                                                             the virtual CB is not. Backbone
                                                             O stays out, as in the reference.
  dMaSIF atom types one-hot N/C/O/S (:559-570)            KEPT, computed on those atoms
                                                             (N -> N; CA, C, vCB -> C; the O
                                                             and S channels are always 0)
  dMaSIF surface generation (atoms_to_points_normals,     KEPT, plain-torch re-implementation
    geometry_processing.py:220-346; KeOps LazyTensor)        of the same algorithm (see below)
  curvatures at 5 scales (geometry_processing.py:466-573) KEPT (plain torch, dense)
  AtomNet_MP chemical features (protein_surface_          KEPT (same layers; knn by dense
    encoder.py:97-205)                                       distances instead of KeOps)
  dMaSIFConv_seg + orientation scores (benchmark_         KEPT (same layers; dense chunked
    models.py:10-176, geometry_processing.py:590-819)        reduction instead of KeOps)
  struc2surf: 8 nearest surface points per CA, mean       KEPT (CATHdataset.py:33-56, :587;
    (pronet.py:568-637)                                      pronet.py:568-637)
  residue hydropathy / charge (CATHdataset.py:26-30,      NOT USED BY THE REFERENCE EITHER
    168-186)                                                 (only extract_vertix, whose call
                                                             is commented out at :604)
  CrossAttentionFusion (pronet.py:948-1024)               KEPT (exact)
  DecLayer + Linear(128,20) (autogressive_decoder.py)     KEPT (see deviation 3)

So the SURFACE IS A BACKBONE(+virtual-CB) SURFACE, not the paper's side-chain surface. This
is the deviation the task contract forces; it removes exactly the residue-identity signal the
side-chain surface carried, so this arm measures SurfFold's architecture on backbone input,
not the published number.

KeOps (surface ON). The reference computes all dMaSIF pairwise reductions with pykeops
LazyTensors (geometry_processing.py:4, :10 grid_cluster; benchmark_models.py:4). This port
uses those KeOps reductions when pykeops is importable (guarded, _SURF_KEOPS; build folder
PYKEOPS_CACHE_FOLDER or /tmp/keops_<uid> so the untrusted eval uid can JIT-compile), and
falls back to the plain-torch dense path (exact same block-diagonal-per-protein sums, row
chunking + activation checkpointing in the convolution) if the import/compile fails -- so a
pykeops problem degrades to slow-but-correct rather than crashing. The two paths are
numerically matched (soft_distances 4e-7, curvatures 4e-6, dMaSIFConv 5e-6, full dMaSIF
encoder 2e-6). No external binary, no file, no network beyond the KeOps JIT.

SURFACE BRANCH SWITCH (SURFFOLD_SURFACE_BRANCH, default True -- the surface is the scored
arm's branch). The backbone-surface dMaSIF branch is ON and KeOps-backed. The dense fallback
alone does not fit the budget (the backbone+vCB surface has ~25 points/residue, so the dense
dMaSIFConv touches N_surf^2 point pairs per protein with a 128-channel filter MLP + backward;
measured ~60 s/protein-forward and ~110 s/protein-train-step on CPU, i.e. tens of H100-h per
setting -- infeasible). KeOps makes the quasi-geodesic reductions O(N) memory and fast on GPU
(the reference's own engine; standalone surface generation 0.04 s/protein after a one-time
JIT compile), which is why the surface is enabled through it. With the switch off the surface
features x1 are zero (ProNet(backbone) -> CrossAttentionFusion(x, 0) -> DecLayer), measuring
only the structure path -- kept as the degrade-only fallback behaviour, not the scored config.

Deviations (each documented at its site in _CONTENT):
 1. Side-chain inputs substituted/dropped as tabled above (task contract).
 2. Surface sampling frame + noise. The reference samples the surface ONCE per protein at
    preprocessing (random torch.randn offsets, axis-aligned 1 A voxel grid in the PDB frame).
    Here the surface must be rebuilt inside forward(X, mask) from the coordinates, so it is
    made a deterministic function of the structure: the atoms are put in a canonical
    centroid/principal-axes frame (proper rotation, third-moment sign convention) and the
    offsets are drawn from a fixed-seed generator re-seeded per protein. This keeps the
    "one fixed surface per protein" semantics of the precomputation, makes test predictions
    reproducible and batch-composition-independent, and makes the axis-aligned voxel grid
    SE(3)-invariant. All downstream dMaSIF quantities are rotation-invariant given the cloud.
 3. Per-protein batching. Two reference behaviours depend on how PyG concatenates a batch:
    (a) data.surface is a dict whose 'batch' entries are all zeros and data.struc2surf is a
        numpy array; under torch_geometric 2.4.0 collation (environment.yaml:186) the dict is
        concatenated without incrementing 'batch' and the arrays become a list, so
        aggregate_surface_to_structure (pronet.py:568-637, batch_size==1 branch) gives
        surface features to the FIRST protein of each batch only and zeros to the rest, and
        dMaSIF treats all surfaces of a batch as one cloud. Here every protein gets its own
        surface, its own dMaSIF pass and its own surface features -- the method the paper
        describes. Consequence worth noting: at the reference's batch size 16 only 1 of every
        16 training proteins actually receives surface features (the rest get zeros), so the
        published 62% is obtained with the surface contributing to ~6% of the training signal
        and leans mostly on the ProNet level='allatom' path (which reads side-chain atoms and
        torsions). This port gives every protein a real backbone(+vCB) surface AND removes the
        side-chain inputs (deviation 1), so it measures the surface's genuine backbone-only
        contribution, not the published setup.
    (b) DecLayer sums its message over dim -2 of a (num_nodes, 128) tensor
        (autogressive_decoder.py:29), i.e. over ALL residues of ALL proteins in the batch
        (the edge dimension of the PiFold DecLayer it was copied from is gone). Here the sum
        (/scale 30) runs over the residues of each protein, so a prediction does not depend
        on which other proteins share the batch. GroupNorm in dMaSIFConv likewise normalises
        per protein surface.
    (c) ProNet's reference neighbours refi0/refi1 = (i -/+ 1) % num_nodes wrap across
        proteins in a flattened batch; here they wrap within the protein (identical to the
        reference at batch size 1).
 4. Dead parameters omitted: modules built in the reference but never used in forward
    (InteractionBlock.conv3 GCNConv / lin_feature3 / lin_3 / lin3 / batch_norm,
    pronet.py:202,211,215,220,231; ProNet.lins_out / lin_out / batch_norm / weight_a /
    weight_b / mlp_a / mlp_b / fusion_mlp_2 / fusion_mlp, pronet.py:387-427). They change no
    output; including them would only inflate the size count.
 5. Numerical guards that are no-ops on real data: soft-distance weights are shifted by
    their row minimum before exp (mathematically identical, avoids 0/0 far from atoms);
    pairwise distances are floored at 1e-6 before sqrt / the Bessel basis; np.math.factorial
    -> math.factorial (numpy >= 2).
 6. Training recipe: the scaffold's loop is fixed (AdamW, OneCycle, fixed epochs). The
    reference's own values go through CONFIG_OVERRIDES: lr 1e-4, weight decay 0.1, batch 16,
    dropout 0.5, num_blocks 1 (Inverse_folding.py:154,159,163,166,167). Reference used Adam
    with L2 weight decay + StepLR(5, 0.5) for 25 epochs and picked the epoch by validation
    perplexity; here AdamW (decoupled decay), OneCycle, the scaffold's epochs, selection on
    validation recovery. Loss = plain cross-entropy (Inverse_folding.py:33), i.e. the
    scaffold's default NLL on forward(X, mask); no training_loss / pretrain hook (single
    stage). ProNet's optional augmentations (--mask/--noise/--deform/--euler_noise,
    Inverse_folding.py:144-148) default off and stay off.

forward(X, mask) sees structure only (no sequence anywhere in the model).
"""

_FILE = "ProteinInvBench/custom_invfold.py"

_CONTENT = r'''# =====================================================================
# EDITABLE SECTION START -- SurfFold baseline (backbone-only port)
# =====================================================================
# SurfFold (Li et al., Bioinformatics 2026, doi:10.1093/bioinformatics/btaf666), ported
# from github.com/jiudizhengf/SurfFold @ 28f38097 (no LICENSE upstream; attribution). ProNet
# structure encoder (pronet/pronet.py, pronet/features.py) + dMaSIF surface encoder
# (dMasif/dmasif_encoder/*.py, configs/config.yml) + CrossAttentionFusion + DecLayer. The
# side-chain inputs of the reference are replaced: ProNet at level='backbone' (no side-chain
# torsions) and the surface is generated from N, CA, C + a virtual CB (no side-chain atoms).
# KeOps LazyTensor reductions are re-implemented as exact dense per-protein sums in torch.
# See edits/surffold.edit.py for the feature table and every deviation.
import numpy as np
import sympy as sym
from scipy import special as sp
from scipy.optimize import brentq
from torch.utils.checkpoint import checkpoint as _ckpt

# The dMaSIF surface branch (backbone + virtual-CB surface) is fully implemented below and
# ON by default: its exact dense pairwise convolution touches N_surf^2 point pairs per protein
# (about 25 surface points per residue, a 128-channel filter), which is only practical through
# the KeOps reductions used when pykeops is importable. Set False to drop the surface branch
# (the surface features are then zero).
SURFFOLD_SURFACE_BRANCH = True


def swish(x):  # pronet/pronet.py:56-57
    return x * torch.sigmoid(x)


# ---------------------------------------------------------------------------------------
# pronet/features.py:12-345 -- spherical Bessel radial basis x real spherical harmonics
# (GemNet basis utilities). Verbatim, except np.math.factorial -> math.factorial.
# ---------------------------------------------------------------------------------------
def _Jn(r, n):
    return sp.spherical_jn(n, r)


def _Jn_zeros(n, k):
    zerosj = np.zeros((n, k), dtype="float32")
    zerosj[0] = np.arange(1, k + 1) * np.pi
    points = np.arange(1, k + n) * np.pi
    racines = np.zeros(k + n - 1, dtype="float32")
    for i in range(1, n):
        for j in range(k + n - 1 - i):
            racines[j] = brentq(_Jn, points[j], points[j + 1], (i,))
        points = racines
        zerosj[i][:k] = racines[:k]
    return zerosj


def _spherical_bessel_formulas(n):
    x = sym.symbols("x")
    j = [sym.sin(x) / x]
    a = sym.sin(x) / x
    for i in range(1, n):
        b = sym.diff(a, x) / x
        j += [sym.simplify(b * (-x) ** i)]
        a = sym.simplify(b)
    return j


def _bessel_basis(n, k):
    zeros = _Jn_zeros(n, k)
    normalizer = []
    for order in range(n):
        normalizer_tmp = []
        for i in range(k):
            normalizer_tmp += [0.5 * _Jn(zeros[order, i], order + 1) ** 2]
        normalizer_tmp = 1 / np.array(normalizer_tmp) ** 0.5
        normalizer += [normalizer_tmp]
    f = _spherical_bessel_formulas(n)
    x = sym.symbols("x")
    bess_basis = []
    for order in range(n):
        bess_basis_tmp = []
        for i in range(k):
            bess_basis_tmp += [sym.simplify(normalizer[order][i] * f[order].subs(x, zeros[order, i] * x))]
        bess_basis += [bess_basis_tmp]
    return bess_basis


def _sph_harm_prefactor(l, m):
    return ((2 * l + 1) / (4 * np.pi) * math.factorial(l - abs(m)) / math.factorial(l + abs(m))) ** 0.5


def _associated_legendre_polynomials(L, zero_m_only=True, pos_m_only=True):
    z = sym.symbols("z")
    P_l_m = [[0] * (2 * l + 1) for l in range(L)]
    P_l_m[0][0] = 1
    if L > 0:
        if zero_m_only:
            P_l_m[1][0] = z
            for l in range(2, L):
                P_l_m[l][0] = sym.simplify(((2 * l - 1) * z * P_l_m[l - 1][0] - (l - 1) * P_l_m[l - 2][0]) / l)
            return P_l_m
        else:
            for l in range(1, L):
                P_l_m[l][l] = sym.simplify((1 - 2 * l) * (1 - z ** 2) ** 0.5 * P_l_m[l - 1][l - 1])
            for m in range(0, L - 1):
                P_l_m[m + 1][m] = sym.simplify((2 * m + 1) * z * P_l_m[m][m])
            for l in range(2, L):
                for m in range(l - 1):
                    P_l_m[l][m] = sym.simplify(((2 * l - 1) * z * P_l_m[l - 1][m]
                                                - (l + m - 1) * P_l_m[l - 2][m]) / (l - m))
            if not pos_m_only:
                for l in range(1, L):
                    for m in range(1, l + 1):
                        P_l_m[l][-m] = sym.simplify((-1) ** m * math.factorial(l - m)
                                                    / math.factorial(l + m) * P_l_m[l][m])
            return P_l_m


def _real_sph_harm(L, spherical_coordinates, zero_m_only=True):
    z = sym.symbols("z")
    P_l_m = _associated_legendre_polynomials(L, zero_m_only)
    if zero_m_only:
        Y_l_m = [[0] for l in range(L)]
    else:
        Y_l_m = [[0] * (2 * l + 1) for l in range(L)]
    if spherical_coordinates:
        theta = sym.symbols("theta")
        for l in range(L):
            for m in range(len(P_l_m[l])):
                if not isinstance(P_l_m[l][m], int):
                    P_l_m[l][m] = P_l_m[l][m].subs(z, sym.cos(theta))
    for l in range(L):
        Y_l_m[l][0] = sym.simplify(_sph_harm_prefactor(l, 0) * P_l_m[l][0])
    if not zero_m_only:
        phi = sym.symbols("phi")
        for l in range(1, L):
            for m in range(1, l + 1):
                Y_l_m[l][m] = sym.simplify(2 ** 0.5 * (-1) ** m * _sph_harm_prefactor(l, m)
                                           * P_l_m[l][m] * sym.cos(m * phi))
            for m in range(1, l + 1):
                Y_l_m[l][-m] = sym.simplify(2 ** 0.5 * (-1) ** m * _sph_harm_prefactor(l, -m)
                                            * P_l_m[l][m] * sym.sin(m * phi))
        if not spherical_coordinates:
            x = sym.symbols("x")
            y = sym.symbols("y")
            for l in range(L):
                for m in range(len(Y_l_m[l])):
                    Y_l_m[l][m] = sym.simplify(Y_l_m[l][m].subs(phi, sym.atan2(y, x)))
    return Y_l_m


_SYM_MODULES = {"sin": torch.sin, "cos": torch.cos, "sqrt": torch.sqrt}


class d_angle_emb(nn.Module):  # pronet/features.py:253-291
    def __init__(self, num_radial, num_spherical, cutoff=8.0):
        super().__init__()
        assert num_radial <= 64
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.cutoff = cutoff
        bessel_formulas = _bessel_basis(num_spherical, num_radial)
        Y_lm = _real_sph_harm(num_spherical, spherical_coordinates=True, zero_m_only=True)
        self.sph_funcs = []
        self.bessel_funcs = []
        x = sym.symbols("x")
        theta = sym.symbols("theta")
        m = 0
        for l in range(len(Y_lm)):
            if l == 0:
                first_sph = sym.lambdify([theta], Y_lm[l][m], _SYM_MODULES)
                self.sph_funcs.append(lambda theta, _f=first_sph: torch.zeros_like(theta) + _f(theta))
            else:
                self.sph_funcs.append(sym.lambdify([theta], Y_lm[l][m], _SYM_MODULES))
            for n in range(num_radial):
                self.bessel_funcs.append(sym.lambdify([x], bessel_formulas[l][n], _SYM_MODULES))

    def forward(self, dist, angle):
        dist = (dist / self.cutoff).clamp_min(1e-6)  # guard (no-op: no self edges)
        rbf = torch.stack([f(dist) for f in self.bessel_funcs], dim=1)
        sbf = torch.stack([f(angle) for f in self.sph_funcs], dim=1)
        n, k = self.num_spherical, self.num_radial
        return (rbf.view(-1, n, k) * sbf.view(-1, n, 1)).view(-1, n * k)


class d_theta_phi_emb(nn.Module):  # pronet/features.py:294-345
    def __init__(self, num_radial, num_spherical, cutoff=8.0):
        super().__init__()
        assert num_radial <= 64
        self.num_radial = num_radial
        self.num_spherical = num_spherical
        self.cutoff = cutoff
        bessel_formulas = _bessel_basis(num_spherical, num_radial)
        Y_lm = _real_sph_harm(num_spherical, spherical_coordinates=True, zero_m_only=False)
        self.sph_funcs = []
        self.bessel_funcs = []
        x = sym.symbols("x")
        theta = sym.symbols("theta")
        phi = sym.symbols("phi")
        for l in range(len(Y_lm)):
            for m in range(len(Y_lm[l])):
                if l == 0:
                    first_sph = sym.lambdify([theta, phi], Y_lm[l][m], _SYM_MODULES)
                    self.sph_funcs.append(
                        lambda theta, phi, _f=first_sph: torch.zeros_like(theta) + _f(theta, phi))
                else:
                    self.sph_funcs.append(sym.lambdify([theta, phi], Y_lm[l][m], _SYM_MODULES))
            for j in range(num_radial):
                self.bessel_funcs.append(sym.lambdify([x], bessel_formulas[l][j], _SYM_MODULES))
        self.register_buffer("degreeInOrder", torch.arange(num_spherical) * 2 + 1, persistent=False)

    def forward(self, dist, theta, phi):
        dist = (dist / self.cutoff).clamp_min(1e-6)
        rbf = torch.stack([f(dist) for f in self.bessel_funcs], dim=1)
        sbf = torch.stack([f(theta, phi) for f in self.sph_funcs], dim=1)
        n, k = self.num_spherical, self.num_radial
        rbf = rbf.view((-1, n, k)).repeat_interleave(self.degreeInOrder, dim=1).view((-1, n ** 2 * k))
        sbf = sbf.repeat_interleave(k, dim=1)
        return rbf * sbf


# ---------------------------------------------------------------------------------------
# pronet/pronet.py -- ProNet layers
# ---------------------------------------------------------------------------------------
class Linear(nn.Module):  # pronet.py:60-98 (glorot weight, zero bias)
    def __init__(self, in_channels, out_channels, bias=True, weight_initializer='glorot'):
        super().__init__()
        self.weight_initializer = weight_initializer
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        if self.weight_initializer == 'glorot':
            nn.init.xavier_uniform_(self.weight)  # == torch_geometric inits.glorot
        else:
            nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class TwoLinear(nn.Module):  # pronet.py:101-138
    def __init__(self, in_channels, middle_channels, out_channels, bias=False, act=False):
        super().__init__()
        self.lin1 = Linear(in_channels, middle_channels, bias=bias)
        self.lin2 = Linear(middle_channels, out_channels, bias=bias)
        self.act = act

    def forward(self, x):
        x = self.lin1(x)
        if self.act:
            x = swish(x)
        x = self.lin2(x)
        if self.act:
            x = swish(x)
        return x


class EdgeGraphConv(nn.Module):  # pronet.py:141-177 (MessagePassing aggr='add', flow j->i)
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin_l = Linear(in_channels, out_channels)
        self.lin_r = Linear(in_channels, out_channels, bias=False)

    def forward(self, x, edge_index, edge_weight):
        j, i = edge_index
        out = torch.zeros(x.shape[0], edge_weight.shape[1], dtype=x.dtype, device=x.device)
        out.index_add_(0, i, edge_weight * x[j])
        return self.lin_l(out) + self.lin_r(x)


class InteractionBlock(nn.Module):  # pronet.py:180-302 (dead conv3/lin_feature3/lin_3/lin3/
    def __init__(self, hidden_channels, output_channels, num_radial, num_spherical,  # batch_norm omitted)
                 num_layers, mid_emb, act=swish, num_pos_emb=16, dropout=0, level='backbone'):
        super().__init__()
        self.act = act
        self.dropout = nn.Dropout(dropout)
        self.conv0 = EdgeGraphConv(hidden_channels, hidden_channels)
        self.conv1 = EdgeGraphConv(hidden_channels, hidden_channels)
        self.conv2 = EdgeGraphConv(hidden_channels, hidden_channels)
        self.lin_feature0 = TwoLinear(num_radial * num_spherical ** 2, mid_emb, hidden_channels)
        if level == 'aminoacid':
            self.lin_feature1 = TwoLinear(num_radial * num_spherical, mid_emb, hidden_channels)
        else:
            self.lin_feature1 = TwoLinear(3 * num_radial * num_spherical, mid_emb, hidden_channels)
        self.lin_feature2 = TwoLinear(num_pos_emb, mid_emb, hidden_channels)
        self.lin_1 = Linear(hidden_channels, hidden_channels)
        self.lin_2 = Linear(hidden_channels, hidden_channels)
        self.lin0 = Linear(hidden_channels, hidden_channels)
        self.lin1 = Linear(hidden_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, hidden_channels)
        self.lins_cat = nn.ModuleList([Linear(3 * hidden_channels, hidden_channels)]
                                      + [Linear(hidden_channels, hidden_channels) for _ in range(num_layers - 1)])
        self.lins = nn.ModuleList([Linear(hidden_channels, hidden_channels) for _ in range(num_layers - 1)])
        self.final = Linear(hidden_channels, output_channels)
        self.layer_norm = nn.LayerNorm(hidden_channels)

    def forward(self, x, feature0, feature1, pos_emb, edge_index):
        x_lin_1 = self.act(self.lin_1(x))
        x_lin_2 = self.act(self.lin_2(x))
        h0 = self.conv0(x_lin_1, edge_index, self.lin_feature0(feature0))
        h0 = self.dropout(self.act(self.layer_norm(self.lin0(h0))))
        h1 = self.conv1(x_lin_1, edge_index, self.lin_feature1(feature1))
        h1 = self.dropout(self.act(self.layer_norm(self.lin1(h1))))
        h2 = self.conv2(x_lin_1, edge_index, self.lin_feature2(pos_emb))
        h2 = self.dropout(self.act(self.layer_norm(self.lin2(h2))))
        h = torch.cat((h0, h1, h2), 1)
        for lin in self.lins_cat:
            h = self.act(lin(h))
        h = h + x_lin_2
        for lin in self.lins:
            h = self.act(self.layer_norm(lin(h)))
        return self.final(h)


def _normalize0(t, dim=-1):  # CATHdataset.py:299-304
    return torch.nan_to_num(torch.div(t, torch.norm(t, dim=dim, keepdim=True)))


def _compute_dihedrals(v1, v2, v3):  # CATHdataset.py:416-422
    n1 = torch.cross(v1, v2, dim=-1)
    n2 = torch.cross(v2, v3, dim=-1)
    a = (n1 * n2).sum(dim=-1)
    b = torch.nan_to_num((torch.cross(n1, n2, dim=-1) * v2).sum(dim=-1) / v2.norm(dim=-1))
    return torch.nan_to_num(torch.atan2(b, a))


def _bb_embs(Xc, counts):
    """CATHdataset.py:392-413 on the compacted chain of each protein: (B, Lc, 4, 3) ->
    (B, Lc, 6) = [cos phi, cos psi, cos omega, sin phi, sin psi, sin omega]; phi[0] and
    psi/omega of the last residue are 0 (the reference's F.pad)."""
    B, Lc = Xc.shape[0], Xc.shape[1]
    Xf = Xc[:, :, :3, :].reshape(B, 3 * Lc, 3)
    U = _normalize0(Xf[:, 1:] - Xf[:, :-1])
    angle = _compute_dihedrals(U[:, :-2], U[:, 1:-1], U[:, 2:])
    angle = F.pad(angle, [1, 2]).reshape(B, Lc, 3)
    pos = torch.arange(Lc, device=Xc.device)[None, :]
    last = (pos >= (counts[:, None] - 1))  # residue with no successor in its chain
    angle = torch.stack([angle[..., 0], angle[..., 1].masked_fill(last, 0.),
                         angle[..., 2].masked_fill(last, 0.)], -1)
    return torch.cat([torch.cos(angle), torch.sin(angle)], -1)


# ---------------------------------------------------------------------------------------
# dMaSIF (dMasif/dmasif_encoder) -- plain-torch, per protein. KeOps LazyTensor sums are
# replaced by the identical dense sums, chunked over rows.
# ---------------------------------------------------------------------------------------
_ATOMIC_RADII = (155., 170., 152., 180.)  # N, C, O, S  (geometry_processing.py:182-184)


def _pair_dist(y, x):
    return ((y[:, None, :] - x[None, :, :]) ** 2).sum(-1).clamp_min(1e-12).sqrt()


def _soft_distances(atoms, y, atomtypes, smoothness=0.5):
    """geometry_processing.py:157-217 (atomtypes branch), Eq. (1) of dMaSIF. y: (m, 3)."""
    if _SURF_KEOPS:
        return _soft_distances_k(atoms, y, atomtypes, smoothness)
    radii = atoms.new_tensor(_ATOMIC_RADII)
    radii = radii / radii.min()
    sm = (smoothness * (atomtypes * radii[None, :])).sum(1)  # (Na,)
    d = _pair_dist(y, atoms)  # (m, Na)
    w = torch.exp(-(d - d.min(1, keepdim=True)[0]))  # shift: identical ratio, no 0/0
    mean_s = (w * sm[None, :]).sum(1) / w.sum(1)
    return -mean_s * torch.logsumexp(-d / sm[None, :], dim=1)


def _sd_grad(atoms, y, atomtypes, loss_fn, chunk):
    """Soft distances at y and the gradient of sum(loss_fn(dists)) wrt y, chunked over the
    points (each point's distance depends only on itself, so chunking is exact)."""
    ds, gs = [], []
    for s in range(0, y.shape[0], chunk):
        yc = y[s:s + chunk].detach().requires_grad_(True)
        with torch.enable_grad():
            d = _soft_distances(atoms, yc, atomtypes)
            g = torch.autograd.grad(loss_fn(d).sum(), yc)[0]
        ds.append(d.detach())
        gs.append(g.detach())
    return torch.cat(ds), torch.cat(gs)


def _subsample(x, scale=1.0):
    """geometry_processing.py:23-51 (grid_cluster + per-cell average)."""
    if _SURF_KEOPS:
        return _subsample_k(x, scale)
    cells = torch.floor(x / scale).long()
    _, labels = torch.unique(cells, dim=0, return_inverse=True)
    C = int(labels.max()) + 1
    x_1 = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
    pts = torch.zeros(C, 4, dtype=x.dtype, device=x.device)
    pts.index_add_(0, labels, x_1)
    return (pts[:, :-1] / pts[:, -1:]).contiguous()


@torch.no_grad()
def _atoms_to_points_normals(atoms, atomtypes, gen, distance=1.05, resolution=1.0, nits=4,
                             sup_sampling=20, variance=0.1):
    """geometry_processing.py:220-346 (called with num_atoms=4, resolution=1.0,
    sup_sampling=20, distance=1.05 by data_iteration.py:111-138; smoothness 0.5)."""
    if _SURF_KEOPS:
        return _atoms_to_points_normals_k(atoms, atomtypes, gen, distance, resolution, nits,
                                          sup_sampling, variance)
    T = distance
    N, D = atoms.shape
    chunk = max(256, int(6e6 // max(N, 1)))
    noise = torch.randn(N, sup_sampling, D, generator=gen, dtype=torch.float32).to(atoms)
    z = (atoms[:, None, :] + 10 * T * noise).view(-1, D)
    for _ in range(nits):
        _, g = _sd_grad(atoms, z, atomtypes, lambda d: (d - T) ** 2, chunk)
        z = z - 0.5 * g
    dists, _ = _sd_grad(atoms, z, atomtypes, lambda d: d, chunk)
    mask = (dists - T).abs() < variance * T
    zz = z.clone()
    for _ in range(nits):
        _, g = _sd_grad(atoms, zz, atomtypes, lambda d: d, chunk)
        zz = zz + 1.0 * T * F.normalize(g, p=2, dim=-1)
    dists, _ = _sd_grad(atoms, zz, atomtypes, lambda d: d, chunk)
    mask = mask & (dists > 1.5 * T)
    z = z[mask].contiguous()
    if z.shape[0] == 0:
        return z, z
    points = _subsample(z, scale=resolution)
    _, g = _sd_grad(atoms, points, atomtypes, lambda d: d, chunk)
    normals = F.normalize(g, p=2, dim=-1)
    points = points - 0.5 * normals
    return points, normals


def _tangent_vectors(normals):  # geometry_processing.py:440-463
    x, y, z = normals[..., 0], normals[..., 1], normals[..., 2]
    s = (2 * (z >= 0)) - 1.0
    a = -1 / (s + z)
    b = x * y * a
    uv = torch.stack((1 + s * x * x * a, s * b, -s * x, b, s + y * y * a, -y), dim=-1)
    return uv.view(uv.shape[:-1] + (2, 3))


def _row_chunk(N, width):
    return max(1, int(4e7 // max(1, N * width)))


@torch.no_grad()
def _curvatures(vertices, normals, scales, reg=0.01):
    """geometry_processing.py:466-573 (normals given, no triangles) incl. the multi-scale
    normal smoothing of mesh_normals_areas (:352-434). Geometry only: no gradient."""
    if _SURF_KEOPS:
        return _curvatures_k(vertices, normals, scales, reg)
    N, S = vertices.shape[0], len(scales)
    sc = vertices.new_tensor(scales)
    step = _row_chunk(N, 3 * S)
    U = []
    for a in range(0, N, step):
        D = ((vertices[a:a + step, None, :] - vertices[None, :, :]) ** 2).sum(-1)  # (c, N)
        K = torch.exp(-D[..., None] / (2 * sc ** 2))  # (c, N, S)
        U.append(torch.einsum('cns,nd->csd', K, normals))
    normals_s = F.normalize(torch.cat(U), p=2, dim=-1)  # (N, S, 3)
    uv_s = _tangent_vectors(normals_s)  # (N, S, 2, 3)
    feats = []
    step = _row_chunk(N, 12)
    for s, scale in enumerate(scales):
        n_s = normals_s[:, s, :]
        uv = uv_s[:, s]
        PP = []
        for a in range(0, N, step):
            xi, ni, uvi = vertices[a:a + step], n_s[a:a + step], uv[a:a + step]
            dx = vertices[None, :, :] - xi[:, None, :]  # x_j - x_i
            dn = n_s[None, :, :] - ni[:, None, :]
            d2 = (dx ** 2).sum(-1) * (2 - ni @ n_s.t()) ** 2
            win = torch.exp(-d2 / (2 * scale ** 2))
            P = torch.einsum('ckd,cnd->cnk', uvi, dx)
            Q = torch.einsum('ckd,cnd->cnk', uvi, dn)
            PPt = torch.einsum('cn,cna,cnb->cab', win, P, P)
            PQt = torch.einsum('cn,cna,cnb->cab', win, P, Q)
            PP.append(torch.stack([PPt, PQt], 1))
        PP = torch.cat(PP)
        PPt = PP[:, 0] + reg * torch.eye(2, dtype=vertices.dtype, device=vertices.device)
        Sop = torch.linalg.solve(PPt, PP[:, 1])
        a_, b_, c_, d_ = Sop[:, 0, 0], Sop[:, 0, 1], Sop[:, 1, 0], Sop[:, 1, 1]
        feats += [(a_ + d_).clamp(-1, 1), (a_ * d_ - b_ * c_).clamp(-1, 1)]
    return torch.stack(feats, dim=-1)


def _knn(x, y, k):
    """protein_surface_encoder.py:12-27 knn_atoms: k nearest y for each x, squared dists."""
    k = min(k, y.shape[0])
    d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    idx = d2.topk(k, dim=1, largest=False)[1]
    dists = ((x[:, None, :] - y[idx]) ** 2).sum(-1)
    return idx, dists


class Atom_embedding_MP(nn.Module):  # protein_surface_encoder.py:97-136
    def __init__(self, atom_dims):
        super().__init__()
        self.D, self.k, self.n_layers = atom_dims, 16, 3
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(2 * self.D + 1, 2 * self.D + 1),
                                                nn.LeakyReLU(negative_slope=0.2),
                                                nn.Linear(2 * self.D + 1, self.D))
                                  for _ in range(self.n_layers)])
        self.norm = nn.ModuleList([nn.GroupNorm(2, self.D) for _ in range(self.n_layers)])
        self.relu = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x, y, y_atomtypes):
        idx, dists = _knn(x, y, self.k)
        k = idx.shape[1]
        num_points, num_dims = x.shape[0], y_atomtypes.shape[-1]
        point_emb = torch.ones_like(x[:, 0])[:, None].repeat(1, num_dims)
        for i in range(self.n_layers):
            features = y_atomtypes[idx.reshape(-1), :]
            features = torch.cat([features, dists.reshape(-1, 1)], dim=1).view(num_points, k, num_dims + 1)
            features = torch.cat([point_emb[:, None, :].repeat(1, k, 1), features], dim=-1)
            messages = self.mlp[i](features.float()).sum(1)
            point_emb = point_emb + self.relu(self.norm[i](messages))
        return point_emb


class Atom_Atom_embedding_MP(nn.Module):  # protein_surface_encoder.py:138-182
    def __init__(self, atom_dims):
        super().__init__()
        self.D, self.k, self.n_layers = atom_dims, 17, 3
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(2 * self.D + 1, 2 * self.D + 1),
                                                nn.LeakyReLU(negative_slope=0.2),
                                                nn.Linear(2 * self.D + 1, self.D))
                                  for _ in range(self.n_layers)])
        self.norm = nn.ModuleList([nn.GroupNorm(2, self.D) for _ in range(self.n_layers)])
        self.relu = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x, y, y_atomtypes):
        idx, dists = _knn(x, y, self.k)
        idx, dists = idx[:, 1:], dists[:, 1:]  # remove self
        k = idx.shape[1]
        num_points = y_atomtypes.shape[0]
        out = y_atomtypes
        if k == 0:
            return out
        for i in range(self.n_layers):
            num_dims = out.shape[1]
            features = out[idx.reshape(-1), :]
            features = torch.cat([features, dists.reshape(-1, 1)], dim=1).view(num_points, k, num_dims + 1)
            features = torch.cat([out[:, None, :].repeat(1, k, 1), features], dim=-1)
            messages = self.mlp[i](features.float()).sum(1)
            out = out + self.relu(self.norm[i](messages))
        return out


class AtomNet_MP(nn.Module):  # protein_surface_encoder.py:184-205
    def __init__(self, atom_dims):
        super().__init__()
        self.transform_types = nn.Sequential(nn.Linear(atom_dims, atom_dims),
                                             nn.LeakyReLU(negative_slope=0.2),
                                             nn.Linear(atom_dims, atom_dims))
        self.embed = Atom_embedding_MP(atom_dims)
        self.atom_atom = Atom_Atom_embedding_MP(atom_dims)

    def forward(self, xyz, atom_xyz, atomtypes):
        atomtypes = self.transform_types(atomtypes)
        atomtypes = self.atom_atom(atom_xyz, atom_xyz, atomtypes)
        return self.embed(xyz, atom_xyz, atomtypes)


def _dmasif_conv_rows(xi, nuvi, x, n, f, A1, B1, A2, B2):
    """One row block of the dMaSIFConv interaction (geometry_processing.py:740-811):
    out_i = sum_j exp(-d2_ij) * relu(A2 relu(A1 [nuv_i (x_j - x_i)] + B1) + B2) * f_j."""
    dx = x[None, :, :] - xi[:, None, :]  # (c, N, 3)
    d2 = (dx ** 2).sum(-1) * (2 - nuvi[:, 0, :] @ n.t()) ** 2  # n_i taken from nuv (not detached)
    win = torch.exp(-d2)
    X = torch.einsum('ckd,cnd->cnk', nuvi, dx)  # local coordinates (c, N, 3)
    X = torch.relu(X @ A1.t() + B1)
    X = torch.relu(X @ A2.t() + B2)  # (c, N, H)
    return torch.einsum('cn,cnh,nh->ch', win, X, f)


class dMaSIFConv(nn.Module):  # geometry_processing.py:590-819
    def __init__(self, in_channels=1, out_channels=1, radius=1.0, hidden_units=None):
        super().__init__()
        self.Input, self.Output, self.Radius = in_channels, out_channels, radius
        self.Hidden = self.Output if hidden_units is None else hidden_units
        self.Cuts = 8
        self.net_in = nn.Sequential(nn.Linear(self.Input, self.Hidden), nn.LeakyReLU(negative_slope=0.2),
                                    nn.Linear(self.Hidden, self.Hidden), nn.LeakyReLU(negative_slope=0.2))
        self.norm_in = nn.GroupNorm(4, self.Hidden)
        self.conv = nn.Sequential(nn.Linear(3, self.Cuts), nn.ReLU(), nn.Linear(self.Cuts, self.Hidden))
        self.net_out = nn.Sequential(nn.Linear(self.Hidden, self.Output), nn.LeakyReLU(negative_slope=0.2),
                                     nn.Linear(self.Output, self.Output), nn.LeakyReLU(negative_slope=0.2))
        self.norm_out = nn.GroupNorm(4, self.Output)
        with torch.no_grad():  # geometry_processing.py:696-707
            nn.init.normal_(self.conv[0].weight)
            nn.init.uniform_(self.conv[0].bias)
            self.conv[0].bias *= 0.8 * (self.conv[0].weight ** 2).sum(-1).sqrt()
            nn.init.uniform_(self.conv[2].weight, a=-1 / np.sqrt(self.Cuts), b=1 / np.sqrt(self.Cuts))
            nn.init.normal_(self.conv[2].bias)
            self.conv[2].bias *= 0.5 * (self.conv[2].weight ** 2).sum(-1).sqrt()

    def forward(self, points, nuv, features):
        if _SURF_KEOPS:
            return _dmasif_conv_k(self, points, nuv, features)
        features = self.net_in(features)
        features = self.norm_in(features.transpose(1, 0)[None])[0].transpose(1, 0).contiguous()
        points = points / (math.sqrt(2.0) * self.Radius)
        normals = nuv[:, 0, :].contiguous().detach()
        N = points.shape[0]
        A1, B1, A2, B2 = self.conv[0].weight, self.conv[0].bias, self.conv[2].weight, self.conv[2].bias
        step = _row_chunk(N, self.Hidden + 8)
        outs = []
        for a in range(0, N, step):
            args = (points[a:a + step], nuv[a:a + step], points, normals, features, A1, B1, A2, B2)
            if torch.is_grad_enabled():
                outs.append(_ckpt(_dmasif_conv_rows, *args, use_reentrant=False))
            else:
                outs.append(_dmasif_conv_rows(*args))
        features = torch.cat(outs, 0)
        features = self.net_out(features)
        return self.norm_out(features.transpose(1, 0)[None])[0].transpose(1, 0).contiguous()


class dMaSIFConv_seg(nn.Module):  # benchmark_models.py:10-176 (residue=False)
    def __init__(self, in_channels, out_channels, n_layers, radius=9.0):
        super().__init__()
        self.radius = radius
        self.I, self.O = in_channels, out_channels
        self.layers = nn.ModuleList([dMaSIFConv(self.I, self.O, radius, self.O)]
                                    + [dMaSIFConv(self.O, self.O, radius, self.O) for _ in range(n_layers - 1)])
        self.linear_layers = nn.ModuleList([nn.Sequential(nn.Linear(self.O, self.O), nn.ReLU(),
                                                          nn.Linear(self.O, self.O)) for _ in range(n_layers)])
        self.linear_transform = nn.ModuleList([nn.Linear(self.I, self.O)]
                                              + [nn.Linear(self.O, self.O) for _ in range(n_layers - 1)])

    def load_mesh(self, xyz, normals, weights):
        """benchmark_models.py:87-176: orientation of the tangent frames by the gradient of
        the learned orientation scores in a pseudo-geodesic Gaussian window."""
        if _SURF_KEOPS:
            return _load_mesh_k(self, xyz, normals, weights)
        points = xyz / self.radius
        tangent_bases = _tangent_vectors(normals)  # (N, 2, 3)
        N = points.shape[0]
        w = weights.view(-1).float()
        step = _row_chunk(N, 6)
        ov = []
        for a in range(0, N, step):
            with torch.no_grad():  # pure geometry; gradient flows through the weights only
                xi, ni, uvi = points[a:a + step], normals[a:a + step], tangent_bases[a:a + step]
                dx = points[None, :, :] - xi[:, None, :]
                win = torch.exp(-(dx ** 2).sum(-1) * (2 - ni @ normals.t()) ** 2)
                Xij = torch.einsum('ckd,cnd->cnk', uvi, dx)
                Wx = win[..., None] * Xij  # (c, N, 2)
            ov.append(torch.einsum('cnk,n->ck', Wx, w))
        ov = F.normalize(torch.cat(ov, 0) + 1e-5, p=2, dim=-1)
        ex, ey = ov[:, 0][:, None], ov[:, 1][:, None]
        u, v = tangent_bases[:, 0, :], tangent_bases[:, 1, :]
        tb = torch.cat((ex * u + ey * v, -ey * u + ex * v), dim=1).contiguous()
        self.points = xyz
        self.nuv = torch.cat((normals.view(-1, 1, 3), tb.view(-1, 2, 3)), dim=1)

    def forward(self, features):
        x = features
        for i, layer in enumerate(self.layers):
            x_i = self.linear_layers[i](layer(self.points, self.nuv, x))
            x = self.linear_transform[i](x) + x_i
        return x


class dMaSIF(nn.Module):  # protein_surface_encoder.py:207-275 with configs/config.yml
    def __init__(self, curvature_scales=(1.0, 2.0, 3.0, 5.0, 10.0), atom_dims=4, emb_dims=128,
                 in_channels=14, orientation_units=32, n_layers=1, radius=9.0, dropout=0.3):
        super().__init__()
        self.curvature_scales = list(curvature_scales)
        self.atomnet = AtomNet_MP(atom_dims)
        self.dropout = nn.Dropout(dropout)
        self.orientation_scores = nn.Sequential(nn.Linear(in_channels, orientation_units),
                                                nn.LeakyReLU(negative_slope=0.2),
                                                nn.Linear(orientation_units, 1))
        self.conv = dMaSIFConv_seg(in_channels, emb_dims, n_layers=n_layers, radius=radius)

    def forward(self, xyz, normals, atoms_xyz, atomtypes):
        curv = _curvatures(xyz, normals, self.curvature_scales)
        chem = self.atomnet(xyz, atoms_xyz, atomtypes)
        features = self.dropout(torch.cat([curv, chem], dim=1).contiguous()).float()
        self.conv.load_mesh(xyz, normals, weights=self.orientation_scores(features))
        return self.conv(features)


# ---------------------------------------------------------------------------------------
# Optional KeOps acceleration of the dMaSIF surface. The plain-torch functions above are the
# dense fallback; when pykeops is importable these replace the O(N^2) dense reductions with
# KeOps LazyTensor reductions (identical math; validated vs the dense path: soft_distances
# 4e-7, curvatures 4e-6, dMaSIFConv 5e-6, full dMaSIF encoder 2e-6). Parameters are unchanged.
# The eval runs as an untrusted uid, so the KeOps build folder must be uid-writable; on an
# import/compile failure the code silently falls back to the dense path (correct, slower).
_SURF_KEOPS = False
try:
    import pykeops as _pk
    _pk.set_build_folder(os.environ.get('PYKEOPS_CACHE_FOLDER') or ('/tmp/keops_' + str(os.getuid())))
    from pykeops.torch import LazyTensor as _LT
    from pykeops.torch.cluster import grid_cluster as _grid_cluster
    _SURF_KEOPS = True
except Exception:
    _SURF_KEOPS = False


def _soft_distances_k(atoms, y, atomtypes, smoothness=0.5):
    radii = atoms.new_tensor(_ATOMIC_RADII); radii = radii / radii.min()
    sm = (smoothness * (atomtypes * radii[None, :])).sum(1)
    x_i = _LT(y[:, None, :]); y_j = _LT(atoms[None, :, :])
    D_ij = ((x_i - y_j) ** 2).sum(-1)
    sm_j = _LT(sm[None, :, None])
    denom = (-D_ij.sqrt()).exp().sum(1)
    msm = ((-D_ij.sqrt()).exp() * sm_j).sum(1) / denom
    lse = (-D_ij.sqrt() / sm_j).logsumexp(1)
    return (-msm * lse).view(-1)


def _subsample_k(x, scale=1.0):
    labels = _grid_cluster(x, scale).long()
    C = int(labels.max()) + 1
    x1 = torch.cat((x, torch.ones_like(x[:, :1])), 1)
    pts = torch.zeros(C, 4, dtype=x.dtype, device=x.device)
    pts.scatter_add_(0, labels[:, None].repeat(1, 4), x1)
    return (pts[:, :-1] / pts[:, -1:]).contiguous()


def _sd_grad_k(atoms, y, atomtypes, loss_fn):
    yc = y.detach().requires_grad_(True)
    with torch.enable_grad():
        d = _soft_distances_k(atoms, yc, atomtypes)
        g = torch.autograd.grad(loss_fn(d).sum(), yc)[0]
    return d.detach(), g.detach()


def _atoms_to_points_normals_k(atoms, atomtypes, gen, distance=1.05, resolution=1.0, nits=4,
                               sup_sampling=20, variance=0.1):
    T = distance; N, D = atoms.shape
    noise = torch.randn(N, sup_sampling, D, generator=gen, dtype=torch.float32).to(atoms)
    z = (atoms[:, None, :] + 10 * T * noise).view(-1, D)
    for _ in range(nits):
        _, g = _sd_grad_k(atoms, z, atomtypes, lambda d: ((d - T) ** 2)); z = z - 0.5 * g
    dists, _ = _sd_grad_k(atoms, z, atomtypes, lambda d: d)
    mask = (dists - T).abs() < variance * T
    zz = z.clone()
    for _ in range(nits):
        _, g = _sd_grad_k(atoms, zz, atomtypes, lambda d: d); zz = zz + 1.0 * T * F.normalize(g, p=2, dim=-1)
    dists, _ = _sd_grad_k(atoms, zz, atomtypes, lambda d: d)
    mask = mask & (dists > 1.5 * T)
    z = z[mask].contiguous()
    if z.shape[0] == 0:
        return z, z
    points = _subsample_k(z, scale=resolution)
    _, g = _sd_grad_k(atoms, points, atomtypes, lambda d: d)
    normals = F.normalize(g, p=2, dim=-1)
    return points - 0.5 * normals, normals


def _curvatures_k(vertices, normals, scales, reg=0.01):
    N, S = vertices.shape[0], len(scales)
    x_i = _LT(vertices[:, None, :]); x_j = _LT(vertices[None, :, :]); n_j = _LT(normals[None, :, :])
    normals_s = []
    for scale in scales:
        Dk = ((x_j - x_i) ** 2).sum(-1)
        K = (-Dk / (2 * scale ** 2)).exp()
        normals_s.append(F.normalize((K * n_j).sum(1), p=2, dim=-1))
    normals_s = torch.stack(normals_s, 1)
    uv_s = _tangent_vectors(normals_s)
    feats = []
    for s, scale in enumerate(scales):
        nrm = normals_s[:, s, :].contiguous(); uv = uv_s[:, s].contiguous()
        xi = _LT(vertices.view(N, 1, 3)); xj = _LT(vertices.view(1, N, 3))
        ni = _LT(nrm.view(N, 1, 3)); nj = _LT(nrm.view(1, N, 3)); uvi = _LT(uv.view(N, 1, 6))
        d2 = ((xj - xi) ** 2).sum(-1) * ((2 - (ni | nj)) ** 2)
        win = (-d2 / (2 * scale ** 2)).exp()
        P = uvi.matvecmult(xj - xi); Q = uvi.matvecmult(nj - ni)
        M = (win * P.tensorprod(P.concat(Q))).sum(1).view(N, 2, 2, 2)
        PPt, PQt = M[:, :, 0, :].clone(), M[:, :, 1, :]
        PPt[:, 0, 0] += reg; PPt[:, 1, 1] += reg
        Sop = torch.linalg.solve(PPt, PQt)
        a_, b_, c_, d_ = Sop[:, 0, 0], Sop[:, 0, 1], Sop[:, 1, 0], Sop[:, 1, 1]
        feats += [(a_ + d_).clamp(-1, 1), (a_ * d_ - b_ * c_).clamp(-1, 1)]
    return torch.stack(feats, -1)


def _dmasif_conv_k(mod, points, nuv, features):
    features = mod.net_in(features)
    features = mod.norm_in(features.transpose(1, 0)[None])[0].transpose(1, 0).contiguous()
    points = points / (math.sqrt(2.0) * mod.Radius)
    x_i = _LT(points[:, None, :]); x_j = _LT(points[None, :, :])
    normals = nuv[:, 0, :].contiguous().detach()
    nuv_i = _LT(nuv.view(-1, 1, 9)); n_i = nuv_i[:3]; n_j = _LT(normals[None, :, :])
    hd = 8 if mod.Hidden >= 8 else mod.Hidden
    nh = mod.Hidden // hd
    A1, B1 = mod.conv[0].weight, mod.conv[0].bias
    outs = []
    for h in range(nh):
        hs, he = h * hd, h * hd + hd
        f_j = _LT(features[:, hs:he].contiguous()[None, :, :].float())
        A2 = mod.conv[2].weight[hs:he, :].contiguous(); B2 = mod.conv[2].bias[hs:he].contiguous()
        a1 = _LT(A1.view(1, 1, -1).float()); b1 = _LT(B1.view(1, 1, -1).float())
        a2 = _LT(A2.view(1, 1, -1).float()); b2 = _LT(B2.view(1, 1, -1).float())
        d2 = ((x_j - x_i) ** 2).sum(-1) * ((2 - (n_i | n_j)) ** 2)
        win = (-d2).exp()
        X = nuv_i.matvecmult(x_j - x_i)
        X = (a1.matvecmult(X) + b1).relu()
        X = (a2.matvecmult(X) + b2).relu()
        outs.append((win * X * f_j).sum(dim=1))
    features = torch.cat(outs, 1).float()
    features = mod.net_out(features)
    return mod.norm_out(features.transpose(1, 0)[None])[0].transpose(1, 0).contiguous()


def _load_mesh_k(mod, xyz, normals, weights):
    points = xyz / mod.radius
    tb = _tangent_vectors(normals); N = points.shape[0]; w = weights.view(-1).float()
    x_i = _LT(points[:, None, :]); x_j = _LT(points[None, :, :])
    n_i = _LT(normals[:, None, :]); n_j = _LT(normals[None, :, :])
    uv_i = _LT(tb.reshape(N, 1, 6)); w_j = _LT(w[None, :, None])
    d2 = ((x_j - x_i) ** 2).sum(-1) * ((2 - (n_i | n_j)) ** 2)
    win = (-d2).exp()
    P = uv_i.matvecmult(x_j - x_i)
    ov = (win * P * w_j).sum(1)
    ov = F.normalize(ov + 1e-5, p=2, dim=-1)
    ex, ey = ov[:, 0][:, None], ov[:, 1][:, None]
    u, v = tb[:, 0, :], tb[:, 1, :]
    frame = torch.cat((ex * u + ey * v, -ey * u + ex * v), dim=1).contiguous()
    mod.points = xyz
    mod.nuv = torch.cat((normals.view(-1, 1, 3), frame.view(-1, 2, 3)), dim=1)


def _virtual_cb(N, CA, C):
    """Ideal-geometry CB from the backbone (ProteinMPNN constants). Replaces the real CB
    (absent for Gly, i.e. identity-bearing) for EVERY residue."""
    b = CA - N
    c = C - CA
    a = torch.cross(b, c, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


def _canonical_frame(A):
    """Centroid + principal axes of the atom cloud as a proper rotation (third-moment sign
    convention). Deviation 2: the surface sampling noise and voxel grid live in this frame."""
    A64 = A.double()
    c = A64.mean(0, keepdim=True)
    Y = A64 - c
    _, vecs = torch.linalg.eigh(Y.t() @ Y)
    e1, e2 = vecs[:, 2], vecs[:, 1]
    s1 = torch.sign(((Y @ e1) ** 3).sum())
    s2 = torch.sign(((Y @ e2) ** 3).sum())
    e1 = e1 * (s1 if s1 != 0 else 1.0)
    e2 = e2 * (s2 if s2 != 0 else 1.0)
    R = torch.stack([e1, e2, torch.cross(e1, e2, dim=0)], 0)
    return c, R


class CrossAttentionFusion(nn.Module):  # pronet.py:948-1024
    def __init__(self, feature_dim, hidden_dim=128, output_dim=128, num_heads=8, dropout=0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.proj_a = nn.Linear(feature_dim, hidden_dim)
        self.proj_b = nn.Linear(feature_dim, hidden_dim)
        self.mha_a_to_b = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.mha_b_to_a = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_a1 = nn.LayerNorm(hidden_dim)
        self.norm_a2 = nn.LayerNorm(hidden_dim)
        self.norm_b1 = nn.LayerNorm(hidden_dim)
        self.norm_b2 = nn.LayerNorm(hidden_dim)
        self.ffn_a = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(hidden_dim * 4, hidden_dim))
        self.ffn_b = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(hidden_dim * 4, hidden_dim))
        self.fusion_mlp = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.BatchNorm1d(hidden_dim),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, feature_a, feature_b):
        proj_a = self.proj_a(feature_a).unsqueeze(1)  # each residue = a length-1 sequence
        proj_b = self.proj_b(feature_b).unsqueeze(1)
        attn_output_a, _ = self.mha_a_to_b(query=proj_a, key=proj_b, value=proj_b)
        attn_output_b, _ = self.mha_b_to_a(query=proj_b, key=proj_a, value=proj_a)
        proj_a = self.norm_a1(proj_a + self.dropout(attn_output_a))
        proj_a = self.norm_a2(proj_a + self.dropout(self.ffn_a(proj_a)))
        proj_b = self.norm_b1(proj_b + self.dropout(attn_output_b))
        proj_b = self.norm_b2(proj_b + self.dropout(self.ffn_b(proj_b)))
        return self.fusion_mlp(torch.cat([proj_a.squeeze(1), proj_b.squeeze(1)], dim=1))


class PositionWiseFeedForward(nn.Module):  # autogressive_decoder.py:44-52
    def __init__(self, num_hidden, num_ff):
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V):
        return self.W_out(self.act(self.W_in(h_V)))


class DecLayer(nn.Module):  # autogressive_decoder.py:4-40 (imported at pronet.py:21)
    def __init__(self, num_hidden, dropout=0.1, scale=30):
        super().__init__()
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)
        self.out = nn.Linear(num_hidden, NUM_AA)

    def forward(self, h_V, mask_V):
        """h_V (B, L, H). Deviation 3b: the message sum over dim -2 runs over the residues of
        each protein (the reference sums over every residue of the flattened batch)."""
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_V)))))
        h_message = mask_V.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2, keepdim=True) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))
        h_V = self.norm2(h_V + self.dropout2(self.dense(h_V)))
        h_V = mask_V.unsqueeze(-1) * h_V
        return self.out(h_V)


class StructureEncoder(nn.Module):
    """SurfFold encoder: ProNet (level='backbone', pronet.py:305-427, 639-732) + dMaSIF
    surface branch (pronet.py:356, 645-647; data built as CATHdataset.py:558-590 but from
    backbone + virtual-CB atoms) + aggregate_surface_to_structure (pronet.py:568-637) +
    CrossAttentionFusion (pronet.py:421, 735). Returns fused per-residue features."""

    def __init__(self, hidden_dim=128, num_layers=1, k_neighbors=30, dropout=0.5,
                 mid_emb=64, num_radial=6, num_spherical=2, cutoff=10.0, max_num_neighbors=32,
                 int_emb_layers=3, num_pos_emb=16, surf_neighbors=8, surface_seed=0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors
        self.num_pos_emb = num_pos_emb
        self.surf_neighbors = surf_neighbors
        self.surface_seed = surface_seed
        self.act = swish
        self.surface = SURFFOLD_SURFACE_BRANCH
        if self.surface:
            self.protein_surface_encoder = dMaSIF(emb_dims=hidden_dim)
        self.feature0 = d_theta_phi_emb(num_radial=num_radial, num_spherical=num_spherical, cutoff=cutoff)
        self.feature1 = d_angle_emb(num_radial=num_radial, num_spherical=num_spherical, cutoff=cutoff)
        self.embedding = nn.Linear(6, hidden_dim)  # level='backbone': num_bb_embs=6 (pronet.py:362-363)
        self.interaction_blocks = nn.ModuleList([
            InteractionBlock(hidden_channels=hidden_dim, output_channels=hidden_dim, num_radial=num_radial,
                             num_spherical=num_spherical, num_layers=int_emb_layers, mid_emb=mid_emb,
                             act=self.act, num_pos_emb=num_pos_emb, dropout=dropout, level='backbone')
            for _ in range(num_layers)])
        self.corss_attention = CrossAttentionFusion(hidden_dim, hidden_dim=hidden_dim, output_dim=hidden_dim,
                                                    num_heads=8, dropout=0.1)

    def pos_emb(self, edge_index, num_pos_emb=16):  # pronet.py:556-566
        d = edge_index[0] - edge_index[1]
        frequency = torch.exp(torch.arange(0, num_pos_emb, 2, dtype=torch.float32, device=edge_index.device)
                              * -(np.log(10000.0) / num_pos_emb))
        angles = d.unsqueeze(-1) * frequency
        return torch.cat((torch.cos(angles), torch.sin(angles)), -1)

    def _surface_features(self, Xf, ptr, counts):
        """Per protein: atoms N, CA, C, virtual CB -> dMaSIF surface + embedding -> mean of
        the 8 nearest surface-point embeddings per CA (struc2surf, CATHdataset.py:33-56)."""
        out = torch.zeros(Xf.shape[0], self.hidden_dim, dtype=Xf.dtype, device=Xf.device)
        atype_n = Xf.new_tensor([1., 0., 0., 0.])  # CATHdataset.py:560-565 one-hot N,C,O,S
        atype_c = Xf.new_tensor([0., 1., 0., 0.])
        for b in range(counts.shape[0]):
            n = int(counts[b])
            if n == 0:
                continue
            s = int(ptr[b])
            Xb = Xf[s:s + n].detach()
            cb = _virtual_cb(Xb[:, 0], Xb[:, 1], Xb[:, 2])
            atoms = torch.stack([Xb[:, 0], Xb[:, 1], Xb[:, 2], cb], 1).reshape(-1, 3)
            types = torch.stack([atype_n, atype_c, atype_c, atype_c], 0).repeat(n, 1)
            c, R = _canonical_frame(atoms)
            atoms_c = ((atoms.double() - c) @ R.t()).to(Xf.dtype).contiguous()
            ca_c = ((Xb[:, 1].double() - c) @ R.t()).to(Xf.dtype)
            gen = torch.Generator().manual_seed(self.surface_seed)
            xyz, normals = _atoms_to_points_normals(atoms_c, types, gen)
            if xyz.shape[0] == 0:
                continue
            emb = self.protein_surface_encoder(xyz, normals, atoms_c, types)
            k = min(self.surf_neighbors, xyz.shape[0])
            idx = ((ca_c[:, None, :] - xyz[None, :, :]) ** 2).sum(-1).topk(k, dim=1, largest=False)[1]
            out[s:s + n] = emb[idx].mean(1)
        return out

    def forward(self, X, mask, return_flat=False):
        B, L = X.shape[0], X.shape[1]
        device = X.device
        valid = mask > 0.5
        counts = valid.sum(1)
        Lc = max(int(counts.max()), 1)
        # Compact each chain to its resolved residues (the reference drops residues
        # without coordinates, CATHdataset.py:529-555) -> flattened PyG-style batch.
        order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)[:, :Lc]
        Xc = torch.gather(X, 1, order[:, :, None, None].expand(-1, -1, 4, 3))
        mc = torch.arange(Lc, device=device)[None, :] < counts[:, None]
        ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        batch = torch.arange(B, device=device).repeat_interleave(counts)
        Xf = Xc[mc]  # (N, 4, 3)
        pos, pos_n, pos_c = Xf[:, 1], Xf[:, 0], Xf[:, 2]
        bb = _bb_embs(Xc, counts)[mc]
        x = self.embedding(bb)

        # radius_graph(pos, r=cutoff, batch, max_num_neighbors=32), loop=False, per target i
        # the first max_num_neighbors sources in index order (torch_cluster semantics).
        # (radius_graph queries max_num_neighbors + 1 hits INCLUDING self, then drops self.)
        CAc = Xc[:, :, 1]
        D = ((CAc[:, :, None, :] - CAc[:, None, :, :]) ** 2).sum(-1)
        adj = (D < self.cutoff ** 2) & mc[:, :, None] & mc[:, None, :]
        adj = adj & (adj.cumsum(-1) <= self.max_num_neighbors + 1)
        adj = adj & ~torch.eye(Lc, dtype=torch.bool, device=device)[None]
        eb, ei, ej = adj.nonzero(as_tuple=True)
        i = ptr[eb] + ei
        j = ptr[eb] + ej
        edge_index = torch.stack([j, i], 0)
        pos_emb = self.pos_emb(edge_index, self.num_pos_emb)

        dist = (pos[i] - pos[j]).norm(dim=1)
        local = torch.arange(Xf.shape[0], device=device) - ptr[batch]
        cnt = counts[batch]
        prev = ptr[batch] + (local - 1) % cnt  # deviation 3c: wrap within the protein
        nxt = ptr[batch] + (local + 1) % cnt
        refi0, refi1 = prev[i], nxt[i]
        a = ((pos[j] - pos[i]) * (pos[refi0] - pos[i])).sum(dim=-1)
        b = torch.cross(pos[j] - pos[i], pos[refi0] - pos[i], dim=-1).norm(dim=-1)
        theta = torch.atan2(b, a)
        plane1 = torch.cross(pos[refi0] - pos[i], pos[refi1] - pos[i], dim=-1)
        plane2 = torch.cross(pos[refi0] - pos[i], pos[j] - pos[i], dim=-1)
        a = (plane1 * plane2).sum(dim=-1)
        b = (torch.cross(plane1, plane2, dim=-1) * (pos[refi0] - pos[i])).sum(dim=-1) \
            / ((pos[refi0] - pos[i]).norm(dim=-1))
        phi = torch.atan2(b, a)
        feature0 = self.feature0(dist, theta, phi)
        # Euler angles between the backbone frames of i and j (pronet.py:686-708)
        Or1_x = pos_n[i] - pos[i]
        Or1_z = torch.cross(Or1_x, torch.cross(Or1_x, pos_c[i] - pos[i], dim=-1), dim=-1)
        Or1_z_length = Or1_z.norm(dim=1) + 1e-7
        Or2_x = pos_n[j] - pos[j]
        Or2_z = torch.cross(Or2_x, torch.cross(Or2_x, pos_c[j] - pos[j], dim=-1), dim=-1)
        Or2_z_length = Or2_z.norm(dim=1) + 1e-7
        Or1_Or2_N = torch.cross(Or1_z, Or2_z, dim=-1)
        angle1 = torch.atan2((torch.cross(Or1_x, Or1_Or2_N, dim=-1) * Or1_z).sum(dim=-1) / Or1_z_length,
                             (Or1_x * Or1_Or2_N).sum(dim=-1))
        angle2 = torch.atan2(torch.cross(Or1_z, Or2_z, dim=-1).norm(dim=-1), (Or1_z * Or2_z).sum(dim=-1))
        angle3 = torch.atan2((torch.cross(Or1_Or2_N, Or2_x, dim=-1) * Or2_z).sum(dim=-1) / Or2_z_length,
                             (Or1_Or2_N * Or2_x).sum(dim=-1))
        feature1 = torch.cat((self.feature1(dist, angle1), self.feature1(dist, angle2),
                              self.feature1(dist, angle3)), 1)
        for interaction_block in self.interaction_blocks:
            x = interaction_block(x, feature0, feature1, pos_emb, edge_index)

        if self.surface:
            x1 = self._surface_features(Xf, ptr, counts)  # pronet.py:647, 734
        else:  # surface branch off: zero surface features, which is what the reference's
            x1 = torch.zeros_like(x)  # aggregate_surface_to_structure returns for every protein
            # but the first of a batch (pronet.py:573, 589-594; see deviation 3a)
        fused = self.corss_attention(x, x1)  # pronet.py:735
        if return_flat:
            return fused, x, x1, mc, order
        out_c = fused.new_zeros(B, Lc, fused.shape[-1])
        out_c[mc] = fused
        h = fused.new_zeros(B, L, fused.shape[-1])
        return h.scatter(1, order[:, :, None].expand(-1, -1, fused.shape[-1]), out_c)


class InverseFoldingModel(nn.Module):
    """SurfFold: StructureEncoder (ProNet + dMaSIF + CrossAttentionFusion) -> DecLayer
    (pronet.py:394, 740) -> log-softmax. Trained with the scaffold's default per-residue
    cross-entropy (Inverse_folding.py:33). k_neighbors is unused (ProNet uses a 10 A
    radius graph capped at 32 neighbours)."""

    # Reduced recipe: the faithful backbone-only run is too expensive at the full protocol (the
    # per-protein dMaSIF encoder, mostly its backward), so this arm trains 15 epochs
    # (CONFIG_OVERRIDES epoch_fraction 0.15, one complete OneCycle of that length) with the best
    # checkpoint chosen on validation every 5 epochs; architecture, surface branch, lr / wd /
    # dropout / batch unchanged.
    validate_every = 5

    def __init__(self, hidden_dim=128, num_encoder_layers=1, k_neighbors=30, dropout=0.5):
        super().__init__()
        self.encoder = StructureEncoder(hidden_dim=hidden_dim, num_layers=num_encoder_layers,
                                        k_neighbors=k_neighbors, dropout=dropout)
        self.decoder = DecLayer(hidden_dim)

    def forward(self, X, mask):
        h_V = self.encoder(X, mask)
        logits = self.decoder(h_V, mask)
        return F.log_softmax(logits, dim=-1)
'''

_CONFIG_OVERRIDE_CONTENT = """\
    CONFIG_OVERRIDES = {'num_encoder_layers': 1, 'batch_size': 16, 'learning_rate': 1e-4, 'weight_decay': 0.1, 'dropout': 0.5, 'epoch_fraction': 0.15}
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
