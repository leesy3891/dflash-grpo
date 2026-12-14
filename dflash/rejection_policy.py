"""First-rejection position policy ``pi_theta(r | s)``, r = 1 .. D + 1, shared by training and the runtime cutter.

State ``s`` of one verify block ``[x_0 = anchor, x_1 .. x_D]`` (D = 15): the target's layer-``l`` outputs
``h_0 .. h_{D-1}`` of rows 0 .. D-1 (row ``k - 1`` predicts ``x_k``, so ``h_{k-1}`` judges draft ``x_k``) and,
optionally, the drafter's confidence in each ``x_k`` (log p, entropy, top-1 - top-2 margin of the drafter logits row
that proposed it). Action ``r``: the first rejected draft position (``r = D + 1``: no rejection); the verify keeps the
anchor and ``K - 1 = r - 1`` drafts.

Network: LayerNorm(H) -> Linear(H, d) per position, plus a drafter-feature embedding and a position embedding, a small
bidirectional Transformer encoder over the D positions, then logit ``r`` (1 <= r <= D) from position ``r - 1`` and
logit ``D + 1`` from the mean-pooled sequence.

Reward ``u(a, R) = 2^{-|a - R|}``; ``kl_exact`` sums all D + 1 actions.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

D = 15
NUM_ACTIONS = D + 1
DRAFT_FEATURES = ("draft_logp", "draft_entropy", "draft_margin")


class PolicyNet(nn.Module):
    def __init__(self, hidden_size, d_model=256, layers=2, heads=4, dropout=0.1, use_draft=True, use_hidden=True,
                 positions=D, in_dropout=0.0):
        super().__init__()
        if not (use_draft or use_hidden):
            raise ValueError("the policy needs the hidden states, the drafter features, or both")
        self.config = dict(hidden_size=hidden_size, d_model=d_model, layers=layers, heads=heads, dropout=dropout,
                           use_draft=use_draft, use_hidden=use_hidden, positions=positions, in_dropout=in_dropout)
        self.use_draft, self.use_hidden = use_draft, use_hidden
        if use_hidden:
            self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
            self.proj = nn.Linear(hidden_size, d_model)
        if use_draft:
            self.draft = nn.Linear(len(DRAFT_FEATURES), d_model)
        # Standardization of the drafter features (set from the training split; saved with the weights).
        self.register_buffer("draft_mean", torch.zeros(len(DRAFT_FEATURES)))
        self.register_buffer("draft_std", torch.ones(len(DRAFT_FEATURES)))
        self.in_drop = nn.Dropout(in_dropout)
        self.pos = nn.Parameter(torch.zeros(positions, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.head_pos = nn.Linear(d_model, 1)
        self.head_none = nn.Linear(d_model, 1)

    def forward(self, h=None, draft=None):
        """``h`` [B, D, H] (any float dtype), ``draft`` [B, D, 3] raw drafter statistics -> logits [B, D + 1]."""
        z = 0
        if self.use_hidden:
            z = self.proj(self.in_drop(self.norm(h.float())))
        if self.use_draft:
            x = torch.nan_to_num((draft.float() - self.draft_mean) / self.draft_std)
            z = z + self.draft(x)
        z = self.encoder(z + self.pos)
        z = self.out_norm(z)
        return torch.cat([self.head_pos(z)[..., 0], self.head_none(z.mean(1))], -1)


def save(path, net, **meta):
    torch.save(dict(config=net.config, state_dict=net.state_dict(), **meta), path)


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = PolicyNet(**ckpt["config"]).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt


# ---- objective pieces -------------------------------------------------------------------------------------------

def actions(device=None):
    return torch.arange(1, NUM_ACTIONS + 1, device=device)


def reward(a, R):
    """``u(a, R) = 2^{-|a - R|}`` (broadcasting)."""
    return torch.pow(2.0, -(a - R).abs().float())


def reward_table(R):
    """[N, D + 1]: the reward of every action for labels ``R`` [N] (1-based)."""
    return reward(actions(R.device)[None, :], R[:, None])


def kl_exact(logp, logp_ref):
    """``KL(pi || pi_ref) = sum_r pi(r) (log pi(r) - log pi_ref(r))`` per state, [N]."""
    return (logp.exp() * (logp - logp_ref)).sum(-1)


def group_advantages(u, eps_num):
    """Group-relative advantages of ``u`` [N, G] (population std over the group)."""
    mean = u.mean(-1, keepdim=True)
    std = u.std(-1, unbiased=False, keepdim=True)
    return (u - mean) / (std + eps_num)


def grpo_surrogate(logp, logp_old, a, adv, clip):
    """Clipped surrogate ``1/G sum_g min(rho A, clip(rho) A)`` per state, [N]; ``a`` [N, G] 1-based actions."""
    idx = a - 1
    ratio = torch.exp(logp.gather(-1, idx) - logp_old.gather(-1, idx))
    return torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean(-1), ratio


# ---- metrics -----------------------------------------------------------------------------------------------------

def decide(logp, rule="argmax"):
    """``R_hat`` (1-based) from log-probabilities [N, D + 1]: the mode (``argmax``), or the action of the highest
    expected reward under the policy's own distribution (``bayes``)."""
    if rule == "argmax":
        return logp.argmax(-1) + 1
    if rule == "bayes":
        a = actions(logp.device).float()
        table = torch.pow(2.0, -(a[:, None] - a[None, :]).abs())  # [action, label]
        return (logp.exp() @ table.T).argmax(-1) + 1
    raise ValueError(rule)


def metrics(R, K, logp=None, num_layers=None, layer=None, bins=15):
    """Prediction and proxy metrics of decisions ``K`` (1-based) against labels ``R`` [N].

    Proxy (EOS ignored): a cycle commits ``min(R, K)`` tokens and costs ``(D + 1) l + K (L - l)`` token-layers; the
    full-verification reference commits ``R`` at ``(D + 1) L``, the oracle ``K = R`` at ``(D + 1) l + R (L - l)``."""
    R = R.long()
    K = K.long()
    diff = K - R
    out = dict(n=int(len(R)), reward=reward(K, R).mean().item(), accuracy=(diff == 0).float().mean().item(),
               mae=diff.abs().float().mean().item(), early_error=(-diff).clamp(min=0).float().mean().item(),
               late_error=diff.clamp(min=0).float().mean().item(), mean_K=K.float().mean().item(),
               mean_R=R.float().mean().item())
    recall = {}
    for r in range(1, NUM_ACTIONS + 1):
        m = R == r
        recall[r] = (K[m] == r).float().mean().item() if m.any() else None
    out["recall"] = recall
    out["no_rejection"] = dict(
        support=int((R == NUM_ACTIONS).sum()), recall=recall[NUM_ACTIONS],
        precision=((R[K == NUM_ACTIONS] == NUM_ACTIONS).float().mean().item() if (K == NUM_ACTIONS).any() else None),
        predicted=int((K == NUM_ACTIONS).sum()))
    if logp is not None:
        out["nll"] = F.nll_loss(logp, R - 1).item()
        conf, pred = logp.exp().max(-1)
        hit = (pred + 1 == R).float()
        ece = 0.0
        edges = torch.linspace(0, 1, bins + 1, device=conf.device)
        for i in range(bins):
            m = (conf > edges[i]) & (conf <= edges[i + 1])
            if m.any():
                ece += m.float().mean().item() * abs(hit[m].mean().item() - conf[m].mean().item())
        out["ece"] = ece
        out["expected_reward"] = (logp.exp() * reward_table(R)).sum(-1).mean().item()
    if num_layers is not None:
        L, l, q = num_layers, layer, NUM_ACTIONS
        progress = torch.minimum(R, K).float()
        cost = q * l + K.float() * (L - l)
        out["proxy"] = dict(
            progress=progress.mean().item(), cost=cost.mean().item(),
            progress_per_ktl=1e3 * progress.sum().item() / cost.sum().item(),
            full_progress_per_ktl=1e3 * R.float().sum().item() / (q * L * len(R)),
            oracle_progress_per_ktl=1e3 * R.float().sum().item() / (q * l + R.float() * (L - l)).sum().item(),
            lost_tokens=(R - torch.minimum(R, K)).float().mean().item(),
            wasted_token_layers=((K - torch.minimum(R, K)).float() * (L - l)).mean().item())
    return out


def nan_to_none(x):
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, float) and math.isnan(x):
        return None
    return x
