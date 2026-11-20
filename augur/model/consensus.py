"""Parameter-free grouping and consensus of the physicist.

* Grouping: w_cj = softmax_j(-||e_c - e_j||^2) over all cells j (``identity_weights``).
* Proposals: v_{j->c}(tau) = Delta_j(tau) + J_j(tau) (p_c - p_j).
* Consensus: the weighted geometric median of the proposals of all cells, stacked over the
  full grid of future frames, approximated with Weiszfeld iterations (``consensus_gm``).
* Grouping loss: KL(u_c || w_c) between the uniform distribution over the ground-truth group
  of cell c and its grouping weights (``grouping_kl``).
"""
from __future__ import annotations

import torch


def identity_weights(e_q: torch.Tensor, e_k: torch.Tensor) -> torch.Tensor:
    """e_q (Q,d), e_k (S,d) -> (Q,S) = softmax_j(-||e_q - e_k||^2) (the per-row constant -||e_q||^2 cancels). fp32."""
    e_q, e_k = e_q.float(), e_k.float()
    return torch.softmax(2.0 * e_q @ e_k.T - (e_k * e_k).sum(-1)[None], dim=-1)


def consensus_gm(D: torch.Tensor, J: torch.Tensor, e: torch.Tensor | None, pos: torch.Tensor, iters: int = 5, eps: float = 1e-4,
            chunk: int = 1024, q_idx: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted geometric median of the affine proposals (Weiszfeld), the plan of every query cell.

    For each query cell c: m_c <- sum_j u_cj v_j(p_c) / sum_j u_cj with
    u_cj = w_cj / sqrt(||v_j(p_c) - m_c||^2 + eps^2), w = ``identity_weights``,
    v_j(p) = Delta_j + J_j (p - p_j), and the norm taken over the whole trajectory
    (K times x 3). Starts from the weighted mean and runs ``iters`` iterations. Distances are
    expanded as quadratic forms (matrix products), never materialising (Q,S,K,3).
    D (K,S,3), J (K,S,3,2), e (S,d), pos (S,2) -> (K,Q,3) (Q = S when ``q_idx`` is None).
    """
    K, S = D.shape[:2]
    pf = pos.reshape(S, 2).float()
    Jf = J.float()
    A = D.float() - (Jf @ pf[None, :, :, None])[..., 0]                    # (K,S,3):v_j(p) = A_j + J_j p
    Am = A.permute(1, 0, 2).reshape(S, 3 * K)
    Jm = Jf.permute(1, 0, 2, 3).reshape(S, 6 * K)
    a2 = (Am * Am).sum(1)
    b2 = torch.einsum("ksab,ksa->sb", Jf, A)
    q2 = torch.einsum("ksab,ksac->sbc", Jf, Jf).reshape(S, 4)
    q = torch.arange(S, device=D.device) if q_idx is None else q_idx
    outs = []
    for c0 in range(0, q.numel(), chunk):
        qi = q[c0:c0 + chunk]
        n, pq = qi.numel(), pf[qi]
        w = identity_weights(e[qi], e)
        vv = a2[None] + 2 * pq @ b2.T + (pq[:, :, None] * pq[:, None, :]).reshape(n, 4) @ q2.T

        def wmean(u):
            mA, mJ = (u @ Am).view(n, K, 3), (u @ Jm).view(n, K, 3, 2)
            return (mA + (mJ @ pq[:, None, :, None])[..., 0]) / u.sum(1).clamp_min(1e-30)[:, None, None]
        m = wmean(w)
        for _ in range(iters):
            mf, mp = m.reshape(n, 3 * K), (m[..., None] * pq[:, None, None, :]).reshape(n, 6 * K)
            d2 = vv - 2 * (mf @ Am.T + mp @ Jm.T) + (mf * mf).sum(1, keepdim=True)
            m = wmean(w / (d2.clamp_min(0.0) + eps * eps).sqrt())
        outs.append(m.permute(1, 0, 2))
    return torch.cat(outs, 1)


def grouping_kl(e_q: torch.Tensor, e_k: torch.Tensor, g_q: torch.Tensor, g_k: torch.Tensor) -> torch.Tensor:
    """Grouping loss KL(u_c || w_c) = -log N_g - (1/N_g) sum_{j in g} log w_cj >= 0.

    It is 0 exactly when the grouping weights of cell c are uniform over its ground-truth group.
    e_q (Q,d), e_k (S,d), g_q (Q,), g_k (S,) ground-truth group ids (from 0) -> (Q,). fp32.
    """
    e_q, e_k = e_q.float(), e_k.float()
    lw = torch.log_softmax(2.0 * e_q @ e_k.T - (e_k * e_k).sum(-1)[None], dim=-1)            # (Q,S) log w
    oh = torch.nn.functional.one_hot(g_k, int(g_k.max()) + 1).to(lw.dtype)                      # (S,G)
    ng = oh.sum(0)
    return -torch.log(ng[g_q]) - (lw @ oh).gather(1, g_q[:, None])[:, 0] / ng[g_q]
