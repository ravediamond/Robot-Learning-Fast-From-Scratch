"""E16: GAE and the PPO clipped objective.

Reported loosely: 1X RL research engineer ("design question on reinforcement learning"); GDM robotics quiz lists
RL. Lower priority for a data / eval angle. Budget: 20 min.
"""
import torch


def compute_gae(rewards, values, dones, last_value: float, gamma: float = 0.99, lam: float = 0.95):
    """rewards, values, dones: (T,). dones[t] = 1 if the episode ended after step t (no bootstrap through it).
    last_value: V(s_T) for the step after the buffer. Returns (advantages (T,), returns = advantages + values)."""
    # >>> SOLUTION
    T = len(rewards)
    adv = torch.zeros(T)
    gae, next_v = 0.0, last_value
    for t in reversed(range(T)):
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
        next_v = values[t]
    return adv, adv + values
    # <<< SOLUTION


def ppo_clip_loss(logp_new, logp_old, adv, clip: float = 0.2):
    """-mean(min(r A, clip(r, 1 - eps, 1 + eps) A)), r = exp(logp_new - logp_old). Also returns the clip fraction."""
    # >>> SOLUTION
    ratio = (logp_new - logp_old).exp()
    unclipped = ratio * adv
    clipped = ratio.clamp(1 - clip, 1 + clip) * adv
    frac = ((ratio - 1).abs() > clip).float().mean()
    return -torch.min(unclipped, clipped).mean(), frac
    # <<< SOLUTION
