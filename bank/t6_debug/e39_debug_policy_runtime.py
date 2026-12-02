"""E39 (debug): the on-robot policy wrapper, 5 planted one-line bugs. These are the bugs that make a policy that
was fine in training jerk or freeze on the real arm.

Reported seed list (research report): "unnormalized actions"; deployment questions at PI / Uma fleet roles.
Budget: 25 min. Fix each line and add `# BUG: ...`.
"""
from collections import deque

import torch


class PolicyRuntime:
    """model(images (1, n_obs, 3, H, W) float in [0, 1], states (1, n_obs, S) normalised) -> (1, A) normalised action."""

    def __init__(self, model, state_mean, state_std, act_mean, act_std, act_low, act_high, n_obs: int = 2):
        self.model = model
        self.state_mean, self.state_std = state_mean, state_std
        self.act_mean, self.act_std = act_mean, act_std
        self.low, self.high = act_low, act_high
        self.hist = deque(maxlen=n_obs)

    @staticmethod
    def preprocess_image(img_hwc_uint8):
        x = torch.as_tensor(img_hwc_uint8).float() / 255.0  #@bug x = torch.as_tensor(img_hwc_uint8).float()
        return x.permute(2, 0, 1)  #@bug return x.reshape(x.shape[2], x.shape[0], x.shape[1])

    @torch.no_grad()
    def act(self, img_hwc_uint8, state):
        self.model.eval()
        frame = (self.preprocess_image(img_hwc_uint8), (torch.as_tensor(state) - self.state_mean) / self.state_std)
        self.hist.append(frame)
        while len(self.hist) < self.hist.maxlen:
            self.hist.appendleft(self.hist[0])  # pad at episode start by repeating the oldest frame
        frames = list(self.hist)  #@bug frames = list(self.hist)[::-1]
        imgs = torch.stack([f[0] for f in frames])[None]
        states = torch.stack([f[1] for f in frames])[None]
        a = self.model(imgs, states)[0]
        a = a * self.act_std + self.act_mean  #@bug <deleted>
        return a.clamp(self.low, self.high)  #@bug return a
