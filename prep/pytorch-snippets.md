# PyTorch snippets you see everywhere

The 20% of PyTorch that shows up in 80% of robot-learning code: LeRobot, policy repos, interview exercises, and the
code agents write for you. Study it next to the [cheat sheet](research-engineer-chat-prep.md). Every block runs
(`python scripts/check_snippets.py`).

How to study: cover the code, read the comment, write the line yourself, say the shapes out loud. The **Gotcha**
lines are what interviewers ask and what agents get wrong.

It is a vocabulary list, not a solution key: the exercises assemble these pieces, and you still write them yourself.
**Spoiler warning:** sections 6 and 9 and the final checklist name the bugs planted in E04 and E18. Do those two
exercises first, or read those parts after.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

B, T, D, H = 4, 10, 32, 4   # batch, time (sequence), model dim, heads
```

---

## 1. Shapes

```python
x = torch.randn(B, T, D)                     # (B, T, D) float32
x.shape, x.dtype, x.device                   # always check these three first

y = x.view(B, T, H, D // H)                  # (B, T, H, Dh) no copy; needs contiguous memory
y = y.transpose(1, 2)                        # (B, H, T, Dh) a view, now NON-contiguous
z = y.reshape(B, H * T, D // H)              # reshape copies if needed; view would fail here
z = y.contiguous().view(B, H * T, D // H)    # same thing, explicit

x[:, None]                                   # (B, 1, T, D)  == x.unsqueeze(1)
x.mean(dim=1, keepdim=True)                  # (B, 1, D)  keepdim keeps it broadcastable
x.flatten(0, 1)                              # (B*T, D)   merge batch and time for a per-step MLP
x.unflatten(0, (2, B // 2))                  # (2, B/2, T, D)

torch.cat([x, x], dim=-1)                    # (B, T, 2D)  join along an EXISTING dim
torch.stack([x, x], dim=1)                   # (B, 2, T, D) create a NEW dim
a, b = x.chunk(2, dim=-1)                    # two (B, T, D/2)

img = torch.randn(B, 3, 1, 1)
img.expand(B, 3, 8, 8)                       # no memory copy (stride 0): read-only
img.repeat(1, 1, 8, 8)                       # real copy
```
**Gotcha:** `view` after `transpose`/`permute` raises; `reshape` silently copies. `x.view(B, -1)` on (B, T, D) mixes
nothing, but `x.transpose(1, 2).reshape(B, -1)` orders the values differently: shapes alike, data not.

## 2. Broadcasting, reductions, indexing

```python
w = torch.randn(D)
x * w                                        # (B, T, D) * (D,) -> aligns from the RIGHT
x - x.mean(dim=-1, keepdim=True)             # centre each vector
x.std(dim=0, unbiased=False)                 # (T, D)

logits = torch.randn(B, 10)
probs = logits.softmax(dim=-1)               # ALWAYS name the dim
logp = logits.log_softmax(dim=-1)            # stable; never log(softmax(x))
torch.logsumexp(logits, dim=-1)              # stable log of a sum of exps
logits.argmax(dim=-1)                        # (B,) long
vals, idx = logits.topk(3, dim=-1)           # (B, 3), (B, 3)

target = torch.randint(0, 10, (B,))
logp.gather(1, target[:, None]).squeeze(1)   # (B,) the log-prob of each row's target
logits[torch.arange(B), target]              # same with advanced indexing

mask = logits > 0                            # bool (B, 10)
logits[mask]                                 # 1-D: the selected values (shape is lost)
torch.where(mask, logits, torch.zeros_like(logits))   # keeps the shape
logits.clamp(-1, 1)
```
**Gotcha:** `(B,) - (B, 1)` broadcasts to `(B, B)` with no error. Classic in a loss: `pred.squeeze()` vs
`target` of shape (B, 1).

## 3. einsum and matmul

```python
q = k = v = torch.randn(B, H, T, D // H)
scores = q @ k.transpose(-2, -1) / math.sqrt(D // H)          # (B, H, T, T)
scores2 = torch.einsum("bhtd,bhsd->bhts", q, k) / math.sqrt(D // H)
assert torch.allclose(scores, scores2, atol=1e-5)

Wt = torch.randn(D, 2 * D)
torch.einsum("btd,de->bte", x, Wt)           # == x @ Wt   (B, T, 2D)
```
**Gotcha:** `@` batches over all leading dims; `torch.mm` only takes 2-D; `*` is element-wise.

## 4. Masks

```python
causal = torch.ones(T, T, dtype=torch.bool).triu(1)          # True ABOVE the diagonal = the future
scores = scores.masked_fill(causal, float("-inf"))           # (B, H, T, T)
attn = scores.softmax(dim=-1)                                # each row sums to 1 over the past

lengths = torch.tensor([10, 7, 5, 3])
pad = torch.arange(T)[None, :] >= lengths[:, None]           # (B, T) True = padding
scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))   # (B, 1, 1, T): mask KEYS
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)       # fused version, (B, H, T, Dh)

per_step = torch.randn(B, T)                                 # e.g. a per-step loss
valid = (~pad).float()
masked_mean = (per_step * valid).sum() / valid.sum()         # mean over REAL steps only
```
**Gotcha:** a row that is fully masked gives softmax of all `-inf` = NaN. `masked_fill` is not in place;
`masked_fill_` is. In SDPA, a bool `attn_mask` means True = KEEP (the opposite of `masked_fill`).

## 5. nn.Module

```python
class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))
        self.blocks = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])   # a plain list = NOT registered
        self.register_buffer("mean", torch.zeros(d_in))      # moves with .to(), saved, NOT trained
        self.register_buffer("std", torch.ones(d_in))

    def forward(self, x):                                    # (..., d_in) -> (..., d_out)
        return self.net((x - self.mean) / self.std)

m = MLP(D, 7)
sum(p.numel() for p in m.parameters() if p.requires_grad)    # parameter count
for p in m.net[0].parameters():
    p.requires_grad_(False)                                  # freeze a part (e.g. a pretrained encoder)
nn.init.zeros_(m.net[-1].bias)
m.to("cpu")                                                  # device = "cuda" if torch.cuda.is_available() else "cpu"
```
**Gotcha:** normalisation stats kept as plain attributes are not saved in the checkpoint and do not move to GPU:
use buffers. `nn.ModuleList`, not a Python list, or the optimiser never sees those weights.

## 6. The training loop (memorise this one)

```python
model = MLP(D, 7)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
steps = 100
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps)
xs, ys = torch.randn(64, D), torch.randn(64, 7)

for step in range(steps):
    model.train()                                            # dropout / batchnorm in training mode
    pred = model(xs)                                         # (64, 7)
    loss = F.mse_loss(pred, ys)
    opt.zero_grad(set_to_none=True)                          # 1. clear old grads
    loss.backward()                                          # 2. compute grads
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 3. clip (returns the norm: log it)
    opt.step()                                               # 4. update
    sched.step()                                             # 5. scheduler AFTER opt.step()

model.eval()                                                 # changes layer behaviour
with torch.no_grad():                                        # stops graph building; does NOT change layers
    val = F.mse_loss(model(xs), ys).item()                   # .item() -> Python float, no graph kept
```
Gradient accumulation (bigger batch than fits in memory):
```python
accum = 4
opt.zero_grad(set_to_none=True)
for i, (xb, yb) in enumerate(zip(xs.split(16), ys.split(16))):
    loss = F.mse_loss(model(xb), yb) / accum                 # divide, or the effective lr is 4x
    loss.backward()                                          # grads ADD UP across calls
    if (i + 1) % accum == 0:
        opt.step()
        opt.zero_grad(set_to_none=True)
```
**Gotcha:** `eval()` and `no_grad()` do different jobs; you need both. Appending `loss` (not `loss.item()`) to a
list keeps every graph alive: memory grows each step.

## 7. Losses

```python
C = 10
logits, target = torch.randn(B, T, C), torch.randint(0, C, (B, T))
F.cross_entropy(logits.reshape(-1, C), target.reshape(-1))       # takes LOGITS and long class ids
F.cross_entropy(logits.transpose(1, 2), target)                  # or (B, C, T): classes in dim 1
target[:, -2:] = -100
F.cross_entropy(logits.reshape(-1, C), target.reshape(-1), ignore_index=-100, label_smoothing=0.1)

F.binary_cross_entropy_with_logits(torch.randn(B), torch.rand(B).round())   # takes logits, not sigmoid
F.mse_loss(torch.randn(B, 7), torch.randn(B, 7))
F.smooth_l1_loss(torch.randn(B, 7), torch.randn(B, 7))           # Huber: robust to outlier actions
F.l1_loss(torch.randn(B, 7), torch.randn(B, 7))                  # ACT uses L1 on actions
```
**Gotcha:** passing probabilities into `cross_entropy` (softmax twice) trains, just badly. Step-0 loss of a
C-class classifier should be about `ln(C)`; if it is not, something is wrong before training starts.

## 8. Data

```python
from torch.utils.data import DataLoader, Dataset

class Windows(Dataset):
    def __init__(self, obs, act, horizon):                   # obs (N, S), act (N, A)
        self.obs, self.act, self.h = obs, act, horizon

    def __len__(self):
        return len(self.obs) - self.h + 1

    def __getitem__(self, i):                                # one sample, no batch dim
        return self.obs[i], self.act[i : i + self.h]         # (S,), (h, A)

ds = Windows(torch.randn(100, 6), torch.randn(100, 6), horizon=8)
g = torch.Generator().manual_seed(0)
dl = DataLoader(ds, batch_size=16, shuffle=True, drop_last=True, generator=g)   # + num_workers, pin_memory on GPU
obs_b, act_b = next(iter(dl))                                # (16, 6), (16, 8, 6): default collate stacks

ep = torch.randint(0, 20, (100,))                            # episode id of every frame
val_eps = torch.randperm(20, generator=g)[:4]
val = torch.isin(ep, val_eps)                                # split by EPISODE, never by frame
```
**Gotcha:** a random frame split leaks: neighbouring frames of one episode land in train and val, and val loss lies.
A window must not cross an episode boundary.

## 9. Robot I/O: images, normalisation, chunks

```python
frame = torch.randint(0, 256, (480, 640, 3), dtype=torch.uint8)   # camera: HWC uint8
img = frame.permute(2, 0, 1).float() / 255.0                 # CHW float in [0, 1]
img = F.interpolate(img[None], size=(224, 224), mode="bilinear", align_corners=False)   # (1, 3, 224, 224)
imagenet_mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
imagenet_std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
img = (img - imagenet_mean) / imagenet_std                   # only if the backbone was trained that way

acts = torch.randn(1000, 6) * 30 + 90                        # dataset actions in degrees
a_mean, a_std = acts.mean(0), acts.std(0) + 1e-6             # stats from the TRAIN split only
a_norm = (acts - a_mean) / a_std                             # what the model learns
a_robot = a_norm * a_std + a_mean                            # what the robot needs: un-normalise
a_robot = a_robot.clamp(0.0, 180.0)                          # joint limits, last line before the motors

windows = acts.unfold(0, 8, 1)                               # (993, 6, 8) sliding windows of 8 steps
windows = windows.permute(0, 2, 1)                           # (993, 8, 6): (N, horizon, A)
```
**Gotcha:** `frame.reshape(3, 480, 640)` has the right shape and scrambled pixels. Forgetting to un-normalise gives
an arm that moves slowly near the middle of its range. `std + eps` or a constant joint divides by zero.

## 10. Speed, precision, timing

```python
@torch.inference_mode()                                      # stronger no_grad for deployment
def act(model, x):
    return model(x)

dev = "cuda" if torch.cuda.is_available() else "cpu"
with torch.autocast(device_type=dev, dtype=torch.bfloat16):  # bf16: no GradScaler needed (fp16 needs one)
    out = model(xs)

import time
if dev == "cuda":
    torch.cuda.synchronize()                                 # GPU calls are async: sync before reading the clock
t0 = time.perf_counter()
act(model, xs)
if dev == "cuda":
    torch.cuda.synchronize()
ms = (time.perf_counter() - t0) * 1e3
# compiled = torch.compile(model)   # first calls are slow (compilation): warm up before you time anything
```
**Gotcha:** latency without warm-up and synchronisation is fiction. Report p50 and p99 over many calls, not one.

## 11. Checkpoints

```python
ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
        "step": steps, "config": {"hidden": 256}}
torch.save(ckpt, "/tmp/ckpt.pt")

state = torch.load("/tmp/ckpt.pt", map_location="cpu", weights_only=False)
res = model.load_state_dict(state["model"], strict=False)
assert not res.missing_keys and not res.unexpected_keys, res   # or simply strict=True
opt.load_state_dict(state["opt"])
```
**Gotcha:** `strict=False` with a key remap can load nothing and raise nothing: the model runs on random weights and
only the results are wrong. Saving the model without the optimiser makes a resumed run restart Adam's moments.

## 12. Reproducibility and debugging

```python
torch.manual_seed(0)                                         # + random.seed, np.random.seed in real runs
g = torch.Generator().manual_seed(0)                         # local stream: tests stop depending on call order
torch.randn(3, generator=g)

assert x.shape == (B, T, D), x.shape                         # shape asserts at module boundaries
assert torch.isfinite(loss).all()
leaf = torch.randn(3, requires_grad=True)
(leaf * 2).sum().backward()
leaf.grad                                                    # None after backward = not connected to the loss
y = leaf.detach()                                            # cut the graph (targets, logging, EMA teachers)
# torch.autograd.set_detect_anomaly(True)                    # finds the op that made the NaN (slow; debug only)
```
First moves when a model does not learn: overfit ONE batch to ~0 loss; check step-0 loss against its theoretical
value; log the grad norm; print one input exactly as the model sees it.

---

## Checklist: reading code an agent wrote

1. Every `softmax` / `mean` / `sum` names the right `dim`.
2. Shapes: no accidental `(B,)` vs `(B, 1)` broadcast; `view` after `permute` is a `reshape` on purpose.
3. `zero_grad` once per update; with accumulation, loss divided by the number of steps.
4. `model.eval()` and `no_grad` / `inference_mode` for validation and deployment; `model.train()` back after.
5. Losses get what they expect: logits into `cross_entropy` and `*_with_logits`, long targets.
6. Split by episode; normalisation stats from the train split; the same stats saved and used at inference.
7. Actions un-normalised and clamped before the robot; images in the layout and range the backbone expects.
8. Checkpoint loads report missing and unexpected keys.
9. Timing synchronises the GPU and warms up.
10. Random seeds or generators set where a test or comparison depends on them.
