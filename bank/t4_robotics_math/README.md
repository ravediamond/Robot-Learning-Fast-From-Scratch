# Tier 4: robotics math (part of the 25% robot tier)

Why: the Google DeepMind robotics loop has a dedicated **robotics quiz** ("kinematics, filtering, control,
sensors, simulation, RL, IL, safety"); Wandercraft runs three 1-hour "programming and robotics" technicals. A
deep-learning-only profile is the most cited red flag for robot-learning roles. Know these in code AND out loud.

Run: `uv run pytest bank/t4_robotics_math -k e26`

---

### E26 · Quaternions, matrices, slerp, 6D rotations · 35 min
**Stuck?** Hamilton product formula; rotate v by q · (0, v) · q*. Matrix → quaternion: pick the largest of
(trace, R00, R11, R22) to avoid dividing by ~0 (180° rotations). Slerp: flip q1 if the dot is negative.
6D: Gram-Schmidt on two columns, third = cross product.

**Follow-ups:** 1. q and −q? 2. Why do networks predict 6D and not quaternions or Euler angles? 3. Gimbal lock?
<details><summary>Answers</summary>

1. Same rotation (double cover); average or compare quaternions only after aligning signs.
2. Every 3-4 dim representation of SO(3) is discontinuous somewhere (Zhou et al. 2019); 6D → Gram-Schmidt is
   continuous, so regression is easier.
3. With Euler angles, when the middle angle is ±90° two axes align and one degree of freedom is lost.
</details>

---

### E27 · SE(3) transforms and the pinhole camera · 25 min
**Stuck?** T⁻¹ = (Rᵀ, −Rᵀt). Project: uvw = K p, uv = uvw[:2]/uvw[2]. Back-project with depth z (not range).
T_world_cam is the camera pose: world → camera uses its inverse.

**Follow-ups:** 1. Intrinsics vs extrinsics? 2. Hand-eye calibration in one sentence. 3. Wrist vs fixed camera
for a policy?
<details><summary>Answers</summary>

1. Intrinsics K (focal lengths, principal point, distortion): the camera itself. Extrinsics T: where it is.
2. Find the fixed transform between the gripper and a camera on it (or the base and a fixed camera) from many
   pose pairs: solve AX = XB.
3. Wrist: great for fine grasping, sees little context, moves with the arm. Fixed: global context, occlusions by
   the arm. Most strong policies use both (GDM's "if you can only choose one camera" follow-up is about this trade).
</details>

---

### E28 · Planar arm: FK, Jacobian, damped least-squares IK · 30 min
**Stuck?** Joint i's column of the position Jacobian = ẑ × (p_ee − p_i) = (−r_y, r_x). DLS:
dq = Jᵀ(JJᵀ + λ²I)⁻¹ e, error clamped per step. The test shows why λ matters near the stretched-out singularity.

**Follow-ups:** 1. Why is IK harder than FK? 2. What is a singularity, physically? 3. SO-101 policies act in
joint space: why, and when would you use end-effector space?
<details><summary>Answers</summary>

1. FK is a unique closed form; IK can have 0, several or infinitely many solutions and needs iteration and limits.
2. The Jacobian loses rank: some end-effector velocity needs infinite joint velocity (fully stretched arm).
3. Joint space matches the teleop data (leader-follower records joints) and avoids IK; end-effector space
   transfers better across embodiments and to human video.
</details>

---

### E29 · Kalman filter, constant velocity · 25 min
**Stuck?** Predict: x = F x, P = F P Fᵀ + Q. Update: y = z − Hx, S = H P Hᵀ + R, K = P Hᵀ / S, x += K y,
Joseph: P = (I − KH) P (I − KH)ᵀ + K R Kᵀ.

**Follow-ups:** 1. What do Q and R mean, and what happens if you raise Q? 2. Non-linear system? 3. Where in a
robot-learning stack?
<details><summary>Answers</summary>

1. Q: trust in the motion model; R: sensor noise. Bigger Q → trusts measurements more, noisier but more responsive.
2. EKF (linearise with Jacobians) or UKF (sigma points); particle filters for multimodal beliefs.
3. State estimation (mobile base odometry + IMU), object tracking for grasping, smoothing noisy joint readings,
   latency compensation.
</details>

---

### E30 · PID with anti-windup, derivative on measurement, delay · 25 min
**Stuck?** Anti-windup: skip integration on steps that saturate in the direction of the error. Derivative of the
measurement, negated, so a setpoint jump gives no spike.

**Follow-ups:** 1. Each term's role in one line each. 2. Why does delay cause overshoot? 3. What does the
SO-101's servo do with your policy's actions?
<details><summary>Answers</summary>

1. P: react to the current error; I: remove steady-state error; D: damp (react to the rate of change).
2. The controller keeps pushing on stale information; phase lag → overshoot → oscillation.
3. The policy outputs position targets; each Feetech servo runs its own internal position (PID-type) loop at a
   much higher rate. Your policy sets the setpoint, not the torque.
</details>

---

### E31 · Slow VLA on a fast control loop: delay, async chunks, starvation · 30 min
**Stuck?** d = ⌈latency × hz⌉. A chunk planned at step s arrives at s + d → start at row d. Budget: trigger after
k actions with k + d ≤ chunk_len − r0, r0 = d for every chunk after the first.

**Follow-ups:** 1. 300 ms VLA, 30 Hz control, chunk 50: plan it. 2. Synchronous vs asynchronous inference?
3. What causes jerks at chunk boundaries and how does RTC fix them?
<details><summary>Answers</summary>

1. d = 9 steps; trigger after at most 50 − 9 − 9 = 32 actions in steady state; trigger earlier (e.g. 25) for
   margin against latency jitter (use p99 latency, not the mean).
2. Sync: the robot stops while the model thinks (pauses every chunk). Async: inference overlaps execution;
   needs the delay-aware switch above.
3. The new chunk disagrees with the old one at the switch (another mode, or drift). RTC freezes the actions that
   will execute during inference and inpaints the rest consistently (guided denoising); blending is the cheap version.
</details>
