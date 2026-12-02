# Quiz: robotics fundamentals (GDM "robotics quiz", Wandercraft, Dyna)

Reported topic list (Google DeepMind robotics RE): "kinematics, filtering, control, sensors, simulation, RL, IL,
safety". Wandercraft: three 1-hour "programming and robotics" technicals. "Deep learning without robotics" is the
most cited red flag for robot-learning roles. 30–60 seconds each, out loud.

## A. Kinematics and dynamics


1. Jacobian transpose: what does Jᵀ map?
<details><summary>Answer</summary>End-effector wrench to joint torques: τ = Jᵀ F (statics). Basis of operational-space and
impedance control.</details>


2. Redundancy and null-space motion.
<details><summary>Answer</summary>With more joints than task DoF, q̇ = J⁺ẋ + (I − J⁺J) q̇₀ moves joints without moving the end
effector (avoid limits, obstacles).</details>

3. DH parameters: what are they?
<details><summary>Answer</summary>Four numbers per joint (a, α, d, θ) describing successive frames; a compact FK convention.
Modern tools often use URDF with arbitrary transforms instead.</details>

4. What is a URDF and what does it contain?
<details><summary>Answer</summary>XML robot description: links (inertia, geometry), joints (type, axis, limits), transforms.
Used by sim, IK, visualisation.</details>

5. Workspace vs configuration space.
<details><summary>Answer</summary>Workspace: reachable end-effector poses. C-space: the joint-angle space; obstacles become
complex C-space regions where planning happens.</details>

6. Equation of motion of a manipulator.
<details><summary>Answer</summary>M(q)q̈ + C(q, q̇)q̇ + g(q) = τ (+ friction, contact forces).</details>

7. Gravity compensation.
<details><summary>Answer</summary>Add τ = g(q) so the arm "floats"; controllers then only handle motion errors.</details>

8. Forward vs inverse dynamics.
<details><summary>Answer</summary>Forward: torques → accelerations (simulation). Inverse: desired accelerations → torques
(control, computed-torque).</details>

9. Degrees of freedom: SO-101, a 6-DoF, a 7-DoF arm.
<details><summary>Answer</summary>SO-101: 5 joints + gripper (cannot reach arbitrary 6-D poses). 6 DoF: full pose, finite IK
solutions. 7: redundancy for obstacle / limit / singularity avoidance.</details>

## B. Control

10. Integral windup and two fixes.
<details><summary>Answer</summary>The integral grows while the actuator saturates, then overshoots. Clamp the integral,
conditional integration, back-calculation.</details>

11. Position vs velocity vs torque control.
<details><summary>Answer</summary>Position: stiff, simple (hobby servos, many learned policies). Velocity: smooth tracking.
Torque: compliance and force control, needs dynamics models or torque sensing.</details>

12. Impedance vs admittance control.
<details><summary>Answer</summary>Impedance: measure motion, command force (F = K(x* − x) + D(ẋ* − ẋ)): needs torque control.
Admittance: measure force, command motion: suits stiff position-controlled robots with an F/T sensor.</details>

13. Why compliance matters for learned manipulation.
<details><summary>Answer</summary>Policies are imprecise; compliance turns small position errors into small forces instead of
jams or broken objects. Contact-rich tasks need it.</details>

14. MPC in three sentences.
<details><summary>Answer</summary>At each step, optimise a control sequence over a horizon with a model and constraints, execute
the first action, re-plan. Handles constraints explicitly. Costly online; relies on the model.</details>

15. LQR: what does it give you?
<details><summary>Answer</summary>Optimal linear state feedback u = −Kx for linear dynamics and quadratic cost (Riccati
equation); the building block of iLQR.</details>

16. Stability: what does it mean for a control loop, and a quick test?
<details><summary>Answer</summary>Bounded output for bounded input / converges to the setpoint. Linear: poles in the left half
plane (continuous) or inside the unit circle (discrete).</details>

17. Feedforward vs feedback.
<details><summary>Answer</summary>Feedforward uses a model to predict the needed command (gravity, trajectory); feedback corrects
the residual error. Good systems use both.</details>

18. Control rates: policy, joint controller, cameras.
<details><summary>Answer</summary>Policy 5–50 Hz (chunks), motor/joint loops 100 Hz–1 kHz+, cameras 30–60 fps. Chunks bridge the
gap (E31).</details>

19. Trajectory interpolation between waypoints: options.
<details><summary>Answer</summary>Linear (velocity jumps), cubic/quintic splines (continuous velocity/acceleration), minimum-jerk;
in orientation use slerp.</details>

## C. Estimation and sensors


20. Complementary filter for IMU orientation.
<details><summary>Answer</summary>High-pass the integrated gyro (accurate short-term, drifts) and low-pass the accelerometer
gravity direction (noisy, unbiased).</details>

21. Sensors on a manipulator and failure modes.
<details><summary>Answer</summary>Encoders (offset after reboot, backlash), cameras (blur, exposure, latency, occlusion), depth
(shiny/transparent surfaces), F/T (drift, temperature), IMU (bias drift), tactile (wear).</details>

22. Rolling vs global shutter: why care on a moving arm?
<details><summary>Answer</summary>Rolling shutter exposes rows at different times → skewed images during motion; wrist cameras
prefer global shutter.</details>

23. Stereo vs structured light vs ToF depth.
<details><summary>Answer</summary>Stereo: passive, needs texture, works outdoors. Structured light: precise at short range, sun
kills it. ToF: fast, multipath and dark/shiny errors.</details>



24. Time synchronisation across sensors: why and how.
<details><summary>Answer</summary>A 30 ms offset between camera and joints = wrong labels for fast motions. Timestamp at capture
on the device, sync clocks (PTP), estimate offsets from a shared motion (E12).</details>

25. Odometry drift and loop closure.
<details><summary>Answer</summary>Integrated motion errors grow without bound; SLAM corrects them when revisiting a known place
(loop closure) via pose-graph optimisation.</details>

## D. Rotations and frames


26. Frames you must track in a manipulation cell.
<details><summary>Answer</summary>World/base, cameras, end effector/TCP, objects, table. Write the direction (T_a_b) and units:
most real bugs are frame or unit mismatches.</details>

27. Averaging two orientations.
<details><summary>Answer</summary>Not componentwise Euler. Slerp for two; for many, align quaternion signs and take the top
eigenvector of Σ q qᵀ.</details>

## E. Motion planning
28. Sampling-based planners: RRT vs PRM.
<details><summary>Answer</summary>RRT grows a tree from the start (single query, fast); PRM builds a reusable roadmap (multi-query).
RRT* is asymptotically optimal.</details>

29. Collision checking: why is it the bottleneck, and how to speed it up?
<details><summary>Answer</summary>Called thousands of times per plan. Simplified geometry (capsules, convex hulls), bounding-volume
hierarchies, signed distance fields, GPU batching.</details>

30. Trajectory optimisation vs sampling planners.
<details><summary>Answer</summary>Optimisation (CHOMP, TrajOpt): smooth, local minima, needs gradients. Sampling: global, rough
paths needing smoothing.</details>

31. Where do classical planners still beat learned policies?
<details><summary>Answer</summary>Collision-free reaching in known geometry, precise repeatable motions, guarantees. Learned
policies win on contact-rich, perception-heavy, deformable tasks.</details>

## F. Simulation and sim-to-real
32. What transfers badly from sim to real?
<details><summary>Answer</summary>Contact and friction, deformables, actuator dynamics (delay, backlash, saturation), rendering,
sensor noise and latency.</details>

33. Domain randomisation vs system identification.
<details><summary>Answer</summary>Randomise parameters so reality is one sample; vs measure real parameters and match them. Usually
both: identify what you can, randomise the rest.</details>

34. Measuring the sim-to-real gap.
<details><summary>Answer</summary>Same policy, matched initial conditions, paired success in sim vs real, stage funnels, rank
correlation of checkpoints across sim and real.</details>

35. Physics time step and substeps: why do they matter?
<details><summary>Answer</summary>Too large a step → penetration, energy blow-up, jitter in contact; control at 50 Hz with many
physics substeps per control step.</details>

36. MuJoCo vs Isaac (GPU) simulation: when each?
<details><summary>Answer</summary>MuJoCo: accurate, fast on CPU, great for control research. GPU sims (Isaac, MJX, Genesis):
thousands of parallel envs for RL at scale, with rendering.</details>

37. Real-to-sim: why build a digital twin of your cell?
<details><summary>Answer</summary>Cheap, reproducible evaluation and data; useful only after validating that sim rankings match
real rankings.</details>

## G. Hardware and teleoperation
38. Teleoperation options and their data quality.
<details><summary>Answer</summary>Leader-follower arms (cheap, intuitive, joint space, no force feedback), VR (end-effector,
needs IK), spacemouse (precise, slow), gloves/exoskeletons (dexterous). Issues: pauses, inconsistent strategies, fatigue.</details>

39. Leader-follower teleop: what can go wrong in the recorded data?
<details><summary>Answer</summary>Leader/follower calibration offsets, follower lag under load (commanded ≠ measured), gripper
mismatch, dropped frames, operator idle at the start.</details>

40. Backlash and compliance in cheap servos: effect on learning.
<details><summary>Answer</summary>Commanded ≠ achieved, load-dependent; close the loop through vision/state; log commanded and
measured; check action→state lag (E11).</details>

41. Gripper types and trade-offs.
<details><summary>Answer</summary>Parallel jaw: robust, limited. Suction: flat/boxes, fails on porous. Soft/fin-ray: forgiving.
Dexterous hands: capable, hard to control, data-hungry.</details>

42. Why do humanoids need whole-body control rather than per-limb control?
<details><summary>Answer</summary>Arm motion shifts the centre of mass and contact forces; balance, contacts and task must be
optimised together (QP-based WBC) with the learned policy giving targets.</details>

43. Zero-moment point / capture point in one line each.
<details><summary>Answer</summary>ZMP: point on the ground where the net moment of contact forces is zero; must stay in the support
polygon for static-ish balance. Capture point: where to step to come to a stop (linear inverted pendulum).</details>

## H. Safety and operations
44. Safety layers around a learned policy.
<details><summary>Answer</summary>Joint/velocity/acceleration limits, workspace bounds, collision checks, watchdogs on stale data,
NaN guards, torque limits, e-stop latch requiring a human reset, anomaly monitors.</details>

45. What should happen when the policy process crashes mid-motion?
<details><summary>Answer</summary>The low-level controller detects missing commands (watchdog) and holds or brakes safely;
never keep replaying the last velocity command.</details>

46. Why do you clamp actions even if the model was trained on valid data?
<details><summary>Answer</summary>Out-of-distribution inputs and generative sampling produce out-of-range actions; normalisation
bugs too. Clamp and rate-limit, and log every clamp event.</details>

47. A policy works 9/10 in your lab and fails elsewhere: list causes.
<details><summary>Answer</summary>Lighting, background, camera pose, object instances, table height, calibration offsets, latency
differences; and 9/10 has a Wilson interval down to ~0.6.</details>

48. Collaborative robot standards in one line.
<details><summary>Answer</summary>ISO 10218 (industrial robot safety) and ISO/TS 15066 (power and force limits for human contact).</details>

## I. IL and RL from the robotics side


49. Why are resets the hidden cost of real-world RL and evaluation?
<details><summary>Answer</summary>Each trial needs the scene restored; manual resets dominate robot time. Self-resetting tasks,
reset policies, or forward-backward task pairs (your "un-tidy" loop).</details>
