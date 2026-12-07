# abx_amr_simulator recheck: full paper, repository docs, configs and environment source

- Access date for every entry: 2026-12-05. Gatherer: lit-scout. This is a narrow pass on one item.
- It follows up the abx_amr_simulator entry in inbox/2026-12-05-realism-and-entropy-lit.md.
- Nothing was cloned or executed. Every file was read as text through raw GitHub fetches.
- Repository tree at HEAD on the access date: tree SHA 2f580c0bd9bb501b8a83629ea3d0428e229b5f12, from https://api.github.com/repos/jl56923/abx_amr_simulator/git/trees/HEAD?recursive=1

## Sources opened

- Paper HTML: https://arxiv.org/html/2603.11369v1. It was read twice. On the second read the fetch reported the document as not truncated, running from the abstract through the references.
- Paper PDF: https://arxiv.org/pdf/2603.11369v1. It was fetched, but its text could not be extracted (compressed streams, and no local PDF renderer). The HTML is the paper text used here.
- ENVIRONMENT_SPEC.md: both https://raw.githubusercontent.com/jl56923/abx_amr_simulator/main/ENVIRONMENT_SPEC.md and .../main/docs/ENVIRONMENT_SPEC.md returned HTTP 404.
  - The README still links docs/ENVIRONMENT_SPEC.md, and the CHANGELOG mentions edits to it on 30 Jan 2026.
  - It is absent from the current tree.
- Repository files, each under https://raw.githubusercontent.com/jl56923/abx_amr_simulator/ :
  - main/README.md
  - HEAD/LICENSE
  - HEAD/docs/api_reference/amr_dynamics_abc.md
  - HEAD/docs/api_reference/environments.md
  - HEAD/docs/CHANGELOG.md
  - HEAD/src/abx_amr_simulator/core/leaky_balloon.py
  - HEAD/src/abx_amr_simulator/core/abx_amr_env.py
  - HEAD/src/abx_amr_simulator/core/reward_calculator.py
  - HEAD/src/abx_amr_simulator/configs/defaults/environment/default.yaml
  - HEAD/src/abx_amr_simulator/configs/defaults/patient_generator/default.yaml
  - HEAD/src/abx_amr_simulator/configs/defaults/reward_calculator/default.yaml
  - HEAD/src/abx_amr_simulator/configs/defaults/agent_algorithm/ppo.yaml
  - HEAD/src/abx_amr_simulator/configs/defaults/agent_algorithm/hrl_ppo.yaml
- Caveat: every fetch passed through a summarising model. The quotes below are the lines it returned as verbatim. A human check of leaky_balloon.py and abx_amr_env.py on GitHub would settle the exact text.

## (1) Resistance update

- The paper gives no update equation. Its only displayed equation is the reward, Eq. (1). The paper's text:
  - "Resistance pressure increases with prescribing frequency and decays over time in the absence of selection pressure."
  - "Observable AMR levels (σa) are derived from latent resistance pressure via a sigmoid function, representing the probability that a new infection at the current time is resistant to a given antibiotic."
  - "Leak Parameter: Governs the rate of resistance decay."
  - "Flatness Parameter: Controls the steepness of resistance emergence."
- Shipped code (src/abx_amr_simulator/core/leaky_balloon.py):
  - Pressure: `self.pressure += doses`, then `self.pressure = max(0.0, self.pressure - self.leak)`
  - Leak check: `if not (0.0 < leak < 1.0): raise ValueError("leak must be in (0, 1)")`
  - Volume: `exponent = -pressure / self.flatness_parameter`; `sigmoid_val = 1 / (1 + math.exp(exponent))`; `normalized_vol = (sigmoid_val - 0.5) * 2  # ranges [0, 1]`; `volume = self.permanent_residual_volume + normalized_vol * (1 - permanent_residual_volume)`
  - Defaults: `leak=0.1, flatness_parameter=1.0, permanent_residual_volume=0.0, initial_amr_level=0.0`
- Documentation (docs/api_reference/amr_dynamics_abc.md, under "Concrete Example 1: Leaky Balloon Model", introduced as "The default AMR dynamics model in this simulator:"):
  - Pressure: `self._pressure += doses` then `self._pressure *= self.leak  # Leak (exponential decay of pressure)`, with `leak: float = 0.95`
  - Volume: `sigmoid_output = 1.0 / (1.0 + np.exp(-self._pressure / self.flatness_parameter))`
- The doc CONTRADICTS the code:
  - The doc has multiplicative (exponential) decay. The code has subtractive, constant-amount decay floored at zero.
  - The default leak differs: 0.95 in the doc against 0.1 in the code.
  - The sigmoid offset differs.
- Answers:
  - Is the decay exponential? Not in the shipped code: it is linear, subtractive and floored. The doc claims exponential decay.
  - Is pressure a window or a recursive filter? A recursive scalar accumulator per antibiotic, with no window and no buffer.
  - What does pressure accumulate? Raw prescription counts per step, not shares.
  - What is the sigmoid applied to? Latent pressure divided by flatness. The code then rescales it so that pressure 0 maps to the residual floor.
  - The update is not r' = r + kappa pi (1 - r) - delta r. There is no reversion term on resistance itself; resistance is a static function of pressure.

## (2) Delay

- Inside the dynamics: none.
  - abx_amr_env.py steps the balloons in the same step() call, using the current prescriptions: `self.amr_balloon_models[abx_name].step(effective_doses[abx_name])`
  - leaky_balloon.py keeps one scalar state and no history of doses.
- On the observation, the delay is an update interval (sample-and-hold), not a fixed lag:
  - `if self.steps_since_amr_update >= self.update_visible_AMR_levels_every_n_timesteps or force_update_for_reset:`
  - The docs describe it as "`update_visible_AMR_levels_every_n_timesteps`: delayed AMR observation frequency."
  - Noise: "`add_noise_to_visible_AMR_levels`: Gaussian noise SD applied to visible AMR."
  - Bias: "`add_bias_to_visible_AMR_levels`: constant additive AMR observation bias (clipped to `[0, 1]`)."
  - In environment/default.yaml the interval is 1, and noise and bias are 0.0.
- Paper: "tools to explore partial observability through noise, bias, and delay in observations". It also mentions "delayed access to resistance information (e.g., infrequently updated antibiograms)".

## (3) Cross-resistance matrix

- Shape: antibiotic by antibiotic. There is no mechanism axis.
- How it enters: it changes the dose input to each antibiotic's balloon, which makes it part of pressure, not of resistance or failure.
- Code: `contribution = prescriber_count * crossresistance_ratio`; `total_doses += contribution`. The matrix is indexed [prescriber][target].
- Docs:
  - "Input format (off-diagonal only)"
  - "Missing matrix defaults to identity (self-only effect)."
  - "Diagonal entries are auto-set to `1.0`."
  - "Ratios must be numeric in `[0, 1]`."
- Paper: "allowing the user to specify how prescribing one antibiotic influences resistance to others."
- Default config: A to B 0.3, B to A 0.1.
- Note: the leaky_balloon.py docstring mentions cross-resistance only as "Doses come from prescriptions within that locale (or via crossresistance)." The amr_dynamics_abc.md "See Also" link, docs/concepts/crossresistance.md, is not in the tree.

## (4) Per drug or per mechanism

- Per antibiotic. Paper: "An array of AMR_LeakyBalloon instances capture the current resistance level for each antibiotic in the simulation." README: "Per-antibiotic dynamics allow cross-resistance and differential decay rates."
- Mechanisms appear in the paper only as related work and future work ("Irreversible changes in resistance mechanisms").
- Treatment success uses only the treated drug's own level: `pS = 1.0 - float(visible_amr_level)`. Failure is not computed from shared mechanisms.

## (5) Observation

- Docs: "Base observation layout: 1. Patient features from `patient_generator.observe(patients)`", followed by visible AMR levels in antibiotic order. An optional "`steps_since_amr_update` scalar if `include_steps_since_amr_update_in_obs=True`" is appended.
- Space: `spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)`
- Past or pending prescribing: not in the observation (read from abx_amr_env.py). There is no pending quantity to show, because the dynamics have no delay.
- Default visible patient attribute: `prob_infected` only.

## (6) Entropy, entropy comparison, mechanism abstraction

- Paper: no occurrence of entropy, SAC or entropy regularisation. PPO appears only as an example of agent hyperparameters.
- Code: abx_amr_env.py contains no mention of entropy.
- Agent configs:
  - ppo.yaml: "ent_coef: 0.0"
  - hrl_ppo.yaml: "ent_coef: 0.02". The HRL manager runs "PPO over option indices", so its entropy bonus is over option (worker) indices.
  - The HRL entropy is a fixed PPO coefficient. It is not compared against any other entropy space.
- CHANGELOG: the word appears only in a script name, "workspace/experiments/shell_scripts/test_set1_incr_entropy.sh". That script was not opened.
- No SAC agent, no entropy-space comparison and no mechanism-class abstraction were found.

## (7) Reward, episode, patients, defaults, sources

- Paper Eq. (1): R_overall(t) = (1-λ)·⟨R̃_individual(t)⟩ + λ·⟨R_community(t)⟩, "where λ∈[0,1] allows users to adjust the weight between individual and community objectives."
- Code (reward_calculator.py):
  - Individual reward, expected form: `pI * pS * pB * RB * vB` plus `pI * (1.0 - pS) * pF * RF * vF`, minus adverse-effect penalties. It is normalised by the largest absolute value and averaged over patients.
  - Community reward: `total_amr = sum(visible_amr_levels.values())`, `return -total_amr`, averaged over antibiotics.
  - The reward is computed from VISIBLE AMR levels.
- Reward defaults disagree between files:

  | Parameter | reward_calculator/default.yaml | reward_calculator.py default_config() |
  |---|---|---|
  | lambda_weight | 0.0 | 0.5 |
  | Clinical benefit reward | 10.0 | 10.0 |
  | Benefit probability | 1.0 | 0.9 |
  | Clinical failure penalty | -10.0 | -5.0 |
  | Failure probability | 1.0 | 0.1 |
  | Adverse effect, A | -2.0, p 0.1 | -2.0, p 0.05 |
  | Adverse effect, B | -3.0, p 0.15 | not listed |

- Episode: `terminated` and `truncated` are both `current_time_step >= max_time_steps`. The constructor default is 1000, and the default yaml sets 500.
- Patients: the paper says "Each patient is characterized by six attributes". In patient_generator/default.yaml all six are constants:
  - prob_infected 0.8
  - four multipliers at 1.0
  - recovery_without_treatment_prob 0.0
- Environment defaults:
  - Antibiotic A: leak 0.2, flatness 50
  - Antibiotic B: leak 0.1, flatness 25
  - initial AMR 0.0
  - 5 patients per step
- Sources: none. No config comment or paper sentence cites a source for any value. The paper does not say whether the values are illustrative or calibrated.

## (8) Licence and use as a shared benchmark

- LICENSE file: "BSD 3-Clause License", copyright 2026, first author.
- README licence line: "[Specify your license here]"
- Paper licence: "arXiv.org perpetual non-exclusive license". It covers the paper only.
- Spaces:
  - Action: `spaces.MultiDiscrete([num_abx + 1] * num_patients_per_time_step)`, one antibiotic or no treatment per patient.
  - Observation: Box(0, 1).
- Configuration hooks: `antibiotics_AMR_dict`, `crossresistance_matrix`, `num_patients_per_time_step`, and `amr_dynamics_instances`. The docs say the last will "inject custom AMR dynamics objects; bypasses fallback leaky-balloon creation".
- No gym.register call or environment ID is documented.
- No frozen seed lists were seen: the reward seed defaults to null, and the paper's example uses seed 42.
- Problems for use as a shared benchmark, all read from the code or docs:
  - terminated=True at the time limit. This turns a time limit into a terminal state for value bootstrapping.
  - The steps-since-update scalar is not clipped to the Box bound.
  - The step() docstring and the code disagree on the no-treatment index.
  - The doc and the code disagree on the leak form.
  - The reward is computed from corrupted visible AMR whenever noise or bias is on.
- The AMRDynamicsBase interface, `step(doses) -> float` per antibiotic, cannot express mechanism-level resistance shared across drugs, or a delayed occupancy, without coupled objects outside the interface.

## Tag

PRE-EMPTS (partial). The tag is unchanged from the earlier pass, and its scope is now pinned.

- What it already does:
  - It is a public, BSD-3, Gymnasium-API antibiotic-prescribing environment.
  - Its per-antibiotic resistance is driven by the agent's own past prescription counts, through a recursive accumulate-and-leak latent pressure.
  - It has a user-set antibiotic-by-antibiotic cross-resistance matrix acting on that pressure.
  - Its observation is optionally noisy, biased or infrequently refreshed.
- Consequence: any claim that the OC-MDP is the first prescribing environment whose kernel depends on the agent's own action history, or that the rung-6 release is the first Gymnasium stewardship environment of this kind, is pre-empted. Such claims must cite it and be differentiated.
- What remains novel if it stands, checked against the code:
  - Normalised, exponentially weighted occupancy of prescribing SHARES. The shipped leak is subtractive on raw counts; only the doc version is multiplicative, and it is still unnormalised.
  - A delay of `delay` quarters INSIDE the kernel. Here there is none; the delay is on the observation only.
  - The pending occupancy carried in the observation. There is nothing pending here.
  - A drug-by-MECHANISM cross-resistance matrix, entering both pressure (pi = C^T mu) and failure (1 - prod_j(1 - C[a,j] r_j)). Here the matrix is drug by drug, enters pressure only, and failure uses only the drug's own level.
  - Per-mechanism resistance with the update r' = r + kappa pi (1 - r) - delta r, and its closed-form fixed point.
  - Any entropy over mechanism classes against entropy over drugs in SAC, tuned at parity. Here there is no SAC and no entropy comparison; the only entropy is a fixed PPO coefficient over HRL option indices.
  - A release with frozen seed lists.
