# Literature pass: comparators for the next round (structured entropy, Claim A feedback arm, ML-venue drug cycling)

Summary:
1. PRE-EMPTS: none found in this pass. No opened source does pushforward or class-level entropy in an action-history-dependent kernel, and none reports a noise or delay crossing for open-loop against feedback.
2. A, new BASELINE detail: CEE (arXiv 2501.14543) has a PPO-based tuned table for Maze/MiniGrid and Atari. Its code is public under an MIT licence (github.com/agi-brain/cee). It is the only structured-action comparator so far with both a tuned table and a reusable licence.
3. A, decoupled discrete SAC (arXiv 2509.09838): the claim and its recommended critic entropy of zero were confirmed. The hyperparameter table (Appendix E.1) is still NOT EXTRACTED after two reads, and no code link was found.
4. A, no new discrete structured-entropy method with a tuned small-task configuration was found. Queries on maximum entropy plus action similarity, groups, abstraction, equivalence or redundancy returned only MinRed (already filed) and an options paper.
5. A, SAC-BBF (arXiv 2407.11044) is RELATED, not a comparator. It sets the SAC entropy weight to zero, uses an annealed bonus, and reports on Atari 100K only.
6. B: the drug-domain feedback references are Anderson et al. 2020 (set-based MPC on switched drug systems against viral mutation and resistance, compared with available schedules) and Riseth et al. 2017 (a numerical CEC vs OLFC vs optimal template, no delay). Neither tunes a delay-compensated controller.
7. B: no opened source compares OLFC, CE replanning or delay-compensated MPC against an open-loop schedule under noise with delayed action effects. The delay-compensated greedy stays a proposal with no tuned source.
8. C: no NeurIPS/ICML/ICLR 2024-2026 paper on RL for antibiotic cycling or evolutionary steering was found, from two searches (one restricted to openreview.net, PMLR and NeurIPS domains). The nearest 2025-2026 work is in bioRxiv and arXiv (Kratz et al. 2025 DQN; Dimitrov and Spigler 2026 SAC failure on tumour dosing).
9. A reviewer may cite Dimitrov and Spigler (arXiv 2609.06667), RELATED, against any SAC-family treatment result: "SAC fine-tuning of the cloned policy destroys it across five entropy coefficients".
10. Access date for every entry: 2026-11-28. Nothing was downloaded, cloned or run. Numbers are "reported by" the cited authors and are not results of this project. Not repeated: every item in the nine 26-27 Nov inbox files.

## A. Structured-action and discrete-SAC comparators

- **CEE: "Reducing Action Space for Deep Reinforcement Learning via Causal Effect Estimation", arXiv 2501.14543 (v1, 2025-01-24)**
  - URLs:
    - https://arxiv.org/html/2501.14543
    - https://api.github.com/repos/agi-brain/cee
  - Exact claim (abstract): "In this paper, we propose a method to improve exploration efficiency by estimating the causal effects of actions."
  - Venue: not stated on the arXiv page.
  - Base algorithm: "all algorithms are implemented based on PPO." Five seeds.
  - Benchmarks: Maze with 64 and 128 actions; MiniGrid (8 tasks, 7 actions); Atari Assault, BeamRider, SpaceInvaders and TimePilot (18 actions).
  - Table 4, reported by the authors (Maze/MiniGrid first, Atari second):
    - Policy lr: 3e-4 / 2.5e-4
    - N-value network lr: 3e-4 / 2.5e-4
    - Entropy coefficient: 0.2 / 0.01
    - Causal-effect threshold tau: 0.8 / 0.8
    - Mask threshold eps: 0.5 / 0.5
    - Softmax temperature: 1.0 / 1.0
    - Batch: 64 / 256
    - Buffer: 50000 / 100000
    - gamma: 0.99
    - Steps per iteration: 2048 / 128
    - Epochs: 10 / 4
    - GAE lambda: 0.95
    - Clip: 0.2 / 0.1
    - Value coefficient: 0.5
  - Code: https://github.com/agi-brain/cee. Licence MIT per the GitHub API; last pushed 2025-04-08; default branch master. Not cloned.
  - Tag: BASELINE. It is a redundancy-suppression comparator with a published table and a reusable licence. It is PPO-based, so running it beside SAC-family agents is a scope decision for the owner. Whether the Maze/MiniGrid table was tuned per task, or is one shared setting: not stated in what was extracted.

- **Asad, Babanezhad, Vaswani, "Dissecting Discrete Soft Actor-Critic: Limitations and Principled Alternatives", arXiv 2509.09838 v2**
  - URL: https://arxiv.org/html/2509.09838v2 (read in two parts, from character 0 and from character 100000)
  - Exact claims:
    - "the coupling between the actor and critic entropy is the primary reason behind the poor performance of DSAC"
    - "by merely decoupling these components, DSAC's performance significantly improves."
  - Setup as extracted: stable-baselines3, five seeds, 10M steps, Atari plus 20 stable-retro games.
    - Actor entropy is either a fixed value grid-searched per environment or the Christodoulou (2019) adaptive scheme.
    - Critic entropy coefficient zeta = 0 is recommended.
    - Classic control (Acrobot, MountainCar, Pendulum) is mentioned only through Neumann et al. 2018.
  - Hyperparameter table (Appendix E.1): NOT EXTRACTED. Both reads stopped before Appendix E. Code: none found on the page.
  - Tag: BASELINE. The decoupled-critic variant is a candidate for the strongest honest discrete SAC, and it changes only the critic target in an existing SAC. A reviewer can ask for it beside SAC and OC-SAC. With zeta = 0 the critic carries no entropy term, so for OC-SAC it must be decided whether the pushforward entropy also leaves the critic. That is a design question for the owner, not answered by the paper.

- **Zhang et al., "Generalizing soft actor-critic algorithms to discrete action spaces" (SAC-BBF), arXiv 2407.11044 v1, 2024-07-08**
  - URL: https://arxiv.org/html/2407.11044v1
  - Exact claim: "In this paper, we change it by proposing a practical discrete variant of the soft actor-critic (SAC) algorithm."
  - Setup as extracted: Atari 100K (26 games); all hyperparameters as in BBF; the SAC entropy weight is set to 0, with a separate bonus beta starting at 0.01 and annealed to 0; 10 runs.
  - Code: https://github.com/lezhang-thu/bigger-better-faster-SAC (licence not checked).
  - Tag: RELATED. It is not maximum-entropy at convergence and has no small-task configuration, so it is not a parity comparator for an entropy-allocation claim.

- **Discrete State-Action Abstraction via the Successor Representation, arXiv 2206.03467 (v2, 2022-10-18)**
  - URL: http://export.arxiv.org/api/query (listing for the structured-entropy query; abstract in the feed)
  - Exact claim: an abstraction over temporally extended actions (options) built on "max-entropy regularization".
  - Tag: RELATED. It abstracts states and options, not entropy over action classes.

- Query record (arXiv API, abstract field):
  - Discrete SAC with entropy plus structured, redundant, similarity, grouped or factored: two hits. One is DASAC (2103.12070, driving MARL), RELATED. The other is MIRACLE, already filed.
  - Maximum entropy or entropy regularisation plus action similarity, similar actions, action groups, action abstraction, equivalent actions, action equivalence or redundant actions: only MinRed (filed), 2206.03467 and one physics paper.
  - A web search for a 2024-2025 top-venue hierarchical or grouped-entropy discrete SAC with code found nothing new beyond HSD-3, Soft Options Critic and SD-SAC (all filed). Soft Decomposed Policy-Critic (arXiv 2308.10203) was seen in search only, not opened, and has no tag.

- Still unresolved from earlier passes:
  - A tuned discrete MinRed SAC configuration: still NOT FOUND.
  - The MIRACLE code and licence: not checked.
  - The No Prior Mask licence: NONE (filed 2026-11-26), so it must be reimplemented.

## B. Claim A feedback-arm comparators

- **Anderson, Gonzalez, Ferramosca, Hernandez Vargas, "Discrete-time MPC for switched systems with applications to biomedical problems", arXiv 2006.12936 (2020-06-23), DOI 10.1016/j.cnsns.2020.105586**
  - URL: http://export.arxiv.org/api/query?id_list=2006.12936
  - Claim (abstract, paraphrased by the extraction tool): set-based MPC for switched systems, solved as a mixed-integer receding-horizon problem. It is applied to drug scheduling against viral mutation and drug resistance, and to triple-negative breast cancer. It "outperforms available treatment schedules".
  - Delay and noise: not in the abstract. Code: not checked.
  - Tag: BASELINE. It is the closest drug-switching receding-horizon controller with a fixed-schedule comparator, and so a published form of the "replanning variant" a reviewer may name. No delay compensation or noise sweep, and no tuned configuration found.

- **Riseth, Dewynne, Farmer, "A comparison of control strategies applied to a pricing problem in retail", arXiv 1710.02044 (2017-10-05)**
  - URL: http://export.arxiv.org/api/query?id_list=1710.02044
  - Exact claims (abstract):
    - "the often-used, but approximate, Certainty Equivalent Control policy yields larger profits" (for more than half of realisations)
    - "This approximate algorithm, however, performs significantly worse in the remaining realisations"
    - "Open-Loop Feedback Control, is shown to work well as a compromise"
  - Tag: BASELINE (as a protocol template, not a drug comparator). It supports reporting CE replanning and OLFC per realisation against the optimum, not only as a mean, because CE was reported to beat the optimum on most draws and lose badly on the rest. No delay.

- **Joshi et al., MPC for cortisol replacement, arXiv 2607.08902 (2026-07-09)**
  - URL: http://export.arxiv.org/api/query?id_list=2607.08902
  - Claim: a fixed-dose open-loop strategy was "effective but not optimal" (tool paraphrase), and MPC was proposed in its place.
  - Tag: RELATED. It is single-drug dosing, with no delay or noise axis.

- **Li, Kolmanovsky, chance-constrained MPC for PPI therapy, arXiv 2507.09685 (2025-07-13)**
  - URL: http://export.arxiv.org/api/query?id_list=2507.09685
  - Claim: 65% less drug than standard fixed regimens, with at least 95% probability of suppression (reported by).
  - Tag: RELATED. It is feedback against a fixed regimen under forecast uncertainty, with no delay axis or crossing.

- Seen in search only, not opened, no tag:
  - Tsai and Ray 1997, stochastic control with random distributed delays (https://www.me.psu.edu/ray/journalAsokRay/1997/107ijcStochasticTsaiRay97.pdf). The search tool said certainty equivalence fails for delay-compensated LQG; this is unverified.
  - arXiv 2311.14121 (covariance steering with input delay).
- Null arXiv query: (adaptive therapy, evolutionary therapy, drug scheduling or treatment scheduling) AND (model predictive, receding horizon or closed-loop) AND (delay, noise, monitoring or measurement) returned 0 results.

## C. RL for antibiotic cycling and evolutionary steering, 2024-2026

- **Kratz, Wen, Banerjee, Carja, "Reinforcement learning for adaptive control of phenotypically heterogeneous bacterial populations", bioRxiv 2025-11-24, DOI 10.1101/2025.11.21.689767, PMC12697725**
  - URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12697725/ (first 100000 characters read)
  - Exact claim: "The RL agent learns to infer the hidden physiological state of the population"; with nutrient control "the agent consistently drives population extinction."
  - Setup, reported by the authors:
    - Double DQN with a target network; 4 x 64 ReLU MLP; Adam, lr 1e-4; gamma 0.99; buffer 1e6; batch 512; target rate 0.005.
    - The input carries 30 steps of action and growth history.
    - 400 training episodes (500 for the mutation-trained agent); 12 h warm-up, then 60 h of control.
    - Epsilon schedule and decision interval: not stated.
  - Comparators: constant dosing; periodic pulsing over a range of periods; Feast and Famine protocols.
  - Results, reported by the authors: extinction in all 100 realisations with nutrient control; performance plateaus near zero for mu > 0.4.
  - Code: https://github.com/quantumyeasthacker/RL-for-bacterial-control (licence not stated on the page).
  - Tag: RELATED. It is a feedback agent against periodic schedules with a history-augmented observation, but in a single-drug-plus-nutrient setting with no open-loop/feedback crossing. Its periodic-pulsing sweep is the nearest published fixed-schedule arm in RL drug control.

- **Dimitrov, Spigler, "Behavioral Cloning Outperforms Entropy-Regularized RL: Critic-Driven Failure of Actor-Critic Methods on Adaptive Tumor Treatment", arXiv 2609.06667 (2026-09-06)**
  - URL: http://export.arxiv.org/api/query?id_list=2609.06667
  - Exact claims:
    - "Soft Actor-Critic (SAC) trained from scratch never reaches cure."
    - "SAC fine-tuning of the cloned policy destroys it across five entropy coefficients"
    - "TD3 and BC-regularized SAC fail identically"
    - "the post-collapse critic ranks the collapsed-policy action above the reference action in 96% of states"
  - Code: none in the feed.
  - Tag: RELATED. It is continuous tumour dosing, not drug choice. It is a precedent a reviewer can raise: SAC-family results in treatment tasks must show the critic is not the failure. That supports reporting the planner-normalised gap and the number of runs that learned.

- **Scagliotti et al., "Ensemble optimal control for managing drug resistance in cancer therapies", arXiv 2503.08927 v3 (2026-04-22)**
  - URL: http://export.arxiv.org/api/query?id_list=2503.08927
  - Claim: an ensemble-control policy "reminiscent of the medical `active surveillance' paradigm", plus an "Off-On" adaptive therapy variant.
  - Tag: RELATED. It plans robustly over an ensemble of models; open-loop versus feedback is not stated in the abstract.

- **"Conditional Success of Adaptive Therapy", arXiv 2502.09392 (2025-02-13)**
  - URL: arXiv API listing for abs:"adaptive therapy" (abstract in the feed)
  - Exact claim: "uniform-decline where adaptive therapy underperforms regardless of threshold."
  - Tag: RELATED. It is a regime where the feedback rule loses to fixed dosing, on a threshold axis, not a noise or delay axis.

- ML-venue searches:
  - A web search for RL plus antibiotic cycling, evolutionary steering or drug cycling at NeurIPS, ICML or ICLR 2024-2026, and a second search restricted to openreview.net, proceedings.mlr.press, neurips.cc and proceedings.neurips.cc, found no ML-venue paper. Only Weaver et al. PNAS 2024 and Nichol et al. 2015 (both filed), Engelhardt 1903.11373 (filed) and bioRxiv items came up.
  - Seen in search only, no tag: bioRxiv 10.64898/2025.12.18.695270 (Q-learning on copper-driven resistance).
