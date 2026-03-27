# Deep Q-Networks and Soft Actor-Critic

Implementation of two deep reinforcement learning algorithms — Deep Q-Networks (DQN)
for discrete action spaces and Soft Actor-Critic (SAC) for continuous action spaces.
Evaluated across CartPole, LunarLander, MsPacman, InvertedPendulum, HalfCheetah,
and Hopper environments.

---

## Part 1 — Deep Q-Networks (DQN)

### 1.1 Basic DQN — CartPole-v1

The critic update minimises the Bellman error against a periodically-synced target
network. Action selection uses ε-greedy with a decaying schedule.


**Result:** Reached a return of 500 by step 70,000.

![CartPole training curve](assets/cartpole.png)

---

### 1.2 Double Q-Learning — LunarLander-v2

Double-Q addresses overestimation bias by decoupling action *selection* (online
network Qφ) from action *evaluation* (target network Qφ′):
```
a′ = argmax_a′  Qφ(s′, a′)
Q_target = r + γ(1 − d) · Qφ′(s′, a′)
```

Using Qφ to pick the action prevents the target network from systematically
overestimating Q-values, which destabilises vanilla DQN.

**Result:** Reached a return of 200 by step 18,000.

![LunarLander training curve](assets/lunar_eval.png)

---

### 1.3 Double DQN — MsPacman

![MsPacman training and eval return](assets/mspacman_train.png)

![MsPacmanval return](assets/mspacman_eval.png)

**Why do train return and eval return diverge early in training?**

During early training ε is high (close to 1.0), so the agent acts nearly randomly
when collecting experience. The logged *train return* reflects these random rollouts.
The *eval return* uses a greedy policy (ε = 0), so even a partially-trained Q-network
produces noticeably better behaviour than the near-random exploration policy. As ε
decays the two curves converge, because the collection policy approaches the greedy
policy.

---

## Part 2 — Soft Actor-Critic (SAC)

SAC learns a stochastic policy in continuous action spaces. Rather than ε-greedy
exploration, it adds an entropy bonus to the actor objective, encouraging the policy
to remain as random as possible while still maximising return:
```
J_π = Q(s, a) + β H(π(·|s))
```

The temperature β balances exploitation against exploration.

---

### 2.1 Automatic Temperature Tuning — HalfCheetah-v4

![HalfCheetah SAC Eval](assets/halfcheetah_eval_return.png)
![HalfCheetah SAC Temperature](assets/halfcheetah_temp.png)

---

Instead of fixing β, automatic tuning casts temperature selection as a constrained
optimisation problem: maximise return subject to a minimum entropy constraint
H(π) ≥ H_target. A Lagrange multiplier α (the temperature) is introduced and updated
via dual gradient descent:
```
∇_α J(α) = E[-α (log π(a|s) + H_target)]
```

α is parameterised as exp(log α) to enforce positivity, and log α is a learnable
parameter with its own Adam optimiser.

**Does auto-tuning improve on fixed temperature?**
Performance was comparable. The default fixed β was already
well-tuned for HalfCheetah, so auto-tuning did not yield a significant improvement.
Its main benefit is removing the need for per-environment manual search.

**How does temperature evolve during training?**
α decreased steadily from its initial value and stabilised
around β ≈ 0.13 by 500k steps.

**Why does temperature change this way for HalfCheetah?**
HalfCheetah has a high-dimensional action space and benefits
from early exploration. As the policy becomes confident in locomotion strategies,
the entropy constraint becomes less binding and α decreases to let the policy
commit to high-return actions.

---

### 2.2 Clipped Double-Q — Hopper-v4

A single critic overestimates Q-values due to the max operation in the Bellman
backup. Clipped double-Q trains two independent critics QφA, QφB and uses the
pessimistic minimum as the bootstrap target:
```
y = r + γ · min(QφA′(s′, a′), QφB′(s′, a′))
```

This prevents the actor from exploiting misleading high Q-value estimates.

The clipped double-Q outperforms the single-Q.

![Hopper single-Q vs clipped double-Q Eval](assets/hopper_eval.png)
![Hopper single-Q vs clipped double-Q Q-values](assets/hopper_q.png)


**How do the Q-value curves relate to overestimation bias?**
Single-Q Q-values diverged to unrealistically large values
early in training, causing policy instability. Clipped double-Q Q-values remained
bounded and correlated more closely with the true return, leading to more stable
and higher final performance.

---
