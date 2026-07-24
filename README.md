# Cart-Pole Reinforcement Learning Agent Training using Deep Q-Network (DQN)

## Student Details
* **Name:** Shubham Kadwe
* **Registration Number:** 23MIP10137
* **Application Number:** IN26012321

---

## Objective
The goal of this project is to implement, train, and evaluate a Deep Q-Network (DQN) Reinforcement Learning agent to balance an inverted pendulum on a motor-driven cart using the Gymnasium `CartPole-v1` environment.

---

## Dataset / Environment Link
[Gymnasium CartPole-v1 Environment](https://gymnasium.farama.org/environments/classic_control/cart_pole/)

---

## Libraries Used
* `gymnasium` - Reinforcement Learning environment engine
* `tensorflow` / `keras` - Deep Q-Network neural function approximator
* `numpy` - Matrix math and state representation processing
* `matplotlib` - Episode score tracking and performance plotting

---

## Methodology

### 1. Environment Understanding
* **State Space (4D Continuous):** Cart position, cart velocity, pole angle, and pole velocity at tip.
* **Action Space (2 Discrete):** Push cart left (`0`), Push cart right (`1`).
* **Reward:** $+1$ for every time step the pole remains balanced upright.

### 2. DQN Architecture & Strategy
* **Experience Replay Buffer:** Uses a `deque` memory buffer (size = 2000) to store state transitions $(S, A, R, S', Done)$ and break temporal correlations.
* **Epsilon-Greedy Policy:** Balances exploration vs. exploitation ($\epsilon$ decay from $1.0$ down to $0.01$).
* **Q-Network:** Multilayer perceptron ($24 \rightarrow 24 \rightarrow 2$) with Mean Squared Error (MSE) loss and Adam optimizer.

### 3. Model Training & Evaluation
* Trained over 80 episodes with minibatch experience sampling.
* Recorded total episode rewards and exported progress charts (`cartpole_training_curve.png`).

---

## Results
* **Reward Curve:** Generated plot curve demonstrating policy learning progression.
* **Convergence:** Agent successfully balances cart-pole system for longer durations as $\epsilon$ decays.

---

## Conclusion
This assignment developed a Deep Q-Network (DQN) agent capable of mastering control policies in continuous-state, discrete-action RL environments. Preprocessing experience trajectories using replay buffers ensured stable loss minimization. A main limitation of standard DQN is overestimation bias in Q-values, which can be addressed using Double DQN (DDQN).