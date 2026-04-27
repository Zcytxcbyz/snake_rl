"""
DQN Agent
- Supports standard network, Dueling network (fully connected / convolutional)
- Double DQN option
- Experience replay buffer
- Epsilon-greedy strategy
- Target network for stable training
- Fixed n-step learning bug
- Fixed Clipped Double Q-learning target value calculation
"""
import math
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from contextlib import nullcontext

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== Standard Network Definition ====================

class NoisyLinear(nn.Module):
    """Noisy linear layer for NoisyNet (independent noise per sample in batch)"""
    def __init__(self, in_features, out_features, std_init=0.5):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def _get_noise(self, batch_size):
        """Generate factorized Gaussian noise, shapes (batch_size, out_features, in_features) and (batch_size, out_features)"""
        epsilon_in = torch.randn(batch_size, self.in_features, device=self.weight_mu.device)
        epsilon_out = torch.randn(batch_size, self.out_features, device=self.weight_mu.device)
        # Outer product: epsilon_out.unsqueeze(2) * epsilon_in.unsqueeze(1)  -> (batch, out, in)
        weight_epsilon = epsilon_out.unsqueeze(2) * epsilon_in.unsqueeze(1)
        bias_epsilon = epsilon_out
        return weight_epsilon, bias_epsilon

    def forward(self, x):
        if self.training:
            batch_size = x.size(0)
            weight_epsilon, bias_epsilon = self._get_noise(batch_size)
            weight = self.weight_mu.unsqueeze(0) + self.weight_sigma.unsqueeze(0) * weight_epsilon
            bias = self.bias_mu.unsqueeze(0) + self.bias_sigma.unsqueeze(0) * bias_epsilon
            # Compute output using batch matrix multiplication: x [batch, in] * weight [batch, out, in]^T? Actually use torch.bmm
            # More efficient: weight shape [batch, out, in], x [batch, in] -> output [batch, out]
            out = torch.bmm(weight, x.unsqueeze(2)).squeeze(2) + bias
            return out
        else:
            # Evaluation mode: use mean weights
            return nn.functional.linear(x, self.weight_mu, self.bias_mu)

class FCNetwork(nn.Module):
    """Fully connected network (suitable for small grids, flattens state)"""
    def __init__(self, input_dim, hidden_dim=256, output_dim=4, noisy=False, noisy_std=0.5):
        super(FCNetwork, self).__init__()
        if noisy:
            linear = lambda in_dim, out_dim: NoisyLinear(in_dim, out_dim, std_init=noisy_std)
        else:
            linear = nn.Linear
        self.fc = nn.Sequential(
            linear(input_dim, hidden_dim),
            nn.ReLU(),
            linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            linear(hidden_dim, output_dim)
            )

    def forward(self, x):
        return self.fc(x)

class CNNNetwork(nn.Module):
    """Convolutional network (suitable for large grids, automatically extracts spatial features)"""
    def __init__(self, input_channels, grid_size, channels=[32,64,64], kernel_size=3, output_dim=4, noisy=False, noisy_std=0.5):
        super(CNNNetwork, self).__init__()
        layers = []
        in_ch = input_channels
        for out_ch in channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size, padding=1))
            layers.append(nn.ReLU())
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        # Compute flattened dimension after convolution
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, grid_size, grid_size)
            conv_out = self.conv(dummy)
            flat_dim = conv_out.view(1, -1).size(1)
        if noisy:
            linear = lambda in_dim, out_dim: NoisyLinear(in_dim, out_dim, std_init=noisy_std)
        else:
            linear = nn.Linear
        self.fc = nn.Sequential(
            linear(flat_dim, 256),
            nn.ReLU(),
            linear(256, output_dim)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ==================== Dueling Network Definition ====================

class DuelingFCNetwork(nn.Module):
    """Dueling fully connected network"""
    def __init__(self, input_dim, hidden_dim=256, output_dim=4, noisy=False, noisy_std=0.5):
        super(DuelingFCNetwork, self).__init__()
        # Shared feature layer
        if noisy:
            linear = lambda in_dim, out_dim: NoisyLinear(in_dim, out_dim, std_init=noisy_std)
        else:
            linear = nn.Linear
        self.feature_fc = nn.Sequential(
            linear(input_dim, hidden_dim),
            nn.ReLU(),
            linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # Value stream
        self.value_fc = linear(hidden_dim, 1)
        # Advantage stream
        self.advantage_fc = linear(hidden_dim, output_dim)

    def forward(self, x):
        features = self.feature_fc(x)
        value = self.value_fc(features)
        advantage = self.advantage_fc(features)
        # Q = V + (A - mean(A))
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q

class DuelingCNNNetwork(nn.Module):
    """Dueling convolutional network"""
    def __init__(self, input_channels, grid_size, channels=[32,64,64], kernel_size=3, output_dim=4, noisy=False, noisy_std=0.5):
        super(DuelingCNNNetwork, self).__init__()
        # Shared convolutional layers
        layers = []
        in_ch = input_channels
        for out_ch in channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size, padding=1))
            layers.append(nn.ReLU())
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        # Compute flattened dimension after convolution
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, grid_size, grid_size)
            conv_out = self.conv(dummy)
            self.flat_dim = conv_out.view(1, -1).size(1)

        # Feature fully connected layer
        if noisy:
            linear = lambda in_dim, out_dim: NoisyLinear(in_dim, out_dim, std_init=noisy_std)
        else:
            linear = nn.Linear
        self.feature_fc = nn.Sequential(
            linear(self.flat_dim, 256),
            nn.ReLU(),
        )
        # Value stream
        self.value_fc = linear(256, 1)
        # Advantage stream
        self.advantage_fc = linear(256, output_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        features = self.feature_fc(x)
        value = self.value_fc(features)
        advantage = self.advantage_fc(features)
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q

# ==================== Experience Replay ====================

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, n_actual=1):
        """Add experience, n_actual is the actual number of steps (for n-step)"""
        self.buffer.append((state, action, reward, next_state, done, n_actual))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, n_actual = zip(*batch)
        return (np.array(state), np.array(action), np.array(reward, dtype=np.float32),
                np.array(next_state), np.array(done, dtype=np.uint8), np.array(n_actual, dtype=np.int32))

    def __len__(self):
        return len(self.buffer)

# ==================== SumTree Implementation ====================
class SumTree:
    """SumTree data structure for prioritized experience replay"""
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)
        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

# ==================== Prioritized Replay Buffer ====================
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.epsilon = 1e-6  # Prevent zero priority

    def push(self, state, action, reward, next_state, done, n_actual=1):
        """Add experience, assign current max priority, also record actual steps"""
        # Construct tuple containing n_actual
        transition = (state, action, reward, next_state, done, n_actual)
        # Max priority (initialized to current max priority, or 1.0 if empty)
        max_p = np.max(self.tree.tree[-self.tree.capacity:]) if self.tree.n_entries > 0 else 1.0
        self.tree.add(max_p, transition)

    def sample(self, batch_size, beta=0.4):
        """Sample batch_size experiences, returns (states, actions, rewards, next_states, dones, indices, weights, n_actuals)"""
        batch = []
        indices = []
        weights = []
        segment = self.tree.total() / batch_size
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            idx, p, data = self.tree.get(s)
            indices.append(idx)
            batch.append(data)
            # Compute importance sampling weights
            prob = p / self.tree.total()
            weight = (prob * self.tree.n_entries) ** (-beta)
            weights.append(weight)
        # Normalize weights (by max weight)
        weights = np.array(weights) / max(weights)
        # Unpack batch
        states, actions, rewards, next_states, dones, n_actuals = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards, dtype=np.float32),
                np.array(next_states), np.array(dones, dtype=np.uint8), indices, weights, np.array(n_actuals, dtype=np.int32))

    def update_priorities(self, indices, td_errors):
        """Update priorities of corresponding experiences based on TD errors"""
        for idx, td_error in zip(indices, td_errors):
            priority = (np.abs(td_error) + self.epsilon) ** self.alpha
            self.tree.update(idx, priority)

    def __len__(self):
        return self.tree.n_entries

# ==================== DQN Agent ====================

class DQNAgent:
    def __init__(self, config):
        # Read config
        self.input_channels = config['input_channels']
        self.grid_size = config['grid_size']
        self.n_actions = config['n_actions']
        self.network_type = config['network_type']
        self.lr = config['lr']
        self.gamma = config['gamma']
        self.epsilon = config['epsilon']
        self.epsilon_min = config['epsilon_min']
        self.epsilon_decay = config['epsilon_decay']
        self.batch_size = config['batch_size']
        self.target_update = config['target_update']
        self.double_dqn = config.get('double_dqn', False)
        self.dueling_dqn = config.get('dueling_dqn', False)
        self.per = config.get('per', False)
        self.per_alpha = config.get('per_alpha', 0.6)
        self.per_beta = config.get('per_beta', 0.4)
        self.per_beta_anneal_steps = config.get('per_beta_anneal_steps', 50000)
        self.grad_clip = config.get('grad_clip', False)
        self.grad_clip_max_norm = config.get('grad_clip_max_norm', 0.5)
        self.clipped_double = config.get('clipped_double', False)
        self.huber_loss = config.get('huber_loss', False)
        self.noisy_net = config.get('noisy_net', False)
        self.noisy_std_init = config.get('noisy_std_init', 0.5)
        self.n_step = config.get('n_step', 1)
        self.num_envs = config.get('num_envs', 1)  # New
        # Create independent n-step buffers for each environment
        self.n_step_buffers = {
            env_id: deque(maxlen=self.n_step) for env_id in range(self.num_envs)
        }
        self.frame_stack = config.get('frame_stack', False)
        self.frame_stack_size = config.get('frame_stack_size', 4)
        self.effective_input_channels = self.input_channels * (self.frame_stack_size if self.frame_stack else 1)

        self.device = device
        self.update_count = 0          # Total update steps, used for beta annealing

        # AMP settings
        self.use_amp = config.get('use_amp', False) and (self.device.type == 'cuda')
        if self.use_amp:
            from torch.cuda.amp import GradScaler
            self.scaler = torch.amp.GradScaler('cuda', init_scale=config.get('amp_init_scale', 2 ** 16))
        else:
            self.scaler = None

        # Determine network class
        if self.dueling_dqn:
            PolicyNetClass = DuelingCNNNetwork if self.network_type == 'cnn' else DuelingFCNetwork
        else:
            PolicyNetClass = CNNNetwork if self.network_type == 'cnn' else FCNetwork

        # Build first policy network and target network
        if self.network_type == 'fc':
            input_dim = self.effective_input_channels * self.grid_size * self.grid_size
            self.policy_net = PolicyNetClass(
                input_dim,
                hidden_dim=config['fc_hidden_dim'],
                output_dim=self.n_actions,
                noisy=self.noisy_net,
                noisy_std=self.noisy_std_init
            ).to(device)
            self.target_net = PolicyNetClass(
                input_dim,
                hidden_dim=config['fc_hidden_dim'],
                output_dim=self.n_actions,
                noisy=self.noisy_net,
                noisy_std=self.noisy_std_init
            ).to(device)
        else:
            self.policy_net = PolicyNetClass(
                self.effective_input_channels,
                self.grid_size,
                channels=config['cnn_channels'],
                kernel_size=config['cnn_kernel_size'],
                output_dim=self.n_actions,
                noisy=self.noisy_net,
                noisy_std=self.noisy_std_init
            ).to(device)
            self.target_net = PolicyNetClass(
                self.effective_input_channels,
                self.grid_size,
                channels=config['cnn_channels'],
                kernel_size=config['cnn_kernel_size'],
                output_dim=self.n_actions,
                noisy=self.noisy_net,
                noisy_std=self.noisy_std_init
            ).to(device)

        # If clipped double is enabled, create second policy network and target network
        if self.clipped_double:
            if self.network_type == 'fc':
                self.policy_net2 = PolicyNetClass(
                    input_dim,
                    hidden_dim=config['fc_hidden_dim'],
                    output_dim=self.n_actions,
                    noisy=self.noisy_net,
                    noisy_std=self.noisy_std_init
                ).to(device)
                self.target_net2 = PolicyNetClass(
                    input_dim,
                    hidden_dim=config['fc_hidden_dim'],
                    output_dim=self.n_actions,
                    noisy=self.noisy_net,
                    noisy_std=self.noisy_std_init
                ).to(device)
            else:
                self.policy_net2 = PolicyNetClass(
                    self.effective_input_channels,
                    self.grid_size,
                    channels=config['cnn_channels'],
                    kernel_size=config['cnn_kernel_size'],
                    output_dim=self.n_actions,
                    noisy=self.noisy_net,
                    noisy_std=self.noisy_std_init
                ).to(device)
                self.target_net2 = PolicyNetClass(
                    self.effective_input_channels,
                    self.grid_size,
                    channels=config['cnn_channels'],
                    kernel_size=config['cnn_kernel_size'],
                    output_dim=self.n_actions,
                    noisy=self.noisy_net,
                    noisy_std=self.noisy_std_init
                ).to(device)
            self.target_net2.load_state_dict(self.policy_net2.state_dict())
            self.target_net2.eval()
        else:
            self.policy_net2 = None
            self.target_net2 = None

        # After network creation, enable torch.compile
        if config.get('use_compile', False) and hasattr(torch, 'compile'):
            try:
                compile_mode = config.get('compile_mode', 'default')  # Get mode, default is 'default'
                self.policy_net = torch.compile(self.policy_net, mode=compile_mode)
                self.target_net = torch.compile(self.target_net, mode=compile_mode)
                if self.clipped_double:
                    self.policy_net2 = torch.compile(self.policy_net2, mode=compile_mode)
                    self.target_net2 = torch.compile(self.target_net2, mode=compile_mode)
            except (ImportError, RuntimeError) as e:
                print(f"Warning: torch.compile unavailable (reason: {e}), will automatically disable compilation.")
                self.use_compile = False  # Set flag, but keep original network
                # Don't compile, network remains as is

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer: if clipped double is enabled, need to optimize both networks
        if self.clipped_double:
            self.optimizer = optim.Adam(
                list(self.policy_net.parameters()) + list(self.policy_net2.parameters()),
                lr=self.lr
            )
        else:
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)

        # Select experience replay type
        if self.per:
            self.memory = PrioritizedReplayBuffer(config['buffer_capacity'], alpha=self.per_alpha)
        else:
            self.memory = ReplayBuffer(config['buffer_capacity'])

    def act_batch(self, states, eval_mode=False):
        """
        Batch action selection (supports parallel multi-environment).
        - eval_mode=True always selects optimal action (epsilon=0).
        - When noisy_net=True, noise is automatically reset, and epsilon-greedy is not used.
        """
        batch_size = len(states)

        # If evaluation mode or using noisy_net, directly use network output (no exploration)
        if eval_mode or self.noisy_net:
            batch_states = torch.FloatTensor(np.array(states)).to(self.device)
            if self.network_type == 'fc':
                batch_states = batch_states.view(batch_size, -1)
            with torch.no_grad():
                q_values = self.policy_net(batch_states)
            return q_values.argmax(dim=1).cpu().numpy().tolist()

        # Training mode and not using noisy_net: decide exploration independently for each environment
        # Generate random mask
        explore_mask = np.random.rand(batch_size) < self.epsilon
        actions = [None] * batch_size

        # 1. Handle environments that need random exploration
        explore_indices = np.where(explore_mask)[0]
        for idx in explore_indices:
            actions[idx] = np.random.randint(self.n_actions)

        # 2. Handle environments that need exploitation
        exploit_indices = np.where(~explore_mask)[0]
        if exploit_indices.size > 0:
            exploit_states = [states[i] for i in exploit_indices]
            exploit_tensor = torch.FloatTensor(np.array(exploit_states)).to(self.device)
            if self.network_type == 'fc':
                exploit_tensor = exploit_tensor.view(len(exploit_indices), -1)
            with torch.no_grad():
                exploit_q = self.policy_net(exploit_tensor)
            exploit_actions = exploit_q.argmax(dim=1).cpu().numpy()
            for i, action in zip(exploit_indices, exploit_actions):
                actions[i] = action

        return actions

    def act(self, state, eval_mode=False):
        if not eval_mode and not self.noisy_net and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        if self.network_type == 'fc':
            state_t = state_t.view(state_t.size(0), -1)

        with torch.no_grad():
            q_values = self.policy_net(state_t)
        return q_values.argmax().item()

    def push(self, state, action, reward, next_state, done, env_id=0):
        """
        Add experience to the n-step buffer of the specified environment, env_id is used to distinguish different environments.
        """
        buffer = self.n_step_buffers[env_id]
        buffer.append((state, action, reward, next_state, done))

        if done:
            # Handle termination: construct transitions for all possible starting points in the buffer
            buffer_len = len(buffer)
            for start_idx in range(buffer_len):
                state_i, action_i, _, _, _ = buffer[start_idx]
                n_step_reward = 0
                gamma_pow = 1.0
                n_actual = 0
                next_state_n = None
                done_n = None
                for j in range(start_idx, buffer_len):
                    _, _, r, ns, d = buffer[j]
                    n_step_reward += gamma_pow * r
                    gamma_pow *= self.gamma
                    n_actual += 1
                    next_state_n = ns
                    done_n = d
                    if d:
                        break
                self.memory.push(state_i, action_i, n_step_reward, next_state_n, done_n, n_actual)
            buffer.clear()
            return

        # If buffer is full (reached n_step), construct a transition
        if len(buffer) == self.n_step:
            # Construct n-step transition starting from buffer[0]
            state_0, action_0, _, _, _ = buffer[0]
            n_step_reward = 0
            gamma_pow = 1.0
            n_actual = 0
            for i, (_, _, r, ns, d) in enumerate(buffer):
                n_step_reward += gamma_pow * r
                gamma_pow *= self.gamma
                n_actual += 1
                next_state_n = ns
                done_n = d
                if d:
                    break
            self.memory.push(state_0, action_0, n_step_reward, next_state_n, done_n, n_actual)
            buffer.popleft()

    def update(self):
        if len(self.memory) < self.batch_size:
            return None

        if self.per:
            beta = min(1.0, self.per_beta + (1.0 - self.per_beta) * self.update_count / self.per_beta_anneal_steps)
            # PER returns 8 values: states, actions, rewards, next_states, dones, indices, weights, n_actuals
            states, actions, rewards, next_states, dones, indices, weights, n_actuals = self.memory.sample(self.batch_size, beta)
            weights = torch.FloatTensor(weights).unsqueeze(1).to(self.device)
        else:
            # Standard replay returns 6 values: states, actions, rewards, next_states, dones, n_actuals
            states, actions, rewards, next_states, dones, n_actuals = self.memory.sample(self.batch_size)
            indices = None

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        n_actuals = torch.LongTensor(n_actuals).unsqueeze(1).to(self.device)  # Actual steps

        if self.network_type == 'fc':
            states = states.view(states.size(0), -1)
            next_states = next_states.view(next_states.size(0), -1)

        if self.use_amp:
            autocast_context = torch.amp.autocast('cuda', enabled=self.use_amp)
        else:
            autocast_context = nullcontext()

        with autocast_context:
            # ===== Current Q value calculation =====
            current_q = self.policy_net(states).gather(1, actions)
            if self.clipped_double:
                current_q2 = self.policy_net2(states).gather(1, actions)

            # ===== Target Q value calculation =====
            with torch.no_grad():
                if self.clipped_double:
                    # Use first policy network to select actions
                    next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                    # Evaluate the Q value of that action using both target networks
                    next_q1 = self.target_net(next_states).gather(1, next_actions)
                    next_q2 = self.target_net2(next_states).gather(1, next_actions)
                    # Take the minimum of the two Q values as the target
                    next_q = torch.min(next_q1, next_q2)
                elif self.double_dqn:
                    # Standard Double DQN: use policy network to select actions, target network to compute values
                    next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                    next_q = self.target_net(next_states).gather(1, next_actions)
                else:
                    # Standard DQN
                    next_q = self.target_net(next_states).max(1, keepdim=True)[0]

                # Compute discount factor based on actual steps
                discounts = torch.pow(self.gamma, n_actuals.float())
                target_q = rewards + discounts * next_q * (1 - dones)

            if self.huber_loss:
                loss_func = nn.SmoothL1Loss(reduction='none')
            else:
                loss_func = nn.MSELoss(reduction='none')

            # ===== Loss calculation =====
            if self.clipped_double:
                loss1 = loss_func(current_q, target_q)  # Shape [batch_size, 1]
                loss2 = loss_func(current_q2, target_q)
                loss = loss1 + loss2  # Shape [batch_size, 1]
            else:
                loss = loss_func(current_q, target_q)  # Shape [batch_size, 1]

            if self.per:
                loss = (weights * loss).mean()  # Weighted average
            else:
                loss = loss.mean()

            # ===== Backpropagation and optimization =====
            self.optimizer.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss).backward()
                # Unscale before gradient clipping
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip:
                    params = list(self.policy_net.parameters())
                    if self.clipped_double:
                        params += list(self.policy_net2.parameters())
                    torch.nn.utils.clip_grad_norm_(params, self.grad_clip_max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip:
                    params = list(self.policy_net.parameters())
                    if self.clipped_double:
                        params += list(self.policy_net2.parameters())
                    torch.nn.utils.clip_grad_norm_(params, self.grad_clip_max_norm)
                self.optimizer.step()

        # Update priorities
        if self.per and indices is not None:
            td_errors1 = (target_q - current_q).detach().cpu().numpy().flatten()
            if self.clipped_double:
                td_errors2 = (target_q - current_q2).detach().cpu().numpy().flatten()
                td_errors = (td_errors1 + td_errors2) / 2
            else:
                td_errors = td_errors1
            self.memory.update_priorities(indices, td_errors)

        self.update_count += 1
        if self.update_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            if self.clipped_double:
                self.target_net2.load_state_dict(self.policy_net2.state_dict())

        if self.epsilon > self.epsilon_min and not self.noisy_net:
            self.epsilon *= self.epsilon_decay

        return loss.item()

    @staticmethod
    def adapt_state_dict_keys(state_dict, model):
        """
        Adjust state_dict keys to fit the current model.
        If the current model is compiled (has _orig_mod attribute), keep the _orig_mod. prefix;
        otherwise remove the prefix if it exists.
        """
        # Determine if the current model is a compiled OptimizedModule
        is_compiled = hasattr(model, '_orig_mod')
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('_orig_mod.'):
                if is_compiled:
                    # Compiled model expects the prefix
                    new_state_dict[key] = value
                else:
                    # Standard model needs to remove the prefix
                    new_state_dict[key[10:]] = value
            else:
                if is_compiled:
                    # Compiled model expects the prefix, but checkpoint doesn't have it, add prefix (usually doesn't happen, keep original key)
                    new_state_dict['_orig_mod.' + key] = value
                else:
                    new_state_dict[key] = value
        return new_state_dict

    def save_checkpoint(self, filename, rewards_history=None, loss_history=None, episode=None):
        """Save complete agent state, including training history (same as before)"""
        checkpoint = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'rewards_history': rewards_history,
            'loss_history': loss_history,
            'episode': episode,
            'update_count': self.update_count,
        }
        if self.clipped_double:
            checkpoint['policy_net2_state_dict'] = self.policy_net2.state_dict()
            checkpoint['target_net2_state_dict'] = self.target_net2.state_dict()

        if self.per:
            # Save PER SumTree state (note: data stored in tuple contains n_actual)
            checkpoint['memory_tree'] = self.memory.tree.tree
            checkpoint['memory_data_full'] = self.memory.tree.data.copy()
            checkpoint['memory_write'] = self.memory.tree.write
            checkpoint['memory_n_entries'] = self.memory.tree.n_entries
            checkpoint['memory_capacity'] = self.memory.capacity
        else:
            # Standard replay buffer stores tuples also containing n_actual
            checkpoint['memory'] = list(self.memory.buffer)

        checkpoint['n_step'] = self.n_step

        # Atomic write: first save to temporary file, then rename to replace original file
        temp_filename = filename + '.tmp'
        torch.save(checkpoint, temp_filename)
        # If original file exists, delete it first (avoid rename conflict)
        if os.path.exists(filename):
            os.remove(filename)
        os.rename(temp_filename, filename)
        print(f"Checkpoint saved to {filename} (episode: {episode})")

    def load_checkpoint(self, filename):
        checkpoint = torch.load(filename, map_location=self.device, weights_only=False)
        # ===== Add input channel compatibility check (for frame stacking) =====
        if self.network_type == 'cnn':
            state_dict_cnn = checkpoint['policy_net_state_dict']
            # Find the key of the first convolutional layer weight (may have _orig_mod. prefix)
            conv_key = None
            for key in state_dict_cnn.keys():
                if key.endswith('.weight') and ('conv' in key or 'conv.' in key) and len(state_dict_cnn[key].shape) == 4:
                    conv_key = key
                    break
            if conv_key is None:
                print("Error: No convolutional layer weight found in checkpoint, please ensure network type matches.")
                sys.exit(1)
            saved_in_channels = state_dict_cnn[conv_key].size(1)
            current_in_channels = self.policy_net.conv[0].in_channels
            if saved_in_channels != current_in_channels:
                print(f"Warning: Checkpoint input channels ({saved_in_channels}) do not match current configuration ({current_in_channels}).")
                print("   This may be due to a change in frame stacking configuration (frame_stack). Please ensure configurations are consistent, or retrain.")
                sys.exit(1)
        else:  # fc
            state_dict_fc = checkpoint['policy_net_state_dict']
            # Dynamically find the key of the first linear layer weight (may have _orig_mod. prefix)
            linear_key = None
            for key in state_dict_fc.keys():
                if len(state_dict_fc[key].shape) == 2:
                    linear_key = key
                    break
            if linear_key is None:
                print("Error: No linear layer weight found in checkpoint, please ensure network type matches.")
                sys.exit(1)
            saved_input_dim = state_dict_fc[linear_key].size(1)

            # Get the input dimension of the current network's first linear layer
            current_input_dim = None
            for module in self.policy_net.modules():
                if isinstance(module, (nn.Linear, NoisyLinear)):
                    current_input_dim = module.in_features
                    break
            if saved_input_dim != current_input_dim:
                print(f"Warning: Checkpoint input dimension ({saved_input_dim}) does not match current configuration ({current_input_dim}).")
                print("   This may be due to a change in frame stacking configuration (frame_stack). Please ensure configurations are consistent, or retrain.")
                sys.exit(1)

        adapted_policy = self.adapt_state_dict_keys(checkpoint['policy_net_state_dict'], self.policy_net)
        self.policy_net.load_state_dict(adapted_policy)

        adapted_target = self.adapt_state_dict_keys(checkpoint['target_net_state_dict'], self.target_net)
        self.target_net.load_state_dict(adapted_target)

        if self.clipped_double and 'policy_net2_state_dict' in checkpoint:
            adapted_policy2 = self.adapt_state_dict_keys(checkpoint['policy_net2_state_dict'], self.policy_net2)
            self.policy_net2.load_state_dict(adapted_policy2)
            adapted_target2 = self.adapt_state_dict_keys(checkpoint['target_net2_state_dict'], self.target_net2)
            self.target_net2.load_state_dict(adapted_target2)

        if self.per:
            saved_capacity = checkpoint.get('memory_capacity', self.memory.capacity)
            if saved_capacity != self.memory.capacity:
                print(
                    f"Warning: Checkpoint memory capacity ({saved_capacity}) does not match current configuration ({self.memory.capacity}), will ignore memory data and use new empty memory.")
                # Recreate buffer with default capacity (keep current configuration)
                self.memory = PrioritizedReplayBuffer(self.memory.capacity, alpha=self.per_alpha)
            else:
                self.memory = PrioritizedReplayBuffer(saved_capacity, alpha=self.per_alpha)
                self.memory.tree.tree = checkpoint['memory_tree']
                self.memory.tree.write = checkpoint['memory_write']
                self.memory.tree.n_entries = checkpoint['memory_n_entries']
                self.memory.tree.data = checkpoint['memory_data_full'].copy()
        else:
            memory_list = checkpoint['memory']
            saved_len = len(memory_list)
            if saved_len > self.memory.buffer.maxlen:
                print(
                    f"Warning: Checkpoint memory size ({saved_len}) exceeds current capacity ({self.memory.buffer.maxlen}), will truncate to capacity limit.")
            self.memory.buffer = deque(memory_list, maxlen=self.memory.buffer.maxlen)

        saved_n_step = checkpoint.get('n_step', self.n_step)  # Default to current value, for compatibility with old checkpoints
        if saved_n_step != self.n_step:
            print(f"Warning: Checkpoint n_step ({saved_n_step}) does not match current configuration ({self.n_step}), memory data may be inconsistent.")

        rewards_history = checkpoint.get('rewards_history', [])
        loss_history = checkpoint.get('loss_history', [])
        episode = checkpoint.get('episode', 0)
        start_episode = episode + 1
        print(f"Restored checkpoint from {filename}, trained {episode} episodes")
        return rewards_history, loss_history, start_episode
