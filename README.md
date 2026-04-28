# Snake RL

Deep Q-Network (DQN) based Snake AI. The AI learns to move, eat, and avoid obstacles autonomously in a grid environment through reinforcement learning. Supports fully connected/convolutional networks, Double DQN, Dueling DQN, Prioritized Experience Replay (PER), NoisyNet, multi-step learning, frame stacking, Automatic Mixed Precision (AMP), torch.compile acceleration, multi-environment parallel sampling, and Clipped Double Q-learning. **Trained models can be exported to TorchScript or ONNX format for cross-platform deployment**.

## Features

- **Pure Python implementation**, minimal dependencies, easy to understand and modify
- **Supports two network architectures**: Fully Connected (FC) and Convolutional (CNN), CNN is more suitable for larger grids
- **Integrates multiple advanced techniques**:
  - Double DQN / Clipped Double Q-learning (mitigates overestimation)
  - Dueling DQN (separates state value and action advantage)
  - Prioritized Experience Replay (PER, improves sample efficiency)
  - Multi-step learning (n-step return, accelerates reward propagation)
  - NoisyNet (adaptive exploration, replaces epsilon-greedy)
  - Frame Stacking (provides temporal information, helps perceive motion direction)
  - Automatic Mixed Precision (AMP): Accelerates training on CUDA-enabled devices, reduces memory usage
  - torch.compile acceleration: PyTorch 2.0+ just-in-time compilation, improves forward/backward speed (auto-degrades, cross-platform compatible)
  - Multi-environment parallel sampling: Runs multiple environments simultaneously, greatly improves data collection efficiency
  - Gradient clipping (prevents gradient explosion)
  - Huber Loss (more robust to outlier errors)
- **Experience replay buffer** + **target network**, conforms to standard DQN implementation
- **Unified reward scaling**, keeps Q-values within reasonable range, avoids overestimation
- **Complete training pipeline**:
  - Automatic checkpoint saving (resume training, high compatibility)
  - TensorBoard real-time monitoring of rewards, loss, epsilon, Q-value distribution
  - Periodic model saving, generates reward curve plot after training
- **Visualization testing**: Load trained model, watch AI play the game
- **Detailed statistics tools**: Outputs JSON reports during testing, containing per-episode death reasons, penalty/reward counts and cumulative values for in-depth model behavior analysis
- **Model export**: Supports exporting trained policy network to **TorchScript** or **ONNX** format for production environment deployment (C++, Java, mobile, etc.). Can specify any checkpoint file during export, automatically prints model input shape and network architecture

## Installation

### Requirements
- Python 3.7+
- PyTorch (2.0+ recommended for full AMP and torch.compile support)
- Pygame
- NumPy
- TensorBoard (optional, for visualizing training curves)
- Matplotlib (optional, for plotting final curves)
- onnxruntime (optional, only needed for ONNX model validation)

### Using Conda (Recommended)

The project root directory provides a cross-platform `environment.yml` file that installs all dependencies using pure pip, usable on both Windows and Linux.

```yaml
name: snake_rl
channels:
  - defaults
  - conda-forge
dependencies:
  - python=3.10
  - pip
  - pip:
      - absl-py==2.4.0
      - contourpy==1.3.2
      - cycler==0.12.1
      - datetime==6.0
      - filelock==3.25.0
      - fonttools==4.61.1
      - fsspec==2026.2.0
      - grpcio==1.78.0
      - jinja2==3.1.6
      - kiwisolver==1.4.9
      - markdown==3.10.2
      - markupsafe==3.0.3
      - matplotlib==3.10.8
      - mpmath==1.3.0
      - networkx==3.4.2
      - numpy==2.2.6
      - pillow==12.1.1
      - protobuf==7.34.0
      - pygame==2.6.1
      - pyparsing==3.3.2
      - python-dateutil==2.9.0.post0
      - pytz==2026.1.post1
      - six==1.17.0
      - sympy==1.14.0
      - tensorboard==2.20.0
      - tensorboard-data-server==0.7.2
      - torch==2.10.0
      - torchvision==0.25.0
      - typing-extensions==4.15.0
      - werkzeug==3.1.6
      - zope-interface==8.2
```

Create environment:
```bash
conda env create -f environment.yml
conda activate snake_rl
```

> For GPU acceleration, manually install CUDA version of PyTorch after creating the environment (choose based on your CUDA version):
> ```bash
> # For example CUDA 12.6
> pip install torch==2.10.0+cu126 torchvision==0.25.0+cu126 --index-url https://download.pytorch.org/whl/cu126
> ```

### Using pip

If not using Conda, you can also install core dependencies directly via pip:

```bash
pip install torch pygame numpy tensorboard matplotlib
# For GPU version, replace torch installation command with CUDA version above
# For ONNX export, additionally install onnxruntime
# For Windows: If compilation acceleration is needed, install triton-windows
```

> This method installs only the main packages; versions may differ slightly from the development environment, but core functionality is not affected.

## Quick Start

### 1. Train the AI
```bash
python train.py
```
The training process will automatically:
- Create `checkpoints/` folder, save checkpoints, models, and logs
- Start TensorBoard (default port 6006), view real-time curves in browser
- Save checkpoint every 1000 episodes, save model every 5000 episodes (default values, configurable)
- Generate final model `snake_dqn_final.pth` and reward curve plot `reward_curve.png` after training

### 2. Test the trained model
```bash
python test.py
```
Loads `checkpoints/snake_dqn_final.pth` by default. During testing, a Pygame window will pop up showing the snake gameplay, and a detailed JSON statistics report will be generated in `checkpoints/test_results/`.

### 3. Export model (TorchScript / ONNX)
After training, use `export.py` to export the policy network to deployment formats:

```bash
# Export to TorchScript (default)
python export.py

# Export to ONNX
python export.py --format onnx

# Specify output path
python export.py --format torchscript --output my_model.pt

# Specify ONNX opset version (default 14)
python export.py --format onnx --opset 17

# Export specified model file (e.g., intermediate checkpoint)
python export.py --model checkpoints/snake_dqn_ep5000.pth
```

Exported files are saved in the `checkpoints/` directory by default (TorchScript: `snake_rl_ts.pt`, ONNX: `snake_rl.onnx`). During export, the model input shape and network architecture are automatically printed for configuration verification. If `onnxruntime` is installed, ONNX export will automatically perform a simple validation.

## Comparison Experiment

The project provides an A* pathfinding snake agent `astar_snake.py` for performance comparison with the DQN model.

### Run A* Snake
```bash
python astar_snake.py
```
Runs 10 episodes by default (same as `test.py`) and outputs detailed statistics (including average reward, score, steps, and various penalty counts). Test results are automatically saved to the `checkpoints/test_results/` directory for easy comparison with DQN results.

### Compare with DQN
Run separately:
```bash
python test.py          # Test DQN model
python astar_snake.py   # Test A* algorithm
```
Then compare the two JSON output files' average scores, maximum snake lengths, death reason distributions, etc., to intuitively see DQN's advantages in long snake stages and complex terrains.

## Configuration

All hyperparameters are centrally managed in `config.py`. You can adjust them as needed:

| Parameter | Description | Default |
|-----------|-------------|---------|
| **Environment & Action** | | |
| `grid_size` | Game grid size (e.g., 15 means 15x15) | 15 |
| `input_channels` | State channels (snake body + food) | 2 |
| `n_actions` | Number of actions (up, down, left, right) | 4 |
| **Network Architecture** | | |
| `network_type` | Network type: 'fc' or 'cnn' | 'cnn' |
| `fc_hidden_dim` | Fully connected hidden layer dimension (fc only) | 256 |
| `cnn_channels` | Convolutional layer channels (three conv layers) | [32, 64, 64] |
| `cnn_kernel_size` | Kernel size for convolutions | 3 |
| **Core Training** | | |
| `lr` | Learning rate | 5e-5 |
| `gamma` | Discount factor | 0.99 |
| `epsilon` | Initial exploration rate | 1.0 |
| `epsilon_min` | Minimum exploration rate | 0.2 |
| `epsilon_decay` | Exploration rate decay coefficient (per step) | 0.999 |
| `buffer_capacity` | Experience replay buffer capacity | 50000 |
| `batch_size` | Training batch size | 128 |
| `target_update` | Target network update frequency (steps) | 200 |
| **Advanced Techniques** | | |
| `double_dqn` | Enable Double DQN | True |
| `dueling_dqn` | Enable Dueling DQN | True |
| `per` | Enable Prioritized Experience Replay (PER) | True |
| `per_alpha` | Priority exponent (0=uniform, 1=full priority) | 0.4 |
| `per_beta` | Initial importance sampling weight | 0.4 |
| `per_beta_anneal_steps` | Total steps for beta annealing | 50000 |
| `grad_clip` | Enable gradient clipping | True |
| `grad_clip_max_norm` | Maximum norm for gradient clipping | 0.5 |
| `clipped_double` | Enable Clipped Double Q-learning (use two Q networks, take minimum) | True |
| `huber_loss` | Enable Huber loss | True |
| `noisy_net` | Enable NoisyNet | True |
| `noisy_std_init` | NoisyNet initial standard deviation | 0.5 |
| `n_step` | Multi-step learning steps (set to 1 to disable) | 3 |
| `frame_stack` | Enable frame stacking | True |
| `frame_stack_size` | Number of frames to stack (usually 2-4 is sufficient) | 2 |
| `use_amp` | Enable automatic mixed precision training (requires CUDA support) | True |
| `amp_init_scale` | GradScaler initial scale factor | 2.0 ** 16 |
| `use_compile` | Enable torch.compile acceleration (requires PyTorch 2.0+) | True |
| `compile_mode` | torch.compile mode: 'default', 'reduce-overhead', 'max-autotune' | 'default' |
| `use_tf32` | Enable TF32 precision acceleration (CUDA only) | True |
| **Reward Function Parameters** | | |
| `reward_scale` | Reward scaling coefficient | 0.1 |
| **Snake Length Thresholds** | | |
| `survival_bonus_threshold` | Minimum snake length to trigger survival bonus | 8 |
| `short_snake_threshold` | Short snake upper bound (for segmentation) | 8 |
| `mid_snake_threshold` | Medium snake upper bound (for segmentation) | 15 |
| `long_snake_threshold` | Long snake upper bound (for segmentation, >=31 is very long) | 30 |
| **Death Penalty** | | |
| `death_penalty_base` | Base death penalty value | 0.5 |
| `death_penalty_hunger_coef` | Death penalty increase coefficient with hunger steps | 0.01 |
| `death_penalty_min` | Death penalty lower bound (absolute value) | 1.0 |
| **Distance Reward** | | |
| `distance_reward_coef` | Manhattan distance change coefficient | 0.2 |
| **Safety Coefficients** | | |
| `safety_wall` | Safety coefficient when facing wall | 0.5 |
| `safety_body` | Safety coefficient when facing snake body | 0.7 |
| `safety_none` | Safety coefficient when no obstacle ahead | 1.0 |
| **Step Penalty** | | |
| `step_penalty_short` | Short snake (<= survival_bonus_threshold) step penalty | 0.01 |
| `step_penalty_long` | Long snake (> survival_bonus_threshold) step penalty | 0.005 |
| **Long Snake Survival Bonus** | | |
| `survival_bonus` | Long snake survival bonus value | 0.003 |
| **Hunger Penalty Segmented Coefficients** | | |
| `hunger_coef_short` | Short snake (<= survival_bonus_threshold) hunger coefficient | 0.002 |
| `hunger_coef_mid` | Medium snake (survival_bonus_threshold < length <= mid_snake_threshold) hunger coefficient | 0.0015 |
| `hunger_coef_long` | Long snake (mid_snake_threshold < length <= long_snake_threshold) hunger coefficient | 0.001 |
| `hunger_coef_very_long` | Very long snake (> long_snake_threshold) hunger coefficient | 0.0005 |
| **Starvation Threshold Segmentation** | | |
| `starve_threshold_short` | Short snake (<= survival_bonus_threshold) starvation threshold | 150 |
| `starve_threshold_mid` | Medium snake (survival_bonus_threshold < length <= mid_snake_threshold) starvation threshold | 200 |
| `starve_threshold_long` | Long snake (mid_snake_threshold < length <= long_snake_threshold) starvation threshold | 250 |
| `starve_threshold_very_long` | Very long snake (> long_snake_threshold) starvation threshold | 350 |
| **Manhattan Distance Net Change Penalty** | | |
| `manhattan_penalty` | Single penalty value | 0.05 |
| `manhattan_window_short` | Short snake detection window (length <= short_snake_threshold) | 20 |
| `manhattan_window_mid` | Medium snake detection window (short_snake_threshold < length <= mid_snake_threshold) | 25 |
| `manhattan_window_long` | Long snake detection window (mid_snake_threshold < length <= long_snake_threshold) | 30 |
| `manhattan_window_very_long` | Very long snake detection window (length > long_snake_threshold) | 50 |
| `manhattan_check_interval` | Detection interval (steps) | 5 |
| **Dynamic Food Reward** | | |
| `food_reward_base` | Base food reward | 0.5 |
| `food_reward_inc` | Increment per length increase | 0.15 |
| `food_reward_max` | Maximum food reward | 1.5 |
| **First Food Bonus** | | |
| `first_bonus_coef` | Hunger step compensation coefficient | 0.01 |
| `first_bonus_max` | Maximum first bonus | 2.0 |
| **Milestone Growth Reward Generation Parameters** | | |
| `milestone_start` | Starting milestone length | 5 |
| `milestone_step` | Step size | 5 |
| `milestone_max` | Maximum milestone length (inclusive) | 50 |
| `milestone_base_reward` | Starting milestone reward | 0.1 |
| `milestone_increment` | Reward increment per step | 0.2 |
| `milestone_reward_max` | Maximum milestone reward | 0.7 |
| **Victory Reward** | | |
| `victory_reward` | Victory reward for filling the grid | 1.0 |
| **Dynamic Step Limit** | | |
| `max_steps_short` | Short snake (< short_snake_threshold) maximum steps | 400 |
| `max_steps_mid` | Medium snake (short_snake_threshold <= length < mid_snake_threshold) maximum steps | 550 |
| `max_steps_long` | Long snake (mid_snake_threshold <= length < long_snake_threshold) maximum steps | 650 |
| `max_steps_very_long` | Very long snake (>= long_snake_threshold) maximum steps | 800 |
| `max_steps_penalty` | Step limit penalty value | 0.5 |
| **Obstacle Penalties** | | |
| `wall_ahead_penalty` | Wall ahead penalty | 0.05 |
| `body_ahead_penalty` | Snake body ahead penalty | 0.02 |
| **Training Process Control** | | |
| `num_envs` | Number of parallel environments (set to 1 to disable parallelism) | 4 |
| `episodes` | Total training episodes | 100000 |
| `log_interval` | Log printing interval (episodes) | 100 |
| `save_interval` | Model save interval (episodes) | 5000 |
| `checkpoint_interval` | Checkpoint save interval (episodes) | 1000 |
| `histogram_interval` | Q-value histogram recording interval (episodes) | 1000 |
| `avg_reward_window` | Average reward calculation window size (episodes) | 100 |
| `tensorboard_port` | TensorBoard port number | 6006 |
| `test_episodes` | Number of test episodes | 10 |
| `test_delay` | Test step delay (seconds) | 0.1 |
| `save_dir` | Checkpoint and log save directory | 'checkpoints' |
| `final_model_file` | Final model filename (located in save_dir) | 'snake_dqn_final.pth' |
| `test_model_file` | Test model filename (located in save_dir) | 'snake_dqn_final.pth' |

> **Note**:
> - When `clipped_double=True`, the `double_dqn` switch is automatically overridden because Clipped Double Q-learning already incorporates the Double DQN concept.
> - Enabling/disabling frame stacking (`frame_stack`) changes the input channel count, requiring retraining or using a checkpoint with matching configuration (the code dynamically adapts and will warn/fail on mismatch).
> - Modifying any reward function parameters (including coefficient adjustments, adding new terms) will cause reward value mismatches in the experience pool, requiring retraining. However, you can accelerate convergence by loading network weights from an old checkpoint (keeping network parameters, clearing the experience pool).
> - AMP and torch.compile features require PyTorch 2.0+ for best support, but AMP still works on PyTorch 1.6+ (using older API). The code includes compatibility handling, and on Windows if `triton-windows` is missing, torch.compile will automatically degrade without errors.

## File Structure

```
.
├── agent.py          # DQN Agent: network definitions, experience replay, training logic
├── astar_snake.py    # A* pathfinding comparison baseline (for comparing with DQN performance)
├── clean.py          # Cleanup script: safely delete checkpoints directory contents
├── config.py         # All hyperparameter configuration file
├── env.py            # Snake environment (based on Pygame + NumPy)
├── export.py         # Model export script (TorchScript / ONNX), supports specifying any checkpoint
├── train.py          # Training script (with resume training, TensorBoard, multi-environment parallel)
├── test.py           # Testing script (visualized execution)
└── checkpoints/      # Directory automatically generated during training
    ├── checkpoint.pth          # Training checkpoint (for recovery)
    ├── snake_dqn_ep*.pth       # Periodically saved model parameters
    ├── snake_dqn_final.pth     # Final model
    ├── snake_rl_ts.pt          # Exported TorchScript model
    ├── snake_rl.onnx           # Exported ONNX model
    ├── training_log.csv        # Training log
    ├── reward_curve.png        # Reward curve plot
    ├── tensorboard/            # TensorBoard logs
    └── test_results/           # JSON statistics files from testing
```

## Training Monitoring

TensorBoard is automatically started during training. Visit `http://localhost:6006` to view:
- `Reward/Episode`: Total reward per episode
- `Reward/Average`: Average reward over recent N episodes (N specified by avg_reward_window parameter, default 100)
- `Loss/Episode`: Average loss per episode
- `Loss/Step`: Loss per step (additionally recorded during multi-environment training)
- `Epsilon`: Exploration rate changes (only decays when NoisyNet is not enabled)
- `Q_values`: Q-value distribution histogram (controlled by histogram_interval parameter)

## Detailed Statistics

In the JSON output file from the test script, the `total_stats` object contains the following statistical fields for in-depth model behavior analysis:

| Field | Description |
|-------|-------------|
| `step_penalty` | Number of step penalties triggered |
| `distance_reward` | Number of distance rewards triggered |
| `hunger_penalty` | Total number of hunger penalties triggered |
| `manhattan_penalty` | Total number of Manhattan penalties triggered |
| `food_eaten` | Number of times food was eaten |
| `first_food_bonus` | Number of first food bonuses triggered |
| `milestone_bonus` | Number of milestone growth rewards triggered |
| `survival_bonus` | Number of long snake survival bonuses triggered |
| `death_wall` | Number of wall collision deaths |
| `death_self` | Number of self-collision deaths |
| `death_starve` | Number of starvation deaths |
| `death_maxsteps` | Number of step limit deaths |
| `victory` | Number of victories |
| `wall_ahead_penalty` | Number of wall ahead penalties triggered |
| `body_ahead_penalty` | Number of body ahead penalties triggered |
| **Manhattan Penalty Segmented** | |
| `manhattan_penalty_short` | Number of Manhattan penalties in short snake stage |
| `manhattan_penalty_mid` | Number of Manhattan penalties in medium snake stage |
| `manhattan_penalty_long` | Number of Manhattan penalties in long snake stage |
| `manhattan_penalty_very_long` | Number of Manhattan penalties in very long snake stage |
| **Hunger Penalty Segmented** | |
| `hunger_penalty_short` | Number of hunger penalties in short snake stage |
| `hunger_penalty_mid` | Number of hunger penalties in medium snake stage |
| `hunger_penalty_long` | Number of hunger penalties in long snake stage |
| `hunger_penalty_very_long` | Number of hunger penalties in very long snake stage |
| **Cumulative Values (Raw)** | |
| `first_food_bonus_sum` | Sum of first food bonus raw values |
| `first_food_hunger_steps_sum` | Sum of hunger steps before first food bonus |
| `dynamic_food_reward_sum` | Sum of dynamic food reward raw values |
| `death_penalty_sum` | Sum of death penalty absolute values |
| `distance_reward_sum` | Sum of distance reward (with safety coefficient) actual values |
| `hunger_penalty_sum` | Sum of hunger penalty absolute values |
| `milestone_bonus_sum` | Sum of milestone growth rewards |
| `manhattan_penalty_sum` | Total cumulative Manhattan penalty value |
| `manhattan_penalty_short_sum` | Cumulative Manhattan penalty in short snake stage |
| `manhattan_penalty_mid_sum` | Cumulative Manhattan penalty in medium snake stage |
| `manhattan_penalty_long_sum` | Cumulative Manhattan penalty in long snake stage |
| `manhattan_penalty_very_long_sum` | Cumulative Manhattan penalty in very long snake stage |
| `hunger_penalty_short_sum` | Cumulative hunger penalty in short snake stage |
| `hunger_penalty_mid_sum` | Cumulative hunger penalty in medium snake stage |
| `hunger_penalty_long_sum` | Cumulative hunger penalty in long snake stage |
| `hunger_penalty_very_long_sum` | Cumulative hunger penalty in very long snake stage |

> All values are raw pre-scaling values (not multiplied by `reward_scale`) for direct comparison with configuration parameters.

## Resume Training

If training is interrupted, running `python train.py` again will automatically detect `checkpoints/checkpoint.pth` and resume training (including network parameters, optimizer, experience pool, trained episodes, etc.). The code has high compatibility; even if torch.compile causes parameter keys to have `_orig_mod.` prefix, it can still load correctly. Note: If network structure-related configurations such as frame stacking are changed, the checkpoint may fail to load and will give a clear warning.

## Algorithm Details

- **State representation**: Dual-channel grid (channel 0: snake body, channel 1: food), suitable for CNN processing. Optional frame stacking concatenates recent frames along the channel dimension, enabling the model to perceive motion direction.
- **Network**: Supports standard fully connected/convolutional networks, as well as Dueling architecture (decomposing Q-values into state value and action advantage). All linear layers can be replaced with NoisyLinear for adaptive exploration.
- **Double DQN**: Uses policy network to select actions, target network to compute Q-values, mitigating overestimation.
- **Clipped Double Q-learning**: Uses two independent Q networks, takes the minimum of the two networks when computing target values, further suppressing overestimation. **When this option is enabled, the `double_dqn` switch is automatically overridden, as the former already incorporates the core idea of the latter.**
- **Multi-step learning**: Accelerates reward propagation and reduces bias by storing n-step cumulative rewards and actual steps.
- **Prioritized Experience Replay (PER)**: Prioritizes samples based on TD error to improve learning efficiency, using importance sampling weights to correct bias.
- **Exploration strategy**: Optionally uses epsilon-greedy (with decay) or NoisyNet (parameter noise for state-dependent exploration).
- **Gradient clipping**: Prevents gradient explosion, ensuring stable training.
- **Reward scaling**: All returned rewards (including death penalties) are uniformly multiplied by `reward_scale` to keep Q-values within a reasonable range.
- **Frame stacking**: Stacks consecutive frames to provide temporal information, helping the model understand motion trends and effectively reduce circling behavior. **Note: Modifying `frame_stack` changes the input channel count, requiring retraining or using a checkpoint with matching configuration (the code dynamically adapts and will warn/fail on mismatch).**
- **Automatic Mixed Precision (AMP)**: Enables half-precision computation on CUDA devices, significantly improving training speed and reducing memory usage. Controlled by the `use_amp` switch.
- **torch.compile acceleration**: Just-in-time compilation technology provided by PyTorch 2.0+, compiles models into optimized kernels, accelerating forward/backward propagation. The code automatically handles the lack of Triton on Windows and degrades gracefully without crashing.
- **Multi-environment parallel sampling**: Runs multiple environments simultaneously, greatly improving data collection efficiency and thus accelerating training. n-step buffers are isolated by environment to ensure correctness.
- **Wall ahead penalty**: Applies a small negative reward when the cell directly in front of the snake head is a wall, guiding the AI to turn before hitting the wall.
- **Dynamic milestones**: Stage-based growth rewards are automatically generated from `milestone_*` parameters, allowing flexible adjustment of incentive intervals and sizes.

## Reward Mechanism (Raw Pre-scaling Values, Multiplied by `reward_scale` in Final Return)

| Reward/Penalty Item | Raw Calculation Formula | Trigger Condition | Notes |
|--------------------|------------------------|-------------------|-------|
| Boundary/Self-collision Death Penalty | `-death_penalty_base - death_penalty_hunger_coef * consecutive_steps_without_food`, lower bound `-death_penalty_min` | Hitting wall or self | Worsens with hunger steps, reaches lower bound at 50 hunger steps |
| Distance Reward | `(old_manhattan_distance - new_manhattan_distance) * distance_reward_coef` | Each move with distance change | Guides AI toward food |
| Safety Coefficient (positive only) | If moving toward food, distance reward multiplied by safety coefficient | Based on obstacle type ahead | Wall: `safety_wall`, Snake body: `safety_body`, Clear: `safety_none` |
| Base Step Penalty | Length <= survival_bonus_threshold: `-step_penalty_short`<br>Length > survival_bonus_threshold: `-step_penalty_long` | Each move | Encourages efficient movement, more lenient for long snakes |
| Long Snake Survival Bonus | `+survival_bonus` | Each step (only when length > survival_bonus_threshold) | Offsets some penalties |
| Hunger Penalty | Segmented by length:<br> Length <= survival_bonus_threshold: `hunger_coef_short * consecutive_steps_without_food`<br> survival_bonus_threshold < length <= mid_snake_threshold: `hunger_coef_mid * consecutive_steps_without_food`<br> mid_snake_threshold < length <= long_snake_threshold: `hunger_coef_long * consecutive_steps_without_food`<br> Length > long_snake_threshold: `hunger_coef_very_long * consecutive_steps_without_food` | Each step without food | Heavy penalty for short snakes, very light for very long snakes |
| Starvation Penalty | `-death_penalty_min` | Consecutive steps without food exceeds corresponding threshold:<br> Length <= survival_bonus_threshold: `starve_threshold_short`<br> survival_bonus_threshold < length <= mid_snake_threshold: `starve_threshold_mid`<br> mid_snake_threshold < length <= long_snake_threshold: `starve_threshold_long`<br> Length > long_snake_threshold: `starve_threshold_very_long` | Forcefully ends episode |
| Manhattan Distance Net Change Penalty | `-manhattan_penalty` | **Length <= short_snake_threshold**: Net decrease < 1 grid within `manhattan_window_short` steps<br>**short_snake_threshold < length <= mid_snake_threshold**: Net decrease < 1 grid within `manhattan_window_mid` steps<br>**mid_snake_threshold < length <= long_snake_threshold**: Net decrease < 1 grid within `manhattan_window_long` steps<br>**Length > long_snake_threshold**: Net decrease < 1 grid within `manhattan_window_very_long` steps | Detected every `manhattan_check_interval` steps, suppresses ineffective circling |
| Dynamic Food Reward | `food_reward_base + food_reward_inc * (length - 3)`, capped at `food_reward_max` | Snake head moves to food position | Food more valuable for longer snakes |
| First Food Bonus | `min(first_bonus_coef * hunger_steps_before_food, first_bonus_max)` | First time eating food in an episode | Incentivizes finding first food quickly |
| Milestone Growth Reward | Dynamically generated from `milestone_*` parameters, triggered when reaching specific lengths for the first time | Length check when eating food (first time only) | Incentivizes continuous growth |
| Victory Reward | `+victory_reward` | Snake fills all grid cells | Ultimate reward |
| Dynamic Step Limit Penalty | `-max_steps_penalty` | Total steps exceeds length-dependent limit:<br> Length < short_snake_threshold: `max_steps_short`<br> short_snake_threshold <= length < mid_snake_threshold: `max_steps_mid`<br> mid_snake_threshold <= length < long_snake_threshold: `max_steps_long`<br> Length >= long_snake_threshold: `max_steps_very_long` | Final safety net |
| Wall Ahead Penalty | `-wall_ahead_penalty` | Cell directly in front of snake head is a wall | Advance warning, encourages turning |
| Snake Body Ahead Penalty | `-body_ahead_penalty` | Cell directly in front of snake head is snake body | Advance warning, avoids self-collision |

> All returned rewards (including death penalties) are uniformly multiplied by `reward_scale` (currently `0.1`) before final output to keep Q-values within a reasonable range.

## FAQ

### Q: Loss doesn't decrease during training?
- Check if reward design is reasonable, try adjusting distance reward coefficient
- Reduce grid size (e.g., 10x10) for quick validation of code functionality
- Lower learning rate or increase batch size

### Q: Training is very slow?
- When using CPU, set `network_type` to 'fc' (fully connected) and reduce `grid_size`
- Reduce `cnn_channels` or use a smaller network
- Reduce frame stacking size (`frame_stack_size`)
- **Enable AMP** (`use_amp=True`) and **torch.compile** (`use_compile=True`) to significantly accelerate GPU training
- **Increase parallel environment count** (`num_envs`) to utilize multi-environment parallel sampling

### Q: How do I test with my own trained model?
**Method 1 (Recommended)**: Modify the `test_model_file` parameter in `config.py` to the model filename you want to test (located in the `checkpoints/` directory), then run:
```bash
python test.py
```
For example, to test the model saved at episode 5000, change `config.py`:
```python
'test_model_file': 'snake_dqn_final.pth'
```
to:
```python
'test_model_file': 'snake_dqn_ep5000.pth'
```
Then run `python test.py`.

**Method 2**: Temporarily modify the model path in `test.py`, but this method is not recommended as changes will be recorded by Git and easily lost.

### Q: `train.py` reports `No module named 'tensorboard'`
If TensorBoard is not needed, comment out the relevant code in `train.py`, or install it: `pip install tensorboard`.

### Q: Why does the snake not move or end immediately during testing?
The model may not have loaded correctly; check if the path is correct. You can also print Q-values during testing for debugging.

### Q: What does frame stacking do?
Frame stacking concatenates several consecutive frames of state as input to the network, enabling the model to perceive the snake head's movement direction, thus better predicting future states, reducing circling and reverse movement. Set `frame_stack` to `True` in `config.py` to enable. **Note: Enabling or disabling frame stacking changes the input channel count, but the code dynamically adapts and will handle checkpoint key prefixes automatically.**

### Q: What is the wall ahead penalty?
The wall ahead penalty applies a small negative reward when the cell directly in front of the snake head is a wall, guiding the AI to actively turn before hitting the wall, avoiding death due to being too close to the boundary. This penalty only applies during survival steps and is not double-counted in death branches.

### Q: How do I adjust milestone growth rewards?
You can modify `milestone_start`, `milestone_step`, `milestone_max`, `milestone_base_reward`, `milestone_increment`, and `milestone_reward_max` to control milestone intervals and reward magnitudes. The code automatically generates milestones from `milestone_start` to `milestone_max` at every `milestone_step` interval, with reward values starting from `milestone_base_reward` and increasing by `milestone_increment` each step, with an optional upper bound.

### Q: How do I clean the `checkpoints` directory with one command?
Run the following command to safely delete all files in the `checkpoints` directory (keeping the empty directory):
```bash
python clean.py
```
The system will list the files to be deleted and ask for confirmation. To force deletion (skip confirmation), use:
```bash
python clean.py --force
```

#### Notes
- The script only deletes files and subdirectories in the `checkpoints` directory, not the directory itself.
- Before deletion, it lists all contents and requests confirmation (unless `--force` is used), preventing accidental deletion.
- The script automatically reads the `save_dir` configuration from `config.py`, so if you have customized the save directory, it will clean correctly.

### Q: How do I enable AMP and torch.compile?
Set in `config.py`:
```python
'use_amp': True,          # Enable automatic mixed precision (requires CUDA)
'use_compile': True,      # Enable torch.compile (requires PyTorch 2.0+)
'compile_mode': 'default' # Options: 'reduce-overhead', 'max-autotune'
```
The first run will show compilation overhead, after which training speed will significantly improve. On Windows, if `triton-windows` is not installed, compilation will automatically degrade without errors.

### Q: Does multi-environment parallel training affect final results?
No. Multi-environment only affects parallel sampling; the core algorithm remains unchanged. n-step buffers are isolated by environment, and the experience pool mixes samples, so training results are consistent with single-environment training, but speed is greatly improved.

### Q: How do I run on different platforms?
The project code is cross-platform compatible:
- **Linux**: `pip install triton` for full compilation acceleration.
- **Windows**: For compilation acceleration, run `pip install triton-windows`; otherwise, it automatically degrades and still runs.
- **macOS**: Compilation acceleration is not available and will automatically degrade, but PyTorch's MPS backend can still accelerate training.

### Q: ONNX export says onnxruntime is missing?
A: `onnxruntime` is an optional dependency only used for validation after export. If you don't need validation, you can ignore the message; if you need validation, run `pip install onnxruntime`.

### Q: Do exported TorchScript models produce the same output as the original PyTorch model?
A: Yes, `torch.jit.trace` traces one forward pass and generates a computation graph. Output should be consistent with the original model for the same input. However, if the model contains control flow (e.g., if statements dependent on input), you should use `torch.jit.script` instead of `trace`. This project's network is pure feedforward, so using `trace` is safe.

> **Additional**: If the Pygame window cannot open when running tests on Linux, try installing system dependencies:
> ```bash
> sudo apt update
> sudo apt install libsdl2-2.0-0 libsdl-image1.2-dev libsdl-mixer1.2-dev libsdl-ttf2.0-dev
> ```

### Q: TensorBoard fails with `ModuleNotFoundError: No module named 'pkg_resources'`?
A: This happens when `setuptools` is too new (>= 69.0) and removed the `pkg_resources` module, which TensorBoard still uses. Fix it by downgrading `setuptools`:
```bash
pip install setuptools==68.0.0
```

## Acknowledgments

This project references classic DQN implementations and adapts them for the Snake game task. It is suitable as an introductory project for reinforcement learning and an experimentation platform.

## License

MIT License

---

Issues and Pull Requests are welcome! If you find this useful, please give it a star!
