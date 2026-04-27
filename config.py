"""
Hyperparameter configuration file
All tunable parameters are centralized here for easy modification and comparative experiments
"""
config = {
    # ---------- Environment and Action Dimensions ----------
    'input_channels': 2,        # State channels: 0 snake body, 1 food
    'grid_size': 15,            # Game grid size (e.g., 15 means 15x15)
    'n_actions': 4,             # Number of actions: 0 up, 1 down, 2 left, 3 right

    # ---------- Network Architecture ----------
    'network_type': 'cnn',      # 'fc' (fully connected) or 'cnn' (convolutional)
    'fc_hidden_dim': 256,       # Fully connected hidden layer dimension (fc only)
    'cnn_channels': [32, 64, 64],  # Convolutional layer channels (three conv layers)
    'cnn_kernel_size': 3,       # Kernel size for convolutions

    # ---------- Core Training Parameters ----------
    'lr': 5e-5,                 # Learning rate
    'gamma': 0.99,              # Discount factor
    'epsilon': 1.0,             # Initial exploration rate
    'epsilon_min': 0.2,         # Minimum exploration rate
    'epsilon_decay': 0.999,     # Exploration rate decay coefficient
    'buffer_capacity': 50000,   # Experience replay buffer capacity (larger for big grids)
    'batch_size': 128,          # Training batch size
    'target_update': 200,       # Target network update frequency (steps)

    # ---------- Advanced Techniques Switches ----------
    'double_dqn': True,          # Enable Double DQN (can be used with clipped_double, but clipped_double already includes Double idea)
    'dueling_dqn': True,         # Enable Dueling DQN
    'per': True,                 # Enable Prioritized Experience Replay (PER)
    'per_alpha': 0.4,            # Priority exponent
    'per_beta': 0.4,             # Initial importance sampling weight
    'per_beta_anneal_steps': 50000, # Beta annealing steps
    'grad_clip': True,           # Enable gradient clipping
    'grad_clip_max_norm': 0.5,   # Maximum norm for gradient clipping
    'clipped_double': True,      # Enable Clipped Double Q-learning (use two Q networks, take minimum)
    'huber_loss': True,          # Enable Huber loss
    'noisy_net': True,           # Enable NoisyNet
    'noisy_std_init': 0.5,       # NoisyNet initial standard deviation
    'n_step': 3,                 # Multi-step learning steps (set to 1 to disable)
    'frame_stack': True,         # Enable frame stacking
    'frame_stack_size': 2,       # Number of frames to stack (usually 2-4 is sufficient)
    'use_amp': True,             # Enable automatic mixed precision training (requires CUDA support)
    'amp_init_scale': 2.0 ** 16, # GradScaler initial scale factor, default 2**16
    'use_compile': True,         # Enable torch.compile (requires PyTorch 2.0+)
    'compile_mode': 'default',   # torch.compile mode: 'default', 'reduce-overhead', 'max-autotune'
    'use_tf32': True,            # Enable TF32 precision acceleration (CUDA only)

    # ---------- Reward Function Parameters ----------
    # Unified scaling coefficient
    'reward_scale': 0.1,

    # Snake length thresholds
    'survival_bonus_threshold': 8,  # Minimum snake length to trigger survival bonus
    'short_snake_threshold': 8,     # Short snake upper bound (for segmentation)
    'mid_snake_threshold': 15,      # Medium snake upper bound (for segmentation)
    'long_snake_threshold': 30,     # Long snake upper bound (for segmentation)

    # Death penalty
    'death_penalty_base': 0.5,        # Base penalty value
    'death_penalty_hunger_coef': 0.01,# Hunger step penalty coefficient
    'death_penalty_min': 1.0,         # Death penalty lower bound (absolute value, positive)

    # Distance reward
    'distance_reward_coef': 0.2,      # Manhattan distance change coefficient

    # Safety coefficients
    'safety_wall': 0.5,               # Wall ahead
    'safety_body': 0.7,               # Snake body ahead
    'safety_none': 1.0,               # No obstacle ahead

    # Step penalty
    'step_penalty_short': 0.01,       # Short snake (<=8) step penalty
    'step_penalty_long': 0.005,       # Long snake (>8) step penalty

    # Long snake survival bonus
    'survival_bonus': 0.003,          # Long snake survival bonus value

    # Hunger penalty segmented coefficients
    'hunger_coef_short': 0.002,       # Short snake (<=8) hunger coefficient
    'hunger_coef_mid': 0.0015,        # Medium snake (9~15) hunger coefficient
    'hunger_coef_long': 0.001,        # Long snake (>15) hunger coefficient
    'hunger_coef_very_long': 0.0005,  # Very long snake (>=31)

    # Starvation threshold segmentation
    'starve_threshold_short': 150,    # Short snake starvation threshold
    'starve_threshold_mid': 200,      # Medium snake starvation threshold
    'starve_threshold_long': 250,     # Long snake starvation threshold
    'starve_threshold_very_long': 350,# Very long snake starvation threshold

    # Manhattan distance net change penalty
    'manhattan_penalty': 0.05,        # Single penalty value
    'manhattan_window_short': 20,     # Short snake detection window (<= short_snake_threshold)
    'manhattan_window_mid': 25,       # Medium snake detection window (short_snake_threshold < snake length <= mid_snake_threshold)
    'manhattan_window_long': 30,      # Long snake detection window (> mid_snake_threshold)
    'manhattan_window_very_long': 50, # Very long snake detection window (> long_snake_threshold)
    'manhattan_check_interval': 5,    # Detection interval (steps)

    # Dynamic food reward
    'food_reward_base': 0.5,          # Base food reward
    'food_reward_inc': 0.15,          # Increment per length increase
    'food_reward_max': 1.5,           # Maximum food reward

    # First food bonus
    'first_bonus_coef': 0.01,         # Hunger step compensation coefficient
    'first_bonus_max': 2.0,           # Maximum first bonus

    # Milestone growth reward generation parameters
    'milestone_start': 5,              # Starting milestone length
    'milestone_step': 5,               # Step size
    'milestone_max': 50,               # Maximum milestone length (inclusive)
    'milestone_base_reward': 0.1,      # Starting milestone reward
    'milestone_increment': 0.2,        # Reward increment per step (set to 0 for constant reward)
    'milestone_reward_max': 0.7,       # Maximum milestone reward (optional, no upper bound if not set)

    # Victory reward
    'victory_reward': 1.0,             # Victory reward for filling the grid

    # Dynamic step limit
    'max_steps_short': 400,            # Short snake maximum steps
    'max_steps_mid': 550,              # Medium snake maximum steps
    'max_steps_long': 650,             # Long snake maximum steps
    'max_steps_very_long': 800,        # Very long snake maximum steps
    'max_steps_penalty': 0.5,          # Step limit penalty value

    # Obstacle penalties
    'wall_ahead_penalty': 0.05,        # Penalty when snake head faces a wall
    'body_ahead_penalty': 0.02,        # Penalty when snake head faces snake body

    # ---------- Training Process Control ----------
    'num_envs': 4,                     # Number of parallel environments (set to 1 to disable parallelism)
    'episodes': 100000,                # Total training episodes
    'log_interval': 100,               # Log printing interval (episodes)
    'save_interval': 5000,             # Model save interval (episodes)
    'checkpoint_interval': 1000,       # Checkpoint save interval (episodes)
    'histogram_interval': 1000,        # Q-value histogram recording interval (episodes)
    'avg_reward_window': 100,          # Average reward calculation window size (episodes)
    'tensorboard_port': 6006,          # TensorBoard port number
    'test_episodes': 10,               # Number of test episodes
    'test_delay': 0.1,                 # Test step delay (seconds)
    'save_dir': 'checkpoints',         # Model and checkpoint save directory
    'final_model_file': 'snake_dqn_final.pth', # Final model filename (located in save_dir)
    'test_model_file': 'snake_dqn_final.pth',  # Test model filename (located in save_dir)
}
