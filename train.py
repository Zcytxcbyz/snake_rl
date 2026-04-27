from torch.utils.tensorboard import SummaryWriter
from env import SnakeEnv
from agent import DQNAgent
from config import config
import torch
import numpy as np
import matplotlib.pyplot as plt
import csv
import subprocess
import webbrowser
import time
import os
import sys
import signal
import atexit

# Enable TensorFloat32 acceleration if available
if config.get('use_tf32', True) and hasattr(torch, 'set_float32_matmul_precision'):
    torch.set_float32_matmul_precision('high')
    print("TF32 precision acceleration enabled")
else:
    print("TF32 acceleration not enabled (disabled in config or current PyTorch version does not support it)")

def cleanup():
    if tb_process:
        tb_process.terminate()
atexit.register(cleanup)

# Define save directory
save_dir = config.get('save_dir', 'checkpoints')
os.makedirs(save_dir, exist_ok=True)

# Global variables
current_episode = 1      # Completed episodes (cumulative across all environments)
tb_process = None

def start_tensorboard(logdir='runs', port=6006, auto_open=True):
    """Start TensorBoard background process"""
    try:
        process = subprocess.Popen(
            [sys.executable, '-m', 'tensorboard.main', '--logdir', logdir, '--port', str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print(f"TensorBoard started, visit http://localhost:{port}")
        if auto_open:
            time.sleep(3)
            webbrowser.open(f'http://localhost:{port}')
        return process
    except Exception as e:
        print(f"Failed to start TensorBoard: {e}")
        return None

def train():
    global current_episode, tb_process
    # Build full paths
    checkpoint_path = os.path.join(save_dir, 'checkpoint.pth')
    log_file = os.path.join(save_dir, 'training_log.csv')

    # Initialize environments
    num_envs = config.get('num_envs', 1)
    envs = [SnakeEnv(
        grid_size=config['grid_size'],
        render=False,
        frame_stack=config.get('frame_stack', False),
        frame_stack_size=config.get('frame_stack_size', 4)
    ) for _ in range(num_envs)]

    agent = DQNAgent(config)

    rewards_history = []      # Rewards of all completed episodes
    loss_history = []         # Average loss per episode (optional)
    start_episode = 1

    if os.path.exists(checkpoint_path):
        print("Checkpoint found, restoring...")
        rewards_history, loss_history, start_episode = agent.load_checkpoint(checkpoint_path)
        current_episode = start_episode - 1   # Completed episodes

    writer = SummaryWriter(log_dir=os.path.join(save_dir, 'tensorboard'))

    # CSV log
    file_mode = 'a' if start_episode > 1 else 'w'
    with open(log_file, file_mode, newline='') as f:
        writer_csv = csv.writer(f)
        if file_mode == 'w':
            writer_csv.writerow(['episode', 'avg_reward', 'avg_loss', 'epsilon'])

    # Signal handling, catch Ctrl+C
    def signal_handler(sig, frame):
        print("\nInterrupt detected, saving checkpoint...")
        agent.save_checkpoint(checkpoint_path, rewards_history, loss_history, current_episode)
        writer.close()
        if tb_process:
            tb_process.terminate()
            print("TensorBoard closed")
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)

    # Multi-environment state initialization
    states = [env.reset() for env in envs]
    dones = [False] * num_envs
    episode_rewards = [0.0] * num_envs
    episode_steps = [0] * num_envs
    # Optional: record losses per environment for episode average calculation
    episode_losses = [[] for _ in range(num_envs)]

    total_episodes_target = config['episodes']   # Target total episodes
    print("Starting training...")

    while current_episode < total_episodes_target:
        # Get active environment indices
        active_indices = [i for i, done in enumerate(dones) if not done]
        if not active_indices:
            # All environments ended simultaneously (rare), reset all
            for i in range(num_envs):
                states[i] = envs[i].reset()
                dones[i] = False
                episode_rewards[i] = 0.0
                episode_steps[i] = 0
                episode_losses[i].clear()
            active_indices = list(range(num_envs))

        # Select actions for active environments (supports batch processing)
        if len(active_indices) == 1:
            # Single environment, use original act method
            actions = [agent.act(states[i]) for i in active_indices]
        else:
            batch_states = [states[i] for i in active_indices]
            actions = agent.act_batch(batch_states)

        # Execute steps
        for idx, i in enumerate(active_indices):
            action = actions[idx]
            next_state, reward, done = envs[i].step(action)
            agent.push(states[i], action, reward, next_state, done, env_id=i)
            states[i] = next_state
            episode_rewards[i] += reward
            episode_steps[i] += 1
            dones[i] = done

            if done:
                # An episode ended
                current_episode += 1
                rewards_history.append(episode_rewards[i])
                writer.add_scalar('Reward/Episode', episode_rewards[i], current_episode)

                # Calculate average loss for this episode (if losses were recorded)
                if episode_losses[i]:
                    avg_loss_ep = np.mean(episode_losses[i])
                    loss_history.append(avg_loss_ep)
                    writer.add_scalar('Loss/Episode', avg_loss_ep, current_episode)
                    episode_losses[i].clear()

                # Moving average reward
                avg_reward = np.mean(rewards_history[-config['avg_reward_window']:])
                writer.add_scalar('Reward/Average', avg_reward, current_episode)
                writer.add_scalar('Epsilon', agent.epsilon, current_episode)

                # Print log (every log_interval episodes)
                if current_episode % config['log_interval'] == 0:
                    avg_reward_log = np.mean(rewards_history[-config['log_interval']:])
                    avg_loss_log = np.mean(loss_history[-config['log_interval']:]) if loss_history else 0
                    print(f"Total Episodes {current_episode}/{total_episodes_target} | "
                          f"Avg Reward: {avg_reward_log:.2f} | Loss: {avg_loss_log:.4f} | "
                          f"Epsilon: {agent.epsilon:.3f}")
                    # Write to CSV
                    with open(log_file, 'a', newline='') as f:
                        csv_writer = csv.writer(f)
                        csv_writer.writerow([current_episode, avg_reward_log, avg_loss_log, agent.epsilon])

                # Reset this environment
                states[i] = envs[i].reset()
                dones[i] = False
                episode_rewards[i] = 0.0
                episode_steps[i] = 0

                if current_episode > 0 and current_episode % config.get('histogram_interval', 1000) == 0 and len(agent.memory) >= agent.batch_size:
                    if agent.per:
                        current_beta = min(1.0, agent.per_beta + (1.0 - agent.per_beta) * agent.update_count / agent.per_beta_anneal_steps)
                        states_sample = agent.memory.sample(agent.batch_size, current_beta)[0]
                    else:
                        states_sample, _, _, _, _, _ = agent.memory.sample(agent.batch_size)
                    states_t = torch.FloatTensor(states_sample).to(agent.device)
                    if agent.network_type == 'fc':
                        states_t = states_t.view(states_t.size(0), -1)
                    with torch.no_grad():
                        q_vals = agent.policy_net(states_t).cpu().numpy()
                    writer.add_histogram('Q_values', q_vals, current_episode)

                # Periodically save checkpoint (based on completed episodes)
                if current_episode % config.get('checkpoint_interval', 100) == 0 and current_episode > 0:
                    agent.save_checkpoint(checkpoint_path, rewards_history, loss_history, current_episode)

                # Periodically save model
                if current_episode % config['save_interval'] == 0 and current_episode > 0:
                    model_path = os.path.join(save_dir, f'snake_dqn_ep{current_episode}.pth')
                    torch.save(agent.policy_net.state_dict(), model_path)
                    print(f"Model saved as {model_path}")

        # Perform training update each step
        loss = agent.update()
        if loss is not None:
            # Record loss to the loss list of each active environment (for later episode average)
            for i in active_indices:
                episode_losses[i].append(loss)
            # Also record step loss to TensorBoard (optional)
            writer.add_scalar('Loss/Step', loss, agent.update_count)

    # Training finished
    final_model_path = os.path.join(save_dir, config.get('final_model_file', 'snake_dqn_final.pth'))
    torch.save(agent.policy_net.state_dict(), final_model_path)
    print(f"Training complete! Final model saved as {final_model_path}")
    writer.close()

    # Plot reward curve
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, alpha=0.6, label='Episode Reward')
    window = config['avg_reward_window']
    if len(rewards_history) >= window:
        moving_avg = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(rewards_history)), moving_avg, 'r', label=f'{window}-episode Moving Average')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Reward Curve')
    plt.legend()
    plt.savefig(os.path.join(save_dir, 'reward_curve.png'))
    plt.show()

if __name__ == "__main__":
    tb_process = start_tensorboard(
        logdir=os.path.join(save_dir, 'tensorboard'),
        port=config.get('tensorboard_port', 6006)
    )
    train()
    if tb_process:
        tb_process.terminate()
