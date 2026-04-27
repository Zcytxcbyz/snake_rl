"""
Test script
- Load trained model
- Visually run several episodes to observe AI performance
"""
from datetime import datetime
import json
from collections import defaultdict
import sys

import torch
import pygame
import time
from env import SnakeEnv
from agent import DQNAgent, NoisyLinear
from config import config
import os
import torch.nn as nn

def adapt_state_dict_keys(state_dict, model):
    is_compiled = hasattr(model, '_orig_mod')
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('_orig_mod.'):
            if is_compiled:
                new_state_dict[key] = value
            else:
                new_state_dict[key[10:]] = value
        else:
            if is_compiled:
                new_state_dict['_orig_mod.' + key] = value
            else:
                new_state_dict[key] = value
    return new_state_dict

def check_model_compatibility(model_path, agent):
    """
    Check whether the input dimension of the model file is compatible with the current agent configuration.
    If incompatible, print error and exit the program.
    """
    state_dict = torch.load(model_path, map_location=agent.device)
    network_type = agent.network_type

    if network_type == 'cnn':
        # Get input channels of the first convolutional layer from state_dict
        conv_key = 'conv.0.weight'
        if conv_key not in state_dict:
            # Try other possible keys (in case future network structure changes)
            for key in state_dict.keys():
                if 'conv' in key and 'weight' in key and len(state_dict[key].shape) == 4:
                    conv_key = key
                    break
        saved_in_channels = state_dict[conv_key].size(1)
        current_in_channels = agent.policy_net.conv[0].in_channels
        if saved_in_channels != current_in_channels:
            print(f"Error: Model input channels ({saved_in_channels}) do not match current configuration ({current_in_channels}).")
            print("   This may be due to a change in frame stacking configuration (frame_stack). Please ensure test configuration matches training configuration.")
            sys.exit(1)
    else:  # fc
        # Find the key of the first linear layer weight from state_dict (may have _orig_mod. prefix)
        linear_key = None
        for key in state_dict.keys():
            if len(state_dict[key].shape) == 2:  # Linear layer weight matrix
                linear_key = key
                break
        if linear_key is None:
            print("Error: No linear layer weight found in checkpoint, please ensure network type matches.")
            sys.exit(1)
        saved_input_dim = state_dict[linear_key].size(1)
        # Get the input dimension of the current network's first linear layer
        current_input_dim = None
        for module in agent.policy_net.modules():
            if isinstance(module, (nn.Linear, NoisyLinear)):
                current_input_dim = module.in_features
                break
        if saved_input_dim is not None and current_input_dim is not None:
            if saved_input_dim != current_input_dim:
                print(f"Error: Model input dimension ({saved_input_dim}) does not match current configuration ({current_input_dim}).")
                print("   This may be due to a change in frame stacking configuration (frame_stack). Please ensure test configuration matches training configuration.")
                sys.exit(1)

def test(model_path, episodes=None, delay=None):
    if episodes is None:
        episodes = config['test_episodes']
    if delay is None:
        delay = config['test_delay']

    env = SnakeEnv(
        grid_size=config['grid_size'],
        render=True,
        frame_stack=config.get('frame_stack', False),
        frame_stack_size=config.get('frame_stack_size', 4)
    )
    # Set epsilon to 0 during testing (no exploration)
    test_config = config.copy()
    test_config['epsilon'] = 0.0
    agent = DQNAgent(test_config)

    # Check model compatibility
    check_model_compatibility(model_path, agent)

    # Load model weights
    state_dict = torch.load(model_path, map_location=agent.device)
    adapted_state_dict = adapt_state_dict_keys(state_dict, agent.policy_net)
    agent.policy_net.load_state_dict(adapted_state_dict)
    agent.policy_net.eval()

    print(f"Starting test with model: {model_path}")

    # Cumulative statistics
    total_stats = defaultdict(int)
    total_reward = 0.0
    total_score = 0
    total_steps = 0
    episodes_data = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        episode_reward = 0
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return
            action = agent.act(state, eval_mode=True)
            state, reward, done = env.step(action)
            env.render()
            episode_reward += reward
            time.sleep(delay)
            if done:
                score = len(env.snake) - 3
                steps = env.steps
                death_reason = env.death_reason
                stats = env.stats.copy()   # Copy current episode statistics
                print(f"Episode {ep} finished, reward: {episode_reward:.2f}, score: {score}, steps: {steps}, death: {death_reason}")

                # Cumulative
                total_reward += episode_reward
                total_score += score
                total_steps += steps
                for key, value in stats.items():
                    total_stats[key] += value

                # Save detailed data for this episode (optional)
                episodes_data.append({
                    'episode': ep,
                    'reward': episode_reward,
                    'score': score,
                    'steps': steps,
                    'death_reason': death_reason,
                    'stats': stats
                })
                break
        time.sleep(1)
    env.close()

    # Calculate averages
    avg_reward = total_reward / episodes
    avg_score = total_score / episodes
    avg_steps = total_steps / episodes

    # Build summary JSON
    summary = {
        'model': model_path,
        'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'episodes': episodes,
        'average_reward': avg_reward,
        'average_score': avg_score,
        'average_steps': avg_steps,
        'total_stats': dict(total_stats),
        'per_episode': episodes_data   # Can be removed to save space
    }

    # Determine output directory
    save_dir = config.get('save_dir', 'checkpoints')
    test_results_dir = os.path.join(save_dir, 'test_results')
    os.makedirs(test_results_dir, exist_ok=True)

    # Generate filename (includes timestamp to avoid overwriting)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_filename = os.path.join(test_results_dir, f'test_results_{timestamp}.json')

    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nTest statistics saved to: {json_filename}")
    print("Test finished.")


if __name__ == "__main__":
    save_dir = config.get('save_dir', 'checkpoints')
    test_model_file = config.get('test_model_file', 'snake_dqn_final.pth')
    model_path = os.path.join(save_dir, test_model_file)
    test(model_path)
