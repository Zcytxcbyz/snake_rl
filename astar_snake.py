#!/usr/bin/env python
"""
A* Snake AI (Comparison Baseline)
- Uses A* algorithm to plan the shortest path from snake head to food (treats snake body as obstacles)
- Moves along the path each step, random move when no path exists (or other safety strategies can be extended)
- Compares with DQN snake in the same environment, outputs detailed statistical metrics
"""
import heapq
import os
import time
import numpy as np
from collections import defaultdict
from env import SnakeEnv
from config import config
import json
from datetime import datetime

class AStarSnake:
    """A* pathfinding based snake agent"""
    def __init__(self, grid_size):
        self.grid_size = grid_size

    def _heuristic(self, a, b):
        """Manhattan distance heuristic function"""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _get_neighbors(self, pos, snake_set):
        """Returns neighboring cells in four directions, filters out cells outside boundary or on snake body"""
        x, y = pos
        neighbors = []
        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                if (nx, ny) not in snake_set:
                    neighbors.append((nx, ny))
        return neighbors

    def _astar(self, start, goal, snake_set):
        """
        A* pathfinding, returns path from start to goal (including start and end points).
        If no path exists, returns None.
        """
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self._heuristic(start, goal)}

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            for neighbor in self._get_neighbors(current, snake_set):
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        return None  # No path

    def act(self, state, snake, food):
        """
        Select action based on current state.
        Args:
            state: Environment state (same as env returns, not directly used here)
            snake: List of snake coordinates, head at the end
            food: Food coordinates
        Returns:
            action: 0 up, 1 down, 2 left, 3 right
        """
        if food is None:
            return np.random.randint(4)  # No food, random move

        head = snake[-1]
        # Treat snake body (excluding head) as obstacles
        snake_set = set(list(snake)[:-1])

        path = self._astar(head, food, snake_set)
        if path is None or len(path) < 2:
            # No path, choose a feasible random direction (avoid immediate death)
            possible = []
            for action, (dx, dy) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
                nx, ny = head[0] + dx, head[1] + dy
                if (0 <= nx < self.grid_size and 0 <= ny < self.grid_size and
                        (nx, ny) not in snake_set):
                    possible.append(action)
            if possible:
                return np.random.choice(possible)
            else:
                # No way out, choose randomly (waiting to die)
                return np.random.randint(4)
        else:
            # Path exists, next step is path[1]
            next_pos = path[1]
            dx, dy = next_pos[0] - head[0], next_pos[1] - head[1]
            if dx == -1 and dy == 0:
                return 0  # up
            elif dx == 1 and dy == 0:
                return 1  # down
            elif dx == 0 and dy == -1:
                return 2  # left
            elif dx == 0 and dy == 1:
                return 3  # right
            else:
                # Unexpected situation
                return np.random.randint(4)


def test_astar(episodes=None, delay=0):
    """Test A* snake, runs several episodes and outputs detailed statistics"""
    if episodes is None:
        episodes = config['test_episodes']
    env = SnakeEnv(grid_size=config['grid_size'], render=(delay > 0))
    agent = AStarSnake(config['grid_size'])

    # Cumulative statistics, using same structure as test.py
    total_stats = defaultdict(int)
    total_reward = 0.0
    total_score = 0
    total_steps = 0
    episodes_data = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        episode_reward = 0
        while True:
            action = agent.act(state, env.snake, env.food)
            state, reward, done = env.step(action)
            episode_reward += reward
            if delay > 0:
                env.render()
                time.sleep(delay)
            if done:
                score = len(env.snake) - 3
                steps = env.steps
                death_reason = env.death_reason
                stats = env.stats.copy()  # Copy current episode statistics
                print(f"Episode {ep} finished, reward: {episode_reward:.2f}, score: {score}, steps: {steps}, death: {death_reason}")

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
        if delay > 0:
            time.sleep(1)

    env.close()

    # Calculate averages
    avg_reward = total_reward / episodes
    avg_score = total_score / episodes
    avg_steps = total_steps / episodes

    # Print detailed statistics table (consistent with test.py)
    print("\n===== A* Snake Test Results =====")
    print(f"Model: A* Pathfinding Algorithm")
    print(f"Episodes: {episodes}")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Average Score: {avg_score:.2f}")
    print(f"Average Steps: {avg_steps:.1f}")
    print("\nDetailed Statistics:")
    print(f"  step_penalty: {total_stats['step_penalty']}")
    print(f"  distance_reward: {total_stats['distance_reward']}")
    print(f"  hunger_penalty: {total_stats['hunger_penalty']}")
    print(f"  manhattan_penalty: {total_stats['manhattan_penalty']}")
    print(f"  food_eaten: {total_stats['food_eaten']}")
    print(f"  first_food_bonus: {total_stats['first_food_bonus']}")
    print(f"  milestone_bonus: {total_stats['milestone_bonus']}")
    print(f"  survival_bonus: {total_stats['survival_bonus']}")
    print(f"  death_wall: {total_stats['death_wall']}")
    print(f"  death_self: {total_stats['death_self']}")
    print(f"  death_starve: {total_stats['death_starve']}")
    print(f"  death_maxsteps: {total_stats['death_maxsteps']}")
    print(f"  victory: {total_stats['victory']}")
    print(f"  wall_ahead_penalty: {total_stats['wall_ahead_penalty']}")
    print(f"  body_ahead_penalty: {total_stats['body_ahead_penalty']}")
    print(f"  first_food_bonus_sum: {total_stats['first_food_bonus_sum']:.2f}")
    print(f"  first_food_hunger_steps_sum: {total_stats['first_food_hunger_steps_sum']}")
    print(f"  dynamic_food_reward_sum: {total_stats['dynamic_food_reward_sum']:.2f}")
    print(f"  death_penalty_sum: {total_stats['death_penalty_sum']:.2f}")
    print(f"  distance_reward_sum: {total_stats['distance_reward_sum']:.2f}")
    print(f"  hunger_penalty_sum: {total_stats['hunger_penalty_sum']:.2f}")
    print(f"  milestone_bonus_sum: {total_stats['milestone_bonus_sum']:.2f}")
    print(f"  manhattan_penalty_short: {total_stats['manhattan_penalty_short']}")
    print(f"  manhattan_penalty_mid: {total_stats['manhattan_penalty_mid']}")
    print(f"  manhattan_penalty_long: {total_stats['manhattan_penalty_long']}")
    print(f"  manhattan_penalty_short_sum: {total_stats['manhattan_penalty_short_sum']:.2f}")
    print(f"  manhattan_penalty_mid_sum: {total_stats['manhattan_penalty_mid_sum']:.2f}")
    print(f"  manhattan_penalty_long_sum: {total_stats['manhattan_penalty_long_sum']:.2f}")
    print(f"  manhattan_penalty_sum: {total_stats['manhattan_penalty_sum']:.2f}")

    save_dir = config.get('save_dir', 'checkpoints')
    test_results_dir = os.path.join(save_dir, 'test_results')
    os.makedirs(test_results_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_filename = os.path.join(test_results_dir, f'astar_results_{timestamp}.json')
    summary = {
        'model': 'A* Pathfinding Algorithm',
        'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'episodes': episodes,
        'average_reward': avg_reward,
        'average_score': avg_score,
        'average_steps': avg_steps,
        'total_stats': dict(total_stats),
        'per_episode': episodes_data
    }
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nTest statistics saved to: {json_filename}")


if __name__ == "__main__":
    # Can run directly, uses test_episodes from config by default
    test_astar(episodes=config.get('test_episodes', 10), delay=0.1)
