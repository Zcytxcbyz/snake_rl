import math
import numpy as np
import pygame
import random
from collections import deque
import config as cfg

class SnakeEnv:
    def __init__(self, grid_size=15, render=False, frame_stack=False, frame_stack_size=4):
        self.grid_size = grid_size
        self.render_mode = render
        self.reward_scale = cfg.config.get('reward_scale', 0.1)

        # ---------- Read all reward parameters ----------
        # Death penalty
        self.death_penalty_base = cfg.config.get('death_penalty_base', 0.5)
        self.death_penalty_hunger_coef = cfg.config.get('death_penalty_hunger_coef', 0.01)
        self.death_penalty_min = cfg.config.get('death_penalty_min', 1.0)

        # Distance reward
        self.distance_reward_coef = cfg.config.get('distance_reward_coef', 0.2)

        # Safety coefficients
        self.safety_wall = cfg.config.get('safety_wall', 0.5)
        self.safety_body = cfg.config.get('safety_body', 0.7)
        self.safety_none = cfg.config.get('safety_none', 1.0)

        # Step penalty
        self.step_penalty_short = cfg.config.get('step_penalty_short', 0.01)
        self.step_penalty_long = cfg.config.get('step_penalty_long', 0.005)

        # Long snake survival bonus
        self.survival_bonus = cfg.config.get('survival_bonus', 0.003)
        self.survival_bonus_threshold = cfg.config.get('survival_bonus_threshold', 8)

        # Hunger penalty coefficients
        self.hunger_coef_short = cfg.config.get('hunger_coef_short', 0.002)
        self.hunger_coef_mid = cfg.config.get('hunger_coef_mid', 0.0015)
        self.hunger_coef_long = cfg.config.get('hunger_coef_long', 0.001)

        # Starvation thresholds
        self.starve_threshold_short = cfg.config.get('starve_threshold_short', 150)
        self.starve_threshold_mid = cfg.config.get('starve_threshold_mid', 200)
        self.starve_threshold_long = cfg.config.get('starve_threshold_long', 250)

        # Manhattan penalty
        self.manhattan_penalty = cfg.config.get('manhattan_penalty', 0.05)
        self.manhattan_window_short = cfg.config.get('manhattan_window_short', 20)
        self.manhattan_window_mid = cfg.config.get('manhattan_window_mid', 25)
        self.manhattan_window_long = cfg.config.get('manhattan_window_long', 30)
        self.manhattan_window_very_long = cfg.config.get('manhattan_window_very_long', 50)
        # History queue length set to max window + 5
        self.max_dist_history = max(
            self.manhattan_window_short,
            self.manhattan_window_mid,
            self.manhattan_window_long,
            self.manhattan_window_very_long
        ) + 5
        self.manhattan_check_interval = cfg.config.get('manhattan_check_interval', 5)


        # Dynamic food reward
        self.food_reward_base = cfg.config.get('food_reward_base', 0.5)
        self.food_reward_inc = cfg.config.get('food_reward_inc', 0.15)
        self.food_reward_max = cfg.config.get('food_reward_max', 1.5)

        # First food bonus
        self.first_bonus_coef = cfg.config.get('first_bonus_coef', 0.01)
        self.first_bonus_max = cfg.config.get('first_bonus_max', 2.0)

        # Milestone growth reward generation parameters
        self.milestone_start = cfg.config.get('milestone_start', 5)
        self.milestone_step = cfg.config.get('milestone_step', 5)
        self.milestone_max = cfg.config.get('milestone_max', 50)
        self.milestone_base_reward = cfg.config.get('milestone_base_reward', 0.1)
        self.milestone_increment = cfg.config.get('milestone_increment', 0.2)
        self.milestone_reward_max = cfg.config.get('milestone_reward_max', None)  # Optional upper bound

        # Victory reward
        self.victory_reward = cfg.config.get('victory_reward', 1.0)

        # Step limits
        self.max_steps_short = cfg.config.get('max_steps_short', 400)
        self.max_steps_mid = cfg.config.get('max_steps_mid', 550)
        self.max_steps_long = cfg.config.get('max_steps_long', 650)
        self.short_snake_threshold = cfg.config.get('short_snake_threshold', 10)
        self.mid_snake_threshold = cfg.config.get('mid_snake_threshold', 15)
        self.max_steps_penalty = cfg.config.get('max_steps_penalty', 0.5)

        # Obstacle penalties
        self.wall_ahead_penalty = cfg.config.get('wall_ahead_penalty', 0.01)
        self.body_ahead_penalty = cfg.config.get('body_ahead_penalty', 0.02)

        self.hunger_coef_very_long = cfg.config.get('hunger_coef_very_long', 0.0005)
        self.starve_threshold_very_long = cfg.config.get('starve_threshold_very_long', 350)
        self.max_steps_very_long = cfg.config.get('max_steps_very_long', 800)
        self.long_snake_threshold = cfg.config.get('long_snake_threshold', 30)  # New threshold

        # ---------- Frame stacking settings ----------
        self.frame_stack = frame_stack
        self.frame_stack_size = frame_stack_size if frame_stack else 1
        self.frame_buffer = deque(maxlen=self.frame_stack_size)

        if render:
            pygame.init()
            self.cell_size = 30
            self.screen = pygame.display.set_mode((grid_size * self.cell_size, grid_size * self.cell_size))
            pygame.display.set_caption("Snake AI (NumPy)")

        self.reset()

    def _get_stacked_state(self):
        if not self.frame_stack:
            return self.frame_buffer[-1]
        return np.concatenate(list(self.frame_buffer), axis=0)

    def reset(self):
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        center = self.grid_size // 2
        self.snake = deque()
        for i in range(3):
            pos = (center, center - i)
            self.snake.append(pos)
            self.grid[pos] = True
        self.direction = (0, 1)
        self.food = self._place_food()
        self.done = False
        self.steps = 0
        self.steps_since_last_food = 0

        self.dist_history = deque(maxlen=self.max_dist_history)
        if self.food is not None:
            head = self.snake[-1]
            current_dist = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])
            self.dist_history.append(current_dist)

        # Dynamically generate milestone growth rewards
        self.milestones = {}
        reward = self.milestone_base_reward
        for length in range(self.milestone_start, self.milestone_max + 1, self.milestone_step):
            if self.milestone_reward_max is not None:
                reward = min(reward, self.milestone_reward_max)
            self.milestones[length] = reward
            reward += self.milestone_increment
        self.achieved = set()

        self.first_food_eaten = False

        self.death_reason = None
        self.stats = {
            # Basic counts
            'step_penalty': 0,
            'distance_reward': 0,
            'hunger_penalty': 0,
            'manhattan_penalty': 0,
            'food_eaten': 0,
            'first_food_bonus': 0,
            'milestone_bonus': 0,
            'survival_bonus': 0,

            # Death reasons
            'death_wall': 0,
            'death_self': 0,
            'death_starve': 0,
            'death_maxsteps': 0,
            'victory': 0,

            # Obstacle penalties
            'wall_ahead_penalty': 0,
            'body_ahead_penalty': 0,

            # Manhattan segmented counts
            'manhattan_penalty_short': 0,
            'manhattan_penalty_mid': 0,
            'manhattan_penalty_long': 0,
            'manhattan_penalty_very_long': 0,

            # Hunger segmented counts
            'hunger_penalty_short': 0,
            'hunger_penalty_mid': 0,
            'hunger_penalty_long': 0,
            'hunger_penalty_very_long': 0,

            # Summation categories
            'first_food_bonus_sum': 0,
            'first_food_hunger_steps_sum': 0,
            'dynamic_food_reward_sum': 0,
            'death_penalty_sum': 0,
            'distance_reward_sum': 0,
            'hunger_penalty_sum': 0,
            'milestone_bonus_sum': 0,
            'manhattan_penalty_sum': 0,

            # Manhattan segmented cumulative
            'manhattan_penalty_short_sum': 0.0,
            'manhattan_penalty_mid_sum': 0.0,
            'manhattan_penalty_long_sum': 0.0,
            'manhattan_penalty_very_long_sum': 0.0,

            # Hunger segmented cumulative
            'hunger_penalty_short_sum': 0.0,
            'hunger_penalty_mid_sum': 0.0,
            'hunger_penalty_long_sum': 0.0,
            'hunger_penalty_very_long_sum': 0.0,
        }

        state = self._get_state()
        self.frame_buffer.clear()
        for _ in range(self.frame_stack_size):
            self.frame_buffer.append(state.copy())
        return self._get_stacked_state()

    def _place_food(self):
        empty = np.argwhere(~self.grid)
        if len(empty) == 0:
            return None
        idx = random.randint(0, len(empty)-1)
        return tuple(empty[idx])

    def step(self, action):
        pre_state = self._get_state()

        def ret(state, reward, done):
            reward *= self.reward_scale
            return state, reward, done

        dir_map = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        new_dir = dir_map[action]

        if len(self.snake) > 1:
            opposite = (-self.direction[0], -self.direction[1])
            if new_dir == opposite:
                new_dir = self.direction
        self.direction = new_dir

        head = self.snake[-1]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])

        # ===== Boundary check =====
        if (new_head[0] < 0 or new_head[0] >= self.grid_size or
            new_head[1] < 0 or new_head[1] >= self.grid_size):
            self.done = True
            self.death_reason = "death_wall"
            self.stats['death_wall'] += 1
            death_penalty = -self.death_penalty_base - self.death_penalty_hunger_coef * self.steps_since_last_food
            death_penalty = max(death_penalty, -self.death_penalty_min)
            self.frame_buffer.append(pre_state)
            self.stats['death_penalty_sum'] += -death_penalty  # Record absolute value
            return ret(self._get_stacked_state(), death_penalty, self.done)

        # ===== Distance reward calculation =====
        if self.food is not None:
            old_dist = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])
            new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
            raw_delta = old_dist - new_dist
            distance_reward = raw_delta * self.distance_reward_coef
        else:
            distance_reward = 0
            raw_delta = 0

        # ===== Execute movement =====
        ate_food = (new_head == self.food) if self.food is not None else False

        if not ate_food:
            tail = self.snake.popleft()
            self.grid[tail] = False

        self.snake.append(new_head)
        self.grid[new_head] = True

        # ===== Self collision detection =====
        if list(self.snake).count(new_head) > 1:
            self.done = True
            self.death_reason = "death_self"
            self.stats['death_self'] += 1
            death_penalty = -self.death_penalty_base - self.death_penalty_hunger_coef * self.steps_since_last_food
            death_penalty = max(death_penalty, -self.death_penalty_min)
            self.frame_buffer.append(self._get_state())
            self.stats['death_penalty_sum'] += -death_penalty  # Record absolute value
            return ret(self._get_stacked_state(), death_penalty, self.done)

        # ===== Record previous steps before updating hunger counter =====
        prev_steps = self.steps_since_last_food

        # ===== Update hunger counter =====
        if ate_food:
            self.steps_since_last_food = 0
        else:
            self.steps_since_last_food += 1

        # ===== Determine dynamic parameters based on snake length =====
        current_len = len(self.snake)
        if current_len <= self.survival_bonus_threshold:
            starve_threshold = self.starve_threshold_short
            hunger_coef = self.hunger_coef_short
        elif current_len <= self.mid_snake_threshold:   # Medium snake upper bound can be parameterized, using constant for now
            starve_threshold = self.starve_threshold_mid
            hunger_coef = self.hunger_coef_mid
        elif current_len <= self.long_snake_threshold:
            starve_threshold = self.starve_threshold_long
            hunger_coef = self.hunger_coef_long
        else:
            starve_threshold = self.starve_threshold_very_long
            hunger_coef = self.hunger_coef_very_long

        # ===== Starvation detection =====
        if self.steps_since_last_food > starve_threshold:
            self.done = True
            self.death_reason = "death_starve"
            self.stats['death_starve'] += 1
            death_penalty = -self.death_penalty_min  # Starvation penalty fixed at lower bound
            self.frame_buffer.append(self._get_state())
            self.stats['death_penalty_sum'] += -death_penalty  # Record absolute value
            return ret(self._get_stacked_state(), death_penalty, self.done)

        # ===== Safety coefficient adjustment =====
        safety = 1.0
        dx, dy = self.direction
        nx, ny = new_head[0] + dx, new_head[1] + dy
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
            if self.grid[nx, ny]:
                safety = self.safety_body
            else:
                safety = self.safety_none
        else:
            safety = self.safety_wall

        if raw_delta > 0:
            distance_reward *= safety

        self.stats['distance_reward'] += 1
        self.stats['distance_reward_sum'] += distance_reward

        # ===== Step penalty =====
        if len(self.snake) <= self.survival_bonus_threshold:
            step_penalty = -self.step_penalty_short
        else:
            step_penalty = -self.step_penalty_long
        reward = step_penalty + distance_reward
        self.stats['step_penalty'] += 1

        # ===== Long snake survival bonus =====
        if len(self.snake) > self.survival_bonus_threshold:
            reward += self.survival_bonus
            self.stats['survival_bonus'] += 1

        # ===== Hunger penalty =====
        hunger_penalty = hunger_coef * self.steps_since_last_food
        reward -= hunger_penalty
        if hunger_penalty > 0:
            if current_len <= self.survival_bonus_threshold:
                self.stats['hunger_penalty_short'] += 1
                self.stats['hunger_penalty_short_sum'] += hunger_penalty
            elif current_len <= self.mid_snake_threshold:
                self.stats['hunger_penalty_mid'] += 1
                self.stats['hunger_penalty_mid_sum'] += hunger_penalty
            elif current_len <= self.long_snake_threshold:
                self.stats['hunger_penalty_long'] += 1
                self.stats['hunger_penalty_long_sum'] += hunger_penalty
            else:
                self.stats['hunger_penalty_very_long'] += 1
                self.stats['hunger_penalty_very_long_sum'] += hunger_penalty
            self.stats['hunger_penalty'] += 1
            self.stats['hunger_penalty_sum'] += hunger_penalty

        # ===== Manhattan distance net change detection =====
        if self.food is not None:
            current_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
            self.dist_history.append(current_dist)

            if self.steps % self.manhattan_check_interval == 0:
                if len(self.snake) <= self.short_snake_threshold:
                    window = self.manhattan_window_short
                elif len(self.snake) <= self.mid_snake_threshold:
                    window = self.manhattan_window_mid
                elif current_len <= self.long_snake_threshold:
                    window = self.manhattan_window_long
                else:
                    window = self.manhattan_window_very_long
                if len(self.dist_history) >= window:
                    if self.dist_history[-1] > self.dist_history[-window] - 1:
                        reward -= self.manhattan_penalty
                        if len(self.snake) <= self.short_snake_threshold:
                            self.stats['manhattan_penalty_short'] += 1
                            self.stats['manhattan_penalty_short_sum'] += self.manhattan_penalty
                        elif len(self.snake) <= self.mid_snake_threshold:
                            self.stats['manhattan_penalty_mid'] += 1
                            self.stats['manhattan_penalty_mid_sum'] += self.manhattan_penalty
                        elif len(self.snake) <= self.long_snake_threshold:
                            self.stats['manhattan_penalty_long'] += 1
                            self.stats['manhattan_penalty_long_sum'] += self.manhattan_penalty
                        else:
                            self.stats['manhattan_penalty_very_long'] += 1
                            self.stats['manhattan_penalty_very_long_sum'] += self.manhattan_penalty
                        # Also update total count and total cumulative value
                        self.stats['manhattan_penalty'] += 1
                        self.stats['manhattan_penalty_sum'] += self.manhattan_penalty

        # ===== Handle food logic =====
        self.steps += 1
        if ate_food:
            # Dynamic food reward
            dynamic_food_reward = self.food_reward_base + self.food_reward_inc * (len(self.snake) - 3)
            dynamic_food_reward = min(dynamic_food_reward, self.food_reward_max)
            reward += dynamic_food_reward
            self.stats['food_eaten'] += 1
            self.stats['dynamic_food_reward_sum'] += dynamic_food_reward

            # First food bonus
            if not self.first_food_eaten:
                first_bonus = min(self.first_bonus_coef * prev_steps, self.first_bonus_max)
                reward += first_bonus
                self.first_food_eaten = True
                self.stats['first_food_bonus'] += 1
                self.stats['first_food_bonus_sum'] += first_bonus
                self.stats['first_food_hunger_steps_sum'] += prev_steps

            # Milestone growth reward
            current_len = len(self.snake)
            for milestone, bonus in self.milestones.items():
                if current_len >= milestone and milestone not in self.achieved:
                    reward += bonus
                    self.stats['milestone_bonus'] += 1
                    self.stats['milestone_bonus_sum'] += bonus
                    self.achieved.add(milestone)

            # Reposition food
            self.food = self._place_food()
            if self.food is not None:
                head = self.snake[-1]
                new_dist = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])
                self.dist_history.clear()
                self.dist_history.append(new_dist)
            else:
                self.done = True
                reward += self.victory_reward
                self.stats['victory'] += 1
                self.frame_buffer.append(self._get_state())
                return ret(self._get_stacked_state(), reward, self.done)

        # ===== Dynamic step limit penalty =====
        current_len = len(self.snake)
        if current_len < self.short_snake_threshold:
            max_steps = self.max_steps_short
        elif current_len < self.mid_snake_threshold:
            max_steps = self.max_steps_mid
        elif current_len < self.long_snake_threshold:
            max_steps = self.max_steps_long
        else:
            max_steps = self.max_steps_very_long
        if self.steps >= max_steps:
            self.done = True
            self.death_reason = "death_maxsteps"
            self.stats['death_maxsteps'] += 1
            self.stats['death_penalty_sum'] += self.max_steps_penalty
            reward -= self.max_steps_penalty   # Step limit penalty
            self.frame_buffer.append(self._get_state())
            return ret(self._get_stacked_state(), reward, self.done)

        # ===== Snake body ahead penalty =====
        dx, dy = self.direction
        nx, ny = new_head[0] + dx, new_head[1] + dy
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
            if self.grid[nx, ny]:  # Snake body ahead
                reward -= self.body_ahead_penalty  # Adjustable penalty value
                self.stats['body_ahead_penalty'] += 1

        # ===== Wall ahead penalty =====
        dx, dy = self.direction
        nx, ny = new_head[0] + dx, new_head[1] + dy
        if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
            reward -= self.wall_ahead_penalty
            self.stats['wall_ahead_penalty'] += 1

        # Non-death step: record state after movement
        self.frame_buffer.append(self._get_state())
        return ret(self._get_stacked_state(), reward, self.done)

    def _get_state(self):
        state = np.zeros((2, self.grid_size, self.grid_size), dtype=np.float32)
        state[0] = self.grid.astype(np.float32)
        if self.food is not None:
            state[1, self.food[0], self.food[1]] = 1.0
        return state

    def render(self):
        if not self.render_mode:
            return
        self.screen.fill((0, 0, 0))
        for i in range(self.grid_size + 1):
            pygame.draw.line(self.screen, (40, 40, 40),
                             (0, i * self.cell_size),
                             (self.grid_size * self.cell_size, i * self.cell_size))
            pygame.draw.line(self.screen, (40, 40, 40),
                             (i * self.cell_size, 0),
                             (i * self.cell_size, self.grid_size * self.cell_size))
        if self.food is not None:
            fx, fy = self.food
            pygame.draw.rect(self.screen, (255, 0, 0),
                             (fy * self.cell_size, fx * self.cell_size,
                              self.cell_size, self.cell_size))
        for i, (x, y) in enumerate(self.snake):
            color = (0, 255, 0) if i == len(self.snake)-1 else (0, 200, 0)
            pygame.draw.rect(self.screen, color,
                             (y * self.cell_size, x * self.cell_size,
                              self.cell_size, self.cell_size))

        font = pygame.font.Font(None, 36)
        score = len(self.snake) - 3
        text = font.render(f"Score: {score}", True, (255, 255, 255))
        self.screen.blit(text, (10, 10))

        pygame.display.flip()
        pygame.event.pump()

    def close(self):
        if self.render_mode:
            pygame.quit()
