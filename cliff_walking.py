import numpy as np
import matplotlib.pyplot as plt

# Environment Constants
GRID_HEIGHT = 4
GRID_WIDTH = 12
START_STATE = (3, 0)
GOAL_STATE = (3, 11)
CLIFF = [(3, i) for i in range(1, 11)]

# Action mapping
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3
ACTIONS = [UP, DOWN, LEFT, RIGHT]
ACTION_ARROWS = {UP: '↑', DOWN: '↓', LEFT: '←', RIGHT: '→'}

class CliffWalkingEnv:
    def __init__(self):
        self.height = GRID_HEIGHT
        self.width = GRID_WIDTH
        self.reset()

    def reset(self):
        self.state = START_STATE
        return self.state

    def step(self, action):
        next_state = list(self.state)
        if action == UP: next_state[0] = max(0, next_state[0] - 1)
        elif action == DOWN: next_state[0] = min(self.height - 1, next_state[0] + 1)
        elif action == LEFT: next_state[1] = max(0, next_state[1] - 1)
        elif action == RIGHT: next_state[1] = min(self.width - 1, next_state[1] + 1)
        
        next_state = tuple(next_state)
        
        if next_state in CLIFF:
            reward = -100
            next_state = START_STATE
            done = False
        elif next_state == GOAL_STATE:
            reward = 0
            done = True
        else:
            reward = -1
            done = False
            
        self.state = next_state
        return next_state, reward, done

def epsilon_greedy_policy(Q, state, epsilon=0.1):
    if np.random.rand() < epsilon:
        return np.random.choice(ACTIONS)
    else:
        return np.argmax(Q[state[0], state[1]])

def q_learning(env, num_episodes=500, alpha=0.5, gamma=0.9, epsilon=0.1):
    Q = np.zeros((env.height, env.width, len(ACTIONS)))
    rewards = []
    for _ in range(num_episodes):
        state = env.reset()
        total_r = 0
        done = False
        while not done:
            action = epsilon_greedy_policy(Q, state, epsilon)
            next_s, r, done = env.step(action)
            best_next_a = np.argmax(Q[next_s[0], next_s[1]])
            Q[state[0], state[1], action] += alpha * (r + gamma * Q[next_s[0], next_s[1], best_next_a] - Q[state[0], state[1], action])
            state = next_s
            total_r += r
        rewards.append(total_r)
    return Q, rewards

def sarsa(env, num_episodes=500, alpha=0.5, gamma=0.9, epsilon=0.1):
    Q = np.zeros((env.height, env.width, len(ACTIONS)))
    rewards = []
    for _ in range(num_episodes):
        state = env.reset()
        action = epsilon_greedy_policy(Q, state, epsilon)
        total_r = 0
        done = False
        while not done:
            next_s, r, done = env.step(action)
            next_a = epsilon_greedy_policy(Q, next_s, epsilon)
            Q[state[0], state[1], action] += alpha * (r + gamma * Q[next_s[0], next_s[1], next_a] - Q[state[0], state[1], action])
            state = next_s
            action = next_a
            total_r += r
        rewards.append(total_r)
    return Q, rewards

def get_best_path(Q):
    env = CliffWalkingEnv()
    state = env.reset()
    path = [state]
    for _ in range(50):
        if state == GOAL_STATE: break
        action = np.argmax(Q[state[0], state[1]])
        state, _, _ = env.step(action)
        path.append(state)
    return path

def plot_policy(Q, path, title, filename):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_title(title, fontsize=16)
    
    # Draw Grid
    for r in range(GRID_HEIGHT + 1):
        ax.axhline(r, color='black', lw=2)
    for c in range(GRID_WIDTH + 1):
        ax.axvline(c, color='black', lw=2)
        
    # Draw Cliff
    for r, c in CLIFF:
        rect = plt.Rectangle((c, GRID_HEIGHT-1-r), 1, 1, facecolor='lightskyblue')
        ax.add_patch(rect)
    ax.text(5.5, 0.5, 'Cliff', ha='center', va='center', fontsize=14, fontweight='bold')

    # Draw Arrows for Policy
    for r in range(GRID_HEIGHT):
        for c in range(GRID_WIDTH):
            if (r, c) in CLIFF or (r, c) == GOAL_STATE: continue
            best_a = np.argmax(Q[r, c])
            arrow = ACTION_ARROWS[best_a]
            ax.text(c + 0.5, GRID_HEIGHT - 1 - r + 0.5, arrow, ha='center', va='center', fontsize=20)

    # Special Labels
    ax.text(0.5, 0.5, 'Start', ha='center', va='center', fontsize=12)
    ax.text(11.5, 0.5, 'Goal', ha='center', va='center', fontsize=12)

    # Plot Path
    if path:
        path_y, path_x = zip(*[(GRID_HEIGHT - 1 - r + 0.5, c + 0.5) for r, c in path])
        ax.plot(path_x, path_y, color='blue', linestyle='--', linewidth=3, alpha=0.7)
        # Arrow at the end
        ax.annotate('', xy=(path_x[-1], path_y[-1]), xytext=(path_x[-2], path_y[-2]),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=3))

    ax.set_xlim(0, GRID_WIDTH)
    ax.set_ylim(0, GRID_HEIGHT)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

if __name__ == "__main__":
    num_episodes = 500
    runs = 50 
    alpha = 0.1 # Reduced for more stable learning
    window_size = 10 # For moving average smoothing
    
    q_rewards_total = np.zeros(num_episodes)
    s_rewards_total = np.zeros(num_episodes)
    
    print(f"Running {runs} simulations (Alpha={alpha}) for stable results...")
    
    env = CliffWalkingEnv()
    last_q_table = None
    last_s_table = None

    for i in range(runs):
        if (i+1) % 10 == 0: print(f"Run {i+1}/{runs}...")
        q_table, q_rewards = q_learning(env, num_episodes, alpha=alpha)
        s_table, s_rewards = sarsa(env, num_episodes, alpha=alpha)
        
        q_rewards_total += np.array(q_rewards)
        s_rewards_total += np.array(s_rewards)
        
        last_q_table = q_table
        last_s_table = s_table

    q_rewards_avg = q_rewards_total / runs
    s_rewards_avg = s_rewards_total / runs

    # Moving Average Smoothing
    def smooth(data, window):
        return np.convolve(data, np.ones(window)/window, mode='valid')

    q_smooth = smooth(q_rewards_avg, window_size)
    s_smooth = smooth(s_rewards_avg, window_size)

    # Plot Reward Curve
    plt.figure(figsize=(10, 6))
    plt.plot(s_smooth, label='Sarsa', color='teal')
    plt.plot(q_smooth, label='Q-learning', color='red')
    plt.xlabel('Episodes')
    plt.ylabel('Reward Sum for Episode')
    plt.title(f'Sarsa vs. Q-Learning Cliff Walking\nEpsilon=0.1, Alpha={alpha} (50 runs, smoothed)')
    plt.ylim(-100, 0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig('reward_comparison.png')
    print("Saved reward_comparison.png")

    # Plot Policies
    q_path = get_best_path(last_q_table)
    s_path = get_best_path(last_s_table)
    
    plot_policy(last_q_table, q_path, "Q-learning policy", "q_learning_policy.png")
    plot_policy(last_s_table, s_path, "Sarsa policy", "sarsa_policy.png")
    
    print("Policy images saved: q_learning_policy.png, sarsa_policy.png")
