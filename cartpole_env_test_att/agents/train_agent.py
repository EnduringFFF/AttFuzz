from stable_baselines3 import DQN, PPO
import gymnasium as gym
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

env = gym.make('CartPole-v1', render_mode='rgb_array')
'''''
vec_env = make_vec_env("CartPole-v1", n_envs=4)
# Instantiate the agent
#model = DQN('MlpPolicy', env, verbose=1)
model = PPO('MlpPolicy', vec_env, verbose=1)
# Train the agent
model.learn(total_timesteps=int(4e4))
# Save the agent
model.save("./cartpole_ppo_agent_1")
del model  # delete trained model to demonstrate loading
'''''
# Load the trained agent
# NOTE: if you have loading issue, you can pass `print_system_info=True`
# to compare the system on which the model was trained vs the current one
# model = DQN.load("dqn_lunar", env=env, print_system_info=True)
'''''
model = DQN.load("./cartpole_dqn_agent_3.zip", env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })
'''''
model = PPO.load("./cartpole_ppo_agent_1.zip", env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })

# Evaluate the agent
# NOTE: If you use wrappers with your environment that modify rewards,
#       this will be reflected here. To evaluate with original rewards,
#       wrap environment in a "Monitor" wrapper before other wrappers.
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=100)
print(mean_reward, std_reward)
