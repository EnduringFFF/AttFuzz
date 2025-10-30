import time

import numpy as np
import torch
from sb3_contrib import TQC, QRDQN, TRPO, ARS
from stable_baselines3 import PPO, DQN, SAC, TD3, A2C
import gymnasium_mod as gym
from attention_suits.total_network import total_net
from gymnasium_mod.envs.user.lunar_lander_mod import LunarLander
from gymnasium_mod.envs.user.bipedal_walker_mod import BipedalWalker
#env = gym.make('BipedalWalkerHardcore_mod-v3', render_mode='human')
env = gym.make('CartPole_mod-v1', render_mode='human')
print(env)
'''''
net = total_net(4, 5, 1, 1)
net.load_state_dict(torch.load("./trained_model_para/cartpole/best_model_cartpole_mlp_relu_plus_dqn_5_4hidden.pth"))
net.eval()
'''''
env.seed(seed=2026)
agent = DQN.load('/agents/cartpole_dqn_agent_2.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })
'''''
obs = np.array([0, 0, 0, 0])
att = net.forward(obs, 'mlp',is_train=False)
print(att)
'''''
obs = env.reset()
done = False
step = 0
# att = net.forward(obs, 'mlp',is_train=False)
print(step,obs)
#print(att)
episode_reward = 0
while not done:
    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, done, trancated, info = env.step(action)
    # with torch.no_grad()
    # att = net.forward(obs, 'mlp',is_train=False)
    step += 1
    print(step, obs, reward)

    # print(att)
    episode_reward += reward
    done = done or trancated
print(episode_reward)
