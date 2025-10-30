import pickle
import sys
import time

import numpy as np
import torch
import tqdm
from stable_baselines3 import PPO, DQN, SAC, TD3, A2C
import gymnasium_mod as gym
from attention_suits.total_network import total_net

env = gym.make('CartPole_mod-v1', render_mode='rgb_array')
print(env)
agent = PPO.load('F:/New/cartpole_env_test_att/agents/cartpole_ppo_agent_1.zip', env=env, custom_objects={
    "learning_rate": 0.0,
    "lr_schedule": lambda _: 0.0,
    "clip_range": lambda _: 0.0,
    "exploration_schedule": lambda _: 0.0,
})
net = total_net(4, 5, 1, 1)
net.load_state_dict(torch.load("F:/New/cartpole_env_test_att/Att_Fuzz/attention_suits/trained_model_para/cartpole_2/best_attnet_cartpole_mlp1layers_relu_sigmoid_plus_5_1hidden_ppo_agent_1.pth"))
net.eval()
with open('F:/New/cartpole_env_test_att/Fuzz_data/fuzz_results_Random_Fuzz_10000_0.5hours_ppo_agent_1.pkl', 'rb') as f:
    result = pickle.load(f)
start_fuzz_time = time.time()
cur_time = time.time()
good_count = 0
bad_count = 0
while cur_time - start_fuzz_time < 3600*1:
    #f = open('./logs/eps_att_list_best_attnet_cartpole_mlp1layers_relu_sigmoid_plus_5_1hidden_ppo_agent_1_bad_oneep.txt', 'w', buffering=1)
    #sys.stdout = f
    #ep_att_list_count = 0
    #pbar = tqdm.tqdm(total=1)
    max_step = 450
    #total_att_std_bad = []
    #for init_state, env_state, _ in result[:]:
    #while ep_att_list_count < 1:
    std_min = 10
    std_max = 0
    done, trancated = False, False
    obs = env.reset()
    att = net.forward(obs, 'mlp',is_train=False)
    cur_att_std = att.std()
    std_min = cur_att_std if cur_att_std < std_min else std_min
    std_max = cur_att_std if cur_att_std > std_max else std_max
    ep_att_list = [att.tolist()]
    episode_reward = 0
    step = 0
    is_crashed = False
    for i in range(max_step):
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, done, trancated, info = env.step(action)
        att = net.forward(obs, 'mlp',is_train=False)
        cur_att_std = att.std()
        std_min = cur_att_std if cur_att_std < std_min else std_min
        std_max = cur_att_std if cur_att_std > std_max else std_max
        ep_att_list.append(att.tolist())
        step += 1
        episode_reward += reward
        done = done or trancated
        if done:
            is_crashed = True
            #if step >= 50:
                #ep_att_list = ep_att_list[-50:]
            #print(ep_att_list)
            #total_att_std_bad.append(std_max - std_min)
            #ep_att_list_count +=1
            #pbar.update(1)
            break
    if is_crashed:
        good_count += 1
    else:
        bad_count += 1
    cur_time = time.time()
    print(cur_time - start_fuzz_time)
print(good_count, bad_count)