import pickle
import sys

import torch
import tqdm
from rich.markup import render
from stable_baselines3 import PPO, DQN, SAC, TD3, A2C
import gymnasium as gym
from attention_suits.total_network import total_net


env = gym.make('Walker2d-v5', render_mode='rgb_array')

print(env)
#net = total_net(4, 5, 1, 1)
#net.load_state_dict(torch.load('F:/New/attention_suits/trained_model_para/cartpole_2/best_attnet_cartpole_mlp1layers_relu_sigmoid_plus_5_2hidden_dqn_agent_3.pth'))

#net.eval()
#env.seed(seed=2025)
agent = SAC.load('F:/New/walker2D_env_test_att/agents/Walker2d_sac.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })

net = total_net(17, 18, 1, 1)
net.load_state_dict(torch.load("F:/New/walker2D_env_test_att/Att_Fuzz/attention_suits/trained_model_para/best_attnet_walker2D_mlp1layers_relu_sigmoid_plus_18_2hidden_20_sac_agent_1.pth"))
net.eval()
count = 0
bad_std_list=[]
good_std_list = []
error_index_list = []
for j in tqdm.tqdm(range(1000)):
    f = open('./logs/eps_att_list_best_attnet_walker2D_mlp1layers_relu_sigmoid_plus_18_2hidden_20_sac_agent_1_bad_oneep.txt', 'w', buffering=1)
    sys.stdout = f
    ep_att_list_count = 0
    #pbar = tqdm.tqdm(total=1)
    max_step = 1000
    total_att_std_bad = []
    while ep_att_list_count < 1:
        std_min = 10
        std_max = 0
        done, trancated = False, False
        obs, _ = env.reset()
        att = net.forward(obs, 'mlp',is_train=False)
        ep_att_list = [att.tolist()]
        cur_att_std = att.std()
        #std_min = cur_att_std if cur_att_std < std_min else std_min
        std_max = cur_att_std if cur_att_std > std_max else std_max
        episode_reward = 0
        step = 0
        is_crashed = False
        for i in range(max_step):
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, trancated, info = env.step(action)
            att = net.forward(obs, 'mlp',is_train=False)
            cur_att_std = att.std()
            #std_min = cur_att_std if cur_att_std < std_min else std_min
            std_max = cur_att_std if cur_att_std > std_max else std_max
            ep_att_list.append(att.tolist())
            step += 1
            episode_reward += reward
            done = done or trancated
            if done:
                break
        if step < max_step:
            #if step >= 150:
                #ep_att_list = ep_att_list[-150:]
            print(ep_att_list)
            total_att_std_bad.append(std_max)
            bad_std_list.append(std_max)
            ep_att_list_count += 1
            #pbar.update(1)
    #sys.stdout = sys.__stdout__
    #print(step)
    #print(f'500_aver_bad_std_walker2D:{sum(total_att_std_bad)/len(total_att_std_bad)}')
    '''''
    sys.stdout = sys.__stdout__
    print(step)
    '''''

    f = open('./logs/eps_att_list_best_attnet_walker2D_mlp1layers_relu_sigmoid_plus_18_2hidden_20_sac_agent_1_good_oneep.txt', 'w', buffering=1)
    sys.stdout = f
    ep_att_list_count = 0
    #pbar = tqdm.tqdm(total=1)
    max_step = 1000
    total_att_std_good = []
    while ep_att_list_count < 1:
        std_min = 10
        std_max = 0
        done, trancated = False, False
        obs, _ = env.reset()
        att = net.forward(obs, 'mlp', is_train=False)
        cur_att_std = att.std()
        #std_min = cur_att_std if cur_att_std < std_min else std_min
        std_max = cur_att_std if cur_att_std > std_max else std_max
        ep_att_list = [att.tolist()]
        episode_reward = 0
        step = 0
        is_crashed = False
        for i in range(1000):
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, trancated, info = env.step(action)
            att = net.forward(obs, 'mlp', is_train=False)
            cur_att_std = att.std()
            #std_min = cur_att_std if cur_att_std < std_min else std_min
            std_max = cur_att_std if cur_att_std > std_max else std_max
            ep_att_list.append(att.tolist())
            step += 1
            episode_reward += reward
            done = done or trancated
            if done:
                break
        if step >= max_step:
            #ep_att_list = ep_att_list[-1000:]
            print(ep_att_list)
            total_att_std_good.append(std_max)
            good_std_list.append(std_max)
            ep_att_list_count += 1
            #pbar.update(1)
    #sys.stdout = sys.__stdout__
    #print(step)
    #print(f'500_aver_good_std_walker2D:{sum(total_att_std_good)/len(total_att_std_good)}')
    sys.stdout = sys.__stdout__
    print(f'index:{j+1}, bad_std:{sum(total_att_std_bad)}, good_std:{sum(total_att_std_good)}')
    if sum(total_att_std_bad)<sum(total_att_std_good):
        count+=1
        error_index_list.append(j + 1)
print(count)
print(error_index_list)
print(f"bad_mean_std:{sum(bad_std_list)/len(bad_std_list)}")
print(f"good_mean_std:{sum(good_std_list)/len(good_std_list)}")
f = open('./logs/eps_att_list_best_attnet_walker2D_mlp1layers_relu_sigmoid_plus_18_2hidden_20_sac_agent_1_std_max_contrast_result.txt', 'w', buffering=1)
sys.stdout = f
print(count)
print(f"bad_mean_std:{sum(bad_std_list)/len(bad_std_list)}")
print(f"good_mean_std:{sum(good_std_list)/len(good_std_list)}")
'''''
with open(
        'F:/New/walker2D_env_test_att/Fuzz_data/fuzz_results_Random_Fuzz_env_seed_2026_10000_0.5hours_sac_agent_1.pkl',
        'rb') as f:
    result = pickle.load(f)

init_state = result[0][0]
env_state = result[0][1]
'''''

