import h5py
import numpy as np
from gymnasium_mod.envs.user.bipedal_walker_mod import BipedalWalker
from sb3_contrib import ARS, QRDQN, TRPO, TQC
from stable_baselines3 import DQN, PPO, A2C, TD3, SAC
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import gymnasium as gym
import logging

def setup_logger(name, log_file, level=logging.DEBUG):
    handler = logging.FileHandler(log_file, mode="w")
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger

class myDataset(Dataset):
    def __init__(self, obs_seq, obs_seq_tag):
        # 创建5*2的数据集
        self.data = obs_seq
        # 5个数据的标签
        self.label = obs_seq_tag

    # 根据索引获取data和label
    def __getitem__(self, index):
        return self.data[index], self.label[index]  # 以元组的形式返回

    # 获取数据集的大小
    def __len__(self):
        return len(self.data)

class collecting_data:
    def __init__(self, env, agent_list):
        self.env = env
        self.agent_list = agent_list
        self.total_obs_collector = []
        self.total_arg_collector = []
        self.good_count=0
        self.bad_count=0

    def collect(self, data_length, max_episode_length, done_signal, last_step, mode=None):
        if mode == 1:
            mode_flag = 1
        else:
            mode_flag = 0
        portion = data_length // len(agent_list)
        a = -1
        # count = 0
        # pbar = tqdm(total=1200)
        # while count < 1200:
        for i in tqdm(range(data_length)):
            step = 0
            episode_reward = 0
            crash_signal = False
            obs, _ = self.env.reset()
            obs_collector = [obs]
            args_collector = []

            if i % portion == 0:
                a+=1

            for _ in range(max_episode_length):
                if mode_flag==0:
                    action = self.env.action_space.sample()
                else:
                    action, _= self.agent_list[a].predict(obs, deterministic=True)
                obs, reward, done, truncated, _ = self.env.step(action)
                if done_signal[0] == "reward":
                    if reward == done_signal[1]:
                        crash_signal = True
                obs_collector.append(obs)
                episode_reward += reward
                step += 1
                if done:
                    break

            if mode is None:
                mode_flag = 1-mode_flag

            if len(obs_collector) >= last_step:
                if step < done_signal[1]:
                    obs_collector = obs_collector[-last_step:]
                else:
                    index = np.random.randint(0, step - last_step + 1)
                    obs_collector = obs_collector[index:index + last_step]
                self.total_obs_collector.append(obs_collector)
                #count += 1
                #pbar.update(1)
            else:
                continue
            args_collector.append(step)
            args_collector.append(episode_reward)
            if done_signal[0]=='step':
                if step < done_signal[1]:
                    args_collector.append(0)
                    self.bad_count+=1
                    logger.info(
                        'This episode performence is bad, episode_reward={},step={}, tag={}'.format(episode_reward, step,0))

                else:
                    args_collector.append(1)
                    self.good_count+=1
                    logger.info(
                        'This episode performence is good, episode_reward={},step={},tag={}'.format(episode_reward, step, 1))

            elif done_signal[0]=='reward':
                if crash_signal:
                    args_collector.append(0)
                    self.bad_count+=1
                    logger.info(
                        'This episode performence is bad, episode_reward={},step={},tag={}'.format(episode_reward, step,0))
                else:
                    args_collector.append(1)
                    self.good_count+=1
                    logger.info(
                        'This episode performence is good, episode_reward={},step={},tag={}'.format(episode_reward, step,1))
            self.total_arg_collector.append(args_collector)
        logger.info("actual_data_num={}, good_count={}, bad_count={}".format(self.good_count+self.bad_count, self.good_count, self.bad_count))


if __name__ == '__main__':
    logger = setup_logger('collect_invert_double_pendulum_training_data', './collecting_data_logs/collect_data_invert_double_pendulum.log')
    logger.info("###########################")
    logger.info("### collecting start ###")
    logger.info("###########################")
    env = gym.make('InvertedDoublePendulum-v4', render_mode='rgb_array')
    agent1 = PPO.load('F:/New/inverted_double_pendulum_env_test_att/agents/InvertedDoublePendulum_ppo.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })
    '''''
    agent2 = ARS.load('F:/New/rl-trained-agents/ars/Acrobot-v1_1/Acrobot-v1.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })

    agent3 = PPO.load('F:/New/rl-trained-agents/ppo/Acrobot-v1_1/Acrobot-v1.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })

    agent4 = TRPO.load('F:/New/rl-trained-agents/trpo/Acrobot-v1_1/Acrobot-v1.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })
    '''''
    agent_list = [agent1]
    collector = collecting_data(env, agent_list)
    collector.collect(1000, 1000, ("step", 1000), 20, mode=1)
    collected_data = h5py.File("./data_storage/total_collected_data_invert_double_pendulum_ppo_agent_1_20.hdf5",'w')
    collected_data.create_dataset('collected_obs_cartpole', data=collector.total_obs_collector)
    collected_data.create_dataset('collected_arg_cartpole', data=collector.total_arg_collector)
    collected_data.close()
    collected_data = h5py.File("./data_storage/total_collected_data_invert_double_pendulum_ppo_agent_1_20.hdf5", 'r')
    total_obs_cartpole = collected_data['collected_obs_cartpole']
    total_arg_cartpole = collected_data['collected_arg_cartpole']

    print(total_obs_cartpole.shape, total_arg_cartpole.shape)














