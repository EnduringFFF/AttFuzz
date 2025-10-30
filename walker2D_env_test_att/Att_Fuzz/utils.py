import logging
import time

import numpy as np
import torch


def play_game(env,agent,net, init_state, env_state, max_episode_length, grid):
    episode_att_time = 0
    std_min = 10
    std_max = 0
    grid.episode_att_dict = {}
    obs = env.reset_model(init_state=init_state, env_state=env_state)
    one_step_att_time_start = time.time()
    with torch.no_grad():
        att = net.forward(obs, 'mlp', is_train=False)
    cur_att_std = att.std()
    std_min = cur_att_std if cur_att_std < std_min else std_min
    std_max = cur_att_std if cur_att_std > std_max else std_max
    grid.att_record(att)
    one_step_att_time = time.time() - one_step_att_time_start
    episode_att_time += one_step_att_time
    step = 0
    episode_reward = 0
    is_crash = False
    for _ in range(max_episode_length):
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, done, trancated, info = env.step(action)
        one_step_att_time_start = time.time()
        with torch.no_grad():
            att = net.forward(obs, 'mlp', is_train=False)
        cur_att_std = att.std()
        std_min = cur_att_std if cur_att_std < std_min else std_min
        std_max = cur_att_std if cur_att_std > std_max else std_max
        grid.att_record(att)
        one_step_att_time = time.time() - one_step_att_time_start
        episode_att_time += one_step_att_time
        step += 1
        episode_reward += reward
        done = done or trancated
        if done:
            break
    if step < max_episode_length:
        is_crash = True
    episode_att_energy = std_max - std_min
    episode_att_cover_rate = sum(grid.episode_att_dict.values()) / len(grid.episode_att_dict)
    if not is_crash:
        grid.ep_max_att_cover_rate = episode_att_cover_rate if episode_att_cover_rate > grid.ep_max_att_cover_rate else grid.ep_max_att_cover_rate
        grid.ep_min_att_cover_rate = episode_att_cover_rate if episode_att_cover_rate < grid.ep_min_att_cover_rate else grid.ep_min_att_cover_rate
    return episode_reward, episode_att_energy, episode_att_cover_rate, obs, step, is_crash, episode_att_time

def play_game_pure(env,agent,init_state, env_state,max_episode_length):
    obs = env.reset_model(init_state=init_state, env_state=env_state)
    step = 0
    episode_reward = 0
    is_crash = False
    for _ in range(max_episode_length):
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, done, trancated, info = env.step(action)
        step += 1
        episode_reward += reward
        done = done or trancated
        if done:
            break
    if step < max_episode_length:
        is_crash = True
    return episode_reward, obs, step, is_crash

def play_game_add_noise(env, agent, net, max_episode_length, noise_degree,logger, mode):
    obs, _ = env.reset()
    logger.info(f"obs:{obs}")
    step = 0
    episode_reward = 0
    for _ in range(max_episode_length):
        with torch.no_grad():
            att = net.forward(obs, 'mlp', False)
            logger.info(f"att:{att}")
        # org_noise = np.random.uniform(-0.05,0.05,(4,))
        walker2D_org_noise = np.array([np.random.uniform(0.8, 2, 1).item() * 0.05,
                                       np.random.uniform(-1, 1, 1).item() * 0.05,
                                       np.random.uniform(-1, 1, 1).item() * 0.05,
                                       np.random.uniform(-1, 1, 1).item() * 0.05,
                                       np.random.uniform(-1, 1, 1).item() * 0.05,
                                       np.random.uniform(-1, 1, 1).item() * 0.05,
                                       np.random.uniform(-1, 1, 1).item() * 0.05,
                                       np.random.uniform(-1, 1, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05,
                                       np.random.uniform(-10, 10, 1).item() * 0.05
                                       ])
        noise = noise_degree*walker2D_org_noise
        if mode:
            noise = np.where(att>=att.mean(), noise, np.zeros_like(noise))
        else:
            noise = np.where(att<= att.mean(), noise, np.zeros_like(noise))
        noise_obs = obs+noise

        action, _ = agent.predict(noise_obs, deterministic=True)
        obs, reward, done, trancated, info = env.step(action)
        logger.info(f"obs:{obs}")
        step += 1
        episode_reward += reward
        done = done or trancated
        if done:
            break
    return episode_reward, step


def setup_logger(name, log_file, level=logging.DEBUG):
    handler = logging.FileHandler(log_file, mode="w")
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger

