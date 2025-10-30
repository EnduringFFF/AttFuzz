import numpy as np
from sb3_contrib import ARS, TRPO, QRDQN
from stable_baselines3 import DQN, A2C, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from sympy.codegen.ast import continue_
from tqdm import tqdm
from total_network import total_net
import gymnasium
from acrobot_env_test.Att_Fuzz.utils import setup_logger
from acrobot_env_test.Att_Fuzz.utils import play_game, play_game_add_noise
import gymnasium_mod as gym
import torch


if __name__ == "__main__":
    env = gym.make('Acrobot_mod-v1', render_mode='rgb_array')
    agent = PPO.load("F:/New/acrobot_env_test_att/agents/acrobot_ppo_agent_1.zip", env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })
    env_val = gymnasium.make("Acrobot-v1")
    cartpole_org_noise = np.random.uniform(-0.05,0.05,(4,))
    acrobot_org_noise = np.array([np.random.uniform(-1,1,1).item()*0.05,
                                  np.random.uniform(-1,1,1).item()*0.05,
                                  np.random.uniform(-1,1,1).item()*0.05,
                                  np.random.uniform(-1,1,1).item()*0.05,
                                  np.random.uniform(-12.56,12.56,1).item()*0.05,
                                  np.random.uniform(-28.27,28.27,1).item()*0.05])

    lunarlander_org_noise = np.array([np.random.uniform(-1.25,1.25,1).item()*0.05,
                                      np.random.uniform(0,1.25,1).item()*0.05,
                                      np.random.uniform(-10,10,1).item()*0.05,
                                      np.random.uniform(-10, 10, 1).item()*0.05,
                                      np.random.uniform(-6.28,6.28,1).item()*0.05,
                                      np.random.uniform(-10,10,1).item()*0.05,
                                      0.0,0.0])

    net = total_net(6, 7, 1, 1)
    net.load_state_dict(torch.load("./trained_model_para/acrobot_1/best_attnet_acrobot_mlp1layers_relu_sigmoid_plus_7_1hidden_ppo_agent_1.pth"))

    net.eval()
    seed_list = [555, 666, 888, 999]
    noise_degree = [12, 11, 10]
    mode_list = [True, False]
    logger = setup_logger('testing result', './logs/test_trained_net/acrobot_1/best_attnet_acrobot_mlp1layers_relu_sigmoid_plus_7_1hidden_nd_121110_ppo_agent_1.log')
    logger1 = setup_logger('supervise','./logs/test_trained_net/acrobot_1/best_attnet_acrobot_mlp1layers_relu_sigmoid_plus_7_1hidden_nd_121110_ppo_agent_1_supervise.log')
    logger.info("###########################")
    logger.info("###### testing start ######")
    logger.info("###########################")
    mean_reward, std_reward = evaluate_policy(agent, env_val, n_eval_episodes=100)
    logger.info(f"##################### with no noise agent_mean_reward:{mean_reward} ##################")
    '''''
    for i in range(len(seed_list)):
        env.seed(seed_list[i])
        env.reset()
        init_state, env_state = env.get_state()
        ep_reward, step = play_game(env, init_state, env_state, agent, 300)
        logger.info(f"############################ env_seed:{seed_list[i]}  org_ep_reward:{ep_reward} ############################")
        for j in range(len(noise_degree)):
            logger.info("###### noise degree {} ######".format(noise_degree[j]))
            for k in range(len(mode_list)):
                reward_list = []
                for e in tqdm(range(10)):
                    ep_reward, step = play_game_add_noise(env, init_state, env_state, agent, net, 300, cartpole_org_noise, noise_degree[j], logger1, mode_list[k])
                    reward_list.append(ep_reward)
                mean_reward = np.mean(reward_list)
                logger.info("mode:{}, noise_degree:{}, mean_reward:{}".format(mode_list[k], noise_degree[j], mean_reward))
    '''''
    env.seed(seed=2025)
    for d in range(len(noise_degree)):
        logger.info(f"###################### noise_degree:{noise_degree[d]} #######################")
        for k in range(len(mode_list)):
            reward_list = []
            logger1.info(f"################# noise_degree:{noise_degree[d]}, mode:{mode_list[k]} ######################")
            for e in tqdm(range(100)):
                logger1.info(f"############################ episode:{e} #############################")
                env.reset()
                init_state ,  env_state = env.get_state()
                ep_reward, step = play_game_add_noise(env,init_state, env_state, agent, net, 300,
                                                      noise_degree[d], logger1, mode_list[k])
                reward_list.append(ep_reward)
            mean_reward = np.mean(reward_list)
            logger.info("noise_degree:{}, mode:{}, mean_reward:{}".format(noise_degree[d],mode_list[k],mean_reward))


