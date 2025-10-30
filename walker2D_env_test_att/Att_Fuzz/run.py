import copy
import math
import pickle
from datetime import time
import time
import numpy as np
import torch
from stable_baselines3 import DQN, PPO, SAC
from sympy.physics.quantum.density import entropy
from tqdm import tqdm
import gymnasium_mod as gym
from att_Fuzz import Fuzz, Grid
from attention_suits.total_network import total_net
from utils import play_game, setup_logger
from walker2D_env_test_att.Att_Fuzz.utils import play_game_pure


def main():
    env = gym.make('Walker2d_mod-v5', render_mode='rgb_array')
    env.seed(seed=2026)
    agent = SAC.load('F:/New/walker2D_env_test_att/agents/Walker2d_sac.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })

    net = total_net(17, 18, 1, 1)
    net.load_state_dict(torch.load(
        "F:/New/walker2D_env_test_att/Att_Fuzz/attention_suits/trained_model_para/best_attnet_walker2D_mlp1layers_relu_sigmoid_plus_18_2hidden_20_sac_agent_1.pth"))
    net.eval()
    grid = Grid(np.zeros((17,)), np.ones((17,)), 20)
    max_episode_length = 1000
    np.random.seed(seed=2025)
    fuzzer = Fuzz()
    corpus_num = 10000
    i = 0
    pbar = tqdm(total=corpus_num)
    # 初始化种子池
    logger = setup_logger('init corpus', './logs/init_corpus_att_all_net_18_2hidden_20_sac_agent_1_env_seed_2026_10000_1hours_after_change_noise_6.log')
    logger.info("######################### starting init corpus##########################")

    while i < corpus_num:
        obs = env.reset_model()
        init_state, env_state = env.get_state()
        ep_reward, ep_att_energy, ep_att_cover_rate, final_state, step, is_crash, ep_att_time = play_game(env, agent,
                                                                                                          net,
                                                                                                          init_state,
                                                                                                          env_state,
                                                                                                          max_episode_length,
                                                                                                          grid)
        if is_crash:
            continue
        else:
            mutated_state = fuzzer.mutation(init_state, np.random)
            mut_ep_reward, mut_final_state, step, is_crash = play_game_pure(env, agent, mutated_state, env_state, max_episode_length)
            entropy = np.linalg.norm(np.asarray(final_state) - np.asarray(mut_final_state))
            new_prob = ((ep_att_energy - 0.3)*10) + entropy*0.1 #math.exp(-(ep_att_cover_rate-1)*100) + ((ep_att_energy - 0.3)*10) + entropy*0.1
            fuzzer.add_seed(init_state, env_state, final_state, ep_reward, ep_att_cover_rate, entropy, new_prob,
                            ep_att_energy)
            logger.info(
                f"index:{i},ep_reward:{'%.4f' % ep_reward},att_cover_rate:{'%.4f' % ep_att_cover_rate},min_att_cover_rate:{'%.4f'% grid.ep_min_att_cover_rate},att_energy:{'%.4f' % ep_att_energy},entropy:{'%.4f' % entropy},new_prob:{'%.4f' % new_prob}")
            i += 1
            pbar.update(1)
    fuzzer.seed_choose_counts = [5]*len(fuzzer.corpus)

    # 开始进行模糊测试
    logger.info("########################## starting fuzz ##########################")
    start_fuzz_time = time.time()
    cur_time = time.time()
    pbar = tqdm(total=corpus_num)
    tsne_plot_data = [[], []]
    test_count = 0
    total_att_time = 0
    while cur_time - start_fuzz_time < 3600*1 and len(fuzzer.corpus) > 0:
        is_add_corpus = False
        init_state, env_state = fuzzer.get_seed()
        mutated_state = fuzzer.mutation(init_state, np.random)
        tsne_plot_data[0].append(mutated_state)
        ep_reward, ep_att_energy, ep_att_cover_rate, final_state, step, is_crash, ep_att_time = play_game(env, agent,
                                                                                                          net,
                                                                                                          mutated_state,
                                                                                                          env_state,
                                                                                                          max_episode_length,
                                                                                                          grid)
        total_att_time += ep_att_time
        entropy = np.linalg.norm(np.asarray(final_state) - np.asarray(fuzzer.cur_final_state))
        new_prob = ((ep_att_energy - 0.3)*10) + entropy*0.1 #math.exp(-(ep_att_cover_rate-1)*100) + ((ep_att_energy - 0.3)*10) + entropy*0.1
        test_count += 1
        if is_crash:
            pbar.update(1)
            tsne_plot_data[1].append(int(1))
            m, s = divmod(time.time() - start_fuzz_time, 60)
            h, m = divmod(m, 60)
            fuzzer.add_crash(mutated_state, env_state, (h, m, s))
            logger.info(f"found {len(fuzzer.result)} crash, consumed_time:{'%d' % h}:{'%d' % m}:{'%d' % s}")
        else:
            tsne_plot_data[1].append(int(0))
            if ep_att_cover_rate <= grid.ep_min_att_cover_rate * 1.005 or ep_att_energy > fuzzer.cur_att_energy or ep_reward < fuzzer.cur_reward or entropy > 10:
            #if ep_reward < fuzzer.cur_reward or entropy > 10:
                init_state = copy.deepcopy(mutated_state)
                e_state = copy.deepcopy(env_state)
                fuzzer.add_seed(init_state, e_state, final_state, ep_reward, ep_att_cover_rate, entropy, new_prob,
                                ep_att_energy)
                is_add_corpus = True
        cur_time = time.time()
        logger.info(
            f"test_count:{test_count},ep_reward:{'%.4f' % ep_reward},mu_att_cover_rate:{'%.4f' % ep_att_cover_rate},min_att_cover_rate:{'%.4f'% grid.ep_min_att_cover_rate},org_att_cover_rate:{'%.4f' % fuzzer.cur_att_cover_rate},cur_att_energy:{'%.4f' % ep_att_energy},org_att_energy:{'%.4f' % fuzzer.cur_att_energy},new_prob:{'%.4f' % new_prob},is_crash:{is_crash},is_add_corpus:{is_add_corpus},len_corpus:{len(fuzzer.corpus)}")
    m1, s1 = divmod(time.time() - start_fuzz_time, 60)
    h1, m1 = divmod(m1, 60)
    logger.info(
        f"total_test_count:{test_count}, total_crash:{len(fuzzer.result)}, total_consumed_time:{'%d' % h1}:{'%d' % m1}:{'%d' % s1}, total_att_time:{total_att_time}")

    with open('F:/New/walker2D_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_18_2hidden_20_env_seed_2026_10000_1hours_sac_agent_1_after_change_noise_6.pkl', 'wb') as f:
        pickle.dump(fuzzer.result, f)
    #collected_data = h5py.File(".data/cartpole/fuzz_results.hdf5", 'w')
    #collected_data.create_dataset('fuzz_results', data=fuzzer.result)
    with open('F:/New/walker2D_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_18_2hidden_20_env_seed_2026_10000_1hours_sac_agent_1_after_change_noise_6.pkl', 'rb') as f:
        result = pickle.load(f)

    print(len(result[:]))
    with open('F:/New/walker2D_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_18_2hidden_20_env_seed_2026_tsne_10000_1hours_sac_agent_1_after_change_noise_6.pkl', 'wb') as f:
        pickle.dump(tsne_plot_data, f)
    with open('F:/New/walker2D_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_18_2hidden_20_env_seed_2026_tsne_10000_1hours_sac_agent_1_after_change_noise_6.pkl', 'rb') as f:
        result = pickle.load(f)
    print(len(result[:]))

if __name__ == "__main__":
    main()

