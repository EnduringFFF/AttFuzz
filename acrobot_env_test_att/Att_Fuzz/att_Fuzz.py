import copy
import math

import numpy as np


class Fuzz:
    def __init__(self):
        # 初始化模糊测试过程中各类数据的总存储器
        self.corpus = []
        self.env_states = []
        self.rewards = []
        self.new_probs = []
        self.final_states = []
        self.result = []
        #self.att_types = []
        self.att_cover_rates = []
        self.entropys = []
        self.att_energys = []
        self.seed_choose_counts = []

        # 初始化每一个测试回合需要的变量
        self.cur_init_state = None
        self.cur_env_state = None
        self.cur_reward = None
        self.cur_new_prob = None
        self.cur_final_state = None
        #self.cur_att_types = None
        self.cur_att_cover_rate = None
        self.cur_entropy = None
        self.cur_att_energy = None
        self.cur_index = None
        self.cur_att_energys_sum = 0
        self.cur_entropys_sum = 0

    def get_seed(self):
        new_probs_tmp = np.array(self.new_probs)
        new_probs_tmp -= np.min(new_probs_tmp)
        new_probs_tmp += 0.0001
        #new_probs_tmp = np.array(self.new_probs)
        index = np.random.choice(range(len(self.corpus)), 1, p=new_probs_tmp / new_probs_tmp.sum())[0]
        self.seed_choose_counts[index] -= 1
        self.cur_index = index
        self.cur_init_state = self.corpus[index]
        self.cur_env_state = self.env_states[index]
        self.cur_reward = self.rewards[index]
        self.cur_final_state = self.final_states[index]
        #self.cur_att_types = self.att_types[index]
        self.cur_att_cover_rate = self.att_cover_rates[index]
        self.cur_new_prob = self.new_probs[index]
        self.cur_att_energy = self.att_energys[index]
        self.cur_entropy = self.entropys[index]

        if self.seed_choose_counts[index] <= 0:
            self.corpus.pop(index)
            self.env_states.pop(index)
            self.rewards.pop(index)
            self.final_states.pop(index)
            #self.att_types.pop(index)
            self.att_cover_rates.pop(index)
            #self.cur_entropys_sum -= self.entropys[index]
            self.entropys.pop(index)
            self.new_probs.pop(index)
            #self.cur_att_energys_sum -= self.att_energys[index]
            self.att_energys.pop(index)
            self.seed_choose_counts.pop(index)
            self.cur_index = None

        return self.cur_init_state, self.cur_env_state

    def add_seed(self, init_state, env_state, final_state, reward, ep_att_cover_rate, entropy, new_prob, ep_att_energy):
        index = self.cur_index
        if index is not None:
            self.corpus[index] = init_state
            self.env_states[index] = env_state
            self.rewards[index] = reward
            self.final_states[index] = final_state
            #self.att_types[index] = ep_att_types
            self.att_cover_rates[index] = ep_att_cover_rate
            self.entropys[index] = entropy
            #self.cur_entropys_sum += entropy
            self.att_energys[index] = ep_att_energy
            #self.cur_att_energys_sum += ep_att_energy
            self.new_probs[index] = new_prob
            self.seed_choose_counts[index] = 5
        else:
            self.corpus.append(init_state)
            self.env_states.append(env_state)
            self.rewards.append(reward)
            self.final_states.append(final_state)
            #self.att_types.append(ep_att_types)
            self.att_cover_rates.append(ep_att_cover_rate)
            self.entropys.append(entropy)
            #self.cur_entropys_sum += entropy
            self.new_probs.append(new_prob)
            self.att_energys.append(ep_att_energy)
            #self.cur_att_energys_sum += ep_att_energy
            self.seed_choose_counts.append(5)

    def mutation(self, init_state, rng):
        delta_state = rng.uniform(low=-0.001, high=0.001, size=(4,))
        mutated_state = init_state + delta_state
        mutated_state = np.clip(mutated_state, -0.1, 0.1)
        return mutated_state

    def add_crash(self, init_state, env_state, consumed_time):
        result = (init_state, env_state, consumed_time)
        self.result.append(result)
        index = self.cur_index
        if self.cur_index is not None:
            self.corpus.pop(index)
            self.env_states.pop(index)
            self.rewards.pop(index)
            self.final_states.pop(index)
            #self.att_types.pop(index)
            self.att_cover_rates.pop(index)
            #self.cur_entropys_sum -= self.entropys[index]
            self.entropys.pop(index)
            self.new_probs.pop(index)
            #self.cur_att_energys_sum -= self.att_energys[index]
            self.att_energys.pop(index)
            self.seed_choose_counts.pop(index)
            self.cur_index = None
        return True

class Grid:
    def __init__(self, min_vec, max_vec, grid_dim):
        self.min_vec = min_vec
        self.max_vec = max_vec
        self.grid_dim = grid_dim
        self.state_dim = self.min_vec.shape[0]
        self.total_ab_states_num = pow(self.grid_dim, self.state_dim)
        self.unit = (self.max_vec - self.min_vec) / self.grid_dim
        self.total_att_dict = {}
        self.episode_att_dict = {}
        #self.episode_max_att_types = 0
        #self.episode_min_att_types = float('inf')
        self.ep_max_att_cover_rate = 0
        self.ep_min_att_cover_rate = float('inf')

    def att_record(self, att):
        '''''
        tmp = (((att - self.min_vec) // self.unit) - 2).astype(np.int8)
        one_step_att_energy = 0
        str_sign = ''
        for a in tmp:
            one_step_att_energy += abs(a)
            str_sign += str(a)
        one_step_att_energy /= self.state_dim
        self.episode_att_dict[str_sign] = self.episode_att_dict.get(str_sign, 0) + 1
        return one_step_att_energy
        '''''
        tmp = (((att - self.min_vec) // self.unit)).astype(np.int8)
        str_sign = ''
        for a in tmp:
            str_sign += str(a)
        self.episode_att_dict[str_sign] = self.episode_att_dict.get(str_sign, 0) + 1