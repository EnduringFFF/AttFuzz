import pickle

import numpy as np
from flatbuffers.packer import int64


def compute_input_cover(datas, k):
    min_vec = np.array([-0.1,-0.1,-0.1, -1, -1, -1])
    max_vec = np.array([0.1,0.1,0.1, 1, 1, 1])
    dim = len(max_vec)
    total_input_nums = pow(k, dim)
    unit = (max_vec - min_vec) / k
    memory_dict = {}
    for data in datas:
        data = data[0]
        data = np.append(data[0], data[1])
        tmp = ((data - min_vec) // unit)
        tmp += 1
        abs_state = []
        for i in range(dim):
            abs_state.append(tmp[i])
        abs_state = str(abs_state)
        memory_dict[abs_state] = memory_dict.get(abs_state, 1)
    input_cover = sum(memory_dict.values()) / total_input_nums
    return input_cover

if __name__ == "__main__":
    list1 = [1,2,3,4,5]
    aver_att_cover = 0
    for i in list1:
        with open(f'F:/New/inverted_double_pendulum_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_12_1hidden_20_env_seed_2026_10000_1hours_ppo_agent_1_after_change_noise_{i}.pkl', 'rb') as f:
            result = pickle.load(f)
        att_fuzz_input_datas = result
        att_fuzz_input_cover = compute_input_cover(att_fuzz_input_datas, 50)
        aver_att_cover += att_fuzz_input_cover
        #print(att_fuzz_input_cover)
    print(aver_att_cover/5)
    list2 = [1,2,3,4,5]
    aver_cure_cover = 0
    for i in list2:
        with open(f'F:/New/inverted_double_pendulum_env_test_att/Fuzz_data/fuzz_results_Cure_Fuzz_env_seed_2026_10000_1hours_ppo_agent_1_intrinsic_0.0001_0.001_0.01_change_noise_{i}.pkl', 'rb') as f:
            result = pickle.load(f)
        cure_fuzz_input_datas = result
        cure_fuzz_input_cover = compute_input_cover(cure_fuzz_input_datas, 50)
        aver_cure_cover += cure_fuzz_input_cover
        #print(cure_fuzz_input_cover)
    print(aver_cure_cover/5)
    '''''
    with open('F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Random_Fuzz_tsne_10000_0.5hours_ppo_agent_1.pkl', 'rb') as f:
        result = pickle.load(f)
    random_fuzz_input_datas = np.array(result[0])
    random_fuzz_input_cover = compute_input_cover(random_fuzz_input_datas, 30)
    print(random_fuzz_input_cover)
    '''''