import pickle

import numpy as np
from flatbuffers.packer import int64


def compute_input_cover(datas, k):
    min_vec = np.array([-0.1, -0.1, -0.1, -0.1])
    max_vec = np.array([0.1, 0.1, 0.1, 0.1])
    dim = len(max_vec)
    total_input_nums = pow(k, dim)
    unit = (max_vec - min_vec) / k
    memory_dict = {}
    for data in datas:
        data = data[0]
        tmp = ((data - min_vec) // unit)
        tmp += 1
        abs_state = []
        for i in range(dim):
            abs_state.append(tmp[i])
        abs_state = str(abs_state)
        memory_dict[abs_state] = memory_dict.get(abs_state, 1)
    input_cover = sum(memory_dict.values())/total_input_nums
    return input_cover

if __name__ == "__main__":
    file_list = [2, 3, 4, 5]
    aver_att_fuzz_cover = 0
    with open(
            'F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_env_seed_2026_20000_1hours_ppo_agent_1_after_max_1.pkl',
            'rb') as f:
        result = pickle.load(f)
    att_fuzz_input_datas = result
    att_fuzz_input_cover = compute_input_cover(att_fuzz_input_datas, 50)
    aver_att_fuzz_cover += att_fuzz_input_cover
    # print(att_fuzz_input_cover)
    for i in file_list:
        with open(
                f'F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_env_seed_2026_20000_1hours_ppo_agent_1_after_max_{i}.pkl',
                'rb') as f:
            result = pickle.load(f)
        cure_fuzz_input_datas = result
        cure_fuzz_input_cover = compute_input_cover(cure_fuzz_input_datas, 50)
        aver_att_fuzz_cover += cure_fuzz_input_cover
        # print(cure_fuzz_input_cover)
    print(aver_att_fuzz_cover / 5)
    aver_cure_fuzz_cover = 0
    with open(
            f'F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Cure_Fuzz_20000_1hours_ppo_agent_1_intrinsic_20_0.001_0.001_0.1.pkl',
            'rb') as f:
        result = pickle.load(f)
    cure_fuzz_input_datas = result
    cure_fuzz_input_cover = compute_input_cover(cure_fuzz_input_datas, 50)
    aver_cure_fuzz_cover += cure_fuzz_input_cover
    # print(cure_fuzz_input_cover)
    for i in file_list:
        with open(
                f'F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Cure_Fuzz_20000_1hours_ppo_agent_1_intrinsic_20_0.001_0.001_0.1_{i}.pkl',
                'rb') as f:
            result = pickle.load(f)
        cure_fuzz_input_datas = result
        cure_fuzz_input_cover = compute_input_cover(cure_fuzz_input_datas, 50)
        aver_cure_fuzz_cover += cure_fuzz_input_cover
    print(aver_cure_fuzz_cover / 5)
    '''''
    with open('F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Att_Fuzz_tsne_10000_0.5hours_ppo_agent_1.pkl', 'rb') as f:
        result = pickle.load(f)
    att_fuzz_input_datas = np.array(result[0])
    att_fuzz_input_cover = compute_input_cover(att_fuzz_input_datas, 30)
    print(att_fuzz_input_cover)

    with open('F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Cure_Fuzz_tsne_10000_0.5hours_ppo_agent_1.pkl', 'rb') as f:
        result = pickle.load(f)
    cure_fuzz_input_datas = np.array(result[0])
    cure_fuzz_input_cover = compute_input_cover(cure_fuzz_input_datas, 30)
    print(cure_fuzz_input_cover)
    
    with open('F:/New/acrobot_env_test_att/Fuzz_data/fuzz_results_Random_Fuzz_tsne_10000_0.5hours_ppo_agent_1.pkl', 'rb') as f:
        result = pickle.load(f)
    random_fuzz_input_datas = np.array(result[0])
    random_fuzz_input_cover = compute_input_cover(random_fuzz_input_datas, 30)
    print(random_fuzz_input_cover)
    '''''