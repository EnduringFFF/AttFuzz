import pandas as pd
import re
# 读取txt文件
txt_file_path_1 = './logs/eps_att_list_best_attnet_hopper_mlp1layers_relu_sigmoid_plus_12_4hidden_sac_agent_1_2_good_oneep.txt'
csv_file_path_1 = './logs/eps_att_list_best_attnet_hopper_mlp1layers_relu_sigmoid_plus_12_4hidden_sac_agent_1_2_good_oneep.csv'
# 使用pandas读取txt文件
with open(txt_file_path_1, 'r') as file:
    data = file.read()
file.close()
data = re.sub(r'[\[\]]','', data)
with open(txt_file_path_1, 'w') as file:
    file.write(data)
file.close()
df = pd.read_csv(txt_file_path_1, delimiter=', ', engine='python')
# 将数据写入csv文件
df.to_csv(csv_file_path_1, index=False)
print(f"Successfully converted {txt_file_path_1} to {csv_file_path_1}.")

txt_file_path_2 = './logs/eps_att_list_best_attnet_hopper_mlp1layers_relu_sigmoid_plus_12_4hidden_sac_agent_1_2_bad_oneep.txt'
csv_file_path_2 = './logs/eps_att_list_best_attnet_hopper_mlp1layers_relu_sigmoid_plus_12_4hidden_sac_agent_1_2_bad_oneep.csv'
# 使用pandas读取txt文件
with open(txt_file_path_2, 'r') as file:
    data = file.read()
file.close()
data = re.sub(r'[\[\]]','', data)
with open(txt_file_path_2, 'w') as file:
    file.write(data)
file.close()
df = pd.read_csv(txt_file_path_2, delimiter=', ', engine='python')
# 将数据写入csv文件
df.to_csv(csv_file_path_2, index=False)
print(f"Successfully converted {txt_file_path_2} to {csv_file_path_2}.")