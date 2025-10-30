import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 加载两个csv文件
df_good = pd.read_csv('./logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_1hidden_ppo_agent_1_oneep_good.csv', header=None)
df_bad = pd.read_csv('./logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_1hidden_ppo_agent_1_oneep_bad.csv', header=None)
print('df_good基本信息：')
df_good.info()
# 查看df_good行数和列数
rows, columns = df_good.shape
print(f'df_good, rows: {rows}, columns: {columns}')
print('df_bad基本信息：')
df_bad.info()
# 查看df_bad行数和列数
rows, columns = df_bad.shape
print(f'df_bad, rows: {rows}, columns: {columns}')
# 探查df_good中的非数值型数据
non_numeric_good = df_good.select_dtypes(exclude=[np.number]).columns

if non_numeric_good.empty:
    print('df_good中不存在非数值型数据。')
else:
    print('df_good中的非数值型数据列：', non_numeric_good)
    for index in non_numeric_good.T.values:
        df_good[index] = pd.to_numeric(df_good[index], errors='coerce')

# 探查df_bad中的非数值型数据
non_numeric_bad = df_bad.select_dtypes(exclude=[np.number]).columns

if non_numeric_bad.empty:
    print('df_bad中不存在非数值型数据。')
else:
    print('df_bad中的非数值型数据列：', non_numeric_bad)
    for index in non_numeric_bad.T.values:
        df_bad[index] = pd.to_numeric(df_bad[index], errors='coerce')
'''''
# 将df_good和df_bad的数据转换为数值型，若无法转换则将其设置为缺失值
df_good[752] = pd.to_numeric(df_good[752], errors='coerce')
df_good[760] = pd.to_numeric(df_good[760], errors='coerce')
df_good[765] = pd.to_numeric(df_good[765], errors='coerce')
df_good[790] = pd.to_numeric(df_good[790], errors='coerce')
df_bad[667] = pd.to_numeric(df_bad[667], errors='coerce')
# 删除df_good中包含缺失值的行
df_good = df_good.dropna()
df_bad = df_bad.dropna()
'''''

# 按24列一组对数据进行划分
num_vectors_bad = 560
num_vectors_good = 1000
vector_size = 11

# 计算统计量
stats_good = []
stats_bad = []

for i in range(num_vectors_good):
    start_col = i * vector_size
    end_col = start_col + vector_size

    # 提取当前24维向量
    vector_good = df_good.iloc[:, start_col:end_col]
    #vector_bad = df_bad.iloc[:, start_col:end_col]

    # 计算统计量
    mean_good = vector_good.mean().mean()
    std_good = vector_good.stack().std()

    #mean_bad = vector_bad.mean().mean()
    #std_bad = vector_bad.stack().std()

    stats_good.append([mean_good, std_good])
    #stats_bad.append([mean_bad, std_bad])

for i in range(num_vectors_bad):
    start_col = i * vector_size
    end_col = start_col + vector_size

    # 提取当前24维向量
    #vector_good = df_good.iloc[:, start_col:end_col]
    vector_bad = df_bad.iloc[:, start_col:end_col]

    # 计算统计量
    #mean_good = vector_good.mean().mean()
    #std_good = vector_good.stack().std()

    mean_bad = vector_bad.mean().mean()
    std_bad = vector_bad.stack().std()

    #stats_good.append([mean_good, std_good])
    stats_bad.append([mean_bad, std_bad])

# 将统计量转换为DataFrame
stats_good_df = pd.DataFrame(stats_good, columns=['mean', 'std'])
stats_good_df.to_csv('./logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_1hidden_ppo_agent_1_oneep_good_result.csv')
stats_bad_df = pd.DataFrame(stats_bad, columns=['mean', 'std'])
stats_bad_df.to_csv('./logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_1hidden_ppo_agent_1_oneep_bad_result.csv')
print('df_good的统计量：')
print(stats_good_df)
print('df_bad的统计量：')
print(stats_bad_df)

# 绘制箱线图对比均值和标准差
stats_combined = pd.concat([stats_good_df, stats_bad_df], keys=['good', 'bad']).reset_index(level=0).rename(columns={'level_0': 'data set'})

for stat in ['mean', 'std']:
    plt.figure(figsize=(8, 6))
    stats_combined.boxplot(column=stat, by='data set')
    plt.title(f'{stat} boxplot contrast')
    plt.suptitle('')  # 去除默认的子图标题
    plt.xlabel('data set')
    plt.xticks(rotation=45)
    plt.ylabel(stat)
    plt.show()
