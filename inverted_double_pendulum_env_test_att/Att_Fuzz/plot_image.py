import matplotlib.pyplot as plt
import pandas as pd

# 读取数据集
good_result_df = pd.read_csv('./logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_1hidden_ppo_agent_1_oneep_good_result.csv')
bad_result_df = pd.read_csv('./logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_1hidden_ppo_agent_1_oneep_bad_result.csv')


# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 创建画布
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# 绘制均值对比折线图
axes[0].plot(good_result_df['Unnamed: 0'], good_result_df['mean'], label='good', color='blue')
axes[0].plot(bad_result_df['Unnamed: 0'], bad_result_df['mean'], label='bad', color='red')
axes[0].set_title('mean contrast')
axes[0].set_xlabel('steps')
axes[0].set_ylabel('mean')
axes[0].legend()


# 绘制坏结果数据的标准差折线图
axes[1].plot(good_result_df['Unnamed: 0'], good_result_df['std'], label='good', color='blue')
axes[1].plot(bad_result_df['Unnamed: 0'], bad_result_df['std'], label='bad', color='red')
axes[1].set_title('std contrast')
axes[1].set_xlabel('steps')
axes[1].set_ylabel('std')
axes[1].legend()

# 自动调整子图布局
plt.tight_layout()

# 显示图形
plt.show()