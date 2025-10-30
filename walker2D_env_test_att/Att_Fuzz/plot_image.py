import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import lineStyles
# 设置全局字体为 SimHei (黑体) 或其他中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 或 ['Microsoft YaHei'] 微软雅黑 等
plt.rcParams['axes.unicode_minus'] = False
# 读取数据集
good_result_df_1 = pd.read_csv('./logs/eps_att_list_best_attnet_walker2D_mlp1layers_relu_sigmoid_plus_18_4hidden_sac_agent_1_good_oneep_result.csv')
bad_result_df_1 = pd.read_csv('./logs/eps_att_list_best_attnet_walker2D_mlp1layers_relu_sigmoid_plus_18_4hidden_sac_agent_1_bad_oneep_result.csv')
good_result_df_2 = pd.read_csv('F:/New/cartpole_env_test_att/Att_Fuzz/logs/eps_att_list_best_attnet_cartpole_mlp1layers_relu_sigmoid_plus_5_1hidden_ppo_agent_1_good_oneep_result.csv')
bad_result_df_2 = pd.read_csv('F:/New/cartpole_env_test_att/Att_Fuzz/logs/eps_att_list_best_attnet_cartpole_mlp1layers_relu_sigmoid_plus_5_1hidden_ppo_agent_1_bad_oneep_result.csv')
good_result_df_3 = pd.read_csv('F:/New/hopper_env_test_att/Att_Fuzz/logs/eps_att_list_best_attnet_hopper_mlp1layers_relu_sigmoid_plus_12_4hidden_sac_agent_1_2_good_oneep_result.csv')
bad_result_df_3 = pd.read_csv('F:/New/hopper_env_test_att/Att_Fuzz/logs/eps_att_list_best_attnet_hopper_mlp1layers_relu_sigmoid_plus_12_4hidden_sac_agent_1_2_bad_oneep_result.csv')
good_result_df_4 = pd.read_csv('F:/New/inverted_double_pendulum_env_test_att/Att_Fuzz/logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_4hidden_ppo_agent_1_good_result.csv')
bad_result_df_4 = pd.read_csv('F:/New/inverted_double_pendulum_env_test_att/Att_Fuzz/logs/eps_att_list_best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_4hidden_ppo_agent_1_bad_result.csv')


# 设置图片清晰度
#plt.rcParams['figure.dpi'] = 300

# 创建画布
#fig, axes = plt.subplots(figsize=(12, 8))
plt.figure(figsize=(35, 10), dpi=300)
plt.subplot(1,3,1)
'''''
# 绘制均值对比折线图
axes[0].plot(good_result_df['Unnamed: 0'], good_result_df['mean'], label='good', color='blue')
axes[0].plot(bad_result_df['Unnamed: 0'], bad_result_df['mean'], label='bad', color='red')
axes[0].set_title('mean contrast')
axes[0].set_xlabel('steps')
axes[0].set_ylabel('mean')
axes[0].legend()
'''''
'''''
plt.subplot(1,3,1)
# 绘制坏结果数据的标准差折线图
plt.plot(good_result_df_1['Unnamed: 0'], good_result_df_1['std'], linestyle='-', label='成功', color='blue')
plt.plot(bad_result_df_1['Unnamed: 0'], bad_result_df_1['std'], linestyle='-',marker='o',label='失败', color='red')
plt.xticks(np.arange(0,1200,200),fontsize=20)
plt.yticks(np.arange(0,0.55,0.05),fontsize=20)
plt.xlim((0,1000))
plt.ylim((0,0.50))
#axes.set_title('std contrast')
plt.title('Walker2D', fontdict={'family':'Times New Roman','size':16},fontsize=40)
plt.xlabel('时间步',fontsize=25)
plt.ylabel('注意力向量标准差',fontsize=25)
plt.legend(fontsize=20)
'''''
plt.subplot(1,3,1)
# 绘制坏结果数据的标准差折线图
plt.plot(good_result_df_2['Unnamed: 0'], good_result_df_2['std'], linestyle='-', label='成功', color='blue')
plt.plot(bad_result_df_2['Unnamed: 0'], bad_result_df_2['std'], linestyle='-',marker='o',label='失败', color='red')
plt.xticks(np.arange(0,550,50),fontsize=20)
plt.yticks(np.arange(0,0.35,0.05),fontsize=20)
plt.xlim((0,500))
plt.ylim((0,0.30))
#axes.set_title('std contrast')
plt.title('CartPole', fontdict={'family':'Times New Roman','size':16},fontsize=40)
plt.xlabel('时间步',fontsize=25)
plt.ylabel('注意力向量标准差',fontsize=25)
plt.legend(fontsize=20)

plt.subplot(1,3,2)
# 绘制坏结果数据的标准差折线图
plt.plot(good_result_df_3['Unnamed: 0'], good_result_df_3['std'], linestyle='-', label='成功', color='blue')
plt.plot(bad_result_df_3['Unnamed: 0'], bad_result_df_3['std'], linestyle='-',marker='o',label='失败', color='red')
plt.xticks(np.arange(0,1200,200),fontsize=20)
plt.yticks(np.arange(0,0.55,0.05),fontsize=20)
plt.xlim((0,1000))
plt.ylim((0,0.50))
#axes.set_title('std contrast')
plt.title('Hopper', fontdict={'family':'Times New Roman','size':16},fontsize=40)
plt.xlabel('时间步',fontsize=25)
plt.ylabel('注意力向量标准差',fontsize=25)
plt.legend(fontsize=20)

plt.subplot(1,3,3)
# 绘制坏结果数据的标准差折线图
plt.plot(good_result_df_4['Unnamed: 0'], good_result_df_4['std'], linestyle='-', label='成功', color='blue')
plt.plot(bad_result_df_4['Unnamed: 0'], bad_result_df_4['std'], linestyle='-',marker='o',label='失败', color='red')
plt.xticks(np.arange(0,1200,200),fontsize=20)
plt.yticks(np.arange(0,0.45,0.05),fontsize=20)
plt.xlim((0,1000))
plt.ylim((0,0.40))
#axes.set_title('std contrast')
plt.title('InvertedDoublePendulum', fontdict={'family':'Times New Roman','size':16},fontsize=40)
plt.xlabel('时间步',fontsize=25)
plt.ylabel('注意力向量标准差',fontsize=25)
plt.legend(fontsize=20)
# 自动调整子图布局
plt.tight_layout()
plt.savefig('./show.png')
# 显示图形
plt.show()