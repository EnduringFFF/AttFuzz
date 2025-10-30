import copy
import time
import h5py
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from collecting_data.collecting_training_data import myDataset
from total_network import total_net
import pandas as pd
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
import os

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


def train_model_process(model, train_dataloader, val_dataloader, num_epochs, save_path):
    device_ids = list(range(torch.cuda.device_count()))
    # device_ids = device_ids[:1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    # parallel_model = nn.DataParallel(model, device_ids=device_ids).to(device)
    # parallel_model = parallel_model.module

    # 使用Adam优化器，设置学习率为0.001
    optimizer = optim.SGD(model.parameters(), lr=0.008, momentum=0.9, weight_decay=0.005)
    # optimizer = DataParallel(optimizer, device_ids=device_ids)

    # 设置损失函数
    loss_fn = nn.BCELoss()

    # 复制当前模型参数
    model_best_parameters = copy.deepcopy(model.state_dict())

    # 最高准确度
    best_acc = 0.0
    # 训练集loss值列表
    train_loss_all = []
    # 验证集loss值列表
    val_loss_all = []
    # 训练集准确度列表
    train_acc_all = []
    # 验证集准确度列表
    val_acc_all = []

    # 当前时间
    begin_time = time.time()

    # tensorboard
    writer = SummaryWriter(log_dir='./logs/attention_Net/cartpole/')

    for i in range(num_epochs):
        print(f"--------epoch {i + 1}/{num_epochs} --------")

        # 初始化every epoch 参数
        train_loss_epoch = 0.0
        train_corrects_epoch = 0
        val_loss_epoch = 0.0
        val_corrects_epoch = 0
        train_data_num = 0
        val_date_num = 0

        # 训练过程
        model.train()
        for step, [obs_seq, labels] in tqdm(enumerate(train_dataloader)):
            obs_seq = obs_seq.to(device).float()
            labels = labels.to(device).float()
            labels = labels.view(-1, 1)
            outputs = model.forward(obs_seq, 'mlp', is_train=True)
            outputs_label = outputs.round().int()
            loss = loss_fn(outputs, labels)

            # 反向传播计算，启动优化器
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_epoch += loss.item() * len(labels)
            train_corrects_epoch += (outputs_label == labels).sum().item()
            train_data_num += len(labels)

        # 验证过程
        model.eval()
        with torch.no_grad():
            for step, [obs_seq, labels] in tqdm(enumerate(val_dataloader)):
                obs_seq = obs_seq.to(device).float()
                labels = labels.to(device).float()
                labels = labels.view(-1, 1)
                outputs = model.forward(obs_seq, 'mlp', is_train=True)
                outputs_label = outputs.round().int()
                loss = loss_fn(outputs, labels)

                val_loss_epoch += loss.item() * len(labels)
                val_corrects_epoch += (outputs_label == labels).sum().item()
                val_date_num += len(labels)
        writer.add_scalar('loss/train_loss', train_loss_epoch / train_data_num, i)
        writer.add_scalar('acc/train_corrects', train_corrects_epoch / train_data_num, i)
        writer.add_scalar('loss/val_loss', val_loss_epoch / val_date_num, i)
        writer.add_scalar('acc/val_corrects', val_corrects_epoch / val_date_num, i)
        writer.add_scalar('learning_rate', optimizer.param_groups[0]["lr"], i)
        train_loss_all.append(train_loss_epoch / train_data_num)
        train_acc_all.append(train_corrects_epoch / train_data_num)
        val_loss_all.append(val_loss_epoch / val_date_num)
        val_acc_all.append(val_corrects_epoch / val_date_num)

        print(f"epoch:{i + 1} train loss:{train_loss_all[-1]:.4f}, train acc:{train_acc_all[-1]:.4f}")
        print(f"epoch:{i + 1} val loss:{val_loss_all[-1]:.4f}, val acc:{val_acc_all[-1]:.4f}")

        # 寻找最高准确度
        if val_acc_all[-1] > best_acc:
            best_acc = val_acc_all[-1]
            # 保存最高准确度对应的模型参数
            model_best_parameters = copy.deepcopy(model.state_dict())

        # 训练耗费时间
        time_assuming = time.time() - begin_time
        print(f"本轮训练和验证耗费时间为{time_assuming // 60:.0f}分{time_assuming % 60:.0f}秒")

    writer.close()
    # 保存最优模型参数
    torch.save(model_best_parameters, save_path)

    train_results = {"epoch": range(num_epochs),
                     "train_loss_all": train_loss_all,
                     "val_loss_all": val_loss_all,
                     "train_acc_all": train_acc_all,
                     "val_acc_all": val_acc_all}
    return train_results


def create_dataset(total_input_data, total_tag_data, batch_size):
    seg_point = int(len(total_tag_data) * 0.7)
    state = np.random.get_state()
    np.random.shuffle(total_input_data)
    np.random.set_state(state)
    np.random.shuffle(total_tag_data)
    dataset_train = myDataset(total_input_data[:seg_point], total_tag_data[:seg_point])
    dataset_test = myDataset(total_input_data[seg_point:], total_tag_data[seg_point:])

    train_loader = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset_test, batch_size=batch_size, shuffle=True)
    return train_loader, test_loader


def matplot_train_results(train_results):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_results["epoch"], train_results["train_loss_all"], "ro-", label="train loss")
    plt.plot(train_results["epoch"], train_results["val_loss_all"], "gs-", label="val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.subplot(1, 2, 2)
    plt.plot(train_results["epoch"], train_results["train_acc_all"], "ro-", label="train acc")
    plt.plot(train_results["epoch"], train_results["val_acc_all"], "gs-", label="val acc")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.show()


if __name__ == "__main__":
    collected_data = h5py.File("F:/New/inverted_double_pendulum_env_test_att/Att_Fuzz/attention_suits/collecting_data/data_storage/total_collected_data_invert_double_pendulum_ppo_agent_1_20.hdf5", 'r')
    total_obs_cartpole1 = collected_data['collected_obs_cartpole'][:]
    total_arg_cartpole1 = collected_data['collected_arg_cartpole'][:]
    print(total_arg_cartpole1.shape, total_obs_cartpole1.shape)

    collected_data = h5py.File("F:/New/inverted_double_pendulum_env_test_att/Att_Fuzz/attention_suits/collecting_data/data_storage/total_collected_data_invert_double_pendulum_ppo_agent_1_20_bad1.hdf5", 'r')
    total_obs_cartpole2 = collected_data['collected_obs_cartpole'][:]
    total_arg_cartpole2 = collected_data['collected_arg_cartpole'][:]
    print(total_arg_cartpole2.shape, total_obs_cartpole2.shape)

    '''''
    collected_data = h5py.File("F:/New/data_storage/cartpole/total_collected_data_cartpole_bad.hdf5", 'r')
    total_obs_cartpole3 = collected_data['collected_obs_cartpole']
    total_arg_cartpole3 = collected_data['collected_arg_cartpole']
    print(total_arg_cartpole3.shape, total_obs_cartpole3.shape)
    '''''

    total_obs_data_cartpole = np.vstack((total_obs_cartpole1, total_obs_cartpole2))
    total_arg_data_cartpole = np.vstack((total_arg_cartpole1, total_arg_cartpole2))
    total_arg_data_cartpole = np.reshape(total_arg_data_cartpole[:, 2], (len(total_arg_data_cartpole), 1))
    print(total_obs_data_cartpole.shape, total_arg_data_cartpole.shape)

    '''''
    total_obs_data_cartpole = total_obs_cartpole1
    total_arg_data_cartpole = np.reshape(total_arg_cartpole1[:,2], (len(total_arg_cartpole1), 1))
    print(total_obs_data_cartpole.shape, total_arg_data_cartpole.shape)
    '''''
    '''''
    train_loader, test_loader = create_dataset(total_obs_data_cartpole, total_arg_data_cartpole, 256)
    net = total_net(11, 12, 1, 1)
    model_save_path = "./trained_model_para/best_attnet_inverted_double_pendulum_mlp1layers_relu_sigmoid_plus_12_1hidden_20_ppo_agent_1.pth"
    train_results = train_model_process(net, train_loader, test_loader, 50, model_save_path)
    '''''