import numpy as np

from cartpole_env_test.Att_Fuzz.attention_suits.LSTM import LSTM
# from VGG import VGG_11
import torch.nn as nn
import torch
# from ECA import ECAAttention
# from utils import data_pre_net_process



class total_net(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(total_net, self).__init__()
        # self.CBAM = CBAM(gate_channels)
        # self.CNN = VGG_11()
        self.LSTM = LSTM(input_size, hidden_size, num_layers, output_size)
        self.fc1 = nn.Linear(input_size, input_size)
        self.fc2 = nn.Linear(input_size, input_size)
        self.fc3 = nn.Linear(input_size, input_size)
        #torch.nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
        #torch.nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
        torch.nn.init.xavier_uniform_(self.fc1.weight)
        #self.fc2 = nn.Linear(input_size, input_size)
        # nn.init.xavier_uniform_(self.fc1.weight) # 使用Xavier初始化来初始化权重
        #nn.init.xavier_uniform_(self.fc2.weight)
        # nn.init.uniform_(self.fc1.weight, a=0.0,b=1.0) # 使用He初始化
        self.MLP = nn.Sequential(
            self.fc1,
            nn.Sigmoid()
        )
        # self.ECA = ECAAttention(kernel_size=3)

    def forward(self, x, mode, is_train=False):
        if mode == 'mlp' and is_train:
            # x = torch.abs(x)
            att = self.MLP(x)
            plus = x * att
            # plus[:,:,-2:]=0
            x = x+plus
            x = self.LSTM(x)
            return x
        if mode == 'mlp' and not is_train:
            x = torch.from_numpy(x).float()
            # x = torch.abs(x)
            with torch.no_grad():
                att = self.MLP(x)
                att = att.numpy()
                return att


    '''''
    def forward(self, x_seq, only_CBAM = False):
        if not only_CBAM:
            out_seq = []
            for i in range(len(x_seq)):
                obs_seq = self.CBAM.forward(x_seq[i])
                obs_seq = self.CNN(obs_seq)
                out_seq.append(obs_seq)

            x_seq = self.LSTM.forward(torch.stack(out_seq))
            return x_seq

        else:
            self.CBAM.forward(x_seq)
            return self.CBAM.SpatialGate.scale
    '''''
    '''''
    def forward_1(self, x_seq, only_CBAM = False):
        x_attention_seq = []
        for i in range(len(x_seq)):
            x_attention = self.vector_attention.forward(x_seq[i])
            x_attention_seq.append(x_attention)
        out = x_seq*torch.stack(x_attention_seq)
        if not only_CBAM:
            out = self.LSTM.forward(out)
            return out
        else:
            return torch.stack(x_attention_seq)

    def forward_2(self, x_seq, only_ECA = False):
        if not only_ECA:
            out_seq = []
            for i in range(len(x_seq)):
                t = x_seq[i].unsqueeze(1)
                x_out = self.ECA.forward(t)
                x_out = x_out.squeeze(1)
                out_seq.append(x_out)
            out = torch.stack(out_seq)
            out = self.LSTM.forward(out)
            return out
        else:
            t = x_seq.unsqueeze(1)
            self.ECA.forward(t)
            att = self.ECA.attention
            return att.squeeze(1)
    '''''




if __name__ == "__main__":
    input_batch_data = np.array([[[5,6,7,8],[4,5,6,7]],[[5,6,7,8],[4,5,6,7]]], dtype=np.float32)
    net = total_net(input_size=4, hidden_size=6, num_layers=1, output_size=1)
    net.eval()
    with torch.no_grad():
        input_batch_data = torch.from_numpy(input_batch_data).float()
        out = net.forward(input_batch_data, mode='mlp', is_train=True)
        print(out)
        print(out.shape)

