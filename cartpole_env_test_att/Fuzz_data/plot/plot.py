import pickle
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import title
from sklearn.manifold import TSNE


def plot_tsne(data_path, Fuzz_name):
    with open(data_path, 'rb') as f:
        result = pickle.load(f)
    x = np.array(result[:][0])
    y = np.array(result[:][1])
    print(x)
    print(y)
    tsne = TSNE(n_components=2, n_jobs = 4)
    X_tsne = tsne.fit_transform(x)
    plt.figure(figsize=(8, 8))
    colors = ["green","red"]
    labels = ["normal", "crash"]
    alphas = [0.2, None]
    for i in range(2):
        plt.scatter(X_tsne[y==i,0], X_tsne[y==i,1], s=1, c=colors[i], label=labels[i], alpha=alphas[i])
    plt.title("t-SNE Visualization of "+Fuzz_name+f" results total_test_num:{len(y)} crash_num:{sum(y)}",fontsize=13)
    #plt.xlim(-130,130)
    #plt.ylim(-130,130)
    plt.legend(title='result category')
    plt.grid(True)
    plt.savefig('F:/New/cartpole_env_test/Fuzz_data/plot/fuzz_results_'+Fuzz_name+'_tsne_20000_convert_1hours.png')
    plt.show()

if __name__ == "__main__":
    '''''
    data_paths = ['F:/New/cartpole_env_test/Fuzz_data/fuzz_results_Att_Fuzz_tsne_10000.pkl',
                  'F:/New/cartpole_env_test/Fuzz_data/fuzz_results_Cure_Fuzz_tsne_10000.pkl',
                  'F:/New/cartpole_env_test/Fuzz_data/fuzz_results_Random_Fuzz_tsne_10000.pkl']
    Fuzz_name = ["Att_Fuzz", "Cure_Fuzz", "Random_Fuzz"]
    '''''
    data_paths = ['F:/New/cartpole_env_test/Fuzz_data/fuzz_results_Att_Fuzz_tsne_10000_convert_1hours.pkl',
                  'F:/New/cartpole_env_test/Fuzz_data/fuzz_results_Cure_Fuzz_tsne_10000_1hours.pkl']
    Fuzz_name = ["Att_Fuzz", "Cure_Fuzz"]


    for i in range (len(data_paths)):
        plot_tsne(data_paths[i], Fuzz_name[i])