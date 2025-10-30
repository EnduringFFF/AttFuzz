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

    #plt.xlim(-100,100)
    #plt.ylim(-100,100)
    plt.legend(title='result category')
    plt.grid(True)
    plt.savefig('F:/New/acrobot_env_test/Fuzz_data/plot/fuzz_results_'+Fuzz_name+'_tsne_9000.png')
    plt.show()

if __name__ == "__main__":

    data_paths = ['F:/New/acrobot_env_test/Fuzz_data/fuzz_results_Att_Fuzz_tsne_9000_convert.pkl',
                  'F:/New/acrobot_env_test/Fuzz_data/fuzz_results_Cure_Fuzz_tsne_9000.pkl',
                  'F:/New/acrobot_env_test/Fuzz_data/fuzz_results_Random_Fuzz_tsne_9000.pkl']
    Fuzz_name = ["Att_Fuzz", "Cure_Fuzz", "Random_Fuzz"]
    '''''
    data_paths = ['F:/New/acrobot_env_test/Fuzz_data/fuzz_results_Cure_Fuzz_tsne.pkl']
    Fuzz_name = ["Cure_Fuzz"]
    '''''
    for i in range (len(data_paths)):
        plot_tsne(data_paths[i], Fuzz_name[i])