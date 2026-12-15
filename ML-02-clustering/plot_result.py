import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def plot_all_results(df_tuning, X_raw, X_2d, cluster_labels, figures_dir="figures"):
    os.makedirs(figures_dir, exist_ok=True)
    sns.set_style("whitegrid")
    
    # 1. กราฟ Elbow Method & Silhouette Score
    fig, ax1 = plt.subplots(figsize=(10, 5))
    color1 = 'tab:blue'
    ax1.set_xlabel('Number of Clusters (K)')
    ax1.set_ylabel('Inertia (WCSS)', color=color1)
    ax1.plot(df_tuning['K'], df_tuning['Inertia'], marker='o', color=color1, label='Inertia')
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.set_ylabel('Silhouette Score', color=color2)
    ax2.plot(df_tuning['K'], df_tuning['Silhouette_Score'], marker='s', linestyle='--', color=color2, label='Silhouette')
    ax2.tick_params(axis='y', labelcolor=color2)

    plt.title('K-Means Hyperparameter Tuning: Elbow & Silhouette Score')
    fig.tight_layout()
    plt.savefig(os.path.join(figures_dir, "tuning_plot.png"), dpi=300)
    plt.close()

    # 2. กราฟ PCA 2D Scatter Plot
    plt.figure(figsize=(9, 7))
    sns.scatterplot(
        x=X_2d[:, 0], y=X_2d[:, 1],
        hue=cluster_labels, palette='viridis',
        alpha=0.6, s=25, legend='full'
    )
    plt.title('ECG Signal Clusters Visualization (PCA 2D Projection)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title='Cluster ID')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "pca_clusters.png"), dpi=300)
    plt.close()

    # 3. กราฟรูปแบบคลื่นสัญญาณ ECG เฉลี่ยในแต่ละกลุ่ม
    unique_clusters = np.unique(cluster_labels)
    n_clusters = len(unique_clusters)
    
    fig, axes = plt.subplots(n_clusters, 1, figsize=(10, 3 * n_clusters), sharex=True)
    if n_clusters == 1:
        axes = [axes]
        
    for idx, c in enumerate(unique_clusters):
        cluster_signals = X_raw[cluster_labels == c]
        mean_signal = np.mean(cluster_signals, axis=0)
        std_signal = np.std(cluster_signals, axis=0)
        
        axes[idx].plot(mean_signal, color='darkblue', linewidth=2, label=f'Cluster {c} Mean (n={len(cluster_signals)})')
        axes[idx].fill_between(
            range(len(mean_signal)),
            mean_signal - std_signal,
            mean_signal + std_signal,
            color='skyblue', alpha=0.3
        )
        axes[idx].set_ylabel('Amplitude')
        axes[idx].legend(loc='upper right')
        
    axes[-1].set_xlabel('Time Steps (Samples)')
    plt.suptitle('Average ECG Waveform Pattern per Cluster', y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "ecg_cluster_waveforms.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[INFO] บันทึกกราฟทั้งหมดลงในโฟลเดอร์ '{figures_dir}/' เรียบร้อยแล้ว")

if __name__ == "__main__":
    from load_data import load_ecg_data
    from preprocess import preprocess_ecg
    from tune_kmean import tune_kmeans
    from k_mean import train_kmeans_model
    X_raw, _ = load_ecg_data()
    _, X_pca, X_2d = preprocess_ecg(X_raw)
    df_tuning = tune_kmeans(X_pca)
    _, labels, _ = train_kmeans_model(X_pca, n_clusters=2)
    plot_all_results(df_tuning, X_raw, X_2d, labels)