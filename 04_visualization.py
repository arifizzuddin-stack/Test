"""
04_visualization.py - Data Visualization and Analysis
Role: Data Analyst
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

RESULTS_DIR = 'results'
MODELS_DIR = 'models'
FRUIT_CLASSES = ['apple', 'banana', 'mango', 'orange', 'strawberry']
MODEL_NAMES = ['resnet50', 'densenet121', 'mobilenetv3']

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'resnet50': '#FF6B6B',
    'densenet121': '#4ECDC4',
    'mobilenetv3': '#45B7D1'
}


def load_training_results():
    results_path = os.path.join(RESULTS_DIR, 'training_results.json')
    
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            return json.load(f)
    else:
        print(f"  ⚠ Results file not found: {results_path}")
        print("  Please run 03_model_training.py first.")
        return None


def create_output_directory():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"  ✓ Output directory: {RESULTS_DIR}/")


def plot_training_accuracy(results):
    print("\n  Generating accuracy graphs...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    
    for idx, model_name in enumerate(MODEL_NAMES):
        ax = axes[idx]
        data = results[model_name]['training_history']
        epochs = range(1, len(data['accuracy']) + 1)
        
        ax.plot(epochs, data['accuracy'], 'b-', label='Training', linewidth=2)
        ax.plot(epochs, data['val_accuracy'], 'r--', label='Validation', linewidth=2)
        
        ax.set_title(f'{model_name.upper()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend(loc='lower right')
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3)
        
        final_acc = data['val_accuracy'][-1]
        ax.annotate(f'{final_acc*100:.1f}%', 
                   xy=(len(epochs), final_acc),
                   xytext=(len(epochs)-5, final_acc-0.1),
                   fontsize=10, fontweight='bold',
                   arrowprops=dict(arrowstyle='->', color='red'))
    
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'all_models_accuracy.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {save_path}")
    
    for model_name in MODEL_NAMES:
        fig, ax = plt.subplots(figsize=(8, 6))
        data = results[model_name]['training_history']
        epochs = range(1, len(data['accuracy']) + 1)
        
        ax.plot(epochs, data['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        ax.plot(epochs, data['val_accuracy'], 'r--', label='Validation Accuracy', linewidth=2)
        
        ax.set_title(f'{model_name.upper()} - Accuracy', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(RESULTS_DIR, f'{model_name}_accuracy.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    ✓ Saved: {save_path}")


def plot_training_loss(results):
    print("\n  Generating loss graphs...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Training & Validation Loss', fontsize=14, fontweight='bold')
    
    for idx, model_name in enumerate(MODEL_NAMES):
        ax = axes[idx]
        data = results[model_name]['training_history']
        epochs = range(1, len(data['loss']) + 1)
        
        ax.plot(epochs, data['loss'], 'b-', label='Training', linewidth=2)
        ax.plot(epochs, data['val_loss'], 'r--', label='Validation', linewidth=2)
        
        ax.set_title(f'{model_name.upper()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'all_models_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {save_path}")
    
    for model_name in MODEL_NAMES:
        fig, ax = plt.subplots(figsize=(8, 6))
        data = results[model_name]['training_history']
        epochs = range(1, len(data['loss']) + 1)
        
        ax.plot(epochs, data['loss'], 'b-', label='Training Loss', linewidth=2)
        ax.plot(epochs, data['val_loss'], 'r--', label='Validation Loss', linewidth=2)
        
        ax.set_title(f'{model_name.upper()} - Loss', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(RESULTS_DIR, f'{model_name}_loss.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    ✓ Saved: {save_path}")


def plot_confusion_matrices(results):
    print("\n  Generating confusion matrices...")
    
    has_cm_data = any(len(results[m].get('confusion_matrix', [])) > 0 for m in MODEL_NAMES)
    
    if not has_cm_data:
        print("    ⚠ No confusion matrix data available. Skipping...")
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
    
    for idx, model_name in enumerate(MODEL_NAMES):
        ax = axes[idx]
        cm_data = results[model_name].get('confusion_matrix', [])
        
        if len(cm_data) == 0:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14)
            ax.set_title(f'{model_name.upper()}', fontsize=12, fontweight='bold')
            continue
            
        cm = np.array(cm_data)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=FRUIT_CLASSES, yticklabels=FRUIT_CLASSES,
                   cbar=True, square=True)
        
        ax.set_title(f'{model_name.upper()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)
        ax.tick_params(axis='both', labelsize=8)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'all_models_confusion.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {save_path}")
    
    for model_name in MODEL_NAMES:
        cm_data = results[model_name].get('confusion_matrix', [])
        if len(cm_data) == 0:
            continue
            
        fig, ax = plt.subplots(figsize=(8, 7))
        cm = np.array(cm_data)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=FRUIT_CLASSES, yticklabels=FRUIT_CLASSES,
                   cbar=True, square=True, annot_kws={'size': 12})
        
        ax.set_title(f'{model_name.upper()} - Confusion Matrix', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        save_path = os.path.join(RESULTS_DIR, f'{model_name}_confusion.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    ✓ Saved: {save_path}")


def plot_model_comparison(results):
    print("\n  Generating model comparison charts...")
    
    models = []
    accuracies = []
    mAPs = []
    training_times = []
    params = []
    
    for model_name in MODEL_NAMES:
        models.append(model_name.upper())
        accuracies.append(results[model_name]['test_accuracy'] * 100)
        mAPs.append(results[model_name]['mAP'] * 100)
        training_times.append(results[model_name]['training_time_seconds'] / 60)
        params.append(results[model_name]['total_params'] / 1e6)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
    
    ax1 = axes[0, 0]
    bars1 = ax1.bar(models, accuracies, color=[COLORS[m.lower()] for m in models], edgecolor='black')
    ax1.set_title('Test Accuracy', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim([0, 105])
    for bar, acc in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', fontsize=10, fontweight='bold')
    
    ax2 = axes[0, 1]
    bars2 = ax2.bar(models, mAPs, color=[COLORS[m.lower()] for m in models], edgecolor='black')
    ax2.set_title('Mean Average Precision (mAP)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('mAP (%)')
    ax2.set_ylim([0, 105])
    for bar, mAP in zip(bars2, mAPs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{mAP:.1f}%', ha='center', fontsize=10, fontweight='bold')
    
    ax3 = axes[1, 0]
    bars3 = ax3.bar(models, training_times, color=[COLORS[m.lower()] for m in models], edgecolor='black')
    ax3.set_title('Training Time', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Time (minutes)')
    for bar, time in zip(bars3, training_times):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{time:.1f} min', ha='center', fontsize=10, fontweight='bold')
    
    ax4 = axes[1, 1]
    bars4 = ax4.bar(models, params, color=[COLORS[m.lower()] for m in models], edgecolor='black')
    ax4.set_title('Model Parameters', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Parameters (millions)')
    for bar, param in zip(bars4, params):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{param:.1f}M', ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'model_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {save_path}")


def create_summary_table(results):
    print("\n  Generating summary table...")
    
    data = []
    for model_name in MODEL_NAMES:
        r = results[model_name]
        data.append({
            'Model': model_name.upper(),
            'Test Accuracy (%)': round(r['test_accuracy'] * 100, 2),
            'mAP (%)': round(r['mAP'] * 100, 2),
            'Training Time (min)': round(r['training_time_seconds'] / 60, 2),
            'Parameters': f"{r['total_params']:,}",
            'Parameters (M)': round(r['total_params'] / 1e6, 2)
        })
    
    df = pd.DataFrame(data)
    
    csv_path = os.path.join(RESULTS_DIR, 'training_summary.csv')
    df.to_csv(csv_path, index=False)
    print(f"    ✓ Saved: {csv_path}")
    
    print("\n" + "="*80)
    print("MODEL COMPARISON TABLE")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    return df


def print_conclusion(results):
    print("\n" + "="*80)
    print("FINAL CONCLUSION")
    print("="*80)
    
    best_accuracy = max(MODEL_NAMES, key=lambda m: results[m]['test_accuracy'])
    best_mAP = max(MODEL_NAMES, key=lambda m: results[m]['mAP'])
    fastest = min(MODEL_NAMES, key=lambda m: results[m]['training_time_seconds'])
    smallest = min(MODEL_NAMES, key=lambda m: results[m]['total_params'])
    
    print(f"""
ANALYSIS OF RESULTS:

1. ACCURACY:
   - Best accuracy: {best_accuracy.upper()} ({results[best_accuracy]['test_accuracy']*100:.2f}%)
   - All three models (ResNet50, DenseNet121, MobileNetV3) were trained using 
     transfer learning from ImageNet weights.

2. MEAN AVERAGE PRECISION (mAP):
   - Best mAP: {best_mAP.upper()} ({results[best_mAP]['mAP']*100:.2f}%)
   - mAP measures the precision across all classes.

3. TRAINING TIME:
   - Fastest model: {fastest.upper()} ({results[fastest]['training_time_seconds']/60:.2f} minutes)

4. MODEL SIZE:
   - Smallest model: {smallest.upper()} ({results[smallest]['total_params']:,} parameters)

RECOMMENDATION:
""")
    
    acc_scores = {m: results[m]['test_accuracy'] for m in MODEL_NAMES}
    mAP_scores = {m: results[m]['mAP'] for m in MODEL_NAMES}
    time_scores = {m: 1/results[m]['training_time_seconds'] for m in MODEL_NAMES}
    size_scores = {m: 1/results[m]['total_params'] for m in MODEL_NAMES}
    
    def normalize(scores):
        max_val = max(scores.values())
        return {k: v/max_val for k, v in scores.items()}
    
    acc_norm = normalize(acc_scores)
    mAP_norm = normalize(mAP_scores)
    time_norm = normalize(time_scores)
    size_norm = normalize(size_scores)
    
    combined = {}
    for m in MODEL_NAMES:
        combined[m] = 0.35 * acc_norm[m] + 0.35 * mAP_norm[m] + 0.15 * time_norm[m] + 0.15 * size_norm[m]
    
    best_overall = max(combined, key=combined.get)
    
    print(f"""   For this fruit classification task, we recommend: {best_overall.upper()}
   
   Reasoning:
   - Accuracy: {results[best_overall]['test_accuracy']*100:.2f}%
   - mAP: {results[best_overall]['mAP']*100:.2f}%
   - Training Time: {results[best_overall]['training_time_seconds']/60:.2f} minutes
   - Parameters: {results[best_overall]['total_params']:,}
   
   This model provides the best balance between accuracy, precision, training efficiency,
   and model size for classifying fruits (apple, banana, mango, orange, strawberry).
""")
    
    conclusion_path = os.path.join(RESULTS_DIR, 'conclusion.txt')
    with open(conclusion_path, 'w') as f:
        f.write("FRUIT CLASSIFICATION - FINAL CONCLUSION\n")
        f.write("="*50 + "\n\n")
        f.write(f"Dataset: 5 fruit classes (apple, banana, mango, orange, strawberry)\n")
        f.write(f"Models compared: ResNet50, DenseNet121, MobileNetV3\n\n")
        f.write(f"Best Accuracy: {best_accuracy.upper()} ({results[best_accuracy]['test_accuracy']*100:.2f}%)\n")
        f.write(f"Best mAP: {best_mAP.upper()} ({results[best_mAP]['mAP']*100:.2f}%)\n")
        f.write(f"Fastest Training: {fastest.upper()} ({results[fastest]['training_time_seconds']/60:.2f} minutes)\n")
        f.write(f"Smallest Model: {smallest.upper()} ({results[smallest]['total_params']:,} parameters)\n\n")
        f.write(f"RECOMMENDED MODEL: {best_overall.upper()}\n")
    
    print(f"    ✓ Conclusion saved to: {conclusion_path}")
    print("="*80)


def main():
    print("\n" + "="*60)
    print("FRUIT CLASSIFICATION - DATA VISUALIZATION")
    print("Data Analyst Script")
    print("="*60)
    
    create_output_directory()
    
    print("\n  Loading training results...")
    results = load_training_results()
    
    if results is None:
        print("\n  ⚠ Cannot proceed without training results.")
        print("  Please run 03_model_training.py first.")
        return
    
    print("    ✓ Results loaded successfully")
    
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    plot_training_accuracy(results)
    plot_training_loss(results)
    plot_confusion_matrices(results)
    plot_model_comparison(results)
    df = create_summary_table(results)
    print_conclusion(results)
    
    print("\n" + "="*60)
    print("GENERATED FILES")
    print("="*60)
    
    files = [
        'all_models_accuracy.png',
        'all_models_loss.png',
        'all_models_confusion.png',
        'model_comparison.png',
        'training_summary.csv',
        'conclusion.txt'
    ]
    
    for model_name in MODEL_NAMES:
        files.extend([
            f'{model_name}_accuracy.png',
            f'{model_name}_loss.png',
            f'{model_name}_confusion.png'
        ])
    
    print(f"\n  All files saved to: {RESULTS_DIR}/")
    for f in files:
        print(f"    ✓ {f}")
    
    print("\n" + "="*60)
    print("VISUALIZATION COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
