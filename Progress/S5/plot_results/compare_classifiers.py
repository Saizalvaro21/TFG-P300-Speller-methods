#!/usr/bin/env python3
# compare_classifiers.py
"""
Comparativa exhaustiva entre Clasificadores (LR, SVC, KNN, DT, LDA).

Genera múltiples visualizaciones para analizar diferencias de rendimiento.

Uso:
    python compare_classifiers.py \
        --results-dirs outputs/studyA_64 outputs/studyA_xdawn \
        --output-dir analysis/classifiers
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuración de estilos
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Nombres completos de clasificadores
CLF_NAMES = {
    'lr': 'Logistic Regression',
    'svc': 'SVM (RBF)',
    'knn': 'K-Nearest Neighbors',
    'dt': 'Decision Tree',
    'lda': 'Linear Discriminant Analysis'
}


def load_cv_results(results_dirs: List[Path]) -> pd.DataFrame:
    """Carga resultados CV de múltiples directorios."""
    all_data = []
    
    for results_dir in results_dirs:
        results_dir = Path(results_dir)
        fe_name = results_dir.name
        
        for task_dir in results_dir.iterdir():
            if not task_dir.is_dir():
                continue
            
            task_name = task_dir.name
            
            for cv_file in task_dir.glob("*_results_cv.csv"):
                try:
                    df = pd.read_csv(cv_file)
                    filename = cv_file.stem.replace("_results_cv", "")
                    parts = filename.split("_")
                    
                    study = parts[0] if len(parts) >= 1 else "unknown"
                    subject = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else filename
                    
                    df['feature_extractor'] = fe_name
                    df['task'] = task_name
                    df['study'] = study
                    df['subject'] = subject
                    df['model_name'] = df['model'].map(lambda x: CLF_NAMES.get(x, x))
                    
                    all_data.append(df)
                except Exception as e:
                    print(f"Error loading {cv_file}: {e}")
    
    return pd.concat(all_data, ignore_index=True)


def load_test_results(results_dirs: List[Path]) -> pd.DataFrame:
    """Carga resultados de test (modelo ganador por sujeto)."""
    all_data = []
    
    for results_dir in results_dirs:
        results_dir = Path(results_dir)
        fe_name = results_dir.name
        
        for task_dir in results_dir.iterdir():
            if not task_dir.is_dir():
                continue
            
            task_name = task_dir.name
            
            for config_file in task_dir.glob("*_best_config.json"):
                try:
                    with open(config_file) as f:
                        config = json.load(f)
                    
                    filename = config_file.stem.replace("_best_config", "")
                    parts = filename.split("_")
                    
                    study = parts[0] if len(parts) >= 1 else "unknown"
                    subject = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else filename
                    
                    all_data.append({
                        'feature_extractor': fe_name,
                        'task': task_name,
                        'study': study,
                        'subject': subject,
                        'winner': config.get('winner', 'unknown'),
                        'winner_name': CLF_NAMES.get(config.get('winner', ''), config.get('winner', '')),
                        'cv_auc': config.get('cv_auc', np.nan),
                        'test_auc': config.get('test_auc', np.nan),
                    })
                except Exception as e:
                    print(f"Error loading {config_file}: {e}")
    
    return pd.DataFrame(all_data)


def plot_01_overall_comparison(df: pd.DataFrame, output_dir: Path):
    """Comparación global de clasificadores."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Ordenar por media
    order = df.groupby('model')['cv_best_roc_auc'].mean().sort_values(ascending=False).index.tolist()
    
    # Boxplot
    sns.boxplot(data=df, x='model', y='cv_best_roc_auc', order=order, ax=axes[0, 0], palette='viridis')
    axes[0, 0].set_title('Distribución de CV ROC-AUC por Clasificador')
    axes[0, 0].set_xlabel('Clasificador')
    axes[0, 0].set_ylabel('CV ROC-AUC')
    
    # Violin plot
    sns.violinplot(data=df, x='model', y='cv_best_roc_auc', order=order, ax=axes[0, 1], palette='viridis', inner='box')
    axes[0, 1].set_title('Distribución (Violin) de CV ROC-AUC')
    axes[0, 1].set_xlabel('Clasificador')
    axes[0, 1].set_ylabel('CV ROC-AUC')
    
    # Bar plot con error
    means = df.groupby('model')['cv_best_roc_auc'].mean().reindex(order)
    stds = df.groupby('model')['cv_best_roc_auc'].std().reindex(order)
    x = np.arange(len(means))
    bars = axes[1, 0].bar(x, means.values, yerr=stds.values, capsize=5, alpha=0.7, color=sns.color_palette('viridis', len(means)))
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(means.index)
    axes[1, 0].set_title('Media ± Std de CV ROC-AUC')
    axes[1, 0].set_xlabel('Clasificador')
    axes[1, 0].set_ylabel('CV ROC-AUC')
    
    # Añadir valores encima de las barras
    for i, (bar, mean, std) in enumerate(zip(bars, means.values, stds.values)):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.005, 
                        f'{mean:.3f}', ha='center', va='bottom', fontsize=10)
    
    # Strip plot (puntos individuales)
    sns.stripplot(data=df, x='model', y='cv_best_roc_auc', order=order, ax=axes[1, 1], 
                  alpha=0.4, size=3, jitter=True, palette='viridis')
    axes[1, 1].set_title('Todos los resultados individuales')
    axes[1, 1].set_xlabel('Clasificador')
    axes[1, 1].set_ylabel('CV ROC-AUC')
    
    plt.tight_layout()
    plt.savefig(output_dir / '01_overall_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_02_winner_analysis(df_test: pd.DataFrame, output_dir: Path):
    """Análisis de modelos ganadores."""
    if df_test is None or len(df_test) == 0:
        print("No hay datos de test para análisis de ganadores")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Conteo de victorias
    wins = df_test['winner'].value_counts()
    colors = sns.color_palette('viridis', len(wins))
    
    # Pie chart
    axes[0, 0].pie(wins.values, labels=wins.index, autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0, 0].set_title('Proporción de victorias por clasificador')
    
    # Bar chart de victorias
    wins.plot(kind='bar', ax=axes[0, 1], color=colors, edgecolor='black')
    axes[0, 1].set_title('Número de victorias por clasificador')
    axes[0, 1].set_xlabel('Clasificador')
    axes[0, 1].set_ylabel('Número de victorias')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Victorias por estudio
    pivot = pd.crosstab(df_test['study'], df_test['winner'])
    pivot.plot(kind='bar', stacked=True, ax=axes[1, 0], colormap='viridis')
    axes[1, 0].set_title('Victorias por Estudio')
    axes[1, 0].set_xlabel('Estudio')
    axes[1, 0].set_ylabel('Número de victorias')
    axes[1, 0].legend(title='Clasificador', bbox_to_anchor=(1.02, 1))
    axes[1, 0].tick_params(axis='x', rotation=0)
    
    # Victorias por task
    pivot = pd.crosstab(df_test['task'], df_test['winner'])
    pivot.plot(kind='bar', stacked=True, ax=axes[1, 1], colormap='viridis')
    axes[1, 1].set_title('Victorias por Task')
    axes[1, 1].set_xlabel('Task')
    axes[1, 1].set_ylabel('Número de victorias')
    axes[1, 1].legend(title='Clasificador', bbox_to_anchor=(1.02, 1))
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / '02_winner_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_03_by_feature_extractor(df: pd.DataFrame, output_dir: Path):
    """Rendimiento de clasificadores por feature extractor."""
    fe_list = df['feature_extractor'].unique()
    n_fe = len(fe_list)
    
    fig, axes = plt.subplots(1, n_fe, figsize=(7*n_fe, 6))
    if n_fe == 1:
        axes = [axes]
    
    for i, fe in enumerate(fe_list):
        data = df[df['feature_extractor'] == fe]
        order = data.groupby('model')['cv_best_roc_auc'].mean().sort_values(ascending=False).index.tolist()
        
        sns.boxplot(data=data, x='model', y='cv_best_roc_auc', order=order, ax=axes[i], palette='viridis')
        axes[i].set_title(f'Feature Extractor: {fe}')
        axes[i].set_xlabel('Clasificador')
        axes[i].set_ylabel('CV ROC-AUC')
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / '03_by_feature_extractor.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Heatmap comparativo
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot = df.pivot_table(values='cv_best_roc_auc', index='model', columns='feature_extractor', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax)
    ax.set_title('Media CV ROC-AUC: Clasificador vs Feature Extractor')
    plt.tight_layout()
    plt.savefig(output_dir / '03b_heatmap_clf_fe.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_04_by_task(df: pd.DataFrame, output_dir: Path):
    """Rendimiento de clasificadores por task."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='task', columns='model', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax)
    ax.set_title('Media CV ROC-AUC: Task vs Clasificador')
    ax.set_xlabel('Clasificador')
    ax.set_ylabel('Task')
    
    plt.tight_layout()
    plt.savefig(output_dir / '04_by_task_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Facet grid
    tasks = df['task'].unique()
    n_tasks = len(tasks)
    n_cols = min(3, n_tasks)
    n_rows = (n_tasks + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = np.array(axes).flatten()
    
    order = df.groupby('model')['cv_best_roc_auc'].mean().sort_values(ascending=False).index.tolist()
    
    for i, task in enumerate(sorted(tasks)):
        data = df[df['task'] == task]
        sns.boxplot(data=data, x='model', y='cv_best_roc_auc', order=order, ax=axes[i], palette='viridis')
        axes[i].set_title(f'Task: {task}')
        axes[i].set_xlabel('')
        axes[i].set_ylabel('CV ROC-AUC')
        axes[i].tick_params(axis='x', rotation=45)
    
    # Ocultar ejes vacíos
    for i in range(len(tasks), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / '04b_by_task_boxplots.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_05_by_study(df: pd.DataFrame, output_dir: Path):
    """Rendimiento de clasificadores por estudio."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='study', columns='model', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax)
    ax.set_title('Media CV ROC-AUC: Estudio vs Clasificador')
    ax.set_xlabel('Clasificador')
    ax.set_ylabel('Estudio')
    
    plt.tight_layout()
    plt.savefig(output_dir / '05_by_study_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Grouped bar
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind='bar', ax=ax, alpha=0.8)
    ax.set_title('Media CV ROC-AUC por Estudio y Clasificador')
    ax.set_xlabel('Estudio')
    ax.set_ylabel('CV ROC-AUC')
    ax.legend(title='Clasificador', bbox_to_anchor=(1.02, 1))
    ax.tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_dir / '05b_by_study_bars.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_06_train_vs_cv(df: pd.DataFrame, output_dir: Path):
    """Comparación train AUC vs CV AUC (overfitting analysis)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    models = df['model'].unique()
    colors = sns.color_palette('viridis', len(models))
    
    # Scatter plot
    for i, model in enumerate(models):
        data = df[df['model'] == model]
        axes[0].scatter(data['train_auc'], data['cv_best_roc_auc'], alpha=0.5, s=30, label=model, color=colors[i])
    
    min_val = min(df['train_auc'].min(), df['cv_best_roc_auc'].min())
    max_val = max(df['train_auc'].max(), df['cv_best_roc_auc'].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Sin overfitting')
    
    axes[0].set_xlabel('Train AUC')
    axes[0].set_ylabel('CV AUC')
    axes[0].set_title('Train vs CV AUC (Análisis de Overfitting)')
    axes[0].legend(bbox_to_anchor=(1.02, 1))
    
    # Gap (Train - CV) por clasificador
    df['gap'] = df['train_auc'] - df['cv_best_roc_auc']
    order = df.groupby('model')['gap'].mean().sort_values(ascending=False).index.tolist()
    
    sns.boxplot(data=df, x='model', y='gap', order=order, ax=axes[1], palette='viridis')
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[1].set_title('Gap (Train - CV): Indicador de Overfitting')
    axes[1].set_xlabel('Clasificador')
    axes[1].set_ylabel('Train AUC - CV AUC')
    
    plt.tight_layout()
    plt.savefig(output_dir / '06_overfitting_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_07_ranking_analysis(df: pd.DataFrame, output_dir: Path):
    """Análisis de rankings de clasificadores."""
    # Calcular ranking por sujeto/task
    df['rank'] = df.groupby(['subject', 'task', 'feature_extractor'])['cv_best_roc_auc'].rank(ascending=False)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Distribución de rankings
    order = df.groupby('model')['rank'].mean().sort_values().index.tolist()
    sns.boxplot(data=df, x='model', y='rank', order=order, ax=axes[0], palette='viridis')
    axes[0].set_title('Distribución de Rankings por Clasificador')
    axes[0].set_xlabel('Clasificador')
    axes[0].set_ylabel('Ranking (1 = mejor)')
    axes[0].invert_yaxis()
    
    # Media de ranking
    mean_ranks = df.groupby('model')['rank'].mean().reindex(order)
    colors = sns.color_palette('viridis', len(mean_ranks))
    bars = axes[1].bar(range(len(mean_ranks)), mean_ranks.values, color=colors)
    axes[1].set_xticks(range(len(mean_ranks)))
    axes[1].set_xticklabels(mean_ranks.index)
    axes[1].set_title('Ranking Medio por Clasificador')
    axes[1].set_xlabel('Clasificador')
    axes[1].set_ylabel('Ranking Medio')
    axes[1].invert_yaxis()
    
    # Añadir valores
    for bar, val in zip(bars, mean_ranks.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, val - 0.1, f'{val:.2f}', 
                     ha='center', va='top', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / '07_ranking_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_08_pairwise_comparison(df: pd.DataFrame, output_dir: Path):
    """Comparación pareada entre clasificadores."""
    models = df['model'].unique()
    n_models = len(models)
    
    # Matriz de victorias
    wins_matrix = pd.DataFrame(0, index=models, columns=models)
    
    for (subj, task, fe), group in df.groupby(['subject', 'task', 'feature_extractor']):
        aucs = group.set_index('model')['cv_best_roc_auc']
        for m1 in models:
            for m2 in models:
                if m1 != m2 and m1 in aucs.index and m2 in aucs.index:
                    if aucs[m1] > aucs[m2]:
                        wins_matrix.loc[m1, m2] += 1
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Heatmap de victorias
    sns.heatmap(wins_matrix, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Matriz de Victorias (fila > columna)')
    axes[0].set_xlabel('Perdedor')
    axes[0].set_ylabel('Ganador')
    
    # Win rate
    total_comparisons = wins_matrix + wins_matrix.T
    win_rate = wins_matrix / (total_comparisons + 1e-10) * 100
    np.fill_diagonal(win_rate.values, np.nan)
    
    sns.heatmap(win_rate, annot=True, fmt='.1f', cmap='RdYlGn', center=50, ax=axes[1], 
                mask=np.isnan(win_rate))
    axes[1].set_title('Win Rate % (fila vs columna)')
    axes[1].set_xlabel('Oponente')
    axes[1].set_ylabel('Clasificador')
    
    plt.tight_layout()
    plt.savefig(output_dir / '08_pairwise_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_statistical_tests(df: pd.DataFrame, output_dir: Path):
    """Genera tests estadísticos."""
    results = []
    
    models = df['model'].unique()
    
    # Estadísticas descriptivas
    results.append("="*60)
    results.append("ESTADÍSTICAS DESCRIPTIVAS")
    results.append("="*60)
    desc_stats = df.groupby('model')['cv_best_roc_auc'].describe()
    results.append(str(desc_stats))
    
    # Kruskal-Wallis test
    results.append("\n" + "="*60)
    results.append("KRUSKAL-WALLIS TEST (Comparación global)")
    results.append("="*60)
    
    groups = [df[df['model'] == m]['cv_best_roc_auc'].values for m in models]
    stat, pval = stats.kruskal(*groups)
    results.append(f"H-statistic: {stat:.4f}")
    results.append(f"p-value: {pval:.6f}")
    results.append(f"Significativo (p<0.05): {'SÍ' if pval < 0.05 else 'NO'}")
    
    # Comparaciones pareadas (Mann-Whitney)
    results.append("\n" + "="*60)
    results.append("COMPARACIONES PAREADAS (Mann-Whitney U)")
    results.append("="*60)
    
    comparisons = []
    for i, m1 in enumerate(models):
        for m2 in models[i+1:]:
            data1 = df[df['model'] == m1]['cv_best_roc_auc']
            data2 = df[df['model'] == m2]['cv_best_roc_auc']
            stat, pval = stats.mannwhitneyu(data1, data2, alternative='two-sided')
            comparisons.append({
                'comparison': f'{m1} vs {m2}',
                'm1_mean': data1.mean(),
                'm2_mean': data2.mean(),
                'U_stat': stat,
                'p_value': pval,
                'significant': pval < 0.05
            })
    
    comp_df = pd.DataFrame(comparisons)
    results.append(str(comp_df.to_string()))
    
    # Friedman test (si hay datos pareados suficientes)
    results.append("\n" + "="*60)
    results.append("FRIEDMAN TEST (datos pareados)")
    results.append("="*60)
    
    try:
        # Crear matriz de datos pareados
        pivot = df.pivot_table(values='cv_best_roc_auc', index=['subject', 'task', 'feature_extractor'], 
                               columns='model', aggfunc='first').dropna()
        if len(pivot) >= 10:
            stat, pval = stats.friedmanchisquare(*[pivot[m].values for m in pivot.columns])
            results.append(f"Chi-square statistic: {stat:.4f}")
            results.append(f"p-value: {pval:.6f}")
            results.append(f"Significativo (p<0.05): {'SÍ' if pval < 0.05 else 'NO'}")
        else:
            results.append("Insuficientes datos pareados para Friedman test")
    except Exception as e:
        results.append(f"Error en Friedman test: {e}")
    
    # Guardar resultados
    with open(output_dir / 'statistical_tests.txt', 'w') as f:
        f.write('\n'.join(results))
    
    print('\n'.join(results))


def main():
    parser = argparse.ArgumentParser(description="Comparativa entre Clasificadores")
    parser.add_argument("--results-dirs", nargs='+', required=True,
                        help="Directorios con resultados")
    parser.add_argument("--output-dir", required=True,
                        help="Directorio para guardar análisis")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_dirs = [Path(d) for d in args.results_dirs]
    
    print("="*60)
    print("COMPARATIVA: CLASIFICADORES")
    print("="*60)
    
    # Cargar datos
    print("\nCargando datos CV...")
    df_cv = load_cv_results(results_dirs)
    print(f"  Cargados {len(df_cv)} registros")
    print(f"  Clasificadores: {df_cv['model'].unique().tolist()}")
    
    print("Cargando datos Test...")
    try:
        df_test = load_test_results(results_dirs)
        print(f"  Cargados {len(df_test)} registros")
    except:
        df_test = None
        print("  No se encontraron datos de test")
    
    # Guardar datos
    df_cv.to_csv(output_dir / 'data_cv.csv', index=False)
    if df_test is not None:
        df_test.to_csv(output_dir / 'data_test.csv', index=False)
    
    # Generar plots
    print("\nGenerando visualizaciones...")
    
    print("  01. Comparación global...")
    plot_01_overall_comparison(df_cv, output_dir)
    
    print("  02. Análisis de ganadores...")
    plot_02_winner_analysis(df_test, output_dir)
    
    print("  03. Por feature extractor...")
    plot_03_by_feature_extractor(df_cv, output_dir)
    
    print("  04. Por task...")
    plot_04_by_task(df_cv, output_dir)
    
    print("  05. Por estudio...")
    plot_05_by_study(df_cv, output_dir)
    
    print("  06. Análisis de overfitting...")
    plot_06_train_vs_cv(df_cv, output_dir)
    
    print("  07. Análisis de rankings...")
    plot_07_ranking_analysis(df_cv, output_dir)
    
    print("  08. Comparación pareada...")
    plot_08_pairwise_comparison(df_cv, output_dir)
    
    # Tests estadísticos
    print("\nTests estadísticos...")
    generate_statistical_tests(df_cv, output_dir)
    
    print(f"\n{'='*60}")
    print(f"Análisis completado. Resultados en: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
