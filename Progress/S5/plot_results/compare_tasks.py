#!/usr/bin/env python3
# compare_tasks.py
"""
Comparativa exhaustiva entre Tasks (CB, RD, RC, AD, general, etc.).

Analiza el rendimiento de clasificación según el paradigma de estimulación
utilizado en el P300 Speller.

Uso:
    python compare_tasks.py \
        --results-dirs outputs/studyA_64 outputs/studyA_xdawn \
        --output-dir analysis/tasks
"""

import os
import json
import argparse
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

# Descripciones de tasks (P300 Speller paradigms)
TASK_DESCRIPTIONS = {
    'general': 'Todos los paradigmas combinados',
    'CB': 'Checkerboard',
    'RC': 'Row-Column',
    'RD': 'Region-based Double',
    'AD': 'Adjacent Double',
    'SC': 'Single Character',
}


def load_cv_results(results_dirs: List[Path]) -> pd.DataFrame:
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
                    df['task_desc'] = TASK_DESCRIPTIONS.get(task_name, task_name)
                    all_data.append(df)
                except Exception as e:
                    print(f"Error loading {cv_file}: {e}")
    return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()


def load_test_results(results_dirs: List[Path]) -> pd.DataFrame:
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
                        'feature_extractor': fe_name, 'task': task_name, 'study': study,
                        'subject': subject, 'winner': config.get('winner', 'unknown'),
                        'cv_auc': config.get('cv_auc', np.nan),
                        'test_auc': config.get('test_auc', np.nan),
                    })
                except Exception as e:
                    print(f"Error: {e}")
    return pd.DataFrame(all_data) if all_data else pd.DataFrame()


def plot_01_overall_comparison(df: pd.DataFrame, output_dir: Path):
    """Comparación global entre tasks."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Ordenar por media
    order = df.groupby('task')['cv_best_roc_auc'].mean().sort_values(ascending=False).index.tolist()
    
    sns.boxplot(data=df, x='task', y='cv_best_roc_auc', order=order, ax=axes[0, 0], palette='viridis')
    axes[0, 0].set_title('CV ROC-AUC por Task')
    axes[0, 0].set_xlabel('Task')
    axes[0, 0].set_ylabel('CV ROC-AUC')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    sns.violinplot(data=df, x='task', y='cv_best_roc_auc', order=order, ax=axes[0, 1], palette='viridis', inner='box')
    axes[0, 1].set_title('Distribución (Violin)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Bar con error
    means = df.groupby('task')['cv_best_roc_auc'].mean().reindex(order)
    stds = df.groupby('task')['cv_best_roc_auc'].std().reindex(order)
    colors = sns.color_palette('viridis', len(means))
    bars = axes[1, 0].bar(range(len(means)), means.values, yerr=stds.values, capsize=5, color=colors)
    axes[1, 0].set_xticks(range(len(means)))
    axes[1, 0].set_xticklabels(order, rotation=45)
    axes[1, 0].set_title('Media ± Std')
    axes[1, 0].set_ylabel('CV ROC-AUC')
    
    # Añadir valores
    for bar, mean in zip(bars, means.values):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{mean:.3f}', ha='center', fontsize=9)
    
    # Strip plot
    sns.stripplot(data=df, x='task', y='cv_best_roc_auc', order=order, ax=axes[1, 1],
                  alpha=0.4, size=3, jitter=True, palette='viridis')
    axes[1, 1].set_title('Puntos individuales')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / '01_overall_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_02_general_vs_specific(df: pd.DataFrame, output_dir: Path):
    """Comparación general vs tasks específicos."""
    if 'general' not in df['task'].unique():
        print("No hay datos de 'general' para comparar")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    df['is_general'] = df['task'] == 'general'
    df['task_type'] = df['is_general'].map({True: 'General', False: 'Específico'})
    
    colors = {'General': '#3498db', 'Específico': '#e67e22'}
    
    sns.boxplot(data=df, x='task_type', y='cv_best_roc_auc', ax=axes[0, 0], palette=colors)
    axes[0, 0].set_title('General vs Tasks Específicos')
    
    # P-value
    general = df[df['task'] == 'general']['cv_best_roc_auc']
    specific = df[df['task'] != 'general']['cv_best_roc_auc']
    if len(general) > 0 and len(specific) > 0:
        _, pval = stats.mannwhitneyu(general, specific, alternative='two-sided')
        axes[0, 0].text(0.5, 0.95, f'p = {pval:.4f}', transform=axes[0, 0].transAxes,
                        ha='center', bbox=dict(boxstyle='round', facecolor='wheat'))
    
    sns.violinplot(data=df, x='task_type', y='cv_best_roc_auc', ax=axes[0, 1], palette=colors, inner='box')
    axes[0, 1].set_title('Distribución')
    
    # Scatter: General vs cada task específico (por sujeto)
    specific_tasks = [t for t in df['task'].unique() if t != 'general']
    if len(specific_tasks) > 0:
        # Comparar por sujeto
        best_general = df[df['task'] == 'general'].groupby('subject')['cv_best_roc_auc'].max()
        best_specific = df[df['task'] != 'general'].groupby('subject')['cv_best_roc_auc'].max()
        common = best_general.index.intersection(best_specific.index)
        
        if len(common) > 0:
            axes[1, 0].scatter(best_general.loc[common], best_specific.loc[common], alpha=0.6, s=50)
            lims = [min(best_general.loc[common].min(), best_specific.loc[common].min()),
                    max(best_general.loc[common].max(), best_specific.loc[common].max())]
            axes[1, 0].plot(lims, lims, 'r--', label='Igualdad')
            axes[1, 0].set_xlabel('General (mejor AUC)')
            axes[1, 0].set_ylabel('Específico (mejor AUC)')
            axes[1, 0].set_title('Comparación por sujeto')
            axes[1, 0].legend()
            
            # Contar
            above = (best_specific.loc[common] > best_general.loc[common]).sum()
            below = (best_specific.loc[common] < best_general.loc[common]).sum()
            axes[1, 0].text(0.05, 0.95, f'Específico mejor: {above}\nGeneral mejor: {below}',
                           transform=axes[1, 0].transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat'))
    
    # Distribución de diferencias
    if len(common) > 0:
        diff = best_specific.loc[common] - best_general.loc[common]
        axes[1, 1].hist(diff, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[1, 1].axvline(x=diff.mean(), color='green', linestyle='-', linewidth=2, label=f'Media: {diff.mean():.4f}')
        axes[1, 1].set_title('Diferencia (Específico - General)')
        axes[1, 1].set_xlabel('Diferencia en AUC')
        axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / '02_general_vs_specific.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_03_by_classifier(df: pd.DataFrame, output_dir: Path):
    """Rendimiento por task y clasificador."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='task', columns='model', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0, 0])
    axes[0, 0].set_title('Task vs Clasificador')
    
    # Mejor clasificador por task
    best_clf_per_task = pivot.idxmax(axis=1)
    clf_counts = best_clf_per_task.value_counts()
    axes[0, 1].pie(clf_counts.values, labels=clf_counts.index, autopct='%1.1f%%', startangle=90)
    axes[0, 1].set_title('Mejor clasificador por task')
    
    # Grouped bar
    pivot.plot(kind='bar', ax=axes[1, 0], alpha=0.8)
    axes[1, 0].set_title('Comparación detallada')
    axes[1, 0].set_xlabel('Task')
    axes[1, 0].set_ylabel('CV ROC-AUC')
    axes[1, 0].legend(title='Clasificador', bbox_to_anchor=(1.02, 1))
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Ranking de tasks por cada clasificador
    rank_pivot = pivot.rank(ascending=False)
    sns.heatmap(rank_pivot, annot=True, fmt='.0f', cmap='RdYlGn_r', ax=axes[1, 1])
    axes[1, 1].set_title('Ranking de Tasks (1=mejor)')
    
    plt.tight_layout()
    plt.savefig(output_dir / '03_by_classifier.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_04_by_feature_extractor(df: pd.DataFrame, output_dir: Path):
    """Rendimiento por task y feature extractor."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='task', columns='feature_extractor', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0])
    axes[0].set_title('Task vs Feature Extractor')
    
    pivot.plot(kind='bar', ax=axes[1], alpha=0.8)
    axes[1].set_title('Comparación por Feature Extractor')
    axes[1].set_xlabel('Task')
    axes[1].set_ylabel('CV ROC-AUC')
    axes[1].legend(title='Feature Extractor')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / '04_by_feature_extractor.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_05_by_study(df: pd.DataFrame, output_dir: Path):
    """Rendimiento por task y estudio."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='task', columns='study', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0])
    axes[0].set_title('Task vs Estudio')
    
    # Mejor task por estudio
    best_task_per_study = pivot.idxmax()
    counts = best_task_per_study.value_counts()
    axes[1].bar(range(len(counts)), counts.values, color=sns.color_palette('viridis', len(counts)))
    axes[1].set_xticks(range(len(counts)))
    axes[1].set_xticklabels(counts.index, rotation=45)
    axes[1].set_title('Veces que cada task fue el mejor (por estudio)')
    axes[1].set_ylabel('Conteo')
    
    plt.tight_layout()
    plt.savefig(output_dir / '05_by_study.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_06_pairwise_comparison(df: pd.DataFrame, output_dir: Path):
    """Comparación pareada entre tasks."""
    tasks = df['task'].unique()
    n_tasks = len(tasks)
    
    # Matriz de victorias
    wins_matrix = pd.DataFrame(0, index=tasks, columns=tasks, dtype=float)
    
    for (subj, fe), group in df.groupby(['subject', 'feature_extractor']):
        best_per_task = group.groupby('task')['cv_best_roc_auc'].max()
        for t1 in tasks:
            for t2 in tasks:
                if t1 != t2 and t1 in best_per_task.index and t2 in best_per_task.index:
                    if best_per_task[t1] > best_per_task[t2]:
                        wins_matrix.loc[t1, t2] += 1
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    sns.heatmap(wins_matrix, annot=True, fmt='.0f', cmap='Blues', ax=axes[0])
    axes[0].set_title('Matriz de Victorias (fila > columna)')
    axes[0].set_xlabel('Perdedor')
    axes[0].set_ylabel('Ganador')
    
    # Win rate
    total = wins_matrix + wins_matrix.T
    win_rate = wins_matrix / (total + 1e-10) * 100
    np.fill_diagonal(win_rate.values, np.nan)
    
    sns.heatmap(win_rate, annot=True, fmt='.1f', cmap='RdYlGn', center=50, ax=axes[1],
                mask=np.isnan(win_rate))
    axes[1].set_title('Win Rate %')
    
    plt.tight_layout()
    plt.savefig(output_dir / '06_pairwise_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_07_subject_consistency(df: pd.DataFrame, output_dir: Path):
    """Consistencia del mejor task por sujeto."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Mejor task por sujeto
    best_per_subj = df.loc[df.groupby('subject')['cv_best_roc_auc'].idxmax()]
    task_counts = best_per_subj['task'].value_counts()
    
    colors = sns.color_palette('viridis', len(task_counts))
    axes[0, 0].pie(task_counts.values, labels=task_counts.index, autopct='%1.1f%%', colors=colors)
    axes[0, 0].set_title('Mejor task por sujeto')
    
    axes[0, 1].bar(range(len(task_counts)), task_counts.values, color=colors)
    axes[0, 1].set_xticks(range(len(task_counts)))
    axes[0, 1].set_xticklabels(task_counts.index, rotation=45)
    axes[0, 1].set_title('Conteo de mejor task')
    axes[0, 1].set_ylabel('Número de sujetos')
    
    # Variabilidad entre tasks por sujeto
    subj_task_std = df.groupby('subject').apply(
        lambda x: x.groupby('task')['cv_best_roc_auc'].max().std()
    )
    axes[1, 0].hist(subj_task_std.dropna(), bins=20, alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Variabilidad entre tasks (por sujeto)')
    axes[1, 0].set_xlabel('Std del mejor AUC entre tasks')
    axes[1, 0].set_ylabel('Frecuencia')
    
    # Heatmap de sujetos vs tasks
    pivot = df.groupby(['subject', 'task'])['cv_best_roc_auc'].max().unstack()
    
    # Ordenar por media
    pivot['mean'] = pivot.mean(axis=1)
    pivot = pivot.sort_values('mean', ascending=False).drop('mean', axis=1)
    
    if len(pivot) <= 30:  # Solo si no hay demasiados sujetos
        sns.heatmap(pivot, cmap='RdYlGn', ax=axes[1, 1], cbar_kws={'label': 'CV ROC-AUC'})
        axes[1, 1].set_title('Mejor AUC: Sujeto vs Task')
    else:
        # Mostrar top 30
        sns.heatmap(pivot.head(30), cmap='RdYlGn', ax=axes[1, 1], cbar_kws={'label': 'CV ROC-AUC'})
        axes[1, 1].set_title('Mejor AUC: Top 30 Sujetos vs Task')
    
    plt.tight_layout()
    plt.savefig(output_dir / '07_subject_consistency.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_08_cv_vs_test(df_test: pd.DataFrame, output_dir: Path):
    """CV vs Test por task."""
    if df_test is None or len(df_test) == 0:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    tasks = df_test['task'].unique()
    colors = sns.color_palette('viridis', len(tasks))
    
    for i, task in enumerate(tasks):
        data = df_test[df_test['task'] == task]
        axes[0].scatter(data['cv_auc'], data['test_auc'], alpha=0.6, s=50, label=task, color=colors[i])
    
    lims = [min(df_test['cv_auc'].min(), df_test['test_auc'].min()),
            max(df_test['cv_auc'].max(), df_test['test_auc'].max())]
    axes[0].plot(lims, lims, 'k--', label='Igualdad')
    axes[0].set_xlabel('CV AUC')
    axes[0].set_ylabel('Test AUC')
    axes[0].set_title('CV vs Test por Task')
    axes[0].legend(bbox_to_anchor=(1.02, 1))
    
    # Gap por task
    df_test['gap'] = df_test['test_auc'] - df_test['cv_auc']
    order = df_test.groupby('task')['gap'].mean().sort_values().index.tolist()
    sns.boxplot(data=df_test, x='task', y='gap', order=order, ax=axes[1], palette='viridis')
    axes[1].axhline(y=0, color='red', linestyle='--')
    axes[1].set_title('Generalización (Test - CV)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / '08_cv_vs_test.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_statistical_tests(df: pd.DataFrame, output_dir: Path):
    """Tests estadísticos."""
    results = []
    tasks = df['task'].unique()
    
    results.append("="*60)
    results.append("ESTADÍSTICAS DESCRIPTIVAS POR TASK")
    results.append("="*60)
    
    stats_df = df.groupby('task')['cv_best_roc_auc'].agg(['count', 'mean', 'std', 'min', 'max'])
    stats_df = stats_df.sort_values('mean', ascending=False)
    results.append(str(stats_df.round(4)))
    
    results.append("\n" + "="*60)
    results.append("KRUSKAL-WALLIS TEST (Comparación global)")
    results.append("="*60)
    
    groups = [df[df['task'] == t]['cv_best_roc_auc'].values for t in tasks]
    stat, pval = stats.kruskal(*groups)
    results.append(f"H-statistic: {stat:.4f}")
    results.append(f"p-value: {pval:.6f}")
    results.append(f"Significativo (p<0.05): {'SÍ' if pval < 0.05 else 'NO'}")
    
    results.append("\n" + "="*60)
    results.append("COMPARACIONES PAREADAS (Mann-Whitney U)")
    results.append("="*60)
    
    comparisons = []
    for i, t1 in enumerate(tasks):
        for t2 in tasks[i+1:]:
            data1 = df[df['task'] == t1]['cv_best_roc_auc']
            data2 = df[df['task'] == t2]['cv_best_roc_auc']
            stat, pval = stats.mannwhitneyu(data1, data2, alternative='two-sided')
            comparisons.append({
                'Task 1': t1, 'Task 2': t2,
                'Mean 1': data1.mean(), 'Mean 2': data2.mean(),
                'p-value': pval, 'Sig.': 'SÍ' if pval < 0.05 else 'NO'
            })
    
    comp_df = pd.DataFrame(comparisons)
    results.append(str(comp_df.to_string()))
    
    # General vs específicos
    if 'general' in tasks:
        results.append("\n" + "="*60)
        results.append("GENERAL vs TASKS ESPECÍFICOS")
        results.append("="*60)
        
        general = df[df['task'] == 'general']['cv_best_roc_auc']
        specific = df[df['task'] != 'general']['cv_best_roc_auc']
        
        stat, pval = stats.mannwhitneyu(general, specific, alternative='two-sided')
        results.append(f"General mean: {general.mean():.4f}")
        results.append(f"Específicos mean: {specific.mean():.4f}")
        results.append(f"Mann-Whitney p-value: {pval:.6f}")
        results.append(f"Significativo: {'SÍ' if pval < 0.05 else 'NO'}")
    
    with open(output_dir / 'statistical_tests.txt', 'w') as f:
        f.write('\n'.join(results))
    print('\n'.join(results))


def main():
    parser = argparse.ArgumentParser(description="Comparativa entre Tasks")
    parser.add_argument("--results-dirs", nargs='+', required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dirs = [Path(d) for d in args.results_dirs]
    
    print("="*60)
    print("COMPARATIVA: TASKS")
    print("="*60)
    
    print("\nCargando datos...")
    df_cv = load_cv_results(results_dirs)
    print(f"  CV: {len(df_cv)} registros")
    print(f"  Tasks: {df_cv['task'].unique().tolist()}")
    
    df_test = load_test_results(results_dirs)
    print(f"  Test: {len(df_test)} registros")
    
    df_cv.to_csv(output_dir / 'data_cv.csv', index=False)
    if len(df_test) > 0:
        df_test.to_csv(output_dir / 'data_test.csv', index=False)
    
    print("\nGenerando visualizaciones...")
    plot_01_overall_comparison(df_cv, output_dir)
    plot_02_general_vs_specific(df_cv, output_dir)
    plot_03_by_classifier(df_cv, output_dir)
    plot_04_by_feature_extractor(df_cv, output_dir)
    plot_05_by_study(df_cv, output_dir)
    plot_06_pairwise_comparison(df_cv, output_dir)
    plot_07_subject_consistency(df_cv, output_dir)
    plot_08_cv_vs_test(df_test, output_dir)
    
    print("\nTests estadísticos...")
    generate_statistical_tests(df_cv, output_dir)
    
    print(f"\n{'='*60}")
    print(f"Completado. Resultados en: {output_dir}")


if __name__ == "__main__":
    main()
