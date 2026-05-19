#!/usr/bin/env python3
# compare_feature_extractors.py
"""
Comparativa exhaustiva entre Feature Extractors (64_features vs xdawn).

Genera múltiples visualizaciones para analizar diferencias de rendimiento.

Uso:
    python compare_feature_extractors.py \
        --results-dirs outputs/studyA_64 outputs/studyA_xdawn \
        --fe-names 64_features xdawn \
        --output-dir analysis/feature_extractors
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


def load_cv_results(results_dirs: List[Path], fe_names: List[str]) -> pd.DataFrame:
    """Carga resultados CV de múltiples directorios."""
    all_data = []
    
    for i, results_dir in enumerate(results_dirs):
        results_dir = Path(results_dir)
        fe_name = fe_names[i] if i < len(fe_names) else f'fe_{i}'
        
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
                    
                    all_data.append(df)
                except Exception as e:
                    print(f"Error loading {cv_file}: {e}")
    
    return pd.concat(all_data, ignore_index=True)


def load_test_results(results_dirs: List[Path], fe_names: List[str]) -> pd.DataFrame:
    """Carga resultados de test desde best_config.json."""
    all_data = []
    
    for i, results_dir in enumerate(results_dirs):
        results_dir = Path(results_dir)
        fe_name = fe_names[i] if i < len(fe_names) else f'fe_{i}'
        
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
                        'model': config.get('winner', 'unknown'),
                        'cv_auc': config.get('cv_auc', np.nan),
                        'test_auc': config.get('test_auc', np.nan),
                    })
                except Exception as e:
                    print(f"Error loading {config_file}: {e}")
    
    return pd.DataFrame(all_data)


def plot_01_boxplot_violin(df: pd.DataFrame, output_dir: Path):
    """Box plot y violin plot lado a lado."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Boxplot
    sns.boxplot(data=df, x='feature_extractor', y='cv_best_roc_auc', ax=axes[0], palette='Set2')
    axes[0].set_title('Distribución de CV ROC-AUC por Feature Extractor')
    axes[0].set_xlabel('Feature Extractor')
    axes[0].set_ylabel('CV ROC-AUC')
    
    # Añadir medias
    means = df.groupby('feature_extractor')['cv_best_roc_auc'].mean()
    for i, fe in enumerate(means.index):
        axes[0].scatter(i, means[fe], color='red', s=100, zorder=5, marker='D', label='Media' if i == 0 else '')
    axes[0].legend()
    
    # Violin plot
    sns.violinplot(data=df, x='feature_extractor', y='cv_best_roc_auc', ax=axes[1], palette='Set2', inner='box')
    axes[1].set_title('Distribución (Violin) de CV ROC-AUC')
    axes[1].set_xlabel('Feature Extractor')
    axes[1].set_ylabel('CV ROC-AUC')
    
    plt.tight_layout()
    plt.savefig(output_dir / '01_boxplot_violin.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_02_distribution_histogram(df: pd.DataFrame, output_dir: Path):
    """Histogramas superpuestos y KDE."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    fe_list = df['feature_extractor'].unique()
    colors = sns.color_palette('Set2', len(fe_list))
    
    # Histograma
    for i, fe in enumerate(fe_list):
        data = df[df['feature_extractor'] == fe]['cv_best_roc_auc']
        axes[0].hist(data, bins=30, alpha=0.5, label=fe, color=colors[i], edgecolor='black')
    
    axes[0].set_title('Histograma de CV ROC-AUC')
    axes[0].set_xlabel('CV ROC-AUC')
    axes[0].set_ylabel('Frecuencia')
    axes[0].legend()
    
    # KDE
    for i, fe in enumerate(fe_list):
        data = df[df['feature_extractor'] == fe]['cv_best_roc_auc']
        sns.kdeplot(data, ax=axes[1], label=fe, color=colors[i], linewidth=2, fill=True, alpha=0.3)
    
    axes[1].set_title('Densidad (KDE) de CV ROC-AUC')
    axes[1].set_xlabel('CV ROC-AUC')
    axes[1].set_ylabel('Densidad')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / '02_distribution_histogram.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_03_paired_comparison(df: pd.DataFrame, output_dir: Path):
    """Comparación pareada por sujeto (scatter + Bland-Altman)."""
    fe_list = df['feature_extractor'].unique()
    
    if len(fe_list) != 2:
        print("Comparación pareada requiere exactamente 2 feature extractors")
        return
    
    fe1, fe2 = fe_list
    
    # Obtener el mejor AUC por sujeto y task para cada FE
    best_per_subj = df.loc[df.groupby(['subject', 'task', 'feature_extractor'])['cv_best_roc_auc'].idxmax()]
    
    pivot = best_per_subj.pivot_table(
        values='cv_best_roc_auc', 
        index=['subject', 'task'], 
        columns='feature_extractor', 
        aggfunc='first'
    ).dropna()
    
    if len(pivot) == 0:
        print("No hay datos pareados suficientes")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Scatter plot
    axes[0].scatter(pivot[fe1], pivot[fe2], alpha=0.6, s=50)
    
    # Línea diagonal (igualdad)
    min_val = min(pivot[fe1].min(), pivot[fe2].min())
    max_val = max(pivot[fe1].max(), pivot[fe2].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Igualdad')
    
    # Regresión
    z = np.polyfit(pivot[fe1], pivot[fe2], 1)
    p = np.poly1d(z)
    x_line = np.linspace(min_val, max_val, 100)
    axes[0].plot(x_line, p(x_line), 'g-', linewidth=2, alpha=0.7, label=f'Regresión (y={z[0]:.2f}x+{z[1]:.2f})')
    
    axes[0].set_xlabel(f'{fe1} (CV ROC-AUC)')
    axes[0].set_ylabel(f'{fe2} (CV ROC-AUC)')
    axes[0].set_title(f'Comparación Pareada: {fe1} vs {fe2}')
    axes[0].legend()
    
    # Contar puntos arriba/abajo de la diagonal
    above = (pivot[fe2] > pivot[fe1]).sum()
    below = (pivot[fe2] < pivot[fe1]).sum()
    axes[0].text(0.05, 0.95, f'{fe2} mejor: {above}\n{fe1} mejor: {below}', 
                 transform=axes[0].transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Bland-Altman plot
    mean_vals = (pivot[fe1] + pivot[fe2]) / 2
    diff_vals = pivot[fe2] - pivot[fe1]
    
    axes[1].scatter(mean_vals, diff_vals, alpha=0.6, s=50)
    axes[1].axhline(y=0, color='gray', linestyle='-', linewidth=1)
    axes[1].axhline(y=diff_vals.mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {diff_vals.mean():.4f}')
    axes[1].axhline(y=diff_vals.mean() + 1.96*diff_vals.std(), color='blue', linestyle=':', linewidth=2, label=f'+1.96 SD')
    axes[1].axhline(y=diff_vals.mean() - 1.96*diff_vals.std(), color='blue', linestyle=':', linewidth=2, label=f'-1.96 SD')
    
    axes[1].set_xlabel('Media de ambos FE')
    axes[1].set_ylabel(f'Diferencia ({fe2} - {fe1})')
    axes[1].set_title('Bland-Altman Plot')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / '03_paired_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_04_by_classifier(df: pd.DataFrame, output_dir: Path):
    """Comparación de FE por clasificador."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Grouped bar plot
    pivot = df.pivot_table(values='cv_best_roc_auc', index='model', columns='feature_extractor', aggfunc='mean')
    pivot.plot(kind='bar', ax=axes[0], alpha=0.8, edgecolor='black')
    axes[0].set_title('Media CV ROC-AUC por Clasificador y Feature Extractor')
    axes[0].set_xlabel('Clasificador')
    axes[0].set_ylabel('CV ROC-AUC')
    axes[0].legend(title='Feature Extractor')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Error bars
    pivot_std = df.pivot_table(values='cv_best_roc_auc', index='model', columns='feature_extractor', aggfunc='std')
    
    # Heatmap de diferencias
    if len(df['feature_extractor'].unique()) == 2:
        fe_list = df['feature_extractor'].unique()
        diff = pivot[fe_list[1]] - pivot[fe_list[0]]
        diff_df = pd.DataFrame({'Diferencia': diff})
        sns.heatmap(diff_df, annot=True, fmt='.4f', cmap='RdYlGn', center=0, ax=axes[1])
        axes[1].set_title(f'Diferencia: {fe_list[1]} - {fe_list[0]}')
    else:
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1])
        axes[1].set_title('Heatmap: Clasificador vs Feature Extractor')
    
    plt.tight_layout()
    plt.savefig(output_dir / '04_by_classifier.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_05_by_task(df: pd.DataFrame, output_dir: Path):
    """Comparación de FE por task."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Grouped bar plot
    pivot = df.pivot_table(values='cv_best_roc_auc', index='task', columns='feature_extractor', aggfunc='mean')
    pivot.plot(kind='bar', ax=axes[0], alpha=0.8, edgecolor='black')
    axes[0].set_title('Media CV ROC-AUC por Task y Feature Extractor')
    axes[0].set_xlabel('Task')
    axes[0].set_ylabel('CV ROC-AUC')
    axes[0].legend(title='Feature Extractor')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Heatmap
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1])
    axes[1].set_title('Heatmap: Task vs Feature Extractor')
    
    plt.tight_layout()
    plt.savefig(output_dir / '05_by_task.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_06_by_study(df: pd.DataFrame, output_dir: Path):
    """Comparación de FE por estudio."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Grouped bar plot
    pivot = df.pivot_table(values='cv_best_roc_auc', index='study', columns='feature_extractor', aggfunc='mean')
    pivot.plot(kind='bar', ax=axes[0], alpha=0.8, edgecolor='black')
    axes[0].set_title('Media CV ROC-AUC por Estudio y Feature Extractor')
    axes[0].set_xlabel('Estudio')
    axes[0].set_ylabel('CV ROC-AUC')
    axes[0].legend(title='Feature Extractor')
    axes[0].tick_params(axis='x', rotation=0)
    
    # Boxplot facetado
    sns.boxplot(data=df, x='study', y='cv_best_roc_auc', hue='feature_extractor', ax=axes[1])
    axes[1].set_title('Distribución por Estudio y Feature Extractor')
    axes[1].set_xlabel('Estudio')
    axes[1].set_ylabel('CV ROC-AUC')
    
    plt.tight_layout()
    plt.savefig(output_dir / '06_by_study.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_07_cv_vs_test(df_cv: pd.DataFrame, df_test: pd.DataFrame, output_dir: Path):
    """Comparación CV vs Test AUC."""
    if df_test is None or len(df_test) == 0:
        print("No hay datos de test disponibles")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    fe_list = df_test['feature_extractor'].unique()
    colors = sns.color_palette('Set2', len(fe_list))
    
    # CV vs Test scatter
    for i, fe in enumerate(fe_list):
        data = df_test[df_test['feature_extractor'] == fe]
        axes[0].scatter(data['cv_auc'], data['test_auc'], alpha=0.6, s=50, label=fe, color=colors[i])
    
    min_val = min(df_test['cv_auc'].min(), df_test['test_auc'].min())
    max_val = max(df_test['cv_auc'].max(), df_test['test_auc'].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Igualdad')
    
    axes[0].set_xlabel('CV AUC')
    axes[0].set_ylabel('Test AUC')
    axes[0].set_title('CV AUC vs Test AUC')
    axes[0].legend()
    
    # Diferencia CV-Test por FE
    df_test['diff'] = df_test['test_auc'] - df_test['cv_auc']
    sns.boxplot(data=df_test, x='feature_extractor', y='diff', ax=axes[1], palette='Set2')
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[1].set_title('Diferencia (Test - CV) por Feature Extractor')
    axes[1].set_xlabel('Feature Extractor')
    axes[1].set_ylabel('Test AUC - CV AUC')
    
    plt.tight_layout()
    plt.savefig(output_dir / '07_cv_vs_test.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_08_subject_heatmap(df: pd.DataFrame, output_dir: Path):
    """Heatmap de rendimiento por sujeto."""
    # Mejor AUC por sujeto y FE
    best_per_subj = df.loc[df.groupby(['subject', 'feature_extractor'])['cv_best_roc_auc'].idxmax()]
    pivot = best_per_subj.pivot_table(values='cv_best_roc_auc', index='subject', columns='feature_extractor', aggfunc='first')
    
    # Ordenar por media
    pivot['mean'] = pivot.mean(axis=1)
    pivot = pivot.sort_values('mean', ascending=False).drop('mean', axis=1)
    
    fig, ax = plt.subplots(figsize=(10, max(8, len(pivot) * 0.3)))
    
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax, 
                cbar_kws={'label': 'CV ROC-AUC'})
    ax.set_title('CV ROC-AUC por Sujeto y Feature Extractor')
    ax.set_xlabel('Feature Extractor')
    ax.set_ylabel('Sujeto')
    
    plt.tight_layout()
    plt.savefig(output_dir / '08_subject_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_statistical_tests(df: pd.DataFrame, output_dir: Path):
    """Genera tests estadísticos y los guarda."""
    results = []
    
    fe_list = df['feature_extractor'].unique()
    
    # Estadísticas descriptivas
    desc_stats = df.groupby('feature_extractor')['cv_best_roc_auc'].describe()
    results.append("="*60)
    results.append("ESTADÍSTICAS DESCRIPTIVAS")
    results.append("="*60)
    results.append(str(desc_stats))
    
    # Test de normalidad
    results.append("\n" + "="*60)
    results.append("TEST DE NORMALIDAD (Shapiro-Wilk)")
    results.append("="*60)
    for fe in fe_list:
        data = df[df['feature_extractor'] == fe]['cv_best_roc_auc']
        stat, pval = stats.shapiro(data[:5000])  # Shapiro tiene límite
        results.append(f"{fe}: W={stat:.4f}, p={pval:.4f} ({'Normal' if pval > 0.05 else 'No normal'})")
    
    # Comparación entre FE
    if len(fe_list) == 2:
        fe1, fe2 = fe_list
        data1 = df[df['feature_extractor'] == fe1]['cv_best_roc_auc']
        data2 = df[df['feature_extractor'] == fe2]['cv_best_roc_auc']
        
        results.append("\n" + "="*60)
        results.append(f"COMPARACIÓN: {fe1} vs {fe2}")
        results.append("="*60)
        
        # Mann-Whitney U
        stat, pval = stats.mannwhitneyu(data1, data2, alternative='two-sided')
        results.append(f"\nMann-Whitney U test:")
        results.append(f"  U-statistic: {stat:.4f}")
        results.append(f"  p-value: {pval:.6f}")
        results.append(f"  Significativo (p<0.05): {'SÍ' if pval < 0.05 else 'NO'}")
        
        # T-test
        stat, pval = stats.ttest_ind(data1, data2)
        results.append(f"\nT-test independiente:")
        results.append(f"  t-statistic: {stat:.4f}")
        results.append(f"  p-value: {pval:.6f}")
        results.append(f"  Significativo (p<0.05): {'SÍ' if pval < 0.05 else 'NO'}")
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((data1.std()**2 + data2.std()**2) / 2)
        cohens_d = (data1.mean() - data2.mean()) / pooled_std
        results.append(f"\nTamaño del efecto (Cohen's d): {cohens_d:.4f}")
        if abs(cohens_d) < 0.2:
            effect = "Insignificante"
        elif abs(cohens_d) < 0.5:
            effect = "Pequeño"
        elif abs(cohens_d) < 0.8:
            effect = "Mediano"
        else:
            effect = "Grande"
        results.append(f"  Interpretación: {effect}")
    
    elif len(fe_list) > 2:
        results.append("\n" + "="*60)
        results.append("COMPARACIÓN MÚLTIPLE")
        results.append("="*60)
        
        # Kruskal-Wallis
        groups = [df[df['feature_extractor'] == fe]['cv_best_roc_auc'].values for fe in fe_list]
        stat, pval = stats.kruskal(*groups)
        results.append(f"\nKruskal-Wallis test:")
        results.append(f"  H-statistic: {stat:.4f}")
        results.append(f"  p-value: {pval:.6f}")
        results.append(f"  Significativo (p<0.05): {'SÍ' if pval < 0.05 else 'NO'}")
    
    # Guardar resultados
    with open(output_dir / 'statistical_tests.txt', 'w') as f:
        f.write('\n'.join(results))
    
    print('\n'.join(results))


def main():
    parser = argparse.ArgumentParser(description="Comparativa entre Feature Extractors")
    parser.add_argument("--results-dirs", nargs='+', required=True,
                        help="Directorios con resultados (uno por FE)")
    parser.add_argument("--fe-names", nargs='+', required=True,
                        help="Nombres de los feature extractors")
    parser.add_argument("--output-dir", required=True,
                        help="Directorio para guardar análisis")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_dirs = [Path(d) for d in args.results_dirs]
    
    print("="*60)
    print("COMPARATIVA: FEATURE EXTRACTORS")
    print("="*60)
    
    # Cargar datos
    print("\nCargando datos CV...")
    df_cv = load_cv_results(results_dirs, args.fe_names)
    print(f"  Cargados {len(df_cv)} registros")
    
    print("Cargando datos Test...")
    try:
        df_test = load_test_results(results_dirs, args.fe_names)
        print(f"  Cargados {len(df_test)} registros")
    except:
        df_test = None
        print("  No se encontraron datos de test")
    
    # Guardar datos consolidados
    df_cv.to_csv(output_dir / 'data_cv.csv', index=False)
    if df_test is not None:
        df_test.to_csv(output_dir / 'data_test.csv', index=False)
    
    # Generar plots
    print("\nGenerando visualizaciones...")
    
    print("  01. Boxplot y Violin...")
    plot_01_boxplot_violin(df_cv, output_dir)
    
    print("  02. Histogramas y KDE...")
    plot_02_distribution_histogram(df_cv, output_dir)
    
    print("  03. Comparación pareada...")
    plot_03_paired_comparison(df_cv, output_dir)
    
    print("  04. Por clasificador...")
    plot_04_by_classifier(df_cv, output_dir)
    
    print("  05. Por task...")
    plot_05_by_task(df_cv, output_dir)
    
    print("  06. Por estudio...")
    plot_06_by_study(df_cv, output_dir)
    
    print("  07. CV vs Test...")
    plot_07_cv_vs_test(df_cv, df_test, output_dir)
    
    print("  08. Heatmap por sujeto...")
    plot_08_subject_heatmap(df_cv, output_dir)
    
    # Tests estadísticos
    print("\nTests estadísticos...")
    generate_statistical_tests(df_cv, output_dir)
    
    print(f"\n{'='*60}")
    print(f"Análisis completado. Resultados en: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
