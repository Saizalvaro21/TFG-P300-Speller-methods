#!/usr/bin/env python3
# compare_als_vs_healthy.py
"""
Comparativa exhaustiva entre estudios ALS vs sujetos sanos.

Uso:
    python compare_als_vs_healthy.py \
        --results-dirs outputs/StudyS1 outputs/StudyB outputs/StudyE \
        --output-dir analysis/als_comparison
    
    O si quieres pasar carpetas de tasks directamente:
    python compare_als_vs_healthy.py \
        --results-dirs outputs/StudyS1/general outputs/StudyB/general \
        --output-dir analysis/als_comparison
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

# Configuración de estudios - MODIFICAR SEGÚN TUS DATOS
STUDY_INFO = {
    'S1': {'is_als': False, 'group': 'Sanos'},
    'B': {'is_als': True, 'group': 'ALS'},
    'E': {'is_als': False, 'group': 'Sanos'},
    'F': {'is_als': True, 'group': 'ALS'},
    'N': {'is_als': True, 'group': 'ALS'},
    'H': {'is_als': False, 'group': 'Sanos'},
}

COLORS = {'Sanos': '#2ecc71', 'ALS': '#e74c3c'}


def find_cv_files(base_dir: Path) -> List[Path]:
    """
    Busca archivos *_results_cv.csv en el directorio y subdirectorios.
    Soporta múltiples estructuras de carpetas.
    """
    cv_files = []
    
    # Buscar directamente en el directorio
    cv_files.extend(base_dir.glob("*_results_cv.csv"))
    
    # Buscar en subdirectorios (un nivel)
    for subdir in base_dir.iterdir():
        if subdir.is_dir():
            cv_files.extend(subdir.glob("*_results_cv.csv"))
            
            # Buscar en sub-subdirectorios (dos niveles)
            for subsubdir in subdir.iterdir():
                if subsubdir.is_dir():
                    cv_files.extend(subsubdir.glob("*_results_cv.csv"))
    
    return cv_files


def find_config_files(base_dir: Path) -> List[Path]:
    """
    Busca archivos *_best_config.json en el directorio y subdirectorios.
    """
    config_files = []
    
    config_files.extend(base_dir.glob("*_best_config.json"))
    
    for subdir in base_dir.iterdir():
        if subdir.is_dir():
            config_files.extend(subdir.glob("*_best_config.json"))
            
            for subsubdir in subdir.iterdir():
                if subsubdir.is_dir():
                    config_files.extend(subsubdir.glob("*_best_config.json"))
    
    return config_files


def extract_study_from_path(file_path: Path) -> str:
    """
    Extrae el identificador del estudio del path del archivo.
    Busca en el path completo patrones como StudyX, Study_X, etc.
    """
    path_str = str(file_path)
    
    # Buscar patrones como StudyS1, StudyB, Study_S1, etc.
    import re
    
    # Patrón 1: StudyXXX en el path
    match = re.search(r'Study[_]?([A-Za-z0-9]+)', path_str)
    if match:
        return match.group(1)
    
    # Patrón 2: Del nombre del archivo (primera parte antes de _)
    filename = file_path.stem.replace("_results_cv", "").replace("_best_config", "")
    parts = filename.split("_")
    if len(parts) >= 1:
        return parts[0]
    
    return "unknown"


def extract_subject_from_filename(filename: str) -> str:
    """Extrae el identificador del sujeto del nombre del archivo."""
    # Quitar sufijos conocidos
    name = filename.replace("_results_cv", "").replace("_best_config", "")
    parts = name.split("_")
    
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return name


def extract_task_from_path(file_path: Path) -> str:
    """Extrae el nombre del task del path."""
    # El task suele ser el directorio padre del archivo
    parent = file_path.parent.name
    
    # Si el padre es un Study, buscar un nivel más arriba
    if parent.startswith("Study") or parent in STUDY_INFO:
        return "general"
    
    return parent


def load_cv_results(results_dirs: List[Path]) -> pd.DataFrame:
    """Carga resultados CV de múltiples directorios."""
    all_data = []
    
    for results_dir in results_dirs:
        results_dir = Path(results_dir)
        
        if not results_dir.exists():
            print(f"  ⚠️  Directorio no existe: {results_dir}")
            continue
        
        # Buscar todos los archivos CSV
        cv_files = find_cv_files(results_dir)
        
        if not cv_files:
            print(f"  ⚠️  No se encontraron archivos CSV en: {results_dir}")
            continue
        
        print(f"  📁 {results_dir}: {len(cv_files)} archivos encontrados")
        
        for cv_file in cv_files:
            try:
                df = pd.read_csv(cv_file)
                
                # Extraer metadatos
                study = extract_study_from_path(cv_file)
                subject = extract_subject_from_filename(cv_file.stem)
                task = extract_task_from_path(cv_file)
                
                # Obtener info del estudio
                info = STUDY_INFO.get(study, {'is_als': False, 'group': 'Unknown'})
                
                df['feature_extractor'] = results_dir.name
                df['task'] = task
                df['study'] = study
                df['subject'] = subject
                df['is_als'] = info['is_als']
                df['group'] = info['group']
                df['source_file'] = str(cv_file)
                
                all_data.append(df)
                
            except Exception as e:
                print(f"    Error loading {cv_file}: {e}")
    
    if not all_data:
        print("\n  ❌ No se cargaron datos. Verifica la estructura de carpetas.")
        return pd.DataFrame()
    
    result = pd.concat(all_data, ignore_index=True)
    print(f"\n  ✓ Total: {len(result)} registros cargados")
    print(f"  ✓ Estudios: {result['study'].unique().tolist()}")
    print(f"  ✓ Grupos: {result['group'].unique().tolist()}")
    
    return result


def load_test_results(results_dirs: List[Path]) -> pd.DataFrame:
    """Carga resultados de test."""
    all_data = []
    
    for results_dir in results_dirs:
        results_dir = Path(results_dir)
        
        if not results_dir.exists():
            continue
        
        config_files = find_config_files(results_dir)
        
        for config_file in config_files:
            try:
                with open(config_file) as f:
                    config = json.load(f)
                
                study = extract_study_from_path(config_file)
                subject = extract_subject_from_filename(config_file.stem)
                task = extract_task_from_path(config_file)
                info = STUDY_INFO.get(study, {'is_als': False, 'group': 'Unknown'})
                
                all_data.append({
                    'feature_extractor': results_dir.name,
                    'task': task,
                    'study': study,
                    'subject': subject,
                    'is_als': info['is_als'],
                    'group': info['group'],
                    'winner': config.get('winner', 'unknown'),
                    'cv_auc': config.get('cv_auc', np.nan),
                    'test_auc': config.get('test_auc', np.nan),
                })
            except Exception as e:
                print(f"    Error: {e}")
    
    return pd.DataFrame(all_data) if all_data else pd.DataFrame()


def plot_01_overall_comparison(df: pd.DataFrame, output_dir: Path):
    """Comparación global ALS vs Sanos."""
    if len(df) == 0:
        print("  ⚠️  Sin datos para plot_01")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Filtrar solo grupos con datos
    groups_with_data = df['group'].unique().tolist()
    palette = {g: COLORS.get(g, '#95a5a6') for g in groups_with_data}
    
    sns.boxplot(data=df, x='group', y='cv_best_roc_auc', ax=axes[0, 0], palette=palette)
    axes[0, 0].set_title('CV ROC-AUC: Sanos vs ALS')
    axes[0, 0].set_xlabel('Grupo')
    axes[0, 0].set_ylabel('CV ROC-AUC')
    
    # P-value si hay dos grupos
    if 'Sanos' in groups_with_data and 'ALS' in groups_with_data:
        h = df[df['group'] == 'Sanos']['cv_best_roc_auc']
        a = df[df['group'] == 'ALS']['cv_best_roc_auc']
        if len(h) > 0 and len(a) > 0:
            _, pval = stats.mannwhitneyu(h, a, alternative='two-sided')
            axes[0, 0].text(0.5, 0.95, f'p = {pval:.4f}', transform=axes[0, 0].transAxes,
                            ha='center', bbox=dict(boxstyle='round', facecolor='wheat'))
    
    sns.violinplot(data=df, x='group', y='cv_best_roc_auc', ax=axes[0, 1], palette=palette, inner='box')
    axes[0, 1].set_title('Distribución (Violin)')
    axes[0, 1].set_xlabel('Grupo')
    axes[0, 1].set_ylabel('CV ROC-AUC')
    
    for group in groups_with_data:
        data = df[df['group'] == group]['cv_best_roc_auc']
        color = COLORS.get(group, '#95a5a6')
        if len(data) > 0:
            axes[1, 0].hist(data, bins=30, alpha=0.5, label=f'{group} (n={len(data)})', color=color)
    axes[1, 0].set_title('Histograma')
    axes[1, 0].set_xlabel('CV ROC-AUC')
    axes[1, 0].legend()
    
    for group in groups_with_data:
        data = df[df['group'] == group]['cv_best_roc_auc']
        color = COLORS.get(group, '#95a5a6')
        if len(data) > 1:
            sns.kdeplot(data, ax=axes[1, 1], label=group, color=color, fill=True, alpha=0.3)
    axes[1, 1].set_title('Densidad (KDE)')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / '01_overall_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 01_overall_comparison.png")


def plot_02_by_study(df: pd.DataFrame, output_dir: Path):
    """Comparación por estudio."""
    if len(df) == 0:
        print("  ⚠️  Sin datos para plot_02")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Obtener estudios presentes y sus colores
    studies = sorted(df['study'].unique())
    colors_study = []
    for s in studies:
        info = STUDY_INFO.get(s, {'group': 'Unknown'})
        colors_study.append(COLORS.get(info['group'], '#95a5a6'))
    
    sns.boxplot(data=df, x='study', y='cv_best_roc_auc', order=studies, ax=axes[0, 0], palette=colors_study)
    axes[0, 0].set_title('CV ROC-AUC por Estudio')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    means = df.groupby('study')['cv_best_roc_auc'].mean().reindex(studies)
    stds = df.groupby('study')['cv_best_roc_auc'].std().reindex(studies)
    axes[0, 1].bar(range(len(means)), means.values, yerr=stds.values, capsize=5, color=colors_study)
    axes[0, 1].set_xticks(range(len(means)))
    axes[0, 1].set_xticklabels(studies, rotation=45)
    axes[0, 1].set_title('Media ± Std por Estudio')
    axes[0, 1].set_ylabel('CV ROC-AUC')
    
    subj_counts = df.groupby('study')['subject'].nunique().reindex(studies)
    axes[1, 0].bar(range(len(subj_counts)), subj_counts.values, color=colors_study)
    axes[1, 0].set_xticks(range(len(subj_counts)))
    axes[1, 0].set_xticklabels(studies, rotation=45)
    axes[1, 0].set_title('Número de Sujetos')
    axes[1, 0].set_ylabel('Sujetos')
    
    sns.violinplot(data=df, x='study', y='cv_best_roc_auc', order=studies, ax=axes[1, 1], palette=colors_study)
    axes[1, 1].set_title('Distribución por Estudio')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / '02_by_study.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 02_by_study.png")


def plot_03_by_classifier(df: pd.DataFrame, output_dir: Path):
    """Rendimiento de clasificadores por grupo."""
    if len(df) == 0 or 'model' not in df.columns:
        print("  ⚠️  Sin datos para plot_03")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    groups_with_data = [g for g in ['Sanos', 'ALS'] if g in df['group'].unique()]
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='model', columns='group', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0, 0])
    axes[0, 0].set_title('Media CV ROC-AUC: Clasificador vs Grupo')
    
    pivot.plot(kind='bar', ax=axes[0, 1], color=[COLORS.get(c, '#95a5a6') for c in pivot.columns])
    axes[0, 1].set_title('Clasificadores por Grupo')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].set_ylabel('CV ROC-AUC')
    
    if 'ALS' in pivot.columns and 'Sanos' in pivot.columns:
        diff = pivot['ALS'] - pivot['Sanos']
        colors_diff = ['#e74c3c' if d < 0 else '#2ecc71' for d in diff.values]
        axes[1, 0].bar(range(len(diff)), diff.values, color=colors_diff)
        axes[1, 0].set_xticks(range(len(diff)))
        axes[1, 0].set_xticklabels(diff.index, rotation=45)
        axes[1, 0].axhline(y=0, color='black', linestyle='-')
        axes[1, 0].set_title('Diferencia (ALS - Sanos)')
        axes[1, 0].set_ylabel('Diferencia AUC')
    
    palette = {g: COLORS.get(g, '#95a5a6') for g in groups_with_data}
    sns.boxplot(data=df, x='model', y='cv_best_roc_auc', hue='group', ax=axes[1, 1], palette=palette)
    axes[1, 1].set_title('Distribución por Clasificador y Grupo')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / '03_by_classifier.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 03_by_classifier.png")


def plot_04_by_feature_extractor(df: pd.DataFrame, output_dir: Path):
    """Rendimiento por feature extractor y grupo."""
    if len(df) == 0:
        print("  ⚠️  Sin datos para plot_04")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='feature_extractor', columns='group', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0])
    axes[0].set_title('Feature Extractor vs Grupo')
    
    pivot.plot(kind='bar', ax=axes[1], color=[COLORS.get(c, '#95a5a6') for c in pivot.columns])
    axes[1].set_title('Feature Extractors por Grupo')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].set_ylabel('CV ROC-AUC')
    
    plt.tight_layout()
    plt.savefig(output_dir / '04_by_feature_extractor.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 04_by_feature_extractor.png")


def plot_05_by_task(df: pd.DataFrame, output_dir: Path):
    """Rendimiento por task y grupo."""
    if len(df) == 0:
        print("  ⚠️  Sin datos para plot_05")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    groups_with_data = [g for g in ['Sanos', 'ALS'] if g in df['group'].unique()]
    
    pivot = df.pivot_table(values='cv_best_roc_auc', index='task', columns='group', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0, 0])
    axes[0, 0].set_title('Task vs Grupo')
    
    pivot.plot(kind='bar', ax=axes[0, 1], color=[COLORS.get(c, '#95a5a6') for c in pivot.columns])
    axes[0, 1].set_title('Tasks por Grupo')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].set_ylabel('CV ROC-AUC')
    
    if 'ALS' in pivot.columns and 'Sanos' in pivot.columns:
        diff = (pivot['ALS'] - pivot['Sanos']).sort_values()
        colors_diff = ['#e74c3c' if d < 0 else '#2ecc71' for d in diff.values]
        axes[1, 0].barh(range(len(diff)), diff.values, color=colors_diff)
        axes[1, 0].set_yticks(range(len(diff)))
        axes[1, 0].set_yticklabels(diff.index)
        axes[1, 0].axvline(x=0, color='black')
        axes[1, 0].set_title('Diferencia (ALS - Sanos) por Task')
        axes[1, 0].set_xlabel('Diferencia AUC')
    
    palette = {g: COLORS.get(g, '#95a5a6') for g in groups_with_data}
    sns.boxplot(data=df, x='task', y='cv_best_roc_auc', hue='group', ax=axes[1, 1], palette=palette)
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].set_title('Distribución por Task y Grupo')
    
    plt.tight_layout()
    plt.savefig(output_dir / '05_by_task.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 05_by_task.png")


def plot_06_subject_analysis(df: pd.DataFrame, output_dir: Path):
    """Análisis por sujeto."""
    if len(df) == 0:
        print("  ⚠️  Sin datos para plot_06")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    groups_with_data = df['group'].unique().tolist()
    
    best_per_subj = df.loc[df.groupby('subject')['cv_best_roc_auc'].idxmax()].copy()
    best_per_subj = best_per_subj.sort_values('cv_best_roc_auc', ascending=False)
    subj_colors = [COLORS.get(g, '#95a5a6') for g in best_per_subj['group']]
    
    axes[0, 0].bar(range(len(best_per_subj)), best_per_subj['cv_best_roc_auc'].values, color=subj_colors)
    axes[0, 0].set_title('Mejor AUC por Sujeto')
    axes[0, 0].set_xlabel('Sujeto (ordenado)')
    axes[0, 0].set_ylabel('CV ROC-AUC')
    
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=COLORS.get(g, '#95a5a6'), label=g) for g in groups_with_data]
    axes[0, 0].legend(handles=legend_handles)
    
    subj_std = df.groupby(['subject', 'group'])['cv_best_roc_auc'].std().reset_index()
    palette = {g: COLORS.get(g, '#95a5a6') for g in groups_with_data}
    sns.boxplot(data=subj_std, x='group', y='cv_best_roc_auc', ax=axes[0, 1], palette=palette)
    axes[0, 1].set_title('Variabilidad intra-sujeto (Std)')
    axes[0, 1].set_ylabel('Std CV ROC-AUC')
    
    subj_range = df.groupby(['subject', 'group'])['cv_best_roc_auc'].agg(['min', 'max']).reset_index()
    subj_range['range'] = subj_range['max'] - subj_range['min']
    sns.boxplot(data=subj_range, x='group', y='range', ax=axes[1, 0], palette=palette)
    axes[1, 0].set_title('Rango intra-sujeto')
    axes[1, 0].set_ylabel('Rango (max - min)')
    
    for group in groups_with_data:
        data = best_per_subj[best_per_subj['group'] == group]['cv_best_roc_auc']
        color = COLORS.get(group, '#95a5a6')
        if len(data) > 1:
            sns.kdeplot(data, ax=axes[1, 1], label=group, color=color, fill=True, alpha=0.3)
    axes[1, 1].set_title('Distribución de mejores resultados')
    axes[1, 1].set_xlabel('CV ROC-AUC')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / '06_subject_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 06_subject_analysis.png")


def plot_07_cv_vs_test(df_test: pd.DataFrame, output_dir: Path):
    """CV vs Test por grupo."""
    if df_test is None or len(df_test) == 0:
        print("  ⚠️  Sin datos de test para plot_07")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    groups_with_data = df_test['group'].unique().tolist()
    
    for group in groups_with_data:
        data = df_test[df_test['group'] == group]
        color = COLORS.get(group, '#95a5a6')
        if len(data) > 0:
            axes[0].scatter(data['cv_auc'], data['test_auc'], alpha=0.6, s=50, label=group, color=color)
    
    if len(df_test) > 0:
        lims = [min(df_test['cv_auc'].min(), df_test['test_auc'].min()),
                max(df_test['cv_auc'].max(), df_test['test_auc'].max())]
        axes[0].plot(lims, lims, 'k--', label='Igualdad')
    axes[0].set_xlabel('CV AUC')
    axes[0].set_ylabel('Test AUC')
    axes[0].set_title('CV vs Test AUC')
    axes[0].legend()
    
    df_test = df_test.copy()
    df_test['diff'] = df_test['test_auc'] - df_test['cv_auc']
    palette = {g: COLORS.get(g, '#95a5a6') for g in groups_with_data}
    sns.boxplot(data=df_test, x='group', y='diff', ax=axes[1], palette=palette)
    axes[1].axhline(y=0, color='red', linestyle='--')
    axes[1].set_title('Generalización (Test - CV)')
    axes[1].set_ylabel('Test AUC - CV AUC')
    
    plt.tight_layout()
    plt.savefig(output_dir / '07_cv_vs_test.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 07_cv_vs_test.png")


def plot_08_heatmaps(df: pd.DataFrame, output_dir: Path):
    """Heatmaps comprehensivos."""
    if len(df) == 0:
        print("  ⚠️  Sin datos para plot_08")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    
    pivot1 = df.pivot_table(values='cv_best_roc_auc', index='study', columns='task', aggfunc='mean')
    if len(pivot1) > 0:
        sns.heatmap(pivot1, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[0])
        axes[0].set_title('Estudio vs Task')
    
    if 'model' in df.columns:
        pivot2 = df.pivot_table(values='cv_best_roc_auc', index='study', columns='model', aggfunc='mean')
        if len(pivot2) > 0:
            sns.heatmap(pivot2, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1])
            axes[1].set_title('Estudio vs Clasificador')
    
    plt.tight_layout()
    plt.savefig(output_dir / '08_heatmaps.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ 08_heatmaps.png")


def generate_statistical_tests(df: pd.DataFrame, output_dir: Path):
    """Tests estadísticos."""
    results = []
    
    if len(df) == 0:
        results.append("❌ No hay datos para análisis estadístico")
        with open(output_dir / 'statistical_tests.txt', 'w') as f:
            f.write('\n'.join(results))
        return
    
    groups = df['group'].unique()
    
    results.append("="*60)
    results.append("RESUMEN DE DATOS")
    results.append("="*60)
    results.append(f"Total registros: {len(df)}")
    results.append(f"Estudios: {df['study'].unique().tolist()}")
    results.append(f"Grupos: {groups.tolist()}")
    results.append(f"Sujetos: {df['subject'].nunique()}")
    
    if len(groups) < 2 or 'Sanos' not in groups or 'ALS' not in groups:
        results.append("\n⚠️ No hay datos de ambos grupos (Sanos y ALS) para comparar.")
        results.append("Verifica que STUDY_INFO esté configurado correctamente.")
        with open(output_dir / 'statistical_tests.txt', 'w') as f:
            f.write('\n'.join(results))
        print('\n'.join(results))
        return
    
    healthy = df[df['group'] == 'Sanos']['cv_best_roc_auc']
    als = df[df['group'] == 'ALS']['cv_best_roc_auc']
    
    results.append("\n" + "="*60)
    results.append("ESTADÍSTICAS DESCRIPTIVAS")
    results.append("="*60)
    results.append(f"\nSANOS (n={len(healthy)}): Media={healthy.mean():.4f}, Std={healthy.std():.4f}")
    results.append(f"ALS (n={len(als)}): Media={als.mean():.4f}, Std={als.std():.4f}")
    
    results.append("\n" + "="*60)
    results.append("TESTS ESTADÍSTICOS")
    results.append("="*60)
    
    stat, pval = stats.mannwhitneyu(healthy, als, alternative='two-sided')
    results.append(f"\nMann-Whitney U: U={stat:.4f}, p={pval:.6f} ({'SÍ' if pval < 0.05 else 'NO'} significativo)")
    
    stat, pval = stats.ttest_ind(healthy, als)
    results.append(f"T-test: t={stat:.4f}, p={pval:.6f} ({'SÍ' if pval < 0.05 else 'NO'} significativo)")
    
    pooled_std = np.sqrt((healthy.std()**2 + als.std()**2) / 2)
    if pooled_std > 0:
        cohens_d = (healthy.mean() - als.mean()) / pooled_std
        effect = "Insignificante" if abs(cohens_d) < 0.2 else "Pequeño" if abs(cohens_d) < 0.5 else "Mediano" if abs(cohens_d) < 0.8 else "Grande"
        results.append(f"\nCohen's d: {cohens_d:.4f} ({effect})")
    
    if 'model' in df.columns:
        results.append("\n" + "="*60)
        results.append("TESTS POR CLASIFICADOR")
        results.append("="*60)
        for model in df['model'].unique():
            h = df[(df['group'] == 'Sanos') & (df['model'] == model)]['cv_best_roc_auc']
            a = df[(df['group'] == 'ALS') & (df['model'] == model)]['cv_best_roc_auc']
            if len(h) > 0 and len(a) > 0:
                stat, pval = stats.mannwhitneyu(h, a, alternative='two-sided')
                results.append(f"{model}: Sanos={h.mean():.4f}, ALS={a.mean():.4f}, p={pval:.4f}")
    
    with open(output_dir / 'statistical_tests.txt', 'w') as f:
        f.write('\n'.join(results))
    print('\n'.join(results))


def main():
    parser = argparse.ArgumentParser(description="Comparativa ALS vs Sanos")
    parser.add_argument("--results-dirs", nargs='+', required=True,
                        help="Directorios con resultados")
    parser.add_argument("--output-dir", required=True,
                        help="Directorio de salida")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dirs = [Path(d) for d in args.results_dirs]
    
    print("="*60)
    print("COMPARATIVA: ALS vs SANOS")
    print("="*60)
    print(f"\nDirectorios de entrada: {[str(d) for d in results_dirs]}")
    print(f"Directorio de salida: {output_dir}")
    print(f"\nConfiguración de estudios (STUDY_INFO):")
    for study, info in STUDY_INFO.items():
        print(f"  {study}: {info['group']}")
    
    print("\n" + "-"*60)
    print("Cargando datos...")
    df_cv = load_cv_results(results_dirs)
    df_test = load_test_results(results_dirs)
    print(f"  Test: {len(df_test)} registros")
    
    if len(df_cv) > 0:
        df_cv.to_csv(output_dir / 'data_cv.csv', index=False)
    if len(df_test) > 0:
        df_test.to_csv(output_dir / 'data_test.csv', index=False)
    
    print("\n" + "-"*60)
    print("Generando visualizaciones...")
    plot_01_overall_comparison(df_cv, output_dir)
    plot_02_by_study(df_cv, output_dir)
    plot_03_by_classifier(df_cv, output_dir)
    plot_04_by_feature_extractor(df_cv, output_dir)
    plot_05_by_task(df_cv, output_dir)
    plot_06_subject_analysis(df_cv, output_dir)
    plot_07_cv_vs_test(df_test, output_dir)
    plot_08_heatmaps(df_cv, output_dir)
    
    print("\n" + "-"*60)
    print("Tests estadísticos...")
    generate_statistical_tests(df_cv, output_dir)
    
    print(f"\n{'='*60}")
    print(f"✓ Completado. Resultados en: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()