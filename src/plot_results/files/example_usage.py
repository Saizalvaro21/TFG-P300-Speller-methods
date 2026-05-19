"""
Script de ejemplo para ejecutar análisis específicos
Muestra cómo usar cada analizador de forma individual
"""

# Ejemplo 1: Analizar solo clasificadores y extractores
from comparison_classifiers_extractors import ClassifierExtractorComparison

print("=== EJEMPLO 1: Análisis de Clasificadores y Extractores ===")
analyzer = ClassifierExtractorComparison(base_path='./outputs')
results = analyzer.generate_summary_report(output_dir='./analysis_results')

# Acceder a resultados específicos
if results:
    print("\n--- Mejores 5 Combinaciones ---")
    print(results['best_combinations'].head(5))
    
    print("\n--- Ganadores por Sujeto (primeros 10) ---")
    print(results['winner_counts'].head(10))


# Ejemplo 2: Analizar solo comparación intra-sujeto
from intra_subject_comparison import IntraSubjectComparison

print("\n\n=== EJEMPLO 2: Análisis Intra-Sujeto ===")
analyzer2 = IntraSubjectComparison(base_path='./outputs')
results2 = analyzer2.generate_intra_subject_report(output_dir='./analysis_results')

if results2:
    print("\n--- Mejores Extractores por Sujeto ---")
    print(results2['best_summary'])


# Ejemplo 3: Analizar solo comparación por estudio
from general_study_comparison import GeneralStudyComparison

print("\n\n=== EJEMPLO 3: Análisis por Estudio ===")
analyzer3 = GeneralStudyComparison(base_path='./outputs')
results3 = analyzer3.generate_study_comparison_report(output_dir='./analysis_results')

if results3:
    print("\n--- Rankings de Extractores ---")
    print(results3['rankings'][['study', 'feature_extractor', 'cv_best_roc_auc_mean', 'rank']].head(10))


# Ejemplo 4: Analizar solo comparación global
from global_extractor_comparison import GlobalExtractorComparison

print("\n\n=== EJEMPLO 4: Análisis Global ===")
analyzer4 = GlobalExtractorComparison(base_path='./outputs')
results4 = analyzer4.generate_global_report(output_dir='./analysis_results')

if results4:
    print("\n--- Estadísticas Globales de Extractores ---")
    print(results4['global_stats'][['feature_extractor', 'cv_best_roc_auc_mean', 
                                     'cv_best_roc_auc_std', 'global_rank']])
    
    print("\n--- Análisis de Estabilidad ---")
    print(results4['stability'][['feature_extractor', 'mean_auc', 
                                 'prop_above_0.8', 'prop_above_0.9']])


# Ejemplo 5: Uso programático para decisiones
print("\n\n=== EJEMPLO 5: Uso Programático ===")

# Cargar resultados si ya existen
import pandas as pd
from pathlib import Path

results_dir = Path('./analysis_results')

if (results_dir / 'global_extractor_statistics.csv').exists():
    global_stats = pd.read_csv(results_dir / 'global_extractor_statistics.csv')
    
    # Obtener el mejor extractor global
    best_extractor = global_stats.iloc[0]
    print(f"\n🏆 Mejor Extractor Global: {best_extractor['feature_extractor']}")
    print(f"   - Mean AUC: {best_extractor['cv_best_roc_auc_mean']:.4f}")
    print(f"   - Std AUC: {best_extractor['cv_best_roc_auc_std']:.4f}")
    print(f"   - N samples: {best_extractor['cv_best_roc_auc_count']:.0f}")
    
    # Obtener los top 3
    print("\n📊 Top 3 Extractores:")
    for i, row in global_stats.head(3).iterrows():
        print(f"   {int(row['global_rank'])}. {row['feature_extractor']}: "
              f"{row['cv_best_roc_auc_mean']:.4f} ± {row['cv_best_roc_auc_std']:.4f}")

if (results_dir / 'best_combinations.csv').exists():
    best_combos = pd.read_csv(results_dir / 'best_combinations.csv')
    
    print("\n🎯 Mejores Combinaciones (Clasificador + Extractor):")
    for i, row in best_combos.head(5).iterrows():
        print(f"   {i+1}. {row['model']} + {row['feature_extractor']}: "
              f"{row['mean_auc']:.4f} ({row['study']})")


# Ejemplo 6: Filtrar por estudio específico
print("\n\n=== EJEMPLO 6: Análisis para Estudio Específico ===")

if (results_dir / 'extractor_stats_by_study_all_subjects.csv').exists():
    study_stats = pd.read_csv(results_dir / 'extractor_stats_by_study_all_subjects.csv')
    
    # Filtrar por estudio
    specific_study = 'StudyA'  # Cambiar según tu estudio
    
    if specific_study in study_stats['study'].values:
        study_data = study_stats[study_stats['study'] == specific_study].sort_values(
            'cv_best_roc_auc_mean', ascending=False
        )
        
        print(f"\n📈 Resultados para {specific_study}:")
        for i, row in study_data.iterrows():
            print(f"   - {row['feature_extractor']}: "
                  f"{row['cv_best_roc_auc_mean']:.4f} ± {row['cv_best_roc_auc_std']:.4f}")


print("\n\n✅ Análisis de ejemplo completado!")
print("Los resultados detallados están en: ./analysis_results/")
