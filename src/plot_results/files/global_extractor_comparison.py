"""
Script para comparación general de extractores
Análisis global combinando todos los estudios
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

class GlobalExtractorComparison:
    def __init__(self, base_path='./outputs'):
        self.base_path = Path(base_path)
        self.df_all = None
        
    def load_all_results(self):
        """Carga todos los archivos CSV de resultados"""
        csv_files = list(self.base_path.rglob('*_results_cv.csv'))
        results = []
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                
                # Extraer metadatos del path
                parts = csv_file.parts
                study = None
                feature_extractor = None
                task = None
                
                for i, part in enumerate(parts):
                    if part.startswith('Study'):
                        study = part
                    if '_features' in part:
                        feature_extractor = part.replace('_features', '')
                    if i > 0 and parts[i-1].endswith('_features'):
                        task = part
                
                filename = csv_file.stem
                subject = filename.split('_')[1] if '_' in filename else None
                
                df['study'] = study
                df['feature_extractor'] = feature_extractor
                df['task_folder'] = task
                df['subject_id'] = subject
                
                results.append(df)
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
        
        if results:
            self.df_all = pd.concat(results, ignore_index=True)
            print(f"Loaded {len(csv_files)} files with {len(self.df_all)} records")
            return self.df_all
        else:
            print("No results loaded")
            return None
    
    def global_extractor_statistics(self):
        """Estadísticas globales de cada extractor (todos los estudios)"""
        if self.df_all is None:
            self.load_all_results()
        
        global_stats = self.df_all.groupby('feature_extractor').agg({
            'cv_best_roc_auc': ['mean', 'median', 'std', 'min', 'max', 'count'],
            'train_auc': ['mean', 'median', 'std']
        }).round(4)
        
        global_stats.columns = ['_'.join(col).strip() for col in global_stats.columns.values]
        global_stats = global_stats.reset_index()
        
        # Métricas adicionales
        global_stats['cv_auc_range'] = global_stats['cv_best_roc_auc_max'] - global_stats['cv_best_roc_auc_min']
        global_stats['cv_coef_variation'] = global_stats['cv_best_roc_auc_std'] / global_stats['cv_best_roc_auc_mean']
        
        # Ordenar por mean auc
        global_stats = global_stats.sort_values('cv_best_roc_auc_mean', ascending=False)
        global_stats['global_rank'] = range(1, len(global_stats) + 1)
        
        return global_stats
    
    def extractor_consistency_across_studies(self):
        """Analiza la consistencia de cada extractor a través de los estudios"""
        if self.df_all is None:
            self.load_all_results()
        
        consistency = []
        
        for fe in self.df_all['feature_extractor'].unique():
            fe_data = self.df_all[self.df_all['feature_extractor'] == fe]
            
            # Estadísticas por estudio
            study_stats = fe_data.groupby('study')['cv_best_roc_auc'].mean()
            
            consistency.append({
                'feature_extractor': fe,
                'n_studies': len(study_stats),
                'mean_auc_across_studies': study_stats.mean(),
                'std_auc_across_studies': study_stats.std(),
                'min_study_auc': study_stats.min(),
                'max_study_auc': study_stats.max(),
                'range_across_studies': study_stats.max() - study_stats.min(),
                'cv_across_studies': study_stats.std() / study_stats.mean() if study_stats.mean() > 0 else 0
            })
        
        return pd.DataFrame(consistency).sort_values('mean_auc_across_studies', ascending=False)
    
    def extractor_performance_distribution(self):
        """Analiza la distribución de rendimiento de cada extractor"""
        if self.df_all is None:
            self.load_all_results()
        
        distributions = []
        
        for fe in self.df_all['feature_extractor'].unique():
            auc_values = self.df_all[self.df_all['feature_extractor'] == fe]['cv_best_roc_auc']
            
            # Calcular percentiles
            percentiles = np.percentile(auc_values, [10, 25, 50, 75, 90])
            
            distributions.append({
                'feature_extractor': fe,
                'p10': percentiles[0],
                'p25': percentiles[1],
                'p50_median': percentiles[2],
                'p75': percentiles[3],
                'p90': percentiles[4],
                'iqr': percentiles[3] - percentiles[1],
                'mean': auc_values.mean(),
                'std': auc_values.std(),
                'skewness': auc_values.skew(),
                'kurtosis': auc_values.kurtosis()
            })
        
        return pd.DataFrame(distributions).sort_values('mean', ascending=False)
    
    def global_winner_analysis(self):
        """Análisis de qué extractor gana más frecuentemente a nivel global"""
        if self.df_all is None:
            self.load_all_results()
        
        winners = []
        
        # Para cada combinación única de estudio, sujeto, tarea y modelo
        for (study, subject, task, model), group in self.df_all.groupby(['study', 'subject_id', 'task', 'model']):
            # Encontrar el mejor extractor
            best_idx = group['cv_best_roc_auc'].idxmax()
            winner = group.loc[best_idx, 'feature_extractor']
            
            winners.append({
                'study': study,
                'subject': subject,
                'task': task,
                'model': model,
                'winner_extractor': winner,
                'best_auc': group.loc[best_idx, 'cv_best_roc_auc']
            })
        
        winners_df = pd.DataFrame(winners)
        
        # Contar victorias globales
        win_counts = winners_df['winner_extractor'].value_counts().reset_index()
        win_counts.columns = ['feature_extractor', 'n_wins']
        win_counts['win_percentage'] = (win_counts['n_wins'] / len(winners_df) * 100).round(2)
        
        return winners_df, win_counts
    
    def pairwise_global_comparison(self):
        """Comparación estadística pareada entre todos los extractores"""
        if self.df_all is None:
            self.load_all_results()
        
        extractors = self.df_all['feature_extractor'].unique()
        results = []
        
        for i, fe1 in enumerate(extractors):
            for fe2 in extractors[i+1:]:
                data1 = self.df_all[self.df_all['feature_extractor'] == fe1]['cv_best_roc_auc']
                data2 = self.df_all[self.df_all['feature_extractor'] == fe2]['cv_best_roc_auc']
                
                # Tests estadísticos
                if len(data1) > 1 and len(data2) > 1:
                    try:
                        # T-test
                        t_stat, p_ttest = stats.ttest_ind(data1, data2)
                        
                        # Mann-Whitney U
                        u_stat, p_mw = stats.mannwhitneyu(data1, data2, alternative='two-sided')
                        
                        # Cohen's d
                        pooled_std = np.sqrt(((len(data1)-1)*data1.std()**2 + (len(data2)-1)*data2.std()**2) / (len(data1)+len(data2)-2))
                        cohens_d = (data1.mean() - data2.mean()) / pooled_std if pooled_std > 0 else np.nan
                        
                        # Effect size interpretation
                        if abs(cohens_d) < 0.2:
                            effect_size = 'negligible'
                        elif abs(cohens_d) < 0.5:
                            effect_size = 'small'
                        elif abs(cohens_d) < 0.8:
                            effect_size = 'medium'
                        else:
                            effect_size = 'large'
                        
                    except Exception as e:
                        t_stat, p_ttest = np.nan, np.nan
                        u_stat, p_mw = np.nan, np.nan
                        cohens_d = np.nan
                        effect_size = 'unknown'
                else:
                    t_stat, p_ttest = np.nan, np.nan
                    u_stat, p_mw = np.nan, np.nan
                    cohens_d = np.nan
                    effect_size = 'unknown'
                
                results.append({
                    'extractor_1': fe1,
                    'extractor_2': fe2,
                    'mean_auc_1': data1.mean(),
                    'mean_auc_2': data2.mean(),
                    'median_auc_1': data1.median(),
                    'median_auc_2': data2.median(),
                    'diff_mean': data1.mean() - data2.mean(),
                    'diff_median': data1.median() - data2.median(),
                    'n_samples_1': len(data1),
                    'n_samples_2': len(data2),
                    't_statistic': t_stat,
                    'p_value_ttest': p_ttest,
                    'u_statistic': u_stat,
                    'p_value_mannwhitney': p_mw,
                    'cohens_d': cohens_d,
                    'effect_size': effect_size,
                    'significant_ttest_0.05': p_ttest < 0.05 if not np.isnan(p_ttest) else False,
                    'significant_ttest_0.01': p_ttest < 0.01 if not np.isnan(p_ttest) else False,
                    'significant_mw_0.05': p_mw < 0.05 if not np.isnan(p_mw) else False,
                })
        
        return pd.DataFrame(results).sort_values('diff_mean', ascending=False)
    
    def extractor_stability_analysis(self):
        """Analiza la estabilidad de cada extractor (qué tan confiable es)"""
        if self.df_all is None:
            self.load_all_results()
        
        stability = []
        
        for fe in self.df_all['feature_extractor'].unique():
            fe_data = self.df_all[self.df_all['feature_extractor'] == fe]['cv_best_roc_auc']
            
            # Calcular proporción de resultados "buenos" (>0.7, >0.8, >0.9)
            prop_above_70 = (fe_data > 0.7).sum() / len(fe_data) * 100
            prop_above_80 = (fe_data > 0.8).sum() / len(fe_data) * 100
            prop_above_90 = (fe_data > 0.9).sum() / len(fe_data) * 100
            
            stability.append({
                'feature_extractor': fe,
                'mean_auc': fe_data.mean(),
                'median_auc': fe_data.median(),
                'std_auc': fe_data.std(),
                'prop_above_0.7': prop_above_70,
                'prop_above_0.8': prop_above_80,
                'prop_above_0.9': prop_above_90,
                'min_auc': fe_data.min(),
                'max_auc': fe_data.max(),
                'n_samples': len(fe_data)
            })
        
        return pd.DataFrame(stability).sort_values('mean_auc', ascending=False)
    
    def generate_global_report(self, output_dir='./analysis_results'):
        """Genera reporte completo de comparación global"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("Generating global extractor comparison report...")
        
        # Cargar datos
        self.load_all_results()
        
        if self.df_all is None or len(self.df_all) == 0:
            print("No data to analyze")
            return
        
        # 1. Estadísticas globales
        print("\n=== Global Extractor Statistics ===")
        global_stats = self.global_extractor_statistics()
        print(global_stats[['feature_extractor', 'cv_best_roc_auc_mean', 'cv_best_roc_auc_median', 
                           'cv_best_roc_auc_std', 'global_rank']])
        global_stats.to_csv(output_dir / 'global_extractor_statistics.csv', index=False)
        
        # 2. Consistencia entre estudios
        print("\n=== Extractor Consistency Across Studies ===")
        consistency = self.extractor_consistency_across_studies()
        print(consistency)
        consistency.to_csv(output_dir / 'extractor_consistency_across_studies.csv', index=False)
        
        # 3. Distribución de rendimiento
        print("\n=== Extractor Performance Distribution ===")
        distribution = self.extractor_performance_distribution()
        print(distribution[['feature_extractor', 'mean', 'p50_median', 'p25', 'p75', 'iqr']])
        distribution.to_csv(output_dir / 'extractor_performance_distribution.csv', index=False)
        
        # 4. Análisis de ganadores
        print("\n=== Global Winner Analysis ===")
        winners_detail, win_counts = self.global_winner_analysis()
        print(win_counts)
        winners_detail.to_csv(output_dir / 'global_winners_detail.csv', index=False)
        win_counts.to_csv(output_dir / 'global_win_counts.csv', index=False)
        
        # 5. Comparación pareada
        print("\n=== Pairwise Global Comparison ===")
        pairwise = self.pairwise_global_comparison()
        print(f"Generated {len(pairwise)} pairwise comparisons")
        print(pairwise[['extractor_1', 'extractor_2', 'diff_mean', 'cohens_d', 
                       'effect_size', 'significant_ttest_0.05']].head(10))
        pairwise.to_csv(output_dir / 'global_pairwise_comparison.csv', index=False)
        
        # 6. Análisis de estabilidad
        print("\n=== Extractor Stability Analysis ===")
        stability = self.extractor_stability_analysis()
        print(stability)
        stability.to_csv(output_dir / 'extractor_stability_analysis.csv', index=False)
        
        print(f"\nAll reports saved to {output_dir}")
        
        return {
            'global_stats': global_stats,
            'consistency': consistency,
            'distribution': distribution,
            'winners': winners_detail,
            'win_counts': win_counts,
            'pairwise': pairwise,
            'stability': stability
        }


if __name__ == "__main__":
    analyzer = GlobalExtractorComparison(base_path='./outputs')
    results = analyzer.generate_global_report()
