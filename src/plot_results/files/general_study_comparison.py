"""
Script para comparar extractores a nivel general
Todos los sujetos, pero agrupados por estudio
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

class GeneralStudyComparison:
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
    
    def extractor_stats_by_study(self):
        """Estadísticas generales de extractores por estudio (todos los sujetos)"""
        if self.df_all is None:
            self.load_all_results()
        
        stats_df = self.df_all.groupby(['study', 'feature_extractor']).agg({
            'cv_best_roc_auc': ['mean', 'median', 'std', 'min', 'max', 'count'],
            'train_auc': ['mean', 'median', 'std']
        }).round(4)
        
        stats_df.columns = ['_'.join(col).strip() for col in stats_df.columns.values]
        stats_df = stats_df.reset_index()
        
        # Calcular rango y coeficiente de variación
        stats_df['cv_auc_range'] = stats_df['cv_best_roc_auc_max'] - stats_df['cv_best_roc_auc_min']
        stats_df['cv_coef_variation'] = stats_df['cv_best_roc_auc_std'] / stats_df['cv_best_roc_auc_mean']
        
        return stats_df
    
    def extractor_ranking_by_study(self):
        """Ranking de extractores por estudio"""
        stats = self.extractor_stats_by_study()
        
        rankings = []
        
        for study in stats['study'].unique():
            study_data = stats[stats['study'] == study].copy()
            study_data = study_data.sort_values('cv_best_roc_auc_mean', ascending=False)
            study_data['rank'] = range(1, len(study_data) + 1)
            rankings.append(study_data)
        
        return pd.concat(rankings, ignore_index=True)
    
    def extractor_winner_counts_by_study(self):
        """Cuenta cuántas veces cada extractor es el mejor para cada combinación sujeto-tarea"""
        if self.df_all is None:
            self.load_all_results()
        
        winners = []
        
        # Para cada combinación de estudio, sujeto y tarea
        for (study, subject, task), group in self.df_all.groupby(['study', 'subject_id', 'task']):
            # Para cada extractor, obtener su mejor AUC
            fe_best = group.groupby('feature_extractor')['cv_best_roc_auc'].max()
            
            # El ganador es el extractor con el mayor AUC
            best_fe = fe_best.idxmax()
            best_auc = fe_best.max()
            
            winners.append({
                'study': study,
                'subject': subject,
                'task': task,
                'winner_extractor': best_fe,
                'best_auc': best_auc
            })
        
        winners_df = pd.DataFrame(winners)
        
        # Contar victorias por estudio y extractor
        win_counts = winners_df.groupby(['study', 'winner_extractor']).size().reset_index(name='n_wins')
        
        # Calcular porcentaje de victorias
        total_by_study = winners_df.groupby('study').size().reset_index(name='total')
        win_counts = win_counts.merge(total_by_study, on='study')
        win_counts['win_percentage'] = (win_counts['n_wins'] / win_counts['total'] * 100).round(2)
        
        return winners_df, win_counts
    
    def extractor_performance_by_task(self):
        """Analiza el rendimiento de extractores por tipo de tarea"""
        if self.df_all is None:
            self.load_all_results()
        
        task_stats = self.df_all.groupby(['study', 'task', 'feature_extractor']).agg({
            'cv_best_roc_auc': ['mean', 'std', 'count']
        }).round(4)
        
        task_stats.columns = ['mean_auc', 'std_auc', 'n_samples']
        task_stats = task_stats.reset_index()
        
        return task_stats
    
    def extractor_statistical_comparison(self):
        """Comparación estadística entre extractores por estudio"""
        if self.df_all is None:
            self.load_all_results()
        
        results = []
        
        for study in self.df_all['study'].unique():
            study_data = self.df_all[self.df_all['study'] == study]
            extractors = study_data['feature_extractor'].unique()
            
            # Comparar cada par de extractores
            for i, fe1 in enumerate(extractors):
                for fe2 in extractors[i+1:]:
                    data1 = study_data[study_data['feature_extractor'] == fe1]['cv_best_roc_auc']
                    data2 = study_data[study_data['feature_extractor'] == fe2]['cv_best_roc_auc']
                    
                    # T-test
                    if len(data1) > 1 and len(data2) > 1:
                        try:
                            t_stat, p_value = stats.ttest_ind(data1, data2)
                            # Mann-Whitney U test (no paramétrico)
                            u_stat, p_value_mw = stats.mannwhitneyu(data1, data2, alternative='two-sided')
                        except:
                            t_stat, p_value = np.nan, np.nan
                            u_stat, p_value_mw = np.nan, np.nan
                    else:
                        t_stat, p_value = np.nan, np.nan
                        u_stat, p_value_mw = np.nan, np.nan
                    
                    # Calcular tamaño del efecto (Cohen's d)
                    if len(data1) > 0 and len(data2) > 0:
                        pooled_std = np.sqrt(((len(data1)-1)*data1.std()**2 + (len(data2)-1)*data2.std()**2) / (len(data1)+len(data2)-2))
                        cohens_d = (data1.mean() - data2.mean()) / pooled_std if pooled_std > 0 else np.nan
                    else:
                        cohens_d = np.nan
                    
                    results.append({
                        'study': study,
                        'extractor_1': fe1,
                        'extractor_2': fe2,
                        'mean_auc_1': data1.mean(),
                        'mean_auc_2': data2.mean(),
                        'diff_mean': data1.mean() - data2.mean(),
                        'n_samples_1': len(data1),
                        'n_samples_2': len(data2),
                        't_statistic': t_stat,
                        'p_value_ttest': p_value,
                        'u_statistic': u_stat,
                        'p_value_mannwhitney': p_value_mw,
                        'cohens_d': cohens_d,
                        'significant_ttest': p_value < 0.05 if not np.isnan(p_value) else False,
                        'significant_mw': p_value_mw < 0.05 if not np.isnan(p_value_mw) else False
                    })
        
        return pd.DataFrame(results)
    
    def best_extractor_per_study(self):
        """Resume el mejor extractor para cada estudio"""
        stats = self.extractor_stats_by_study()
        
        best_per_study = []
        
        for study in stats['study'].unique():
            study_data = stats[stats['study'] == study]
            best = study_data.loc[study_data['cv_best_roc_auc_mean'].idxmax()]
            
            best_per_study.append({
                'study': study,
                'best_extractor': best['feature_extractor'],
                'mean_auc': best['cv_best_roc_auc_mean'],
                'median_auc': best['cv_best_roc_auc_median'],
                'std_auc': best['cv_best_roc_auc_std'],
                'n_samples': best['cv_best_roc_auc_count'],
                'cv_coef': best['cv_coef_variation']
            })
        
        return pd.DataFrame(best_per_study)
    
    def generate_study_comparison_report(self, output_dir='./analysis_results'):
        """Genera reporte completo de comparación por estudio"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("Generating general study comparison report...")
        
        # Cargar datos
        self.load_all_results()
        
        if self.df_all is None or len(self.df_all) == 0:
            print("No data to analyze")
            return
        
        # 1. Estadísticas generales por estudio
        print("\n=== Extractor Statistics by Study (All Subjects) ===")
        stats = self.extractor_stats_by_study()
        print(stats)
        stats.to_csv(output_dir / 'extractor_stats_by_study_all_subjects.csv', index=False)
        
        # 2. Rankings
        print("\n=== Extractor Rankings by Study ===")
        rankings = self.extractor_ranking_by_study()
        print(rankings[['study', 'feature_extractor', 'cv_best_roc_auc_mean', 'rank']].head(20))
        rankings.to_csv(output_dir / 'extractor_rankings_by_study.csv', index=False)
        
        # 3. Conteo de victorias
        print("\n=== Extractor Win Counts by Study ===")
        winners_detail, win_counts = self.extractor_winner_counts_by_study()
        print(win_counts)
        winners_detail.to_csv(output_dir / 'extractor_winners_detail.csv', index=False)
        win_counts.to_csv(output_dir / 'extractor_win_counts_by_study.csv', index=False)
        
        # 4. Rendimiento por tarea
        print("\n=== Extractor Performance by Task ===")
        task_perf = self.extractor_performance_by_task()
        print(task_perf.head(20))
        task_perf.to_csv(output_dir / 'extractor_performance_by_task.csv', index=False)
        
        # 5. Comparación estadística
        print("\n=== Statistical Comparison between Extractors ===")
        stat_comp = self.extractor_statistical_comparison()
        print(f"Generated {len(stat_comp)} statistical comparisons")
        stat_comp.to_csv(output_dir / 'extractor_statistical_comparison.csv', index=False)
        
        # 6. Mejor extractor por estudio
        print("\n=== Best Extractor per Study ===")
        best = self.best_extractor_per_study()
        print(best)
        best.to_csv(output_dir / 'best_extractor_per_study_summary.csv', index=False)
        
        print(f"\nAll reports saved to {output_dir}")
        
        return {
            'stats': stats,
            'rankings': rankings,
            'winners': winners_detail,
            'win_counts': win_counts,
            'task_performance': task_perf,
            'statistical_comparison': stat_comp,
            'best_summary': best
        }


if __name__ == "__main__":
    analyzer = GeneralStudyComparison(base_path='./outputs')
    results = analyzer.generate_study_comparison_report()
