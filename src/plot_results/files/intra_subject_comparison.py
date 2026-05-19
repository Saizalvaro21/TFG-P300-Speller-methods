"""
Script para comparar extractores de características dentro de cada sujeto
Análisis intra-sujeto: cómo se comparan los extractores para el mismo sujeto
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

class IntraSubjectComparison:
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
                
                # Extraer subject del nombre del archivo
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
    
    def compare_extractors_per_subject(self):
        """Compara extractores para cada sujeto individual"""
        if self.df_all is None:
            self.load_all_results()
        
        results = []
        
        # Para cada combinación de estudio, sujeto y tarea
        for (study, subject, task), group in self.df_all.groupby(['study', 'subject_id', 'task']):
            # Obtener el mejor AUC de cada feature extractor (promediando clasificadores)
            fe_comparison = group.groupby('feature_extractor').agg({
                'cv_best_roc_auc': ['mean', 'max', 'std', 'count']
            })
            
            fe_comparison.columns = ['mean_auc', 'max_auc', 'std_auc', 'n_models']
            fe_comparison = fe_comparison.reset_index()
            
            # Identificar el mejor extractor
            best_fe = fe_comparison.loc[fe_comparison['mean_auc'].idxmax(), 'feature_extractor']
            
            for _, row in fe_comparison.iterrows():
                results.append({
                    'study': study,
                    'subject': subject,
                    'task': task,
                    'feature_extractor': row['feature_extractor'],
                    'mean_auc': row['mean_auc'],
                    'max_auc': row['max_auc'],
                    'std_auc': row['std_auc'],
                    'n_models': row['n_models'],
                    'is_best': row['feature_extractor'] == best_fe
                })
        
        return pd.DataFrame(results)
    
    def extractor_ranking_per_subject(self):
        """Genera un ranking de extractores para cada sujeto"""
        comparison = self.compare_extractors_per_subject()
        
        rankings = []
        
        for (study, subject, task), group in comparison.groupby(['study', 'subject', 'task']):
            # Ordenar por mean_auc
            sorted_group = group.sort_values('mean_auc', ascending=False).reset_index(drop=True)
            sorted_group['rank'] = range(1, len(sorted_group) + 1)
            
            rankings.append(sorted_group)
        
        return pd.concat(rankings, ignore_index=True)
    
    def extractor_consistency_per_subject(self):
        """Analiza qué tan consistente es cada extractor dentro de un sujeto"""
        if self.df_all is None:
            self.load_all_results()
        
        results = []
        
        for (study, subject, fe), group in self.df_all.groupby(['study', 'subject_id', 'feature_extractor']):
            # Calcular estadísticas de consistencia
            auc_values = group['cv_best_roc_auc'].values
            
            results.append({
                'study': study,
                'subject': subject,
                'feature_extractor': fe,
                'mean_auc': np.mean(auc_values),
                'median_auc': np.median(auc_values),
                'std_auc': np.std(auc_values),
                'min_auc': np.min(auc_values),
                'max_auc': np.max(auc_values),
                'range_auc': np.max(auc_values) - np.min(auc_values),
                'cv_auc': np.std(auc_values) / np.mean(auc_values) if np.mean(auc_values) > 0 else 0,
                'n_samples': len(auc_values)
            })
        
        return pd.DataFrame(results)
    
    def best_extractor_per_subject_summary(self):
        """Resume qué extractor es mejor para cada sujeto"""
        consistency = self.extractor_consistency_per_subject()
        
        best_per_subject = []
        
        for (study, subject), group in consistency.groupby(['study', 'subject']):
            # Ordenar por mean_auc
            sorted_group = group.sort_values('mean_auc', ascending=False)
            
            best = sorted_group.iloc[0]
            
            best_per_subject.append({
                'study': study,
                'subject': subject,
                'best_extractor': best['feature_extractor'],
                'best_mean_auc': best['mean_auc'],
                'best_std_auc': best['std_auc'],
                'n_extractors_tested': len(group)
            })
        
        return pd.DataFrame(best_per_subject)
    
    def pairwise_extractor_comparison(self):
        """Compara pares de extractores dentro de cada sujeto"""
        if self.df_all is None:
            self.load_all_results()
        
        results = []
        
        for (study, subject), group in self.df_all.groupby(['study', 'subject_id']):
            extractors = group['feature_extractor'].unique()
            
            # Comparar cada par de extractores
            for i, fe1 in enumerate(extractors):
                for fe2 in extractors[i+1:]:
                    data1 = group[group['feature_extractor'] == fe1]['cv_best_roc_auc']
                    data2 = group[group['feature_extractor'] == fe2]['cv_best_roc_auc']
                    
                    # Test estadístico (t-test pareado si es posible)
                    if len(data1) > 1 and len(data2) > 1:
                        try:
                            t_stat, p_value = stats.ttest_ind(data1, data2)
                        except:
                            t_stat, p_value = np.nan, np.nan
                    else:
                        t_stat, p_value = np.nan, np.nan
                    
                    results.append({
                        'study': study,
                        'subject': subject,
                        'extractor_1': fe1,
                        'extractor_2': fe2,
                        'mean_auc_1': data1.mean(),
                        'mean_auc_2': data2.mean(),
                        'diff_mean': data1.mean() - data2.mean(),
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'significant': p_value < 0.05 if not np.isnan(p_value) else False
                    })
        
        return pd.DataFrame(results)
    
    def generate_intra_subject_report(self, output_dir='./analysis_results'):
        """Genera reporte completo de comparación intra-sujeto"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("Generating intra-subject comparison report...")
        
        # Cargar datos
        self.load_all_results()
        
        if self.df_all is None or len(self.df_all) == 0:
            print("No data to analyze")
            return
        
        # 1. Comparación general por sujeto
        print("\n=== Extractor Comparison per Subject ===")
        comparison = self.compare_extractors_per_subject()
        print(comparison.head(20))
        comparison.to_csv(output_dir / 'intra_subject_extractor_comparison.csv', index=False)
        
        # 2. Rankings
        print("\n=== Extractor Rankings per Subject ===")
        rankings = self.extractor_ranking_per_subject()
        print(rankings.head(20))
        rankings.to_csv(output_dir / 'intra_subject_rankings.csv', index=False)
        
        # 3. Consistencia
        print("\n=== Extractor Consistency per Subject ===")
        consistency = self.extractor_consistency_per_subject()
        print(consistency.head(20))
        consistency.to_csv(output_dir / 'intra_subject_consistency.csv', index=False)
        
        # 4. Mejor extractor por sujeto
        print("\n=== Best Extractor per Subject ===")
        best_summary = self.best_extractor_per_subject_summary()
        print(best_summary)
        best_summary.to_csv(output_dir / 'best_extractor_per_subject.csv', index=False)
        
        # 5. Comparación pareada
        print("\n=== Pairwise Extractor Comparisons ===")
        pairwise = self.pairwise_extractor_comparison()
        print(f"Generated {len(pairwise)} pairwise comparisons")
        pairwise.to_csv(output_dir / 'pairwise_extractor_comparison.csv', index=False)
        
        print(f"\nAll reports saved to {output_dir}")
        
        return {
            'comparison': comparison,
            'rankings': rankings,
            'consistency': consistency,
            'best_summary': best_summary,
            'pairwise': pairwise
        }


if __name__ == "__main__":
    analyzer = IntraSubjectComparison(base_path='./outputs')
    results = analyzer.generate_intra_subject_report()
