"""
Script para comparar clasificadores y feature extractors
Analiza el rendimiento promedio y cuenta ganadores por diferentes dimensiones
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

class ClassifierExtractorComparison:
    def __init__(self, base_path='./outputs'):
        self.base_path = Path(base_path)
        self.results = []
        
    def load_all_results(self):
        """Carga todos los archivos CSV de resultados"""
        csv_files = list(self.base_path.rglob('*_results_cv.csv'))
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                
                # Extraer metadatos del path
                parts = csv_file.parts
                study = None
                feature_extractor = None
                task = None
                subject = None
                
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
                
                # Añadir metadatos al dataframe
                df['study'] = study
                df['feature_extractor'] = feature_extractor
                df['task_folder'] = task
                df['subject_id'] = subject
                df['file_path'] = str(csv_file)
                
                self.results.append(df)
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
        
        if self.results:
            self.df_all = pd.concat(self.results, ignore_index=True)
            print(f"Loaded {len(csv_files)} files with {len(self.df_all)} records")
            return self.df_all
        else:
            print("No results loaded")
            return None
    
    def classifier_stats_by_study(self):
        """Estadísticas de clasificadores promediadas por estudio"""
        if self.df_all is None or len(self.df_all) == 0:
            return None
        
        stats = self.df_all.groupby(['study', 'model']).agg({
            'cv_best_roc_auc': ['mean', 'std', 'count'],
            'train_auc': ['mean', 'std']
        }).round(4)
        
        stats.columns = ['_'.join(col).strip() for col in stats.columns.values]
        return stats.reset_index()
    
    def count_winners_by_subject(self):
        """Cuenta qué clasificador gana más veces por sujeto"""
        if self.df_all is None or len(self.df_all) == 0:
            return None
        
        # Para cada combinación de estudio, sujeto, task y feature_extractor
        # encuentra el mejor clasificador
        winners = []
        
        grouped = self.df_all.groupby(['study', 'subject_id', 'task', 'feature_extractor'])
        
        for name, group in grouped:
            best_idx = group['cv_best_roc_auc'].idxmax()
            winner = group.loc[best_idx, 'model']
            
            winners.append({
                'study': name[0],
                'subject': name[1],
                'task': name[2],
                'feature_extractor': name[3],
                'winner_model': winner,
                'best_auc': group.loc[best_idx, 'cv_best_roc_auc']
            })
        
        df_winners = pd.DataFrame(winners)
        
        # Contar victorias por clasificador y sujeto
        winner_counts = df_winners.groupby(['study', 'subject', 'winner_model']).size().reset_index(name='wins')
        
        return df_winners, winner_counts
    
    def feature_extractor_stats_by_study(self):
        """Estadísticas de feature extractors por estudio"""
        if self.df_all is None or len(self.df_all) == 0:
            return None
        
        stats = self.df_all.groupby(['study', 'feature_extractor']).agg({
            'cv_best_roc_auc': ['mean', 'std', 'count'],
            'train_auc': ['mean', 'std']
        }).round(4)
        
        stats.columns = ['_'.join(col).strip() for col in stats.columns.values]
        return stats.reset_index()
    
    def best_combination_per_study(self):
        """Encuentra la mejor combinación de clasificador + feature extractor por estudio"""
        if self.df_all is None or len(self.df_all) == 0:
            return None
        
        results = []
        
        for study in self.df_all['study'].unique():
            study_data = self.df_all[self.df_all['study'] == study]
            
            # Agrupar por modelo y feature extractor
            combo_stats = study_data.groupby(['model', 'feature_extractor']).agg({
                'cv_best_roc_auc': ['mean', 'std', 'count']
            }).round(4)
            
            combo_stats.columns = ['mean_auc', 'std_auc', 'count']
            combo_stats = combo_stats.reset_index()
            combo_stats['study'] = study
            
            results.append(combo_stats)
        
        return pd.concat(results, ignore_index=True).sort_values('mean_auc', ascending=False)
    
    def generate_summary_report(self, output_dir='./analysis_results'):
        """Genera un reporte completo con todas las estadísticas"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("Generating comprehensive summary report...")
        
        # 1. Cargar datos
        self.load_all_results()
        
        if self.df_all is None or len(self.df_all) == 0:
            print("No data to analyze")
            return
        
        # 2. Estadísticas de clasificadores por estudio
        print("\n=== Classifier Statistics by Study ===")
        clf_stats = self.classifier_stats_by_study()
        print(clf_stats)
        clf_stats.to_csv(output_dir / 'classifier_stats_by_study.csv', index=False)
        
        # 3. Ganadores por sujeto
        print("\n=== Winners by Subject ===")
        winners_df, winner_counts = self.count_winners_by_subject()
        print(winner_counts.head(20))
        winners_df.to_csv(output_dir / 'winners_detail.csv', index=False)
        winner_counts.to_csv(output_dir / 'winner_counts_by_subject.csv', index=False)
        
        # 4. Estadísticas de feature extractors
        print("\n=== Feature Extractor Statistics by Study ===")
        fe_stats = self.feature_extractor_stats_by_study()
        print(fe_stats)
        fe_stats.to_csv(output_dir / 'feature_extractor_stats_by_study.csv', index=False)
        
        # 5. Mejores combinaciones
        print("\n=== Best Combinations (Classifier + Feature Extractor) ===")
        best_combos = self.best_combination_per_study()
        print(best_combos.head(10))
        best_combos.to_csv(output_dir / 'best_combinations.csv', index=False)
        
        print(f"\nAll reports saved to {output_dir}")
        
        return {
            'classifier_stats': clf_stats,
            'winners': winners_df,
            'winner_counts': winner_counts,
            'fe_stats': fe_stats,
            'best_combinations': best_combos
        }


if __name__ == "__main__":
    # Usar el script
    analyzer = ClassifierExtractorComparison(base_path='./outputs')
    results = analyzer.generate_summary_report()
