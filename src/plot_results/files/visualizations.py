"""
Script para generar visualizaciones de los resultados de análisis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class ResultsVisualizer:
    def __init__(self, analysis_dir='./analysis_results'):
        self.analysis_dir = Path(analysis_dir)
        self.output_dir = self.analysis_dir / 'plots'
        self.output_dir.mkdir(exist_ok=True)
        
        # Configurar estilo de gráficos
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        plt.rcParams['font.size'] = 10
        
    def load_results(self, filename):
        """Carga un archivo de resultados"""
        filepath = self.analysis_dir / filename
        if filepath.exists():
            return pd.read_csv(filepath)
        else:
            print(f"Warning: {filename} not found")
            return None
    
    def plot_classifier_performance_by_study(self):
        """Gráfico de rendimiento de clasificadores por estudio"""
        df = self.load_results('classifier_stats_by_study.csv')
        if df is None:
            return
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Preparar datos
        x = np.arange(len(df))
        width = 0.35
        
        studies = df['study'].unique()
        colors = sns.color_palette("husl", len(studies))
        
        for i, study in enumerate(studies):
            study_data = df[df['study'] == study]
            ax.bar(x[df['study'] == study], 
                   study_data['cv_best_roc_auc_mean'], 
                   width, 
                   label=study,
                   color=colors[i],
                   alpha=0.8)
        
        ax.set_ylabel('Mean ROC AUC')
        ax.set_title('Classifier Performance by Study')
        ax.set_xticks(x)
        ax.set_xticklabels(df['model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'classifier_performance_by_study.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved: classifier_performance_by_study.png")
    
    def plot_extractor_rankings(self):
        """Gráfico de rankings de extractores"""
        df = self.load_results('extractor_rankings_by_study.csv')
        if df is None:
            return
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        studies = df['study'].unique()
        extractors = df['feature_extractor'].unique()
        
        # Crear heatmap de rankings
        pivot_data = df.pivot(index='feature_extractor', 
                              columns='study', 
                              values='rank')
        
        sns.heatmap(pivot_data, annot=True, fmt='.0f', cmap='RdYlGn_r', 
                   ax=ax, cbar_kws={'label': 'Rank'})
        ax.set_title('Feature Extractor Rankings by Study (1 = Best)')
        ax.set_xlabel('Study')
        ax.set_ylabel('Feature Extractor')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'extractor_rankings_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved: extractor_rankings_heatmap.png")
    
    def plot_extractor_performance_comparison(self):
        """Comparación de rendimiento de extractores"""
        df = self.load_results('extractor_stats_by_study_all_subjects.csv')
        if df is None:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Gráfico 1: Barras de mean AUC
        for study in df['study'].unique():
            study_data = df[df['study'] == study].sort_values('cv_best_roc_auc_mean', ascending=False)
            axes[0].barh(study_data['feature_extractor'], 
                        study_data['cv_best_roc_auc_mean'],
                        alpha=0.7,
                        label=study)
        
        axes[0].set_xlabel('Mean ROC AUC')
        axes[0].set_ylabel('Feature Extractor')
        axes[0].set_title('Mean AUC by Feature Extractor and Study')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Gráfico 2: Boxplot de distribuciones
        study_colors = {study: color for study, color in 
                       zip(df['study'].unique(), sns.color_palette("husl", len(df['study'].unique())))}
        
        for study in df['study'].unique():
            study_data = df[df['study'] == study]
            positions = range(len(study_data))
            
            # Crear datos para boxplot
            for i, (_, row) in enumerate(study_data.iterrows()):
                mean = row['cv_best_roc_auc_mean']
                std = row['cv_best_roc_auc_std']
                
                # Simular distribución normal
                data = np.random.normal(mean, std, 100)
                
                bp = axes[1].boxplot([data], positions=[i], widths=0.6,
                                    patch_artist=True,
                                    boxprops=dict(facecolor=study_colors[study], alpha=0.5))
        
        axes[1].set_xlabel('Feature Extractor')
        axes[1].set_ylabel('ROC AUC')
        axes[1].set_title('AUC Distribution by Feature Extractor')
        axes[1].set_xticks(range(len(df['feature_extractor'].unique())))
        axes[1].set_xticklabels(df['feature_extractor'].unique(), rotation=45, ha='right')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'extractor_performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved: extractor_performance_comparison.png")
    
    def plot_win_counts(self):
        """Gráfico de conteo de victorias"""
        df = self.load_results('extractor_win_counts_by_study.csv')
        if df is None:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Gráfico 1: Barras apiladas de victorias
        pivot_data = df.pivot(index='winner_extractor', 
                             columns='study', 
                             values='n_wins').fillna(0)
        
        pivot_data.plot(kind='bar', stacked=True, ax=axes[0], 
                       color=sns.color_palette("husl", len(pivot_data.columns)))
        axes[0].set_title('Number of Wins by Feature Extractor and Study')
        axes[0].set_xlabel('Feature Extractor')
        axes[0].set_ylabel('Number of Wins')
        axes[0].legend(title='Study')
        axes[0].grid(True, alpha=0.3)
        plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Gráfico 2: Porcentaje de victorias
        for study in df['study'].unique():
            study_data = df[df['study'] == study].sort_values('win_percentage', ascending=True)
            axes[1].barh(study_data['winner_extractor'], 
                        study_data['win_percentage'],
                        alpha=0.7,
                        label=study)
        
        axes[1].set_xlabel('Win Percentage (%)')
        axes[1].set_ylabel('Feature Extractor')
        axes[1].set_title('Win Percentage by Feature Extractor and Study')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'win_counts_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved: win_counts_analysis.png")
    
    def plot_global_statistics(self):
        """Gráficos de estadísticas globales"""
        df = self.load_results('global_extractor_statistics.csv')
        if df is None:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Ordenar por mean auc
        df_sorted = df.sort_values('cv_best_roc_auc_mean', ascending=True)
        
        # Gráfico 1: Mean AUC con barras de error
        axes[0, 0].barh(df_sorted['feature_extractor'], 
                       df_sorted['cv_best_roc_auc_mean'],
                       xerr=df_sorted['cv_best_roc_auc_std'],
                       alpha=0.7,
                       color=sns.color_palette("viridis", len(df_sorted)))
        axes[0, 0].set_xlabel('Mean ROC AUC')
        axes[0, 0].set_ylabel('Feature Extractor')
        axes[0, 0].set_title('Global Mean AUC (with std dev)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Gráfico 2: Distribución (min, median, max)
        x = np.arange(len(df_sorted))
        axes[0, 1].scatter(df_sorted['cv_best_roc_auc_min'], x, 
                          label='Min', alpha=0.6, s=100)
        axes[0, 1].scatter(df_sorted['cv_best_roc_auc_median'], x, 
                          label='Median', alpha=0.6, s=100)
        axes[0, 1].scatter(df_sorted['cv_best_roc_auc_max'], x, 
                          label='Max', alpha=0.6, s=100)
        
        for i, (idx, row) in enumerate(df_sorted.iterrows()):
            axes[0, 1].plot([row['cv_best_roc_auc_min'], row['cv_best_roc_auc_max']], 
                          [i, i], 'k-', alpha=0.3)
        
        axes[0, 1].set_yticks(x)
        axes[0, 1].set_yticklabels(df_sorted['feature_extractor'])
        axes[0, 1].set_xlabel('ROC AUC')
        axes[0, 1].set_title('AUC Range (Min-Median-Max)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Gráfico 3: Coeficiente de variación
        axes[1, 0].barh(df_sorted['feature_extractor'], 
                       df_sorted['cv_coef_variation'],
                       alpha=0.7,
                       color=sns.color_palette("coolwarm", len(df_sorted)))
        axes[1, 0].set_xlabel('Coefficient of Variation')
        axes[1, 0].set_ylabel('Feature Extractor')
        axes[1, 0].set_title('Stability (Lower = More Stable)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Gráfico 4: Número de muestras
        axes[1, 1].barh(df_sorted['feature_extractor'], 
                       df_sorted['cv_best_roc_auc_count'],
                       alpha=0.7,
                       color=sns.color_palette("muted", len(df_sorted)))
        axes[1, 1].set_xlabel('Number of Samples')
        axes[1, 1].set_ylabel('Feature Extractor')
        axes[1, 1].set_title('Sample Size')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'global_statistics.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved: global_statistics.png")
    
    def plot_stability_analysis(self):
        """Gráfico de análisis de estabilidad"""
        df = self.load_results('extractor_stability_analysis.csv')
        if df is None:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        df_sorted = df.sort_values('mean_auc', ascending=True)
        
        # Gráfico 1: Proporción por encima de umbrales
        x = np.arange(len(df_sorted))
        width = 0.25
        
        axes[0].barh(x - width, df_sorted['prop_above_0.7'], width, 
                    label='> 0.7', alpha=0.8)
        axes[0].barh(x, df_sorted['prop_above_0.8'], width, 
                    label='> 0.8', alpha=0.8)
        axes[0].barh(x + width, df_sorted['prop_above_0.9'], width, 
                    label='> 0.9', alpha=0.8)
        
        axes[0].set_yticks(x)
        axes[0].set_yticklabels(df_sorted['feature_extractor'])
        axes[0].set_xlabel('Percentage of Results Above Threshold')
        axes[0].set_title('Reliability: % of Results Above AUC Thresholds')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Gráfico 2: Mean vs Std (scatter)
        scatter = axes[1].scatter(df['mean_auc'], df['std_auc'], 
                                 s=df['n_samples']*2, alpha=0.6,
                                 c=range(len(df)), cmap='viridis')
        
        for _, row in df.iterrows():
            axes[1].annotate(row['feature_extractor'], 
                           (row['mean_auc'], row['std_auc']),
                           fontsize=8, alpha=0.7)
        
        axes[1].set_xlabel('Mean AUC')
        axes[1].set_ylabel('Std Dev AUC')
        axes[1].set_title('Mean vs Variability (size = sample size)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'stability_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved: stability_analysis.png")
    
    def generate_all_plots(self):
        """Genera todos los gráficos disponibles"""
        print("=" * 80)
        print("Generating all visualizations...")
        print("=" * 80)
        
        plots = [
            ("Classifier Performance", self.plot_classifier_performance_by_study),
            ("Extractor Rankings", self.plot_extractor_rankings),
            ("Extractor Performance", self.plot_extractor_performance_comparison),
            ("Win Counts", self.plot_win_counts),
            ("Global Statistics", self.plot_global_statistics),
            ("Stability Analysis", self.plot_stability_analysis),
        ]
        
        for name, func in plots:
            print(f"\nGenerating: {name}")
            try:
                func()
            except Exception as e:
                print(f"✗ Error generating {name}: {e}")
        
        print(f"\n{'=' * 80}")
        print(f"All plots saved to: {self.output_dir}")
        print("=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate visualizations from analysis results')
    parser.add_argument('--analysis-dir', '-d', default='./analysis_results',
                       help='Directory containing analysis results (default: ./analysis_results)')
    
    args = parser.parse_args()
    
    visualizer = ResultsVisualizer(analysis_dir=args.analysis_dir)
    visualizer.generate_all_plots()
