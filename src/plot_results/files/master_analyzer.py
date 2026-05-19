"""
Script maestro para ejecutar todos los análisis de forma secuencial
"""

import sys
from pathlib import Path
import argparse

# Importar todos los analizadores
sys.path.append(str(Path(__file__).parent))

try:
    from comparison_classifiers_extractors import ClassifierExtractorComparison
    from intra_subject_comparison import IntraSubjectComparison
    from general_study_comparison import GeneralStudyComparison
    from global_extractor_comparison import GlobalExtractorComparison
except ImportError:
    print("Warning: Some modules could not be imported. Make sure all scripts are in the same directory.")

class MasterAnalyzer:
    def __init__(self, base_path='./outputs', output_dir='./analysis_results'):
        self.base_path = base_path
        self.output_dir = output_dir
        
    def run_all_analyses(self):
        """Ejecuta todos los análisis en secuencia"""
        print("=" * 80)
        print("MASTER ANALYZER - Running all analyses")
        print("=" * 80)
        
        results = {}
        
        # Análisis 1: Comparación de clasificadores y extractores
        print("\n\n" + "=" * 80)
        print("ANALYSIS 1: Classifier and Feature Extractor Comparison")
        print("=" * 80)
        try:
            analyzer1 = ClassifierExtractorComparison(base_path=self.base_path)
            results['clf_extractor'] = analyzer1.generate_summary_report(output_dir=self.output_dir)
            print("✓ Analysis 1 completed successfully")
        except Exception as e:
            print(f"✗ Error in Analysis 1: {e}")
            results['clf_extractor'] = None
        
        # Análisis 2: Comparación intra-sujeto
        print("\n\n" + "=" * 80)
        print("ANALYSIS 2: Intra-Subject Comparison")
        print("=" * 80)
        try:
            analyzer2 = IntraSubjectComparison(base_path=self.base_path)
            results['intra_subject'] = analyzer2.generate_intra_subject_report(output_dir=self.output_dir)
            print("✓ Analysis 2 completed successfully")
        except Exception as e:
            print(f"✗ Error in Analysis 2: {e}")
            results['intra_subject'] = None
        
        # Análisis 3: Comparación general por estudio
        print("\n\n" + "=" * 80)
        print("ANALYSIS 3: General Study Comparison (All Subjects)")
        print("=" * 80)
        try:
            analyzer3 = GeneralStudyComparison(base_path=self.base_path)
            results['study_comparison'] = analyzer3.generate_study_comparison_report(output_dir=self.output_dir)
            print("✓ Analysis 3 completed successfully")
        except Exception as e:
            print(f"✗ Error in Analysis 3: {e}")
            results['study_comparison'] = None
        
        # Análisis 4: Comparación global
        print("\n\n" + "=" * 80)
        print("ANALYSIS 4: Global Extractor Comparison")
        print("=" * 80)
        try:
            analyzer4 = GlobalExtractorComparison(base_path=self.base_path)
            results['global_comparison'] = analyzer4.generate_global_report(output_dir=self.output_dir)
            print("✓ Analysis 4 completed successfully")
        except Exception as e:
            print(f"✗ Error in Analysis 4: {e}")
            results['global_comparison'] = None
        
        # Resumen final
        print("\n\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"Base path: {self.base_path}")
        print(f"Output directory: {self.output_dir}")
        print(f"\nCompleted analyses:")
        for analysis, result in results.items():
            status = "✓ Success" if result is not None else "✗ Failed"
            print(f"  - {analysis}: {status}")
        
        print(f"\nAll results saved to: {self.output_dir}")
        
        return results
    
    def run_specific_analysis(self, analysis_number):
        """Ejecuta un análisis específico"""
        analyses = {
            1: ("Classifier and Feature Extractor Comparison", 
                lambda: ClassifierExtractorComparison(self.base_path).generate_summary_report(self.output_dir)),
            2: ("Intra-Subject Comparison", 
                lambda: IntraSubjectComparison(self.base_path).generate_intra_subject_report(self.output_dir)),
            3: ("General Study Comparison", 
                lambda: GeneralStudyComparison(self.base_path).generate_study_comparison_report(self.output_dir)),
            4: ("Global Extractor Comparison", 
                lambda: GlobalExtractorComparison(self.base_path).generate_global_report(self.output_dir))
        }
        
        if analysis_number not in analyses:
            print(f"Error: Analysis number {analysis_number} not found")
            print("Available analyses:")
            for num, (name, _) in analyses.items():
                print(f"  {num}: {name}")
            return None
        
        name, func = analyses[analysis_number]
        print("=" * 80)
        print(f"Running Analysis {analysis_number}: {name}")
        print("=" * 80)
        
        try:
            result = func()
            print(f"\n✓ Analysis {analysis_number} completed successfully")
            return result
        except Exception as e:
            print(f"\n✗ Error in Analysis {analysis_number}: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    parser = argparse.ArgumentParser(description='Master analyzer for ML results')
    parser.add_argument('--base-path', '-b', default='./outputs',
                       help='Base path to outputs directory (default: ./outputs)')
    parser.add_argument('--output-dir', '-o', default='./analysis_results',
                       help='Output directory for analysis results (default: ./analysis_results)')
    parser.add_argument('--analysis', '-a', type=int, choices=[1, 2, 3, 4],
                       help='Run specific analysis (1-4). If not specified, runs all analyses.')
    
    args = parser.parse_args()
    
    # Crear el analizador maestro
    master = MasterAnalyzer(base_path=args.base_path, output_dir=args.output_dir)
    
    # Ejecutar análisis
    if args.analysis:
        master.run_specific_analysis(args.analysis)
    else:
        master.run_all_analyses()


if __name__ == "__main__":
    main()
