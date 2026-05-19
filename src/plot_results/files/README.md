# Scripts de Análisis de Resultados de Clasificación ML

Este paquete contiene varios scripts de Python para analizar resultados de clasificación de machine learning, comparando diferentes clasificadores y extractores de características.

## 📁 Estructura Esperada de Datos

```
./outputs/
├── StudyA/
│   ├── 64win_features/
│   │   ├── RD/
│   │   │   ├── A_01_RD_results_cv.csv
│   │   │   ├── A_02_RD_results_cv.csv
│   │   │   └── ...
│   │   ├── LT/
│   │   └── ...
│   ├── otro_extractor_features/
│   └── ...
├── StudyB/
└── ...
```

### Formato de los archivos CSV

Cada archivo `*_results_cv.csv` debe contener las siguientes columnas:
- `subject`: ID del sujeto
- `task`: Nombre de la tarea
- `model`: Nombre del clasificador
- `cv_best_roc_auc`: Mejor ROC AUC obtenido en validación cruzada
- `train_auc`: AUC en conjunto de entrenamiento
- `best_params`: Mejores hiperparámetros encontrados

## 🚀 Scripts Disponibles

### 1. `1_comparison_classifiers_extractors.py`
**Propósito**: Comparación entre clasificadores y feature extractors

**Análisis que realiza**:
- Estadísticas de clasificadores promediadas por estudio
- Conteo de ganadores (qué clasificador gana más veces) por sujeto
- Estadísticas de feature extractors por estudio
- Mejores combinaciones de clasificador + feature extractor

**Uso**:
```bash
python 1_comparison_classifiers_extractors.py
```

**Outputs**:
- `classifier_stats_by_study.csv`
- `winners_detail.csv`
- `winner_counts_by_subject.csv`
- `feature_extractor_stats_by_study.csv`
- `best_combinations.csv`

---

### 2. `2_intra_subject_comparison.py`
**Propósito**: Comparación de extractores dentro de cada sujeto individual

**Análisis que realiza**:
- Comparación de extractores para cada sujeto
- Rankings de extractores por sujeto
- Análisis de consistencia de extractores dentro de sujetos
- Mejor extractor por sujeto
- Comparación estadística pareada entre extractores

**Uso**:
```bash
python 2_intra_subject_comparison.py
```

**Outputs**:
- `intra_subject_extractor_comparison.csv`
- `intra_subject_rankings.csv`
- `intra_subject_consistency.csv`
- `best_extractor_per_subject.csv`
- `pairwise_extractor_comparison.csv`

---

### 3. `3_general_study_comparison.py`
**Propósito**: Comparación de extractores a nivel de estudio (todos los sujetos)

**Análisis que realiza**:
- Estadísticas generales de extractores por estudio
- Rankings de extractores
- Conteo de victorias por estudio
- Rendimiento por tipo de tarea
- Comparación estadística entre extractores (t-test, Mann-Whitney U)
- Mejor extractor por estudio

**Uso**:
```bash
python 3_general_study_comparison.py
```

**Outputs**:
- `extractor_stats_by_study_all_subjects.csv`
- `extractor_rankings_by_study.csv`
- `extractor_winners_detail.csv`
- `extractor_win_counts_by_study.csv`
- `extractor_performance_by_task.csv`
- `extractor_statistical_comparison.csv`
- `best_extractor_per_study_summary.csv`

---

### 4. `4_global_extractor_comparison.py`
**Propósito**: Comparación global de extractores (todos los estudios combinados)

**Análisis que realiza**:
- Estadísticas globales de extractores
- Consistencia de extractores a través de estudios
- Distribución de rendimiento (percentiles)
- Análisis de ganadores globales
- Comparación estadística pareada global
- Análisis de estabilidad (qué tan confiable es cada extractor)

**Uso**:
```bash
python 4_global_extractor_comparison.py
```

**Outputs**:
- `global_extractor_statistics.csv`
- `extractor_consistency_across_studies.csv`
- `extractor_performance_distribution.csv`
- `global_winners_detail.csv`
- `global_win_counts.csv`
- `global_pairwise_comparison.csv`
- `extractor_stability_analysis.csv`

---

### 5. `5_visualizations.py`
**Propósito**: Generar gráficos y visualizaciones de los resultados

**Visualizaciones que genera**:
- Rendimiento de clasificadores por estudio
- Heatmap de rankings de extractores
- Comparación de rendimiento de extractores
- Análisis de conteo de victorias
- Estadísticas globales
- Análisis de estabilidad

**Uso**:
```bash
python 5_visualizations.py
```

**Outputs** (en `./analysis_results/plots/`):
- `classifier_performance_by_study.png`
- `extractor_rankings_heatmap.png`
- `extractor_performance_comparison.png`
- `win_counts_analysis.png`
- `global_statistics.png`
- `stability_analysis.png`

---

### 6. `master_analyzer.py`
**Propósito**: Script maestro para ejecutar todos los análisis

**Uso básico** (ejecutar todos los análisis):
```bash
python master_analyzer.py
```

**Uso avanzado**:
```bash
# Especificar directorios personalizados
python master_analyzer.py --base-path ./mi_carpeta_outputs --output-dir ./mis_resultados

# Ejecutar solo un análisis específico
python master_analyzer.py --analysis 1  # Solo análisis de clasificadores
python master_analyzer.py --analysis 2  # Solo análisis intra-sujeto
python master_analyzer.py --analysis 3  # Solo análisis por estudio
python master_analyzer.py --analysis 4  # Solo análisis global
```

**Argumentos**:
- `--base-path` o `-b`: Ruta a la carpeta de outputs (default: `./outputs`)
- `--output-dir` o `-o`: Directorio de salida para resultados (default: `./analysis_results`)
- `--analysis` o `-a`: Número de análisis específico a ejecutar (1-4)

---

## 📊 Workflow Recomendado

### Opción 1: Ejecutar todo de una vez
```bash
# 1. Ejecutar todos los análisis
python master_analyzer.py

# 2. Generar visualizaciones
python 5_visualizations.py
```

### Opción 2: Ejecución paso a paso
```bash
# 1. Análisis de clasificadores y extractores
python 1_comparison_classifiers_extractors.py

# 2. Análisis intra-sujeto
python 2_intra_subject_comparison.py

# 3. Análisis por estudio
python 3_general_study_comparison.py

# 4. Análisis global
python 4_global_extractor_comparison.py

# 5. Generar gráficos
python 5_visualizations.py
```

### Opción 3: Análisis selectivo
```bash
# Solo el análisis que te interesa
python master_analyzer.py --analysis 3  # Por ejemplo, solo análisis por estudio
python 5_visualizations.py
```

---

## 📈 Interpretación de Resultados

### Métricas Clave

**ROC AUC**: Área bajo la curva ROC
- 0.5 = Aleatorio
- 0.7-0.8 = Aceptable
- 0.8-0.9 = Excelente
- >0.9 = Sobresaliente

**Coeficiente de Variación**: std / mean
- Menor = Más estable/consistente
- Mayor = Más variable

**Cohen's d**: Tamaño del efecto
- < 0.2 = Despreciable
- 0.2-0.5 = Pequeño
- 0.5-0.8 = Medio
- > 0.8 = Grande

### Archivos Más Importantes

1. **Para comparar clasificadores**:
   - `classifier_stats_by_study.csv`
   - `best_combinations.csv`

2. **Para elegir el mejor extractor**:
   - `global_extractor_statistics.csv`
   - `best_extractor_per_study_summary.csv`

3. **Para entender consistencia**:
   - `extractor_stability_analysis.csv`
   - `intra_subject_consistency.csv`

4. **Para pruebas estadísticas**:
   - `global_pairwise_comparison.csv`
   - `extractor_statistical_comparison.csv`

---

## 🔧 Requisitos

```bash
pip install pandas numpy matplotlib seaborn scipy
```

O usando el archivo requirements.txt:
```bash
pip install -r requirements.txt
```

---

## 💡 Tips

1. **Primero verifica tus datos**: Asegúrate que la estructura de carpetas y archivos coincida con lo esperado

2. **Revisa los outputs paso a paso**: No ejecutes todo a la vez la primera vez

3. **Usa las visualizaciones**: Los gráficos te ayudarán a entender mejor los resultados

4. **Analiza la significancia estadística**: No te quedes solo con las medias, revisa los p-values

5. **Considera el contexto**: Un extractor puede ser mejor "en promedio" pero otro puede ser mejor para tu caso específico

---

## 🐛 Solución de Problemas

### Error: "No results loaded"
- Verifica que la ruta `./outputs` exista
- Verifica que haya archivos `*_results_cv.csv`
- Revisa que los archivos CSV tengan las columnas correctas

### Error: "Module not found"
- Instala las dependencias: `pip install pandas numpy matplotlib seaborn scipy`

### Los gráficos no se generan
- Primero ejecuta los scripts de análisis (1-4)
- Luego ejecuta el script de visualizaciones (5)

### Nombres de columnas incorrectos
- Asegúrate que tus CSVs tienen exactamente estas columnas:
  - `subject`, `task`, `model`, `cv_best_roc_auc`, `train_auc`, `best_params`

---

## 📧 Soporte

Si encuentras algún problema, revisa:
1. La estructura de tus datos
2. Los nombres de las columnas en tus CSVs
3. Los mensajes de error en la consola

---

## 🎯 Resumen Rápido

**¿Qué extractor es mejor globalmente?**
→ `global_extractor_statistics.csv` (columna: `global_rank`)

**¿Qué extractor es mejor para mi estudio?**
→ `best_extractor_per_study_summary.csv`

**¿Qué extractor es más consistente?**
→ `extractor_stability_analysis.csv` (columnas: `std_auc`, `prop_above_0.8`)

**¿Las diferencias son significativas?**
→ `global_pairwise_comparison.csv` (columnas: `p_value_*`, `significant_*`)

**¿Qué clasificador usar?**
→ `best_combinations.csv` (mejores combinaciones clasificador + extractor)
