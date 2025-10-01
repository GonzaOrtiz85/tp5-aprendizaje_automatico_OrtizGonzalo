TP 5 - Aprendizaje Automático  
Comparación entre K-Nearest Neighbors (KNN) y Árboles de Decisión  

Dataset  
Se utilizó un **dataset provisto en la clase** con 500 registros simulados de pacientes.  
Cada registro contiene las siguientes variables:  
- fiebre  
- tos  
- dolor muscular  
- pérdida de olfato  
- fatiga  

La variable objetivo (`enfermedad`) tiene tres posibles clases:  
- COVID-19  
- Gripe  
- Resfriado  

Modelos implementados  

K-Nearest Neighbors (KNN)  
- Parámetros: `n_neighbors=5`, `weights="distance"`.  
- Accuracy obtenido: **≈ 0.89**  
- Métricas: buen desempeño en las tres clases.  
- Ventaja: robusto frente a ruido y con buena generalización.  
- Desventaja: más costoso computacionalmente en la fase de predicción.  

Árbol de Decisión  
- Parámetros: profundidad sin limitar (lo que genera riesgo de sobreajuste).  
- Accuracy obtenido: **similar al KNN (~0.89)**.  
- Ventaja: interpretabilidad y visualización del árbol.  
- Desventaja: sensible a pequeños cambios en los datos, con posibilidad de sobreajustar.  

 Conclusion  
- KNN ofrece una clasificación precisa y consistente, siendo más robusto.  
- Árbol de Decisió  es más sencillo de interpretar, pero requiere control de parámetros (como profundidad) para evitar sobreajuste.  
- Ambos algoritmos mostraron rendimientos similares, lo que demuestra que en problemas de clasificación de datos reales es necesario evaluar no solo la precisión, sino también la **interpretabilidad y eficiencia** del modelo.  

Este repositorio incluye:  
- `tp5_aprendizaje_automatico.py`: código del trabajo práctico.  
- `README.md`: informe comparativo.  
- `requirements.txt`: librerías utilizadas (numpy, pandas, scikit-learn, matplotlib, seaborn).  
