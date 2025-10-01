# TP5 - Aprendizaje Automático
# Comparación entre KNN y Árbol de Decisión

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Dataset (provisto en la clase)
np.random.seed(42)
n = 500

fiebre = np.random.rand(n)
tos = np.random.rand(n)
dolor_muscular = np.random.rand(n)
perdida_olfato = np.random.rand(n)
fatiga = np.random.rand(n)

labels = []
for i in range(n):
    if perdida_olfato[i] > 0.6 and fiebre[i] > 0.5:
        labels.append("COVID-19")
    elif fiebre[i] > 0.5 and dolor_muscular[i] > 0.4:
        labels.append("Gripe")
    else:
        labels.append("Resfriado")

df = pd.DataFrame({
    'fiebre': fiebre,
    'tos': tos,
    'dolor_muscular': dolor_muscular,
    'perdida_olfato': perdida_olfato,
    'fatiga': fatiga,
    'enfermedad': labels
})

print("Primeras filas del dataset:")
print(df.head())

# 2. División en train y test
X = df.drop('enfermedad', axis=1)
y = df['enfermedad']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Modelo KNN
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)

print("\n--- Resultados KNN ---")
print(classification_report(y_test, y_pred_knn))
print("Accuracy KNN:", accuracy_score(y_test, y_pred_knn))

# 4. Modelo Árbol de Decisión
tree_clf = DecisionTreeClassifier(random_state=42)
tree_clf.fit(X_train, y_train)
y_pred_tree = tree_clf.predict(X_test)

print("\n--- Resultados Árbol de Decisión ---")
print(classification_report(y_test, y_pred_tree))
print("Accuracy Árbol:", accuracy_score(y_test, y_pred_tree))

# 5. Visualización del Árbol
plt.figure(figsize=(12, 8))
plot_tree(tree_clf, feature_names=X.columns, class_names=tree_clf.classes_, filled=True)
plt.show()
