import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

#cargamos los datos
df=pd.read_csv('datos_señas.csv', header=None)

#separamos etiquetas (columna 0) y datos (columnas 1 al 42)
X=df.iloc[:, 1:] #coordenadas
y=df.iloc[:, 0]  #letras

#dividimos en datos de entrenamiento y datos de prueba
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

#creamos y entrenamos el modelo (Random Forest)
model=RandomForestClassifier()
model.fit(X_train, y_train)

#probamos qué tan bien aprendió
y_pred=model.predict(X_test)
print(classification_report(y_test, y_pred))

#creamos una matriz de confusión 
cm=confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicción')
plt.ylabel('Real')
plt.show()

#guardamos el modelo para usarlo luego
joblib.dump(model, 'modelo_señas.pkl')
print("¡Modelo guardado como 'modelo_señas.pkl'!")