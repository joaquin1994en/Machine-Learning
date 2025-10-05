import matplotlib.pyplot as plt
import pickle

# Cargar el objeto history
with open('history.pkl', 'rb') as file:
    history = pickle.load(file)

# Graficar precisión y pérdida
plt.figure(figsize=(12, 5))

# Gráfico de precisión
plt.subplot(1, 2, 1)
plt.plot(history['accuracy'], label='Precisión Entrenamiento')
plt.plot(history['val_accuracy'], label='Precisión Validación')
plt.title('Precisión por Epoch')
plt.xlabel('Epoch')
plt.ylabel('Precisión')
plt.legend()

# Gráfico de pérdida
plt.subplot(1, 2, 2)
plt.plot(history['loss'], label='Pérdida Entrenamiento')
plt.plot(history['val_loss'], label='Pérdida Validación')
plt.title('Pérdida por Epoch')
plt.xlabel('Epoch')
plt.ylabel('Pérdida')
plt.legend()

plt.tight_layout()
plt.show()