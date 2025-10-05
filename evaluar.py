import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

base_dir = 'data/test'  # Ajusta la ruta a tu conjunto de prueba
datagen = ImageDataGenerator(rescale=1./255)

test_generator = datagen.flow_from_directory(
    base_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# Cargar el modelo
model = tf.keras.models.load_model('modelo.h5')

# Evaluar el modelo
test_loss, test_accuracy = model.evaluate(test_generator)
print(f'Test accuracy: {test_accuracy:.4f}, Test loss: {test_loss:.4f}')