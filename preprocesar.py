import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def filter_invalid_images(directory, min_size_kb=4):
    for subdir, _, files in os.walk(directory):
        for file in files:
            img_path = os.path.join(subdir, file)
            if os.path.getsize(img_path) < min_size_kb * 1024:
                print(f"Removing invalid image: {img_path}")
                os.remove(img_path)

base_dir = 'data/train'
filter_invalid_images(base_dir)


datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_generator = datagen.flow_from_directory(
    base_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    base_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)