import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# --- CHANGE THESE PATHS ---
train_dir = 'C:\\Users\\HP\\demo\\folder\\datsets\\training_set\\training_set'
test_dir  = 'C:\\Users\\HP\\demo\\folder\\datsets\\test_set\\test_set'
# Example: train_dir = 'C:/Users/HP/demo/folder/datasets/training_set'
# Example: test_dir  = 'C:/Users/HP/demo/folder/datasets/test_set'

# Data generators
train_datagen = ImageDataGenerator(rescale=1./255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
test_datagen  = ImageDataGenerator(rescale=1./255)

train_set = train_datagen.flow_from_directory(
    train_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode='binary'
)

test_set = test_datagen.flow_from_directory(
    test_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode='binary'
)

# Model definition
model = Sequential([
    Conv2D(32, (3,3), input_shape=(64,64,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(units=128, activation='relu'),
    Dense(units=1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model

model.fit(
    train_set,
    steps_per_epoch=train_set.samples // train_set.batch_size,
    epochs=50,
    validation_data=test_set,
    validation_steps=test_set.samples // test_set.batch_size
)

# Save the trained model
model.save('model.h5')

# --- PREDICT ON NEW IMAGE ---
def predict_image(image_path):
    image = load_img(image_path, target_size=(64, 64))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0) / 255.0
    result = model.predict(image)
    classes = list(train_set.class_indices.keys())
    return classes[int(result[0][0] > 0.5)]

# Example usage
print(predict_image('C:\\Users\\HP\\demo\\folder\\datsets\\cat.1.jpg'))
