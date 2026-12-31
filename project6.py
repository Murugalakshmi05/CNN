import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================
# 1. LOAD CIFAR-10 DATASET
# ==========================================

print("Loading CIFAR-10 Dataset...")

(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

class_names = [
    'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
    'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
]

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
], name="Data_Augmentation")

# ==========================================
# 4. CNN MODEL BUILDING
# ==========================================

def create_cnn_model(conv_blocks):

    model = models.Sequential()

    model.add(layers.Input(shape=(32, 32, 3)))

    model.add(data_augmentation)

    filters = [32, 64, 128]

    for i in range(conv_blocks):

        model.add(layers.Conv2D(
            filters[i], (3, 3),
            padding='same',
            activation='relu'
        ))

        # Batch Normalization
        model.add(layers.BatchNormalization())

        model.add(layers.Conv2D(
            filters[i], (3, 3),
            padding='same',
            activation='relu'
        ))

        model.add(layers.BatchNormalization())

        model.add(layers.MaxPooling2D((2, 2)))

        # Dropout
        model.add(layers.Dropout(0.25))

    # Fully Connected Layers
    model.add(layers.Flatten())

    model.add(layers.Dense(128, activation='relu'))

    model.add(layers.BatchNormalization())

    model.add(layers.Dropout(0.5))

    # Output Layer
    model.add(layers.Dense(10, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# ==========================================
# 5. EARLY STOPPING
# ==========================================

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# ==========================================
# 6. EXPERIMENT WITH DIFFERENT CNN LAYERS
# ==========================================

results = {}

for blocks in [2, 3]:

    print("\n================================")
    print("Training CNN with", blocks, "Convolution Blocks")
    print("================================")

    model = create_cnn_model(blocks)

    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=15,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=1
    )

    # Evaluate Model
    test_loss, test_accuracy = model.evaluate(
        x_test, y_test, verbose=1
    )

    results[blocks] = {
        'accuracy': test_accuracy,
        'loss': test_loss,
        'history': history
    }

    print("CNN Blocks:", blocks)
    print("Test Accuracy:", test_accuracy * 100, "%")
    print("Test Loss:", test_loss)

    # Save the 3-block model
    if blocks == 3:
        model.save("cifar10_cnn_model.keras")
        final_model = model
        final_history = history


# ==========================================
# 7. COMPARE MODEL ACCURACY
# ==========================================

print("\nMODEL COMPARISON")

for blocks, result in results.items():

    print(
        blocks, "CNN Blocks - Accuracy:",
        round(result['accuracy'] * 100, 2), "%"
    )


# ==========================================
# 8. PLOT ACCURACY AND LOSS
# ==========================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

for blocks, result in results.items():

    plt.plot(
        result['history'].history['accuracy'],
        label=str(blocks) + ' CNN Blocks'
    )

plt.title("Training Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)

for blocks, result in results.items():

    plt.plot(
        result['history'].history['loss'],
        label=str(blocks) + ' CNN Blocks'
    )

plt.title("Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("cnn_training_results.png")
plt.show()


# ==========================================
# 9. PREDICT TEST IMAGES
# ==========================================

predictions = final_model.predict(x_test[:10])

print("\nIMAGE CLASSIFICATION RESULTS")

for i in range(10):

    predicted_class = np.argmax(predictions[i])

    actual_class = int(y_test[i][0])

    print("\nImage:", i + 1)
    print("Predicted:", class_names[predicted_class])
    print("Actual:", class_names[actual_class])
    print(
        "Confidence:",
        round(float(np.max(predictions[i])) * 100, 2),
        "%"
    )


# ==========================================
# 10. DISPLAY PREDICTED IMAGES
# ==========================================

plt.figure(figsize=(12, 6))

for i in range(10):

    predicted_class = np.argmax(predictions[i])

    plt.subplot(2, 5, i + 1)

    plt.imshow(x_test[i])

    plt.title(
        "Predicted: " + class_names[predicted_class],
        fontsize=9
    )

    plt.axis('off')

plt.tight_layout()
plt.savefig("cnn_prediction_results.png")
plt.show()


# ==========================================
# 11. FINAL RESULT
# ==========================================

print("\n================================")
print("IMAGE CLASSIFICATION COMPLETED")
print("================================")

print("Dataset: CIFAR-10")
print("Total Classes: 10")
print("Final Model: 3 CNN Blocks")
print("Model Saved: cifar10_cnn_model.keras")
print("Accuracy Graph: cnn_training_results.png")
print("Prediction Graph: cnn_prediction_results.png")