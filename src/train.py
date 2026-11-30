import matplotlib.pyplot as plt
import sys, os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataproc.extract_data import load_data
from dataproc.pre_proc import preprocess_data

def train(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs=100, batch_size=32):
    """
    Train a simple feedforward neural network on the training data.
    
    Args:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels (one-hot encoded).
        X_dev (np.ndarray): Development features.
        y_dev (np.ndarray): Development labels (one-hot encoded).
        input_shape (tuple): Shape of the input features.
        num_classes (int): Number of output classes.
        epochs (int): Number of training epochs.
        batch_size (int): Size of the training batches.
    
    Returns:
        model: Trained Keras model.
    """
    # Define a simple feedforward neural network
    model = Sequential([
        Dense(256, activation='relu', input_shape=input_shape),
        Dense(256, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Implement early stopping
    early_stopping = EarlyStopping(monitor='val_loss', mode='min', patience=15, restore_best_weights=True)

    # Train the model
    history = model.fit(X_train, y_train, validation_data=(X_dev, y_dev), epochs=epochs, batch_size=batch_size, callbacks=[early_stopping])

    # Print accuracy and loss for each epoch
    for epoch in range(len(history.history['loss'])):
        print(f"Epoch {epoch + 1}/{len(history.history['loss'])} - loss: {history.history['loss'][epoch]:.4f} - accuracy: {history.history['accuracy'][epoch]:.4f} - val_loss: {history.history['val_loss'][epoch]:.4f} - val_accuracy: {history.history['val_accuracy'][epoch]:.4f}")

    # Draw learning curves for loss and accuracy
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss') 
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

    return model

if __name__ == "__main__":
    # Load and preprocess the data
    X, y = load_data()
    X_train, X_dev, X_test, y_train, y_dev, y_test = preprocess_data(X, y)

    # Train the model
    input_shape = (X_train.shape[1],)
    num_classes = y_train.shape[1]
    model = train(X_train, y_train, X_dev, y_dev, input_shape, num_classes)

