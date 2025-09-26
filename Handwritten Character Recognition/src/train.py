import tensorflow as tf
from src.dataset import load_datasets
from src.model import create_cnn_model

def train_model():
    train_ds, val_ds = load_datasets()
    num_classes = len(train_ds.class_names)

    model = create_cnn_model(num_classes=num_classes)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(train_ds, validation_data=val_ds, epochs=10)
    model.save("models/handwritten_cnn.h5")

if __name__ == "__main__":
    train_model()
