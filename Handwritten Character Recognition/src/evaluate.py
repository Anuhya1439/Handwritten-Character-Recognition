import tensorflow as tf
from src.dataset import load_datasets

def evaluate_model(model_path="models/handwritten_cnn.h5"):
    _, val_ds = load_datasets()
    model = tf.keras.models.load_model(model_path)
    loss, acc = model.evaluate(val_ds)
    print(f"Validation Accuracy: {acc*100:.2f}%")

if __name__ == "__main__":
    evaluate_model()
