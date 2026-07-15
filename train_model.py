import argparse
import os

from predictor.model_pipeline import train_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the rainfall classifier")
    parser.add_argument("--data-dir", required=True, help="Path to image dataset directory")
    parser.add_argument("--output", default="xception_rainfall_model.keras", help="Where to save the model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    result = train_model(
        data_dir=args.data_dir,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(f"Training complete. Model saved to {result['output_path']}")
    print(f"Classes: {result['class_names']}")
