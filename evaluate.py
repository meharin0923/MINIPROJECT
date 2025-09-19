import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from utils.helpers import create_directory
from utils.model_manager import ModelManager
from utils.results_manager import ResultsManager

def evaluate_model(model_path='models/saved_models/best_model.h5', data_dir='processed_data'):
    """
    Evaluate the trained model on test data.
    
    Args:
        model_path (str): Path to the trained model
        data_dir (str): Directory containing processed data
    """
    print("\n=== Starting Model Evaluation ===")
    
    # Initialize managers
    model_manager = ModelManager()
    results_manager = ResultsManager()
    
    # Load the model
    print("\nLoading model...")
    model, metadata = model_manager.load_model(model_path)
    
    if model is None:
        raise ValueError(f"Could not load model from {model_path}")
    
    print(f"Loaded model version {metadata.get('version', 'unknown')}")
    print(f"Model metrics: {metadata.get('metrics', {})}")
    
    # Create test data generator
    print("\nCreating test data generator...")
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_generator = test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary',
        shuffle=False
    )
    
    # Get predictions
    print("\nGenerating predictions...")
    y_pred = model.predict(test_generator)
    y_pred_classes = (y_pred > 0.5).astype(int)
    y_true = test_generator.classes
    
    # Calculate metrics
    print("\nCalculating metrics...")
    cm = confusion_matrix(y_true, y_pred_classes)
    cr = classification_report(y_true, y_pred_classes, target_names=['cancerous', 'healthy'])
    
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    
    # Create plots
    plots = {}
    
    # Confusion matrix plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['cancerous', 'healthy'],
                yticklabels=['cancerous', 'healthy'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plots['confusion_matrix'] = plt.gcf()
    
    # ROC curve plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plots['roc_curve'] = plt.gcf()
    
    # Prepare evaluation results
    eval_results = {
        'confusion_matrix': cm,
        'classification_report': cr,
        'roc_auc': roc_auc,
        'y_true': y_true,
        'y_pred': y_pred
    }
    
    # Save results
    eval_dir = results_manager.save_evaluation_results(
        eval_results,
        model_version=metadata.get('version', 'unknown')
    )
    
    # Save plots
    results_manager.save_plots(plots, eval_dir)
    
    print("\n=== Evaluation Complete ===")
    print(f"Results saved to {eval_dir}")
    print("\nClassification Report:")
    print(cr)
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    
    return eval_results

def analyze_predictions(eval_results):
    """Analyze model predictions in detail."""
    y_true = eval_results['y_true']
    y_pred = eval_results['y_pred']
    
    # Calculate prediction confidence
    confidence = np.abs(y_pred - 0.5) * 2  # Convert to 0-1 range
    
    # Analyze misclassified samples
    misclassified = np.where(y_true != (y_pred > 0.5).astype(int))[0]
    
    print("\n=== Detailed Prediction Analysis ===")
    print(f"Total misclassified samples: {len(misclassified)}")
    print(f"Average confidence for correct predictions: {np.mean(confidence[y_true == (y_pred > 0.5).astype(int)]):.4f}")
    print(f"Average confidence for incorrect predictions: {np.mean(confidence[misclassified]):.4f}")
    
    return {
        'misclassified_indices': misclassified,
        'confidence_scores': confidence
    }

if __name__ == '__main__':
    # Evaluation parameters
    MODEL_PATH = 'models/saved_models/best_model.h5'
    DATA_DIR = 'processed_data'
    
    # Run evaluation
    eval_results = evaluate_model(
        model_path=MODEL_PATH,
        data_dir=DATA_DIR
    )
    
    # Perform detailed analysis
    prediction_analysis = analyze_predictions(eval_results) 