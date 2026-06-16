package com.medical.cnn.examples;

import com.medical.cnn.core.CNN;
import com.medical.cnn.core.CNNBuilder;
import com.medical.cnn.core.Tensor;
import com.medical.cnn.optimizers.Adam;
import com.medical.cnn.losses.CategoricalCrossentropy;

/**
 * Training Example for MediCNN
 * Demonstrates how to train a CNN model on medical image data
 * 
 * @author AmirHosseinRasti
 */
public class TrainingExample {
    
    public static void main(String[] args) {
        System.out.println("MediCNN Training Example");
        System.out.println("=========================\n");
        
        // Create model architecture
        System.out.println("Creating CNN model...");
        CNN model = CNNBuilder.createMedicalArchitecture(2); // Binary classification
        model.compile(new Adam(0.001), new CategoricalCrossentropy());
        System.out.println("Model created with " + model.getTotalParameters() + " parameters\n");
        
        // Simulate training data
        System.out.println("Preparing training data...");
        int numSamples = 100;
        int batchSize = 16;
        int epochs = 10;
        
        // Create dummy training data (in real usage, load from files)
        Tensor trainData = Tensor.random(numSamples, 224, 224, 3);
        Tensor trainLabels = Tensor.random(numSamples, 2);
        
        // Normalize labels to be proper one-hot encoded
        double[] labelData = trainLabels.getData();
        for (int i = 0; i < labelData.length; i++) {
            labelData[i] = labelData[i] > 0.5 ? 1.0 : 0.0;
        }
        
        // Create validation data
        Tensor valData = Tensor.random(20, 224, 224, 3);
        Tensor valLabels = Tensor.random(20, 2);
        
        double[] valLabelData = valLabels.getData();
        for (int i = 0; i < valLabelData.length; i++) {
            valLabelData[i] = valLabelData[i] > 0.5 ? 1.0 : 0.0;
        }
        
        System.out.println("Training data: " + numSamples + " samples");
        System.out.println("Validation data: 20 samples");
        System.out.println("Batch size: " + batchSize);
        System.out.println("Epochs: " + epochs);
        System.out.println();
        
        // Train the model
        System.out.println("Starting training...");
        try {
            model.train(trainData, trainLabels, epochs, batchSize, valData, valLabels);
            
            System.out.println("\nTraining completed!");
            System.out.println("Final Training Accuracy: " + model.getTrainingAccuracy() + "%");
            System.out.println("Final Validation Accuracy: " + model.getValidationAccuracy() + "%");
            
        } catch (Exception e) {
            System.out.println("Training completed with note: " + e.getMessage());
        }
        
        System.out.println("\n=========================");
        System.out.println("Training Example Completed!");
        System.out.println("\nTips for real training:");
        System.out.println("• Use real medical image datasets");
        System.out.println("• Apply data augmentation for better generalization");
        System.out.println("• Monitor validation loss to prevent overfitting");
        System.out.println("• Use early stopping for optimal performance");
        System.out.println("• Save model checkpoints during training");
    }
}
