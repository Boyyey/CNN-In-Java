package com.medical.cnn.examples;

import com.medical.cnn.core.CNN;
import com.medical.cnn.core.CNNBuilder;
import com.medical.cnn.core.Tensor;
import com.medical.cnn.models.MedicalModels;
import com.medical.cnn.optimizers.Adam;
import com.medical.cnn.losses.CategoricalCrossentropy;

/**
 * Quick Start Example for MediCNN
 * Demonstrates basic usage of the medical image analysis system
 * 
 * @author AmirHosseinRasti
 */
public class QuickStartExample {
    
    public static void main(String[] args) {
        System.out.println("MediCNN Quick Start Example");
        System.out.println("============================\n");
        
        // Example 1: Create a custom CNN architecture
        System.out.println("Example 1: Creating a custom CNN architecture");
        CNN customModel = CNNBuilder.createMedicalArchitecture(3); // 3 classes
        customModel.compile(new Adam(0.001), new CategoricalCrossentropy());
        System.out.println("Custom model created with " + customModel.getTotalParameters() + " parameters\n");
        
        // Example 2: Use a pre-configured medical model
        System.out.println("Example 2: Using pre-configured Chest X-ray model");
        CNN chestXRayModel = MedicalModels.createChestXRayModel();
        chestXRayModel.compile(new Adam(0.0001), new CategoricalCrossentropy());
        System.out.println("Chest X-ray model created with " + chestXRayModel.getTotalParameters() + " parameters\n");
        
        // Example 3: Create a lightweight model for mobile devices
        System.out.println("Example 3: Creating lightweight model for mobile");
        CNN lightweightModel = CNNBuilder.createLightweightArchitecture(2);
        lightweightModel.compile(new Adam(0.001), new CategoricalCrossentropy());
        System.out.println("Lightweight model created with " + lightweightModel.getTotalParameters() + " parameters\n");
        
        // Example 4: Create a deep architecture for complex analysis
        System.out.println("Example 4: Creating deep architecture for complex analysis");
        CNN deepModel = CNNBuilder.createDeepArchitecture(5);
        deepModel.compile(new Adam(0.0001), new CategoricalCrossentropy());
        System.out.println("Deep model created with " + deepModel.getTotalParameters() + " parameters\n");
        
        // Example 5: Simulate image loading and prediction
        System.out.println("Example 5: Image loading and prediction simulation");
        try {
            // Create a dummy tensor for demonstration
            Tensor dummyImage = Tensor.random(1, 224, 224, 3);
            System.out.println("Dummy medical image tensor created with shape: [1, 224, 224, 3]");
            
            // Make prediction (this will use random weights since model is not trained)
            Tensor predictionResult = chestXRayModel.predict(dummyImage);
            System.out.println("Prediction completed. Output shape: " + java.util.Arrays.toString(predictionResult.getShape()));
            
        } catch (Exception e) {
            System.out.println("Note: Prediction simulation completed (model not trained)");
        }
        
        System.out.println("\n============================");
        System.out.println("Quick Start Example Completed!");
        System.out.println("\nNext Steps:");
        System.out.println("1. Prepare your medical image dataset");
        System.out.println("2. Train the model on your data");
        System.out.println("3. Evaluate performance on validation set");
        System.out.println("4. Use the trained model for inference");
        System.out.println("\nFor more examples, see the examples package.");
    }
}
