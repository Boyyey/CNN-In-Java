package com.medical.cnn.examples;

import com.medical.cnn.core.CNN;
import com.medical.cnn.models.MedicalModels;
import com.medical.cnn.optimizers.Adam;
import com.medical.cnn.losses.CategoricalCrossentropy;

/**
 * Medical Model Examples
 * Demonstrates various pre-configured medical imaging models
 * 
 * @author AmirHosseinRasti
 */
public class MedicalModelExample {
    
    public static void main(String[] args) {
        System.out.println("MediCNN Medical Model Examples");
        System.out.println("================================\n");
        
        // Chest X-ray Pneumonia Detection
        System.out.println("1. Chest X-ray Pneumonia Detection Model");
        CNN chestXRayModel = MedicalModels.createChestXRayModel();
        chestXRayModel.compile(new Adam(0.0001), new CategoricalCrossentropy());
        System.out.println("   Classes: Normal, Pneumonia");
        System.out.println("   Input Size: 224x224x3");
        System.out.println("   Parameters: " + chestXRayModel.getTotalParameters());
        System.out.println("   Use Case: Detecting pneumonia from chest X-rays\n");
        
        // Brain MRI Tumor Classification
        System.out.println("2. Brain MRI Tumor Classification Model");
        CNN brainMRIModel = MedicalModels.createBrainMRIModel();
        brainMRIModel.compile(new Adam(0.0001), new CategoricalCrossentropy());
        System.out.println("   Classes: Glioma, Meningioma, Pituitary, No Tumor");
        System.out.println("   Input Size: 256x256x3");
        System.out.println("   Parameters: " + brainMRIModel.getTotalParameters());
        System.out.println("   Use Case: Classifying brain tumors from MRI scans\n");
        
        // Skin Cancer Detection
        System.out.println("3. Skin Cancer Detection Model");
        CNN skinCancerModel = MedicalModels.createSkinCancerModel();
        skinCancerModel.compile(new Adam(0.0001), new CategoricalCrossentropy());
        System.out.println("   Classes: Melanoma, BCC, SCC, Benign");
        System.out.println("   Input Size: 224x224x3");
        System.out.println("   Parameters: " + skinCancerModel.getTotalParameters());
        System.out.println("   Use Case: Detecting skin cancer from dermatological images\n");
        
        // Cell Counter
        System.out.println("4. Cell Detection and Counting Model");
        CNN cellCounterModel = MedicalModels.createCellCounterModel();
        cellCounterModel.compile(new Adam(0.001), new CategoricalCrossentropy());
        System.out.println("   Classes: Various cell types (configurable)");
        System.out.println("   Input Size: 128x128x3");
        System.out.println("   Parameters: " + cellCounterModel.getTotalParameters());
        System.out.println("   Use Case: Cell counting and classification in microscopy\n");
        
        // Diabetic Retinopathy Detection
        System.out.println("5. Diabetic Retinopathy Detection Model");
        CNN retinopathyModel = MedicalModels.createRetinopathyModel();
        retinopathyModel.compile(new Adam(0.0001), new CategoricalCrossentropy());
        System.out.println("   Classes: No DR, Mild, Moderate, Severe, Proliferative DR");
        System.out.println("   Input Size: 512x512x3");
        System.out.println("   Parameters: " + retinopathyModel.getTotalParameters());
        System.out.println("   Use Case: Screening for diabetic retinopathy\n");
        
        // COVID-19 Detection
        System.out.println("6. COVID-19 Detection from Chest X-rays");
        CNN covidModel = MedicalModels.createCOVID19Model();
        covidModel.compile(new Adam(0.0001), new CategoricalCrossentropy());
        System.out.println("   Classes: Normal, COVID-19, Pneumonia (other)");
        System.out.println("   Input Size: 224x224x3");
        System.out.println("   Parameters: " + covidModel.getTotalParameters());
        System.out.println("   Use Case: Detecting COVID-19 from chest X-rays\n");
        
        System.out.println("================================");
        System.out.println("Medical Model Examples Completed!");
        System.out.println("\nModel Selection Guide:");
        System.out.println("• Use Chest X-ray model for lung disease screening");
        System.out.println("• Use Brain MRI model for neurological diagnosis");
        System.out.println("• Use Skin Cancer model for dermatological analysis");
        System.out.println("• Use Cell Counter for laboratory automation");
        System.out.println("• Use Retinopathy model for ophthalmology screening");
        System.out.println("• Use COVID-19 model for infectious disease detection");
    }
}
