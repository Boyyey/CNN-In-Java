package com.medical.cnn.core;

import com.medical.cnn.layers.*;

/**
 * Builder class for creating CNN architectures
 * Provides fluent API for building neural networks
 * 
 * @author AmirHosseinRasti
 */
public class CNNBuilder {
    private CNN model;
    
    public CNNBuilder(int height, int width, int channels) {
        this.model = new CNN();
    }
    
    public CNNBuilder addConv2D(int filters, int kernelSize, int stride, String padding) {
        Conv2D conv = new Conv2D(filters, kernelSize, stride, padding);
        model.addLayer(conv);
        return this;
    }
    
    public CNNBuilder addConv2D(int filters, int kernelSize) {
        return addConv2D(filters, kernelSize, 1, "same");
    }
    
    public CNNBuilder addMaxPooling2D(int poolSize, int stride) {
        MaxPooling2D pool = new MaxPooling2D(poolSize, stride);
        model.addLayer(pool);
        return this;
    }
    
    public CNNBuilder addMaxPooling2D(int poolSize) {
        return addMaxPooling2D(poolSize, poolSize);
    }
    
    public CNNBuilder addActivation(String type) {
        Activation activation = new Activation(type);
        model.addLayer(activation);
        return this;
    }
    
    public CNNBuilder addBatchNormalization() {
        BatchNormalization bn = new BatchNormalization();
        model.addLayer(bn);
        return this;
    }
    
    public CNNBuilder addDropout(double rate) {
        Dropout dropout = new Dropout(rate);
        model.addLayer(dropout);
        return this;
    }
    
    public CNNBuilder addFlatten() {
        Flatten flatten = new Flatten();
        model.addLayer(flatten);
        return this;
    }
    
    public CNNBuilder addDense(int units) {
        Dense dense = new Dense(units);
        model.addLayer(dense);
        return this;
    }
    
    public CNN build() {
        return model;
    }
    
    /**
     * Create a pre-configured medical image analysis architecture
     * @param numClasses Number of output classes
     * @return Configured CNN model
     */
    public static CNN createMedicalArchitecture(int numClasses) {
        CNNBuilder builder = new CNNBuilder(224, 224, 3);
        
        builder.addConv2D(32, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(32, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25)
               
               .addConv2D(64, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(64, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25)
               
               .addConv2D(128, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(128, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25)
               
               .addConv2D(256, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(256, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25)
               
               .addFlatten()
               .addDense(512)
               .addActivation("relu")
               .addBatchNormalization()
               .addDropout(0.5)
               .addDense(256)
               .addActivation("relu")
               .addBatchNormalization()
               .addDropout(0.5)
               .addDense(numClasses)
               .addActivation("softmax");
        
        return builder.build();
    }
    
    /**
     * Create a lightweight architecture for mobile/edge devices
     * @param numClasses Number of output classes
     * @return Configured lightweight CNN model
     */
    public static CNN createLightweightArchitecture(int numClasses) {
        CNNBuilder builder = new CNNBuilder(128, 128, 3);
        
        builder.addConv2D(16, 3, 1, "same")
               .addActivation("relu")
               .addMaxPooling2D(2)
               .addDropout(0.25)
               
               .addConv2D(32, 3, 1, "same")
               .addActivation("relu")
               .addMaxPooling2D(2)
               .addDropout(0.25)
               
               .addConv2D(64, 3, 1, "same")
               .addActivation("relu")
               .addMaxPooling2D(2)
               .addDropout(0.25)
               
               .addFlatten()
               .addDense(128)
               .addActivation("relu")
               .addDropout(0.5)
               .addDense(numClasses)
               .addActivation("softmax");
        
        return builder.build();
    }
    
    /**
     * Create a deep architecture for complex medical image analysis
     * @param numClasses Number of output classes
     * @return Configured deep CNN model
     */
    public static CNN createDeepArchitecture(int numClasses) {
        CNNBuilder builder = new CNNBuilder(256, 256, 3);
        
        // Block 1
        builder.addConv2D(64, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(64, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25);
        
        // Block 2
        builder.addConv2D(128, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(128, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25);
        
        // Block 3
        builder.addConv2D(256, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(256, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(256, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25);
        
        // Block 4
        builder.addConv2D(512, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(512, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(512, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25);
        
        // Block 5
        builder.addConv2D(512, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(512, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addConv2D(512, 3, 1, "same")
               .addActivation("relu")
               .addBatchNormalization()
               .addMaxPooling2D(2)
               .addDropout(0.25);
        
        // Classification head
        builder.addFlatten()
               .addDense(1024)
               .addActivation("relu")
               .addBatchNormalization()
               .addDropout(0.5)
               .addDense(512)
               .addActivation("relu")
               .addBatchNormalization()
               .addDropout(0.5)
               .addDense(numClasses)
               .addActivation("softmax");
        
        return builder.build();
    }
}
