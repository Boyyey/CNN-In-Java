package com.medical.cnn.layers;

import com.medical.cnn.core.Layer;
import com.medical.cnn.core.Tensor;

/**
 * Flatten Layer
 * Reshapes input tensor to 1D vector (per sample)
 * 
 * @author AmirHosseinRasti
 */
public class Flatten implements Layer {
    private int[] inputShape;
    private int[] outputShape;
    
    public Flatten() {
    }
    
    @Override
    public Tensor forward(Tensor input) {
        this.inputShape = input.getShape();
        
        int batchSize = inputShape[0];
        int flattenedDim = 1;
        for (int i = 1; i < inputShape.length; i++) {
            flattenedDim *= inputShape[i];
        }
        
        this.outputShape = new int[]{batchSize, flattenedDim};
        
        return input.reshape(outputShape);
    }
    
    @Override
    public Tensor backward(Tensor gradient) {
        return gradient.reshape(inputShape);
    }
    
    @Override
    public void update(double learningRate) {
        // No parameters to update
    }
    
    @Override
    public int[] getOutputShape(int[] inputShape) {
        int batchSize = inputShape[0];
        int flattenedDim = 1;
        for (int i = 1; i < inputShape.length; i++) {
            flattenedDim *= inputShape[i];
        }
        return new int[]{batchSize, flattenedDim};
    }
    
    @Override
    public int getParameterCount() {
        return 0;
    }
    
    @Override
    public void setTraining(boolean training) {
        // Flatten has no training mode
    }
    
    @Override
    public String getName() {
        return "Flatten";
    }
}
