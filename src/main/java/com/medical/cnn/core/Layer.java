package com.medical.cnn.core;

/**
 * Base interface for all neural network layers
 * 
 * @author AmirHosseinRasti
 */
public interface Layer {
    
    /**
     * Forward pass through the layer
     * @param input Input tensor
     * @return Output tensor
     */
    Tensor forward(Tensor input);
    
    /**
     * Backward pass for gradient computation
     * @param gradient Gradient from next layer
     * @return Gradient for previous layer
     */
    Tensor backward(Tensor gradient);
    
    /**
     * Update layer parameters using computed gradients
     * @param learningRate Learning rate for optimization
     */
    void update(double learningRate);
    
    /**
     * Get the output shape of this layer
     * @param inputShape Input tensor shape
     * @return Output tensor shape
     */
    int[] getOutputShape(int[] inputShape);
    
    /**
     * Get the number of trainable parameters in this layer
     * @return Number of parameters
     */
    int getParameterCount();
    
    /**
     * Set training mode (affects dropout, batch norm, etc.)
     * @param training True if in training mode
     */
    void setTraining(boolean training);
    
    /**
     * Get layer name/type
     * @return Layer name
     */
    String getName();
}
