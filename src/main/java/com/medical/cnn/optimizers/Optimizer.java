package com.medical.cnn.optimizers;

/**
 * Base interface for optimizers
 * 
 * @author AmirHosseinRasti
 */
public interface Optimizer {
    
    /**
     * Get the learning rate for a given epoch
     * @param epoch Current epoch number
     * @return Learning rate
     */
    double getLearningRate(int epoch);
    
    /**
     * Set the base learning rate
     * @param learningRate Base learning rate
     */
    void setLearningRate(double learningRate);
    
    /**
     * Get optimizer name
     * @return Optimizer name
     */
    String getName();
}
