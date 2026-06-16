package com.medical.cnn.losses;

import com.medical.cnn.core.Tensor;

/**
 * Base interface for loss functions
 * 
 * @author AmirHosseinRasti
 */
public interface LossFunction {
    
    /**
     * Compute the loss value
     * @param predictions Model predictions
     * @param targets Ground truth labels
     * @return Loss value
     */
    double compute(Tensor predictions, Tensor targets);
    
    /**
     * Compute the gradient of the loss with respect to predictions
     * @param predictions Model predictions
     * @param targets Ground truth labels
     * @return Gradient tensor
     */
    Tensor gradient(Tensor predictions, Tensor targets);
    
    /**
     * Get loss function name
     * @return Loss name
     */
    String getName();
}
