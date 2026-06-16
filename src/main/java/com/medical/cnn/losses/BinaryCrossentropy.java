package com.medical.cnn.losses;

import com.medical.cnn.core.Tensor;

/**
 * Binary Cross-Entropy Loss
 * For binary classification tasks
 * 
 * @author AmirHosseinRasti
 */
public class BinaryCrossentropy implements LossFunction {
    private double epsilon;
    
    public BinaryCrossentropy() {
        this(1e-7);
    }
    
    public BinaryCrossentropy(double epsilon) {
        this.epsilon = epsilon;
    }
    
    @Override
    public double compute(Tensor predictions, Tensor targets) {
        int batchSize = predictions.getShape()[0];
        
        double totalLoss = 0;
        
        for (int i = 0; i < batchSize; i++) {
            double pred = Math.max(predictions.get(i, 0), epsilon);
            double predClipped = Math.min(pred, 1 - epsilon);
            double target = targets.get(i, 0);
            
            double sampleLoss = -target * Math.log(predClipped) - (1 - target) * Math.log(1 - predClipped);
            totalLoss += sampleLoss;
        }
        
        return totalLoss / batchSize;
    }
    
    @Override
    public Tensor gradient(Tensor predictions, Tensor targets) {
        int batchSize = predictions.getShape()[0];
        
        Tensor gradient = new Tensor(batchSize, 1);
        
        for (int i = 0; i < batchSize; i++) {
            double pred = Math.max(predictions.get(i, 0), epsilon);
            double predClipped = Math.min(pred, 1 - epsilon);
            double target = targets.get(i, 0);
            
            double grad = (predClipped - target) / (predClipped * (1 - predClipped));
            gradient.set(grad, i, 0);
        }
        
        return gradient.divide(batchSize);
    }
    
    @Override
    public String getName() {
        return "BinaryCrossentropy";
    }
}
