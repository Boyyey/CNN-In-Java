package com.medical.cnn.losses;

import com.medical.cnn.core.Tensor;

/**
 * Categorical Cross-Entropy Loss
 * For multi-class classification with one-hot encoded labels
 * 
 * @author AmirHosseinRasti
 */
public class CategoricalCrossentropy implements LossFunction {
    private double epsilon;
    
    public CategoricalCrossentropy() {
        this(1e-7);
    }
    
    public CategoricalCrossentropy(double epsilon) {
        this.epsilon = epsilon;
    }
    
    @Override
    public double compute(Tensor predictions, Tensor targets) {
        int batchSize = predictions.getShape()[0];
        int numClasses = predictions.getShape()[1];
        
        double totalLoss = 0;
        
        for (int i = 0; i < batchSize; i++) {
            double sampleLoss = 0;
            for (int j = 0; j < numClasses; j++) {
                double pred = Math.max(predictions.get(i, j), epsilon);
                double target = targets.get(i, j);
                if (target > 0) {
                    sampleLoss -= target * Math.log(pred);
                }
            }
            totalLoss += sampleLoss;
        }
        
        return totalLoss / batchSize;
    }
    
    @Override
    public Tensor gradient(Tensor predictions, Tensor targets) {
        int batchSize = predictions.getShape()[0];
        int numClasses = predictions.getShape()[1];
        
        Tensor gradient = new Tensor(batchSize, numClasses);
        
        for (int i = 0; i < batchSize; i++) {
            for (int j = 0; j < numClasses; j++) {
                double pred = Math.max(predictions.get(i, j), epsilon);
                double target = targets.get(i, j);
                double grad = -target / pred;
                gradient.set(grad, i, j);
            }
        }
        
        return gradient.divide(batchSize);
    }
    
    @Override
    public String getName() {
        return "CategoricalCrossentropy";
    }
}
