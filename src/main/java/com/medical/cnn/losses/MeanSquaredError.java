package com.medical.cnn.losses;

import com.medical.cnn.core.Tensor;

/**
 * Mean Squared Error Loss
 * For regression tasks
 * 
 * @author AmirHosseinRasti
 */
public class MeanSquaredError implements LossFunction {
    
    public MeanSquaredError() {
    }
    
    @Override
    public double compute(Tensor predictions, Tensor targets) {
        int batchSize = predictions.getShape()[0];
        int outputSize = 1;
        for (int i = 1; i < predictions.getShape().length; i++) {
            outputSize *= predictions.getShape()[i];
        }
        
        double totalLoss = 0;
        
        for (int i = 0; i < batchSize; i++) {
            double sampleLoss = 0;
            for (int j = 0; j < outputSize; j++) {
                double pred = predictions.get(i, j);
                double target = targets.get(i, j);
                double diff = pred - target;
                sampleLoss += diff * diff;
            }
            totalLoss += sampleLoss / outputSize;
        }
        
        return totalLoss / batchSize;
    }
    
    @Override
    public Tensor gradient(Tensor predictions, Tensor targets) {
        int batchSize = predictions.getShape()[0];
        int outputSize = 1;
        for (int i = 1; i < predictions.getShape().length; i++) {
            outputSize *= predictions.getShape()[i];
        }
        
        Tensor gradient = new Tensor(predictions.getShape());
        
        for (int i = 0; i < batchSize; i++) {
            for (int j = 0; j < outputSize; j++) {
                double pred = predictions.get(i, j);
                double target = targets.get(i, j);
                double grad = 2 * (pred - target) / outputSize;
                gradient.set(grad, i, j);
            }
        }
        
        return gradient.divide(batchSize);
    }
    
    @Override
    public String getName() {
        return "MeanSquaredError";
    }
}
