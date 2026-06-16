package com.medical.cnn.layers;

import com.medical.cnn.core.Layer;
import com.medical.cnn.core.Tensor;

import java.util.Random;

/**
 * Dropout Layer for regularization
 * Randomly sets units to 0 during training to prevent overfitting
 * 
 * @author AmirHosseinRasti
 */
public class Dropout implements Layer {
    private double rate;
    private boolean training;
    private Random random;
    
    private Tensor mask;
    private int[] outputShape;
    
    public Dropout(double rate) {
        this.rate = Math.max(0, Math.min(1, rate));
        this.training = true;
        this.random = new Random();
    }
    
    @Override
    public Tensor forward(Tensor input) {
        this.outputShape = input.getShape();
        
        if (!training) {
            // During inference, scale output instead of dropping
            return input.multiply(1 - rate);
        }
        
        // Create dropout mask
        this.mask = new Tensor(outputShape);
        double[] maskData = mask.getData();
        double[] inputData = input.getData();
        double[] outputData = new double[inputData.length];
        
        double scale = 1.0 / (1.0 - rate);
        
        for (int i = 0; i < inputData.length; i++) {
            boolean keep = random.nextDouble() > rate;
            maskData[i] = keep ? scale : 0;
            outputData[i] = keep ? inputData[i] * scale : 0;
        }
        
        return new Tensor(outputData, outputShape);
    }
    
    @Override
    public Tensor backward(Tensor gradient) {
        if (!training) {
            return gradient.multiply(1 - rate);
        }
        
        // Apply mask to gradient
        double[] maskData = mask.getData();
        double[] gradientData = gradient.getData();
        double[] outputData = new double[gradientData.length];
        
        for (int i = 0; i < gradientData.length; i++) {
            outputData[i] = gradientData[i] * maskData[i];
        }
        
        return new Tensor(outputData, outputShape);
    }
    
    @Override
    public void update(double learningRate) {
        // No parameters to update
    }
    
    @Override
    public int[] getOutputShape(int[] inputShape) {
        return inputShape.clone();
    }
    
    @Override
    public int getParameterCount() {
        return 0;
    }
    
    @Override
    public void setTraining(boolean training) {
        this.training = training;
    }
    
    @Override
    public String getName() {
        return "Dropout(" + rate + ")";
    }
}
