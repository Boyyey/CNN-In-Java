package com.medical.cnn.layers;

import com.medical.cnn.core.Layer;
import com.medical.cnn.core.Tensor;

/**
 * Batch Normalization Layer
 * Normalizes layer inputs to reduce internal covariate shift
 * 
 * @author AmirHosseinRasti
 */
public class BatchNormalization implements Layer {
    private double epsilon;
    private double momentum;
    
    private Tensor gamma;  // Scale parameter
    private Tensor beta;   // Shift parameter
    private Tensor movingMean;
    private Tensor movingVariance;
    
    private Tensor gammaGradients;
    private Tensor betaGradients;
    
    private Tensor normalized;
    private int[] inputShape;
    private int[] outputShape;
    
    private boolean training;
    
    public BatchNormalization(double epsilon, double momentum) {
        this.epsilon = epsilon;
        this.momentum = momentum;
        this.training = true;
    }
    
    public BatchNormalization() {
        this(1e-5, 0.9);
    }
    
    @Override
    public Tensor forward(Tensor input) {
        this.inputShape = input.getShape();
        this.outputShape = inputShape.clone();
        
        int batchSize = inputShape[0];
        int numFeatures = 1;
        for (int i = 1; i < inputShape.length; i++) {
            numFeatures *= inputShape[i];
        }
        
        // Initialize parameters if first forward pass
        if (gamma == null) {
            gamma = Tensor.ones(numFeatures);
            beta = Tensor.zeros(numFeatures);
            movingMean = Tensor.zeros(numFeatures);
            movingVariance = Tensor.ones(numFeatures);
        }
        
        // Reshape for batch norm
        Tensor reshapedInput = input.reshape(batchSize, numFeatures);
        
        Tensor mean;
        Tensor variance;
        
        if (training) {
            // Compute batch mean
            mean = reshapedInput.sum(0).divide(batchSize);
            
            // Compute batch variance
            Tensor centered = reshapedInput.subtract(mean); // Broadcasting
            Tensor squared = centered.multiply(centered);
            variance = squared.sum(0).divide(batchSize);
            
            // Update moving averages
            double[] meanData = mean.getData();
            double[] varData = variance.getData();
            double[] movingMeanData = movingMean.getData();
            double[] movingVarData = movingVariance.getData();
            
            for (int i = 0; i < numFeatures; i++) {
                movingMeanData[i] = momentum * movingMeanData[i] + (1 - momentum) * meanData[i];
                movingVarData[i] = momentum * movingVarData[i] + (1 - momentum) * varData[i];
            }
        } else {
            // Use moving averages during inference
            mean = movingMean.copy();
            variance = movingVariance.copy();
        }
        
        // Normalize
        Tensor stdDev = Tensor.zeros(variance.getShape());
        double[] varData = variance.getData();
        double[] stdDevData = stdDev.getData();
        for (int i = 0; i < varData.length; i++) {
            stdDevData[i] = Math.sqrt(varData[i] + epsilon);
        }
        
        Tensor centered = reshapedInput.subtract(mean);
        this.normalized = new Tensor(centered.getShape());
        double[] centeredData = centered.getData();
        double[] normData = normalized.getData();
        for (int i = 0; i < centeredData.length; i++) {
            normData[i] = centeredData[i] / stdDevData[i % stdDevData.length];
        }
        
        // Scale and shift
        Tensor scaled = normalized.multiply(gamma);
        Tensor output = scaled.add(beta);
        
        return output.reshape(outputShape);
    }
    
    @Override
    public Tensor backward(Tensor gradient) {
        int batchSize = inputShape[0];
        int numFeatures = 1;
        for (int i = 1; i < inputShape.length; i++) {
            numFeatures *= inputShape[i];
        }
        
        Tensor reshapedGradient = gradient.reshape(batchSize, numFeatures);
        
        // Initialize gradients if needed
        if (gammaGradients == null) {
            gammaGradients = Tensor.zeros(numFeatures);
            betaGradients = Tensor.zeros(numFeatures);
        }
        
        // Reset gradients
        for (int i = 0; i < gammaGradients.getSize(); i++) {
            gammaGradients.getData()[i] = 0;
        }
        for (int i = 0; i < betaGradients.getSize(); i++) {
            betaGradients.getData()[i] = 0;
        }
        
        // Compute gradients
        double[] gammaData = gamma.getData();
        double[] normData = normalized.getData();
        double[] gradData = reshapedGradient.getData();
        double[] gammaGradData = gammaGradients.getData();
        double[] betaGradData = betaGradients.getData();
        
        // Beta gradient: sum of gradients
        for (int i = 0; i < numFeatures; i++) {
            double sum = 0;
            for (int b = 0; b < batchSize; b++) {
                sum += gradData[b * numFeatures + i];
            }
            betaGradData[i] = sum;
        }
        
        // Gamma gradient: sum of (gradient * normalized)
        for (int i = 0; i < numFeatures; i++) {
            double sum = 0;
            for (int b = 0; b < batchSize; b++) {
                sum += gradData[b * numFeatures + i] * normData[b * numFeatures + i];
            }
            gammaGradData[i] = sum;
        }
        
        // Input gradient
        Tensor inputGrad = new Tensor(batchSize, numFeatures);
        double[] inputGradData = inputGrad.getData();
        
        for (int i = 0; i < numFeatures; i++) {
            double sumGrad = 0;
            double sumGradNorm = 0;
            
            for (int b = 0; b < batchSize; b++) {
                sumGrad += gradData[b * numFeatures + i];
                sumGradNorm += gradData[b * numFeatures + i] * normData[b * numFeatures + i];
            }
            
            for (int b = 0; b < batchSize; b++) {
                double grad = gradData[b * numFeatures + i];
                double norm = normData[b * numFeatures + i];
                
                inputGradData[b * numFeatures + i] = gammaData[i] * 
                    (grad - sumGrad / batchSize - norm * sumGradNorm / batchSize) / batchSize;
            }
        }
        
        return inputGrad.reshape(inputShape);
    }
    
    @Override
    public void update(double learningRate) {
        // Update gamma
        double[] gammaData = gamma.getData();
        double[] gammaGradData = gammaGradients.getData();
        for (int i = 0; i < gammaData.length; i++) {
            gammaData[i] -= learningRate * gammaGradData[i];
        }
        
        // Update beta
        double[] betaData = beta.getData();
        double[] betaGradData = betaGradients.getData();
        for (int i = 0; i < betaData.length; i++) {
            betaData[i] -= learningRate * betaGradData[i];
        }
    }
    
    @Override
    public int[] getOutputShape(int[] inputShape) {
        return inputShape.clone();
    }
    
    @Override
    public int getParameterCount() {
        return gamma != null ? gamma.getSize() * 2 : 0;
    }
    
    @Override
    public void setTraining(boolean training) {
        this.training = training;
    }
    
    @Override
    public String getName() {
        return "BatchNormalization";
    }
}
