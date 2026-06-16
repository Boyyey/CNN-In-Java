package com.medical.cnn.layers;

import com.medical.cnn.core.Layer;
import com.medical.cnn.core.Tensor;

/**
 * Dense (Fully Connected) Layer
 * Standard neural network layer with weights and bias
 * 
 * @author AmirHosseinRasti
 */
public class Dense implements Layer {
    private int units;
    private boolean useBias;
    
    private Tensor weights;
    private Tensor bias;
    private Tensor weightGradients;
    private Tensor biasGradients;
    
    private Tensor lastInput;
    private int[] inputShape;
    private int[] outputShape;
    
    private boolean training;
    
    public Dense(int units, boolean useBias) {
        this.units = units;
        this.useBias = useBias;
        this.training = true;
    }
    
    public Dense(int units) {
        this(units, true);
    }
    
    @Override
    public Tensor forward(Tensor input) {
        this.lastInput = input.copy();
        this.inputShape = input.getShape();
        
        // Flatten input if needed
        Tensor flatInput = input;
        if (inputShape.length > 2) {
            flatInput = input.flatten();
            flatInput = flatInput.reshape(inputShape[0], -1);
        }
        
        int batchSize = flatInput.getShape()[0];
        int inputDim = flatInput.getShape()[1];
        
        this.outputShape = new int[]{batchSize, units};
        
        // Initialize weights if first forward pass
        if (weights == null) {
            initializeWeights(inputDim);
        }
        
        // Matrix multiplication: input * weights + bias
        Tensor output = flatInput.matmul(weights);
        
        if (useBias) {
            for (int b = 0; b < batchSize; b++) {
                for (int u = 0; u < units; u++) {
                    double val = output.get(b, u) + bias.get(u);
                    output.set(val, b, u);
                }
            }
        }
        
        return output;
    }
    
    @Override
    public Tensor backward(Tensor gradient) {
        Tensor flatInput = lastInput;
        if (inputShape.length > 2) {
            flatInput = lastInput.flatten();
            flatInput = flatInput.reshape(inputShape[0], -1);
        }
        
        int batchSize = flatInput.getShape()[0];
        int inputDim = flatInput.getShape()[1];
        
        // Initialize gradients if needed
        if (weightGradients == null) {
            weightGradients = Tensor.zeros(weights.getShape());
        }
        if (biasGradients == null && useBias) {
            biasGradients = Tensor.zeros(bias.getShape());
        }
        
        // Reset gradients
        for (int i = 0; i < weightGradients.getSize(); i++) {
            weightGradients.getData()[i] = 0;
        }
        if (useBias) {
            for (int i = 0; i < biasGradients.getSize(); i++) {
                biasGradients.getData()[i] = 0;
            }
        }
        
        // Compute weight gradients: input.T * gradient
        Tensor inputT = flatInput.transpose();
        Tensor weightGrad = inputT.matmul(gradient);
        
        // Compute input gradients: gradient * weights.T
        Tensor weightsT = weights.transpose();
        Tensor inputGrad = gradient.matmul(weightsT);
        
        // Store weight gradients
        for (int i = 0; i < weightGrad.getSize(); i++) {
            weightGradients.getData()[i] = weightGrad.getData()[i];
        }
        
        // Compute bias gradients
        if (useBias) {
            for (int u = 0; u < units; u++) {
                double sum = 0;
                for (int b = 0; b < batchSize; b++) {
                    sum += gradient.get(b, u);
                }
                biasGradients.set(sum, u);
            }
        }
        
        // Reshape input gradient to original input shape
        if (inputShape.length > 2) {
            return inputGrad.reshape(inputShape);
        }
        
        return inputGrad;
    }
    
    @Override
    public void update(double learningRate) {
        // Update weights
        double[] wData = weights.getData();
        double[] wGrad = weightGradients.getData();
        for (int i = 0; i < wData.length; i++) {
            wData[i] -= learningRate * wGrad[i];
        }
        
        // Update bias
        if (useBias) {
            double[] bData = bias.getData();
            double[] bGrad = biasGradients.getData();
            for (int i = 0; i < bData.length; i++) {
                bData[i] -= learningRate * bGrad[i];
            }
        }
    }
    
    @Override
    public int[] getOutputShape(int[] inputShape) {
        int flattenedDim = 1;
        for (int i = 1; i < inputShape.length; i++) {
            flattenedDim *= inputShape[i];
        }
        return new int[]{inputShape[0], units};
    }
    
    @Override
    public int getParameterCount() {
        int weightCount = weights != null ? weights.getSize() : 0;
        int biasCount = useBias ? units : 0;
        return weightCount + biasCount;
    }
    
    @Override
    public void setTraining(boolean training) {
        this.training = training;
    }
    
    @Override
    public String getName() {
        return "Dense";
    }
    
    private void initializeWeights(int inputDim) {
        // Xavier/Glorot initialization
        double stdDev = Math.sqrt(2.0 / (inputDim + units));
        weights = Tensor.randomNormal(inputDim, units).multiply(stdDev);
        
        if (useBias) {
            bias = Tensor.zeros(units);
        }
    }
}
