package com.medical.cnn.layers;

import com.medical.cnn.core.Layer;
import com.medical.cnn.core.Tensor;

/**
 * Activation Layer for neural networks
 * Supports various activation functions: ReLU, Sigmoid, Tanh, Softmax, etc.
 * 
 * @author AmirHosseinRasti
 */
public class Activation implements Layer {
    public enum Type {
        RELU, LEAKY_RELU, SIGMOID, TANH, SOFTMAX, SWISH, ELU
    }
    
    private Type type;
    private Tensor lastOutput;
    private int[] outputShape;
    
    public Activation(Type type) {
        this.type = type;
    }
    
    public Activation(String typeName) {
        this.type = Type.valueOf(typeName.toUpperCase());
    }
    
    @Override
    public Tensor forward(Tensor input) {
        this.lastOutput = input.copy();
        this.outputShape = input.getShape();
        
        Tensor output = new Tensor(outputShape);
        double[] inputData = input.getData();
        double[] outputData = output.getData();
        
        switch (type) {
            case RELU:
                for (int i = 0; i < inputData.length; i++) {
                    outputData[i] = Math.max(0, inputData[i]);
                }
                break;
                
            case LEAKY_RELU:
                for (int i = 0; i < inputData.length; i++) {
                    outputData[i] = inputData[i] > 0 ? inputData[i] : 0.01 * inputData[i];
                }
                break;
                
            case SIGMOID:
                for (int i = 0; i < inputData.length; i++) {
                    outputData[i] = 1.0 / (1.0 + Math.exp(-inputData[i]));
                }
                break;
                
            case TANH:
                for (int i = 0; i < inputData.length; i++) {
                    outputData[i] = Math.tanh(inputData[i]);
                }
                break;
                
            case SOFTMAX:
                // Softmax is applied per sample (assuming shape [batch, classes])
                int batchSize = outputShape[0];
                int numClasses = outputShape[1];
                for (int b = 0; b < batchSize; b++) {
                    double max = Double.NEGATIVE_INFINITY;
                    for (int c = 0; c < numClasses; c++) {
                        max = Math.max(max, inputData[b * numClasses + c]);
                    }
                    
                    double sum = 0;
                    for (int c = 0; c < numClasses; c++) {
                        double exp = Math.exp(inputData[b * numClasses + c] - max);
                        outputData[b * numClasses + c] = exp;
                        sum += exp;
                    }
                    
                    for (int c = 0; c < numClasses; c++) {
                        outputData[b * numClasses + c] /= sum;
                    }
                }
                break;
                
            case SWISH:
                for (int i = 0; i < inputData.length; i++) {
                    double sigmoid = 1.0 / (1.0 + Math.exp(-inputData[i]));
                    outputData[i] = inputData[i] * sigmoid;
                }
                break;
                
            case ELU:
                for (int i = 0; i < inputData.length; i++) {
                    outputData[i] = inputData[i] > 0 ? inputData[i] : Math.exp(inputData[i]) - 1;
                }
                break;
        }
        
        return output;
    }
    
    @Override
    public Tensor backward(Tensor gradient) {
        Tensor inputGrad = new Tensor(outputShape);
        double[] lastOutputData = lastOutput.getData();
        double[] inputData = lastOutput.getData();
        double[] gradientData = gradient.getData();
        double[] inputGradData = inputGrad.getData();
        
        switch (type) {
            case RELU:
                for (int i = 0; i < inputData.length; i++) {
                    inputGradData[i] = inputData[i] > 0 ? gradientData[i] : 0;
                }
                break;
                
            case LEAKY_RELU:
                for (int i = 0; i < inputData.length; i++) {
                    inputGradData[i] = inputData[i] > 0 ? gradientData[i] : 0.01 * gradientData[i];
                }
                break;
                
            case SIGMOID:
                for (int i = 0; i < inputData.length; i++) {
                    double sig = 1.0 / (1.0 + Math.exp(-inputData[i]));
                    inputGradData[i] = gradientData[i] * sig * (1 - sig);
                }
                break;
                
            case TANH:
                for (int i = 0; i < inputData.length; i++) {
                    double tanh = Math.tanh(inputData[i]);
                    inputGradData[i] = gradientData[i] * (1 - tanh * tanh);
                }
                break;
                
            case SOFTMAX:
                // Softmax derivative: (jacobian - output * output.T) * gradient
                int batchSize = outputShape[0];
                int numClasses = outputShape[1];
                for (int b = 0; b < batchSize; b++) {
                    for (int i = 0; i < numClasses; i++) {
                        double sum = 0;
                        for (int j = 0; j < numClasses; j++) {
                            double s_i = inputData[b * numClasses + i];
                            double s_j = inputData[b * numClasses + j];
                            double kronecker = (i == j) ? 1 : 0;
                            sum += (kronecker - s_i) * s_j * gradientData[b * numClasses + j];
                        }
                        inputGradData[b * numClasses + i] = sum;
                    }
                }
                break;
                
            case SWISH:
                for (int i = 0; i < inputData.length; i++) {
                    double sigmoid = 1.0 / (1.0 + Math.exp(-inputData[i]));
                    inputGradData[i] = gradientData[i] * (sigmoid + inputData[i] * sigmoid * (1 - sigmoid));
                }
                break;
                
            case ELU:
                for (int i = 0; i < inputData.length; i++) {
                    if (inputData[i] > 0) {
                        inputGradData[i] = gradientData[i];
                    } else {
                        inputGradData[i] = gradientData[i] * Math.exp(inputData[i]);
                    }
                }
                break;
        }
        
        return inputGrad;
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
        // Activation has no training mode
    }
    
    @Override
    public String getName() {
        return "Activation(" + type + ")";
    }
}
