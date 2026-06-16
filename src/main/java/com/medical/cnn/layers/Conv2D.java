package com.medical.cnn.layers;

import com.medical.cnn.core.Layer;
import com.medical.cnn.core.Tensor;

/**
 * 2D Convolutional Layer for CNN
 * Implements convolution operation with optional bias
 * 
 * @author AmirHosseinRasti
 */
public class Conv2D implements Layer {
    private int filters;
    private int kernelSize;
    private int stride;
    private String padding;
    private boolean useBias;
    
    private Tensor weights;
    private Tensor bias;
    private Tensor weightGradients;
    private Tensor biasGradients;
    
    private Tensor lastInput;
    private int[] inputShape;
    private int[] outputShape;
    
    private boolean training;
    
    public Conv2D(int filters, int kernelSize, int stride, String padding, boolean useBias) {
        this.filters = filters;
        this.kernelSize = kernelSize;
        this.stride = stride;
        this.padding = padding.toLowerCase();
        this.useBias = useBias;
        this.training = true;
    }
    
    public Conv2D(int filters, int kernelSize, int stride, String padding) {
        this(filters, kernelSize, stride, padding, true);
    }
    
    @Override
    public Tensor forward(Tensor input) {
        this.lastInput = input.copy();
        this.inputShape = input.getShape();
        
        int batchSize = inputShape[0];
        int height = inputShape[1];
        int width = inputShape[2];
        int channels = inputShape[3];
        
        // Calculate output dimensions
        int[] paddedShape = getPaddedShape(height, width);
        int outHeight = (paddedShape[0] - kernelSize) / stride + 1;
        int outWidth = (paddedShape[1] - kernelSize) / stride + 1;
        
        this.outputShape = new int[]{batchSize, outHeight, outWidth, filters};
        
        // Initialize weights if first forward pass
        if (weights == null) {
            initializeWeights(channels);
        }
        
        Tensor output = Tensor.zeros(outputShape);
        
        // Perform convolution
        for (int b = 0; b < batchSize; b++) {
            for (int f = 0; f < filters; f++) {
                for (int oh = 0; oh < outHeight; oh++) {
                    for (int ow = 0; ow < outWidth; ow++) {
                        double sum = useBias ? bias.get(f) : 0;
                        
                        for (int c = 0; c < channels; c++) {
                            for (int kh = 0; kh < kernelSize; kh++) {
                                for (int kw = 0; kw < kernelSize; kw++) {
                                    int ih = oh * stride + kh - getPaddingTop();
                                    int iw = ow * stride + kw - getPaddingLeft();
                                    
                                    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                                        double inputVal = input.get(b, ih, iw, c);
                                        double weightVal = weights.get(kh, kw, c, f);
                                        sum += inputVal * weightVal;
                                    }
                                }
                            }
                        }
                        
                        output.set(sum, b, oh, ow, f);
                    }
                }
            }
        }
        
        return output;
    }
    
    @Override
    public Tensor backward(Tensor gradient) {
        Tensor inputGrad = Tensor.zeros(inputShape);
        
        int batchSize = inputShape[0];
        int height = inputShape[1];
        int width = inputShape[2];
        int channels = inputShape[3];
        
        int outHeight = outputShape[1];
        int outWidth = outputShape[2];
        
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
        
        // Compute gradients
        for (int b = 0; b < batchSize; b++) {
            for (int f = 0; f < filters; f++) {
                for (int oh = 0; oh < outHeight; oh++) {
                    for (int ow = 0; ow < outWidth; ow++) {
                        double gradVal = gradient.get(b, oh, ow, f);
                        
                        if (useBias) {
                            biasGradients.getData()[f] += gradVal;
                        }
                        
                        for (int c = 0; c < channels; c++) {
                            for (int kh = 0; kh < kernelSize; kh++) {
                                for (int kw = 0; kw < kernelSize; kw++) {
                                    int ih = oh * stride + kh - getPaddingTop();
                                    int iw = ow * stride + kw - getPaddingLeft();
                                    
                                    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                                        double inputVal = lastInput.get(b, ih, iw, c);
                                        
                                        // Weight gradient
                                        double currentWeightGrad = weightGradients.get(kh, kw, c, f);
                                        weightGradients.set(currentWeightGrad + inputVal * gradVal, kh, kw, c, f);
                                        
                                        // Input gradient
                                        double weightVal = weights.get(kh, kw, c, f);
                                        double currentInputGrad = inputGrad.get(b, ih, iw, c);
                                        inputGrad.set(currentInputGrad + weightVal * gradVal, b, ih, iw, c);
                                    }
                                }
                            }
                        }
                    }
                }
            }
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
        int height = inputShape[1];
        int width = inputShape[2];
        int[] paddedShape = getPaddedShape(height, width);
        int outHeight = (paddedShape[0] - kernelSize) / stride + 1;
        int outWidth = (paddedShape[1] - kernelSize) / stride + 1;
        return new int[]{inputShape[0], outHeight, outWidth, filters};
    }
    
    @Override
    public int getParameterCount() {
        int weightCount = kernelSize * kernelSize * inputShape[3] * filters;
        int biasCount = useBias ? filters : 0;
        return weightCount + biasCount;
    }
    
    @Override
    public void setTraining(boolean training) {
        this.training = training;
    }
    
    @Override
    public String getName() {
        return "Conv2D";
    }
    
    private void initializeWeights(int inputChannels) {
        // He initialization
        double stdDev = Math.sqrt(2.0 / (kernelSize * kernelSize * inputChannels));
        weights = Tensor.randomNormal(kernelSize, kernelSize, inputChannels, filters).multiply(stdDev);
        
        if (useBias) {
            bias = Tensor.zeros(filters);
        }
    }
    
    private int[] getPaddedShape(int height, int width) {
        if (padding.equals("valid")) {
            return new int[]{height, width};
        } else if (padding.equals("same")) {
            int padH = ((height - 1) * stride + kernelSize - height) / 2;
            int padW = ((width - 1) * stride + kernelSize - width) / 2;
            return new int[]{height + 2 * padH, width + 2 * padW};
        }
        return new int[]{height, width};
    }
    
    private int getPaddingTop() {
        if (padding.equals("same")) {
            return kernelSize / 2;
        }
        return 0;
    }
    
    private int getPaddingLeft() {
        if (padding.equals("same")) {
            return kernelSize / 2;
        }
        return 0;
    }
}
