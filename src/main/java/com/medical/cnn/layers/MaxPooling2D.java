package com.medical.cnn.layers;

import com.medical.cnn.core.Layer;
import com.medical.cnn.core.Tensor;

/**
 * 2D Max Pooling Layer for CNN
 * Reduces spatial dimensions by taking maximum values in windows
 * 
 * @author AmirHosseinRasti
 */
public class MaxPooling2D implements Layer {
    private int poolSize;
    private int stride;
    
    private Tensor lastInput;
    private int[] inputShape;
    private int[] outputShape;
    
    private int[][][] maxIndices; // Store indices of max values for backprop
    
    public MaxPooling2D(int poolSize, int stride) {
        this.poolSize = poolSize;
        this.stride = stride;
    }
    
    public MaxPooling2D(int poolSize) {
        this(poolSize, poolSize);
    }
    
    @Override
    public Tensor forward(Tensor input) {
        this.lastInput = input.copy();
        this.inputShape = input.getShape();
        
        int batchSize = inputShape[0];
        int height = inputShape[1];
        int width = inputShape[2];
        int channels = inputShape[3];
        
        int outHeight = (height - poolSize) / stride + 1;
        int outWidth = (width - poolSize) / stride + 1;
        
        this.outputShape = new int[]{batchSize, outHeight, outWidth, channels};
        this.maxIndices = new int[batchSize][outHeight * outWidth * channels][2];
        
        Tensor output = Tensor.zeros(outputShape);
        
        for (int b = 0; b < batchSize; b++) {
            for (int c = 0; c < channels; c++) {
                int idx = 0;
                for (int oh = 0; oh < outHeight; oh++) {
                    for (int ow = 0; ow < outWidth; ow++) {
                        double maxVal = Double.NEGATIVE_INFINITY;
                        int maxI = 0, maxJ = 0;
                        
                        for (int ph = 0; ph < poolSize; ph++) {
                            for (int pw = 0; pw < poolSize; pw++) {
                                int ih = oh * stride + ph;
                                int iw = ow * stride + pw;
                                
                                if (ih < height && iw < width) {
                                    double val = input.get(b, ih, iw, c);
                                    if (val > maxVal) {
                                        maxVal = val;
                                        maxI = ih;
                                        maxJ = iw;
                                    }
                                }
                            }
                        }
                        
                        output.set(maxVal, b, oh, ow, c);
                        maxIndices[b][idx][0] = maxI;
                        maxIndices[b][idx][1] = maxJ;
                        idx++;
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
        int outHeight = outputShape[1];
        int outWidth = outputShape[2];
        int channels = inputShape[3];
        
        for (int b = 0; b < batchSize; b++) {
            int idx = 0;
            for (int c = 0; c < channels; c++) {
                for (int oh = 0; oh < outHeight; oh++) {
                    for (int ow = 0; ow < outWidth; ow++) {
                        double gradVal = gradient.get(b, oh, ow, c);
                        int maxI = maxIndices[b][idx][0];
                        int maxJ = maxIndices[b][idx][1];
                        
                        double currentGrad = inputGrad.get(b, maxI, maxJ, c);
                        inputGrad.set(currentGrad + gradVal, b, maxI, maxJ, c);
                        
                        idx++;
                    }
                }
            }
        }
        
        return inputGrad;
    }
    
    @Override
    public void update(double learningRate) {
        // No parameters to update
    }
    
    @Override
    public int[] getOutputShape(int[] inputShape) {
        int height = inputShape[1];
        int width = inputShape[2];
        int outHeight = (height - poolSize) / stride + 1;
        int outWidth = (width - poolSize) / stride + 1;
        return new int[]{inputShape[0], outHeight, outWidth, inputShape[3]};
    }
    
    @Override
    public int getParameterCount() {
        return 0;
    }
    
    @Override
    public void setTraining(boolean training) {
        // Pooling has no training mode
    }
    
    @Override
    public String getName() {
        return "MaxPooling2D";
    }
}
