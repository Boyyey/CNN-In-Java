package com.medical.cnn.core;

import com.medical.cnn.layers.*;
import com.medical.cnn.optimizers.Optimizer;
import com.medical.cnn.losses.LossFunction;

import java.util.ArrayList;
import java.util.List;

/**
 * Main CNN Model Class
 * Manages layers, training, and inference
 * 
 * @author AmirHosseinRasti
 */
public class CNN {
    private List<Layer> layers;
    private Optimizer optimizer;
    private LossFunction lossFunction;
    private boolean compiled;
    
    private double trainingLoss;
    private double validationLoss;
    private double trainingAccuracy;
    private double validationAccuracy;
    
    public CNN() {
        this.layers = new ArrayList<>();
        this.compiled = false;
    }
    
    public void addLayer(Layer layer) {
        layers.add(layer);
    }
    
    public void compile(Optimizer optimizer, LossFunction lossFunction) {
        this.optimizer = optimizer;
        this.lossFunction = lossFunction;
        this.compiled = true;
    }
    
    public Tensor forward(Tensor input) {
        if (!compiled) {
            throw new IllegalStateException("Model must be compiled before use");
        }
        
        Tensor output = input;
        for (Layer layer : layers) {
            output = layer.forward(output);
        }
        return output;
    }
    
    public Tensor predict(Tensor input) {
        // Set all layers to inference mode
        for (Layer layer : layers) {
            layer.setTraining(false);
        }
        
        return forward(input);
    }
    
    public void train(Tensor trainData, Tensor trainLabels, int epochs, int batchSize) {
        train(trainData, trainLabels, epochs, batchSize, null, null);
    }
    
    public void train(Tensor trainData, Tensor trainLabels, int epochs, int batchSize, 
                     Tensor valData, Tensor valLabels) {
        if (!compiled) {
            throw new IllegalStateException("Model must be compiled before training");
        }
        
        int numSamples = trainData.getShape()[0];
        int numBatches = (int) Math.ceil((double) numSamples / batchSize);
        
        System.out.println("Starting training...");
        System.out.println("Samples: " + numSamples + ", Batches: " + numBatches + ", Epochs: " + epochs);
        
        for (int epoch = 0; epoch < epochs; epoch++) {
            long epochStart = System.currentTimeMillis();
            
            // Set layers to training mode
            for (Layer layer : layers) {
                layer.setTraining(true);
            }
            
            double epochLoss = 0;
            int correctPredictions = 0;
            
            // Shuffle training data
            int[] indices = shuffleIndices(numSamples);
            
            for (int batch = 0; batch < numBatches; batch++) {
                int startIdx = batch * batchSize;
                int endIdx = Math.min(startIdx + batchSize, numSamples);
                int currentBatchSize = endIdx - startIdx;
                
                // Get batch data
                Tensor batchData = getBatch(trainData, indices, startIdx, endIdx);
                Tensor batchLabels = getBatch(trainLabels, indices, startIdx, endIdx);
                
                // Forward pass
                Tensor predictions = forward(batchData);
                
                // Compute loss
                double loss = lossFunction.compute(predictions, batchLabels);
                epochLoss += loss;
                
                // Compute accuracy
                correctPredictions += countCorrect(predictions, batchLabels);
                
                // Backward pass
                Tensor lossGradient = lossFunction.gradient(predictions, batchLabels);
                Tensor gradient = lossGradient;
                
                for (int i = layers.size() - 1; i >= 0; i--) {
                    gradient = layers.get(i).backward(gradient);
                }
                
                // Update parameters
                double learningRate = optimizer.getLearningRate(epoch);
                for (Layer layer : layers) {
                    layer.update(learningRate);
                }
                
                if (batch % 10 == 0) {
                    System.out.printf("Epoch %d/%d, Batch %d/%d, Loss: %.4f%n", 
                        epoch + 1, epochs, batch + 1, numBatches, loss);
                }
            }
            
            // Compute epoch metrics
            trainingLoss = epochLoss / numBatches;
            trainingAccuracy = (double) correctPredictions / numSamples * 100;
            
            // Validation
            if (valData != null && valLabels != null) {
                validate(valData, valLabels);
            }
            
            long epochTime = System.currentTimeMillis() - epochStart;
            System.out.printf("Epoch %d/%d completed in %dms - Loss: %.4f, Acc: %.2f%%", 
                epoch + 1, epochs, epochTime, trainingLoss, trainingAccuracy);
            
            if (valData != null) {
                System.out.printf(", Val Loss: %.4f, Val Acc: %.2f%%", validationLoss, validationAccuracy);
            }
            System.out.println();
        }
        
        System.out.println("Training completed!");
    }
    
    private void validate(Tensor valData, Tensor valLabels) {
        // Set layers to inference mode
        for (Layer layer : layers) {
            layer.setTraining(false);
        }
        
        int numSamples = valData.getShape()[0];
        double totalLoss = 0;
        int correctPredictions = 0;
        int batchSize = 32;
        int numBatches = (int) Math.ceil((double) numSamples / batchSize);
        
        for (int batch = 0; batch < numBatches; batch++) {
            int startIdx = batch * batchSize;
            int endIdx = Math.min(startIdx + batchSize, numSamples);
            
            Tensor batchData = getBatch(valData, null, startIdx, endIdx);
            Tensor batchLabels = getBatch(valLabels, null, startIdx, endIdx);
            
            Tensor predictions = forward(batchData);
            totalLoss += lossFunction.compute(predictions, batchLabels);
            correctPredictions += countCorrect(predictions, batchLabels);
        }
        
        validationLoss = totalLoss / numBatches;
        validationAccuracy = (double) correctPredictions / numSamples * 100;
    }
    
    private Tensor getBatch(Tensor data, int[] indices, int startIdx, int endIdx) {
        int[] dataShape = data.getShape();
        int batchSize = endIdx - startIdx;
        int[] batchShape = dataShape.clone();
        batchShape[0] = batchSize;
        
        Tensor batch = new Tensor(batchShape);
        
        for (int i = 0; i < batchSize; i++) {
            int srcIdx = (indices != null) ? indices[startIdx + i] : startIdx + i;
            
            // Copy data for this sample
            int sampleSize = 1;
            for (int j = 1; j < dataShape.length; j++) {
                sampleSize *= dataShape[j];
            }
            
            int srcOffset = srcIdx * sampleSize;
            int dstOffset = i * sampleSize;
            
            System.arraycopy(data.getData(), srcOffset, batch.getData(), dstOffset, sampleSize);
        }
        
        return batch;
    }
    
    private int[] shuffleIndices(int size) {
        int[] indices = new int[size];
        for (int i = 0; i < size; i++) {
            indices[i] = i;
        }
        
        // Fisher-Yates shuffle
        java.util.Random rand = new java.util.Random();
        for (int i = size - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1);
            int temp = indices[i];
            indices[i] = indices[j];
            indices[j] = temp;
        }
        
        return indices;
    }
    
    private int countCorrect(Tensor predictions, Tensor labels) {
        int batchSize = predictions.getShape()[0];
        int numClasses = predictions.getShape()[1];
        int correct = 0;
        
        for (int i = 0; i < batchSize; i++) {
            int predClass = 0;
            int trueClass = 0;
            double maxPred = Double.NEGATIVE_INFINITY;
            double maxTrue = Double.NEGATIVE_INFINITY;
            
            for (int j = 0; j < numClasses; j++) {
                double predVal = predictions.get(i, j);
                double trueVal = labels.get(i, j);
                
                if (predVal > maxPred) {
                    maxPred = predVal;
                    predClass = j;
                }
                
                if (trueVal > maxTrue) {
                    maxTrue = trueVal;
                    trueClass = j;
                }
            }
            
            if (predClass == trueClass) {
                correct++;
            }
        }
        
        return correct;
    }
    
    public int getTotalParameters() {
        int total = 0;
        for (Layer layer : layers) {
            total += layer.getParameterCount();
        }
        return total;
    }
    
    public double getTrainingLoss() {
        return trainingLoss;
    }
    
    public double getValidationLoss() {
        return validationLoss;
    }
    
    public double getTrainingAccuracy() {
        return trainingAccuracy;
    }
    
    public double getValidationAccuracy() {
        return validationAccuracy;
    }
    
    public List<Layer> getLayers() {
        return new ArrayList<>(layers);
    }
}
