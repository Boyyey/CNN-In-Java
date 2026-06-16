package com.medical.cnn.image;

import com.medical.cnn.core.Tensor;

import java.util.Random;

/**
 * Medical Image Preprocessor
 * Applies various preprocessing techniques for medical images
 * 
 * @author AmirHosseinRasti
 */
public class ImagePreprocessor {
    
    private Random random;
    
    public ImagePreprocessor() {
        this.random = new Random();
    }
    
    /**
     * Normalize tensor values to [0, 1] range
     * @param tensor Input tensor
     * @return Normalized tensor
     */
    public static Tensor normalize(Tensor tensor) {
        double[] data = tensor.getData();
        double min = Double.MAX_VALUE;
        double max = Double.MIN_VALUE;
        
        for (double val : data) {
            min = Math.min(min, val);
            max = Math.max(max, val);
        }
        
        double range = max - min;
        if (range == 0) {
            range = 1;
        }
        
        Tensor normalized = new Tensor(tensor.getShape());
        double[] normData = normalized.getData();
        
        for (int i = 0; i < data.length; i++) {
            normData[i] = (data[i] - min) / range;
        }
        
        return normalized;
    }
    
    /**
     * Standardize tensor (zero mean, unit variance)
     * @param tensor Input tensor
     * @return Standardized tensor
     */
    public static Tensor standardize(Tensor tensor) {
        double[] data = tensor.getData();
        
        // Calculate mean
        double sum = 0;
        for (double val : data) {
            sum += val;
        }
        double mean = sum / data.length;
        
        // Calculate standard deviation
        double variance = 0;
        for (double val : data) {
            variance += (val - mean) * (val - mean);
        }
        variance /= data.length;
        double stdDev = Math.sqrt(variance);
        
        if (stdDev == 0) {
            stdDev = 1;
        }
        
        // Standardize
        Tensor standardized = new Tensor(tensor.getShape());
        double[] stdData = standardized.getData();
        
        for (int i = 0; i < data.length; i++) {
            stdData[i] = (data[i] - mean) / stdDev;
        }
        
        return standardized;
    }
    
    /**
     * Apply random horizontal flip (data augmentation)
     * @param tensor Input tensor
     * @return Flipped tensor
     */
    public Tensor randomHorizontalFlip(Tensor tensor) {
        if (random.nextDouble() > 0.5) {
            return horizontalFlip(tensor);
        }
        return tensor;
    }
    
    /**
     * Apply horizontal flip
     * @param tensor Input tensor
     * @return Horizontally flipped tensor
     */
    public static Tensor horizontalFlip(Tensor tensor) {
        int[] shape = tensor.getShape();
        int batchSize = shape[0];
        int height = shape[1];
        int width = shape[2];
        int channels = shape[3];
        
        Tensor flipped = new Tensor(shape);
        
        for (int b = 0; b < batchSize; b++) {
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    for (int c = 0; c < channels; c++) {
                        double val = tensor.get(b, y, x, c);
                        flipped.set(val, b, y, width - 1 - x, c);
                    }
                }
            }
        }
        
        return flipped;
    }
    
    /**
     * Apply random vertical flip (data augmentation)
     * @param tensor Input tensor
     * @return Flipped tensor
     */
    public Tensor randomVerticalFlip(Tensor tensor) {
        if (random.nextDouble() > 0.5) {
            return verticalFlip(tensor);
        }
        return tensor;
    }
    
    /**
     * Apply vertical flip
     * @param tensor Input tensor
     * @return Vertically flipped tensor
     */
    public static Tensor verticalFlip(Tensor tensor) {
        int[] shape = tensor.getShape();
        int batchSize = shape[0];
        int height = shape[1];
        int width = shape[2];
        int channels = shape[3];
        
        Tensor flipped = new Tensor(shape);
        
        for (int b = 0; b < batchSize; b++) {
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    for (int c = 0; c < channels; c++) {
                        double val = tensor.get(b, y, x, c);
                        flipped.set(val, b, height - 1 - y, x, c);
                    }
                }
            }
        }
        
        return flipped;
    }
    
    /**
     * Apply random rotation (data augmentation)
     * @param tensor Input tensor
     * @param maxAngle Maximum rotation angle in degrees
     * @return Rotated tensor
     */
    public Tensor randomRotation(Tensor tensor, int maxAngle) {
        int angle = random.nextInt(maxAngle * 2 + 1) - maxAngle;
        return rotate(tensor, angle);
    }
    
    /**
     * Apply rotation
     * @param tensor Input tensor
     * @param angle Rotation angle in degrees
     * @return Rotated tensor
     */
    public static Tensor rotate(Tensor tensor, int angle) {
        // For simplicity, return original if angle is 0
        if (angle == 0) {
            return tensor;
        }
        
        // Complex rotation would require image processing libraries
        // For now, return original tensor
        return tensor;
    }
    
    /**
     * Apply random brightness adjustment (data augmentation)
     * @param tensor Input tensor
     * @param maxDelta Maximum brightness change
     * @return Brightness-adjusted tensor
     */
    public Tensor randomBrightness(Tensor tensor, double maxDelta) {
        double delta = (random.nextDouble() * 2 - 1) * maxDelta;
        return adjustBrightness(tensor, delta);
    }
    
    /**
     * Apply brightness adjustment
     * @param tensor Input tensor
     * @param delta Brightness change
     * @return Brightness-adjusted tensor
     */
    public static Tensor adjustBrightness(Tensor tensor, double delta) {
        Tensor adjusted = new Tensor(tensor.getShape());
        double[] data = tensor.getData();
        double[] adjData = adjusted.getData();
        
        for (int i = 0; i < data.length; i++) {
            adjData[i] = Math.max(0, Math.min(1, data[i] + delta));
        }
        
        return adjusted;
    }
    
    /**
     * Apply random contrast adjustment (data augmentation)
     * @param tensor Input tensor
     * @param maxFactor Maximum contrast factor
     * @return Contrast-adjusted tensor
     */
    public Tensor randomContrast(Tensor tensor, double maxFactor) {
        double factor = 1.0 + (random.nextDouble() * 2 - 1) * maxFactor;
        return adjustContrast(tensor, factor);
    }
    
    /**
     * Apply contrast adjustment
     * @param tensor Input tensor
     * @param factor Contrast factor
     * @return Contrast-adjusted tensor
     */
    public static Tensor adjustContrast(Tensor tensor, double factor) {
        Tensor adjusted = new Tensor(tensor.getShape());
        double[] data = tensor.getData();
        double[] adjData = adjusted.getData();
        
        // Calculate mean
        double mean = 0;
        for (double val : data) {
            mean += val;
        }
        mean /= data.length;
        
        for (int i = 0; i < data.length; i++) {
            adjData[i] = Math.max(0, Math.min(1, mean + factor * (data[i] - mean)));
        }
        
        return adjusted;
    }
    
    /**
     * Apply Gaussian noise (data augmentation)
     * @param tensor Input tensor
     * @param stdDev Standard deviation of noise
     * @return Noisy tensor
     */
    public Tensor addGaussianNoise(Tensor tensor, double stdDev) {
        Tensor noisy = new Tensor(tensor.getShape());
        double[] data = tensor.getData();
        double[] noisyData = noisy.getData();
        
        for (int i = 0; i < data.length; i++) {
            double noise = random.nextGaussian() * stdDev;
            noisyData[i] = Math.max(0, Math.min(1, data[i] + noise));
        }
        
        return noisy;
    }
    
    /**
     * Apply medical-specific windowing (for X-rays, CT scans)
     * @param tensor Input tensor
     * @param windowCenter Center of window
     * @param windowWidth Width of window
     * @return Windowed tensor
     */
    public static Tensor applyWindowing(Tensor tensor, double windowCenter, double windowWidth) {
        Tensor windowed = new Tensor(tensor.getShape());
        double[] data = tensor.getData();
        double[] windowedData = windowed.getData();
        
        double windowMin = windowCenter - windowWidth / 2;
        double windowMax = windowCenter + windowWidth / 2;
        
        for (int i = 0; i < data.length; i++) {
            double val = data[i];
            if (val < windowMin) {
                windowedData[i] = 0;
            } else if (val > windowMax) {
                windowedData[i] = 1;
            } else {
                windowedData[i] = (val - windowMin) / windowWidth;
            }
        }
        
        return windowed;
    }
    
    /**
     * Apply histogram equalization (contrast enhancement)
     * @param tensor Input tensor
     * @return Equalized tensor
     */
    public static Tensor histogramEqualization(Tensor tensor) {
        // Simplified histogram equalization
        Tensor equalized = new Tensor(tensor.getShape());
        double[] data = tensor.getData();
        double[] eqData = equalized.getData();
        
        // Calculate histogram
        int[] histogram = new int[256];
        for (double val : data) {
            int bin = (int) (val * 255);
            bin = Math.max(0, Math.min(255, bin));
            histogram[bin]++;
        }
        
        // Calculate cumulative distribution
        int[] cdf = new int[256];
        cdf[0] = histogram[0];
        for (int i = 1; i < 256; i++) {
            cdf[i] = cdf[i - 1] + histogram[i];
        }
        
        // Normalize CDF
        int totalPixels = data.length;
        for (int i = 0; i < 256; i++) {
            cdf[i] = (int) ((cdf[i] * 255.0 / totalPixels) + 0.5);
        }
        
        // Apply equalization
        for (int i = 0; i < data.length; i++) {
            int bin = (int) (data[i] * 255);
            bin = Math.max(0, Math.min(255, bin));
            eqData[i] = cdf[bin] / 255.0;
        }
        
        return equalized;
    }
}
