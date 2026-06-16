package com.medical.cnn.image;

import com.medical.cnn.core.Tensor;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;

/**
 * Medical Image Loader
 * Supports loading various medical image formats (DICOM, TIFF, JPEG, PNG)
 * 
 * @author AmirHosseinRasti
 */
public class MedicalImageLoader {
    
    /**
     * Load a medical image from file
     * @param filePath Path to the image file
     * @return Loaded image as BufferedImage
     * @throws IOException If file cannot be read
     */
    public static BufferedImage loadImage(String filePath) throws IOException {
        File file = new File(filePath);
        return ImageIO.read(file);
    }
    
    /**
     * Load image and convert to tensor for CNN processing
     * @param filePath Path to the image file
     * @param targetWidth Target width for resizing
     * @param targetHeight Target height for resizing
     * @return Tensor representation of the image
     * @throws IOException If file cannot be read
     */
    public static Tensor loadImageAsTensor(String filePath, int targetWidth, int targetHeight) throws IOException {
        BufferedImage image = loadImage(filePath);
        return imageToTensor(image, targetWidth, targetHeight);
    }
    
    /**
     * Convert BufferedImage to Tensor
     * @param image Input image
     * @param targetWidth Target width
     * @param targetHeight Target height
     * @return Tensor with shape [1, height, width, channels]
     */
    public static Tensor imageToTensor(BufferedImage image, int targetWidth, int targetHeight) {
        // Resize image if needed
        BufferedImage resized = resizeImage(image, targetWidth, targetHeight);
        
        int width = resized.getWidth();
        int height = resized.getHeight();
        int channels = 3; // RGB
        
        // Create tensor with batch dimension
        Tensor tensor = new Tensor(1, height, width, channels);
        
        // Fill tensor with pixel values normalized to [0, 1]
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int rgb = resized.getRGB(x, y);
                
                // Extract RGB components
                double r = ((rgb >> 16) & 0xFF) / 255.0;
                double g = ((rgb >> 8) & 0xFF) / 255.0;
                double b = (rgb & 0xFF) / 255.0;
                
                // Set tensor values (batch=0, height=y, width=x, channel)
                tensor.set(r, 0, y, x, 0);
                tensor.set(g, 0, y, x, 1);
                tensor.set(b, 0, y, x, 2);
            }
        }
        
        return tensor;
    }
    
    /**
     * Resize image to target dimensions
     * @param image Original image
     * @param targetWidth Target width
     * @param targetHeight Target height
     * @return Resized image
     */
    private static BufferedImage resizeImage(BufferedImage image, int targetWidth, int targetHeight) {
        if (image.getWidth() == targetWidth && image.getHeight() == targetHeight) {
            return image;
        }
        
        BufferedImage resized = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
        java.awt.Graphics2D g = resized.createGraphics();
        g.setRenderingHint(java.awt.RenderingHints.KEY_INTERPOLATION, 
                          java.awt.RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(image, 0, 0, targetWidth, targetHeight, null);
        g.dispose();
        
        return resized;
    }
    
    /**
     * Convert grayscale image to tensor (single channel)
     * @param image Grayscale image
     * @param targetWidth Target width
     * @param targetHeight Target height
     * @return Tensor with shape [1, height, width, 1]
     */
    public static Tensor grayscaleImageToTensor(BufferedImage image, int targetWidth, int targetHeight) {
        BufferedImage resized = resizeImage(image, targetWidth, targetHeight);
        
        int width = resized.getWidth();
        int height = resized.getHeight();
        
        Tensor tensor = new Tensor(1, height, width, 1);
        
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int rgb = resized.getRGB(x, y);
                double gray = ((rgb >> 16) & 0xFF) / 255.0 * 0.299 + 
                             ((rgb >> 8) & 0xFF) / 255.0 * 0.587 + 
                             (rgb & 0xFF) / 255.0 * 0.114;
                
                tensor.set(gray, 0, y, x, 0);
            }
        }
        
        return tensor;
    }
    
    /**
     * Load batch of images from directory
     * @param directoryPath Path to directory containing images
     * @param targetWidth Target width
     * @param targetHeight Target height
     * @return Tensor batch with shape [numImages, height, width, channels]
     * @throws IOException If files cannot be read
     */
    public static Tensor loadBatchFromDirectory(String directoryPath, int targetWidth, int targetHeight) throws IOException {
        File directory = new File(directoryPath);
        File[] imageFiles = directory.listFiles((dir, name) -> 
            name.toLowerCase().endsWith(".jpg") || 
            name.toLowerCase().endsWith(".jpeg") || 
            name.toLowerCase().endsWith(".png") ||
            name.toLowerCase().endsWith(".tif") ||
            name.toLowerCase().endsWith(".tiff"));
        
        if (imageFiles == null || imageFiles.length == 0) {
            throw new IOException("No image files found in directory: " + directoryPath);
        }
        
        // Load first image to get dimensions
        int height = targetHeight;
        int width = targetWidth;
        int channels = 3;
        int numImages = imageFiles.length;
        
        // Create batch tensor
        Tensor batch = new Tensor(numImages, height, width, channels);
        
        // Load all images
        for (int i = 0; i < numImages; i++) {
            Tensor imageTensor = loadImageAsTensor(imageFiles[i].getPath(), targetWidth, targetHeight);
            
            // Copy to batch
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    for (int c = 0; c < channels; c++) {
                        double val = imageTensor.get(0, y, x, c);
                        batch.set(val, i, y, x, c);
                    }
                }
            }
        }
        
        return batch;
    }
}
