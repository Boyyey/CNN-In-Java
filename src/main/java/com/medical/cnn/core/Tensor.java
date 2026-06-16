package com.medical.cnn.core;

import java.util.Arrays;
import java.util.Random;

/**
 * Multi-dimensional tensor class for neural network computations
 * Supports efficient matrix operations for CNN training and inference
 * 
 * @author AmirHosseinRasti
 */
public class Tensor {
    private double[] data;
    private int[] shape;
    private int size;
    
    public Tensor(int... shape) {
        this.shape = shape.clone();
        this.size = 1;
        for (int dim : shape) {
            this.size *= dim;
        }
        this.data = new double[size];
    }
    
    public Tensor(double[] data, int... shape) {
        this.shape = shape.clone();
        this.size = 1;
        for (int dim : shape) {
            this.size *= dim;
        }
        if (data.length != this.size) {
            throw new IllegalArgumentException("Data size " + data.length + 
                " does not match shape " + Arrays.toString(shape));
        }
        this.data = data.clone();
    }
    
    public Tensor(Tensor other) {
        this.shape = other.shape.clone();
        this.size = other.size;
        this.data = other.data.clone();
    }
    
    public static Tensor zeros(int... shape) {
        return new Tensor(shape);
    }
    
    public static Tensor ones(int... shape) {
        Tensor tensor = new Tensor(shape);
        Arrays.fill(tensor.data, 1.0);
        return tensor;
    }
    
    public static Tensor random(int... shape) {
        Tensor tensor = new Tensor(shape);
        Random rand = new Random();
        for (int i = 0; i < tensor.size; i++) {
            tensor.data[i] = rand.nextDouble() * 2 - 1; // [-1, 1]
        }
        return tensor;
    }
    
    public static Tensor randomNormal(int... shape) {
        Tensor tensor = new Tensor(shape);
        Random rand = new Random();
        for (int i = 0; i < tensor.size; i++) {
            tensor.data[i] = rand.nextGaussian() * 0.1;
        }
        return tensor;
    }
    
    public int[] getShape() {
        return shape.clone();
    }
    
    public int getSize() {
        return size;
    }
    
    public double[] getData() {
        return data.clone();
    }
    
    public double get(int... indices) {
        int index = flattenIndex(indices);
        return data[index];
    }
    
    public void set(double value, int... indices) {
        int index = flattenIndex(indices);
        data[index] = value;
    }
    
    private int flattenIndex(int[] indices) {
        if (indices.length != shape.length) {
            throw new IllegalArgumentException("Index dimensions mismatch");
        }
        int index = 0;
        int stride = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            if (indices[i] < 0 || indices[i] >= shape[i]) {
                throw new IndexOutOfBoundsException("Index " + indices[i] + 
                    " out of bounds for dimension " + i + " with size " + shape[i]);
            }
            index += indices[i] * stride;
            stride *= shape[i];
        }
        return index;
    }
    
    public Tensor add(Tensor other) {
        if (!Arrays.equals(shape, other.shape)) {
            throw new IllegalArgumentException("Shape mismatch for addition");
        }
        Tensor result = new Tensor(shape);
        for (int i = 0; i < size; i++) {
            result.data[i] = this.data[i] + other.data[i];
        }
        return result;
    }
    
    public Tensor subtract(Tensor other) {
        if (!Arrays.equals(shape, other.shape)) {
            throw new IllegalArgumentException("Shape mismatch for subtraction");
        }
        Tensor result = new Tensor(shape);
        for (int i = 0; i < size; i++) {
            result.data[i] = this.data[i] - other.data[i];
        }
        return result;
    }
    
    public Tensor multiply(Tensor other) {
        if (!Arrays.equals(shape, other.shape)) {
            throw new IllegalArgumentException("Shape mismatch for multiplication");
        }
        Tensor result = new Tensor(shape);
        for (int i = 0; i < size; i++) {
            result.data[i] = this.data[i] * other.data[i];
        }
        return result;
    }
    
    public Tensor multiply(double scalar) {
        Tensor result = new Tensor(shape);
        for (int i = 0; i < size; i++) {
            result.data[i] = this.data[i] * scalar;
        }
        return result;
    }
    
    public Tensor divide(double scalar) {
        return multiply(1.0 / scalar);
    }
    
    public Tensor matmul(Tensor other) {
        // Matrix multiplication for 2D tensors
        if (shape.length != 2 || other.shape.length != 2) {
            throw new IllegalArgumentException("Matrix multiplication requires 2D tensors");
        }
        if (shape[1] != other.shape[0]) {
            throw new IllegalArgumentException("Inner dimensions must match for matrix multiplication");
        }
        
        int m = shape[0];
        int n = shape[1];
        int p = other.shape[1];
        
        Tensor result = new Tensor(m, p);
        
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < p; j++) {
                double sum = 0;
                for (int k = 0; k < n; k++) {
                    sum += this.get(i, k) * other.get(k, j);
                }
                result.set(sum, i, j);
            }
        }
        
        return result;
    }
    
    public Tensor transpose() {
        if (shape.length != 2) {
            throw new IllegalArgumentException("Transpose requires 2D tensor");
        }
        Tensor result = new Tensor(shape[1], shape[0]);
        for (int i = 0; i < shape[0]; i++) {
            for (int j = 0; j < shape[1]; j++) {
                result.set(this.get(i, j), j, i);
            }
        }
        return result;
    }
    
    public Tensor sum(int axis) {
        if (axis < 0 || axis >= shape.length) {
            throw new IllegalArgumentException("Invalid axis");
        }
        
        int[] newShape = new int[shape.length - 1];
        int newShapeIdx = 0;
        for (int i = 0; i < shape.length; i++) {
            if (i != axis) {
                newShape[newShapeIdx++] = shape[i];
            }
        }
        
        Tensor result = new Tensor(newShape.length == 0 ? new int[]{1} : newShape);
        
        if (shape.length == 1) {
            double sum = 0;
            for (int i = 0; i < size; i++) {
                sum += data[i];
            }
            result.data[0] = sum;
        } else {
            int stride = 1;
            for (int i = axis + 1; i < shape.length; i++) {
                stride *= shape[i];
            }
            
            for (int i = 0; i < result.size; i++) {
                double sum = 0;
                int baseIdx = (i / stride) * stride * shape[axis] + (i % stride);
                for (int j = 0; j < shape[axis]; j++) {
                    sum += data[baseIdx + j * stride];
                }
                result.data[i] = sum;
            }
        }
        
        return result;
    }
    
    public Tensor reshape(int... newShape) {
        int newSize = 1;
        for (int dim : newShape) {
            newSize *= dim;
        }
        if (newSize != size) {
            throw new IllegalArgumentException("Cannot reshape tensor of size " + size + 
                " to shape " + Arrays.toString(newShape));
        }
        return new Tensor(data, newShape);
    }
    
    public Tensor flatten() {
        return reshape(size);
    }
    
    public double max() {
        double max = data[0];
        for (int i = 1; i < size; i++) {
            if (data[i] > max) {
                max = data[i];
            }
        }
        return max;
    }
    
    public double min() {
        double min = data[0];
        for (int i = 1; i < size; i++) {
            if (data[i] < min) {
                min = data[i];
            }
        }
        return min;
    }
    
    public Tensor copy() {
        return new Tensor(this);
    }
    
    @Override
    public String toString() {
        return "Tensor{shape=" + Arrays.toString(shape) + ", size=" + size + "}";
    }
}
