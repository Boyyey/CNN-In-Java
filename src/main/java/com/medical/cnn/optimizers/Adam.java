package com.medical.cnn.optimizers;

/**
 * Adam Optimizer
 * Adaptive Moment Estimation - combines RMSprop and momentum
 * 
 * @author AmirHosseinRasti
 */
public class Adam implements Optimizer {
    private double learningRate;
    private double beta1;
    private double beta2;
    private double epsilon;
    private double decay;
    
    public Adam(double learningRate) {
        this(learningRate, 0.9, 0.999, 1e-8, 0.0);
    }
    
    public Adam(double learningRate, double beta1, double beta2, double epsilon, double decay) {
        this.learningRate = learningRate;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
        this.decay = decay;
    }
    
    @Override
    public double getLearningRate(int epoch) {
        if (decay > 0) {
            return learningRate / (1 + decay * epoch);
        }
        return learningRate;
    }
    
    @Override
    public void setLearningRate(double learningRate) {
        this.learningRate = learningRate;
    }
    
    @Override
    public String getName() {
        return "Adam";
    }
    
    public double getBeta1() {
        return beta1;
    }
    
    public double getBeta2() {
        return beta2;
    }
    
    public double getEpsilon() {
        return epsilon;
    }
}
