package com.medical.cnn.optimizers;

/**
 * Stochastic Gradient Descent Optimizer with optional momentum
 * 
 * @author AmirHosseinRasti
 */
public class SGD implements Optimizer {
    private double learningRate;
    private double momentum;
    private double decay;
    
    public SGD(double learningRate) {
        this(learningRate, 0.0, 0.0);
    }
    
    public SGD(double learningRate, double momentum) {
        this(learningRate, momentum, 0.0);
    }
    
    public SGD(double learningRate, double momentum, double decay) {
        this.learningRate = learningRate;
        this.momentum = momentum;
        this.decay = decay;
    }
    
    @Override
    public double getLearningRate(int epoch) {
        double lr = learningRate;
        if (decay > 0) {
            lr = learningRate / (1 + decay * epoch);
        }
        return lr;
    }
    
    @Override
    public void setLearningRate(double learningRate) {
        this.learningRate = learningRate;
    }
    
    @Override
    public String getName() {
        return momentum > 0 ? "SGD with Momentum" : "SGD";
    }
    
    public double getMomentum() {
        return momentum;
    }
}
