import torch
import math
from levels import Environment


def vanilla_grad_descent(rate, env):
    """Basic gradient descent.
    
    This is completed for you, but it won't work until you
    correctly implement a subroutine called grad_descent
    (a stub implementation is found below, fill in the code).
    
    """
    def vanilla_step_fn(pos):
        return -rate * env.gradient(pos)
    return grad_descent(vanilla_step_fn, env)


def grad_descent(step_fn, env):
    """
    A general-purpose gradient descent algorithm.
    
    step_fn is a function that takes a position (x,y) as input 
    (expressed as a 2-element torch.tensor), and returns the
    relative step to take (also expressed as a 2-element torch.tensor).
    
    env is the environment.
    
    The return value should be a list of the positions (including
    the starting position) visited during the gradient descent. 
    
    """
    # Question ONE

    while (env.status() == 0):
        env.step_to(env.steps[-1] + step_fn(env.curr_pos))
    return env.steps


def momentum_grad_descent(rate, env):
    """Gradient descent with momentum.
    
    This is completed for you, but it won't work until you
    correctly implement the MomentumStepFunction class.
    (a stub implementation is found below, fill in the code).
    
    """
    return grad_descent(MomentumStepFunction(env.gradient, rate, 0.3), env)


class MomentumStepFunction:
    """
    Computes the next step for gradient descent with momentum.

    The __call__ method takes a position (x,y) as its argument (expressed
    as a 2-dimensional torch.tensor), and returns the next relative step
    that gradient descent with momentum would take (also expressed as a
    2-dimensional torch.tensor).
        
    """    
    def __init__(self, loss_gradient, learning_rate, momentum_rate):
        # Question TWO
        self.loss_gradient = loss_gradient
        self.learning_rate = learning_rate
        self.momentum_rate = momentum_rate
        self.previous_step = 0
        
    def __call__(self, pos):
        # Question TWO
        new_step = -self.learning_rate*self.loss_gradient(pos) + self.momentum_rate * self.previous_step
        self.previous_step = new_step
        return new_step


def adagrad(rate, env):
    """Adaptive gradient descent (adagrad).
    
    This is completed for you, but it won't work until you
    correctly implement the AdagradStepFunction class.
    (a stub implementation is found below, fill in the code).
    
    """
    return grad_descent(AdagradStepFunction(env.gradient, rate), env)


class AdagradStepFunction:
    """
    Computes the next step for adagrad.

    The __call__ method takes a position (x,y) as its argument (expressed
    as a 2-dimensional torch.tensor), and returns the next relative step
    that adagrad would take (also expressed as a
    2-dimensional torch.tensor).
        
    """
    def __init__(self, loss_gradient, learning_rate, delta = 0.0000001):
        # Question THREE
        self.loss_gradient = loss_gradient
        self.learning_rate = learning_rate
        self.delta = delta
        self.previous_gradients = []
        
    def __call__(self, pos):
        self.previous_gradients.append(self.loss_gradient(pos))
        grad_sum = 0
        for grad in self.previous_gradients:
            grad_sum += grad*grad
        grad_sum = torch.sqrt(grad_sum)

        new_learning_rate = self.learning_rate/(self.delta + grad_sum)
        return -new_learning_rate*self.loss_gradient(pos)      


def rmsprop(rate, decay_rate, env):
    """The RMSProp variant of gradient descent.
    
    This is completed for you, but it won't work until you
    correctly implement the RmsPropStepFunction class.
    (a stub implementation is found below, fill in the code).
    
    """
    return grad_descent(RmsPropStepFunction(env.gradient, rate, decay_rate), env)


class RmsPropStepFunction:
    """
    Computes the next step for RmsProp.

    The __call__ method takes a position (x,y) as its argument (expressed
    as a 2-dimensional torch.tensor), and returns the next relative step
    that RmsProp would take (also expressed as a
    2-dimensional torch.tensor).
        
    """
    def __init__(self, loss_gradient, learning_rate, decay_rate, delta=0.000001):
        # Question FOUR
        self.loss_gradient = loss_gradient
        self.learning_rate = learning_rate
        self.decay_rate = decay_rate
        self.delta = delta
        self.is_t_zero = True
        self.previous_decaying_avg = 0
        
    def __call__(self, pos):
        # Question FOUR
        m = 0
        if (self.is_t_zero):
            m = self.loss_gradient(pos)*self.loss_gradient(pos)
            self.is_t_zero = False
        else:
            m = self.decay_rate*self.previous_decaying_avg+(1-self.decay_rate)*self.loss_gradient(pos)*self.loss_gradient(pos)
        self.previous_decaying_avg = m
        alpha = self.learning_rate/((self.delta) + torch.sqrt(m))
        return -alpha*self.loss_gradient(pos)
        
