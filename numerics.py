# This file is for any reusable numerical methods I may reuse

import numpy as np

def second_derivative_second_order(function, x, h, n= 0): 
    """ Estimates the second derivative of a function
            at point x, with a step-size of h via central second difference scheme (2nd order)    """ 

    return (function(x + h, n) + function(x - h, n) - (2*function(x, n))) / (h**2)

def second_derivative_fourth_order(function, x, h, n= 0):
    """Estimates second derivataive of a function at point x, with a step-size of h
        via fourth order central second difference scheme (fourth order approximation)"""

    return  (-function(x + 2*h, n) + 16*function(x + h, n) - 30*function(x, n) + 16*function(x - h, n) - function(x - 2*h, n)) / (12*h**2)


def metropolis_step(wavefunction, x, proposal_width, rng, n= 0):

    proposal_step = rng.uniform(-proposal_width, proposal_width)
    x_new = x + proposal_step

    ratio = abs(wavefunction(x_new, n))**2 / abs(wavefunction(x, n))**2

    if rng.random() < ratio:
        return (x_new, True)

    return (x, False)


