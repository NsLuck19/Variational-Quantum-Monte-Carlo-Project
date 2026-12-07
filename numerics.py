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
    """ Samples a singular step using the metropolis algorithm"""

    proposal_step = rng.uniform(-proposal_width, proposal_width)
    x_new = x + proposal_step

    ratio = abs(wavefunction(x_new, n))**2 / abs(wavefunction(x, n))**2

    if rng.random() < ratio:
        return (x_new, True)

    return (x, False)


def laplacian_3d(function, position, h, theta):

    laplacian= 0.0

    for axis in range(3):
        shift= np.zeros(3)
        shift[axis]= h

        # My previous second derivative functions only handle scalar shifts, so I can't just call the previous function
        axis_derivative=(-function(position + 2*shift, theta) + 16*function(position + shift, theta) - 30*function(position, theta) 
                        + 16*function(position - shift, theta) - function(position - 2*shift, theta)) / (12*h**2)
        
        laplacian += axis_derivative

    return laplacian

def metropolis_step_3d(wavefunction, position, proposal_width, rng, theta):

    displacement= rng.uniform(-proposal_width, proposal_width, size= 3)
    position_new= position + displacement

    ratio=(abs(wavefunction(position_new,theta))**2) / (abs(wavefunction(position, theta))**2)

    if rng.random() < ratio:
        return (position_new, True)

    return (position, False)


def laplacian_molecule(function, electron_positions, h, theta, separation):
    laplacian= 0.0

    for electron in range(2):
        for axis in range(3):

            shift= np.zeros_like(electron_positions,dtype= float)
            shift[electron, axis]= h


            axis_derivative= (-function(electron_positions + 2*shift, theta, separation) + 16*function(electron_positions + shift, theta, separation)
                               - 30*function(electron_positions, theta, separation) 
                        + 16*function(electron_positions - shift, theta, separation) - function(electron_positions - 2*shift, theta, separation)) / (12*h**2)
            laplacian += axis_derivative

    return laplacian



def metropolis_step_molecule(wavefunction, electron_positions, proposal_width, rng, theta, separation):

    displacement= rng.uniform(-proposal_width, proposal_width, size= electron_positions.shape)

    proposed_positions= electron_positions + displacement

    ratio= ((abs(wavefunction(proposed_positions, theta, separation))**2) 
             / (abs(wavefunction(electron_positions, theta, separation))**2))

    if rng.random() < ratio:
        return proposed_positions, True

    return electron_positions, False










