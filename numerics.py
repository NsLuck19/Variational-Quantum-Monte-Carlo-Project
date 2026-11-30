# This file is for any reusable numerical methods I may reuse

def second_derivative_second_order(function, x, h): 
    """ Estimates the second derivative of a function
            at point x, with a step-size of h via central second difference scheme (2nd order)    """ 

    return (function(x + h) + function(x - h) - (2*function(x))) / (h**2)

def second_derivative_fourth_order(function, x, h):
    """Estimates second derivataive of a function at point x, with a step-size of h
        via fourth order central second difference scheme (fourth order approximation)"""

    return  (-function(x + 2*h) + 16*function(x + h) - 30*function(x) + 16*function(x - h) - function(x - 2*h)) / (12*h**2)


