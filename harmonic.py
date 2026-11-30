# This folder involves: Oscillator wavefunctions, potential, and any investigations for 2

import numpy as np
from numerics import second_derivative_second_order
from numerics import second_derivative_fourth_order
import matplotlib.pyplot as plt
from pathlib import Path


def wavefunction(x):
    return np.exp(-0.5 *x**2)

def exact_second_derivative(x):
    return (x**2 - 1) * np.exp(-0.5* x**2)

def local_energy(x, h):



def main():
##
    step_sizes = np.logspace(-1, -10, 100) # Produces 100 values between 10^-1 and 10^-10
    positions = [0.0, 0.5, 1.0, 2.0]

    fig, (ax2, ax4)= plt.subplots(1, 2, figsize= (12,5), sharey= True)

    for position in positions:
        errors_2nd= []
        errors_4th= []
        for step_size in step_sizes:
            error2nd = abs(second_derivative_second_order(wavefunction, position , step_size) - exact_second_derivative(position)) 
            error4th = abs(second_derivative_fourth_order(wavefunction, position , step_size) - exact_second_derivative(position)) 
            errors_2nd.append(error2nd)
            errors_4th.append(error4th)


        ax2.scatter(step_sizes, errors_2nd, label = f"x= {position}", s= 12)
        ax4.scatter(step_sizes, errors_4th, label = f"x= {position}", s= 12)

    ax2.set_title("Second-order approximation")
    ax4.set_title("Fourth-order approximation")


    for ax in (ax2,ax4):
        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.set_xlabel("Step size h")
        ax.set_ylabel("Absolute error in second derivative")
        ax.grid(True, which= "both")
        ax.legend()


    plt.tight_layout()
    plt.savefig("Variational-Quantum-Monte-Carlo-Project/figures/finite_difference_comparison(Oscillator_Wavefunction_GroundState).png"
                ,bbox_inches="tight")
    plt.show()
#

    positions = [0.0, 0.5, 1.0, 2.0]
    step_sizes = [0.1, 0.05, 0.025]

    errors = []
    for step_size in step_sizes:
        error = abs(second_derivative_fourth_order(wavefunction, 0, step_size ) - exact_second_derivative(0))
        errors.append(error)

    print(errors)
    print(errors[0] / errors[1])
    print(errors[1] / errors[2])




if __name__ == "__main__":

    main()