# This folder involves: Oscillator wavefunctions, potential, and any investigations for 2

import numpy as np
from numerics import second_derivative_second_order
from numerics import second_derivative_fourth_order
from numerics import metropolis_step
import matplotlib.pyplot as plt


def wavefunction(x, n=0):
    return hermite(x,n) * np.exp(-0.5 *x**2)

def exact_second_derivative(x):
    """ Returns exact second derivative for the ground state
                wavefunction at point x """
    return (x**2 - 1) * np.exp(-0.5* x**2)   

def local_energy(psi, x, h, n= 0):
    derivative= second_derivative_fourth_order(psi, x, h, n= n)
    return -0.5 * derivative / psi(x, n) + 0.5 * x**2

def hermite(x, n):
    if n == 0:
        return 1

    else:
        previous = 1
        current = 2 * x

        for i in range(1,n):
            following = 2 * x * current - 2 * i * previous
            previous, current = current, following

    return current

def investigate_finite_differences():
#Investigating what order approximation to use for finite-difference method to find second derivative numerically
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
    #plt.savefig("Variational-Quantum-Monte-Carlo-Project/figures/finite_difference_comparison(Oscillator_Wavefunction_GroundState).png"
    # ,bbox_inches="tight")
    plt.show()


   # Remember: Second-Order CDS error order = O(h^2), Fourth-Order CDS error oreder = O(h^4)


def investigate_Metropolis_sampling():
# Investigating use of metropolis algorithm for part 2.1 as a sampling method, using ground state"
    rng = np.random.default_rng(42)
    samples = []
    x= 0
    n_steps= 10000
    accepted_count = 0

    for _ in range(n_steps):
        x, accepted = metropolis_step(wavefunction, x, 1, rng) 
        samples.append(x)

        if accepted:
            accepted_count += 1

    print("Acceptance fraction: ", accepted_count / n_steps)

    plt.figure()
    plt.hist(samples, bins= 30, density= True, alpha= 0.5, label = "Metropolis Samples")

    x_plot = np.linspace(-3, 3, 400)
    plt.plot(x_plot, np.exp(-x_plot**2) / np.sqrt(np.pi), label= "Exact Density")

    plt.xlabel("Position x")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Variational-Quantum-Monte-Carlo-Project/figures/ground_state_sampling_validation.png")
                
    plt.show()
##################################################################################################
    # plt.figure()
    # plt.plot(samples, linewidth= 0.8)
    # plt.xlabel("Iteration")
    # plt.ylabel("Position x")
    # plt.title("Ground state Metropolis Trace")
    # plt.show()

    # print("Sample Mean: ", np.mean(samples))
    # print("Sample Variance: ", np.var(samples))
################################4##################################################################

def investigate_Metropolis_Sampling_equilibration():
# Investigating how long it takes for sampling to equilibrate / Become independent from initial starting position
    starting_positions = [-5, 0, 5]

    plt.figure()

    for run, x_start in enumerate(starting_positions):
        rng = np.random.default_rng(42 + run)
        x = x_start
        samples = []

        for _ in range(10100):
            x, accepted = metropolis_step(wavefunction, x, 1.0, rng)
            samples.append(x)

        retained_samples= np.asarray(samples[100:])
        local_energies= local_energy(wavefunction, retained_samples, 0.01)
        print("Estimated energy: ", np.mean(local_energies))

        print(x_start, np.mean(retained_samples), np.var(retained_samples)) 

        plt.plot(samples[:200], label= f"Starting x = {x_start}")

    plt.xlabel("Iteration")
    plt.ylabel("Position x")
    plt.title("Metropolis equilibration from different starting positions")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Variational-Quantum-Monte-Carlo-Project/figures/ground_state_metropolis_equilibration.png")
    plt.show()
######################################################################


def investigate_proposal_widths(n, n_seeds):
    n_steps= 10100
    n_burn= 100
    widths = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    seeds = np.arange(42, 42 + n_seeds)

    exact_mean = 0
    exact_variance = n + 0.5   # Variance formula = Energy eigenvalues formula for our Oscillator wavefunciton,

    mean_errors= []
    variance_errors= []
    means_sems= []
    variance_sems= []


    for width in widths:

        seed_mean_errors = []
        seed_var_errors = []

        for seed in seeds:
            rng = np.random.default_rng(seed)
            x = 1.0
            samples= []
            accepted_count= 0

            for _ in range(n_steps):
                x, accepted = metropolis_step(wavefunction, x, width, rng, n= n)
                samples.append(x)
                accepted_count += int(accepted)

            retained= np.asarray(samples[n_burn:])

            mean = np.mean(retained)
            variance = np.var(retained)

            mean_error = abs(mean - exact_mean)  
            var_error = abs(variance - exact_variance)

            seed_mean_errors.append(mean_error)
            seed_var_errors.append(var_error)

            # print(f"\nWidth: {width}")
            # print("Acceptance Fraction: ", accepted_count/n_steps)
            # print("Mean: ", mean)
            # print("Mean error: ", mean_error)  # 0 = Exact mean for firt excited state
            # print("Variance: " , var_error)
            # print("Variance error: ", abs(variance - 1.5))     # 1.5 = Exact variance for first excited state
            # print("Positive Fraction: " , np.mean(retained > 0))

        # Averaging the absolute errors across the seeds
        mean_errors.append(np.mean(seed_mean_errors))
        variance_errors.append(np.mean(seed_var_errors))

        # Calculating the standard errors of those averages
        means_sems.append(np.std(seed_mean_errors, ddof= 1) / np.sqrt(len(seeds)))
        variance_sems.append(np.std(seed_var_errors, ddof= 1) / np.sqrt(len(seeds)))

        print(f"\nWidth: {width}")
        print("Mean absolute error: ", mean_errors[-1])
        print("Its standard error: ", means_sems[-1])
        print("Variance absolute error: ", variance_errors[-1])
        print("Its standard error: ", variance_sems[-1])

    plt.figure()
    plt.errorbar(widths, mean_errors, yerr= means_sems, fmt= "o-", capsize= 4, label= "Mean Absolute Error")
    plt.errorbar(widths, variance_errors, yerr= variance_sems, fmt= "s-", capsize= 4, label= "Variance Absolute Error")
    
    plt.xlabel("Proposed half-width s")
    plt.ylabel("Average absolute error across seeds")
    plt.title(f"Wavefunction state {n}: {n_seeds} seeds, +-1 SE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"Variational-Quantum-Monte-Carlo-Project/figures/proposal_width_comparison_n{n}.png") 
    plt.show()

    
def investigate_first_excited_state():
    n = 1  # First excited state
    
    rng = np.random.default_rng(42)
    samples = []
    x= 1.0
    n_steps= 10100

    for _ in range(n_steps):
        x, accepted = metropolis_step(wavefunction, x, 4, rng, n) 
        samples.append(x)

    retained_samples =np.asarray(samples[100:])

    print("Mean: ", np.mean(retained_samples))
    print("Variance: ", np.var(retained_samples))
    print("Energy: ", np.mean(local_energy(wavefunction,retained_samples, 0.01, n)))
    print("Variance:", np.var(retained_samples))
    print("Positive fraction: ", np.mean(retained_samples > 0))

    plt.figure()
    plt.hist(retained_samples, bins= 40, density= True, alpha= 0.5, label = "Metropolis Samples")

    x_plot = np.linspace(-4, 4, 500)
    rho_exact= 2 * x_plot**2 * np.exp(-x_plot**2) / np.sqrt(np.pi)  # Exact Probability density for first excited state of wavefunction

    plt.plot(x_plot, rho_exact, label= "Exact Density")
    plt.xlabel("Position x")
    plt.ylabel("Probability Density")
    plt.title("First excited-state sampling")
    plt.legend()
    plt.tight_layout()
    # plt.savefig("Variational-Quantum-Monte-Carlo-Project/figures/first_excited_state_width3.png")   # png with "TrialWidth" was a test, proposal width = 1.0 case
    plt.show()



def main():
    #investigate_finite_differences()
    #investigate_Metropolis_sampling()
    #investigate_Metropolis_equilibration()
    #for n in range(5):
    #investigate_proposal_widths(n, n_seeds= 500)
    investigate_first_excited_state()

    
if __name__ == "__main__":
    main()