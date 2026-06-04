# Compound Auxiliary Metropolis Simulation Experiments

This repository is an accompaniment to the paper ``Compound Auxiliary Metropolis: Incorporating Auxiliary Variables into Multi-Candidate MCMC'' by Renny Doig and Liangliang Wang. A link to the pre-print will be added here once available.

## Instructions for replicating the experiments

The source code for Metropolis-Hastings (MH), Multiple-Try Metropolis (MTM), and Compound Auxiliary Metropolis (CAM), as well as other utility functions, can be found in the "functions" directory. 
The component-wise and full-block implementations of CAM are kept in separate files.
Scripts for replicating the experiments for the banana distribution, gaussian mixture distribution, and the eight schools problem can be found in the "experiments" directory. 
To replicate the experiment, simply run the .jl file corresponding to the experiment; MH and MTM are run in the same experiment file.
The scripts containing the R code used to generate the figures in the manuscript are available in the "figure_scripts" directory".
