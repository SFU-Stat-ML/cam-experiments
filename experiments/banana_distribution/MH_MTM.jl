# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Banana distribution experiment using MH and MTM
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

# load global libraries
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, StatsBase, LinearAlgebra, Random, MCMCChains

# initialize the multiple processes and store process information
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

# source functions
include("../../functions/MH.jl")           # ATM move
include("../../functions/helper_functions.jl")	# utility functions
include("../../functions/MTM.jl")

# resuls directory
res_dir_MH = "../../results/banana/MH"
res_dir_MTM = "../../results/banana/MTM"
mkpath(res_dir_MH)
mkpath(res_dir_MTM)


# Target distribution ----------------------------------------------------------

# dimension is 386 (no. counties), plus mu_a, sigma_a, and sigma_y
dimension = 5

# fixed input (i.e. data)
#  X (centred predictors)
#  y (response)
# sampled input (i.e. parameters)
#  intercept
#  sigma
#  beta (vector of regression coefficients)
function log_target(fixed, sampled)
	x1 = sampled[1]
	x2 = sampled[2]
	x3 = sampled[3]
	x4 = sampled[4]
	x5 = sampled[5]
	B = 10.0^fixed

	return -x1^2/200 - 0.5*(x2+B*x1^2-100*B)^2 - 0.5*(x3^2+x4^2+x5^2)
end


# Simulation settings ----------------------------------------------------------

# total runtime for each run of the algorithm in seconds
t_max_MH = 30.0
t_max_MTM = 600.0
# number of repetitions of each algorithm
reps = 50
# vector of number of candidates
M_vec = [2, 10, 100, 1000, 10000]

B_vec = [-2, -1.5, -1, -0.5]

# define initialization function
function init()
	return rand(Normal(0,1), dimension)
end


# Run experiment ---------------------------------------------------------------

# manage distribution of simulations across the worker processes
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "B", "M"]
result_cols = ["n_total"; "n_actual"; ["ESS.$i" for i in 1:dimension]; ["Rhat.$i" for i in 1:dimension]]
mtm_cols = length(setting_cols) + length(result_cols)
MH_results = DataFrame([Vector{Any}() for _ in 1:(mtm_cols-1)], [setting_cols[1:(end-1)]; result_cols])
MTM_results = DataFrame([Vector{Any}() for _ in 1:mtm_cols], [setting_cols; result_cols])


base_seed = 1

for (j,B) in enumerate(B_vec)
	if rank == 0
		println("B=$B")
	end
	# Run MH
	if rank == 0
		println(" Metropolis-Hastings")
	end
	for id in local_run_ids
		curr_seed = Int(base_seed+(j-1)*reps*(length(M_vec)+1) + id)
		results = MH(t_max_MH, B, log_target, init, curr_seed)
		iters = results.n_iters
		n_actual = get_burnin(results.X, iters)
		n0 = Int.(iters - n_actual)
		ESS = ess.(eachcol(results.X[n0:end,:]), relative=true)
		Rhat = rhat.(eachcol(results.X[n0:end,:]))
		push!(MH_results, [id; B; iters; n_actual; ESS; Rhat])
		GC.gc()
	end

	if rank == 0
		println(" Multiple-try Metropolis")
	end
	for (i, M) in enumerate(M_vec)
		if rank == 0
			println("  M = $M")
		end
		# initial proposal variance for MTM method
		proposal_variance0 = [collect(range(-5, 5, length=M)) for _ in 1:dimension]
		# set base seed for all reps so that each simulation has a unique seed
		for id in local_run_ids
			curr_seed = Int(base_seed + (j-1)*reps*length(M_vec) + reps*j)
			results = multi_cw_mtm(t_max_MTM, M, B, log_target, init, proposal_variance0, curr_seed)
			iters = results.n_iters
			n_actual = get_burnin(results.X, iters)
			n0 = Int(iters - n_actual)
			ESS = ess.(eachcol(results.X[n0:end,:]), relative=true)
			Rhat = rhat.(eachcol(results.X[n0:end,:]))
			push!(MTM_results, [id; B; M; iters; n_actual; ESS; Rhat])
			GC.gc()
		end
	end
end

CSV.write("$(res_dir_MH)/out$(rank).csv", MH_results)
CSV.write("$(res_dir_MTM)/out$(rank).csv", MTM_results)
MPI.Barrier(comm)
