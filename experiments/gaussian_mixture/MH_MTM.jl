# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Gaussian mixture experiment using MH and MTM
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

# load global libraries
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, LinearAlgebra, StatsBase, Random

# initialize worker processes
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

# source functions
include("../../functions/MH.jl")
include("../../functions/MTM.jl")
include("../../functions/helper_functions.jl")

# results directory
res_dir_MH = "../../results/gaussian_mixture/MH"
res_dir_MTM = "../../results/gaussian_mixture/MTM"
mkpath(res_dir_MH)
mkpath(res_dir_MTM)


# Target distribution ----------------------------------------------------------

function initialize_target(distance::Float64)
	# number of components
  K = 5
	# dimension
	dimension = 2
  # component means
  m1 = zeros(dimension)
  m2 = repeat([distance],dimension)
  m3 = -m2
  m4 = [repeat([distance,-distance], Int(floor(dimension/2))); repeat([distance], mod(dimension,2))]
  m5 = -m4
  mu = [m1, m2, m3, m4, m5]
  # common covariance matrix
  Sigma = I(dimension)
  # component weights
  comp_weights = [1,2,4,2,1]
  tau = comp_weights / sum(comp_weights)

  # Categorical distribution for weights
  comp_dist = Categorical(tau)
  # Component distributions
  comps = [MvNormal(mu[k], Sigma) for k in 1:K]

  return MixtureModel(comps, comp_dist)
end

# function to evaluate the log-posterior
function log_target(fixed::Distribution, sampled::Vector)
	return logpdf(fixed, sampled)
end

dimension = 2

init() = rand(Normal(0,100), 2)


# Global simulation parameters -------------------------------------------------

# total runtime for each run of the algorithm in seconds
t_max_MH = 30.0
t_max_MTM = 360.0
# number of repetitions of each algorithm
reps = 50
# vector of target distribution dimensions
dists = [5., 10., 15., 20., 25., 30.]
# vector of number of candidates
M_vec = [2, 10, 100, 1000]

targets = [initialize_target(d) for d in dists]
# generate baseline samples for the KS distance
KS_baseline = [rand(targets[i], 100000)[1,:] for i in eachindex(targets)]

# manage distribution of simulations across the worker processes
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "dist", "M"]
result_cols = ["n_total", "n_actual", "KS"]
ncols = length(setting_cols) + length(result_cols)
MH_results = DataFrame([Vector{Any}() for _ in 1:(ncols-1)], [setting_cols[1:(end-1)]; result_cols])
MTM_results = DataFrame([Vector{Any}() for _ in 1:ncols], [setting_cols; result_cols])


base_seed = 1

for (j,targ) in enumerate(targets)
	if rank == 0
		println("Distance = $(dists[j])")
	end
	# Run MH
	if rank == 0
		println(" Metropolis-Hastings")
	end
	for id in local_run_ids
		curr_seed = Int(base_seed+(j-1)*reps*(length(M_vec)+1) + id)
		results = MH(t_max_MH, targ, log_target, init, curr_seed)
		iters = results.n_iters
		burn_in = ceil(0.5*iters)
		n0 = Int(iters - burn_in)
		D = ksdist(KS_baseline[j], results.X[n0:end,1])
		push!(MH_results, [id, dists[j], iters, burn_in, D])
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
			results = multi_cw_mtm(t_max_MTM, M, targ, log_target, init, proposal_variance0, curr_seed)
			iters = results.n_iters
			burn_in = ceil(0.5*iters)
			n0 = Int(iters - burn_in)
			D = ksdist(KS_baseline[j], results.X[n0:end,1])
			push!(MTM_results, [id, dists[j], M, iters, burn_in, D])
			GC.gc()
		end
	end
end

CSV.write("$(res_dir_MH)/out$(rank).csv", MH_results)
CSV.write("$(res_dir_MTM/out$(rank).csv", MTM_results)
MPI.Barrier(comm)
