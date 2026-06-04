# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Eight schools experiment for Metropolis-Hastings and Multiple-Try Metropolis
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, LinearAlgebra, StatsBase, Random, MCMCChains

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

# source functions
include("../../functions/helper_functions.jl")
include("../../functions/MH.jl")
include("../../functions/MTM.jl")

# results directory
res_dir_MH = "../../results/eight_schools/MH"
res_dir_MTM = "../../results/eight_schools/MTM"
mkpath(res_dir_MH)
mkpath(res_dir_MTM)


# Set up target distribution ---------------------------------------------------

# dimension of the state space, taken from the posteriordb repo
dimension = 10

# define global prior distributions
global mu_prior = Normal(0, 5)
global tau_prior = Cauchy(0, 5)

# log of the target distribution: y is the "data" (fixed parameters), and x are the sampled quantities
# x <- theta[1:8], mu, tau
function log_target(fixed::Any, sampled::Vector)
	# hyperpriors on mu and tau
	lt = logpdf(mu_prior, sampled[end-1])
	lt += logpdf(tau_prior, exp(sampled[end])) - log(2) + sampled[end]
	# prior on theta
	theta_prior = Normal(sampled[end-1], exp(sampled[end]))
	lt += sum(logpdf.(theta_prior, sampled[1:(end-2)]))
	# likelihood of data
	lt += logpdf(MvNormal(sampled[1:(end-2)], fixed.sigma), fixed.y)
	return lt
end

# define data for the ES model
ES_data = (y = [28,8,-3,7,-1,1,18,12], sigma = [15.0,10,16,11,9,11,10,18])


# Set up experiment settings ---------------------------------------------------

reps = 50
t_max_MH = 60.0
t_max_MTM = 2000.0
M_vec = [2, 10, 100, 1000, 10000]

function global_init()
	mu = rand(Normal(0,5))
	tau = log(abs(rand(Cauchy(0,5))))
	theta = rand(Normal(mu, exp(tau)), dimension-2)
	return [theta; mu; tau]
end

# allocating runs to each process
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "M"]
result_cols = ["n_total"; "n_actual"; ["ESS.$i" for i in 1:dimension]; ["Rhat.$i" for i in 1:dimension]; ["theta$i" for i in 1:8]; "mu"; "tau"]
ncols = length(setting_cols) + length(result_cols)
MH_results = DataFrame([Vector{Any}() for _ in 1:(ncols-1)], [setting_cols[1:(end-1)]; result_cols])
MTM_results = DataFrame([Vector{Any}() for _ in 1:ncols], [setting_cols; result_cols])

base_seed = 1

if rank == 0
	println("Metropolis-Hastings")
end
for id in local_run_ids
	results = MH(t_max_MH, ES_data, log_target, global_init, Int(base_seed+id))
	iters = results.n_iters
	n_actual = get_burnin(results.X, iters)
	n0 = Int.(iters - n_actual)
  results.X[:,10] = exp.(results.X[:,10])
	ESS = ess.(eachcol(results.X[n0:end,:]), relative=true)
	Rhat = rhat.(eachcol(results.X[n0:end,:]))
	means = mean.(eachcol(results.X[n0:end,:]))
	push!(MH_results, [id; iters; n_actual; ESS; Rhat; means])
	GC.gc()
end

println(" Saving Metropolis-Hastings results for process $rank")
CSV.write("$(res_dir_MH)/out$(rank).csv", MH_results)

if rank == 0
	println("Multiple-try Metropolis")
end
for (k, M) in enumerate(M_vec)
	if rank == 0
		println(" Using M=$M")
	end
	# set base seed for all reps so that each simulation has a unique seed
	curr_seed = base_seed + reps

	# initial proposal variance for balanced selection adaptation
	proposal_variance0 = [collect(range(-5, 5, length=M)) for _ in 1:dimension]
	for id in local_run_ids
		results = multi_cw_mtm(t_max_MTM, M, ES_data, log_target, global_init, proposal_variance0, Int(curr_seed+id))
		iters = results.n_iters
		n_actual = get_burnin(results.X, iters)
		n0 = Int.(iters - n_actual)
		results.X[:,10] = exp.(results.X[:,10])
		ESS = ess.(eachcol(results.X[n0:end,:]), relative=true)
		Rhat = rhat.(eachcol(results.X[n0:end,:]))
    means = mean.(eachcol(results.X[n0:end,:]))
		push!(MTM_results, [id; M; iters; n_actual; ESS; Rhat; means])
		GC.gc()
	end
end

println(" Saving Multiple-try Metropolis results for process $rank")
CSV.write("$(res_dir_MTM)/out$(rank).csv", MTM_results)

MPI.Barrier(comm)
