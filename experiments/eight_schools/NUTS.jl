# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Eight schools experiments for NUTS via Stan
# Authors: Renny Doig and Liangliang Wang

# Preliminaries ----------------------------------------------------------------
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, LinearAlgebra, StatsBase, Random
using Stan, StanSample, MCMCChains

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

# source functions
include("../../functions/helper_functions.jl")

# results directory
res_dir = "../../results/eight_schools/NUTS"
mkpath(res_dir)


# Set up data ------------------------------------------------------------------

ES_data = (J=8, y = [28,8,-3,7,-1,1,18,12], sigma = [15.0,10,16,11,9,11,10,18])


# Define target distribution ---------------------------------------------------

ES_model = "data {
  int<lower=0> J; // number of schools
  array[J] real y; // estimated treatment
  array[J] real<lower=0> sigma; // std of estimated effect
}
parameters {
  array[J] real theta; // treatment effect in school j
  real mu; // hyper-parameter of mean
  real<lower=0> tau; // hyper-parameter of sdv
}
model {
  tau ~ cauchy(0, 5); // a non-informative prior
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
  mu ~ normal(0, 5);
}
";

dimension = 10

# Run experiment ---------------------------------------------------------------

N_iters = 100000
reps = 50

# initialize base Stan model
stan_model = SampleModel("eight_schools", ES_model)

# allocating runs to each process
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "runtime"]
result_cols = [["ESS.$i" for i in 1:dimension]; ["Rhat.$i" for i in 1:dimension]; ["theta$i" for i in 1:8]; "mu"; "tau"]
n_cols = length(setting_cols) + length(result_cols)
local_results = DataFrame([Vector{Any}() for _ in 1:n_cols], [setting_cols; result_cols])

base_seed = 1

for id in local_run_ids
	curr_seed = Int(base_seed + id)
	runtime = @elapsed result_obj = stan_sample(stan_model; data=ES_data, num_chains=1, num_samples=N_iters, num_warmups=Int(ceil(N_iters*0.5)), seed=curr_seed)
	result_df = read_samples(stan_model, :dataframe)
	ESS = ess.(eachcol(result_df), relative=true)
	Rhat = rhat.(eachcol(result_df))
	means = mean.(eachcol(result_df))
	push!(local_results, [id; runtime; ESS; Rhat; means])
	println("Completed run $(id).")
end

CSV.write("$(res_dir)/out$(rank).csv", local_results)
MPI.Barrier(comm)
