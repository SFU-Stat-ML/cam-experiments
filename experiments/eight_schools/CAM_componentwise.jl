# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Eight schools experiment using component-wise CAM
# Authors: Renny Doig and Liangliang Wang

# Preliminaries ----------------------------------------------------------------
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, LinearAlgebra, StatsBase, Random, MCMCChains

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

# source functions
include("../../functions/CAM_componentwise.jl")
include("../../functions/helper_functions.jl")
include("../../functions/ASMC.jl")

# results directory
res_dir = "../../results/eight_schools/componentwise"
mkpath(res_dir)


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

function prior(x::Vector)
	lp = logpdf(Normal(0,5), x[end-1])
	lp += logpdf(Cauchy(0,5), exp(x[end])) - log(2) + x[end]
	lp += sum(logpdf.(Normal(x[end-1], exp(x[end])), x[1:(end-2)]))
	return lp
end

# define data for the ES model
ES_data = (y = [28,8,-3,7,-1,1,18,12], sigma = [15.0,10,16,11,9,11,10,18])


# Auxiliary samplers -----------------------------------------------------------

struct Discrete_sampler
	dim::Integer
	Discrete_sampler(dim) = new(dim)
end
function aux_sample(s::Discrete_sampler)
	# define a 5D grid: 21 equally spaced points along [-50, 50] in each dimension
	grid_points = -20:5:20
	# sample uniformly across grid for each dimension
	Z = sample(grid_points, s.dim)
	return (Z=Z, CovZ=ones(s.dim)) 
end
function Base.show(io::IO, obj::Discrete_sampler)
	print(io, "Discrete")
end

struct Gaussian_sampler
	dim::Integer
	SD::Float64
	Gaussian_sampler(dim, SD) = new(dim, SD)
end
function aux_sample(s::Gaussian_sampler)
	return (Z = rand(Normal(0,s.SD), s.dim), CovZ = ones(s.dim))
end
function Base.show(io::IO, obj::Gaussian_sampler)
	print(io, "Gaussian")
end

# initialization distribution needed to set up ASMC auxiliaries
struct init_asmc <: ContinuousMultivariateDistribution
	dim::Int
	init_asmc(dim) = new(Int(dim))
end
function Distributions.rand(d::init_asmc)
	mu = rand(Normal(0,5))
	tau = log(abs(rand(Cauchy(0,5))))
	theta = rand(Normal(mu, exp(tau)), d.dim-2)
	return [theta; mu; tau]
end
function Distributions.logpdf(::init_asmc, x::Vector{<:Real})
	lmu = logpdf(Normal(0,5), x[end-1])
	ltau = logpdf(Cauchy(0,5), exp(x[end])) - log(2) + x[end]
	ltheta = sum(logpdf.(Normal(x[end-1], exp(x[end])), x[1:(end-2)]))
	return lmu + ltau + ltheta
end

struct ASMC_post_sampler
	K::Integer
	X::Array
	Cov::Array
	W::Vector
	R::Integer
	function ASMC_post_sampler(dim::Integer)
		# number of particles
		K = 1000
		# proposal covariance
		Cov_asmc = ones(dim)*0.5
		# algorithm parameters
		asmc_param = (array_init_size=100, eps=0.5, phi=0.8)
		# prior and reference densities
		function reference(x::Vector{<:Real})
			lmu = logpdf(Normal(0,5), x[end-1])
			ltau = logpdf(Cauchy(0,5), exp(x[end])) - 2 + x[end]
			ltheta = sum(logpdf.(Normal(x[end-1], exp(x[end])), x[1:(end-2)]))
			return lmu + ltau + ltheta
		end
		particles = ASMC(K, Cov_asmc, asmc_param, init_asmc(dim), ES_data, log_target, prior, prior, false)
		Cov_est = cov(particles.theta[particles.R,:,:], weights(particles.W[particles.R,:]))
		new(K, particles.theta[particles.R,:,:], Cov_est, particles.W[particles.R,:], particles.R)
	end
end
function aux_sample(s::ASMC_post_sampler)
	k = sample(1:s.K, pweights(s.W), 1)
	Z = s.X[k, :]
	return (Z=vec(Z), CovZ=diag(s.Cov))
end
function Base.show(io::IO, obj::ASMC_post_sampler)
	print(io, "ASMC-post")
end

struct ASMC_all_sampler
	K::Integer
	X::Array
	Cov::Array
	W::Matrix
	R::Integer
	function ASMC_all_sampler(dim::Integer)
		# number of particles
		K = 1000
		# proposal covariance
		Cov_asmc = ones(dim)*0.5
		# algorithm parameters
		asmc_param = (array_init_size=100, eps=0.5, phi=0.8)
		# prior and reference densities
		particles = ASMC(K, Cov_asmc, asmc_param, init_asmc(dim), ES_data, log_target, prior, prior, false)
		Cov_est = Vector{Matrix}(undef, particles.R)
		for r in 1:particles.R
			Cov_est[r] = cov(particles.theta[r,:,:], weights(particles.W[r,:]))
		end
		new(K, particles.theta, Cov_est, particles.W, particles.R)
	end
end
function aux_sample(s::ASMC_all_sampler)
	r = sample(1:s.R)
	k = sample(1:s.K, pweights(s.W[r,:]), 1)
	Z = s.X[r,k, :]
	return (Z=vec(Z), CovZ=diag(s.Cov[r]))
end
function Base.show(io::IO, obj::ASMC_all_sampler)
	print(io, "ASMC-all")
end


# Set up experiment settings ---------------------------------------------------

reps = 50
t_max = 2000.0
M_vec = [2, 10, 100, 1000, 10000]

## Create auxiliary samplers
# start by setting seed, since the ASMC auxiliaries involve random number generation
Random.seed!(1)
samplers = [Discrete_sampler(dimension), ASMC_post_sampler(dimension), ASMC_all_sampler(dimension)]

# define initialization function
function global_init()
	mu = rand(Normal(0,5))
	tau = log(abs(rand(Cauchy(0,5))))
	theta = rand(Normal(mu, exp(tau)), 8)
	return [theta; mu; tau]
end

# allocating runs to each process
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "sampler", "M"]
result_cols = ["n_total"; "n_actual"; ["ESS.$i" for i in 1:dimension]; ["Rhat.$i" for i in 1:dimension]; ["RW.$i" for i in 1:dimension]; ["Aux.$i" for i in 1:dimension]; ["theta$i" for i in 1:8]; "mu"; "tau"]
ncols = length(setting_cols) + length(result_cols)
local_results = DataFrame([Vector{Any}() for _ in 1:ncols], [setting_cols; result_cols])

for (i_s, s) in enumerate(samplers)
	if rank == 0
		println(" Sampler: $(string(s))")
	end

	for (i_M, M) in enumerate(M_vec)
		if rank == 0
			println("  M: $M")
		end
		
		K = 1
		# set base seed for all reps so that each simulation has a unique seed
		base_seed = 1 + (i_M-1)*reps + (i_s-1)*length(M_vec)*reps

		for id in local_run_ids
			results = ATM_CW(t_max, M, K, global_init, s, ES_data, log_target, Int(base_seed+id))
			iters = results.n_iter
			n_actual = get_burnin(results.X, iters)
			n0 = Int(iters - n_actual)
      results.X[:,10] = exp.(results.X[:,10])
			prop_RW = mean.(eachcol(results.candidates[n0:end,:] .== 1))
			prop_Aux = mean.(eachcol(results.candidates[n0:end,:] .== 2))
			ESS = ess.(eachcol(results.X[n0:end,:]), relative=true)
			Rhat = rhat.(eachcol(results.X[n0:end,:]))
			means = mean.(eachcol(results.X[n0:end,:]))
			push!(local_results, [id; string(s); M; iters; n_actual; ESS; Rhat; prop_RW; prop_Aux; means])
			GC.gc()
		end
	end
end

CSV.write("$(res_dir)/out$(rank).csv", local_results)
MPI.Barrier(comm)
