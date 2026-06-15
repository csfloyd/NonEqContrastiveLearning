# Underdamped phase-space FP with marginalized p(x,t) learning (notebook-style).
#
# Usage: julia run_underdamped_trap.jl <input_file> <output_dir>

using FileIO

const _SRC = dirname(@__DIR__)
include(joinpath(_SRC, "Misc.jl"))
using .Misc
include(joinpath(@__DIR__, "TrapNoneqLib.jl"))
using .TrapNoneqLib

args = Base.ARGS
inputFile = string(args[1])
outputDir = string(args[2])

defaultParams = Dict(
    "l" => 1.0,
    "τ" => 0.5,
    "tMax" => 5,
    "rMax" => 25.0,
    "lMax" => 0 * 2.5,
    "dr" => 0.1,
    "dt" => 5e-4, #5e-4
    "mass" => 1.0,
    "pMax" => 5.0, #5
    "dpP" => 0.1,
    "k" => 1.0,
    "ϵk" => 0.0,
    "ϵλ" => 0.25,
    "η" => 5e-3,
    "nSteps" => 2000.0,         # rounded to Int (stored as float for ParseInput)
    "stepStride" => 25, #25.0,       # rounded to Int
    "timeStride" => 20.0,       # rounded to Int
    "kInit" => 1.0,
    "odBool" => 0.0,            # bool/float code: false/0=underdamped integrator, true/1=overdamped integrator
    "neu" => 1.0,              # float code: 0=periodic FD, 1=Neumann (ghost points)
    "marginalize" => 1.0,      # float code: 0=full ρ(x,p) saves, 1=∫dp ρ only
    "save_every" => 1.0,       # rounded to Int; stride for snapshots inside the rollout
    "lambdaProtocol" => 0.0,   # float code: 0=sine+ϵλ, 1=linear, 2=jump_plateau
    "lambdaUpdate" => 0.0,     # float code: 0=standard, 1=convolved
    "kKernel" => 1.0,          # real scalar (kernel decay), not a 0/1 flag
    "freezeEndpoints" => 0.0, # float code: 0=false, 1=freeze λ at endpoints
)

parameters = deepcopy(defaultParams)
inputParams = Misc.ParseInput(inputFile)
for p in keys(inputParams)
    parameters[p] = inputParams[p]
end

l = parameters["l"]
τ = parameters["τ"]
tMax = parameters["tMax"] / τ
rMax = parameters["rMax"] / l
lMax = parameters["lMax"] / l
dr = parameters["dr"] / l
dt = parameters["dt"] / τ

od_raw = get(parameters, "odBool", 0.0)
use_overdamped = false
if od_raw isa Bool
    use_overdamped = od_raw
elseif od_raw isa Number
    use_overdamped = Int(round(od_raw)) != 0
elseif od_raw isa AbstractString
    od_token = lowercase(strip(od_raw))
    if od_token in ("1", "true", "t", "yes", "y", "on")
        use_overdamped = true
    elseif od_token in ("0", "false", "f", "no", "n", "off")
        use_overdamped = false
    else
        error("Invalid odBool value: $od_raw. Use true/false or 0/1.")
    end
else
    error("Invalid odBool type: $(typeof(od_raw)). Use true/false or 0/1.")
end

D = 1.0
kBT = 1.0
β = 1 / kBT
μ = D / kBT
mass = parameters["mass"]

pScale = sqrt(mass / β)
pMax = parameters["pMax"] / pScale
dpP = parameters["dpP"] / pScale
neu = parameters["neu"] != 0.0
marginalize = parameters["marginalize"] != 0.0
save_every = Int(max(1, round(parameters["save_every"])))

tDomain = collect(0:dt:tMax)
rDomain = collect(0:dr:(rMax-dr))
pDomain = collect(-pMax:dpP:pMax)

r0 = rMax / 2 - lMax / 2
ϵλ = parameters["ϵλ"] / l
k0 = parameters["k"]
ϵk = parameters["ϵk"]
kStFunc(t) = ϵk * sin(t * 2 * pi / tMax) + k0
kStTraj = kStFunc.(tDomain)

λ_prot = Int(round(get(parameters, "lambdaProtocol", 0.0)))
if λ_prot == 1
    λStTraj = lambda_st_linear(tDomain, r0, r0 + lMax)
elseif λ_prot == 2
    λStTraj = lambda_st_jump_plateau(tDomain, r0, r0 + lMax, tMax)
else
    λStFunc(t) = lMax * t / tMax + ϵλ * sin(t * 4 * pi / tMax) + r0
    λStTraj = λStFunc.(tDomain)
end

η = parameters["η"] / l^2
nSteps = Int(round(parameters["nSteps"]))
stepStride = Int(round(parameters["stepStride"]))
timeStride = Int(round(parameters["timeStride"]))
λInit = deepcopy(r0)
kInit = deepcopy(parameters["kInit"])

use_conv = Int(round(get(parameters, "lambdaUpdate", 0.0))) == 1
kKernel = Float64(parameters["kKernel"])
freeze_endpoints = get(parameters, "freezeEndpoints", 0.0) != 0.0

pInit = pEq(rDomain, λStTraj[1], kStTraj[1], kBT)
ρpEq = exp.(-0.5 .* (pDomain .^ 2)) ./ sqrt(2 * pi)
pInit2D = pInit .* permutedims(ρpEq)

mode_label = use_overdamped ? "overdamped" : "underdamped"
println("=== UnderdampedTrap teacher (integrator=$(mode_label), marginalized=$(marginalize)) ===")
if use_overdamped
    @time pStTraj = GeneratepTrajectory(rDomain, tDomain, pInit, λStTraj, kStTraj, dr, dt, D, μ, neu)
else
    @time pStTraj = GeneratepTrajectoryUnderdamped(
        rDomain,
        pDomain,
        tDomain,
        pInit2D,
        λStTraj,
        kStTraj,
        dr,
        dpP,
        dt,
        D,
        μ,
        mass;
        marginalize = marginalize,
        neu = neu,
        save_every = save_every,
    )
end

λTrajList_FP = []
kTrajList_FP = []
pTrajList_FP = []

λTraj_FP = [λInit for _ in 1:length(pStTraj)]
kTraj_FP = [kInit for _ in 1:length(pStTraj)]
pInitL_FP = use_overdamped ? deepcopy(pInit) : deepcopy(pInit2D)

@time for i in 1:nSteps
    if i % 100 == 0
        GC.gc()
    end
    if use_overdamped
        pTraj_FP = GeneratepTrajectory(rDomain, tDomain, pInitL_FP, λTraj_FP, kTraj_FP, dr, dt, D, μ, neu)
    else
        pTraj_FP = GeneratepTrajectoryUnderdamped(
            rDomain,
            pDomain,
            tDomain,
            pInitL_FP,
            λTraj_FP,
            kTraj_FP,
            dr,
            dpP,
            dt,
            D,
            μ,
            mass;
            marginalize = marginalize,
            neu = neu,
            save_every = save_every,
        )
    end

    if use_conv
        UpdateλTrajConvolved!(pTraj_FP, pStTraj, λTraj_FP, kTraj_FP, rDomain, dr, dt, η, kKernel; freeze_endpoints = freeze_endpoints)
    else
        UpdateλTraj!(pTraj_FP, pStTraj, λTraj_FP, kTraj_FP, rDomain, dr, η; freeze_endpoints = freeze_endpoints)
    end
    if ϵk != 0
        UpdatekTraj!(pTraj_FP, pStTraj, λTraj_FP, kTraj_FP, rDomain, dr, η)
    end

    if (i == 1) || (i % stepStride == 0)
        push!(λTrajList_FP, deepcopy(λTraj_FP[1:timeStride:end]))
        push!(kTrajList_FP, deepcopy(kTraj_FP[1:timeStride:end]))
        push!(pTrajList_FP, deepcopy(pTraj_FP[1:timeStride:end]))
    end
end

objName = "SavedData"
pathName = outputDir * objName * ".jld2"

@time save(
    pathName,
    "parameters",
    parameters,
    "pStTraj",
    pStTraj[1:timeStride:end],
    "λStTraj",
    λStTraj[1:timeStride:end],
    "kStTraj",
    kStTraj[1:timeStride:end],
    "pTrajList",
    pTrajList_FP,
    "λTrajList",
    λTrajList_FP,
    "kTrajList",
    kTrajList_FP,
    "rDomain",
    rDomain,
    "pDomain",
    pDomain,
    "dynamics",
    "underdamped",
    "integrator",
    mode_label,
)

println("Done saving results to ", pathName)
