srcPath = "/project/svaikunt/csfloyd/TrainingNematic/JuliaCode/"
include(srcPath * "SimMain.jl")
include(srcPath * "Misc.jl")
include(srcPath * "SharedStructs.jl")
include(srcPath * "Training.jl")
using .SharedStructs
using .Training
using FileIO

args = Base.ARGS;

# set input/output
inputFile = string(args[1])
outputDir = string(args[2])

# set default parameters
defaultParams = Dict(
# grid params
"Nx" => 100,
"Ny" => 100,
"dx" => 1.0,
"dt" => 1.0,
"tau" => 1,
"nSteps" => 2500,
"startCollecting" => 0,
"seed" => 0,
    
# boundary conditions
"bcLB_mX" => "pbc",
"bcLB_pX" => "pbc",
"bcLB_mY" => "pbc",
"bcLB_pY" => "pbc",

"bcBE_X" => "pbc",
"bcBE_Y" => "pbc",

"bcRAD_X" => "pbc",
"bcRAD_Y" => "pbc",
    
# friction force
"friction" => 10, # LU

# Beris-Edwards
# Q model params, all LU
"lambdaBE" => 0.7,
#"A0BE" => 0.1,
"A0BE" => 0.1,
"UBE" => 3.5,
"LBE" => 0.1,
# shared params
"thetaInit" => pi/4,
"GammaBE" => 1.5,
"BERand" => false,
"PInit" => (1/4) + (3/4) * sqrt(1 - 8/(3*3.5)), # 0.6159,
"EricksenBool" => true,
    
# pulling/learning params
"learning" => (false, true),
"screenRadius" => 15,
"screenWidth" => 5,
"tweezerType" => "quad",
#"pattern" => "straight",
#"vomega" => 0.03, #0.0175,
"pattern" => "circ",
"vomega" => (pi/2) * (2500/2500),
"offX" => -25,
"offY" => 0,
"q" => 0*3*pi/4,
"translateBool" => false,
    
# training params
"beta" => 4.0, #4.0,
"betaEl" => 0.75, #-0.2
"nTrainSteps" => 1000,
"timeStrideRec" => 50,
"trainingStride" => 125,
"clampMin" => -12.0, 
"clampMax" => 12.0,
"clampBool" => true,
#"Dalpha" => 1e-4
"termThresh" => 5,

## sequence learning parameters
"seqBool" => false, # whether to load experiment from a previous SavedData file or not 
"Nseq" => 3, # how many sequences are there
"seqNum" => 2, # the label which has been appended to parentDirectoryName directory manually by the user

## restart parameters
"restartBool" => false, # whether to load experiment from a previous SavedData file or not 
"parentDirectoryName" => "Dirs_beta_pull_circ_long", # the name of the parent folder containing all the param trials
"restartLabel" => "_R" # the label which has been appended to parentDirectoryName directory manually by the user

);

# set parameters
inputParams = Misc.ParseInput(inputFile);
parameters = deepcopy(defaultParams)
for p in keys(inputParams)
    parameters[p] = inputParams[p]
end


### generate target trajectory

restart = parameters["restartBool"]

global nematicArray = []
global velocityArray = []
global activityArray = []
global fldgArray = []

global nematicInit = []

if restart

    # the next 2 lines convert, e.g., ".../Dirs/Dirs_ks/ks_1/" to ".../Dirs/Dirs_ks_R/ks_1/SavedData.jld2"
    labeledOutputDir = replace(outputDir, parameters["parentDirectoryName"] => parameters["parentDirectoryName"] * parameters["restartLabel"]) 
    pathToLoadRestartFile = labeledOutputDir * "SavedData.jld2" 
    d = load(pathToLoadRestartFile)

    parameters = deepcopy(d["parameters"]); # overwrite parameters
    global grid = Grid2D(parameters["Nx"], parameters["Ny"], parameters["dx"]);

    global extActivityArray = deepcopy(d["extActivityArray"]);
    global traceArray = deepcopy(d["traceArray"]);
    global nematicArray = deepcopy(d["nematicArray"]);

    global activityArrayList = deepcopy(d["activityArrayList"]);
    global velocityArrayList = deepcopy(d["velocityArrayList"]);
    global nematicArrayList = deepcopy(d["nematicArrayList"]);
    global agentHandlerArrayList = deepcopy(d["agentHandlerArrayList"]);
    global traceArrayList = deepcopy(d["traceArrayList"]);

elseif parameters["seqBool"]

    global newnSteps = Int(floor(parameters["nSteps"] / parameters["Nseq"]))

    global grid = Grid2D(parameters["Nx"], parameters["Ny"], parameters["dx"]);

    # initialize activityField
    global extActivityArray = []
    for i = 1:newnSteps
        push!(extActivityArray, ScalarSoA2D(grid))
    end

    # initialize traceSoA
    global traceArray = []
    for i = 1:newnSteps
        push!(traceArray, ScalarSoA2D(grid))
    end

    global activityArrayList = []
    global agentHandlerArrayList = []
    global velocityArrayList = []
    global nematicArrayList = []
    global traceArrayList = []

    if parameters["seqNum"] > 1
        # load from s-1, outputDir is like "...Dirs/Dirs_ks/Seq_2/ks_1/" 
        labeledOutputDir = replace(outputDir, "Seq_" * string(parameters["seqNum"]) => "Seq_" * string(parameters["seqNum"]-1)) # load the previous sequence
        pathToLoadRestartFile = labeledOutputDir * "SavedData.jld2" 
        d = load(pathToLoadRestartFile)
        nematicInit = deepcopy(d["nematicArray"][end]) # nematicSoA
    end 

else # normal case 

    global grid = Grid2D(parameters["Nx"], parameters["Ny"], parameters["dx"]);

    # initialize activityField
    global extActivityArray = []
    for i = 1:parameters["nSteps"]
        push!(extActivityArray, ScalarSoA2D(grid))
    end

    # initialize traceSoA
    global traceArray = []
    for i = 1:parameters["nSteps"]
        push!(traceArray, ScalarSoA2D(grid))
    end

    global activityArrayList = []
    global agentHandlerArrayList = []
    global velocityArrayList = []
    global nematicArrayList = []
    global traceArrayList = []
end

translateBool = parameters["translateBool"]
if !translateBool
    # do tweezer protocol 
    (targetVelocityArray,
    targetNematicArray,
    targetActivityArray,
    targetAgentHandlerArray) = SimMain.InitializeAndRun(parameters, "tweezers");
    targetFldgArray = Training.GetFldgArray(grid, parameters, targetNematicArray);
else
    v = 5 / parameters["nSteps"]
    nematicSoA = Training.InitializeDefectPair(grid, parameters["PInit"], parameters["offX"], parameters["offY"], parameters["q"])
    (targetNematicArray, targetFldgArray) = Training.GenerateTrajectoryX(grid, parameters, nematicSoA, v, parameters["nSteps"]);
    targetVelocityArray = [VectorSoA2D(grid) for _ in 1:length(targetNematicArray)]
    targetActivityArray = [ScalarSoA2D(grid) for _ in 1:length(targetNematicArray)]
    targetAgentHandlerArray = [Training.AgentHandler(grid, i, parameters["bcBE_X"], parameters["bcBE_Y"]) for i in targetNematicArray]
end

if parameters["seqBool"]   
    parameters["nSteps"] = newnSteps # change the number of time steps to nSteps / NSeq

    # index the right part of the target trajectory
    startInd = parameters["nSteps"] * (parameters["seqNum"] - 1) + 1
    lastInd = parameters["nSteps"] * parameters["seqNum"]

    targetVelocityArray = targetVelocityArray[startInd:lastInd]
    targetNematicArray = targetNematicArray[startInd:lastInd]
    targetActivityArray = targetActivityArray[startInd:lastInd]
    targetAgentHandlerArray = targetAgentHandlerArray[startInd:lastInd]
    targetFldgArray = targetFldgArray[startInd:lastInd]

end


(screenArrayPlus, screenArrayMinus) = Training.GetScreenArrays(grid, parameters, targetAgentHandlerArray)

global savedNematicArray = []
# run with new field
for n in 1:parameters["nTrainSteps"]

    velocityArray = nothing
    nematicArray = nothing
    acitivityArray = nothing
    agentHandlerArray = nothing
    fldgArray = nothing
    if n % 5 ==0
       GC.gc()
    end 

    (velocityArray,
    nematicArray,
    activityArray,
    agentHandlerArray) = SimMain.InitializeAndRun(parameters, "training", extActivityArray, nematicInit);
    fldgArray = Training.GetFldgArray(grid, parameters, nematicArray);
    global savedNematicArray = deepcopy(nematicArray)

    #oldExtActivityArray = deepcopy(extActivityArray)

    #Training.TrainingStepCurv!(extActivityArray, fldgArray, targetFldgArray, parameters, traceArray, screenArrayMinus)

    threshArrayMinus = Training.GetThreshArray(grid, agentHandlerArray, targetAgentHandlerArray, parameters["termThresh"])
    Training.TrainingStep!(extActivityArray, fldgArray, targetFldgArray, parameters, true, traceArray, screenArrayMinus, threshArrayMinus)

    #Training.TrainingStepPlusTargetDot!(grid, targetAgentHandlerArray, extActivityArray, fldgArray, targetFldgArray, nematicArray, parameters, traceArray, screenArrayPlus)
    #Training.TrainingStepPlusSum!(grid, extActivityArray, fldgArray, targetFldgArray, nematicArray, parameters, true, traceArray)
    #Training.TrainingStepPlusRot!(grid, parameters["rot"], extActivityArray, fldgArray, targetFldgArray, nematicArray, parameters, true, traceArray)
    #Training.TrainingStepGradSq!(extActivityArray, fldgArray, targetFldgArray, parameters, true, traceArray)
    #Training.TrainingStepQDotDiff!(grid, extActivityArray, nematicArray, targetNematicArray, parameters, targetFldgArray, true)
    #Training.DiffusiveRegularization!(grid, extActivityArray, oldExtActivityArray, parameters)

    if parameters["clampBool"]
        Training.ClampActivity!(extActivityArray, parameters["clampMin"], parameters["clampMax"])
    end

    Training.UpdateElligibilityTrace!(traceArray, fldgArray, parameters)

    if (n == 1) || (n % parameters["trainingStride"] == 0)
        push!(activityArrayList, deepcopy(extActivityArray[1:parameters["timeStrideRec"]:end]))
        push!(velocityArrayList, deepcopy(velocityArray[1:parameters["timeStrideRec"]:end]))
        push!(nematicArrayList, deepcopy(nematicArray[1:parameters["timeStrideRec"]:end]))
	    push!(agentHandlerArrayList, deepcopy(agentHandlerArray[1:parameters["timeStrideRec"]:end]))
        push!(traceArrayList, deepcopy(traceArrayList[1:parameters["timeStrideRec"]:end]))
    end
    
    println(n)
end


# save results
objName = "SavedData"
pathName = outputDir * objName * ".jld2"

@time save(pathName,
"parameters", parameters,

# targets
"targetVelocityArray", targetVelocityArray[1:parameters["timeStrideRec"]:end],
"targetNematicArray", targetNematicArray[1:parameters["timeStrideRec"]:end],
"targetActivityArray", targetActivityArray[1:parameters["timeStrideRec"]:end],
"targetAgentHandlerArray", targetAgentHandlerArray[1:parameters["timeStrideRec"]:end],
"targetFldgArray", targetFldgArray[1:parameters["timeStrideRec"]:end],

# decimated learned curves
"activityArrayList", activityArrayList,
"velocityArrayList", velocityArrayList,
"nematicArrayList", nematicArrayList,
"agentHandlerArrayList", agentHandlerArrayList,
"traceArrayList", traceArrayList,

# full last trajectories, for restarts
"traceArray", traceArray,
"nematicArray", savedNematicArray,
"extActivityArray", extActivityArray
)

println("Done saving results.")
