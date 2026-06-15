module SimMain

    using Random
    using FileIO

    include("MathFunctions.jl")
    using .MathFunctions

    include("SharedStructs.jl")
    using .SharedStructs

    include("TestCases.jl")
    include("Training.jl")
    include("BerisEdwards.jl")
    include("Misc.jl")
    include("Analysis.jl")

    function InitializeAndRun(parameters, runMode = "normal", extActivityArray = [], nematicInit = [])
                
        ########################################################################################
        #
        #                    Load the parameters into global variables
        #
        ########################################################################################

        println("Initializing...")

        # General params
        global Nx = parameters["Nx"] 
        global Ny = parameters["Ny"]
        global dx = parameters["dx"] # set to 1
        global dt = parameters["dt"] # set to 1
        global tau = parameters["tau"] # collision time
        global nSteps = parameters["nSteps"] # number of steps to run
        global seed = parameters["seed"] # random seed - will use this if this it is not zero
        global tRatio = dt / tau # defined for convenience

        ### Boundary conditions
        # LB conditions
        global bcLB_pX = parameters["bcLB_pX"] # LB condition on +x wall
        global bcLB_mX = parameters["bcLB_mX"] # LB condition on -x wall
        global bcLB_pY = parameters["bcLB_pY"] # LB condition on +y wall
        global bcLB_mY = parameters["bcLB_mY"] # LB condition on -y wall
        # BE conditions
        global bcBE_X = parameters["bcBE_X"] # BE condition in x direction
        global bcBE_Y = parameters["bcBE_Y"] # BE condition in x direction

        ### Friction force
        global friction = parameters["friction"] # LU
        
        ### Beris-Edwards params
        # Q model 
        global lambdaBE = parameters["lambdaBE"] # flow-alignment parameter
        global A0BE = parameters["A0BE"] # from Landau de-Gennes energy
        global UBE = parameters["UBE"] # sets equilibrium nematic ordering
        global LBE = parameters["LBE"] # one-constant stiffness
        # Shared 
        global thetaInit = parameters["thetaInit"] # initial orientation
        global BERand = parameters["BERand"] # true or false to randomize initial orientations
        global GammaBE = parameters["GammaBE"] # rotation diffusion constant
        global PInit = parameters["PInit"] # interpret as q_initial for Q model, P0 for P model
        global EricksenBool = parameters["EricksenBool"] # whether to include Ericksen stress

        ### learning params
        global learning = parameters["learning"] # (1,0), etc.
        global pattern = parameters["pattern"]
        global offX = parameters["offX"]
        global offY = parameters["offY"]
        global q = parameters["q"]
        global vomega = parameters["vomega"] # v or omega 
        global termThresh = parameters["termThresh"]
        global termFlag = (false)

        ########################################################################################
        #
        #               Initialize the various fields using the global variables
        #
        ########################################################################################

        ### Create the grid and the boundary inds
        global grid = Grid2D(Nx, Ny, dx)
        global indCollection = GetBulkBoundaryInds2D(grid)
        global LBBCIDVec = [LBBCID(bcLB_mX), LBBCID(bcLB_pX), LBBCID(bcLB_mY), LBBCID(bcLB_pY)]

        ### Set the random seed if using it
        if seed != 0
            Random.seed!(seed)
        end

        # velocity init
        global velocitySoA = VectorSoA2D(grid);
    
        # Beris-Edwars init
        global beParams = BerisEdwards.BEQParams(lambdaBE, A0BE, UBE, LBE, GammaBE)
        if nematicInit == []
            global nematicSoA = Training.InitializeDefectPair(grid, PInit, offX, offY, q)
        else
            global nematicSoA = deepcopy(nematicInit)
        end
        global agentHandler = Training.AgentHandler(grid, nematicSoA, bcBE_X, bcBE_Y)

        ### Activity init
        global activeParams = BerisEdwards.ActiveParams(1.0, 0)
        global activityField = ScalarSoA2D(grid)
        activityField.Values .= 0.0
 
        ## set linear pulling
        if pattern == "straight"
            global rtA = 0
            global rtB = nSteps
            global aIB = 25

            global pullingProtocolPlus = Training.PullingProtocol()
            if learning[1]
                global rOffp = [0.0, parameters["vomega"] * rtB]
                global r0p = deepcopy(agentHandler.PlusDefects[1].Position)
                global rBp = r0p .+ rOffp
                Training.AddrLeg(pullingProtocolPlus, Training.rExtLeg(r0p, r0p, -1e5, 0, aIB)) # 
                Training.AddrLeg(pullingProtocolPlus, Training.rExtLeg(r0p, rBp, 0, nSteps, aIB)) # this is the first leg
                Training.AddrLeg(pullingProtocolPlus, Training.rExtLeg(rBp, rBp, nSteps, 1e5, aIB)) # stay put
            end

            global pullingProtocolMinus = Training.PullingProtocol()
            if learning[2]
                th = 2*pi/3
	            x = parameters["vomega"] * rtB
		        global rOffm = [- x * sin(th), x * cos(th)]
                #global rOffm = [0.0, parameters["vomega"] * rtB]
                #global rOffm = [parameters["vomega"] * rtB, 0.0]
                global r0m = deepcopy(agentHandler.MinusDefects[1].Position)
                global rBm = r0m .+ rOffm
                Training.AddrLeg(pullingProtocolMinus, Training.rExtLeg(r0m, r0m, -1e5, 0, aIB)) # 
                Training.AddrLeg(pullingProtocolMinus, Training.rExtLeg(r0m, rBm, 0, nSteps, aIB)) # this is the first leg
                Training.AddrLeg(pullingProtocolMinus, Training.rExtLeg(rBm, rBm, nSteps, 1e5, aIB)) # stay put
            end

        ## set circular pulling
        elseif pattern == "circ"
            global omega = parameters["vomega"]
            global rCent = [floor(grid.Nx/2), floor(grid.Ny/2)]

            global pullingProtocolPlus = Training.PullingProtocol()
            if learning[1]
                global rAp = deepcopy(agentHandler.PlusDefects[1].Position)
                rSep = rAp .- rCent
                global thetaInitp = atan(rSep[2], rSep[1])
                Training.AddrLeg(pullingProtocolPlus, Training.rCircLeg(rAp, rCent, 0, nSteps, thetaInitp, omega)) # this is the first leg
            end 

            global pullingProtocolMinus = Training.PullingProtocol()
            if learning[2]
                global rAm = deepcopy(agentHandler.MinusDefects[1].Position)
                rSep = rAm .- rCent
                global thetaInitm = atan(rSep[2], rSep[1])
                Training.AddrLeg(pullingProtocolMinus, Training.rCircLeg(rAm, rCent, 0, nSteps, thetaInitm, omega)) # this is the first leg
            end
        end

        if runMode == "normal"
            println("Done initializing.")
        end

        ########################################################################################
        #
        #                            Run the main simulation loop
        #
        ########################################################################################

        # Create arrays to store the data
        global velocityArray = [] 
        global activityArray = []
        global nematicArray = [] 
        global agentHandlerArray = []


        if runMode == "normal"
            println("Beginning simulation...")
        end

        # Beginning of loop
        @time for t in 1:nSteps

            # Copy down data to use for the updates of various fields, so that the order of updates doesn't matter
            velocitySoAN = deepcopy(velocitySoA)
            nematicSoAN = deepcopy(nematicSoA)

            # Sync agentHandler
            Training.UpdateAgentHandler!(grid, nematicSoAN, agentHandler, bcBE_X, bcBE_Y)

            # Push to the saved data if at multiple of timeStride
    
            push!(velocityArray, deepcopy(velocitySoAN))
            push!(nematicArray, deepcopy(nematicSoAN))
            push!(activityArray, deepcopy(activityField))
            push!(agentHandlerArray, deepcopy(agentHandler))


            if runMode == "training"

                activityField = extActivityArray[t]

                if termThresh != 0
                    if (learning[1] && (length(agentHandler.PlusDefects) == 1))
                        rExtPlus = Training.evalrExt(t, pullingProtocolPlus)
                        distPlus = Analysis.Distance(rExtPlus, agentHandler.PlusDefects[1].Position)
                        if distPlus > termThresh
                            termFlag = (true, t)
                        end
                    end
                    if (learning[2] && (length(agentHandler.MinusDefects) == 1))
                        rExtMinus = Training.evalrExt(t, pullingProtocolMinus)
                        distMinus = Analysis.Distance(rExtMinus, agentHandler.MinusDefects[1].Position)
                        if distMinus > termThresh
                            termFlag = (true, t)
                        end
                    end
                end
                        
            elseif runMode == "tweezers" # update activityField based on protocol
        
                if (learning[1] && (length(agentHandler.PlusDefects) == 1))
                    rExtPlus = Training.evalrExt(t, pullingProtocolPlus)
                    Training.UpdateActivityCoefficientsPosition!(grid, parameters, agentHandler.PlusDefects[1].activityCoefficients, rExtPlus...)
                    if pattern == "circ"
                        #theta = pi/2 - omega * t
                        Training.UpdateActivityCoefficients!(agentHandler.PlusDefects[1].activityCoefficients, 8, 0.0, 0, -0.0, -0.0, 0, 7.5, 2)
                    elseif pattern == "straight"
                        Training.UpdateActivityCoefficients!(agentHandler.PlusDefects[1].activityCoefficients, 8, 0.0, 0, -0.0, -0.0, 0, 7.5, 2)
                    end
                end
        
                if (learning[2] && (length(agentHandler.MinusDefects) == 1))
                    rExtMinus = Training.evalrExt(t, pullingProtocolMinus)
                    Training.UpdateActivityCoefficientsPosition!(grid, parameters, agentHandler.MinusDefects[1].activityCoefficients, rExtMinus...)
                    if pattern == "circ"
                        t#heta = pi/2 - omega * t
                        Training.UpdateActivityCoefficients!(agentHandler.MinusDefects[1].activityCoefficients, 8, 0.0, 0, -0.0, -0.0, 0, 7.5, 2)
                    elseif pattern == "straight"
                        Training.UpdateActivityCoefficients!(agentHandler.MinusDefects[1].activityCoefficients, 8, 0.0, 0, -0.0, -0.0, 0, 7.5, 2)
                    end
                end
        
                Training.SetActivityFieldFromAgents!(grid, activityField, agentHandler, bcBE_X, bcBE_Y, false)
            end

            # Get the velocity gradient tensors
            (OmegaSoA, PsiSoA) = OmegaPsi2DSoA(grid, velocitySoA, bcLB_mX[1:3], bcLB_mY[1:3])
        
            if EricksenBool
                eSoA = BerisEdwards.EricksenStressTensorQ2DSoA(grid, nematicSoA, beParams, bcBE_X, bcBE_Y)
            else 
                eSoA = TensorSoA2D(grid)
            end
            aSoA = BerisEdwards.ActiveStressTensorQ2DSoA(nematicSoA, grid, activeParams, activityField)

            polymerForceSoA = DivTensorOnSoA2D(grid, MatrixTransposeOnSoA2D(grid, eSoA), BCDerivDict[bcBE_X], BCDerivDict[bcBE_Y])
            activeForceSoA = DivTensorOnSoA2D(grid, MatrixTransposeOnSoA2D(grid, aSoA), BCDerivDict[bcBE_X], BCDerivDict[bcBE_Y])
            AddVectorSoA2D!(polymerForceSoA, activeForceSoA)
            MultiplyVectorSoA2D!(polymerForceSoA, 1/friction)

            # Update polymer field
            BerisEdwards.PredictorCorrectorStepQ2DSoA!(grid, OmegaSoA, PsiSoA, velocitySoA, nematicSoAN, dt, beParams, bcBE_X, bcBE_Y)

            # Store the new values
            SetVectorFromSoA2D!(velocitySoA, polymerForceSoA) # velocitySoA <- velocitySoAN
            SetTensorFromSoA2D!(nematicSoA, nematicSoAN)

            # if termFlag[1] 
            #     break
            # end
        end

        if runMode == "normal"
            println("Done with simulation.")
        end

        ### Return the saved trajectory data, to be selectivey exported from the calling scope
        return (
        velocityArray,
        nematicArray,
        activityArray, 
        agentHandlerArray)

    end # InitializeAndRun

end # Main
