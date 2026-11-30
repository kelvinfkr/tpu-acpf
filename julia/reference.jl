using JSON, SHA, PowerModels, LinearAlgebra
PowerModels.silence()
BLAS.set_num_threads(1)

function reference(d)
    if length(PowerModels.calc_connected_components(d)) != 1
        return Dict("status"=>"disconnected")
    end
    result = PowerModels.compute_ac_pf(d; ftol=1e-10, xtol=0.0, iterations=80)
    if !result["termination_status"]
        return Dict("status"=>"not_converged")
    end
    solution = result["solution"]
    PowerModels.update_data!(d, solution)
    flows = PowerModels.calc_branch_flow_ac(d)["branch"]
    bids = sort(parse.(Int, collect(keys(solution["bus"]))))
    lids = sort([parse(Int,k) for (k,b) in d["branch"] if b["br_status"] != 0])
    slack = only([b for b in values(d["bus"]) if b["bus_type"] == 3])["index"]
    slackgens = [g for g in values(d["gen"]) if g["gen_status"] != 0 && g["gen_bus"] == slack]
    return Dict("status"=>"ok", "bus_id"=>bids, "branch_id"=>lids,
        "vm"=>[solution["bus"][string(i)]["vm"] for i in bids],
        "va"=>[solution["bus"][string(i)]["va"] for i in bids],
        "flow"=>[[flows[string(i)][s] for s in ("pf","qf","pt","qt")] for i in lids],
        "slack_bus"=>slack, "slack_pq"=>[sum(g[s] for g in slackgens) for s in ("pg","qg")])
end

function run(root)
    manifest=JSON.parsefile(joinpath(root,"manifest.json"))
    for row in manifest
        bytes=read(joinpath(root,row["input"]))
        digest=bytes2hex(sha256(bytes))
        digest==row["sha256"] || error("Input digest mismatch")
        d=JSON.parse(String(bytes))
        out=reference(d)
        out["sha256"]=digest
        out["julia_version"]=string(VERSION)
        out["powermodels_version"]=string(pkgversion(PowerModels))
        dir=joinpath(root,"julia",row["grid"])
        mkpath(dir)
        target=joinpath(dir,row["scenario"]*".json")
        open(target*".tmp","w") do io
            JSON.print(io,out)
        end
        mv(target*".tmp",target;force=true)
        println(row["grid"]," ",row["scenario"]," ",out["status"])
        flush(stdout)
    end
end
run(only(ARGS))
