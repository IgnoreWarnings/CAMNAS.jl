# build.jl


import PackageCompiler

using Pkg
using TOML
using Logging

const build_dir = @__DIR__
const target_dir = ARGS[1]

const project = Base.active_project()
const project_dir = dirname(project)

"""
    Parse the extensions from the Project.toml as Dict{ Extensionname, Vector of required weakdeps }
"""
function parse_toml_extensions()
    toml = TOML.parsefile(project)
    extensions = get(toml, "extensions", Dict())

    backends = Dict{String, Vector{String}}()

    for (extension, dependencies) in extensions
        packages = dependencies isa String ?
            [dependencies] : String.(dependencies)

        backends[extension] = packages
    end

    return backends
end


"""
    Install packages in a test environment and evaluate if extension activation suceeded.
"""
function probe_backend(extension, packages)
    mktempdir() do probe_dir
        try
            @info "Testing extension $extension" packages

            # Create isolated environment.
            Pkg.activate(probe_dir)

            # Add local CAMNAS package.
            Pkg.develop(path=project_dir)

            # Install all extension dependencies together.
            Pkg.add(packages)

            # Test in a fresh Julia process.
            test_code = """
                using CAMNAS
                using Test
                using Logging

                logger = Test.TestLogger(min_level=Logging.Error)

                with_logger(logger) do
                    $(join(["@eval using $p" for p in packages], "\n"))
                end

                if !isempty(logger.logs)
                    foreach(log -> @error(
                        "Backend initialization error",
                        message=log.message
                    ), logger.logs)

                    error("Backend $extension logged errors during initialization")
                end

                @assert Base.get_extension(CAMNAS, :$extension) !== nothing
            """

            cmd = `$(Base.julia_cmd()) --startup-file=no --project=$probe_dir -e $test_code`

            run(cmd)

            @info "Extension $extension is available"
            return true

        catch err
            @warn "Extension $extension unavailable" packages exception=(
                err, catch_backtrace()
            )

            return false

        finally
            Pkg.activate(project_dir)
        end
    end
end


"""
    Probe every backend / extension from Project.toml
"""
function probe_backends()
    extensions = parse_toml_extensions()

    available = String[]
    successful_extensions = Dict{String, Vector{String}}()

    for (extension, packages) in extensions
        if probe_backend(extension, packages)
            append!(available, packages)
            successful_extensions[extension] = packages
        end
    end

    return unique(available), successful_extensions
end


"""
    Tries to add all extensions in Project.toml to project_dir.
    Returns extensions whose dependencies could be sucessfully installed.
"""
function auto_install_backends()
    #Pkg.activate(project_dir)

    available, successful_extensions = probe_backends()

    @info "Detected backend packages" available
    @info "Detected extensions" (collect(keys(successful_extensions)))

    # Install all compatible packages together.
    # Installing one by one created compat issues.
    if !isempty(available)
        Pkg.activate(project_dir)
        Pkg.add(available)
    end

    return successful_extensions
end

@info "Staring automatic backend installation / extension discovery"
successful_extensions = auto_install_backends()
@info "Backend preparation completed"
@info "Enabled extensions" (collect(keys(successful_extensions)))

@info "Creating CAMNAS solver library in $target_dir"
PackageCompiler.create_library("$(build_dir)/..", target_dir;
                                lib_name="camnasjl",
                                precompile_execution_file="$(@__DIR__)/precompile_statements.jl",
                                incremental=false,
                                filter_stdlibs=false,
                                include_lazy_artifacts=true,
                                header_files = ["$(@__DIR__)/camnasjl.h"],
                                force=true,
                                cpu_target="native"
                            )